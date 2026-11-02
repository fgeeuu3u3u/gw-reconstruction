"""
Batch whitening + Q transform for BBH dataset.

Pipeline:
  1. Load raw strain / signal / noise
  2. Whiten + crop
  3. Q transform on pure signal and noisy strain
  4. Keep window [merger - t_before, merger + t_after]
  5. Save amplitude and phase maps

Usage:
    python q_transform.py --config config.yaml
"""

import io
import contextlib
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from whitening import whiten_strain_signal_noise
from qtam import SingleQTransform


class SkipSample(Exception):
    """Raised when a sample contains inf or nan."""
    pass


# Lazy init globals for multiprocessing
_QT = None
_CFG = None


def _get_qt(duration, sample_rate):
    global _QT
    if _QT is None:
        torch.set_num_threads(1)
        _QT = SingleQTransform(
            duration=duration,
            sample_rate=sample_rate,
            q=_CFG["q_value"],
            frange=_CFG["frange"],
            logf=True,
            num_freq=_CFG["num_freq"],
            eps=0,
        ).double()
    return _QT


def run_qtam(x, duration, sample_rate):
    """Run Q transform and return (amp, phase)."""
    qt = _get_qt(duration, sample_rate)
    seg = torch.tensor(x, dtype=torch.float64).unsqueeze(0)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        with torch.no_grad():
            out = qt(
                seg,
                normalize=False,
                energy_mode=True,
                phase_mode=True,
                polar_mode=True,
                complex_mode=False,
                am_mode=True,
                num_time=_CFG["num_time"],
            ).cpu()

    out = np.squeeze(out.numpy())

    if out.ndim == 3 and out.shape[0] == 2:
        return out[0], out[1]
    if out.ndim == 2:
        return out, None
    raise ValueError(f"Unexpected Q transform shape: {out.shape}")


def process_one(input_path, output_path, cfg):
    d = np.load(input_path, allow_pickle=True)

    strain = d["strain"].astype(np.float64)
    signal = d["signal"].astype(np.float64)
    noise = d["noise"].astype(np.float64)
    fs = float(d["fs"])
    asd_value = d["asd_value"].astype(np.float64)
    asd_freqs = d["asd_freqs"].astype(np.float64)
    merger_time = float(d["merger_time"])

    # 1. Whiten and crop
    strain_w, signal_w, noise_w, fs_out = whiten_strain_signal_noise(
        strain, signal, noise, fs, asd_value, asd_freqs,
        fmin=cfg["frange"][0], fmax=cfg["frange"][1],
        fftlength=cfg["fftlength"], crop_sec=cfg["crop_sec"],
    )

    # 2. Time-domain normalization (preserve linearity)
    scale = float(np.max(np.abs(strain_w)))
    if scale <= 0:
        scale = 1.0

    strain_w_n = strain_w / scale
    signal_w_n = signal_w / scale

    duration = len(signal_w_n) / fs_out
    merger_in_crop = merger_time - cfg["crop_sec"]

    # 3. Q transform
    amp_sig, phase_sig = run_qtam(signal_w_n, duration, fs_out)
    amp_str, phase_str = run_qtam(strain_w_n, duration, fs_out)

    # 4. Set axes
    freqs = np.geomspace(cfg["frange"][0], cfg["frange"][1], cfg["num_freq"])
    times_full = np.linspace(0, duration, cfg["num_time"], endpoint=False)

    # 5. Window around merger
    t_min = merger_in_crop - cfg["t_before"]
    t_max = merger_in_crop + cfg["t_after"]
    mask = (times_full >= t_min) & (times_full <= t_max)

    times_rel = times_full[mask] - merger_in_crop

    save = {
        "times_rel": times_rel.astype(np.float32),
        "freqs": freqs.astype(np.float32),
        "merger_in_crop": np.float32(merger_in_crop),
        "fs": np.float32(fs_out),
        "td_scale": np.float32(scale),
    }

    if cfg["save_amplitude"]:
        save["amp_signal"] = amp_sig[:, mask].astype(np.float32)
        save["amp_strain"] = amp_str[:, mask].astype(np.float32)

    if cfg["save_phase"] and phase_sig is not None:
        save["phase_signal"] = phase_sig[:, mask].astype(np.float32)
        save["phase_strain"] = phase_str[:, mask].astype(np.float32)

    # 6. Copy metadata
    skip = {"strain", "signal", "noise", "asd_value", "asd_freqs"}
    for k in d.files:
        if k in skip or k.startswith("mode_"):
            continue
        save[k] = d[k]

    # 7. Check for invalid values
    for key, value in save.items():
        if isinstance(value, np.ndarray) and value.dtype.kind in "fc":
            if np.isinf(value).any() or np.isnan(value).any():
                raise SkipSample(f"{key} contains inf or nan")

    np.savez_compressed(output_path, **save)


def _worker(task):
    input_path, output_path, cfg = task
    try:
        process_one(input_path, output_path, cfg)
        return input_path, "ok", None
    except SkipSample as e:
        return input_path, "skipped", str(e)
    except Exception as e:
        return input_path, "failed", str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    global _CFG
    _CFG = cfg

    input_files = sorted(Path(cfg["input_dir"]).glob(cfg["file_pattern"]))
    print(f"Found {len(input_files)} files")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(f), str(out_dir / f.name), cfg) for f in input_files]

    n_ok, n_skipped, n_fail = 0, 0, 0
    skipped_files = []
    failed_files = []

    with ProcessPoolExecutor(max_workers=cfg["n_workers"]) as ex:
        futures = [ex.submit(_worker, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(tasks)):
            path, status, reason = fut.result()
            if status == "ok":
                n_ok += 1
            elif status == "skipped":
                n_skipped += 1
                skipped_files.append((path, reason))
                tqdm.write(f"  Skipped: {path}: {reason}")
            else:
                n_fail += 1
                failed_files.append((path, reason))
                tqdm.write(f"  Failed: {path}: {reason}")

    print(f"\nDone. ok={n_ok}, skipped={n_skipped}, failed={n_fail}")
    print(f"Output: {out_dir}")

    if skipped_files:
        skip_txt = out_dir / "skipped_files.txt"
        with open(skip_txt, "w") as f:
            for path, reason in skipped_files:
                f.write(f"{path}\t{reason}\n")
        print(f"Skipped files written to {skip_txt}")

    if failed_files:
        fail_txt = out_dir / "failed_files.txt"
        with open(fail_txt, "w") as f:
            for path, reason in failed_files:
                f.write(f"{path}\t{reason}\n")
        print(f"Failed files written to {fail_txt}")


if __name__ == "__main__":
    main()
