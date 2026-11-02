"""
Batch generation of simulated BBH dataset with per-mode outputs.

Time convention:
- PySEOBNR default t=0 is the merger time.
- The merger time is shifted to `merger_time`
  (sampled from merger_time_range in the config).
- All modes use the same shift, so their sum equals the total signal.

SNR convention:
- rho_raw   = SNR of the shifted (n_samples-length) waveform before scaling.
- scale     = target_snr / rho_raw  ->  SNR(signal) == target_snr.
- window_snr = SNR of [merger - t_before, merger + t_after] with a Tukey window.

Usage:
    python generate.py --config config.yaml --split train --workers 8
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import warnings
import traceback
warnings.filterwarnings("ignore",
                        message="pkg_resources is deprecated")

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from pycbc.types import TimeSeries as PyCBCTimeSeries

from noise_loader import random_noise_segment_with_psd
from waveform_gen import (
    generate_bbh_from_config,
    sample_bbh_params,
)
from injector import (
    inject_waveform,
    project_modes_to_detector,
    compute_optimal_snr,
)
from snr_sampler import sample_snr


SOURCE_TYPES = ["BBH"]


def tukey_window(n, alpha=0.2):
    """Standard Tukey window, alpha in [0, 1]."""
    if n <= 0:
        return np.array([])
    if alpha <= 0:
        return np.ones(n)
    if alpha >= 1:
        return np.hanning(n)
    w = np.ones(n)
    k = int(round(alpha * (n - 1) / 2))
    if k > 0:
        ramp = np.sin(np.linspace(0, np.pi / 2, k + 1)[1:]) ** 2
        w[:k] = ramp
        w[-k:] = ramp[::-1]
    return w


def compute_window_snr(pure_signal, fs, psd, f_lower, merger_time,
                       t_before=0.2, t_after=0.2, tukey_alpha=0.2):
    """
    SNR of the [merger - t_before, merger + t_after] window.
    Extract -> optional Tukey -> zero-pad to n_samples -> compute_optimal_snr.
    """
    n_samples = len(pure_signal)
    idx = int(round(merger_time * fs))
    lo = max(0, idx - int(round(t_before * fs)))
    hi = min(n_samples, idx + int(round(t_after * fs)))
    if hi - lo < 16:
        return 0.0

    seg = pure_signal[lo:hi].astype(np.float64).copy()
    if tukey_alpha is not None and tukey_alpha > 0:
        seg = seg * tukey_window(len(seg), alpha=tukey_alpha)

    padded = np.zeros(n_samples, dtype=np.float64)
    padded[lo:hi] = seg

    ts = PyCBCTimeSeries(padded, delta_t=1.0 / fs, epoch=0)
    rho = compute_optimal_snr(ts, psd, f_lower)
    return rho if np.isfinite(rho) and rho > 0 else 0.0


def make_waveform(source_type, src_cfg, sky_cfg, rng, sample_rate=2048):
    if source_type != "BBH":
        raise ValueError(f"Unsupported source_type: {source_type}")

    p = sample_bbh_params(rng, src_cfg, sky_cfg)
    hp, hc, modes_dict, times, t0_idx, meta = generate_bbh_from_config(
        params=p,
        bbh_cfg=src_cfg,
        sky_cfg=sky_cfg,
        sample_rate=sample_rate,
    )

    return hp, hc, modes_dict, t0_idx, meta


def generate_one(source_type, cfg, rng, target_snr):
    noise, psd, fs, _ = random_noise_segment_with_psd(
        cfg["noise_dir"], duration=cfg["duration"], rng=rng)

    sample_rate = int(cfg["sample_rate"])
    sky_cfg = cfg.get("sky", {})

    hp, hc, modes_dict, t0_idx, wave_meta = make_waveform(
        source_type, cfg["sources"][source_type],
        sky_cfg, rng,
        sample_rate=sample_rate)

    merger_time = float(rng.uniform(*cfg["merger_time_range"]))

    detector = cfg.get("detector", "H1")
    f_lower = cfg["sources"][source_type]["f_lower"]

    # --- 1. Project + shift + SNR (on shifted array) + scale ---
    merged_total, pure_total, info = inject_waveform(
        noise=np.zeros_like(noise),
        fs=fs, hp=hp, hc=hc, psd=psd,
        target_snr=target_snr,
        merger_time=merger_time,
        t0_idx=t0_idx,
        ra=wave_meta.ra, dec=wave_meta.dec,
        polarization=wave_meta.polarization,
        detector_name=detector,
        f_lower=f_lower)

    scale = float(info["scale_factor"])
    shift = int(info["shift_samples"])
    rho_raw = float(info["optimal_snr"])

    # --- 2. Selected (l, |m|) pairs ---
    selected_modes = [(l, abs(m)) for (l, m) in
                      [tuple(x) for x in cfg["sources"][source_type]["modes"]]]

    # --- 3. Project each mode with the same scale and shift ---
    n_samples = len(noise)
    projected_modes = project_modes_to_detector(
        modes_dict=modes_dict,
        wave_meta=wave_meta,
        detector_name=detector,
        fs=fs,
        scale=scale,
        shift=shift,
        n_samples=n_samples,
        selected_modes=selected_modes,
    )

    # --- 4. Total signal = sum of per-mode contributions ---
    pure_signal = np.zeros(n_samples, dtype=np.float64)
    for (l, m_abs), h_mode in projected_modes.items():
        pure_signal += h_mode

    # --- 5. Inject into noise ---
    merged = noise + pure_signal

    # --- 6. Window SNR (merger +/- t_before/t_after) ---
    t_before = float(cfg.get("t_before", 0.2))
    t_after = float(cfg.get("t_after", 0.2))
    tukey_alpha = float(cfg.get("tukey_alpha", 0.2))
    window_snr = compute_window_snr(
        pure_signal, fs, psd, f_lower, merger_time,
        t_before=t_before, t_after=t_after, tukey_alpha=tukey_alpha)

    meta = wave_meta.to_dict()
    meta.update({
        "target_snr": target_snr,
        "merger_time": merger_time,
        "scale_factor": scale,
        "detector": detector,
        "f_lower": f_lower,
        "rho_raw": rho_raw,
        "window_snr": window_snr,
        "t_before": t_before,
        "t_after": t_after,
        "tukey_alpha": tukey_alpha,
    })

    return {
        "strain": merged,
        "signal": pure_signal,
        "noise": noise,
        "psd": psd,
        "fs": fs,
        "modes": projected_modes,
        "meta": meta,
    }


def generate_noise_only(cfg, rng):
    noise, psd, fs, _ = random_noise_segment_with_psd(
        cfg["noise_dir"], duration=cfg["duration"], rng=rng)
    return {
        "strain": noise,
        "signal": np.zeros_like(noise),
        "noise": noise,
        "psd": psd,
        "fs": fs,
        "modes": {},
        "meta": {"source_type": "noise"},
    }


def save_sample(path, sample):
    d = {
        "strain": sample["strain"].astype(np.float32),
        "signal": sample["signal"].astype(np.float32),
        "noise": sample["noise"].astype(np.float32),
        "fs": sample["fs"],
    }

    psd = sample.get("psd")
    if psd is not None:
        d["asd_value"] = np.sqrt(
            np.asarray(psd.value)).astype(np.float32)
        d["asd_freqs"] = np.asarray(
            psd.frequencies.value).astype(np.float32)

    for (l, m_abs), h_mode in sample.get("modes", {}).items():
        d[f"mode_{l}_{m_abs}"] = np.asarray(h_mode, dtype=np.float32)

    for k, v in sample["meta"].items():
        d[k] = v

    np.savez_compressed(path, **d)


def _worker(task):
    source_type = task["source_type"]
    index = task["index"]
    cfg = task["cfg"]
    snr_cfg = task["snr_cfg"]
    out_path = Path(task["out_path"])

    rng = np.random.default_rng(task["seed"])
    try:
        if source_type == "noise":
            sample = generate_noise_only(cfg, rng)
        else:
            target_snr = sample_snr(snr_cfg, rng)
            sample = generate_one(source_type, cfg, rng, target_snr)
        save_sample(out_path, sample)
        return source_type, index, "ok"
    except Exception as e:
        tb = traceback.format_exc()
        return source_type, index, f"failed: {e}\n{tb}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True,
                    choices=["train", "val", "test"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    base_dir = Path(cfg["output_dir"]) / args.split
    base_dir.mkdir(parents=True, exist_ok=True)

    snr_cfg = cfg["snr"][args.split]
    counts = cfg["n_samples"]

    n_ok, n_failed = 0, 0
    global_idx = 0

    for source_type in ["noise"] + SOURCE_TYPES:
        class_dir = base_dir / source_type
        class_dir.mkdir(parents=True, exist_ok=True)

        n = counts[source_type]
        tasks = []
        for i in range(n):
            sid = f"{args.split}_{source_type}_{i:07d}"
            tasks.append({
                "source_type": source_type,
                "index": i,
                "seed": args.seed + global_idx,
                "cfg": cfg,
                "snr_cfg": snr_cfg,
                "out_path": str(class_dir / f"{sid}.npz"),
            })
            global_idx += 1

        pbar = tqdm(total=len(tasks),
                    desc=f"{args.split}/{source_type}")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_worker, t) for t in tasks]
            for fut in as_completed(futures):
                st, idx, status = fut.result()
                if status == "ok":
                    n_ok += 1
                else:
                    n_failed += 1
                    tqdm.write(f"  Failed {st} #{idx}: {status}")
                pbar.update(1)
        pbar.close()

    print(f"Done. ok={n_ok}, failed={n_failed}")
    print(f"Output: {base_dir}")


if __name__ == "__main__":
    main()
