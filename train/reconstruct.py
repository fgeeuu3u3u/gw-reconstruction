'''
python reconstruct.py 

'''

import contextlib
import io
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from tqdm import tqdm
from qtam import SingleQTransform

TF_DIR  = Path("/media/zhao/A0EE585EEE582F32/ARIES/GW_full/GW/train/train/BBH")   # 时频图真值
RAW_DIR = Path("/media/zhao/A0EE585EEE582F32/ARIES/GW_full/GW/data_generation/outputs/train/BBH")  # 元数据


def get_qtransform(cache, duration, fs, q_value, frange, num_freq):
    key = (round(duration, 6), round(fs, 6))
    if key not in cache:
        cache[key] = SingleQTransform(
            duration=duration,
            sample_rate=fs,
            q=q_value,
            frange=frange,
            logf=True,
            num_freq=num_freq,
            eps=0,
        ).double()
    return cache[key]


def plot_single_sample(time_win, wave_clean_win, wave_pred_win,
                       idx, overlap, fraction, out_path):
    plt.figure(figsize=(12, 4))
    plt.plot(time_win, wave_clean_win, label="Clean (Target)",
             color="black", alpha=0.6)
    plt.plot(time_win, wave_pred_win, label="Predicted",
             color="red", alpha=0.8, linestyle="--")
    plt.title(f"Sample {idx} | Overlap: {overlap:.4f} | Energy Fraction: {fraction:.4f}")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main():
    with open("config.yaml") as f:
        q_cfg = yaml.safe_load(f)
    with open("train_config.yaml") as f:
        train_cfg = yaml.safe_load(f)

    out_dir = Path("reconstruct_plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "evaluation_metrics.npz"

    infer_dir = Path(train_cfg["inference"]["out_dir"])
    infer_files = sorted(infer_dir.glob("infer_*.npz"))
    if not infer_files:
        raise SystemExit(f"no infer_*.npz in {infer_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    q_value = q_cfg["q_value"]
    frange = q_cfg["frange"]
    num_freq = q_cfg["num_freq"]
    num_time = q_cfg["num_time"]
    t_before = q_cfg["t_before"]
    t_after = q_cfg["t_after"]

    qtransform_cache = {}
    overlap_list = []
    fraction_list = []
    meta_list = []

    for pred_file in tqdm(infer_files, desc="Evaluating", unit="sample"):
        with np.load(pred_file) as d:
            amp_pred = d["amp"][0, 0]
            pha_pred = d["phase"][0, 0]
            source_file = str(d["source_file"])

        basename = Path(source_file).name
        tf_file = TF_DIR / basename
        raw_file = RAW_DIR / basename

        if not tf_file.exists():
            print(f"[WARN] tf file not found: {tf_file}, skipping {pred_file.name}")
            continue
        if not raw_file.exists():
            print(f"[WARN] raw file not found: {raw_file}, skipping {pred_file.name}")
            continue

        # ---- 时频图真值（用于比较）----
        with np.load(tf_file, allow_pickle=True) as d:
            amp_clean = d["amp_signal"]
            ph_clean = d["phase_signal"]
            times_rel = d["times_rel"]
            fs_out = float(d["fs"])
            td_scale = float(d["td_scale"])
            merger_in_crop = float(d["merger_in_crop"])

        # ---- 元数据（用于报告 / 后续分析）----
        with np.load(raw_file, allow_pickle=True) as d:
            meta = {
                "source_file": str(raw_file),
                "mass1": float(d["mass1"]),
                "mass2": float(d["mass2"]),
                "spin1z": float(d["spin1z"]),
                "spin2z": float(d["spin2z"]),
                "inclination": float(d["inclination"]),
                "target_snr": float(d["target_snr"]),
                "window_snr": float(d["window_snr"]),   # ← 新增
                "merger_time": float(d["merger_time"]),
            }

        dt = times_rel[1] - times_rel[0]
        duration = dt * num_time
        qtransform = get_qtransform(qtransform_cache, duration, fs_out,
                                     q_value, frange, num_freq)

        full_amp_pred = torch.zeros((1, 1, 1, num_freq, num_time), dtype=torch.float64)
        full_pha_pred = torch.zeros((1, 1, 1, num_freq, num_time), dtype=torch.float64)
        full_amp_clean = torch.zeros((1, 1, 1, num_freq, num_time), dtype=torch.float64)
        full_pha_clean = torch.zeros((1, 1, 1, num_freq, num_time), dtype=torch.float64)

        times_full = np.linspace(0, duration, num_time, endpoint=False)
        t_min = merger_in_crop - t_before
        t_max = merger_in_crop + t_after
        mask = (times_full >= t_min) & (times_full <= t_max)

        full_amp_pred[0, 0, 0, :, mask] = torch.tensor(amp_pred, dtype=torch.float64)
        full_pha_pred[0, 0, 0, :, mask] = torch.tensor(pha_pred, dtype=torch.float64)
        full_amp_clean[0, 0, 0, :, mask] = torch.tensor(amp_clean, dtype=torch.float64)
        full_pha_clean[0, 0, 0, :, mask] = torch.tensor(ph_clean, dtype=torch.float64)

        energy_and_phase_pred = torch.cat([full_amp_pred, full_pha_pred], dim=2)
        energy_and_phase_clean = torch.cat([full_amp_clean, full_pha_clean], dim=2)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            inv_pred = qtransform.invert_qtransform(
                energy_and_phase_pred.to(device), idx=None, energy_mode=True,
                phase_mode=True, polar_mode=True, complex_mode=False, am_mode=True,
            )
            inv_clean = qtransform.invert_qtransform(
                energy_and_phase_clean.to(device), idx=None, energy_mode=True,
                phase_mode=True, polar_mode=True, complex_mode=False, am_mode=True,
            )

        wave_pred = inv_pred[0][0].cpu().numpy() * td_scale
        wave_clean = inv_clean[0][0].cpu().numpy() * td_scale

        min_len = min(len(wave_clean), len(wave_pred))
        wave_clean = wave_clean[:min_len]
        wave_pred = wave_pred[:min_len]

        time_axis = np.arange(min_len) / fs_out
        window_mask = (time_axis >= t_min) & (time_axis <= t_max)
        wave_clean_win = wave_clean[window_mask]
        wave_pred_win = wave_pred[window_mask]
        time_win = time_axis[window_mask]

        dot_product = np.sum(wave_clean_win * wave_pred_win)
        norm_clean_sq = np.sum(wave_clean_win ** 2)
        norm_clean = np.sqrt(norm_clean_sq)
        norm_pred = np.sqrt(np.sum(wave_pred_win ** 2))

        overlap = dot_product / (norm_clean * norm_pred + 1e-12)
        fraction = dot_product / (norm_clean_sq + 1e-12)

        overlap_list.append(overlap)
        fraction_list.append(fraction)
        meta_list.append(meta)

        plot_single_sample(
            time_win, wave_clean_win, wave_pred_win,
            pred_file.stem, overlap, fraction,
            out_dir / f"{pred_file.stem}.png",
        )

    metrics = {
        "overlap": np.array(overlap_list),
        "fraction": np.array(fraction_list),
        "source_file": np.array([m["source_file"] for m in meta_list]),
        "mass1": np.array([m["mass1"] for m in meta_list]),
        "mass2": np.array([m["mass2"] for m in meta_list]),
        "spin1z": np.array([m["spin1z"] for m in meta_list]),
        "spin2z": np.array([m["spin2z"] for m in meta_list]),
        "inclination": np.array([m["inclination"] for m in meta_list]),
        "target_snr": np.array([m["target_snr"] for m in meta_list]),
        "window_snr": np.array([m["window_snr"] for m in meta_list]),   # ← 新增
        "merger_time": np.array([m["merger_time"] for m in meta_list]),
    }
    np.savez(metrics_path, **metrics)

    overlap_arr = metrics["overlap"]
    frac_arr = metrics["fraction"]

    print("\n===== Evaluation Statistics =====")
    print("--- Overlap ---")
    print(f"  Mean:   {overlap_arr.mean():.4f} ± {overlap_arr.std():.4f}")
    print(f"  Median: {np.median(overlap_arr):.4f}")
    print(f"  Max:    {overlap_arr.max():.4f}")
    print(f"  Min:    {overlap_arr.min():.4f}")
    print(f"  Overlap >= 0.9: {np.sum(overlap_arr >= 0.9)} ({100*np.mean(overlap_arr >= 0.9):.2f}%)")
    print(f"  Overlap <  0.8: {np.sum(overlap_arr < 0.8)} ({100*np.mean(overlap_arr < 0.8):.2f}%)")

    print("\n--- Energy Recovery Fraction ---")
    print(f"  Mean:   {frac_arr.mean():.4f} ± {frac_arr.std():.4f}")
    print(f"  Median: {np.median(frac_arr):.4f}")
    print(f"  Max:    {frac_arr.max():.4f}")
    print(f"  Min:    {frac_arr.min():.4f}")
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
