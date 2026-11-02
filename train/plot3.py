"""
python plot3.py

随机挑选一个满足设定信噪比和总质量范围的样本，绘制其时域对比图。
标注总质量、信噪比、重叠度以及合并时间。
"""

import contextlib
import io
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from qtam import SingleQTransform

# ================= 参数选择范围（方便修改） =================
SNR_MIN = 20.0
SNR_MAX = 30.0
MASS_MIN = 100.0   # 总质量下限 (M_sun)
MASS_MAX = 200.0   # 总质量上限 (M_sun)
# ==========================================================

# 路径设置
TF_DIR  = Path("/media/zhao/A0EE585EEE582F32/ARIES/GW_full/GW/train/train/BBH")
RAW_DIR = Path("/media/zhao/A0EE585EEE582F32/ARIES/GW_full/GW/data_generation/outputs/train/BBH")
METRICS_PATH = Path("reconstruct_plots/evaluation_metrics.npz")

# 论文风格设置
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "mathtext.fontset": "cm",
})


def get_qtransform(duration, fs, q_value, frange, num_freq):
    return SingleQTransform(
        duration=duration,
        sample_rate=fs,
        q=q_value,
        frange=frange,
        logf=True,
        num_freq=num_freq,
        eps=0,
    ).double()


def main():
    # 1. 读取 metrics 并按要求筛选
    if not METRICS_PATH.exists():
        raise SystemExit(f"找不到 {METRICS_PATH}，请先运行 reconstruct.py")

    data = np.load(METRICS_PATH)
    window_snr = data["window_snr"]
    overlap = data["overlap"]
    mass1 = data["mass1"]
    mass2 = data["mass2"]
    m_tot_all = mass1 + mass2

    # 结合信噪比和质量范围筛选候选样本
    valid_indices = np.where(
        (window_snr >= SNR_MIN) & 
        (window_snr <= SNR_MAX) & 
        (m_tot_all >= MASS_MIN) & 
        (m_tot_all <= MASS_MAX)
    )[0]
    
    if len(valid_indices) == 0:
        raise SystemExit(f"没有找到满足以下条件的样本:\n"
                         f"  Window SNR in [{SNR_MIN}, {SNR_MAX}]\n"
                         f"  Total mass in [{MASS_MIN}, {MASS_MAX}] M_sun")

    # 随机挑选一个
    rng = np.random.default_rng()
    chosen_idx = rng.choice(valid_indices)
    
    snr_val = window_snr[chosen_idx]
    ov_val = overlap[chosen_idx]
    m_tot = m_tot_all[chosen_idx]
    
    print(f"随机挑选的样本: idx = {chosen_idx}")
    print(f"  Window SNR = {snr_val:.3f}")
    print(f"  Overlap    = {ov_val:.4f}")
    print(f"  Total mass = {m_tot:.1f} M_sun")

    # 2. 加载数据
    with open("config.yaml") as f:
        q_cfg = yaml.safe_load(f)
    with open("train_config.yaml") as f:
        train_cfg = yaml.safe_load(f)
        
    infer_dir = Path(train_cfg["inference"]["out_dir"])
    pred_file = infer_dir / f"infer_{chosen_idx}.npz"
    
    with np.load(pred_file) as d:
        amp_pred = d["amp"][0, 0]
        pha_pred = d["phase"][0, 0]
        source_file = str(d["source_file"])
        
    basename = Path(source_file).name
    tf_file = TF_DIR / basename

    with np.load(tf_file, allow_pickle=True) as d:
        amp_clean = d["amp_signal"]
        ph_clean = d["phase_signal"]
        times_rel = d["times_rel"]
        fs_out = float(d["fs"])
        td_scale = float(d["td_scale"])
        merger_in_crop = float(d["merger_in_crop"])

    # 3. 逆变换重建波形
    q_value = q_cfg["q_value"]
    frange = q_cfg["frange"]
    num_freq = q_cfg["num_freq"]
    num_time = q_cfg["num_time"]
    t_before = q_cfg["t_before"]
    t_after = q_cfg["t_after"]

    dt = times_rel[1] - times_rel[0]
    duration = dt * num_time
    qtransform = get_qtransform(duration, fs_out, q_value, frange, num_freq)

    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    # 4. 基于时域采样率的 window mask 截取波形
    time_axis = np.arange(min_len) / fs_out
    window_mask = (time_axis >= t_min) & (time_axis <= t_max)
    
    wave_clean_win = wave_clean[window_mask]
    wave_pred_win = wave_pred[window_mask]
    time_win = time_axis[window_mask]

    # 5. 绘图
    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(time_win, wave_clean_win, color="black", lw=1.8, alpha=0.8, label="Injected signal")
    ax.plot(time_win, wave_pred_win, color="#c0392b", lw=1.5, ls="--", alpha=0.9, label="Reconstructed")
    
    # 绘制合并时间参考线
    ax.axvline(merger_in_crop, color="indigo", ls="-.", lw=1.5, label="Merger time")

    # 加上参数标注（字体调大且不加粗）
    title_str = (f"$M_{{\\rm tot}}$ = {m_tot:.1f} $M_\\odot$  |  "
                 f"Window SNR = {snr_val:.2f}  |  Overlap = {ov_val:.3f}")
    ax.set_title(title_str, fontsize=15, fontweight="normal")
    
    ax.set_xlabel("Time in merger window (s)")
    ax.set_ylabel("Rescaled amplitude")
    ax.grid(True, ls=":", alpha=0.4)
    
    # 图例放到左上角，并缩小字体
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="lightgray", fontsize=10)

    # 动态计算 y 轴上下限
    y_max = max(np.max(np.abs(wave_clean_win)), np.max(np.abs(wave_pred_win)))
    ax.set_ylim(-y_max * 1.15, y_max * 1.15)

    fig.tight_layout()
    out_name = f"sample_snr_{SNR_MIN}-{SNR_MAX}_mass_{MASS_MIN}-{MASS_MAX}.png"
    fig.savefig(out_name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {out_name}")


if __name__ == "__main__":
    main()
