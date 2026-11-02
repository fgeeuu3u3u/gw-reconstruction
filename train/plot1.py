import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from whitening import whiten_strain_signal_noise

# --- 设置论文风格样式 ---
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

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

fp = sorted(Path("/media/zhao/A0EE585EEE582F32/ARIES/GW_full/GW/data_generation/outputs/train/BBH").glob("*.npz"))[0]
with np.load(fp, allow_pickle=True) as d:
    strain = d["strain"].astype(np.float64)
    signal = d["signal"].astype(np.float64)
    noise  = d["noise"].astype(np.float64)
    fs     = float(d["fs"])
    asd_value = d["asd_value"].astype(np.float64)
    asd_freqs = d["asd_freqs"].astype(np.float64)
    merger_time = float(d["merger_time"])

# 保留 20-1024 Hz 频段
strain_w, signal_w, noise_w, fs_out = whiten_strain_signal_noise(
    strain, signal, noise, fs, asd_value, asd_freqs,
    fmin=cfg["frange"][0], 
    fmax=1024.0, 
    fftlength=cfg["fftlength"], crop_sec=cfg["crop_sec"],
)

t = np.arange(len(strain_w)) / fs_out
merger_in_crop = merger_time - cfg["crop_sec"]

fig, ax = plt.subplots(figsize=(11, 4.5))

# 1. 灰色背景：含噪声的应变
ax.plot(t, strain_w, lw=0.5, color="gray", alpha=0.6, label="Whitened strain (noise + signal)")

# 2. 红色前景：白化后的纯信号
ax.plot(t, signal_w, lw=1.2, color="#c0392b", alpha=1.0, label="Whitened signal")

# 3. 合并时间参考线 (修改为黑色虚线)
ax.axvline(merger_in_crop, color="black", ls="--", lw=1.2, label="Merger time")

# 4. 坐标轴
ax.set_xlim(0, 1.0)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Rescaled amplitude")

# 5. 图例
ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="lightgray")
ax.grid(True, ls=":", alpha=0.5)

fig.tight_layout()
fig.savefig("whitened_strain_signal.png", dpi=300, bbox_inches="tight")
print("saved: whitened_strain_signal.png")
