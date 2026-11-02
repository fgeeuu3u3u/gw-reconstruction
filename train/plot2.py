"""
python plot2.py

横轴：窗口信噪比（window_snr）
纵轴：重叠度（overlap）
散点图 + 中位数趋势线 + 阴影带 + 两侧边际直方图 (显示频数，整数刻度)。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path

# --- 论文风格设置 ---
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "mathtext.fontset": "cm",
})

def main():
    # 1. 读取数据
    metrics_path = Path("reconstruct_plots/evaluation_metrics.npz")
    if not metrics_path.exists():
        raise SystemExit(f"找不到 {metrics_path}，请先运行 reconstruct.py")
    
    data = np.load(metrics_path)
    window_snr = data["window_snr"]
    overlap = data["overlap"]

    # 2. 过滤无效值
    valid = np.isfinite(window_snr) & np.isfinite(overlap)
    ws = window_snr[valid]
    ov = overlap[valid]

    print(f"N valid = {valid.sum()} / {len(window_snr)}")
    print(f"window_snr: [{ws.min():.2f}, {ws.max():.2f}], mean = {ws.mean():.2f}")
    print(f"overlap:    [{ov.min():.3f}, {ov.max():.3f}], mean = {ov.mean():.3f}")

    # 3. 创建布局
    fig = plt.figure(figsize=(9, 8))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[4, 1],
        height_ratios=[1, 4],
        wspace=0.05, hspace=0.05
    )
    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    # 4. 主图散点
    scatter_color = "#4C72B0"
    ax_main.scatter(ws, ov, s=12, alpha=0.3, color=scatter_color, 
                    edgecolors="none", label="Samples")

    # 5. 计算中位数趋势线及 16-84% 百分位
    x_lo, x_hi = 0, ws.max() * 1.05
    y_lo, y_hi = 0, 1.05
    nbins = 20
    bin_edges = np.linspace(x_lo, x_hi, nbins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    medians, p16, p84 = [], [], []
    for i in range(nbins):
        m = (ws >= bin_edges[i]) & (ws < bin_edges[i+1])
        if m.sum() >= 5:
            medians.append(np.median(ov[m]))
            p16.append(np.percentile(ov[m], 16))
            p84.append(np.percentile(ov[m], 84))
        else:
            medians.append(np.nan)
            p16.append(np.nan)
            p84.append(np.nan)

    medians = np.array(medians)
    p16 = np.array(p16)
    p84 = np.array(p84)
    good = np.isfinite(medians)

    # 6. 绘制阴影带和中位数线 (深砖红色)
    ax_main.fill_between(bin_centers[good], p16[good], p84[good], 
                         color="#c0392b", alpha=0.15, label="16–84% percentiles")
    ax_main.plot(bin_centers[good], medians[good], 
                 color="#c0392b", lw=2.0, label="Median")

    # 主图坐标轴设置
    ax_main.set_xlim(x_lo, x_hi)
    ax_main.set_ylim(y_lo, y_hi)
    ax_main.set_xlabel("Window SNR")
    ax_main.set_ylabel("Overlap")
    ax_main.grid(True, ls=":", alpha=0.5)
    ax_main.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="lightgray")

    # 7. 顶部直方图 (X分布，整数频数)
    hist_color = "#4C72B0"
    x_bins = np.linspace(x_lo, x_hi, 60)
    

    ax_top.hist(ws, bins=x_bins, color=hist_color, alpha=0.6, edgecolor="white", lw=0.5)
    ax_top.set_ylabel("Count", fontsize=10)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=9)
    ax_top.grid(True, axis="y", ls=":", alpha=0.5)
    

    ax_top.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))


    y_bins = np.linspace(y_lo, y_hi, 60)
    
    ax_right.hist(ov, bins=y_bins, orientation="horizontal", 
                  color=hist_color, alpha=0.6, edgecolor="white", lw=0.5)
    ax_right.set_xlabel("Count", fontsize=10)
    ax_right.tick_params(axis="y", labelleft=False)
    ax_right.tick_params(axis="x", labelsize=9)
    ax_right.grid(True, axis="x", ls=":", alpha=0.5)

    ax_right.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))

    fig.savefig("overlap_vs_window_snr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Plot saved: overlap_vs_window_snr.png")

if __name__ == "__main__":
    main()
