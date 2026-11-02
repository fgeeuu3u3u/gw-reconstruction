"""
plot_overlap_vs_params_2x2.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import ListedColormap
from pathlib import Path

# --- 论文风格设置 ---
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "mathtext.fontset": "cm",
})

# ✨ 核心修改：截取 viridis 的 0% 到 80% 区段，去掉顶部的亮黄色
viridis = plt.get_cmap("viridis")
newcolors = viridis(np.linspace(0, 0.8, 256))
newcmp = ListedColormap(newcolors)

def plot_single_panel(fig, outer_spec, x_data, y_data, snr_data, xlabel, title):
    """在指定的网格位置绘制一个带边际直方图的散点面板"""
    inner_gs = outer_spec.subgridspec(
        2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
        wspace=0.05, hspace=0.05
    )
    ax_main = fig.add_subplot(inner_gs[1, 0])
    ax_top = fig.add_subplot(inner_gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(inner_gs[1, 1], sharey=ax_main)

    # 2. 主图散点（使用截断后的深色 viridis）
    sc = ax_main.scatter(x_data, y_data, c=snr_data, s=6, alpha=0.7, 
                         cmap=newcmp, edgecolors="none")

    # 3. 计算分箱中位数及百分位
    x_lo, x_hi = np.percentile(x_data, [0.5, 99.5])
    nbins = 15
    bin_edges = np.linspace(x_lo, x_hi, nbins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    medians, p16, p84 = [], [], []
    for i in range(nbins):
        m = (x_data >= bin_edges[i]) & (x_data < bin_edges[i+1])
        if m.sum() >= 5:
            medians.append(np.median(y_data[m]))
            p16.append(np.percentile(y_data[m], 16))
            p84.append(np.percentile(y_data[m], 84))
        else:
            medians.append(np.nan)
            p16.append(np.nan)
            p84.append(np.nan)

    medians, p16, p84 = np.array(medians), np.array(p16), np.array(p84)
    good = np.isfinite(medians)

    # 4. 绘制趋势线
    ax_main.fill_between(bin_centers[good], p16[good], p84[good], 
                         color="#c0392b", alpha=0.25)
    ax_main.plot(bin_centers[good], medians[good], color="#c0392b", lw=1.5)

    # 主图坐标轴设置
    ax_main.set_xlim(x_lo, x_hi)
    ax_main.set_ylim(0.6, 1.02)
    ax_main.set_xlabel(xlabel)
    ax_main.set_ylabel("Overlap")
    ax_main.set_title(title, fontsize=13, fontweight="bold")
    ax_main.grid(True, ls=":", alpha=0.5)

    # 5. 顶部直方图 (X轴分布)
    x_bins_hist = np.linspace(x_lo, x_hi, 40)
    ax_top.hist(x_data, bins=x_bins_hist, color="#4C72B0", alpha=0.6, edgecolor="white", lw=0.5)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=8)
    ax_top.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    ax_top.set_ylabel("Count", fontsize=9)
    ax_top.grid(True, axis="y", ls=":", alpha=0.5)

    # 6. 右侧直方图 (Y轴分布)
    y_bins_hist = np.linspace(0.6, 1.02, 40)
    ax_right.hist(y_data, bins=y_bins_hist, orientation="horizontal", 
                  color="#4C72B0", alpha=0.6, edgecolor="white", lw=0.5)
    ax_right.tick_params(axis="y", labelleft=False)
    ax_right.tick_params(axis="x", labelsize=8)
    ax_right.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    ax_right.set_xlabel("Count", fontsize=9)
    ax_right.grid(True, axis="x", ls=":", alpha=0.5)

    return sc

def main():
    metrics_path = Path("reconstruct_plots/evaluation_metrics.npz")
    if not metrics_path.exists():
        raise SystemExit(f"找不到 {metrics_path}")

    data = np.load(metrics_path)
    overlap = data["overlap"]
    window_snr = data["window_snr"]
    
    m1 = data["mass1"]
    m2 = data["mass2"]
    spin1z = data["spin1z"]
    spin2z = data["spin2z"]
    incl = data["inclination"]
    
    # 计算物理参数
    m_tot = m1 + m2
    q = m1 / m2 
    chi_eff = (m1 * spin1z + m2 * spin2z) / (m1 + m2)
    incl_deg = incl * 180.0 / np.pi

    # 过滤无效值
    valid = np.isfinite(overlap) & np.isfinite(window_snr) & np.isfinite(m_tot) & np.isfinite(q) & np.isfinite(chi_eff) & np.isfinite(incl_deg)
    ov = overlap[valid]
    snr = window_snr[valid]
    mt = m_tot[valid]
    qv = q[valid]
    chiv = chi_eff[valid]
    incv = incl_deg[valid]

    # 7. 创建 2x3 的外层画布 (第3列专门留给 Colorbar)
    fig = plt.figure(figsize=(15, 12))
    outer_gs = fig.add_gridspec(
        2, 3, 
        width_ratios=[1, 1, 0.04], # 前两列是图，第3列是很窄的 Colorbar
        wspace=0.25, hspace=0.25
    )

    # 横轴只显示对应的物理符号
    sc1 = plot_single_panel(fig, outer_gs[0, 0], mt, ov, snr, 
                            r"$M_{\rm tot}\ [M_\odot]$", "(a)")
    
    sc2 = plot_single_panel(fig, outer_gs[0, 1], qv, ov, snr, 
                            r"$q = m_1 / m_2$", "(b)")
    
    sc3 = plot_single_panel(fig, outer_gs[1, 0], chiv, ov, snr, 
                            r"$\chi_{\rm eff}$", "(c)")
    
    sc4 = plot_single_panel(fig, outer_gs[1, 1], incv, ov, snr, 
                            r"$\iota\ [\mathrm{deg}]$", "(d)")

    # 8. 添加统一的 Colorbar (使用截断后的深色 viridis)
    cbar_ax = fig.add_subplot(outer_gs[:, 2])
    cbar = fig.colorbar(sc1, cax=cbar_ax)
    cbar.set_label("Windowed SNR", rotation=270, labelpad=20, fontsize=14)
    cbar.ax.tick_params(labelsize=11)

    fig.savefig("overlap_vs_params_2x2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Plot saved: overlap_vs_params_2x2.png")

if __name__ == "__main__":
    main()
