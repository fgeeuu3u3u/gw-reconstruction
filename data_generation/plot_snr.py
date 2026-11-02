"""
plot_snr.py

SNR vs Windowed SNR，带密度着色、边际分布（刻度简洁、两轴一致）。

用法:
    python plot_snr.py -n 10000
"""


import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from tqdm import tqdm


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "mathtext.fontset": "cm",
})


def read_one(fp):
    try:
        with np.load(fp) as d:
            tgt = float(d["target_snr"])
            w = float(d.get("window_snr", np.nan))
        return tgt, w
    except Exception:
        return np.nan, np.nan


def _fmt_trim(x, pos=None):
    """去掉尾随零：0.05 -> '0.05'，0.100 -> '0.1'，0 -> '0'。"""
    if abs(x) < 1e-15:
        return "0"
    return f"{x:g}"


def _nice_ticks(lo, hi, nbins=3):
    """用 MaxNLocator 生成好看且不越界的刻度。nbins 越小，刻度越少。"""
    loc = MaxNLocator(nbins=nbins)
    raw = loc.tick_values(lo, hi)
    return raw[(raw >= lo - 1e-12) & (raw <= hi + 1e-12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="outputs/train/BBH")
    ap.add_argument("-n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="snr_vs_window.png")
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"no npz in {args.dir}")

    if args.n > 0 and args.n < len(files):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(files), size=args.n, replace=False)
        files = [files[i] for i in sorted(idx)]
        print(f"Random sample: {args.n} / {len(files)} (seed={args.seed})")
    else:
        print(f"Using all {len(files)} files")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(tqdm(ex.map(read_one, files), total=len(files), desc="Read"))

    snr = np.array([r[0] for r in results], dtype=np.float64)
    win = np.array([r[1] for r in results], dtype=np.float64)

    valid = np.isfinite(snr) & np.isfinite(win)
    s = snr[valid]
    w = win[valid]
    ratio = w / s

    print(f"\nN valid = {valid.sum()} / {len(files)}")
    print(f"SNR:          [{s.min():.4f}, {s.max():.4f}]   "
          f"mean = {s.mean():.4f}   std = {s.std():.4f}")
    print(f"Windowed SNR: [{w.min():.4f}, {w.max():.4f}]   "
          f"mean = {w.mean():.4f}   std = {w.std():.4f}")
    print(f"ratio: mean = {ratio.mean():.4f}   std = {ratio.std():.4f}   "
          f"median = {np.median(ratio):.4f}")
    print(f"window > SNR: {(w > s).sum()} / {len(s)}")

    # ================= 布局 =================
    fig = plt.figure(figsize=(10, 9))
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[4, 0.9, 0.12],
        height_ratios=[0.9, 4],
        wspace=0.04, hspace=0.04,
    )
    ax = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
    cax = fig.add_subplot(gs[1, 2])

    lo = 0.0
    hi = max(s.max(), w.max()) * 1.05
    bins = np.linspace(lo, hi, 60)

    # ================= 主图 =================
    hb = ax.hexbin(
        s, w,
        gridsize=60,
        cmap="Blues",
        mincnt=1,
        linewidths=0.2,
        edgecolors="white",
        extent=(lo, hi, lo, hi),
    )
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.6, alpha=0.85, label="y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("SNR")
    ax.set_ylabel("Windowed SNR")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, ls=":", alpha=0.4)

    cbar = fig.colorbar(hb, cax=cax)
    cbar.set_label("Count per hexagon", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    # ================= 统一密度上限 + 统一刻度 =================
    n_top, _ = np.histogram(s, bins=bins, density=True)
    n_right, _ = np.histogram(w, bins=bins, density=True)
    dens_max = float(max(n_top.max(), n_right.max())) * 1.05

    dens_ticks = _nice_ticks(0.0, dens_max, nbins=3)
    fmt = FuncFormatter(_fmt_trim)

    # ✨ 统一使用的莫兰迪深蓝色
    hist_color = "#4C72B0"

    # ================= 顶部直方图 =================
    ax_top.hist(
        s, bins=bins, density=True,
        color=hist_color, alpha=0.6,
        edgecolor="white", linewidth=0.5,
    )
    ax_top.set_ylim(0, dens_max)
    ax_top.set_yticks(dens_ticks)
    ax_top.yaxis.set_major_formatter(fmt)
    ax_top.set_ylabel("Density", fontsize=10)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=9)
    ax_top.grid(True, axis="y", ls=":", alpha=0.4)

    # ================= 右侧直方图 =================
    ax_right.hist(
        w, bins=bins, density=True, orientation="horizontal",
        color=hist_color, alpha=0.6,
        edgecolor="white", linewidth=0.5,
    )
    ax_right.set_xlim(0, dens_max)
    ax_right.set_xticks(dens_ticks)
    ax_right.xaxis.set_major_formatter(fmt)
    ax_right.set_xlabel("Density", fontsize=10)
    ax_right.tick_params(axis="y", labelleft=False)
    ax_right.tick_params(axis="x", labelsize=9)
    ax_right.grid(True, axis="x", ls=":", alpha=0.4)

    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved: {args.out}")
    print(f"density ticks: {', '.join(_fmt_trim(t) for t in dens_ticks)}")


if __name__ == "__main__":
    main()
