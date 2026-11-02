import numpy as np
import matplotlib.pyplot as plt
from gwpy.table import EventTable
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. 从官方 HDF5 文件中查询 H1 信噪比
# ============================================================
summary_path = 'IGWN-GWTC4p1-18965dda8_5-SearchSummaryTable.hdf5'

# 你的 11 个事件
events = [
    "GW230601_224134", "GW230704_212616", "GW230708_230935",
    "GW230814_061920", "GW230819_171910", "GW230922_040658",
    "GW231001_140220", "GW231005_021030", "GW231028_153006",
    "GW231102_071736", "GW231123_135430"
]

# 对应的最大重叠度 (你模型跑出来的结果)
overlaps = [
    0.9000, 0.6699, 0.9196, 0.9080, 0.9190, 0.8601, 
    0.7488, 0.5866, 0.9656, 0.9630, 0.7173
]

print("正在读取官方 HDF5 文件并查询 H1 信噪比...")
cwb_table = EventTable.read(summary_path, path='CWB')
gstlal_table = EventTable.read(summary_path, path='gstlal')
pycbc_table = EventTable.read(summary_path, path='pycbc')

h1_snrs = []
for event in events:
    found_snr = np.nan
    
    # 按照优先级查找：CWB -> gstlal -> pycbc
    for table in [cwb_table, gstlal_table, pycbc_table]:
        row = table[table['gw_name'] == event]
        if len(row) > 0:
            snr_h1 = row['snr_H1'][0]
            # 如果查到了真实的数值（非 NaN），就使用它
            if not np.isnan(snr_h1):
                found_snr = snr_h1
                break
                
    h1_snrs.append(found_snr)
    print(f"{event:<18} -> H1 SNR: {found_snr:.2f}")

# 将 H1 信噪比转为 numpy 数组，并对可能缺失的 nan 进行兜底处理
h1_snrs = np.array(h1_snrs)
if np.any(np.isnan(h1_snrs)):
    print("注意：有事件的 H1 信噪比缺失 (NaN)，在绘图中将用 0 表示。")
    plot_snrs = np.nan_to_num(h1_snrs, nan=0.0)
else:
    plot_snrs = h1_snrs

# ============================================================
# 2. 绘图 (使用真实的 H1 信噪比)
# ============================================================
plt.style.use('default')
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'

fig, ax = plt.subplots(figsize=(12, 6))


# 绘制散点图
scatter = ax.scatter(
    range(len(events)), overlaps, 
    c=plot_snrs, cmap='plasma',
    s=200,  # 🔥 核心修改：设置散点大小为 200，让点变得非常显眼饱满
    edgecolors='black', linewidths=1.2, zorder=3
)

# 添加一条 0.8 的参考虚线
ax.axhline(y=0.8, color='gray', linestyle=':', linewidth=2, label='Overlap = 0.8')

# 设置 X 轴
ax.set_xticks(range(len(events)))
ax.set_xticklabels(events, rotation=45, ha='right', fontsize=11)

# 设置 Y 轴和标题
ax.set_ylabel("Overlap", fontsize=14)
ax.set_ylim(0.5, 1.05) 

# 添加颜色条 (Colorbar)
cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
cbar.set_label("H1 Detector SNR", fontsize=14)


plt.tight_layout()
out_png = "overlap_vs_h1_snr_scatter.png"
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.show()
print(f"\n✅ 散点图已保存至: {out_png}")
