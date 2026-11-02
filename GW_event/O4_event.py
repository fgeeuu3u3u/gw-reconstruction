'''
python O4_event.py

'''

import warnings
import numpy as np
from pathlib import Path
from gwpy.timeseries import TimeSeries
from pesummary.io import read

# 屏蔽 pesummary 和 gwpy 的无用警告
warnings.filterwarnings("ignore")

# ============================================================
# 配置
# ============================================================
PE_DIR = Path("模板参数")
OUTPUT_DIR = Path(".")
OUTPUT_DIR.mkdir(exist_ok=True)

EVENTS = [
    "GW231123_135430", "GW231028_153006", "GW230704_212616",
    "GW231005_021030", "GW230922_040658", "GW231001_140220",
    "GW230814_061920", "GW230601_224134", "GW230819_171910",
    "GW230708_230935", "GW231102_071736",
]

def main():
    for name in EVENTS:
        print(f"\n================ 处理 {name} ================")
        
        # 1. 寻找对应的 PE 文件
        pe_files = list(PE_DIR.glob(f"*{name}*PEDataRelease.hdf5"))
        if not pe_files:
            print(f"  ⏭ 跳过: 未找到 {name} 的 PE 文件")
            continue
        pe_file = pe_files[0]
        
        try:
            # 2. 读取 PE 文件并提取 H1_time (直接指定 SEOBNRv5PHM)
            print(f"  正在从 PE 文件读取精确时间...")
            data = read(pe_file)
            posterior = data.samples_dict["C00:SEOBNRv5PHM"]
            
            maxL_idx = int(np.argmax(posterior["log_likelihood"]))
            
            # 提取精确时间
            h1_time = float(posterior["H1_time"][maxL_idx])
            geocent_time = float(posterior["geocent_time"][maxL_idx])
            print(f"  -> 精确 H1_time: {h1_time:.6f}")
            print(f"  -> 精确 geocent_time: {geocent_time:.6f}")
            
            # 3. 计算下载起止时间 (合并点固定在 1.0s)
            merger_time = 1.0
            start_time = h1_time - merger_time
            end_time = start_time + 2.0
            
            # 4. 下载 H1 真实应变数据
            print(f"  -> 正在从 GWOSC 下载数据: {start_time:.2f} 到 {end_time:.2f}...")
            strain = TimeSeries.fetch_open_data('H1', start_time, end_time, sample_rate=4096, timeout=120)
            
            # 5. 保存数据
            out_file = OUTPUT_DIR / f"strain/{name}_H1_strain.npz"
            np.savez(
                out_file,
                strain=strain.value,
                fs=4096,
                gps=h1_time,              # 保存绝对 H1 合并时间
                start_time=start_time,
                merger_time=merger_time   # 固定为 1.0
            )
            print(f"  ✅ 下载并保存成功: {out_file.name}")
            print(f"     数组长度: {len(strain.value)}，合并点位于第 {int(merger_time * 4096)} 个采样点")
            
        except KeyError:
            print(f"  ❌ 失败: {name} 的 PE 文件中没有 C00:SEOBNRv5PHM 模型")
        except Exception as e:
            print(f"  ❌ 失败: {e}")

if __name__ == "__main__":
    main()
