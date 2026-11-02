import numpy as np
from pathlib import Path
from gwpy.timeseries import TimeSeries
from pesummary.io import read
from whitening import whiten_strain_signal_noise
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 配置
# ============================================================
PE_DIR = Path("模板参数")
OUT_DIR = Path("whitened_templates")
OUT_DIR.mkdir(exist_ok=True)

FS = 4096.0
LONG_DURATION = 32.0
FFT_LENGTH = 0.5
CROP_SEC = 0.5
F_LOW = 20.0
F_HIGH = 400.0
T_BEFORE = 0.3
T_AFTER = 0.1

EVENTS = [
    "GW231123_135430", "GW231028_153006", "GW230704_212616",
    "GW231005_021030", "GW230922_040658", "GW231001_140220",
    "GW230814_061920", "GW230601_224134", "GW230819_171910",
    "GW230708_230935", "GW231102_071736",
]

def main():
    for name in EVENTS:
        print(f"\n================ 处理 {name} ================")
        
        pe_files = list(PE_DIR.glob(f"*{name}*PEDataRelease.hdf5"))
        if not pe_files:
            print(f"  ⏭ 跳过: 未找到 PE 文件")
            continue
        pe_file = pe_files[0]

        try:
            # 1. 读取 PE 文件，获取精确的 H1_time
            data = read(pe_file)
            posterior = data.samples_dict["C00:SEOBNRv5PHM"]
            maxL_idx = int(np.argmax(posterior["log_likelihood"]))
            h1_time = float(posterior["H1_time"][maxL_idx])
            print(f"  -> 精确 H1_time: {h1_time:.4f}")

            # 2. 下载 32 秒数据计算 ASD
            print("  -> 正在下载数据估算 ASD...")
            long_start = h1_time - LONG_DURATION / 2
            long_end = h1_time + LONG_DURATION / 2
            ts_long = TimeSeries.fetch_open_data("H1", long_start, long_end, sample_rate=FS)
            asd = ts_long.asd(fftlength=FFT_LENGTH, method="median")

            # 3. 生成理论模板并放入 2 秒长的全零数组
            print("  -> 正在生成并对齐理论模板...")
            n_samples = int(2.0 * FS)
            template_raw = np.zeros(n_samples)
            
            template_ts = posterior.maxL_td_waveform(
                approximant="SEOBNRv5PHM",
                delta_t=1.0/FS,
                f_low=F_LOW,
                f_ref=F_LOW,
                project="H1"
            )
            t_abs = template_ts.times.value
            t_vals = template_ts.value

            # 对齐到 2s 数组的中心点 (1.0s 处)
            idx_in_t = np.argmin(np.abs(t_abs - h1_time))
            target_idx = int(1.0 * FS)
            
            shift = target_idx - idx_in_t
            start_i = max(0, -shift)
            end_i = min(len(t_vals), n_samples - shift)
            if end_i > start_i:
                template_raw[start_i + shift: end_i + shift] = t_vals[start_i:end_i]

            # 4. 白化模板
            print("  -> 正在进行白化处理...")
            _, template_w, _, fs_out = whiten_strain_signal_noise(
                strain=np.zeros_like(template_raw),
                signal=template_raw,
                noise=np.zeros_like(template_raw),
                fs=FS,
                asd_value=asd.value,
                asd_freqs=asd.frequencies.value,
                fmin=F_LOW, fmax=F_HIGH,
                fftlength=FFT_LENGTH, crop_sec=CROP_SEC
            )

            # 5. 截取目标窗口并保存
            time_axis = np.arange(len(template_w)) / fs_out
            merger_in_crop = 1.0 - CROP_SEC
            t_min = merger_in_crop - T_BEFORE
            t_max = merger_in_crop + T_AFTER
            
            window_mask = (time_axis >= t_min) & (time_axis <= t_max)
            template_win = template_w[window_mask]
            time_win = time_axis[window_mask] - merger_in_crop

            out_file = OUT_DIR / f"{name}_template.npz"
            np.savez_compressed(
                out_file,
                time_win=time_win.astype(np.float32),
                template_win=template_win.astype(np.float32),
                h1_time=np.float32(h1_time)
            )
            print(f"  ✅ 已保存: {out_file.name}")

        except Exception as e:
            print(f"  ❌ 失败: {e}")

    print(f"\n✅ 所有模板文件已保存至: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
