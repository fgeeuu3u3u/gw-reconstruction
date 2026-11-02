import io
import contextlib
import numpy as np
import torch
import warnings
from pathlib import Path
from gwpy.timeseries import TimeSeries
from whitening import whiten_strain_signal_noise
from qtam import SingleQTransform

warnings.filterwarnings("ignore")

# ============================================================
# 配置
# ============================================================
BASE_DIR = Path(".")
OUTPUT_DIR = BASE_DIR / "real_tf_data_standard"
OUTPUT_DIR.mkdir(exist_ok=True)

FS = 4096
F_LOW = 20.0
F_HIGH = 400.0
CROP_SEC = 0.5
FFT_LENGTH = 0.5
LONG_DURATION = 32.0 

Q_VALUE = 18.0  
FRANGE = [20.0, 400.0]
NUM_FREQ = 64
NUM_TIME = 160
T_BEFORE = 0.3
T_AFTER = 0.1

EVENTS = [
    "GW231123_135430", "GW231028_153006", "GW230704_212616",
    "GW231005_021030", "GW230922_040658", "GW231001_140220",
    "GW230814_061920", "GW230601_224134", "GW230819_171910",
    "GW230708_230935", "GW231102_071736",
]

def main():
    torch.set_num_threads(1)
    qt = SingleQTransform(
        duration=1.0, sample_rate=FS,
        q=Q_VALUE, frange=FRANGE,
        logf=True, num_freq=NUM_FREQ, eps=0
    ).double()

    for name in EVENTS:
        print(f"Processing {name}...")
        strain_file = BASE_DIR / f"{name}_H1_strain.npz"
        
        if not strain_file.exists():
            print(f"  ⏭ 跳过 {name}: strain 文件不存在")
            continue

        try:
            # 1. 读取真实原始数据
            d = np.load(strain_file)
            strain_raw = d["strain"].astype(np.float64).ravel()
            merger_time = float(d["merger_time"])
            gps = float(d["gps"])
            n_samples = len(strain_raw)
            
            # 2. 下载 32 秒数据估算 ASD
            print(f"  -> Downloading {LONG_DURATION}s long segment for ASD estimation...")
            long_start = gps - LONG_DURATION / 2
            long_end = gps + LONG_DURATION / 2
            ts_long = TimeSeries.fetch_open_data("H1", long_start, long_end, sample_rate=FS)
            asd = ts_long.asd(fftlength=FFT_LENGTH, method="median")
            
            # 3. 白化真实数据
            strain_w, _, _, fs_out = whiten_strain_signal_noise(
                strain=strain_raw,
                signal=np.zeros_like(strain_raw),
                noise=np.zeros_like(strain_raw),
                fs=FS,
                asd_value=asd.value,
                asd_freqs=asd.frequencies.value,
                fmin=F_LOW, fmax=F_HIGH,
                fftlength=FFT_LENGTH, crop_sec=CROP_SEC
            )

            # 4. 统一缩放因子
            scale = float(np.max(np.abs(strain_w)))
            if scale <= 0: scale = 1.0
            strain_norm = strain_w / scale

            L_crop = len(strain_norm) / FS
            merger_in_crop = merger_time - CROP_SEC
            
            # 5. Q Transform 获取时频图
            def get_tf(x):
                seg = torch.tensor(x, dtype=torch.float64).unsqueeze(0)
                with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                    out = qt(seg, normalize=False, energy_mode=True, phase_mode=True,
                             polar_mode=True, complex_mode=False, am_mode=True,
                             num_time=NUM_TIME).cpu()
                out = np.squeeze(out.numpy())
                return out[0], out[1]

            amp_str, phase_str = get_tf(strain_norm)

            # 6. 截取目标时间窗口
            times_full = np.linspace(0, L_crop, NUM_TIME, endpoint=False)
            t_min = merger_in_crop - T_BEFORE
            t_max = merger_in_crop + T_AFTER
            mask = (times_full >= t_min) & (times_full <= t_max)
            times_rel = times_full[mask] - merger_in_crop

            # 7. 保存数据
            save = {
                "times_rel": times_rel.astype(np.float32),
                "merger_in_crop": np.float32(merger_in_crop),
                "fs": np.float32(fs_out),
                "td_scale": np.float32(scale),
                "amp_strain": amp_str[:, mask].astype(np.float32),
                "phase_strain": phase_str[:, mask].astype(np.float32),
            }
            np.savez_compressed(OUTPUT_DIR / f"{name}_tf.npz", **save)
            print(f"  ✓ 数据已保存")

        except Exception as e:
            print(f"失败: {e}")

if __name__ == "__main__":
    main()
