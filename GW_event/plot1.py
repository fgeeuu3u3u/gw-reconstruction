import io
import contextlib
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from scipy.signal import correlate
from qtam import SingleQTransform
from model import AmpNet, PhaseNet
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 加载训练权重
# ============================================================
CKPT_STAGE1 = "runs/stage1/amp_model.pt"
CKPT_STAGE2 = "runs/stage2/phase_model.pt"

FS = 4096.0
Q_VALUE = 18.0  
FRANGE = [20.0, 400.0]
NUM_FREQ = 64
NUM_TIME = 160

T_BEFORE = 0.3
T_AFTER = 0.1

TF_DIR = Path("real_tf_data_standard")
TEMPLATE_DIR = Path("whitened_templates")  
OUT_DIR = Path("plot")
OUT_DIR.mkdir(exist_ok=True)


def load_models(device):
    c1 = torch.load(CKPT_STAGE1, map_location=device)
    amp_net = AmpNet(c1["base"], c1["size"], c1["beta"]).to(device)
    amp_net.load_state_dict(c1["model"])
    amp_net.eval()

    c2 = torch.load(CKPT_STAGE2, map_location=device)
    phase_net = PhaseNet(c2["base"]).to(device)
    phase_net.load_state_dict(c2["model"])
    phase_net.eval()
    return amp_net, phase_net


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    amp_net, phase_net = load_models(device)
    
    qt = SingleQTransform(
        duration=1.0, sample_rate=FS,
        q=Q_VALUE, frange=FRANGE,
        logf=True, num_freq=NUM_FREQ, eps=0
    ).double().to(device)

    files = sorted(TF_DIR.glob("*_tf.npz"))
    print(f"\nEvaluating {len(files)} real events...")
    
    for f in tqdm(files, desc="Reconstruct"):
        event_name = f.stem.replace("_tf", "")
        d = np.load(f)
        
        # 1. 读取输入数据
        amp_str = d["amp_strain"]
        phase_str = d["phase_strain"]
        merger_in_crop = float(d["merger_in_crop"])
        td_scale = float(d["td_scale"])

        # 2. 网络推理
        amp_t = torch.tensor(amp_str, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        sin_t = torch.tensor(np.sin(phase_str), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        cos_t = torch.tensor(np.cos(phase_str), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            amp_pred = amp_net(amp_t)
            amp_mask = torch.sigmoid(20.0 * (amp_pred - amp_pred.mean()))
            sin_p, cos_p = phase_net(amp_mask, sin_t, cos_t)
            phase_pred = torch.atan2(sin_p, cos_p)

        # 3. 补零放回 1 秒长的时频图中，用于逆变换
        full_amp_pred = torch.zeros((1, 1, 1, NUM_FREQ, NUM_TIME), dtype=torch.float64).to(device)
        full_pha_pred = torch.zeros_like(full_amp_pred)
        full_amp_in = torch.zeros_like(full_amp_pred)
        full_pha_in = torch.zeros_like(full_amp_pred)

        times_full = np.linspace(0, 1.0, NUM_TIME, endpoint=False)
        t_min = merger_in_crop - T_BEFORE
        t_max = merger_in_crop + T_AFTER
        mask_tf = (times_full >= t_min) & (times_full <= t_max)

        full_amp_pred[0, 0, 0, :, mask_tf] = amp_pred.squeeze().to(torch.float64)
        full_pha_pred[0, 0, 0, :, mask_tf] = phase_pred.squeeze().to(torch.float64)
        
        full_amp_in[0, 0, 0, :, mask_tf] = torch.tensor(amp_str, dtype=torch.float64).to(device)
        full_pha_in[0, 0, 0, :, mask_tf] = torch.tensor(phase_str, dtype=torch.float64).to(device)

        # 4. 逆 QTAM 变换
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            inv_pred = qt.invert_qtransform(
                torch.cat([full_amp_pred, full_pha_pred], dim=2),
                idx=None, energy_mode=True, phase_mode=True,
                polar_mode=True, complex_mode=False, am_mode=True)
            inv_input = qt.invert_qtransform(
                torch.cat([full_amp_in, full_pha_in], dim=2),
                idx=None, energy_mode=True, phase_mode=True,
                polar_mode=True, complex_mode=False, am_mode=True)

        wave_pred = inv_pred[0][0].cpu().numpy() * td_scale
        wave_input = inv_input[0][0].cpu().numpy() * td_scale

        # 5. 截取目标时间窗口 (-0.3s 到 +0.1s)
        min_len = min(len(wave_input), len(wave_pred))
        wave_input = wave_input[:min_len]
        wave_pred = wave_pred[:min_len]

        time_axis = np.arange(min_len) / FS
        window_mask = (time_axis >= t_min) & (time_axis <= t_max)
        
        wave_input_win = wave_input[window_mask]
        wave_pred_win = wave_pred[window_mask]
        time_win = time_axis[window_mask] - merger_in_crop

        # =========================================================
        # 6. 加载官方模板并计算重叠度 (包含自动翻转)
        # =========================================================
        template_file = TEMPLATE_DIR / f"{event_name}_template.npz"
        template_win = None
        best_overlap = 0.0
        best_lag = 0
        
        if template_file.exists():
            t_data = np.load(template_file)
            template_win = t_data["template_win"]
            
            min_t_len = min(len(wave_pred_win), len(template_win))
            wp = wave_pred_win[:min_t_len]
            tw = template_win[:min_t_len]
            
            # 计算互相关
            corr = correlate(wp, tw, mode='full')
            lags = np.arange(-len(tw) + 1, len(wp))
            best_lag = lags[np.argmax(np.abs(corr))]
            
            # 根据最佳延迟平移模板
            if best_lag > 0:
                tw_shifted = np.pad(tw, (best_lag, 0), mode='constant')[:len(tw)]
            elif best_lag < 0:
                tw_shifted = np.pad(tw, (0, -best_lag), mode='constant')[-best_lag:]
            else:
                tw_shifted = tw
            
            # 计算点乘
            dot = np.sum(wp * tw_shifted)
            
            if dot < 0:
                tw_shifted = -tw_shifted
                dot = -dot
                print(f"[{event_name}] 检测到反相，已自动翻转模板！")
                
            norm_pred = np.sqrt(np.sum(wp ** 2))
            norm_temp = np.sqrt(np.sum(tw_shifted ** 2))
            best_overlap = dot / (norm_pred * norm_temp + 1e-12)
            
            print(f"[{event_name}] Max Overlap: {best_overlap:.4f} (延迟 {best_lag} 点)")
            
            template_win = tw_shifted
        else:
            print(f"[{event_name}] 未找到官方模板文件，无法计算 Overlap")

        # 7. 绘图
        plt.style.use('default')
        plt.rcParams['axes.grid'] = False
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 3)

        # 上排：时域波形
        ax_time = fig.add_subplot(gs[0, :])
        ax_time.plot(time_win, wave_input_win, color='gray', alpha=0.5, label='Input Data')
        ax_time.plot(time_win, wave_pred_win, color='#c0392b', lw=1.5, label='Reconstructed')
        
        # template_win 已经翻转，同相
        if template_win is not None:
            scaled_template = template_win / (np.max(np.abs(template_win)) + 1e-12) * np.max(np.abs(wave_pred_win))
            ax_time.plot(time_win[:len(scaled_template)], scaled_template, color='#2980b9', lw=1.5, alpha=0.8, label='PE Template')
            
        ax_time.axvline(0, color='blue', linestyle='--', alpha=0.5)
        ax_time.set_xlim(-T_BEFORE, T_AFTER)
        ax_time.set_title(f"{event_name} | Overlap: {best_overlap:.4f}")
        ax_time.set_xlabel("Time relative to merger (s)")
        ax_time.legend(loc="upper left")
        ax_time.grid(False)

        # 下排左侧：预测振幅 
        ax_amp_pred = fig.add_subplot(gs[1, 0])
        im1 = ax_amp_pred.imshow(amp_pred.squeeze().cpu().numpy(), origin='lower', aspect='auto', cmap='inferno')
        ax_amp_pred.set_title("Predicted Amplitude")
        fig.colorbar(im1, ax=ax_amp_pred, fraction=0.046, pad=0.02)
        ax_amp_pred.grid(False)

        # 下排中间：预测相位
        ax_pha_pred = fig.add_subplot(gs[1, 1])
        im2 = ax_pha_pred.imshow(phase_pred.squeeze().cpu().numpy(), origin='lower', aspect='auto', cmap='twilight', vmin=-np.pi, vmax=np.pi)
        ax_pha_pred.set_title("Predicted Phase")
        fig.colorbar(im2, ax=ax_pha_pred, fraction=0.046, pad=0.02)
        ax_pha_pred.grid(False)

        # 下排右侧：输入含噪振幅
        ax_amp_in = fig.add_subplot(gs[1, 2])
        im3 = ax_amp_in.imshow(amp_str, origin='lower', aspect='auto', cmap='inferno')
        ax_amp_in.set_title("Input Amplitude")
        fig.colorbar(im3, ax=ax_amp_in, fraction=0.046, pad=0.02)
        ax_amp_in.grid(False)

        fig.tight_layout()
        out_png = OUT_DIR / f"{event_name}_reconstruction.png"
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
    print(f"\n✅ 所有重建图像已保存至: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
