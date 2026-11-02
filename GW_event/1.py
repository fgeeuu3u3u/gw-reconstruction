import io
import contextlib
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import correlate, find_peaks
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

    event_name = "GW231123_135430"
    f = TF_DIR / f"{event_name}_tf.npz"
    
    if not f.exists():
        print(f"找不到文件 {f}")
        return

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

    # 3. 逆 QTAM 变换 (生成预测波形)
    full_amp_pred = torch.zeros((1, 1, 1, NUM_FREQ, NUM_TIME), dtype=torch.float64).to(device)
    full_pha_pred = torch.zeros_like(full_amp_pred)
    times_full = np.linspace(0, 1.0, NUM_TIME, endpoint=False)
    t_min = merger_in_crop - T_BEFORE
    t_max = merger_in_crop + T_AFTER
    mask_tf = (times_full >= t_min) & (times_full <= t_max)

    full_amp_pred[0, 0, 0, :, mask_tf] = amp_pred.squeeze().to(torch.float64)
    full_pha_pred[0, 0, 0, :, mask_tf] = phase_pred.squeeze().to(torch.float64)

    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        inv_pred = qt.invert_qtransform(
            torch.cat([full_amp_pred, full_pha_pred], dim=2),
            idx=None, energy_mode=True, phase_mode=True,
            polar_mode=True, complex_mode=False, am_mode=True)

    wave_pred = inv_pred[0][0].cpu().numpy() * td_scale
    time_axis = np.arange(len(wave_pred)) / FS
    window_mask = (time_axis >= t_min) & (time_axis <= t_max)
    wave_pred_win = wave_pred[window_mask]
    time_win = time_axis[window_mask] - merger_in_crop

    # 4. 处理模板并计算 2D 相位
    template_file = TEMPLATE_DIR / f"{event_name}_template.npz"
    t_data = np.load(template_file)
    template_win = t_data["template_win"]
    
    min_t_len = min(len(wave_pred_win), len(template_win))
    wp = wave_pred_win[:min_t_len]
    tw = template_win[:min_t_len]
    corr = correlate(wp, tw, mode='full')
    best_lag = np.arange(-len(tw) + 1, len(wp))[np.argmax(np.abs(corr))]
    if best_lag > 0:
        tw_shifted = np.pad(tw, (best_lag, 0), mode='constant')[:len(tw)]
    elif best_lag < 0:
        tw_shifted = np.pad(tw, (0, -best_lag), mode='constant')[-best_lag:]
    else:
        tw_shifted = tw
        
    dot = np.sum(wp * tw_shifted)
    if dot < 0:
        tw_shifted = -tw_shifted
        
    best_overlap = np.abs(dot) / (np.sqrt(np.sum(wp ** 2)) * np.sqrt(np.sum(tw_shifted ** 2)) + 1e-12)
    template_norm = tw_shifted / (np.max(np.abs(tw_shifted)) + 1e-12) * np.max(np.abs(wave_pred_win))

    temp_seq = np.zeros_like(wave_pred)
    temp_seq[window_mask] = tw_shifted
    seg = torch.tensor(temp_seq, dtype=torch.float64).unsqueeze(0)
    
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        out_temp = qt(seg, normalize=False, energy_mode=True, phase_mode=True,
                      polar_mode=True, complex_mode=False, am_mode=True, num_time=NUM_TIME).cpu()
    out_temp = np.squeeze(out_temp.numpy())
    amp_temp_2d, pha_temp_2d = out_temp[0], out_temp[1]
    
    pha_temp_mask = pha_temp_2d[:, mask_tf]
    pha_pred_mask = phase_pred.squeeze().cpu().numpy()
    amp_pred_mask = amp_pred.squeeze().cpu().numpy()

    phase_error = pha_pred_mask - pha_temp_mask
    phase_error = (phase_error + np.pi) % (2 * np.pi) - np.pi 

    # ============================================================
    # 5. 绘图 (共享X轴 + 画中画放大)
    # ============================================================
    plt.style.use('default')
    plt.rcParams['axes.grid'] = False
    
    fig, (ax_time, ax_pha_err) = plt.subplots(2, 1, figsize=(12, 10), 
                                               gridspec_kw={'height_ratios': [1.2, 1], 'hspace': 0.15}, 
                                               sharex=True)

    # ----------------- 上排：时域波形 -----------------
    ax_time.plot(time_win, wave_pred_win, color='#c0392b', lw=1.5, label='Reconstructed')
    ax_time.plot(time_win, template_norm, color='#2980b9', lw=1.5, alpha=0.8, label='PE Template')
    
    ax_time.axvline(0, color='black', linestyle='--', alpha=0.8)
    ax_time.set_xlim(-T_BEFORE, T_AFTER)
    # 收紧 Y 轴，去掉不必要的空白
    ax_time.set_ylim(-0.6, 0.6) 
    ax_time.set_ylabel("Strain (Whiten Scale)", fontsize=12)
    ax_time.legend(loc="upper left")
    ax_time.grid(False)

    # 画中画 (Inset): 移动到左下角
    ax_inset = ax_time.inset_axes([0.05, 0.1, 0.35, 0.45]) 
    ax_inset.plot(time_win, wave_pred_win, color='#c0392b', lw=2)
    ax_inset.plot(time_win, template_norm, color='#2980b9', lw=2)
    
    peaks_pred, _ = find_peaks(wave_pred_win, height=0.1)
    peaks_temp, _ = find_peaks(template_norm, height=0.1)
    valid_pred = peaks_pred[(time_win[peaks_pred] > -0.03) & (time_win[peaks_pred] < 0.03)]
    valid_temp = peaks_temp[(time_win[peaks_temp] > -0.03) & (time_win[peaks_temp] < 0.03)]
    
    mean_shift_ms = 0.0
    if len(valid_pred) > 0 and len(valid_temp) > 0:
        min_peaks = min(len(valid_pred), len(valid_temp))
        time_diffs = np.abs(time_win[valid_pred[:min_peaks]] - time_win[valid_temp[:min_peaks]])
        mean_shift_ms = np.mean(time_diffs) * 1000
        
        for i in range(min_peaks):
            t_pred = time_win[valid_pred[i]]
            t_temp = time_win[valid_temp[i]]
            ax_inset.axvline(t_pred, color='#c0392b', linestyle=':', alpha=0.7)
            ax_inset.axvline(t_temp, color='#2980b9', linestyle=':', alpha=0.7)
            ax_inset.fill_betweenx([-0.5, 0.5], t_pred, t_temp, color='gray', alpha=0.2)
            
    ax_inset.axvline(0, color='black', linestyle='--', alpha=0.5)
    ax_inset.set_xlim(-0.03, 0.03)
    ax_inset.set_ylim(-0.6, 0.6)
    ax_inset.tick_params(labelsize=10)
    ax_inset.set_title(f"Zoom-in (~{mean_shift_ms:.1f} ms shift)", fontsize=10)
    ax_inset.grid(False)
    
    ax_time.indicate_inset_zoom(ax_inset, edgecolor="gray", alpha=0.5)
    ax_time.set_title(f"{event_name} | Overlap: {best_overlap:.4f}", fontsize=14)

    # ----------------- 下排：相位残差图 -----------------
    extent_tf = [time_win[0], time_win[-1], FRANGE[0], FRANGE[1]]
    
    # 🔥 关键修复：改用 10% 最大能量作为阈值，这样能框出完整的信号区域，不再是一片空白
    mask_energy = amp_pred_mask > (np.max(amp_pred_mask) * 0.1)
    error_plot = np.copy(phase_error)
    error_plot[~mask_energy] = np.nan 
    
    # 🔥 为了让 3ms 的微小相位差更显眼，将色标范围限制在 [-1.5, 1.5]
    im2 = ax_pha_err.imshow(error_plot, origin='lower', aspect='auto', 
                            cmap='bwr', vmin=-1.5, vmax=1.5, extent=extent_tf)
    ax_pha_err.set_yscale('log')
    ax_pha_err.set_xlabel("Time relative to merger (s)", fontsize=12)
    ax_pha_err.set_ylabel("Frequency (Hz)", fontsize=12)
    ax_pha_err.set_title(r"Phase Difference", fontsize=12)
    
    cbar = fig.colorbar(im2, ax=ax_pha_err, fraction=0.046, pad=0.02)
    cbar.set_label("Phase Diff (rad)", fontsize=12)
    
    ax_pha_err.grid(False)

    fig.tight_layout()
    out_png = OUT_DIR / f"{event_name}_inset_phase_error_final.png"
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"\n✅ 完美图像已保存至: {out_png}")

if __name__ == "__main__":
    main()
