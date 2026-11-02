'''
python train.py --mode train1

python train.py --mode train2

python train.py --mode eval1

python train.py --mode eval2

python train.py --mode infer
'''


import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import AmpNet, PhaseNet


class QTAMDataset(Dataset):
    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with np.load(self.files[idx], allow_pickle=True) as d:
            amp_n = np.maximum(d["amp_strain"].astype(np.float32), 0.0)
            ph_n = d["phase_strain"].astype(np.float32)
            amp_c = np.maximum(d["amp_signal"].astype(np.float32), 0.0)
            ph_c = d["phase_signal"].astype(np.float32)

        x = np.stack([amp_n, np.sin(ph_n), np.cos(ph_n)], axis=0)
        y = np.stack([amp_c, np.sin(ph_c), np.cos(ph_c)], axis=0)
        return torch.from_numpy(x), torch.from_numpy(y)


def get_amp_mask(amp_pred, k=10.0):
    mean_val = amp_pred.mean(dim=(2, 3), keepdim=True)
    return torch.sigmoid(2 * k * (amp_pred - mean_val))


def phase_loss(sin_p, cos_p, sin_c, cos_c, weight):
    dot = sin_p * sin_c + cos_p * cos_c
    return (weight * (1.0 - dot)).mean()


def train_stage1(model, train_loader, val_loader, cfg, device):
    opt = torch.optim.AdamW(
        model.parameters(), 
        lr=cfg["training"]["lr"], 
        weight_decay=cfg["training"]["weight_decay"]
    )
    
    sched_cfg = cfg["training"].get("scheduler", {})
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", 
        patience=sched_cfg.get("lr_patience", 8), 
        factor=sched_cfg.get("factor", 0.5), 
        min_lr=sched_cfg.get("min_lr", 1e-6)
    )
    
    ckpt_path = Path(cfg["stage1"]["ckpt_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = cfg["stage1"]["epochs"]
    best_val, wait = float("inf"), 0
    
    for ep in range(1, epochs + 1):
        model.train()
        train_loss, total_train_pixels = 0.0, 0
        
        for x, y in tqdm(train_loader, desc=f"Train S1 {ep}/{epochs}"):
            x, y = x.to(device), y.to(device)
            amp_noisy, amp_clean = x[:, 0:1], y[:, 0:1]
            
            opt.zero_grad()
            mask_pred = model.get_mask(amp_noisy)
            
            with torch.no_grad():
                ideal_mask = amp_clean / (amp_noisy + 1e-6)
                ideal_mask = torch.clamp(ideal_mask, 0.0, model.mask_beta)
            
            loss = F.l1_loss(mask_pred, ideal_mask)
            loss.backward()
            
            if cfg["training"]["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            opt.step()
            
            train_loss += F.l1_loss(mask_pred, ideal_mask, reduction="sum").item()
            total_train_pixels += mask_pred.numel()

        train_loss /= total_train_pixels

        model.eval()
        val_loss, total_val_pixels = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                amp_noisy, amp_clean = x[:, 0:1], y[:, 0:1]
                
                mask_pred = model.get_mask(amp_noisy)
                ideal_mask = amp_clean / (amp_noisy + 1e-6)
                ideal_mask = torch.clamp(ideal_mask, 0.0, model.mask_beta)
                
                val_loss += F.l1_loss(mask_pred, ideal_mask, reduction="sum").item()
                total_val_pixels += mask_pred.numel()
                
        val_loss /= total_val_pixels
        sched.step(val_loss)
        current_lr = opt.param_groups[0]['lr']
        
        print(f"Epoch {ep}: Train L1 = {train_loss:.6f} | Val L1 = {val_loss:.6f} | lr = {current_lr:.2e}")

        if val_loss < best_val:
            best_val, wait = val_loss, 0
            torch.save({
                "model": model.state_dict(), 
                "base": cfg["model"]["base_channels"], 
                "size": cfg["model"]["input_size"], 
                "beta": cfg["model"]["mask_beta"]
            }, ckpt_path)
            print(f"Saved {ckpt_path}")
        else:
            wait += 1
            if wait >= cfg["stage1"]["early_stop_patience"]:
                print("Early stopping triggered.")
                break


def train_stage2(amp_net, phase_net, train_loader, val_loader, cfg, device):
    for p in amp_net.parameters():
        p.requires_grad = False
    amp_net.eval()

    opt = torch.optim.AdamW(
        phase_net.parameters(), 
        lr=cfg["training"]["lr"], 
        weight_decay=cfg["training"]["weight_decay"]
    )
    
    sched_cfg = cfg["training"].get("scheduler", {})
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", 
        patience=sched_cfg.get("lr_patience", 8), 
        factor=sched_cfg.get("factor", 0.5), 
        min_lr=sched_cfg.get("min_lr", 1e-6)
    )
    
    ckpt_path = Path(cfg["stage2"]["ckpt_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = cfg["stage2"]["epochs"]
    best_val, wait = float("inf"), 0
    
    for ep in range(1, epochs + 1):
        phase_net.train()
        train_loss, total_train_samples = 0.0, 0
        
        for x, y in tqdm(train_loader, desc=f"Train S2 {ep}/{epochs}"):
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                amp_pred = amp_net(x[:, 0:1])
                amp_mask = get_amp_mask(amp_pred)

            opt.zero_grad()
            sin_p, cos_p = phase_net(amp_mask, x[:, 1:2], x[:, 2:3])
            loss = phase_loss(sin_p, cos_p, y[:, 1:2], y[:, 2:3], amp_mask)
            
            loss.backward()
            if cfg["training"]["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(phase_net.parameters(), cfg["training"]["grad_clip"])
            opt.step()
            
            train_loss += loss.item() * x.size(0)
            total_train_samples += x.size(0)

        train_loss /= total_train_samples

        phase_net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                amp_pred = amp_net(x[:, 0:1])
                amp_mask = get_amp_mask(amp_pred)
                
                sin_p, cos_p = phase_net(amp_mask, x[:, 1:2], x[:, 2:3])
                val_loss += phase_loss(sin_p, cos_p, y[:, 1:2], y[:, 2:3], amp_mask).item() * x.size(0)
                
        val_loss /= len(val_loader.dataset)
        sched.step(val_loss)
        current_lr = opt.param_groups[0]['lr']
        
        print(f"Epoch {ep}: Train loss = {train_loss:.6e} | Val loss = {val_loss:.6e} | lr = {current_lr:.2e}")

        if val_loss < best_val:
            best_val, wait = val_loss, 0
            torch.save({
                "model": phase_net.state_dict(), 
                "base": cfg["model"]["base_channels"]
            }, ckpt_path)
            print(f"Saved {ckpt_path}")
        else:
            wait += 1
            if wait >= cfg["stage2"]["early_stop_patience"]:
                print("Early stopping triggered.")
                break





def eval_stage1(model, loader, device, out_dir):
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snr_list = []
    
    with torch.no_grad():
        for i, (x, y) in enumerate(tqdm(loader, desc="Eval S1")):
            x, y = x.to(device), y.to(device)
            amp_c, amp_p = y[:, 0:1], model(x[:, 0:1])
            
            signal_power = (amp_c ** 2).sum().item()
            noise_power = ((amp_p - amp_c) ** 2).sum().item()
            snr_list.append(10 * np.log10(signal_power / max(noise_power, 1e-12)))
            
            if i < 5:
                fig, ax = plt.subplots(1, 3, figsize=(15, 4))
                # 统一获取当前样本的最大值，确保三个子图颜色映射上限一致
                v_max = amp_c.max().item() 
                
                for j, (data, title) in enumerate(zip([x[0, 0], amp_p[0, 0], amp_c[0, 0]], ["Noisy", "Pred", "Clean"])):
                    # 捕获 imshow 返回的对象
                    im = ax[j].imshow(data.cpu().numpy(), aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=v_max)
                    ax[j].set_title(title)
                    
                    # 为当前子图添加颜色条
                    fig.colorbar(im, ax=ax[j], fraction=0.046, pad=0.04)
                
                # 调整布局，防止颜色条或标题重叠
                fig.tight_layout()
                fig.savefig(out_dir / f"sample_{i}.png")
                plt.close(fig)
                
    print(f"Mean Amplitude SNR: {np.mean(snr_list):.2f} dB")


def eval_stage2(amp_net, phase_net, loader, device, out_dir):
    amp_net.eval()
    phase_net.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_abs_err = 0.0
    total_signal_pixels = 0

    with torch.no_grad():
        for i, (x, y) in enumerate(tqdm(loader, desc="Eval S2")):
            x, y = x.to(device), y.to(device)
            
            amp_pred = amp_net(x[:, 0:1])
            amp_mask = get_amp_mask(amp_pred)
            
            sin_p, cos_p = phase_net(amp_mask, x[:, 1:2], x[:, 2:3])
            sin_c, cos_c = y[:, 1:2], y[:, 2:3]
            
            # 计算预测、真实以及带噪的相位
            phase_pred = torch.atan2(sin_p, cos_p)
            phase_clean = torch.atan2(sin_c, cos_c)
            phase_noisy = torch.atan2(x[:, 1:2], x[:, 2:3]) # 提取原始带噪相位
            
            # 误差计算 (用于终端打印指标)
            diff = phase_clean - phase_pred
            diff = torch.abs(diff - 2 * np.pi * torch.round(diff / (2 * np.pi)))
            
            signal_mask = (amp_mask > 0.5).float()
            total_abs_err += (diff * signal_mask).sum().item()
            total_signal_pixels += signal_mask.sum().item()
            
            if i < 5:
                mask_np = signal_mask[0, 0].cpu().numpy()
                ph_c_np = phase_clean[0, 0].cpu().numpy()
                ph_p_np = phase_pred[0, 0].cpu().numpy()
                ph_n_np = phase_noisy[0, 0].cpu().numpy() # 转 Numpy (全图)
                
                # Clean 和 Pred 依然只显示信号区域
                ph_c_plot = np.where(mask_np > 0.5, ph_c_np, np.nan)
                ph_p_plot = np.where(mask_np > 0.5, ph_p_np, np.nan)
                
                # 2x2 布局
                fig, axes = plt.subplots(2, 2, figsize=(12, 10))
                
                # 1. 真实干净相位 (局部)
                im0 = axes[0, 0].imshow(ph_c_plot, aspect="auto", origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
                axes[0, 0].set_title("Clean Phase (Signal Region)")
                
                # 2. 原始带噪相位 (全图，不加 mask)
                im1 = axes[0, 1].imshow(ph_n_np, aspect="auto", origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
                axes[0, 1].set_title("Noisy Phase (Full Region)")
                
                # 3. 预测相位 (局部)
                im2 = axes[1, 0].imshow(ph_p_plot, aspect="auto", origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
                axes[1, 0].set_title("Predicted Phase (Signal Region)")
                
                # 4. 振幅掩码
                im3 = axes[1, 1].imshow(mask_np, aspect="auto", origin="lower", cmap="magma")
                axes[1, 1].set_title("Amplitude Mask")
                
                # 为所有图添加 colorbar
                for ax, im in zip(axes.ravel(), [im0, im1, im2, im3]):
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                fig.tight_layout()
                fig.savefig(out_dir / f"phase_sample_{i}.png")
                plt.close(fig)

    mean_abs_err_rad = total_abs_err / max(total_signal_pixels, 1)
    mean_abs_err_deg = mean_abs_err_rad * 180.0 / np.pi
    
    print("\n===== Phase Evaluation Results =====")
    print(f"  Mean Absolute Phase Error : {mean_abs_err_rad:.4f} rad ({mean_abs_err_deg:.2f}°)")
    print(f"  Figures saved to {out_dir}")





def infer(amp_net, phase_net, loader, cfg, device):
    amp_net.eval()
    phase_net.eval()
    out_dir = Path(cfg["inference"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    global_idx = 0
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="Inference"):
            x = x.to(device)
            amp_p = amp_net(x[:, 0:1])
            amp_mask = get_amp_mask(amp_p)

            sin_p, cos_p = phase_net(amp_mask, x[:, 1:2], x[:, 2:3])
            pha_p = torch.atan2(sin_p, cos_p)

            batch_size = x.shape[0]
            for b in range(batch_size):
                source_file = str(loader.dataset.files[global_idx])   
                np.savez(out_dir / f"infer_{global_idx}.npz",
                         amp=amp_p[b:b+1].cpu().numpy(),
                         phase=pha_p[b:b+1].cpu().numpy(),
                         sin=sin_p[b:b+1].cpu().numpy(),
                         cos=cos_p[b:b+1].cpu().numpy(),
                         source_file=source_file)                  
                global_idx += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["train1", "train2", "eval1", "eval2", "infer"])
    parser.add_argument("--config", default="train_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device_cfg = cfg.get("device", "auto")
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)
        
    print(f"Using device: {device}")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    files = sorted(Path(cfg["data"]["data_dir"]).glob(cfg["data"]["file_pattern"]))
    rng = np.random.default_rng(cfg["seed"])
    rng.shuffle(files)
    
    n = len(files)
    n_tr = int(n * cfg["data"]["split_ratios"][0])
    n_va = int(n * cfg["data"]["split_ratios"][1])
    
    train_ds = QTAMDataset(files[:n_tr])
    val_ds = QTAMDataset(files[n_tr:n_tr + n_va])
    test_ds = QTAMDataset(files[n_tr + n_va:])

    kw = {"batch_size": cfg["training"]["batch_size"], "num_workers": cfg["training"]["num_workers"]}
    train_ldr = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_ldr = DataLoader(val_ds, **kw)
    test_ldr = DataLoader(test_ds, **kw)

    if args.mode == "train1":
        model = AmpNet(cfg["model"]["base_channels"], cfg["model"]["input_size"], cfg["model"]["mask_beta"]).to(device)
        train_stage1(model, train_ldr, val_ldr, cfg, device)
        
    elif args.mode == "train2":
        c1 = torch.load(cfg["stage1"]["ckpt_path"], map_location=device)
        amp_net = AmpNet(c1["base"], c1["size"], c1["beta"]).to(device)
        amp_net.load_state_dict(c1["model"])
        
        phase_net = PhaseNet(cfg["model"]["base_channels"]).to(device)
        train_stage2(amp_net, phase_net, train_ldr, val_ldr, cfg, device)
        
    elif args.mode == "eval1":
        c1 = torch.load(cfg["stage1"]["ckpt_path"], map_location=device)
        model = AmpNet(c1["base"], c1["size"], c1["beta"]).to(device)
        model.load_state_dict(c1["model"])
        eval_stage1(model, test_ldr, device, "runs/eval_amp")
        
    elif args.mode == "eval2":
        c1 = torch.load(cfg["stage1"]["ckpt_path"], map_location=device)
        c2 = torch.load(cfg["stage2"]["ckpt_path"], map_location=device)
        
        amp_net = AmpNet(c1["base"], c1["size"], c1["beta"]).to(device)
        amp_net.load_state_dict(c1["model"])
        
        phase_net = PhaseNet(c2["base"]).to(device)
        phase_net.load_state_dict(c2["model"])
        
        eval_stage2(amp_net, phase_net, test_ldr, device, "runs/eval_phase")
        
    elif args.mode == "infer":
        c1 = torch.load(cfg["stage1"]["ckpt_path"], map_location=device)
        c2 = torch.load(cfg["stage2"]["ckpt_path"], map_location=device)
        
        amp_net = AmpNet(c1["base"], c1["size"], c1["beta"]).to(device)
        amp_net.load_state_dict(c1["model"])
        
        phase_net = PhaseNet(c2["base"]).to(device)
        phase_net.load_state_dict(c2["model"])
        
        infer(amp_net, phase_net, test_ldr, cfg, device)


if __name__ == "__main__":
    main()
