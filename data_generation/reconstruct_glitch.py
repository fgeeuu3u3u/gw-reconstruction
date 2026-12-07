
"""
Reconstruct BBH signals injected into real O3b H1 glitch data.

Usage:
    python reconstruct_glitch.py \
        --qt-config config.yaml \
        --train-config train_config.yaml \
        --input-dir ../data_generation/outputs/train/glitch \
        --limit 1000
"""

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import AmpNet, PhaseNet
from train import get_amp_mask
from q_transform import _init_worker, _run_qtam
from whitening import whiten_strain_signal_noise
from reconstruct import get_qtransform, noise_weighted_overlap


def load_models(cfg, device):
    c1 = torch.load(cfg["stage1"]["ckpt_path"], map_location=device)
    c2 = torch.load(cfg["stage2"]["ckpt_path"], map_location=device)

    amp_net = AmpNet(c1["base"], c1["size"], c1["beta"]).to(device)
    amp_net.load_state_dict(c1["model"])
    amp_net.eval()

    phase_net = PhaseNet(c2["base"]).to(device)
    phase_net.load_state_dict(c2["model"])
    phase_net.eval()

    return amp_net, phase_net


def reconstruct_one(path, amp_net, phase_net, qcfg, device, qt_cache):

    with np.load(path, allow_pickle=True) as d:
        strain = d["strain"].astype(np.float64)
        signal = d["signal"].astype(np.float64)
        noise = d["noise"].astype(np.float64)
        fs = float(d["fs"])
        asd_value = d["asd_value"].astype(np.float64)
        asd_freqs = d["asd_freqs"].astype(np.float64)
        merger_time = float(d["merger_time"])

        meta = {
            k: d[k].item() if np.asarray(d[k]).ndim == 0 else d[k]
            for k in ("mass1", "mass2", "spin1z", "spin2z",
                      "inclination", "target_snr", "window_snr")
            if k in d.files
        }

    # Whitening
    strain_w, signal_w, _, fs_out = whiten_strain_signal_noise(
        strain, signal, noise, fs, asd_value, asd_freqs,
        fmin=qcfg["frange"][0],
        fmax=qcfg["frange"][1],
        fftlength=qcfg["fftlength"],
        crop_sec=qcfg["crop_sec"],
    )

    scale = float(np.max(np.abs(strain_w)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid whitening scale.")

    duration = len(signal_w) / fs_out
    merger_in_crop = merger_time - qcfg["crop_sec"]

    # QTAM forward transform
    amp_sig, phase_sig = _run_qtam(
        signal_w / scale, duration, fs_out
    )
    amp_str, phase_str = _run_qtam(
        strain_w / scale, duration, fs_out
    )

    if phase_str is None or phase_sig is None:
        raise ValueError("QTAM did not return phase maps.")

    times_full = np.linspace(
        0, duration, qcfg["num_time"], endpoint=False
    )

    t_min = merger_in_crop - qcfg["t_before"]
    t_max = merger_in_crop + qcfg["t_after"]

    mask = (times_full >= t_min) & (times_full <= t_max)

    if not np.any(mask):
        raise ValueError("No QTAM time bins in merger window.")

    # Network input
    amp_str_crop = np.maximum(amp_str[:, mask], 0.0)
    phase_str_crop = phase_str[:, mask]

    x = np.stack([
        amp_str_crop,
        np.sin(phase_str_crop),
        np.cos(phase_str_crop),
    ], axis=0)

    x = torch.as_tensor(
        x, dtype=torch.float32, device=device
    ).unsqueeze(0)

    # Neural network inference
    with torch.no_grad():
        amp_pred = amp_net(x[:, 0:1])
        amp_mask = get_amp_mask(amp_pred)

        sin_pred, cos_pred = phase_net(
            amp_mask, x[:, 1:2], x[:, 2:3]
        )

        phase_pred = torch.atan2(sin_pred, cos_pred)

    # Save cropped time-frequency maps for plotting
    amp_pred_crop = amp_pred[0, 0].cpu().numpy()
    amp_target_crop = np.maximum(amp_sig[:, mask], 0.0)

    # Reconstruct full QTAM maps
    n_freq = qcfg["num_freq"]
    n_time = qcfg["num_time"]

    amp_full = torch.zeros(
        (1, 1, 1, n_freq, n_time), dtype=torch.float64
    )
    phase_full = torch.zeros_like(amp_full)

    amp_target_full = torch.zeros_like(amp_full)
    phase_target_full = torch.zeros_like(amp_full)

    amp_full[0, 0, 0, :, mask] = (
        amp_pred[0, 0].detach().cpu().double()
    )
    phase_full[0, 0, 0, :, mask] = (
        phase_pred[0, 0].detach().cpu().double()
    )

    amp_target_full[0, 0, 0, :, mask] = torch.as_tensor(
        amp_sig[:, mask], dtype=torch.float64
    )
    phase_target_full[0, 0, 0, :, mask] = torch.as_tensor(
        phase_sig[:, mask], dtype=torch.float64
    )

    # QTAM inverse transform
    qtransform = get_qtransform(
        qt_cache,
        duration,
        fs_out,
        qcfg["q_value"],
        qcfg["frange"],
        qcfg["num_freq"],
    )

    pred_maps = torch.cat(
        [amp_full, phase_full], dim=2
    ).to(device)

    target_maps = torch.cat(
        [amp_target_full, phase_target_full], dim=2
    ).to(device)

    buf = io.StringIO()

    with contextlib.redirect_stdout(buf), \
         contextlib.redirect_stderr(buf):

        with torch.no_grad():
            inv_pred = qtransform.invert_qtransform(
                pred_maps,
                idx=None,
                energy_mode=True,
                phase_mode=True,
                polar_mode=True,
                complex_mode=False,
                am_mode=True,
            )

            inv_target = qtransform.invert_qtransform(
                target_maps,
                idx=None,
                energy_mode=True,
                phase_mode=True,
                polar_mode=True,
                complex_mode=False,
                am_mode=True,
            )

    wave_pred = (
        inv_pred[0][0].detach().cpu().numpy() * scale
    )

    wave_target = (
        inv_target[0][0].detach().cpu().numpy() * scale
    )

    # Time-domain comparison
    n = min(
        len(wave_pred),
        len(wave_target),
        len(strain_w),
    )

    wave_pred = wave_pred[:n]
    wave_target = wave_target[:n]

    time_axis = np.arange(n) / fs_out

    win = (
        (time_axis >= t_min) &
        (time_axis <= t_max)
    )

    time_win = time_axis[win] - merger_in_crop

    pred_win = wave_pred[win]
    target_win = wave_target[win]
    input_win = strain_w[:n][win]

    if len(time_win) < 2:
        raise ValueError("Reconstruction window is too short.")

    # Evaluation
    overlap = noise_weighted_overlap(
        target_win,
        pred_win,
        fs_out,
        asd_freqs,
        asd_value ** 2,
        f_min=20.0,
        f_max=500.0,
        tukey_alpha=0.2,
    )

    fraction = np.sum(target_win * pred_win) / (
        np.sum(target_win ** 2) + 1e-12
    )

    freqs = np.geomspace(
        qcfg["frange"][0],
        qcfg["frange"][1],
        qcfg["num_freq"],
    )

    times_rel = times_full[mask] - merger_in_crop

    return {
        "time": time_win,
        "waveform_input": input_win,
        "waveform_target": target_win,
        "waveform_reconstructed": pred_win,

        "tf_input": amp_str_crop,
        "tf_target": amp_target_crop,
        "tf_reconstructed": np.maximum(amp_pred_crop, 0.0),

        "freqs": freqs,
        "times_rel": times_rel,

        "overlap": overlap,
        "fraction": fraction,
        "scale": scale,
        "fs": fs_out,
        "merger_time": merger_time,
        "meta": meta,
    }


def plot_reconstruction(result, name, output_path):

    freqs = result["freqs"]
    times = result["times_rel"]

    maps = [
        ("Input: glitch + BBH", result["tf_input"]),
        ("Target: injected BBH", result["tf_target"]),
        ("Reconstructed BBH", result["tf_reconstructed"]),
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        constrained_layout=True,
    )

    # Each time-frequency map uses its own color scale
    for ax, (title, data) in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        maps,
    ):
        vmax = float(np.nanmax(data))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0

        mesh = ax.pcolormesh(
            times,
            freqs,
            data,
            shading="auto",
            cmap="magma",
            vmin=0,
            vmax=vmax,
        )

        ax.set_yscale("log")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Frequency [Hz]")
        ax.set_title(title)

        fig.colorbar(mesh, ax=ax)

    # Time-domain waveform comparison
    ax = axes[1, 1]

    ax.plot(
        result["time"],
        result["waveform_input"],
        color="0.65",
        lw=0.7,
        label="Input: glitch + BBH",
    )

    ax.plot(
        result["time"],
        result["waveform_target"],
        color="tab:blue",
        lw=1.0,
        label="Target BBH",
    )

    ax.plot(
        result["time"],
        result["waveform_reconstructed"],
        color="tab:red",
        lw=1.0,
        ls="--",
        label="Reconstructed BBH",
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Whitened strain")
    ax.legend(fontsize=8)

    # Disable grid lines on all panels
    for ax in axes.flat:
        ax.grid(False)

    fig.suptitle(
        f"Overlap={result['overlap']:.4f} | "
        f"Fraction={result['fraction']:.4f}"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--qt-config", default="config.yaml")
    parser.add_argument("--train-config", default="train_config.yaml")
    parser.add_argument("--input-dir", default="outputs/train/glitch")
    parser.add_argument("--pattern", default="train_BBH_glitch_*.npz")
    parser.add_argument("--output-dir", default="reconstruct_glitch")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--n-plot", type=int, default=10)

    args = parser.parse_args()

    with open(args.qt_config) as f:
        qcfg = yaml.safe_load(f)

    with open(args.train_config) as f:
        train_cfg = yaml.safe_load(f)

    device_cfg = train_cfg.get("device", "auto")

    device = torch.device(
        "cuda"
        if device_cfg == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_cfg == "auto"
        else device_cfg
    )

    print(f"Using device: {device}")

    files = sorted(
        Path(args.input_dir).glob(args.pattern)
    )

    if args.limit > 0:
        files = files[:args.limit]

    if not files:
        raise SystemExit(
            f"No input files found: "
            f"{args.input_dir}/{args.pattern}"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    amp_net, phase_net = load_models(
        train_cfg, device
    )

    _init_worker(qcfg, None)

    qt_cache = {}
    rows = []

    for idx, path in enumerate(
        tqdm(files, desc="Reconstructing", unit="sample")
    ):

        try:
            result = reconstruct_one(
                path,
                amp_net,
                phase_net,
                qcfg,
                device,
                qt_cache,
            )

            rows.append({
                "file": str(path),
                "overlap": result["overlap"],
                "fraction": result["fraction"],
                **result["meta"],
            })

            # Save waveform and time-frequency data
            np.savez_compressed(
                out_dir / f"reconstruction_{idx:05d}.npz",

                source_file=str(path),

                time=result["time"],

                waveform_input=result["waveform_input"],
                waveform_target=result["waveform_target"],
                waveform_reconstructed=result["waveform_reconstructed"],

                tf_input=result["tf_input"],
                tf_target=result["tf_target"],
                tf_reconstructed=result["tf_reconstructed"],

                freqs=result["freqs"],
                times_rel=result["times_rel"],

                overlap=result["overlap"],
                fraction=result["fraction"],

                merger_time=result["merger_time"],
                fs=result["fs"],
                scale=result["scale"],
            )

            # Plot selected samples
            if idx < args.n_plot:
                plot_reconstruction(
                    result,
                    path.stem,
                    out_dir / f"{path.stem}.png",
                )

        except Exception as exc:
            print(f"\nFailed {path.name}: {exc}")

    if not rows:
        raise SystemExit(
            "No samples were reconstructed successfully."
        )

    metrics = {
        "source_file": np.array(
            [r["file"] for r in rows]
        ),

        "overlap": np.array(
            [r["overlap"] for r in rows],
            dtype=float,
        ),

        "fraction": np.array(
            [r["fraction"] for r in rows],
            dtype=float,
        ),
    }

    for key in sorted(
        {k for r in rows for k in r}
        - {"file", "overlap", "fraction"}
    ):
        try:
            metrics[key] = np.asarray(
                [r.get(key, np.nan) for r in rows]
            )
        except Exception:
            pass

    np.savez_compressed(
        out_dir / "evaluation_metrics.npz",
        **metrics,
    )

    overlaps = metrics["overlap"]
    valid = np.isfinite(overlaps)

    print(
        f"\nSuccessfully reconstructed: "
        f"{len(rows)}/{len(files)}"
    )

    if np.any(valid):
        print(
            f"Mean overlap:   "
            f"{np.mean(overlaps[valid]):.4f} "
            f"+/- {np.std(overlaps[valid]):.4f}"
        )

        print(
            f"Median overlap: "
            f"{np.median(overlaps[valid]):.4f}"
        )

        print(
            f"Mean mismatch:  "
            f"{np.mean(1.0 - overlaps[valid]):.4e}"
        )

        print(
            f"Overlap >= 0.9: "
            f"{np.mean(overlaps[valid] >= 0.9) * 100:.2f}%"
        )

    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()

