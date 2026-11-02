"""
Load preprocessed noise segments (already downsampled and cropped).
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def list_noise_files(noise_dir: str) -> list:
    noise_dir = Path(noise_dir)
    if not noise_dir.exists():
        raise FileNotFoundError(f"Noise directory not found: {noise_dir}")
    files = sorted(noise_dir.glob("*.npz"))
    if not files:
        raise RuntimeError(f"No .npz files found in {noise_dir}")
    return files


def load_noise(path: str) -> Tuple[np.ndarray, float, dict]:
    """Load one preprocessed noise .npz file."""
    d = np.load(path, allow_pickle=True)
    if "strain" not in d.files:
        raise KeyError(f"'strain' not in {path}: {d.files}")
    strain = np.asarray(d["strain"]).astype(np.float64).ravel()
    fs = float(d["sample_rate"]) if "sample_rate" in d.files else 2048.0
    meta = {k: d[k] for k in d.files if d[k].ndim == 0}
    return strain, fs, meta


def random_noise_segment(noise_dir: str,
                         duration: float = 2.0,
                         rng: Optional[np.random.Generator] = None,
                         max_tries: int = 50):
    """Pick a random noise file and extract a duration-second segment."""
    if rng is None:
        rng = np.random.default_rng()
    files = list_noise_files(noise_dir)

    for _ in range(max_tries):
        path = files[rng.integers(len(files))]
        try:
            strain, fs, meta = load_noise(path)
        except Exception:
            continue

        n_need = int(round(duration * fs))
        if len(strain) < n_need:
            continue

        start = int(rng.integers(0, len(strain) - n_need + 1))
        segment = strain[start:start + n_need]

        meta_out = dict(meta)
        meta_out["source_file"] = path.name
        meta_out["start_idx"] = start
        return segment, fs, meta_out

    raise RuntimeError(f"Could not extract {duration}s segment")


def random_noise_segment_with_psd(noise_dir: str,
                                  duration: float = 2.0,
                                  rng: Optional[np.random.Generator] = None,
                                  fftlength: float = 4.0,
                                  overlap: float = 2.0,
                                  max_tries: int = 50):
    """Load noise, extract segment, estimate PSD from full file."""
    from gwpy.timeseries import TimeSeries

    if rng is None:
        rng = np.random.default_rng()
    files = list_noise_files(noise_dir)

    for _ in range(max_tries):
        path = files[rng.integers(len(files))]
        try:
            strain, fs, meta = load_noise(path)
        except Exception:
            continue

        n_need = int(round(duration * fs))
        if len(strain) < n_need:
            continue

        ts_full = TimeSeries(strain, sample_rate=fs)
        psd = ts_full.psd(fftlength=fftlength, overlap=overlap)

        start = int(rng.integers(0, len(strain) - n_need + 1))
        segment = strain[start:start + n_need]

        meta_out = dict(meta)
        meta_out["source_file"] = path.name
        meta_out["start_idx"] = start
        return segment, psd, fs, meta_out

    raise RuntimeError(f"Could not extract {duration}s segment")
