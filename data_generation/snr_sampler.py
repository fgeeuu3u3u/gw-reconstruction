"""Sample target SNR from configured distribution."""

import numpy as np


def sample_snr(snr_cfg, rng):
    dist = snr_cfg.get("distribution", "uniform")
    low = float(snr_cfg["low"])
    high = float(snr_cfg["high"])

    if dist == "uniform":
        return float(rng.uniform(low, high))
    if dist == "triangular":
        mode = float(snr_cfg.get("mode", (low + high) / 2))
        return float(rng.triangular(low, mode, high))
    raise ValueError(f"Unknown distribution: {dist}")
