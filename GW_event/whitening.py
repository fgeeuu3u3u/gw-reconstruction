"""
Whitening module for gravitational-wave data.
"""

from typing import Tuple

import numpy as np
from gwpy.timeseries import TimeSeries
from gwpy.frequencyseries import FrequencySeries


BANDPASS_LOW = 20.0
BANDPASS_HIGH = 1024.0
FFTLENGTH = 0.5
CROP_SEC = 0.5


def build_asd(asd_value, asd_freqs, unit="strain / sqrt(Hz)"):
    return FrequencySeries(
        np.asarray(asd_value, dtype=np.float64),
        frequencies=np.asarray(asd_freqs, dtype=np.float64),
        unit=unit,
    )


def whiten_with_asd(x, fs, asd,
                    fmin=BANDPASS_LOW, fmax=BANDPASS_HIGH,
                    fftlength=FFTLENGTH, crop_sec=CROP_SEC,
                    reset_t0=True) -> Tuple[np.ndarray, float]:
    ts = TimeSeries(x, sample_rate=fs)

    if fmin is not None and fmax is not None:
        ts = ts.bandpass(fmin, fmax)

    white = ts.whiten(fftlength=fftlength, asd=asd)

    if crop_sec and crop_sec > 0:
        t0, t1 = white.span
        if 2 * crop_sec < (t1 - t0):
            white = white.crop(t0 + crop_sec, t1 - crop_sec)
            if reset_t0:
                white.t0 = 0

    return white.value, float(white.sample_rate.value)


def whiten_strain_signal_noise(strain, signal, noise, fs,
                               asd_value, asd_freqs,
                               fmin=BANDPASS_LOW, fmax=BANDPASS_HIGH,
                               fftlength=FFTLENGTH, crop_sec=CROP_SEC,
                               reset_t0=True):
    asd = build_asd(asd_value, asd_freqs)

    strain_w, fs_out = whiten_with_asd(
        strain, fs, asd, fmin, fmax, fftlength, crop_sec, reset_t0)
    signal_w, _ = whiten_with_asd(
        signal, fs, asd, fmin, fmax, fftlength, crop_sec, reset_t0)
    noise_w, _ = whiten_with_asd(
        noise, fs, asd, fmin, fmax, fftlength, crop_sec, reset_t0)

    return strain_w, signal_w, noise_w, fs_out
