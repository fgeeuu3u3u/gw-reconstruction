"""
Project waveforms to detectors and inject into noise.
"""

import numpy as np
from pycbc.detector import Detector


def project_to_detector(hp, hc, ra, dec, polarization, detector_name):
    """Project hp, hc onto a detector using antenna pattern functions."""
    det = Detector(detector_name)
    return det.project_wave(hp, hc, ra, dec, polarization)


def compute_optimal_snr(signal, psd, f_lower):
    """Compute optimal matched-filter SNR."""
    signal_fd = signal.to_frequencyseries()
    signal_data = np.asarray(signal_fd.data)

    df = signal_fd.delta_f
    n = len(signal_data)
    freqs = np.arange(n) * df
    psd_freqs = np.asarray(psd.frequencies)
    psd_vals = np.asarray(psd.value)
    psd_interp = np.interp(freqs, psd_freqs, psd_vals)
    psd_interp = np.where(psd_interp > 0, psd_interp, np.inf)
    mask = freqs >= f_lower
    integrand = np.zeros_like(freqs)
    integrand[mask] = np.abs(signal_data[mask]) ** 2 / psd_interp[mask]

    rho = float(np.sqrt(4 * df * np.sum(integrand)))
    if not np.isfinite(rho) or rho <= 0:
        return 0.0
    return rho


def inject_waveform(noise, fs, hp, hc, psd, target_snr,
                    merger_time, t0_idx,
                    ra, dec, polarization, detector_name,
                    f_lower):
    """
    Project, scale, and place the signal so that PySEOBNR's t=0
    (merger time) lands at `merger_time` seconds in the noise segment.

    Parameters
    ----------
    merger_time : float
        Target position for the merger time in the noise segment (s).
    t0_idx : int
        Index of PySEOBNR t=0 in the input waveform array.

    Returns
    -------
    merged : ndarray
    pure_signal : ndarray
    info : dict
    """
    # --- 1. Project to detector ---
    signal_proj = project_to_detector(
        hp, hc, ra, dec, polarization, detector_name)

    # --- 2. Compute optimal SNR and scale ---
    rho_opt = compute_optimal_snr(signal_proj, psd, f_lower)
    scale = target_snr / rho_opt if rho_opt > 0 else 0.0
    signal_scaled = (signal_proj * scale).numpy()

    # --- 3. Shift so that t0_idx lands at merger_time ---
    target_idx = int(round(merger_time * fs))
    shift = target_idx - t0_idx

    # --- 4. Place into noise-length array ---
    n_samples = len(noise)
    pure_signal = np.zeros(n_samples, dtype=np.float64)

    if shift >= 0:
        src_end = min(len(signal_scaled), n_samples - shift)
        if src_end > 0:
            pure_signal[shift:shift + src_end] = signal_scaled[:src_end]
    else:
        src_start = -shift
        src_end = min(len(signal_scaled), n_samples)
        pure_signal[:src_end - src_start] = signal_scaled[src_start:src_end]

    # --- 5. Merge ---
    merged = noise + pure_signal

    info = {
        "scale_factor": scale,
        "optimal_snr": rho_opt,
        "shift_samples": shift,
        "target_idx": target_idx,
    }
    return merged, pure_signal, info


def project_modes_to_detector(modes_dict, wave_meta, detector_name,
                               fs, scale, shift, n_samples,
                               selected_modes):
    """
    Project each (l, |m|) pair to detector, apply the same scale
    and shift as the total signal.
    """
    import lal
    from pycbc.types import TimeSeries as PyCBCTimeSeries

    projected_modes = {}

    for (l, m_abs) in selected_modes:
        h_complex = None
        for m_sign in (+1, -1):
            m = m_sign * m_abs
            if (l, m) not in modes_dict:
                continue
            h_lm = modes_dict[(l, m)]
            ylm = lal.SpinWeightedSphericalHarmonic(
                wave_meta.inclination, wave_meta.coa_phase, -2, l, m
            )
            contribution = ylm * h_lm
            h_complex = (contribution if h_complex is None
                         else h_complex + contribution)

        if h_complex is None:
            continue

        hp_mode_np = np.real(h_complex)
        hc_mode_np = -np.imag(h_complex)

        hp_mode = PyCBCTimeSeries(hp_mode_np, delta_t=1.0 / fs)
        hc_mode = PyCBCTimeSeries(hc_mode_np, delta_t=1.0 / fs)

        mode_signal = project_to_detector(
            hp_mode, hc_mode,
            wave_meta.ra, wave_meta.dec, wave_meta.polarization,
            detector_name,
        )

        mode_np = (mode_signal * scale).numpy()

        mode_padded = np.zeros(n_samples, dtype=np.float64)
        if shift >= 0:
            src_end = min(len(mode_np), n_samples - shift)
            if src_end > 0:
                mode_padded[shift:shift + src_end] = mode_np[:src_end]
        else:
            src_start = -shift
            src_end = min(len(mode_np), n_samples)
            mode_padded[:src_end - src_start] = mode_np[src_start:src_end]

        projected_modes[(l, m_abs)] = mode_padded

    return projected_modes
