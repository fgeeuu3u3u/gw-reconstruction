"""
Project waveforms to detectors and inject into noise.
"""

import numpy as np
from pycbc.detector import Detector
from pycbc.types import TimeSeries as PyCBCTimeSeries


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


def _place_into_segment(arr, shift, n_samples):
    """Place arr into a zero array of length n_samples at offset shift."""
    out = np.zeros(n_samples, dtype=np.float64)
    if shift >= 0:
        src_end = min(len(arr), n_samples - shift)
        if src_end > 0:
            out[shift:shift + src_end] = arr[:src_end]
    else:
        src_start = -shift
        src_end = min(len(arr), n_samples)
        if src_end > src_start:
            out[:src_end - src_start] = arr[src_start:src_end]
    return out


def inject_waveform(noise, fs, hp, hc, psd, target_snr,
                    merger_time, t0_idx,
                    ra, dec, polarization, detector_name,
                    f_lower):
    """
    Project, shift, compute SNR on the shifted waveform, scale,
    so that the final signal's SNR equals target_snr exactly.
    """
    # --- 1. Project to detector (length = len(hp)) ---
    signal_proj = project_to_detector(
        hp, hc, ra, dec, polarization, detector_name)
    sig_np = signal_proj.numpy()

    # --- 2. Shift first into n_samples-length array (no scaling yet) ---
    target_idx = int(round(merger_time * fs))
    shift = target_idx - t0_idx
    n_samples = len(noise)
    pure_raw = _place_into_segment(sig_np, shift, n_samples)

    # --- 3. Compute SNR on the shifted array (df = fs / n_samples) ---
    ts_raw = PyCBCTimeSeries(pure_raw, delta_t=1.0 / fs, epoch=0)
    rho_raw = compute_optimal_snr(ts_raw, psd, f_lower)

    # --- 4. Scale so that SNR(pure_signal) == target_snr ---
    scale = target_snr / rho_raw if rho_raw > 0 else 0.0
    pure_signal = pure_raw * scale

    # --- 5. Merge ---
    merged = noise + pure_signal

    info = {
        "scale_factor": scale,
        "optimal_snr": rho_raw,
        "shift_samples": shift,
        "target_idx": target_idx,
    }
    return merged, pure_signal, info


def project_modes_to_detector(modes_dict, wave_meta, detector_name,
                               fs, scale, shift, n_samples,
                               selected_modes):
    """
    Project each (l, |m|) pair to detector, shift into a length-n_samples
    array with the same shift, then multiply by the same scale.
    """
    import lal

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

        mode_np = mode_signal.numpy()
        mode_shifted = _place_into_segment(mode_np, shift, n_samples)
        projected_modes[(l, m_abs)] = mode_shifted * scale

    return projected_modes
