"""
Generate BBH waveforms with per-mode output using pySEOBNR.


"""

from dataclasses import dataclass, asdict
import numpy as np
from pyseobnr.generate_waveform import GenerateWaveform
from pycbc.types import TimeSeries as PyCBCTimeSeries
import lal


# ============================================================
# Metadata
# ============================================================
@dataclass
class WaveformMeta:
    source_type: str
    approximant: str
    mass1: float
    mass2: float
    spin1x: float
    spin1y: float
    spin1z: float
    spin2x: float
    spin2y: float
    spin2z: float
    lambda1: float
    lambda2: float
    distance_mpc: float
    inclination: float
    ra: float
    dec: float
    polarization: float
    coa_phase: float
    f_lower: float
    sample_rate: int
    selected_modes: str = ""

    def to_dict(self):
        return asdict(self)


# ============================================================
# Sky sampling
# ============================================================
def sample_sky(rng, sky_cfg=None):
    cfg = sky_cfg or {}
    return dict(
        ra=float(rng.uniform(*cfg.get("ra_range", [0.0, 2 * np.pi]))),
        dec=float(np.arcsin(rng.uniform(
            *cfg.get("cos_dec_range", [-1.0, 1.0])))),
        polarization=float(rng.uniform(
            *cfg.get("polarization_range", [0.0, 2 * np.pi]))),
        coa_phase=float(rng.uniform(
            *cfg.get("coa_phase_range", [0.0, 2 * np.pi]))),
        inclination=float(np.arccos(rng.uniform(-1.0, 1.0))),
    )


# ============================================================
# Mode key normalization (drops m=0)
# ============================================================
def _normalize_modes_dict(modes_dict):
    """Normalize keys to (l, m) tuples. Drop m=0."""
    normalized = {}
    for key, val in modes_dict.items():
        if isinstance(key, tuple):
            l, m = key
        else:
            try:
                l, m = [int(x) for x in str(key).split(",")]
            except Exception:
                continue
        if m == 0:
            continue
        normalized[(l, m)] = np.asarray(val, dtype=np.complex128)
    return normalized


# ============================================================
# Filter modes to selected (l, |m|) pairs
# ============================================================
def _filter_modes(modes_dict, selected_modes):
    """
    Keep only modes belonging to the selected (l, |m|) pairs.

    Parameters
    ----------
    modes_dict : dict {(l, m): ndarray}
    selected_modes : list of (l, m)
        Positive-m modes.

    Returns
    -------
    filtered : dict {(l, m): ndarray}
        Contains both +m and -m for each selected pair.
    """
    keep = set()
    for (l, m) in selected_modes:
        keep.add((l, m))
        keep.add((l, -m))
    return {k: v for k, v in modes_dict.items() if k in keep}


# ============================================================
# Time axis (PySEOBNR default)
# ============================================================
def _build_time_axis(time_series):
    """PySEOBNR default: t = epoch + arange(N) * deltaT."""
    data = time_series.data.data
    delta_t = time_series.deltaT
    epoch = float(time_series.epoch)
    n = len(data)
    return epoch + np.arange(n) * delta_t


# ============================================================
# Synthesis of hp, hc from modes
# ============================================================
def _synthesize_hp_hc(modes_dict, inclination, phi_ref):
    """Synthesize hp, hc from modes using spherical harmonics."""
    if not modes_dict:
        return np.array([]), np.array([])

    n_samples = len(next(iter(modes_dict.values())))
    h_complex = np.zeros(n_samples, dtype=np.complex128)

    for (l, m), h_lm in modes_dict.items():
        ylm = lal.SpinWeightedSphericalHarmonic(
            inclination, phi_ref, -2, l, m
        )
        h_complex += ylm * h_lm

    return np.real(h_complex), -np.imag(h_complex)


def generate_bbh_from_config(params, bbh_cfg, sky_cfg, sample_rate):
    """
    Generate BBH waveform with ONLY the selected modes,
    truncated around t=0 (PySEOBNR default: peak at t=0).

    Returns
    -------
    hp, hc : PyCBC TimeSeries
    modes_dict : dict {(l, m): ndarray}
    time_array : ndarray
    t0_idx : int
        Index of PySEOBNR t=0 (merger time) in the truncated array.
    meta : WaveformMeta
    """
    approximant = bbh_cfg.get("approximant", "SEOBNRv5HM")
    delta_t = 1.0 / sample_rate
    f_lower = params.get("f_lower", bbh_cfg.get("f_lower", 20.0))

    raw_modes = bbh_cfg.get("modes", [[2, 2]])
    selected_modes = [(l, abs(m)) for (l, m) in
                      [tuple(x) for x in raw_modes]]

    sky = dict(
        ra=params.get("ra", 0.0),
        dec=params.get("dec", 0.0),
        polarization=params.get("polarization", 0.0),
        coa_phase=params.get("coa_phase", 0.0),
    )

    params_dict = {
        "mass1": float(params["mass1"]),
        "mass2": float(params["mass2"]),
        "spin1x": float(params.get("spin1x", 0.0)),
        "spin1y": float(params.get("spin1y", 0.0)),
        "spin1z": float(params.get("spin1z", 0.0)),
        "spin2x": float(params.get("spin2x", 0.0)),
        "spin2y": float(params.get("spin2y", 0.0)),
        "spin2z": float(params.get("spin2z", 0.0)),
        "distance": float(params.get("distance_mpc",
                                     bbh_cfg.get("distance_mpc", 500.0))),
        "inclination": float(params.get("inclination", 0.0)),
        "phi_ref": float(sky["coa_phase"]),
        "deltaT": float(delta_t),
        "f22_start": float(f_lower),
        "f_max": float(sample_rate / 2.0),
        "approximant": approximant,
    }

    wfm_gen = GenerateWaveform(params_dict)

    # --- 1. All modes -> normalize -> filter ---
    _, modes_raw = wfm_gen.generate_td_modes()
    modes_all = _normalize_modes_dict(modes_raw)
    modes_dict = _filter_modes(modes_all, selected_modes)
    saved_modes = sorted(modes_dict.keys())

    # --- 2. Time axis from native h+ ---
    times_series, _ = wfm_gen.generate_td_polarizations()
    time_array = _build_time_axis(times_series)

    # --- 3. Synthesize hp, hc from filtered modes only ---
    hp_arr, hc_arr = _synthesize_hp_hc(
        modes_dict,
        inclination=float(params.get("inclination", 0.0)),
        phi_ref=float(sky["coa_phase"]),
    )

    # --- 4. Length alignment ---
    n_hp = len(hp_arr)
    for key in modes_dict:
        if len(modes_dict[key]) != n_hp:
            modes_dict[key] = modes_dict[key][:n_hp]
    if len(time_array) != n_hp:
        time_array = time_array[:n_hp]

    # --- 5. Truncate around t=0 ---
    signal_pre = float(bbh_cfg.get("signal_pre", 1.5))
    signal_post = float(bbh_cfg.get("signal_post", 1.5))

    mask = (time_array >= -signal_pre) & (time_array <= signal_post)

    hp_arr = hp_arr[mask]
    hc_arr = hc_arr[mask]
    modes_dict = {k: v[mask] for k, v in modes_dict.items()}
    time_array = time_array[mask]

    # --- 6. Index of PySEOBNR t=0 in the truncated array ---
    t0_idx = int(np.argmin(np.abs(time_array)))

    # --- 7. PyCBC TimeSeries ---
    actual_dt = 1.0 / sample_rate
    hp = PyCBCTimeSeries(hp_arr, delta_t=actual_dt)
    hc = PyCBCTimeSeries(hc_arr, delta_t=actual_dt)

    meta = WaveformMeta(
        source_type="BBH", approximant=approximant,
        mass1=params["mass1"], mass2=params["mass2"],
        spin1x=params.get("spin1x", 0.0),
        spin1y=params.get("spin1y", 0.0),
        spin1z=params.get("spin1z", 0.0),
        spin2x=params.get("spin2x", 0.0),
        spin2y=params.get("spin2y", 0.0),
        spin2z=params.get("spin2z", 0.0),
        lambda1=0.0, lambda2=0.0,
        distance_mpc=params.get("distance_mpc",
                                bbh_cfg.get("distance_mpc", 500.0)),
        inclination=params.get("inclination", 0.0),
        ra=sky["ra"], dec=sky["dec"],
        polarization=sky["polarization"],
        coa_phase=sky["coa_phase"],
        f_lower=f_lower,
        sample_rate=sample_rate,
        selected_modes=str(saved_modes),
    )

    return hp, hc, modes_dict, time_array, t0_idx, meta


def sample_bbh_params(rng, bbh_cfg, sky_cfg=None):

    total_mass_range = bbh_cfg.get("total_mass_range", [100.0, 400.0])
    mass_ratio_range = bbh_cfg.get("mass_ratio_range", [1.0, 10.0])
    gap_lower = bbh_cfg.get("gap_lower", 50.0)
    gap_upper = bbh_cfg.get("gap_upper", 130.0)

    spin_gap_range = bbh_cfg.get("spin_gap_range", [0.5, 0.95])
    spin_outside_range = bbh_cfg.get("spin_outside_range", [0.0, 0.99])

    # --- Total mass and mass ratio ---
    M_tot = float(rng.uniform(*total_mass_range))
    q = float(rng.uniform(*mass_ratio_range))

    m1 = M_tot * q / (1.0 + q)
    m2 = M_tot / (1.0 + q)

    m1_in_gap = (gap_lower <= m1 <= gap_upper)
    m2_in_gap = (gap_lower <= m2 <= gap_upper)

    # --- Spin magnitudes ---
    a1 = _sample_spin_magnitude(rng, m1_in_gap,
                                 spin_gap_range, spin_outside_range)
    a2 = _sample_spin_magnitude(rng, m2_in_gap,
                                 spin_gap_range, spin_outside_range)

    # --- Isotropic spin directions ---
    t1 = float(np.arccos(rng.uniform(-1, 1)))
    p1 = float(rng.uniform(0, 2 * np.pi))
    t2 = float(np.arccos(rng.uniform(-1, 1)))
    p2 = float(rng.uniform(0, 2 * np.pi))

    return dict(
        mass1=m1, mass2=m2,
        spin1x=a1 * np.sin(t1) * np.cos(p1),
        spin1y=a1 * np.sin(t1) * np.sin(p1),
        spin1z=a1 * np.cos(t1),
        spin2x=a2 * np.sin(t2) * np.cos(p2),
        spin2y=a2 * np.sin(t2) * np.sin(p2),
        spin2z=a2 * np.cos(t2),
        distance_mpc=bbh_cfg.get("distance_mpc", 500.0),
        f_lower=bbh_cfg.get("f_lower", 20.0),
        **sample_sky(rng, sky_cfg),
    )


def _sample_spin_magnitude(rng, in_gap, spin_gap_range,
                            spin_outside_range):
    """
    Sample spin magnitude.

    - In gap:      Uniform[spin_gap_range]
    - Outside gap: Uniform[spin_outside_range]
    """
    if in_gap:
        return float(rng.uniform(*spin_gap_range))
    return float(rng.uniform(*spin_outside_range))




# ============================================================
# Trimming
# ============================================================
def trim_waveform(wf, max_duration=5.0):
    if wf.duration <= max_duration:
        return wf
    t_end = float(wf.end_time)
    return wf.time_slice(t_end - max_duration, t_end)
