'''
生成的数据存储格式
strain                     (8192,)     float32
signal                     (8192,)     float32
noise                      (8192,)     float32
fs                         scalar      float64
asd_value                  (8193,)     float32
asd_freqs                  (8193,)     float32

mode_2_2                   (8192,)     float32
mode_2_1                   (8192,)     float32
mode_3_3                   (8192,)     float32
mode_3_2                   (8192,)     float32
mode_4_4                   (8192,)     float32
mode_4_3                   (8192,)     float32

source_type                scalar      str
approximant                scalar      str
mass1, mass2               scalar      float
spin1x, spin1y, spin1z     scalar      float
spin2x, spin2y, spin2z     scalar      float
lambda1, lambda2           scalar      float
distance_mpc               scalar      float
inclination                scalar      float
ra, dec                    scalar      float
polarization               scalar      float
coa_phase                  scalar      float
f_lower                    scalar      float
sample_rate                scalar      int
selected_modes             scalar      str

target_snr                 scalar      float
merger_time                scalar      float
scale_factor               scalar      float
detector                   scalar      str
'''










import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch


# ============================================================
# Load
# ============================================================
path = "outputs/train/BBH/train_BBH_0002802.npz"
d = np.load(path, allow_pickle=True)

strain = d["strain"].astype(np.float64)
noise = d["noise"].astype(np.float64)
fs = float(d["fs"])

asd_freqs = d["asd_freqs"].astype(np.float64)
asd_value = d["asd_value"].astype(np.float64)


# ============================================================
# Compute ASD from time series
# ============================================================
f_strain, psd_strain = welch(strain, fs=fs, nperseg=2048)
f_noise, psd_noise = welch(noise, fs=fs, nperseg=2048)

asd_strain = np.sqrt(psd_strain)
asd_noise = np.sqrt(psd_noise)


# ============================================================
# Plot
# ============================================================
fig, ax = plt.subplots(figsize=(12, 5))

ax.loglog(f_strain, asd_strain, label='strain (Welch)',
          alpha=0.7, lw=1.0)
ax.loglog(f_noise, asd_noise, label='noise (Welch)',
          alpha=0.7, lw=1.0)
ax.loglog(asd_freqs, asd_value, label='input ASD',
          alpha=0.7, lw=1.0, ls='--')

ax.axvline(400, color='green', ls='--', lw=0.8,
           label='bandpass 400 Hz')
ax.axvline(2048, color='red', ls='--', lw=0.8,
           label='Nyquist 2048 Hz')

ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("ASD (strain/√Hz)")
ax.set_title("Raw ASD — train_BBH_0002897")
ax.set_xlim(10, 2048)
ax.legend(loc='lower left', fontsize=9)
ax.grid(which='both', alpha=0.3)

plt.tight_layout()
plt.show()
