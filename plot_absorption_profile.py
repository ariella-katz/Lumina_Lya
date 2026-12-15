import numpy as np
import matplotlib.pyplot as plt
from scipy.special import wofz

# --- Constants (from reference.py, cgs) ---
C    = 2.99792458e10   # cm/s
KM   = 1e5             # cm/km
KB   = 1.380648813e-16 # erg/K
MH   = 1.6735327e-24   # g
NU0  = 2.466e15        # Hz, Lya line center
DNUL = 9.936e7         # Hz, natural line width

T = 1e4                                   # K (not set in reference.py; adjust as needed)
b = np.sqrt(2 * KB * T / MH)              # Doppler parameter [cm/s]
a = DNUL * C / (2 * NU0 * b)              # damping parameter

# --- Velocity grid and dimensionless frequency x = v / b ---
v = np.linspace(-2000, 2000, 20001)       # km/s
x = v * KM / b

H    = wofz(x + 1j * a).real              # Hjerting-Voigt function
core = np.exp(-x**2)
with np.errstate(divide="ignore"):
    wing = a / (np.sqrt(np.pi) * x**2)

x_c = 3.3                                 # rough core/wing crossover |x|
core_mask = np.abs(x) < x_c + 1
wing_mask = np.abs(x) > x_c - 1

# --- Plot ---
fig, ax = plt.subplots(figsize=(10, 5))

bands = [(-2000, -500, "Ultrablue", '#0072B2'),
         (-500,  -100, "Blue",      '#009E73'),
         (-100,   100, "Center",    '#999933'),
         ( 100,   500, "Red",       '#E69F00'),
         ( 500,  2000, "Ultrared",  '#CC3311')]
for lo, hi, name, col in bands:
    ax.axvspan(lo, hi, color=col, alpha=0.15, lw=0)
    ax.axvline(lo, color="k", lw=0.5, alpha=0.4)
    ax.text(0.5 * (lo + hi), 2e-9, name, ha="center", va="bottom",
            fontsize=9, color=col, fontweight="bold")
ax.axvline(2000, color="k", lw=0.5, alpha=0.4)

ax.semilogy(v, H, "k", lw=2, label=r"$H(a,x)$ (Voigt)")
# ax.semilogy(v[core_mask], core[core_mask], "C0--", lw=1.5,
#             label=r"Gaussian core: $e^{-x^2}$")
# ax.semilogy(v[wing_mask], wing[wing_mask], "C3--", lw=1.5,
#             label=r"Lorentzian wing: $a/(\sqrt{\pi}x^2)$")

ax.set_xlim(-2000, 2000)
ax.set_ylim(1e-9, 2)
ax.set_xlabel(r"Velocity offset from Ly$\alpha$ line center [km/s]")
ax.set_ylabel(r"$H(a, x)$")
ax.set_title(rf"Hjerting-Voigt function ($T={T:.0e}$ K, $b={b/KM:.2f}$ km/s, $a={a:.2e}$)")
# ax.legend(loc="upper right")
ax.text(
    100, 1e-2, 
    "Gaussian\ncore\n$e^{-x^2}$", 
    fontsize=10,
    ha='left', # Shorthand for horizontalalignment
    va='center', # Shorthand for verticalalignment
)
ax.text(
    900, 2e-7, 
    "Lorentzian wing\n$~a/(\sqrt{\pi}x^2)$", 
    fontsize=10,
    ha='left', # Shorthand for horizontalalignment
    va='center', # Shorthand for verticalalignment
)
plt.tight_layout()
plt.savefig("absorption_profile.png")
plt.show()