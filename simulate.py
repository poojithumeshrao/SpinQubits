from collections import deque
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button, CheckButtons
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

FIELDS_NPZ_PATH = Path(__file__).with_name("dqd_fields_3d.npz")
_FIELDS_3D = np.load(FIELDS_NPZ_PATH) if FIELDS_NPZ_PATH.exists() else None
USING_3D_FIELDS = _FIELDS_3D is not None


# =============================================================================
# 1. SURFACE GATE ELECTROSTATICS (DAVIES) + 2D THOMAS-FERMI SCREENING
# =============================================================================
def davies_gate_potential(x, z, x_left, x_right, V_gate):
    z_safe = np.maximum(z, 1e-3)
    return (V_gate / np.pi) * (
        np.arctan2(x - x_left, z_safe) - np.arctan2(x - x_right, z_safe)
    )


def apply_thomas_fermi_screening(U_bare_meV, E_F=-18.0, kT=0.5, gamma=0.35, alpha_scr=14.0):
    """
    Fast 2D Thomas-Fermi self-consistent screening approximation:
    wherever U < E_F, mobile 2DEG electrons accumulate (n_2DEG > 0) and generate
    a smoothed repulsive Hartree potential that flattens the bottoms of the wells.
    """
    U_eff = U_bare_meV.copy()
    for _ in range(4):
        arg = np.clip((E_F - U_eff) / max(kT, 0.1), -40.0, 40.0)
        # Softplus ~ kT * ln(1 + exp((E_F - U)/kT)) proportional to 2D DOS density
        n_rel = np.log1p(np.exp(arg)) * kT / 15.0
        # Smoothed Coulomb/Hartree potential from the accumulated electron sheet
        U_hartree = alpha_scr * gaussian_filter(n_rel, sigma=(1.2, 2.5))
        U_target = U_bare_meV + U_hartree
        U_eff = (1.0 - gamma) * U_eff + gamma * U_target
    return U_eff, n_rel


# =============================================================================
# 2. COBALT MICROMAGNET STRAY FIELD (WITH HYSTERESIS) & 1/f NOISE
# =============================================================================
def micromagnet_field(x_nm, B0_ext, M_state):
    """
    Returns longitudinal field B_z(x) and transverse gradient field B_x(x) in Tesla.
    Uses exact 3D magpylib cobalt micromagnet fields from dqd_fields_3d.npz when
    available; otherwise falls back to the 2D analytical strip model.
    """
    if USING_3D_FIELDS:
        x_3d = _FIELDS_3D["x"]
        z_3d = _FIELDS_3D["z"]
        iz = int(np.argmin(np.abs(z_3d - float(_FIELDS_3D["z_2deg"]))))
        Bz_unit = np.interp(x_nm, x_3d, _FIELDS_3D["B_xz_unit"][iz, :, 2])
        Bx_unit = np.interp(x_nm, x_3d, _FIELDS_3D["B_xz_unit"][iz, :, 0])
        return B0_ext + M_state * Bz_unit, M_state * Bx_unit

    # Fallback analytical model (2 strips at -195 nm and -25 nm)
    d1 = (x_nm + 195.0) / 55.0
    d2 = (x_nm + 25.0) / 55.0
    Bz_stray = 0.14 * M_state * (1.0 / (1.0 + d1**2) + 1.0 / (1.0 + d2**2))
    Bx_stray = 0.22 * M_state * (d1 / (1.0 + d1**2) - d2 / (1.0 + d2**2))
    Bx_drive = 0.12 * M_state * ((x_nm + 162.0) / 15.0)
    return B0_ext + Bz_stray, Bx_stray + Bx_drive


class PinkNoise1f:
    """Voss-McCartney style 1/f charge-noise generator (12 octaves)."""
    def __init__(self, n_rows=12):
        self.rows = np.random.randn(n_rows)
        self.counter = 0

    def step(self):
        self.counter += 1
        c = self.counter
        for i in range(len(self.rows)):
            if (c & (1 << i)) == 0:
                self.rows[i] = np.random.randn()
                break
        return float(np.mean(self.rows))


# =============================================================================
# 3. DEVICE GEOMETRY, GRID & PRECOMPUTED UNIT POTENTIALS
# =============================================================================
gate_specs = [
    ("BL",     -220, 28, -0.35),
    ("P1",     -165, 48,  0.22),
    ("BM",     -110, 28, -0.18),
    ("P2",      -55, 48,  0.22),
    ("BR",        0, 28, -0.35),
    ("ISO",      48, 30, -0.50),
    ("BL_SET",  105, 28, -0.30),
    ("P_SET",   160, 52,  0.16),
    ("BR_SET",  215, 28, -0.30),
]

z_2deg = 45.0
qw_width = 6.0

nx, nz = 192, 48
x = np.linspace(-260, 240, nx)
z = np.linspace(15, 85, nz)
dx = x[1] - x[0]
dz = z[1] - z[0]
X, Z = np.meshgrid(x, z)
idx_2deg = int(np.argmin(np.abs(z - z_2deg)))

if USING_3D_FIELDS:
    _x3d = _FIELDS_3D["x"]
    _z3d = _FIELDS_3D["z"]  # Z-up: [-85, 0] nm, matching -z in simulate.py
    _names3d = [str(n) for n in _FIELDS_3D["gate_names"]]
    _pts = np.stack([-Z, X], axis=-1)
    unit_phi = {}
    for name, _, _, _ in gate_specs:
        gi = _names3d.index(name)
        interp = RegularGridInterpolator((_z3d, _x3d), _FIELDS_3D["unit_phi_xz"][gi],
                                         bounds_error=False, fill_value=0.0)
        unit_phi[name] = interp(_pts)
    DOT1_X0 = float(_FIELDS_3D["x_dot1"])
    MODEL_TAG = "3D Laplace + magpylib"
else:
    unit_phi = {
        name: davies_gate_potential(X, Z, xc - w / 2, xc + w / 2, 1.0)
        for name, xc, w, _ in gate_specs
    }
    DOT1_X0 = -162.0
    MODEL_TAG = "2D Davies + Lorentzian"

# Vertical 2DEG confinement + soft edge walls
U_qw = 120.0 * (1.0 - np.exp(-0.5 * ((Z - z_2deg) / qw_width) ** 2))
U_edge = (
    300.0 * np.exp(-((X - x[0]) / 12.0) ** 2)
    + 300.0 * np.exp(-((X - x[-1]) / 12.0) ** 2)
    + 300.0 * np.exp(-((Z - z[0]) / 5.0) ** 2)
    + 300.0 * np.exp(-((Z - z[-1]) / 5.0) ** 2)
)
U_static_bg = U_qw + U_edge

mask_dot1 = (X >= -220) & (X < -110)
mask_dot2 = (X >= -110) & (X <= 0)

# Silicon effective mass & split-operator constants (meV, nm, ps)
hbar = 0.6582119569           # meV * ps
hbar2_over_2m = 38.10 / 0.19  # meV * nm^2
dt = 0.0045                   # 4.5 fs
steps_per_frame = 3

kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
kz = 2 * np.pi * np.fft.fftfreq(nz, d=dz)
KX, KZ = np.meshgrid(kx, kz)
T_k = hbar2_over_2m * (KX**2 + KZ**2)
exp_T = np.exp(-1j * T_k * dt / hbar)

# Spatial g-factor variation (Si/SiGe interface roughness model)
g_x = 1.998 + 0.008 * np.tanh((x + 110.0) / 35.0)
# Spatially varying valley phase phi_v(x) modeling an atomic interface step near x = -135 nm
phi_v_x = 0.35 * np.pi * np.tanh((x + 135.0) / 14.0)
cos_hv_2d = np.cos(0.5 * phi_v_x)[np.newaxis, :]
sin_hv_2d = np.sin(0.5 * phi_v_x)[np.newaxis, :]

# Scale factor for Zeeman energy so spin flips happen in ~1-3 ps instead of 100 ns
ZEEMAN_SPEEDUP = 45.0
MU_B_MEV_T = 0.0578838  # Bohr magneton in meV/T


# =============================================================================
# 4. SET SENSOR & ELZERMAN SINGLE-SHOT READOUT
# =============================================================================
def set_current_from_charge(v_set, n1, n2, add_noise=True):
    alpha_set = 0.15
    Ec_set = 1.8
    kT = 0.015
    I_max, I_bg = 1.2, 0.05
    noise_std = 0.025
    mu_set = alpha_set * (v_set * 1000.0 - 157.5) - 0.22 * n1 - 0.10 * n2
    phase = (mu_set / Ec_set) - 0.5
    delta_mu = (phase - np.round(phase)) * Ec_set
    peak = 1.0 / np.cosh(np.clip(delta_mu / (2.0 * kT), -30, 30)) ** 2
    val = I_bg + I_max * peak
    if add_noise:
        val = val + np.random.normal(0.0, noise_std, size=np.shape(val))
    return val


def simulate_elzerman_shot(v_set, p_up, T1_us=100.0, t_ro_us=50.0, dt_us=0.5):
    t_axis = np.arange(0.0, t_ro_us, dt_us)
    n1_trace = np.ones_like(t_axis, dtype=int)
    collapsed_up = (np.random.rand() < p_up)
    if collapsed_up:
        t_out = np.random.exponential(8.0)
        t_relax = np.random.exponential(T1_us)
        if t_out < min(t_relax, t_ro_us):
            t_in = t_out + np.random.exponential(12.0)
            n1_trace[(t_axis >= t_out) & (t_axis < t_in)] = 0
    i_trace = set_current_from_charge(v_set, n1_trace, 0, add_noise=True)
    i_low = float(set_current_from_charge(v_set, 1, 0, add_noise=False))
    i_high = float(set_current_from_charge(v_set, 0, 0, add_noise=False))
    threshold = 0.5 * (i_low + i_high)
    detected = bool(np.max(i_trace) > threshold)
    return t_axis, i_trace, threshold, collapsed_up, detected


# =============================================================================
# 5. SPIN-VALLEY PROPAGATOR HELPERS (EXACT 2x2 PAULI EXPONENTIALS)
# =============================================================================
def apply_pauli_rotation_2x2(a, b, hx, hz, dt_step):
    """
    Applies exp(-i * (hx * sigma_x + hz * sigma_z) * dt_step / hbar)
    to a 2-component array (a, b) of shape (nz, nx).
    """
    omega = np.hypot(hx, hz)
    angle = omega * dt_step / hbar
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    inv_w = np.where(omega > 1e-12, 1.0 / np.maximum(omega, 1e-12), 0.0)
    nx_u = hx * inv_w
    nz_u = hz * inv_w

    a_new = (cos_a - 1j * sin_a * nz_u) * a - 1j * sin_a * nx_u * b
    b_new = -1j * sin_a * nx_u * a + (cos_a + 1j * sin_a * nz_u) * b
    return a_new, b_new


def local_spin_angle(Bz_1d, Bx_1d):
    """Local Zeeman quantization tilt angle theta(x) for the lower valley."""
    return np.arctan2(g_x * Bx_1d, (g_x - 0.015) * Bz_1d)[np.newaxis, :]


def make_initial_spinor(Bz_1d=None, Bx_1d=None):
    """Creates normalized 4-component spinor in Dot 1 in the local ground eigenstate |down_B(x), v_lower(x)>."""
    x0, z0 = DOT1_X0, z_2deg
    env = np.exp(-0.25 * ((X - x0) / 12.0) ** 2 - 0.25 * ((Z - z0) / 4.8) ** 2).astype(np.complex128)
    env /= np.sqrt(np.sum(np.abs(env) ** 2) * dx * dz)

    if Bz_1d is None or Bx_1d is None:
        Bz_1d, Bx_1d = micromagnet_field(x, 0.35, 0.85)
    theta_2d = local_spin_angle(Bz_1d, Bx_1d)
    cs_up = -np.sin(0.5 * theta_2d)
    cs_dn = np.cos(0.5 * theta_2d)
    cv_up = -sin_hv_2d
    cv_dn = cos_hv_2d

    psi = np.empty((4, nz, nx), dtype=np.complex128)
    # Index mapping: 0=(up,v+), 1=(down,v+), 2=(up,v-), 3=(down,v-)
    psi[0] = env * (cs_up * cv_up)
    psi[1] = env * (cs_dn * cv_up)
    psi[2] = env * (cs_up * cv_dn)
    psi[3] = env * (cs_dn * cv_dn)
    return psi


def compute_observables(psi, Bz_1d=None, Bx_1d=None):
    prob_tot = np.sum(np.abs(psi) ** 2, axis=0)
    p_dot1 = float(np.sum(prob_tot[mask_dot1]) * dx * dz)
    p_dot2 = float(np.sum(prob_tot[mask_dot2]) * dx * dz)

    # Project onto local valley eigenbasis (upper valley = true valley leakage)
    vu_up = cos_hv_2d * psi[0] + sin_hv_2d * psi[2]
    vu_dn = cos_hv_2d * psi[1] + sin_hv_2d * psi[3]
    p_v_upper = float(np.sum(np.abs(vu_up) ** 2 + np.abs(vu_dn) ** 2) * dx * dz)

    # Project onto local spin eigenbasis aligned with B(x)
    if Bz_1d is None or Bx_1d is None:
        Bz_1d, Bx_1d = micromagnet_field(x, 0.35, 0.85)
    theta_2d = local_spin_angle(Bz_1d, Bx_1d)
    cth = np.cos(0.5 * theta_2d)
    sth = np.sin(0.5 * theta_2d)

    su_vp = cth * psi[0] + sth * psi[1]
    sd_vp = -sth * psi[0] + cth * psi[1]
    su_vm = cth * psi[2] + sth * psi[3]
    sd_vm = -sth * psi[2] + cth * psi[3]

    p_up = float(np.sum(np.abs(su_vp) ** 2 + np.abs(su_vm) ** 2) * dx * dz)
    p_dn = float(np.sum(np.abs(sd_vp) ** 2 + np.abs(sd_vm) ** 2) * dx * dz)
    coherence_ud = np.sum(np.conj(su_vp) * sd_vp + np.conj(su_vm) * sd_vm) * dx * dz
    sx = float(2.0 * np.real(coherence_ud))
    sy = float(-2.0 * np.imag(coherence_ud))
    sz = p_up - p_dn
    return prob_tot, p_dot1, p_dot2, p_up, p_v_upper, sx, sy, sz


# =============================================================================
# 6. SIMULATION STATE
# =============================================================================
noise_p1 = PinkNoise1f()
noise_p2 = PinkNoise1f()

Bz_init, Bx_init = micromagnet_field(x, 0.35, 0.85)
state = {
    "psi": make_initial_spinor(Bz_init, Bx_init),
    "t": 0.0,
    "edsr_on": False,
    "screening_on": True,
    "noise_on": True,
    "pulse_timer": 0.0,
    "M_mag": 0.85,             # Cobalt micromagnet hysteresis state in [-1, 1]
    "delta_B_nuc": 0.0,        # Quasistatic Overhauser nuclear field (T)
}

history_len = 140
t_hist = deque([0.0] * history_len, maxlen=history_len)
pup_hist = deque([0.0] * history_len, maxlen=history_len)
pv_hist = deque([0.0] * history_len, maxlen=history_len)
iset_hist = deque([float(set_current_from_charge(0.16, 1.0, 0.0, add_noise=False))] * history_len, maxlen=history_len)

# =============================================================================
# 7. BUILD DASHBOARD FIGURE
# =============================================================================
fig = plt.figure(figsize=(14.5, 9.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], width_ratios=[1.15, 1.0, 1.0],
                      left=0.055, right=0.975, top=0.93, bottom=0.31, hspace=0.30, wspace=0.28)

ax_2d = fig.add_subplot(gs[0, :2])
ax_b = fig.add_subplot(gs[0, 2])
ax_spin = fig.add_subplot(gs[1, 0])
ax_elz = fig.add_subplot(gs[1, 1])
ax_set = fig.add_subplot(gs[1, 2])

init_v = {name: val for name, _, _, val in gate_specs}
phi0 = sum(init_v[name] * unit_phi[name] for name in init_v)
U0_bare = -1000.0 * phi0
U0_scr, _ = apply_thomas_fermi_screening(U0_bare)
prob0, p1_0, p2_0, pup0, pv0, *_ = compute_observables(state["psi"], Bz_init, Bx_init)

# --- Top-Left: 2D Screened Potential + Live Spinor Cloud ---
im_U = ax_2d.pcolormesh(X, Z, U0_scr, shading="auto", cmap="RdBu_r", vmin=-180, vmax=240)
ax_2d.invert_yaxis()
im_psi = ax_2d.imshow(
    prob0, extent=[x[0], x[-1], z[-1], z[0]], aspect="auto",
    cmap="inferno", alpha=0.72, vmin=0.0, vmax=np.max(prob0) * 0.85
)
gate_rects, gate_labels = {}, {}
for name, xc, w, v in gate_specs:
    r = plt.Rectangle((xc - w / 2, 15), w, 3.2, color="#d62728" if v < 0 else "#1f77b4", zorder=5)
    ax_2d.add_patch(r)
    gate_rects[name] = r
    gate_labels[name] = ax_2d.text(xc, 13.5, f"{name}\n{v:+.2f}V", ha="center", va="bottom",
                                   fontsize=7.3, fontweight="bold")
ax_2d.axhline(z_2deg, color="lime", ls="--", lw=1.0, alpha=0.5)
ax_2d.set_ylim(85, 8)
ax_2d.set_ylabel("Depth $z$ (nm)")
title_txt = ax_2d.set_title(f"Spin–Valley DQD + SET [{MODEL_TAG}] | t = 0.00 ps")
plt.colorbar(im_U, ax=ax_2d, pad=0.012, label="Screened $U$ (meV)")

# --- Top-Right: Micromagnet Stray Field Profile B_z(x), B_x(x) ---
Bz0, Bx0 = micromagnet_field(x, 0.35, state["M_mag"])
line_Bz, = ax_b.plot(x, Bz0, color="#1f77b4", lw=2.0, label="$B_z(x)$ (T)")
line_Bx, = ax_b.plot(x, Bx0, color="#d62728", lw=1.8, ls="--", label="$B_x(x)$ (T)")
ax_b.set_title("Cobalt Micromagnet Stray Field (3D)" if USING_3D_FIELDS else "Micromagnet Stray Field (Hysteretic)")
ax_b.set_xlabel("Position $x$ (nm)")
ax_b.set_ylabel("Magnetic Field (T)")
ax_b.set_ylim(-0.8, 0.8)
ax_b.legend(loc="upper right", fontsize=8.0)
ax_b.grid(alpha=0.3)

# --- Bottom-Left: Live Spin Up P(|up>) & Valley Leakage P(v_upper) ---
line_pup, = ax_spin.plot(list(t_hist), list(pup_hist), color="#9467bd", lw=2.0, label="$P(|\\uparrow\\rangle)$")
line_pv, = ax_spin.plot(list(t_hist), list(pv_hist), color="#ff7f0e", lw=1.6, ls="--", label="$P(v_+)$ leakage")
ax_spin.set_ylim(-0.05, 1.05)
ax_spin.set_xlabel("Time (ps)")
ax_spin.set_ylabel("Probability")
ax_spin.set_title("Spin Flip & Valley Leakage")
ax_spin.legend(loc="upper left", fontsize=8.0)
ax_spin.grid(alpha=0.3)

# --- Bottom-Middle: Single-Shot Elzerman SET Blip Trace ---
t_elz0, i_elz0, th0, c_up0, det0 = simulate_elzerman_shot(0.16, 0.0)
line_elz, = ax_elz.plot(t_elz0, i_elz0, color="#2ca02c", lw=1.5)
line_elz_th = ax_elz.axhline(th0, color="red", ls="--", lw=1.3, label="Threshold")
ax_elz.set_ylim(0.0, 1.45)
ax_elz.set_xlabel("Readout Window ($\\mu$s)")
ax_elz.set_ylabel("$I_{\\mathrm{SET}}$ (nA)")
elz_title = ax_elz.set_title("Single-Shot Elzerman (click button)")
ax_elz.legend(loc="upper right", fontsize=7.8)
ax_elz.grid(alpha=0.3)

# --- Bottom-Right: Live Screened SET Charge-Sensor Trace ---
line_iset, = ax_set.plot(list(t_hist), list(iset_hist), color="#17becf", lw=1.8)
ax_set.set_ylim(0.0, 1.45)
ax_set.set_xlabel("Time (ps)")
ax_set.set_ylabel("$I_{\\mathrm{SET}}$ (nA)")
ax_set.set_title("Continuous SET Readout")
ax_set.grid(alpha=0.3)

# =============================================================================
# 8. INTERACTIVE SLIDERS, HYSTERESIS & NOISE CONTROLS
# =============================================================================
sliders = {}
slider_layout = [
    ("P1",     "P1 (V)",      -0.20, 0.55,  0.22, 0, 0),
    ("BM",     "BM (V)",      -0.50, 0.20, -0.18, 0, 1),
    ("P2",     "P2 (V)",      -0.20, 0.55,  0.22, 0, 2),
    ("P_SET",  "P_SET (V)",    0.05, 0.30,  0.16, 0, 3),

    ("B0",     "B0_ext (T)",  -0.60, 0.60,  0.35, 1, 0),
    ("Ev",     "E_v (meV)",    0.10, 6.00,  3.20 if USING_3D_FIELDS else 2.20, 1, 1),
    ("V_mw",   "EDSR Amp(V)",  0.00, 0.22,  0.10, 1, 2),
    ("f_mw",   "EDSR f(THz)",  0.20, 4.50,  0.55 if USING_3D_FIELDS else 0.63, 1, 3),

    ("noise",  "1/f Noise",    0.00, 0.06,  0.015, 2, 0),
    ("B_nuc",  "Overhauser",   0.00, 0.08,  0.015, 2, 1),
]

col_x = [0.075, 0.385, 0.695]
row_y = [0.215, 0.168, 0.121, 0.074]
for key, label, vmin, vmax, vinit, col, row in slider_layout:
    ax_s = fig.add_axes([col_x[col], row_y[row], 0.19, 0.025])
    sliders[key] = Slider(ax_s, label, vmin, vmax, valinit=vinit, valfmt="%.3f" if "Noise" in label or "Over" in label else "%.2f")

ax_chk = fig.add_axes([0.695, 0.032, 0.13, 0.078])
chk_flags = CheckButtons(ax_chk, ["EDSR Drive", "TF Screening", "Noise (1/f+B)"], [False, True, True])

ax_elz_btn = fig.add_axes([0.835, 0.074, 0.13, 0.038])
btn_elz = Button(ax_elz_btn, "Elzerman Shot", color="#d1e7dd", hovercolor="#a3cfbb")

ax_pulse_btn = fig.add_axes([0.835, 0.030, 0.062, 0.036])
btn_pulse = Button(ax_pulse_btn, "Pulse", color="#cfe2ff", hovercolor="#9ec5fe")

ax_rst_btn = fig.add_axes([0.903, 0.030, 0.062, 0.036])
btn_rst = Button(ax_rst_btn, "Reset", color="#e2e3e5", hovercolor="#c6c7c8")


def on_chk(_):
    s = chk_flags.get_status()
    state["edsr_on"], state["screening_on"], state["noise_on"] = s[0], s[1], s[2]


def on_elz_shot(_):
    Bz_ro, Bx_ro = micromagnet_field(x, sliders["B0"].val, state["M_mag"])
    if state["noise_on"]:
        Bz_ro = Bz_ro + state["delta_B_nuc"]
    _, _, _, pup_now, *_ = compute_observables(state["psi"], Bz_ro, Bx_ro)
    t_ro, i_ro, th, true_up, det = simulate_elzerman_shot(sliders["P_SET"].val, pup_now)
    line_elz.set_data(t_ro, i_ro)
    line_elz_th.set_ydata([th, th])
    elz_title.set_text(f"Elzerman: True={'UP' if true_up else 'DN'} | Det={'BLIP' if det else 'FLAT'}")
    fig.canvas.draw_idle()


def on_pulse(_):
    state["pulse_timer"] = 0.55


def on_reset(_):
    state["delta_B_nuc"] = float(np.random.normal(0.0, sliders["B_nuc"].val))
    Bz_r, Bx_r = micromagnet_field(x, sliders["B0"].val, state["M_mag"])
    if state["noise_on"]:
        Bz_r = Bz_r + state["delta_B_nuc"]
    state["psi"] = make_initial_spinor(Bz_r, Bx_r)
    state["t"] = 0.0
    state["pulse_timer"] = 0.0
    t_hist.extend([0.0] * history_len)
    pup_hist.extend([0.0] * history_len)
    pv_hist.extend([0.0] * history_len)
    iset_hist.extend([float(set_current_from_charge(sliders["P_SET"].val, 1.0, 0.0, add_noise=False))] * history_len)


chk_flags.on_clicked(on_chk)
btn_elz.on_clicked(on_elz_shot)
btn_pulse.on_clicked(on_pulse)
btn_rst.on_clicked(on_reset)


# =============================================================================
# 9. ANIMATION LOOP
# =============================================================================
def update(_frame):
    psi = state["psi"]

    # Hysteretic cobalt micromagnet update (coercive field Hc ~ 0.18 T)
    B0_ext = sliders["B0"].val
    if B0_ext > 0.18:
        state["M_mag"] = min(1.0, state["M_mag"] + 0.08)
    elif B0_ext < -0.18:
        state["M_mag"] = max(-1.0, state["M_mag"] - 0.08)

    Bz_1d, Bx_1d = micromagnet_field(x, B0_ext, state["M_mag"])
    if state["noise_on"]:
        Bz_1d = Bz_1d + state["delta_B_nuc"]

    # Spin Zeeman couplings (meV) across x (with speedup factor for live viewing)
    hz_upper = 0.5 * g_x * MU_B_MEV_T * Bz_1d * ZEEMAN_SPEEDUP
    hz_lower = 0.5 * (g_x - 0.015) * MU_B_MEV_T * Bz_1d * ZEEMAN_SPEEDUP  # Valley-dependent g shift
    hx_spin = 0.5 * g_x * MU_B_MEV_T * Bx_1d * ZEEMAN_SPEEDUP

    # Valley coupling parameters (meV) with spatial step phase phi_v(x)
    Ev = sliders["Ev"].val
    hv_z = 0.5 * Ev * np.cos(phi_v_x)
    hv_x = 0.5 * Ev * np.sin(phi_v_x)

    hz_u_2d = hz_upper[np.newaxis, :]
    hz_l_2d = hz_lower[np.newaxis, :]
    hx_2d = hx_spin[np.newaxis, :]
    hvz_2d = hv_z[np.newaxis, :]
    hvx_2d = hv_x[np.newaxis, :]

    for _ in range(steps_per_frame):
        v = {name: val for name, _, _, val in gate_specs}
        for k in ("P1", "BM", "P2", "P_SET"):
            v[k] = sliders[k].val

        if state["noise_on"]:
            n_amp = sliders["noise"].val
            v["P1"] += n_amp * noise_p1.step()
            v["P2"] += n_amp * noise_p2.step()

        if state["edsr_on"]:
            v["P1"] += sliders["V_mw"].val * np.sin(2 * np.pi * sliders["f_mw"].val * state["t"])

        if state["pulse_timer"] > 0.0:
            v["P1"] -= 0.14
            v["P2"] += 0.14
            v["BM"] += 0.10

        phi_now = sum(v[name] * unit_phi[name] for name in v)
        U_bare = -1000.0 * phi_now
        if state["screening_on"]:
            U_disp, _ = apply_thomas_fermi_screening(U_bare)
        else:
            U_disp = U_bare

        U_tot = U_disp + U_static_bg
        phase_half = np.exp(-1j * U_tot * (dt / 2.0) / hbar)

        # 1. Half potential + spin-valley rotation
        for c in range(4):
            psi[c] *= phase_half
        psi[0], psi[1] = apply_pauli_rotation_2x2(psi[0], psi[1], hx_2d, hz_u_2d, dt / 2.0)
        psi[2], psi[3] = apply_pauli_rotation_2x2(psi[2], psi[3], hx_2d, hz_l_2d, dt / 2.0)
        psi[0], psi[2] = apply_pauli_rotation_2x2(psi[0], psi[2], hvx_2d, hvz_2d, dt / 2.0)
        psi[1], psi[3] = apply_pauli_rotation_2x2(psi[1], psi[3], hvx_2d, hvz_2d, dt / 2.0)

        # 2. Kinetic drift via 2D FFT
        for c in range(4):
            pk = np.fft.fft2(psi[c])
            pk *= exp_T
            psi[c] = np.fft.ifft2(pk)

        # 3. Second half potential + spin-valley rotation
        psi[0], psi[2] = apply_pauli_rotation_2x2(psi[0], psi[2], hvx_2d, hvz_2d, dt / 2.0)
        psi[1], psi[3] = apply_pauli_rotation_2x2(psi[1], psi[3], hvx_2d, hvz_2d, dt / 2.0)
        psi[0], psi[1] = apply_pauli_rotation_2x2(psi[0], psi[1], hx_2d, hz_u_2d, dt / 2.0)
        psi[2], psi[3] = apply_pauli_rotation_2x2(psi[2], psi[3], hx_2d, hz_l_2d, dt / 2.0)
        for c in range(4):
            psi[c] *= phase_half

        state["t"] += dt
        if state["pulse_timer"] > 0.0:
            state["pulse_timer"] = max(0.0, state["pulse_timer"] - dt)

    state["psi"] = psi

    # Update visuals
    prob_now, p1, p2, p_up, p_vu, sx, sy, sz = compute_observables(psi, Bz_1d, Bx_1d)
    im_U.set_array(U_disp.ravel())
    im_psi.set_data(prob_now)
    line_Bz.set_ydata(Bz_1d)
    line_Bx.set_ydata(Bx_1d)

    for name, _, _, _ in gate_specs:
        vv = v[name]
        gate_rects[name].set_color("#d62728" if vv < 0 else "#1f77b4")
        gate_labels[name].set_text(f"{name}\n{vv:+.2f}V")

    i_set = float(set_current_from_charge(v["P_SET"], p1, p2, add_noise=True))
    t_hist.append(state["t"])
    pup_hist.append(p_up)
    pv_hist.append(p_vu)
    iset_hist.append(i_set)

    t_arr = list(t_hist)
    line_pup.set_data(t_arr, list(pup_hist))
    line_pv.set_data(t_arr, list(pv_hist))
    line_iset.set_data(t_arr, list(iset_hist))
    ax_spin.set_xlim(min(t_arr), max(t_arr) + 1e-6)
    ax_set.set_xlim(min(t_arr), max(t_arr) + 1e-6)

    title_txt.set_text(
        f"Spin–Valley DQD + SET [{MODEL_TAG}] | t={state['t']:.2f} ps | M={state['M_mag']:+.2f} | "
        f"P(↑)={p_up:.2f} | P(v+)={p_vu:.2f} | S=({sx:+.2f},{sy:+.2f},{sz:+.2f})"
    )
    return (im_U, im_psi, line_Bz, line_Bx, line_pup, line_pv, line_iset, title_txt)


anim = FuncAnimation(fig, update, interval=35, blit=False, cache_frame_data=False)
plt.show()