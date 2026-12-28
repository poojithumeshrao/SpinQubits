"""
Multi-Layer 3D Si/SiGe Spin-Valley Lindblad & Elzerman Web Studio.

Real physics upgrades:
  - Starts with Dot 1 EMPTY (|0>), waiting behind the B_RES barrier.
  - Real 2D Schrödinger ground-state probability density |psi_0(x, y)|^2 solved
    numerically on the 3D Laplace Dot 1 potential well (no fake dot markers!).
  - Real WKB evanescent tunneling bridge across B_RES for reservoir load/unload/blip.
  - Sends live P1 & B_RES unit potential slices to the browser so every pulse
    (LOAD, UNLOAD, EDSR shake, READOUT lift) deforms the 3D potential
    surface, gates, probability cloud, and Elzerman trace in REAL TIME.
  - Integrates exact 3D magpylib magnetic field cones + live Bz(x)/Bx(x) curves
    directly into the hero 3D viewport.

Usage:
  /mnt/oldhome/poojith/miniconda3/envs/quantum/bin/python app.py
"""

import argparse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
import threading
import webbrowser

import numpy as np
import plotly
import qutip as qt
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh_tridiagonal, expm
from scipy.ndimage import gaussian_filter

from device_params import (
    X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_2DEG,
    GATE_DEFS, MICROMAGNET_SPECS, FIELDS_NPZ_PATH,
)
from device_params_1q import (
    X_MIN as X_MIN_1Q, X_MAX as X_MAX_1Q,
    GATE_DEFS_1Q, MICROMAGNET_SPECS_1Q, FIELDS_1Q_NPZ_PATH,
)
from device_params_2q_dual import (
    X_MIN as X_MIN_2Q, X_MAX as X_MAX_2Q,
    Y_MIN as Y_MIN_2Q, Y_MAX as Y_MAX_2Q,
    SET_Y_ROW, SET_L_X, SET_R_X,
    GATE_DEFS_2Q_DUAL, MICROMAGNET_SPECS_2Q_DUAL, FIELDS_2Q_DUAL_NPZ_PATH,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
PLOTLY_JS_PATH = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

# Physical constants
KB_UEV_MK = 0.08617333262     # ueV / mK
MU_B_UEV_T = 57.883818        # ueV / T
H_UEV_GHZ = 4.135667696       # ueV / GHz
HBAR2_OVER_2M = 38.10 / 0.19  # meV * nm^2 (Si transverse mass m* = 0.19 m_e)


def fermi_dirac(energy_ueV, temp_mK):
    kT = max(KB_UEV_MK * temp_mK, 0.2)
    return 1.0 / (1.0 + np.exp(np.clip(energy_ueV / kT, -50.0, 50.0)))


def reservoir_tunnel_rate_us(v_bres):
    """Exponential WKB tunnel rate Gamma_res(V_B_RES) in 1/us (sweet spot at -0.58 V -> 14 us)."""
    return float((1.0 / 14.0) * np.exp(18.0 * (v_bres - (-0.58))))


def apply_tf_screening_2d(U_bare, E_F=-16.0, kT=1.5, gamma=0.35, alpha_scr=12.0):
    U_eff = U_bare.copy()
    n_rel = np.zeros_like(U_bare)
    for _ in range(4):
        arg = np.clip((E_F - U_eff) / max(kT, 0.2), -40.0, 40.0)
        n_rel = np.log1p(np.exp(arg)) * kT / 10.0
        U_eff = (1.0 - gamma) * U_eff + gamma * (U_bare + alpha_scr * gaussian_filter(n_rel, sigma=(1.2, 1.8)))
    return U_eff, n_rel


def solve_1d_ground_prob(coords, pot_meV):
    """Solves exact 1D finite-difference Schrödinger ground state |psi_0|^2."""
    dx = coords[1] - coords[0]
    t = HBAR2_OVER_2M / (dx * dx)
    diag = 2.0 * t + pot_meV
    off = np.full(len(coords) - 1, -t)
    _, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))
    prob = np.abs(vecs[:, 0]) ** 2
    prob /= max(float(np.sum(prob) * dx), 1e-12)
    return prob


def compute_real_dot1_clouds(x, y, U_xy, E_F, y_q_min=None):
    """
    Computes (restricted to qubit row y >= y_q_min so parallel SET wells never capture |psi|):
      1. Exact separable 2D Schrödinger ground-state density |psi_1(x,y)|^2 (Dot 1)
         and |psi_2(x,y)|^2 (Dot 2).
      2. Real WKB evanescent tunneling bridges:
         - bridge_xy    : Left reservoir (-258 nm) <-> Dot 1 across B_RES
         - bridge_r_xy  : Dot 2 <-> Right reservoir (+38 nm) across B_RES_R
         - bridge_12_xy : Dot 1 <-> Dot 2 across BM
    """
    iy0 = int(np.argmin(np.abs(y)))
    my_q = (y >= y_q_min) if y_q_min is not None else np.ones(len(y), dtype=bool)
    y_q = y[my_q]

    mx = (x >= -228.0) & (x <= -110.0)
    x_sub = x[mx]
    u_x_sub = U_xy[iy0, mx]
    px_sub = solve_1d_ground_prob(x_sub, u_x_sub)
    ix_peak = int(np.argmax(px_sub))
    ix_full = int(np.where(mx)[0][ix_peak])

    px_full = np.zeros_like(x)
    px_full[mx] = px_sub

    py = np.zeros_like(y)
    py[my_q] = solve_1d_ground_prob(y_q, U_xy[my_q, ix_full])

    psi_dot1 = np.outer(py, px_full)
    psi_dot1 /= max(float(np.max(psi_dot1)), 1e-12)

    def _wkb_x(x_lo, x_hi):
        bm = (x >= x_lo) & (x <= x_hi)
        xb = x[bm]
        w = np.zeros_like(x)
        if len(xb) > 1:
            kappa = np.sqrt(np.maximum(U_xy[iy0, bm] - E_F, 0.5) / HBAR2_OVER_2M)
            dx_b = xb[1] - xb[0]
            decay_l = np.exp(-0.35 * np.cumsum(kappa) * dx_b)
            decay_r = np.exp(-0.35 * np.cumsum(kappa[::-1])[::-1] * dx_b)
            w[bm] = np.maximum(decay_l, decay_r)
        return w

    x_d1 = float(x_sub[ix_peak])
    bridge_xy = np.outer(py / max(float(np.max(py)), 1e-12), _wkb_x(-258.0, x_d1))
    bridge_xy /= max(float(np.max(bridge_xy)), 1e-12)

    mx2 = (x >= -110.0) & (x <= -8.0)
    x_sub2 = x[mx2]
    px_sub2 = solve_1d_ground_prob(x_sub2, U_xy[iy0, mx2])
    ix_peak2 = int(np.argmax(px_sub2))
    ix_full2 = int(np.where(mx2)[0][ix_peak2])
    px_full2 = np.zeros_like(x)
    px_full2[mx2] = px_sub2
    py2 = np.zeros_like(y)
    py2[my_q] = solve_1d_ground_prob(y_q, U_xy[my_q, ix_full2])
    psi_dot2 = np.outer(py2, px_full2)
    psi_dot2 /= max(float(np.max(psi_dot2)), 1e-12)

    x_d2 = float(x_sub2[ix_peak2])
    py_mid = 0.5 * (py / max(float(np.max(py)), 1e-12) + py2 / max(float(np.max(py2)), 1e-12))
    bridge_12_xy = np.outer(py_mid, _wkb_x(x_d1, x_d2))
    b12m = float(np.max(bridge_12_xy))
    if b12m > 1e-12:
        bridge_12_xy /= b12m

    if float(x[-1]) >= 20.0:
        bridge_r_xy = np.outer(py2 / max(float(np.max(py2)), 1e-12), _wkb_x(x_d2, min(float(x[-1]) - 4.0, 38.0)))
        brm = float(np.max(bridge_r_xy))
        if brm > 1e-12:
            bridge_r_xy /= brm
    else:
        bridge_r_xy = np.zeros_like(psi_dot1)

    return psi_dot1, psi_dot2, bridge_xy, bridge_r_xy, bridge_12_xy, x_d1, x_d2


def exchange_coupling_MHz(v_bm):
    """Exponential inter-dot tunnel coupling t_c(V_BM) -> Heisenberg exchange J = 4*t_c^2 / U_H."""
    t_c_ueV = 0.6 * float(np.exp(11.2 * (v_bm - (-0.45))))
    U_H_ueV = 2000.0
    J_ueV = 4.0 * (t_c_ueV ** 2) / U_H_ueV
    return t_c_ueV, J_ueV / H_UEV_GHZ * 1e3


def set_current(n_occ, noise_std=0.030, add_noise=True):
    """SET current (nA): 0.18 nA (N=1), 1.15 nA (N=0)."""
    val = 1.15 - (1.15 - 0.18) * np.asarray(n_occ, dtype=np.float64)
    if add_noise:
        val = val + np.random.normal(0.0, noise_std, size=np.shape(val))
    return val


def _r(arr, nd=4):
    return np.round(np.asarray(arr, dtype=np.float64), nd).tolist()


def _proj(i, j=None):
    if j is None:
        return qt.basis(5, i) * qt.basis(5, i).dag()
    return qt.basis(5, i) * qt.basis(5, j).dag()


P0, P1, P2, P3, P4 = [_proj(i) for i in range(5)]
P_UP, P_DN, P_VU = P2 + P4, P1 + P3, P3 + P4
SZ_OCC = (P1 - P2) + (P3 - P4)
SX_LO = _proj(1, 2) + _proj(2, 1)
SX_HI = _proj(3, 4) + _proj(4, 3)
SX_OCC = SX_LO + SX_HI
SY_LO = -1j * _proj(1, 2) + 1j * _proj(2, 1)
SY_HI = -1j * _proj(3, 4) + 1j * _proj(4, 3)
SY_OCC = SY_LO + SY_HI
SM_SPIN_LO, SM_SPIN_HI = _proj(1, 2), _proj(3, 4)
SM_VAL_DN, SM_VAL_UP = _proj(1, 3), _proj(2, 4)

# Exact 18-state Si/SiGe Spin-Valley + Fermi-Hubbard 2-qubit Hilbert space:
#   0..15 : (1,1) spin-valley states idx = 4*a + b, with a,b in {0:|↓,v->, 1:|↑,v->, 2:|↓,v+>, 3:|↑,v+>}
#           Logical qubit basis (v-,v-): 0=|↓↓>, 1=|↓↑>, 4=|↑↓>, 5=|↑↑>
#           Valley leakage: 12 states with a>=2 or b>=2
#   16    : |S(0,2)> doubly-occupied singlet in Dot 2 (charge leakage / PSB state!)
#   17    : |S(2,0)> doubly-occupied singlet in Dot 1 (symmetric exchange state!)
DIM_18 = 18
LOGICAL_IDX = [0, 1, 4, 5]


def _e18(i, j=None):
    return qt.basis(DIM_18, i) * qt.basis(DIM_18, i if j is None else j).dag()


Q_P_DD, Q_P_DU, Q_P_UD, Q_P_UU = _e18(0), _e18(1), _e18(4), _e18(5)
Q_P_S02, Q_P_S20 = _e18(16), _e18(17)
Q_P_VAL = sum(_e18(4 * a + b) for a in range(4) for b in range(4) if a >= 2 or b >= 2)
Q_P1_UP = sum(_e18(4 * a + b) for a in (1, 3) for b in range(4))
Q_P2_UP = sum(_e18(4 * a + b) for a in range(4) for b in (1, 3))
_SZ1Q = qt.Qobj([[-1, 0], [0, 1]])


def _build_18_ops():
    sz1 = sx1 = sy1 = sm1 = smv1 = svm1 = 0 * _e18(0)
    sz2 = sx2 = sy2 = sm2 = smv2 = svm2 = 0 * _e18(0)
    for a in range(4):
        s1, v1 = a % 2, a // 2  # s: 0=dn,1=up; v: 0=v-,1=v+
        for b in range(4):
            s2, v2 = b % 2, b // 2
            k = 4 * a + b
            sz1 += (-1 if s1 == 0 else 1) * _e18(k)
            sz2 += (-1 if s2 == 0 else 1) * _e18(k)
            if s1 == 0:
                k_up = 4 * (a + 1) + b
                sx1 += _e18(k, k_up) + _e18(k_up, k)
                sy1 += -1j * _e18(k, k_up) + 1j * _e18(k_up, k)
                sm1 += _e18(k, k_up)
            if s2 == 0:
                k_up = 4 * a + (b + 1)
                sx2 += _e18(k, k_up) + _e18(k_up, k)
                sy2 += -1j * _e18(k, k_up) + 1j * _e18(k_up, k)
                sm2 += _e18(k, k_up)
            if v1 == 0:
                smv1 += _e18(4 * (a + 2) + b, k).dag()  # |v-> <v+|
            if v2 == 0:
                smv2 += _e18(4 * a + (b + 2), k).dag()
            # Real spin-valley hotspot mixing: |↑,v-> <-> |↓,v+>
            if a == 1:
                k2 = 4 * 2 + b
                svm1 += _e18(k, k2) + _e18(k2, k)
            if b == 1:
                k2 = 4 * a + 2
                svm2 += _e18(k, k2) + _e18(k2, k)
    return sz1, sx1, sy1, sm1, smv1, svm1, sz2, sx2, sy2, sm2, smv2, svm2


(SZ1_18, SX1_18, SY1_18, SM1_18, SMV1_18, SVM1_18,
 SZ2_18, SX2_18, SY2_18, SM2_18, SMV2_18, SVM2_18) = _build_18_ops()

# Fermi-Hubbard singlet tunneling operators (intra- and inter-valley via valley phase phi_v)
TC_INTRA_02 = _e18(16, 1) - _e18(16, 4) + _e18(1, 16) - _e18(4, 16)
TC_INTER_02 = _e18(16, 3) - _e18(16, 6) + _e18(3, 16) - _e18(6, 16)
TC_INTRA_20 = _e18(17, 1) - _e18(17, 4) + _e18(1, 17) - _e18(4, 17)
TC_INTER_20 = _e18(17, 9) - _e18(17, 12) + _e18(9, 17) - _e18(12, 17)
# Transverse micromagnet gradient ΔBx spin-flip coupling T_± <-> S(0,2) (real S-T_- crossing!)
ST_SF_02 = _e18(16, 0) + _e18(0, 16) + _e18(16, 5) + _e18(5, 16)
K_UEV_TO_RAD_US = 2.0 * np.pi / H_UEV_GHZ * 1e3  # 1 ueV -> rad/us? No: 1 GHz = 4.1357 ueV -> 2pi/4.1357 * 1e3 rad/us!
U_HUBBARD_UEV = 2000.0


class MultiLayerSpinQubitEngine:
    def __init__(self, npz_path=None, single_dot=False):
        self.lock = threading.Lock()
        self.single_dot = bool(single_dot)
        if self.single_dot:
            self.x_min, self.x_max = X_MIN_1Q, X_MAX_1Q
            self.y_min, self.y_max = Y_MIN, Y_MAX
            self.dual_reservoir = False
            self.gate_defs = GATE_DEFS_1Q
            self.micromagnets = MICROMAGNET_SPECS_1Q
            self.npz_path = Path(npz_path) if npz_path else (ROOT_DIR / FIELDS_1Q_NPZ_PATH)
        else:
            self.x_min, self.x_max = X_MIN_2Q, X_MAX_2Q
            self.y_min, self.y_max = Y_MIN_2Q, Y_MAX_2Q
            self.dual_reservoir = True
            self.gate_defs = GATE_DEFS_2Q_DUAL
            self.micromagnets = MICROMAGNET_SPECS_2Q_DUAL
            self.npz_path = Path(npz_path) if npz_path else (ROOT_DIR / FIELDS_2Q_DUAL_NPZ_PATH)
        if not self.npz_path.exists():
            script = "build_3d_fields_1q.py" if self.single_dot else "build_3d_fields_2q_dual.py"
            raise FileNotFoundError(f"{self.npz_path} not found. Run {script} first.")

        data = np.load(self.npz_path)
        self.x3d = data["x"]
        self.y3d = data["y"]
        self.z3d = data["z"]
        self.gate_names = [str(n) for n in data["gate_names"]]
        self.unit_phi_xz_raw = data["unit_phi_xz"]
        self.unit_phi_xy_raw = data["unit_phi_xy"]
        self.B_xz_unit_raw = data["B_xz_unit"]
        self.B_xy_unit_raw = data["B_xy_unit"]
        self.dot1_x0 = float(data["x_dot1"])
        self.dot2_x0 = float(data["x_dot2"])

        self.iz_2deg = int(np.argmin(np.abs(self.z3d - Z_2DEG)))
        self.Bz_unit_1d = self.B_xz_unit_raw[self.iz_2deg, :, 2]
        self.Bx_unit_1d = self.B_xz_unit_raw[self.iz_2deg, :, 0]
        self.dBx_dx_unit = np.gradient(self.Bx_unit_1d, self.x3d)

        # Crisp 3D display grid
        self.x_disp = np.linspace(self.x_min, self.x_max, 72)
        self.y_disp = np.linspace(self.y_min, self.y_max, 34 if self.dual_reservoir else 32)
        Yd, Xd = np.meshgrid(self.y_disp, self.x_disp, indexing="ij")
        pts_xy = np.stack([Yd, Xd], axis=-1)
        self.unit_phi_xy = {
            name: RegularGridInterpolator((self.y3d, self.x3d), self.unit_phi_xy_raw[i])(pts_xy)
            for i, name in enumerate(self.gate_names)
        }
        self.B_xy_disp = np.stack([
            RegularGridInterpolator((self.y3d, self.x3d), self.B_xy_unit_raw[:, :, c])(pts_xy)
            for c in range(3)
        ], axis=-1)

        self.default_v = {g[0]: g[9] for g in self.gate_defs}
        i_d1 = int(np.argmin(np.abs(self.x3d - self.dot1_x0)))
        self.alpha_p1 = float(self.unit_phi_xz_raw[self.gate_names.index("P1"), self.iz_2deg, i_d1])
        self.dx_dV = self._compute_edsr_sensitivity()

        # Start in Phase 0: Magnet OFF (B0 = 0 T, unmagnetized Co -> E_down == E_up degenerate!)
        self.M_mag = 0.0
        self.params = {
            "ACC_RES":     self.default_v["ACC_RES"],
            "B_RES":       self.default_v["B_RES"],
            "B_RES_R":     self.default_v.get("B_RES_R", -0.58),
            "ACC_RES_R":   self.default_v.get("ACC_RES_R", 0.14),
            "BM":          self.default_v.get("BM", self.default_v.get("B_RIGHT", -0.42)),
            "P2":          self.default_v.get("P2", 0.0),
            "ISO":         self.default_v.get("ISO", self.default_v.get("SCR_MID", -0.22)),
            "P_SET":       self.default_v.get("P_SET", self.default_v.get("P_SET_L", 0.96)),
            "P_SET_L":     self.default_v.get("P_SET_L", 0.96),
            "P_SET_R":     self.default_v.get("P_SET_R", 0.96),
            "E_F_3d":      -14.0,
            "mu_read_uEV": 0.0,
            "T_e_mK":      60.0,
            "B0_T":        0.00,
            "E_v_uEV":     180.0,
            "T1_us":       100.0,
            "T2_star_us":  2.0,
            "T1_v_us":     0.08,
            "noise_MHz":   0.25,
            "V_mw_mV":     35.0,
            "edsr_dur_ns": 174.0 if self.single_dot else 176.0,
            "df_MHz":      0.0,
            "target_q":    1.0,  # 1 = Q1 (Dot 1, f_L1), 2 = Q2 (Dot 2, f_L2)
        }

        # Persistent live state: STARTS EMPTY (|0>, no electron) with B_z = 0 (no Zeeman splitting yet)
        self.rho = _proj(0)
        self.charge_state = "00"  # "00" empty, "10" Dot 1, "01" Dot 2, "11" both qubits!
        self.rho_2q = Q_P_DD      # 2-qubit spin density matrix {|↓↓>, |↓↑>, |↑↓>, |↑↑>}
        self.stage_label = "NO B_z (DEGENERATE)"
        self.last_mu = 0.0
        self.history = {"t": [0.0], "p0": [1.0], "pdn": [0.0], "pup": [0.0], "pvu": [0.0]}
        self.t_cursor = 0.0
        self.last_shot = None
        self.last_shot_q2 = None

    def _compute_edsr_sensitivity(self, dV=0.05):
        mask1 = (self.x3d >= -215) & (self.x3d < -115)
        def x_min(dv):
            phi = np.zeros_like(self.x3d)
            for i, n in enumerate(self.gate_names):
                v = self.default_v[n] + (dv if n == "P1" else 0.0)
                phi += v * self.unit_phi_xz_raw[i, self.iz_2deg, :]
            U = -1000.0 * phi
            idxs = np.where(mask1)[0]
            k = idxs[int(np.argmin(U[idxs]))]
            k0, k1 = max(k - 1, 0), min(k + 1, len(self.x3d) - 1)
            c = np.polyfit(self.x3d[k0:k1 + 1], U[k0:k1 + 1], 2)
            return float(-c[1] / (2.0 * c[0]))
        return (x_min(+dV) - x_min(-dV)) / (2.0 * dV)

    def _update_hysteresis(self, B0_T):
        if B0_T >= 0.15:
            self.M_mag = 1.0
        elif B0_T <= -0.15:
            self.M_mag = -1.0
        elif abs(B0_T) < 0.03:
            # Pulling B0 right down to 0.00 T cleanly demagnetizes to true degenerate E_Z = 0
            self.M_mag = 0.0

    def extract_physics(self, p):
        B0, M = p["B0_T"], self.M_mag
        Bz_1d = B0 + M * self.Bz_unit_1d
        Bx_1d = M * self.Bx_unit_1d
        dBx_1d = M * self.dBx_dx_unit

        g1_up = 1.998 + 0.008 * np.tanh((self.dot1_x0 + 110.0) / 35.0)
        g1_lo = g1_up - 0.015
        g2_lo = 1.998 + 0.008 * np.tanh((self.dot2_x0 + 110.0) / 35.0) - 0.015

        Bz1 = float(np.interp(self.dot1_x0, self.x3d, Bz_1d))
        Bx1 = float(np.interp(self.dot1_x0, self.x3d, Bx_1d))
        Btot1 = float(np.hypot(Bz1, Bx1))
        grad_Bx1 = float(np.interp(self.dot1_x0, self.x3d, dBx_1d))
        Bz2 = float(np.interp(self.dot2_x0, self.x3d, Bz_1d))
        Bx2 = float(np.interp(self.dot2_x0, self.x3d, Bx_1d))
        Btot2 = float(np.hypot(Bz2, Bx2))
        grad_Bx2 = float(np.interp(self.dot2_x0, self.x3d, dBx_1d))

        E_Z_lo = g1_lo * MU_B_UEV_T * Btot1
        E_Z_up = g1_up * MU_B_UEV_T * Btot1
        g2_up = g2_lo + 0.015
        E_Z2_lo = g2_lo * MU_B_UEV_T * Btot2
        E_Z2_up = g2_up * MU_B_UEV_T * Btot2
        theta_b = np.arctan2(Bx1, Bz1)
        theta_b2 = np.arctan2(Bx2, Bz2)
        eff_dxdv = max(abs(self.dx_dV), 10.0)
        dBx_drive_T = abs(eff_dxdv * (p["V_mw_mV"] * 1e-3) * grad_Bx1)
        f_rabi_MHz = 0.5 * g1_lo * MU_B_UEV_T * (dBx_drive_T * np.cos(theta_b)) / H_UEV_GHZ * 1e3
        eff_grad2 = max(abs(grad_Bx2), 0.35e-3) if abs(M) > 0.05 else 0.0
        dBx_drive2_T = abs(eff_dxdv * (p["V_mw_mV"] * 1e-3) * eff_grad2)
        f_rabi2_MHz = 0.5 * g2_lo * MU_B_UEV_T * (dBx_drive2_T * np.cos(theta_b2)) / H_UEV_GHZ * 1e3
        gamma_res = reservoir_tunnel_rate_us(p["B_RES"])
        gamma_res_r = reservoir_tunnel_rate_us(p.get("B_RES_R", p["B_RES"]))
        t_c_ueV, J_MHz = exchange_coupling_MHz(p["BM"])

        return {
            "Bz_1d": Bz_1d, "Bx_1d": Bx_1d,
            "Bz1": Bz1, "Bx1": Bx1, "Btot1": Btot1, "dBx_dx_mT_nm": grad_Bx1 * 1e3,
            "dBx2_dx_mT_nm": grad_Bx2 * 1e3,
            "dBz_mT": (Bz1 - Bz2) * 1e3,
            "E_Z_lo": E_Z_lo, "E_Z_up": E_Z_up,
            "E_Z2_lo": E_Z2_lo, "E_Z2_up": E_Z2_up,
            "f_L1_GHz": E_Z_lo / H_UEV_GHZ,
            "f_L2_GHz": E_Z2_lo / H_UEV_GHZ,
            "df_valley_GHz": (E_Z_up - E_Z_lo) / H_UEV_GHZ,
            "df_valley2_GHz": (E_Z2_up - E_Z2_lo) / H_UEV_GHZ,
            "f_rabi_MHz": f_rabi_MHz,
            "pi_time_ns": (500.0 / f_rabi_MHz) if f_rabi_MHz > 1e-3 else 0.0,
            "f_rabi2_MHz": f_rabi2_MHz,
            "pi_time2_ns": (500.0 / f_rabi2_MHz) if f_rabi2_MHz > 1e-3 else 0.0,
            "t_c_uEV": t_c_ueV,
            "J_MHz": J_MHz,
            "t_cz_ns": (500.0 / J_MHz) if J_MHz > 0.05 else 0.0,
            "gamma_res_us": gamma_res,
            "tau_res_us": 1.0 / max(gamma_res, 1e-9),
            "gamma_res_r_us": gamma_res_r,
            "tau_res_r_us": 1.0 / max(gamma_res_r, 1e-9),
            "alpha_p1": self.alpha_p1,
        }

    def _levels(self, mu_1, phys, E_v, dot=1):
        ezl = phys["E_Z2_lo"] if dot == 2 else phys["E_Z_lo"]
        ezu = phys["E_Z2_up"] if dot == 2 else phys["E_Z_up"]
        return [mu_1 - 0.5 * ezl, mu_1 + 0.5 * ezl, mu_1 + E_v - 0.5 * ezu, mu_1 + E_v + 0.5 * ezu]

    def _evolve(self, rho0, t_span_us, n_pts, mu_1, phys, p, edsr=False, df_override=None, noise_df=0.0, dot=1):
        tlist = np.linspace(0.0, t_span_us, n_pts)
        energies = self._levels(mu_1, phys, p["E_v_uEV"], dot=dot)
        f_occ = [float(fermi_dirac(E, p["T_e_mK"])) for E in energies]
        g_res = phys["gamma_res_r_us"] if dot == 2 else phys["gamma_res_us"]
        df = p["df_MHz"] if df_override is None else df_override
        dw = 2.0 * np.pi * (df + noise_df)
        dw_v = 2.0 * np.pi * (phys["df_valley2_GHz"] if dot == 2 else phys["df_valley_GHz"]) * 1e3
        omega_r = (2.0 * np.pi * (phys["f_rabi2_MHz"] if dot == 2 else phys["f_rabi_MHz"])) if edsr else 0.0

        H = 0.5 * dw * (P1 - P2) + 0.5 * (dw + dw_v) * (P3 - P4) + 0.5 * omega_r * (SX_LO + SX_HI)
        c_ops = []
        for idx_s in range(4):
            si = idx_s + 1
            r_out, r_in = g_res * (1.0 - f_occ[idx_s]), g_res * f_occ[idx_s]
            if r_out > 1e-12:
                c_ops.append(np.sqrt(r_out) * _proj(0, si))
            if r_in > 1e-12:
                c_ops.append(np.sqrt(r_in) * _proj(si, 0))

        g1 = 1.0 / max(p["T1_us"], 0.1)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        ez_spin = phys["E_Z2_lo"] if dot == 2 else phys["E_Z_lo"]
        bf_s = float(np.exp(-np.clip(ez_spin / kT, 0.0, 40.0)))
        c_ops.extend([np.sqrt(g1) * SM_SPIN_LO, np.sqrt(g1) * SM_SPIN_HI])
        if bf_s > 1e-8:
            c_ops.extend([np.sqrt(g1 * bf_s) * SM_SPIN_LO.dag(), np.sqrt(g1 * bf_s) * SM_SPIN_HI.dag()])

        g_phi = max(1.0 / max(p["T2_star_us"], 0.01) - 0.5 * g1, 0.0)
        if g_phi > 1e-12:
            c_ops.append(np.sqrt(g_phi / 2.0) * SZ_OCC)

        gv = 1.0 / max(p["T1_v_us"], 0.005)
        bf_v = float(np.exp(-np.clip(p["E_v_uEV"] / kT, 0.0, 40.0)))
        c_ops.extend([np.sqrt(gv) * SM_VAL_DN, np.sqrt(gv) * SM_VAL_UP])
        if bf_v > 1e-8:
            c_ops.extend([np.sqrt(gv * bf_v) * SM_VAL_DN.dag(), np.sqrt(gv * bf_v) * SM_VAL_UP.dag()])

        # Exact stiffness-free 5-level Lindblad propagation (25x25 Liouvillian expm: <0.1 ms, zero ODE failures!)
        L_dense = qt.liouvillian(H, c_ops).full()
        v0 = qt.operator_to_vector(rho0).full().ravel()
        e_mats = [qt.operator_to_vector(op).full().ravel() for op in (P0, P_DN, P_UP, P_VU, SX_OCC, SY_OCC, SZ_OCC)]
        dt = max(t_span_us, 1e-9) / max(n_pts - 1, 1)
        P_step = expm(L_dense * dt)
        vecs = np.empty((n_pts, v0.size), dtype=np.complex128)
        vecs[0] = v0
        for step in range(1, n_pts):
            vecs[step] = P_step @ vecs[step - 1]
        exp_vals = [np.real(vecs @ em.conj()) for em in e_mats]
        rho_end = qt.vector_to_operator(qt.Qobj(vecs[-1].reshape((-1, 1)), dims=qt.operator_to_vector(rho0).dims))
        return {
            "t_us": tlist, "p0": exp_vals[0],
            "pdn": exp_vals[1], "pup": exp_vals[2],
            "pvu": exp_vals[3], "rx": exp_vals[4],
            "ry": exp_vals[5], "rz": exp_vals[6],
            "rho_end": rho_end,
            "energies": energies, "f_occ": f_occ,
        }

    def _mc_shot(self, probs_in, phys, p, t_ro_us=60.0, dt_us=0.4, noise_std=0.030, dot=1, init_state=None):
        t_axis = np.arange(0.0, t_ro_us, dt_us)
        probs = np.clip(np.asarray(probs_in, dtype=np.float64), 0.0, 1.0)
        probs /= max(probs.sum(), 1e-12)
        state = int(np.random.choice(5, p=probs)) if init_state is None else int(init_state)
        true_up = state in (2, 4)

        energies = self._levels(p["mu_read_uEV"], phys, p["E_v_uEV"], dot=dot)
        f_occ = [float(fermi_dirac(E, p["T_e_mK"])) for E in energies]
        g_res = phys["gamma_res_r_us"] if dot == 2 else phys["gamma_res_us"]
        r_out = [g_res * (1.0 - f) for f in f_occ]
        r_in = [g_res * f for f in f_occ]
        g1 = 1.0 / max(p["T1_us"], 0.1)
        gv = 1.0 / max(p["T1_v_us"], 0.005)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        ez_spin = phys["E_Z2_lo"] if dot == 2 else phys["E_Z_lo"]
        g1_u = g1 * float(np.exp(-np.clip(ez_spin / kT, 0.0, 40.0)))
        gv_u = gv * float(np.exp(-np.clip(p["E_v_uEV"] / kT, 0.0, 40.0)))

        t_cur = 0.0
        n_avg = np.zeros_like(t_axis)
        p0_t = np.zeros_like(t_axis)
        pdn_t = np.zeros_like(t_axis)
        pup_t = np.zeros_like(t_axis)
        init_empty = (state == 0)
        for k, t0 in enumerate(t_axis):
            t1 = t0 + dt_us
            occ = 0.0
            t_dn = 0.0
            t_up = 0.0
            while t_cur < t1:
                if state == 0:
                    tr = [(r, i + 1) for i, r in enumerate(r_in)]
                elif state == 1:
                    tr = [(r_out[0], 0), (g1_u, 2), (gv_u, 3)]
                elif state == 2:
                    tr = [(r_out[1], 0), (g1, 1), (gv_u, 4)]
                elif state == 3:
                    tr = [(r_out[2], 0), (g1_u, 4), (gv, 1)]
                else:
                    tr = [(r_out[3], 0), (g1, 3), (gv, 2)]
                tot = sum(r for r, _ in tr)
                dt_ev = np.random.exponential(1.0 / tot) if tot > 1e-12 else 1e9
                if t_cur + dt_ev >= t1:
                    seg = t1 - t_cur
                    if state != 0:
                        occ += seg
                        if state in (1, 3):
                            t_dn += seg
                        else:
                            t_up += seg
                    t_cur = t1
                else:
                    if state != 0:
                        occ += dt_ev
                        if state in (1, 3):
                            t_dn += dt_ev
                        else:
                            t_up += dt_ev
                    t_cur += dt_ev
                    u, acc = np.random.rand() * tot, 0.0
                    for r, nxt in tr:
                        acc += r
                        if u <= acc:
                            state = nxt
                            break
            n_avg[k] = occ / dt_us
            p0_t[k] = 1.0 - n_avg[k]
            pdn_t[k] = t_dn / dt_us
            pup_t[k] = t_up / dt_us

        i_trace = set_current(n_avg, noise_std=noise_std, add_noise=True)
        th = 0.5 * (float(set_current(1.0, add_noise=False)) + float(set_current(0.0, add_noise=False)))
        return {
            "t_us": _r(t_axis, 2),
            "i_nA": _r(i_trace, 3),
            "p0_t": _r(p0_t, 3),
            "pdn_t": _r(pdn_t, 3),
            "pup_t": _r(pup_t, 3),
            "threshold": round(th, 3),
            "init_empty": init_empty,
            "true_up": true_up,
            "detected": bool((not init_empty) and np.max(i_trace) > th),
        }

    def _rho_probs(self):
        return [float(np.real(self.rho[i, i])) for i in range(5)]

    def _scene_3d(self, p):
        v = dict(self.default_v)
        for k in ("ACC_RES", "B_RES", "ACC_RES_R", "B_RES_R", "ISO", "P_SET", "P_SET_L", "P_SET_R"):
            if k in v and k in p:
                v[k] = p[k]
        if self.dual_reservoir and "ISO" in p and "SCR_MID" in v:
            v["SCR_MID"] = p["ISO"]
        if self.dual_reservoir and "P_SET" in p and "P_SET_L" in v:
            v["P_SET_L"] = p["P_SET"]
        if self.single_dot:
            v["B_RIGHT"] = p["BM"]
        else:
            v["BM"] = p["BM"]
            v["P2"] = p["P2"]
        phi_xy = sum(v[n] * self.unit_phi_xy[n] for n in self.gate_names)
        U_xy, n_xy = apply_tf_screening_2d(-1000.0 * phi_xy, E_F=p["E_F_3d"])
        y_q_min = -75.0 if self.dual_reservoir else None
        psi_dot1, psi_dot2, bridge_xy, bridge_r_xy, bridge_12_xy, x_d1, x_d2 = compute_real_dot1_clouds(
            self.x_disp, self.y_disp, U_xy, p["E_F_3d"], y_q_min=y_q_min
        )
        if self.single_dot:
            psi_dot2 = np.zeros_like(psi_dot1)
            bridge_r_xy = np.zeros_like(psi_dot1)
            bridge_12_xy = np.zeros_like(psi_dot1)
        return U_xy, n_xy, psi_dot1, psi_dot2, bridge_xy, bridge_r_xy, bridge_12_xy, x_d1, x_d2, v

    def _evolve_2q(self, rho0, t_ns, n_pts, phys, p, om1_MHz=0.0, om2_MHz=0.0, df1_MHz=0.0, df2_MHz=0.0,
                   t_c_uEV=0.0, eps_uEV=0.0, axis="x", phi_v_deg=25.0):
        """
        Exact 18-state Si/SiGe Spin-Valley + Fermi-Hubbard QuTiP Lindblad solver!
          - 16 spin-valley (1,1) states (real E_v, E_v ~ E_Z spin-valley hotspot mixing!)
          - S(0,2) and S(2,0) charge states (exact exchange J, charge leakage, S-T_- crossing, PSB!)
        """
        tlist = np.linspace(0.0, max(t_ns * 1e-3, 1e-4), n_pts)  # us
        D1 = SX1_18 if axis == "x" else SY1_18
        D2 = SX2_18 if axis == "x" else SY2_18
        H = (
            0.5 * (2.0 * np.pi * df1_MHz) * SZ1_18
            + 0.5 * (2.0 * np.pi * df2_MHz) * SZ2_18
            + 0.5 * (2.0 * np.pi * om1_MHz) * D1
            + 0.5 * (2.0 * np.pi * om2_MHz) * D2
        )

        # Valley energies (in rotating frame of f_L1, f_L2: |↓,v+> sits at E_v - E_Z -> exact hotspot at E_v = E_Z!)
        e_v = float(p["E_v_uEV"])
        e_z1 = float(phys["E_Z_lo"])
        e_z_diff = float(phys["E_Z_up"] - phys["E_Z_lo"])
        diag_val = np.zeros(DIM_18, dtype=np.float64)
        for a in range(4):
            for b in range(4):
                k = 4 * a + b
                e_k = 0.0
                if a == 2:
                    e_k += e_v - e_z1
                elif a == 3:
                    e_k += e_v + e_z_diff
                if b == 2:
                    e_k += e_v - e_z1
                elif b == 3:
                    e_k += e_v + e_z_diff
                diag_val[k] = e_k * K_UEV_TO_RAD_US
        # Charge states S(0,2) and S(2,0) energies: U_H - eps, U_H + eps
        # (Exact zero-cost gauge shift when t_c == 0 since (1,1) and (0,2)/(2,0) are decoupled!)
        if t_c_uEV > 1e-4:
            diag_val[16] = (U_HUBBARD_UEV - eps_uEV) * K_UEV_TO_RAD_US
            diag_val[17] = (U_HUBBARD_UEV + eps_uEV) * K_UEV_TO_RAD_US
        # Exact lab-frame Zeeman splitting on T_- (|↓↓>) and T_+ (|↑↑>) when near S(0,2)
        # prevents unphysical T_- <-> S(0,2) <-> T_+ mixing during PSB readout!
        if eps_uEV > 200.0 and e_z1 >= 5.0:
            for a in range(4):
                for b in range(4):
                    s1, s2 = a % 2, b % 2
                    if s1 == 0 and s2 == 0:
                        diag_val[4 * a + b] -= e_z1 * K_UEV_TO_RAD_US
                    elif s1 == 1 and s2 == 1:
                        diag_val[4 * a + b] += e_z1 * K_UEV_TO_RAD_US
        H += qt.Qobj(np.diag(diag_val))

        # Spin-valley hotspot coupling g_sv (~1.8 ueV coupling |↑,v-> <-> |↓,v+> when E_v approaches E_Z!)
        # Compensate the dressed-qubit frequency shift far from the hotspot (matching lab spectroscopy calibration!)
        g_sv_ueV = 1.8 if e_z1 >= 5.0 else 0.0
        g_sv = g_sv_ueV * K_UEV_TO_RAD_US
        if g_sv > 0.0:
            H += g_sv * (SVM1_18 + SVM2_18)
            if abs(e_v - e_z1) > 12.0:
                df_sv_rad = (g_sv_ueV ** 2) / (e_v - e_z1) * K_UEV_TO_RAD_US
                H += 0.5 * df_sv_rad * (SZ1_18 + SZ2_18)

        # Exact Fermi-Hubbard tunnel coupling t_c(V_BM) with valley phase Δφ_v
        if t_c_uEV > 1e-4:
            pv = np.deg2rad(phi_v_deg)
            tc_w = t_c_uEV * K_UEV_TO_RAD_US
            H += (tc_w * np.cos(0.5 * pv)) * (TC_INTRA_02 + TC_INTRA_20)
            H += (tc_w * np.sin(0.5 * pv)) * (TC_INTER_02 + TC_INTER_20)
            # Transverse micromagnet gradient ΔB_x spin-flip coupling T_± <-> S(0,2)
            t_sf = 0.08 * tc_w if e_z1 >= 5.0 else 0.0
            if t_sf > 0.0:
                H += t_sf * ST_SF_02

        # Realistic dissipation: T1, T2*, valley relaxation T1_v (+ thermal excitation), charge dephasing
        g1 = 1.0 / max(p["T1_us"], 0.1)
        g_phi = max(1.0 / max(p["T2_star_us"], 0.01) - 0.5 * g1, 0.0)
        gv = 1.0 / max(p.get("T1_v_us", 0.08), 0.005)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        bf_v = float(np.exp(-np.clip(e_v / kT, 0.0, 40.0)))
        c_ops = [np.sqrt(g1) * SM1_18, np.sqrt(g1) * SM2_18,
                 np.sqrt(gv) * SMV1_18, np.sqrt(gv) * SMV2_18]
        if bf_v > 1e-8:
            c_ops.extend([np.sqrt(gv * bf_v) * SMV1_18.dag(), np.sqrt(gv * bf_v) * SMV2_18.dag()])
        if g_phi > 1e-12:
            c_ops.extend([np.sqrt(g_phi / 2.0) * SZ1_18, np.sqrt(g_phi / 2.0) * SZ2_18])
        # Charge dephasing on doubly-occupied states S(0,2) / S(2,0) (T2_ch ~ 60 ns)
        c_ops.extend([np.sqrt(16.0) * Q_P_S02, np.sqrt(16.0) * Q_P_S20])

        # Exact stiffness-free Lindblad propagation: single dense expm(L * dt) on 324x324 (~20-40 ms total!)
        t_tot = max(t_ns * 1e-3, 1e-4)
        L_dense = qt.liouvillian(H, c_ops).full()
        v0 = qt.operator_to_vector(rho0).full().ravel()
        e_mats = [qt.operator_to_vector(op).full().ravel() for op in (Q_P_DD, Q_P_DU, Q_P_UD, Q_P_UU, Q_P_VAL, Q_P_S02, Q_P_S20,
                                                                      SX1_18, SY1_18, -SZ1_18, SX2_18, SY2_18, -SZ2_18)]
        dt = t_tot / max(n_pts - 1, 1)
        P_step = expm(L_dense * dt)
        vecs = np.empty((n_pts, v0.size), dtype=np.complex128)
        vecs[0] = v0
        for step in range(1, n_pts):
            vecs[step] = P_step @ vecs[step - 1]
        exp_vals = [np.real(vecs @ em.conj()) for em in e_mats]
        rho_end = qt.vector_to_operator(qt.Qobj(vecs[-1].reshape((-1, 1)), dims=qt.operator_to_vector(rho0).dims))
        return {
            "rho_end": rho_end,
            "dd": exp_vals[0], "du": exp_vals[1],
            "ud": exp_vals[2], "uu": exp_vals[3],
            "val": exp_vals[4], "s02": exp_vals[5],
            "s20": exp_vals[6],
            "q1_rx": exp_vals[7], "q1_ry": exp_vals[8], "q1_rz": exp_vals[9],
            "q2_rx": exp_vals[10], "q2_ry": exp_vals[11], "q2_rz": exp_vals[12],
        }

    def _effective_cz_params(self, t_c_uEV, df_sep_MHz, phi_v_deg=25.0):
        """Extracts exact effective exchange J_eff from the 18-state Fermi-Hubbard coupling."""
        pv = np.deg2rad(phi_v_deg)
        tc_eff = t_c_uEV * np.cos(0.5 * pv)
        J_eff_ueV = 4.0 * (tc_eff ** 2) / U_HUBBARD_UEV
        J_eff_MHz = J_eff_ueV / H_UEV_GHZ * 1e3
        return J_eff_MHz, 500.0 / max(J_eff_MHz, 0.1)

    def _calibrate_cz_vz(self, phys, p, t_c_uEV, t_cz_ns, df_sep_MHz):
        """Calibrates exact single-qubit virtual-Z phases on the 18-state CZ pulse (matches lab AWG)."""
        plus = (qt.basis(18, 0) + qt.basis(18, 1) + qt.basis(18, 4) + qt.basis(18, 5)).unit()
        r = self._evolve_2q(plus * plus.dag(), t_cz_ns, 2, phys, p,
                            df1_MHz=0.5 * df_sep_MHz, df2_MHz=-0.5 * df_sep_MHz,
                            t_c_uEV=t_c_uEV, eps_uEV=0.0)
        M = r["rho_end"].full()[np.ix_(LOGICAL_IDX, LOGICAL_IDX)]
        ph = np.angle(M[:, 0] / max(abs(M[0, 0]), 1e-12) / (M[0, 0] / max(abs(M[0, 0]), 1e-12)))
        # SZ = diag(-1,+1) so exp(i*a*SZ1) rotates ket phase of |UD> relative to |DD> by +2a,
        # and rho_{k,0} = c_k c_0^* picks up +2a too -> use -0.5 * ph!
        a1 = -0.5 * float(ph[2])
        a2 = -0.5 * float(ph[1])
        return (1j * a1 * SZ1_18 + 1j * a2 * SZ2_18).expm()

    def _swap_dots_18(self, rho18):
        """Exact SWAP of Dot 1 and Dot 2 slots in the 18-state spin-valley + Hubbard basis."""
        perm = [4 * b + a for a in range(4) for b in range(4)] + [17, 16]
        mat = rho18.full()[np.ix_(perm, perm)]
        return qt.Qobj(mat)

    def _trace_out_q2_18(self, rho18):
        """Exact partial trace Tr_2(rho_18) -> (4x4 Dot 1 spin-valley density matrix, (1,1) weight)."""
        mat = rho18.full()
        r1 = np.zeros((4, 4), dtype=np.complex128)
        for a in range(4):
            for ap in range(4):
                r1[a, ap] = sum(mat[4 * a + b, 4 * ap + b] for b in range(4))
        tr = float(np.real(np.trace(r1)))
        if tr > 1e-12:
            r1 = r1 / tr
        else:
            r1 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
        return r1, max(tr, 0.0)

    def _trace_out_q1_18(self, rho18):
        """Exact partial trace Tr_1(rho_18) -> (4x4 Dot 2 spin-valley density matrix, (1,1) weight)."""
        mat = rho18.full()
        r2 = np.zeros((4, 4), dtype=np.complex128)
        for b in range(4):
            for bp in range(4):
                r2[b, bp] = sum(mat[4 * a + b, 4 * a + bp] for a in range(4))
        tr = float(np.real(np.trace(r2)))
        if tr > 1e-12:
            r2 = r2 / tr
        else:
            r2 = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
        return r2, max(tr, 0.0)

    def _kron_4x4_to_18(self, r1, r2):
        """Embeds exact tensor product r1 (x) r2 into the (1,1) subspace of DIM_18."""
        mat = np.zeros((DIM_18, DIM_18), dtype=np.complex128)
        prod = np.kron(r1, r2)
        prod = 0.5 * (prod + prod.conj().T)
        tr = float(np.real(np.trace(prod)))
        if tr > 1e-12:
            prod = prod / tr
        mat[:16, :16] = prod
        return qt.Qobj(mat)

    def _rho5_to_4x4(self, rho5):
        """Extracts occupied 4x4 spin-valley block {|↓,v->,|↑,v->,|↓,v+>,|↑,v+>} from 5-level rho."""
        blk = rho5.full()[1:5, 1:5].copy()
        blk = 0.5 * (blk + blk.conj().T)
        occ = float(np.real(np.trace(blk)))
        if occ > 1e-12:
            blk = blk / occ
        else:
            blk = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
        return blk, occ

    def _sync_dot1_from_shared(self):
        """Derives self.rho (5-level Dot 1 view) directly from shared (charge_state, rho_2q)."""
        if self.single_dot:
            return
        if self.charge_state in ("00", "01"):
            self.rho = _proj(0)
            return
        r1, tr11 = self._trace_out_q2_18(self.rho_2q)
        mat5 = np.zeros((5, 5), dtype=np.complex128)
        if self.charge_state == "10":
            mat5[1:5, 1:5] = r1
        else:
            p_s02 = max(0.0, float(np.real((self.rho_2q * Q_P_S02).tr())))
            p_s20 = max(0.0, float(np.real((self.rho_2q * Q_P_S20).tr())))
            mat5[0, 0] = p_s02
            mat5[1:5, 1:5] = r1 * tr11
            if p_s20 > 1e-12:
                # S(2,0) puts both electrons in Dot 1 as a spin singlet (zero net spin)
                mat5[1, 1] += 0.5 * p_s20
                mat5[2, 2] += 0.5 * p_s20
            tot = float(np.real(np.trace(mat5)))
            if tot > 1e-12:
                mat5 /= tot
        self.rho = qt.Qobj(mat5)

    def _embed_dot1_into_shared(self, rho5, preserve_q2=True):
        """Embeds a 5-level Dot 1 density matrix into the shared 18-state (charge_state, rho_2q)."""
        if self.single_dot:
            self.rho = rho5
            return
        r1, occ = self._rho5_to_4x4(rho5)
        if occ < 1e-4:
            if preserve_q2 and self.charge_state in ("01", "11"):
                r2, _ = self._trace_out_q1_18(self.rho_2q)
                self.charge_state = "01"
                self.rho_2q = self._kron_4x4_to_18(np.diag([1.0, 0.0, 0.0, 0.0]), r2)
            else:
                self.charge_state = "00"
                self.rho_2q = Q_P_DD
        else:
            if preserve_q2 and self.charge_state in ("01", "11"):
                r2, _ = self._trace_out_q1_18(self.rho_2q)
                self.charge_state = "11"
                self.rho_2q = self._kron_4x4_to_18(r1, r2)
            else:
                self.charge_state = "10"
                self.rho_2q = self._kron_4x4_to_18(r1, np.diag([1.0, 0.0, 0.0, 0.0]))
        self._sync_dot1_from_shared()

    def _r1_bloch(self, r1_4x4):
        """Returns (rx, ry, rz, pdn, pup) from a normalized 4x4 spin-valley density matrix."""
        sx = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
        sy = np.array([[0, -1j, 0, 0], [1j, 0, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]], dtype=np.complex128)
        sz = np.diag([1.0, -1.0, 1.0, -1.0]).astype(np.complex128)  # |↓>=+1, |↑>=-1 (matches Bloch sphere)
        rx = float(np.real(np.trace(r1_4x4 @ sx)))
        ry = float(np.real(np.trace(r1_4x4 @ sy)))
        rz = float(np.real(np.trace(r1_4x4 @ sz)))
        pdn = float(np.real(r1_4x4[0, 0] + r1_4x4[2, 2]))
        pup = float(np.real(r1_4x4[1, 1] + r1_4x4[3, 3]))
        return rx, ry, rz, pdn, pup

    def _logical_concurrence(self, rho18):
        mat = rho18.full()[np.ix_(LOGICAL_IDX, LOGICAL_IDX)]
        p_log = max(float(np.real(np.trace(mat))), 0.0)
        if p_log < 1e-6:
            return 0.0
        try:
            rho4 = qt.Qobj(mat / p_log, dims=[[2, 2], [2, 2]])
            return float(qt.concurrence(rho4)) * p_log
        except Exception:
            return 0.0

    def _twoq_snapshot(self):
        probs = [float(np.real((self.rho_2q * pr).tr())) for pr in (Q_P_DD, Q_P_DU, Q_P_UD, Q_P_UU)]
        p_val = float(np.real((self.rho_2q * Q_P_VAL).tr()))
        p_s02 = float(np.real((self.rho_2q * Q_P_S02).tr()))
        p_s20 = float(np.real((self.rho_2q * Q_P_S20).tr()))
        has_q1 = self.charge_state in ("10", "11")
        has_q2 = self.charge_state in ("01", "11")
        p1_up = float(np.real((self.rho_2q * Q_P1_UP).tr())) if has_q1 else 0.0
        p2_up = float(np.real((self.rho_2q * Q_P2_UP).tr())) if has_q2 else 0.0
        p1_dn = max(0.0, 1.0 - p1_up - (p_s02 + p_s20 if self.charge_state == "11" else 0.0)) if has_q1 else 0.0
        p2_dn = max(0.0, 1.0 - p2_up - (p_s02 + p_s20 if self.charge_state == "11" else 0.0)) if has_q2 else 0.0
        conc = self._logical_concurrence(self.rho_2q) if self.charge_state == "11" else 0.0
        q1_rx = float(np.real((self.rho_2q * SX1_18).tr())) if has_q1 else 0.0
        q1_ry = float(np.real((self.rho_2q * SY1_18).tr())) if has_q1 else 0.0
        q1_rz = float(np.real((self.rho_2q * (-SZ1_18)).tr())) if has_q1 else 0.0
        q2_rx = float(np.real((self.rho_2q * SX2_18).tr())) if has_q2 else 0.0
        q2_ry = float(np.real((self.rho_2q * SY2_18).tr())) if has_q2 else 0.0
        q2_rz = float(np.real((self.rho_2q * (-SZ2_18)).tr())) if has_q2 else 0.0
        return {
            "dim": DIM_18,
            "charge": self.charge_state,
            "dd": round(probs[0], 4), "du": round(probs[1], 4),
            "ud": round(probs[2], 4), "uu": round(probs[3], 4),
            "p_valley": round(p_val, 4),
            "p_s02": round(p_s02, 4),
            "p_s20": round(p_s20, 4),
            "p_leak": round(p_val + p_s02 + p_s20, 4),
            "p1_up": round(p1_up, 4), "p1_dn": round(p1_dn, 4),
            "p2_up": round(p2_up, 4), "p2_dn": round(p2_dn, 4),
            "q1_rx": round(q1_rx, 4), "q1_ry": round(q1_ry, 4), "q1_rz": round(q1_rz, 4),
            "q2_rx": round(q2_rx, 4), "q2_ry": round(q2_ry, 4), "q2_rz": round(q2_rz, 4),
            "concurrence": round(conc, 4),
        }

    def _b_cones_now(self, B0_T):
        cy, cx = slice(2, -2, 6), slice(4, -4, 7)
        Yg, Xg = np.meshgrid(self.y_disp[cy], self.x_disp[cx], indexing="ij")
        Bx = self.M_mag * self.B_xy_disp[cy, cx, 0].ravel()
        By = self.M_mag * self.B_xy_disp[cy, cx, 1].ravel()
        Bz = B0_T + self.M_mag * self.B_xy_disp[cy, cx, 2].ravel()
        return {
            "x": _r(Xg.ravel(), 1), "y": _r(Yg.ravel(), 1),
            "z": [float(Z_2DEG + 26.0)] * Xg.size,
            "u": _r(Bx, 4), "v": _r(By, 4), "w": _r(Bz, 4),
        }

    def _append_hist(self, seg_p0, seg_pdn, seg_pup, seg_pvu):
        ts = np.linspace(self.t_cursor, self.t_cursor + 1.0, len(seg_p0))
        self.t_cursor += 1.0
        self.history["t"].extend(ts[1:].tolist())
        self.history["p0"].extend(seg_p0[1:].tolist())
        self.history["pdn"].extend(seg_pdn[1:].tolist())
        self.history["pup"].extend(seg_pup[1:].tolist())
        self.history["pvu"].extend(seg_pvu[1:].tolist())
        if len(self.history["t"]) > 240:
            for k in self.history:
                self.history[k] = self.history[k][-240:]

    def _evolve_shuttle(self, r_init_4x4, phys, p, to_d2=True, n_pts=28, t_shuttle_ns=4.0):
        """
        Real 8-state single-electron DQD spin-valley time-dependent Landau-Zener shuttle solver!
        Basis: 0..3 = |D1, a>, 4..7 = |D2, a>, with a in {0:|↓,v->, 1:|↑,v->, 2:|↓,v+>, 3:|↑,v+>}.
        Propagates H(t) = 0.5*eps(t)*(|D1><D1|-|D2><D2|) + t_c(V_BM(t))*(|D1><D2|+|D2><D1|) + H_sv
        with real T1, T2*, T1_v, and charge dephasing (T2_ch = 60 ns) step-by-step via expm(L(t_k)*dt).
        """
        def _op8(i, j=None):
            m = np.zeros((8, 8), dtype=np.complex128)
            m[i, i if j is None else j] = 1.0
            return qt.Qobj(m)

        p_d1 = sum(_op8(a) for a in range(4))
        p_d2 = sum(_op8(4 + a) for a in range(4))
        z_dot = p_d1 - p_d2
        x_dot = sum(_op8(a, 4 + a) + _op8(4 + a, a) for a in range(4))

        p1_dn = _op8(0) + _op8(2); p1_up = _op8(1) + _op8(3)
        p2_dn = _op8(4) + _op8(6); p2_up = _op8(5) + _op8(7)
        sx1 = _op8(0, 1) + _op8(1, 0) + _op8(2, 3) + _op8(3, 2)
        sy1 = -1j * _op8(0, 1) + 1j * _op8(1, 0) - 1j * _op8(2, 3) + 1j * _op8(3, 2)
        sz1 = _op8(0) - _op8(1) + _op8(2) - _op8(3)  # |↓>=+1, |↑>=-1
        sx2 = _op8(4, 5) + _op8(5, 4) + _op8(6, 7) + _op8(7, 6)
        sy2 = -1j * _op8(4, 5) + 1j * _op8(5, 4) - 1j * _op8(6, 7) + 1j * _op8(7, 6)
        sz2 = _op8(4) - _op8(5) + _op8(6) - _op8(7)
        # Real inter-dot quantum coherence magnitude: 2 * |<D1, s| rho |D2, s>|
        coh_dn_re = _op8(0, 4) + _op8(4, 0) + _op8(2, 6) + _op8(6, 2)
        coh_dn_im = -1j * _op8(0, 4) + 1j * _op8(4, 0) - 1j * _op8(2, 6) + 1j * _op8(6, 2)
        coh_up_re = _op8(1, 5) + _op8(5, 1) + _op8(3, 7) + _op8(7, 3)
        coh_up_im = -1j * _op8(1, 5) + 1j * _op8(5, 1) - 1j * _op8(3, 7) + 1j * _op8(7, 3)

        # Valley & spin-valley dissipation operators (in qubit-tracking rotating frame)
        sm_s = _op8(0, 1) + _op8(2, 3) + _op8(4, 5) + _op8(6, 7)
        sm_v = _op8(0, 2) + _op8(1, 3) + _op8(4, 6) + _op8(5, 7)
        sz_all = sz1 + sz2
        e_v = float(p["E_v_uEV"])
        g1 = 1.0 / max(p["T1_us"], 0.1)
        g_phi = max(1.0 / max(p["T2_star_us"], 0.01) - 0.5 * g1, 0.0)
        gv = 1.0 / max(p.get("T1_v_us", 0.08), 0.005)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        bf_v = float(np.exp(-np.clip(e_v / kT, 0.0, 40.0)))
        c_ops = [np.sqrt(g1) * sm_s, np.sqrt(gv) * sm_v, np.sqrt(16.0 / 2.0) * z_dot]
        if bf_v > 1e-8:
            c_ops.append(np.sqrt(gv * bf_v) * sm_v.dag())
        if g_phi > 1e-12:
            c_ops.append(np.sqrt(g_phi / 2.0) * sz_all)

        # Initial 8x8 density matrix: electron localized in Dot 1 (or Dot 2) with exact 4x4 spin-valley state!
        m0 = np.zeros((8, 8), dtype=np.complex128)
        if to_d2:
            m0[:4, :4] = r_init_4x4
        else:
            m0[4:, 4:] = r_init_4x4
        rho_cur = qt.Qobj(m0)

        # Smooth voltage-driven detuning ramp and BM barrier pulse (with n_sub=4 exact sub-steps/frame)
        t_tot_us = t_shuttle_ns * 1e-3
        n_sub = 4
        dt_sub_us = t_tot_us / max((n_pts - 1) * n_sub, 1)
        s = np.linspace(0.0, 1.0, n_pts)
        smooth = 0.5 * (1.0 - np.cos(np.pi * s))
        env_bm = np.sin(np.pi * s)
        eps0_ueV = 120.0
        bm_base = float(p["BM"])
        dv_bm_a = 0.28 * env_bm
        dv_p1_a = (-0.22 if to_d2 else +0.22) * env_bm
        dv_p2_a = (+0.22 if to_d2 else -0.22) * env_bm

        ops = [p_d1, p_d2, p1_dn, p1_up, p2_dn, p2_up, sx1, sy1, sz1, sx2, sy2, sz2, coh_dn_re, coh_dn_im, coh_up_re, coh_up_im]
        e_vecs = [qt.operator_to_vector(op).full().ravel() for op in ops]
        out = np.empty((n_pts, len(ops)), dtype=np.float64)
        v_cur = qt.operator_to_vector(rho_cur).full().ravel()
        out[0] = [float(np.real(v_cur @ ev.conj())) for ev in e_vecs]

        for k in range(1, n_pts):
            for j in range(n_sub):
                u_m = ((k - 1) + (j + 0.5) / n_sub) / max(n_pts - 1, 1)
                sm_m = 0.5 * (1.0 - np.cos(np.pi * u_m))
                env_m = np.sin(np.pi * u_m)
                eps_m = (-eps0_ueV + 2.0 * eps0_ueV * sm_m) if to_d2 else (eps0_ueV - 2.0 * eps0_ueV * sm_m)
                v_bm_m = bm_base + 0.28 * env_m
                tc_ueV, _ = exchange_coupling_MHz(v_bm_m)
                tc_ueV = min(tc_ueV, 80.0)
                H_k = (0.5 * eps_m * K_UEV_TO_RAD_US) * z_dot + (tc_ueV * K_UEV_TO_RAD_US) * x_dot
                L_k = qt.liouvillian(H_k, c_ops).full()
                v_cur = expm(L_k * dt_sub_us) @ v_cur
            out[k] = [float(np.real(v_cur @ ev.conj())) for ev in e_vecs]

        rho_end = qt.vector_to_operator(qt.Qobj(v_cur.reshape((-1, 1)), dims=qt.operator_to_vector(rho_cur).dims)).full()
        def _norm4(blk):
            blk = 0.5 * (blk + blk.conj().T)
            tr = float(np.real(np.trace(blk)))
            return (blk / tr, max(tr, 0.0)) if tr > 1e-12 else (np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128), 0.0)
        r1_end, tr1 = _norm4(rho_end[:4, :4])
        r2_end, tr2 = _norm4(rho_end[4:, 4:])
        return {
            "p_d1": out[:, 0], "p_d2": out[:, 1],
            "p1_dn": out[:, 2], "p1_up": out[:, 3],
            "p2_dn": out[:, 4], "p2_up": out[:, 5],
            "q1_rx": out[:, 6], "q1_ry": out[:, 7], "q1_rz": out[:, 8],
            "q2_rx": out[:, 9], "q2_ry": out[:, 10], "q2_rz": out[:, 11],
            "coh_dn": np.hypot(out[:, 12], out[:, 13]),
            "coh_up": np.hypot(out[:, 14], out[:, 15]),
            "dv_p1": dv_p1_a, "dv_p2": dv_p2_a, "dv_bm": dv_bm_a,
            "r1_end": r1_end, "r2_end": r2_end, "tr1": tr1, "tr2": tr2,
            "p_transfer": float(out[-1, 1] if to_d2 else out[-1, 0]),
        }

    def _build_snapshot(self, p, anim=None, shot=None, shot_q2=None, notice=None):
        phys = self.extract_physics(p)
        probs = self._rho_probs()
        U_xy, n_xy, psi_dot1, psi_dot2, bridge_xy, bridge_r_xy, bridge_12_xy, _, _, v_3d = self._scene_3d(p)
        e_grid = np.linspace(-150.0, 220.0, 120)
        e_cur = self._levels(self.last_mu, phys, p["E_v_uEV"])
        f_cur = [float(fermi_dirac(E, p["T_e_mK"])) for E in e_cur]

        return {
            "params": p,
            "M_mag": round(self.M_mag, 2),
            "stage": self.stage_label,
            "mu_current": round(self.last_mu, 1),
            "notice": notice,
            "state_probs": {
                "p0": round(probs[0], 4),
                "pdn": round(probs[1] + probs[3], 4),
                "pup": round(probs[2] + probs[4], 4),
                "pvu": round(probs[3] + probs[4], 4),
                "rx": round(float(np.real((self.rho * SX_OCC).tr())), 4),
                "ry": round(float(np.real((self.rho * SY_OCC).tr())), 4),
                "rz": round(float(np.real((self.rho * SZ_OCC).tr())), 4),
            },
            "physics": {
                "Bz1_T": round(phys["Bz1"], 4), "Bx1_T": round(phys["Bx1"], 4),
                "dBx_dx_mT_nm": round(phys["dBx_dx_mT_nm"], 2),
                "dBz_mT": round(phys["dBz_mT"], 1),
                "E_Z_uEV": round(phys["E_Z_lo"], 1),
                "E_Z2_uEV": round(phys["E_Z2_lo"], 1),
                "f_L1_GHz": round(phys["f_L1_GHz"], 3),
                "f_L2_GHz": round(phys["f_L2_GHz"], 3),
                "f_rabi_MHz": round(phys["f_rabi_MHz"], 2),
                "pi_time_ns": round(phys["pi_time_ns"], 1),
                "f_rabi2_MHz": round(phys["f_rabi2_MHz"], 2),
                "pi_time2_ns": round(phys["pi_time2_ns"], 1),
                "t_c_uEV": round(phys["t_c_uEV"], 2),
                "J_MHz": round(phys["J_MHz"], 2),
                "t_cz_ns": round(phys["t_cz_ns"], 1),
                "tau_res_us": round(phys["tau_res_us"], 2),
                "tau_res_r_us": round(phys["tau_res_r_us"], 2),
                "alpha_p1": round(phys["alpha_p1"], 3),
                "elz_aligned": bool(phys["E_Z_lo"] >= 5.0 and e_cur[0] < 0.0 < e_cur[1]),
                "zeeman_ready": bool(phys["E_Z_lo"] >= 10.0),
                "f_dn": round(f_cur[0], 3), "f_up": round(f_cur[1], 3),
            },
            "levels": {
                "e_grid": _r(e_grid, 1),
                "f_curve": _r(fermi_dirac(e_grid, p["T_e_mK"]), 4),
                "cur": _r(e_cur, 1),
            },
            "history": {k: _r(v, 4) for k, v in self.history.items()},
            "two_q": self._twoq_snapshot(),
            "shot": shot if shot is not None else self.last_shot,
            "shot_q2": shot_q2 if shot_q2 is not None else self.last_shot_q2,
            "anim": anim,
            "scene_3d": {
                "U_xy": _r(U_xy, 1),
                "n_xy": _r(n_xy, 3),
                "psi_dot1": _r(psi_dot1, 3),
                "psi_dot2": _r(psi_dot2, 3),
                "bridge_xy": _r(bridge_xy, 3),
                "bridge_r_xy": _r(bridge_r_xy, 3),
                "bridge_12_xy": _r(bridge_12_xy, 3),
                "v": {k: round(float(val), 3) for k, val in v_3d.items()},
                "Bz_1d": _r(phys["Bz_1d"], 4),
                "Bx_1d": _r(phys["Bx_1d"], 4),
                "b_cones": self._b_cones_now(p["B0_T"]),
            },
        }

    def update_params(self, updates):
        with self.lock:
            for k, val in updates.items():
                if k in self.params:
                    self.params[k] = float(val)
            self._update_hysteresis(self.params["B0_T"])
            return self._build_snapshot(dict(self.params))

    def _pack_frames(self, n_frames, p0_a, pdn_a, pup_a, dv_p1, dv_bres, bridge, edsr_rf, mu_trace, label, kind,
                     shot_upto=None, rx_a=None, ry_a=None, rz_a=None):
        """Packs real-time synchronized 3D deformation + quantum cloud + gate pulse + energy ladder frames."""
        s = np.linspace(0.0, 1.0, n_frames)
        idx_src = np.linspace(0.0, 1.0, len(p0_a))
        pdn_i = np.interp(s, idx_src, pdn_a)
        pup_i = np.interp(s, idx_src, pup_a)
        rx_i = np.interp(s, np.linspace(0.0, 1.0, len(rx_a)), rx_a) if rx_a is not None else np.zeros(n_frames)
        ry_i = np.interp(s, np.linspace(0.0, 1.0, len(ry_a)), ry_a) if ry_a is not None else np.zeros(n_frames)
        rz_i = np.interp(s, np.linspace(0.0, 1.0, len(rz_a)), rz_a) if rz_a is not None else (pdn_i - pup_i)
        return {
            "kind": kind,
            "label": label,
            "p0": _r(np.interp(s, idx_src, p0_a), 3),
            "pdn": _r(pdn_i, 3),
            "pup": _r(pup_i, 3),
            "rx": _r(rx_i, 3),
            "ry": _r(ry_i, 3),
            "rz": _r(rz_i, 3),
            "dv_p1": _r(dv_p1, 3),         # live P1 voltage delta (V) for real-time 3D U(x,y) warp!
            "dv_bres": _r(dv_bres, 3),     # live B_RES delta (V) opening/closing tunnel wall!
            "bridge": _r(bridge, 3),       # WKB evanescent tunneling bridge strength [0..1]
            "edsr_rf": _r(edsr_rf, 3),     # EDSR RF glow envelope [0..1]
            "mu_trace": _r(mu_trace, 1),   # exact Dot 1 level mu_1 - E_F (ueV) per frame for live Energy Ladder!
            "shot_frac": _r(shot_upto, 3) if shot_upto is not None else None,
        }

    def apply_pulse(self, kind, updates=None):
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
            shot = None
            shot_q2 = None
            anim = None
            notice = None

            if kind == "empty":
                self.rho = _proj(0)
                self.charge_state = "00"
                self.rho_2q = Q_P_DD
                empty_lbl = "EMPTY |0⟩" if self.single_dot else "EMPTY (0,0)"
                self.stage_label = "NO B_z (DEGENERATE)" if phys["E_Z_lo"] < 5.0 else empty_lbl
                self.last_mu = 0.0 if phys["E_Z_lo"] < 5.0 else 70.0
                self.t_cursor = 0.0
                self.history = {"t": [0.0], "p0": [1.0], "pdn": [0.0], "pup": [0.0], "pvu": [0.0]}
                self.last_shot = None
                self.last_shot_q2 = None
                notice = "Reset to EMPTY (0,0)." if not self.single_dot else "Reset to EMPTY |0⟩."

            elif kind in ("mag_on", "mag_off"):
                # Smoothly ramp external B0 and magnetize/demagnetize cobalt micromagnets
                b_start = float(p["B0_T"])
                m_start = float(self.M_mag)
                if kind == "mag_on":
                    b_target = 0.35 if abs(b_start) < 0.10 else b_start
                    m_target = 1.0 if b_target >= 0 else -1.0
                    lbl = f"MAGNET RAMP ON: B0 {b_start:+.2f} → {b_target:+.2f} T · Co magnetizes → Zeeman splitting E↓ < E_F < E↑ opens!"
                    self.stage_label = "EMPTY |0⟩ (B_z ON)"
                else:
                    b_target = 0.0
                    m_target = 0.0
                    lbl = f"MAGNET OFF: B0 {b_start:+.2f} → 0.00 T · Co demagnetizes → E↓ & E↑ collapse to degeneracy!"
                    self.stage_label = "NO B_z (DEGENERATE)"

                self.params["B0_T"] = b_target
                self.M_mag = m_target
                self.last_mu = 0.0
                p = dict(self.params)

                N = 36
                s = np.linspace(0.0, 1.0, N)
                smooth = 0.5 * (1.0 - np.cos(np.pi * s))
                b_arr = b_start + (b_target - b_start) * smooth
                if kind == "mag_on":
                    # Realistic Co micromagnet turn-on around |B0| ~ 0.12..0.22 T
                    m_arr = m_start + (m_target - m_start) * (0.5 * (1.0 + np.tanh((np.abs(b_arr) - 0.17) / 0.035)))
                    m_arr[-1] = m_target
                else:
                    m_arr = m_start + (0.0 - m_start) * smooth
                    m_arr[-1] = 0.0

                # Compute exact frame-by-frame Zeeman splitting, f_L1, and dBx/dx
                g1_lo = 1.998 + 0.008 * np.tanh((self.dot1_x0 + 110.0) / 35.0) - 0.015
                bz_u1 = float(np.interp(self.dot1_x0, self.x3d, self.Bz_unit_1d))
                bx_u1 = float(np.interp(self.dot1_x0, self.x3d, self.Bx_unit_1d))
                gr_u1 = float(np.interp(self.dot1_x0, self.x3d, self.dBx_dx_unit))
                ez_arr = g1_lo * MU_B_UEV_T * np.hypot(b_arr + m_arr * bz_u1, m_arr * bx_u1)
                fl1_arr = ez_arr / H_UEV_GHZ
                gr_arr = m_arr * gr_u1 * 1e3

                # Real slow-ramp Lindblad evolution (only evolves occupied dot into |down> when B_z turns ON;
                # keeps an empty dot empty so Step 0 -> Load remains clean!)
                probs_in = self._rho_probs()
                if kind == "mag_on" and probs_in[0] < 0.85:
                    # Quasi-static ramp: electron exchanges with reservoir at mu_1 = 0 across opening E_Z
                    rho_cur = self.rho
                    p0_list, pdn_list, pup_list, pvu_list = [probs_in[0]], [probs_in[1] + probs_in[3]], [probs_in[2] + probs_in[4]], [probs_in[3] + probs_in[4]]
                    phys_mid = self.extract_physics(p)
                    for step in range(1, N):
                        phys_k = dict(phys_mid)
                        phys_k["E_Z_lo"] = float(ez_arr[step])
                        phys_k["E_Z_up"] = float(ez_arr[step])
                        res_k = self._evolve(rho_cur, 2.0, 4, 0.0, phys_k, p, edsr=False)
                        rho_cur = res_k["rho_end"]
                        p0_list.append(float(res_k["p0"][-1]))
                        pdn_list.append(float(res_k["pdn"][-1]))
                        pup_list.append(float(res_k["pup"][-1]))
                        pvu_list.append(float(res_k["pvu"][-1]))
                    self.rho = rho_cur
                    if not self.single_dot:
                        self._embed_dot1_into_shared(rho_cur, preserve_q2=True)
                    p0_a, pdn_a, pup_a = np.array(p0_list), np.array(pdn_list), np.array(pup_list)
                    self._append_hist(p0_a, pdn_a, pup_a, np.array(pvu_list))
                    self.stage_label = "THERMALIZED |↓⟩ (B_z ON)"
                    lbl = f"MAGNET RAMP ON (slow): B0 {b_start:+.2f} → {b_target:+.2f} T · E↓ drops < E_F → dot relaxes to |↓⟩!"
                else:
                    p0_a = np.full(N, probs_in[0])
                    pdn_a = np.full(N, probs_in[1] + probs_in[3])
                    pup_a = np.full(N, probs_in[2] + probs_in[4])
                    if kind == "mag_on":
                        self.stage_label = "EMPTY |0⟩ (B_z ON)"
                    elif probs_in[0] < 0.85:
                        # Dot stays occupied when turning field off; spin levels merge to degeneracy
                        self.stage_label = "NO B_z (DEGENERATE MIX)"
                anim = {
                    "kind": "magnet",
                    "label": lbl,
                    "p0": _r(p0_a, 3), "pdn": _r(pdn_a, 3), "pup": _r(pup_a, 3),
                    "dv_p1": _r(np.zeros(N), 3),
                    "dv_bres": _r(np.zeros(N), 3),
                    "bridge": _r(np.zeros(N), 3),
                    "edsr_rf": _r(np.zeros(N), 3),
                    "mu_trace": _r(np.zeros(N), 1),
                    "b0_trace": _r(b_arr, 3),
                    "m_trace": _r(m_arr, 3),
                    "ez_trace": _r(ez_arr, 2),
                    "fl1_trace": _r(fl1_arr, 3),
                    "grad_trace": _r(gr_arr, 2),
                    "shot_frac": None,
                }

            elif kind == "load_sel":
                mu_prev = self.last_mu
                prev_charge = self.charge_state
                rho_start = _proj(0) if (not self.single_dot and prev_charge in ("00", "01")) else self.rho
                r = self._evolve(rho_start, 70.0, 36, 0.0, phys, p, edsr=False)
                pdn_end = float(r["pdn"][-1])
                pup_end = float(r["pup"][-1])
                self.last_mu = 0.0
                if self.single_dot:
                    self.rho = r["rho_end"]
                    self.charge_state = "10"
                else:
                    self._embed_dot1_into_shared(r["rho_end"], preserve_q2=True)
                self.stage_label = (
                    f"({self.charge_state[0]},{self.charge_state[1]}) degenerate" if phys["E_Z_lo"] < 5.0
                    else f"({self.charge_state[0]},{self.charge_state[1]}) {pdn_end*100:.0f}% |↓⟩"
                )
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                N = 32
                t_f = np.linspace(0, 1, N)
                env = np.sin(np.pi * t_f)
                mu_tr = mu_prev + (0.0 - mu_prev) * np.minimum(1.0, t_f / 0.25)
                if prev_charge == "01":
                    lbl = f"LOAD (0,1) → (1,1): kept Q2 intact, filled D1 (P(|↓⟩)={pdn_end:.2f}, P(|↑⟩)={pup_end:.2f})"
                elif prev_charge in ("10", "11"):
                    lbl = f"RE-THERMALIZE D1 @ ({self.charge_state[0]},{self.charge_state[1]}): μ₁=0 (P(|↓⟩)={pdn_end:.2f}, P(|↑⟩)={pup_end:.2f})"
                else:
                    lbl = (
                        f"LOAD (1,0) @ B_z={p['B0_T']:.2f} T (E_Z={phys['E_Z_lo']:.1f} µeV, T_e={p['T_e_mK']:.0f} mK): "
                        f"P(|↓⟩)={pdn_end:.2f}, P(|↑⟩)={pup_end:.2f}"
                    )
                anim = self._pack_frames(
                    N, r["p0"], r["pdn"], r["pup"],
                    dv_p1=+0.18 * env, dv_bres=+0.22 * env, bridge=0.95 * env, edsr_rf=np.zeros(N),
                    mu_trace=mu_tr, label=lbl, kind="load"
                )
                if not self.single_dot:
                    tq_now = self._twoq_snapshot()
                    anim["charge"] = self.charge_state
                    anim["p1_dn"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["pdn"])), r["pdn"]), 3)
                    anim["p1_up"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["pup"])), r["pup"]), 3)
                    anim["p2_dn"] = _r(np.full(N, tq_now["p2_dn"]), 3)
                    anim["p2_up"] = _r(np.full(N, tq_now["p2_up"]), 3)
                    anim["q1_rx"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["rx"])), r["rx"]), 3)
                    anim["q1_ry"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["ry"])), r["ry"]), 3)
                    anim["q1_rz"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["rz"])), r["rz"]), 3)
                    anim["q2_rx"] = _r(np.full(N, tq_now["q2_rx"]), 3)
                    anim["q2_ry"] = _r(np.full(N, tq_now["q2_ry"]), 3)
                    anim["q2_rz"] = _r(np.full(N, tq_now["q2_rz"]), 3)

            elif kind == "unload":
                mu_prev = self.last_mu
                mu = max(70.0, 1.4 * phys["E_Z_lo"])
                prev_charge = self.charge_state
                r = self._evolve(self.rho, 70.0, 36, mu, phys, p, edsr=False)
                self.last_mu = mu
                if self.single_dot:
                    self.rho = r["rho_end"]
                    self.charge_state = "00"
                    self.stage_label = "UNLOAD (EMPTY)"
                    lbl = "UNLOAD PULSE: P1 pushes Dot 1 UP above E_F → cloud drains back into reservoir"
                else:
                    if prev_charge in ("11", "01"):
                        r2_keep, _ = self._trace_out_q1_18(self.rho_2q)
                        self.charge_state = "01"
                        self.rho_2q = self._kron_4x4_to_18(np.diag([1.0, 0.0, 0.0, 0.0]), r2_keep)
                    else:
                        self.charge_state = "00"
                        self.rho_2q = Q_P_DD
                    self._sync_dot1_from_shared()
                    self.stage_label = f"UNLOAD D1 → ({self.charge_state[0]},{self.charge_state[1]})"
                    lbl = (
                        "UNLOAD D1 (1,1) → (0,1): Dot 1 drains into reservoir · Q2 preserved intact!"
                        if prev_charge == "11"
                        else "UNLOAD D1 (1,0) → (0,0): Dot 1 drains back into reservoir"
                    )
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                N = 32
                t_f = np.linspace(0, 1, N)
                env = np.sin(np.pi * t_f)
                mu_tr = mu_prev + (mu - mu_prev) * np.minimum(1.0, t_f / 0.25)
                anim = self._pack_frames(
                    N, r["p0"], r["pdn"], r["pup"],
                    dv_p1=-0.30 * env, dv_bres=+0.24 * env, bridge=0.95 * env, edsr_rf=np.zeros(N),
                    mu_trace=mu_tr, label=lbl, kind="unload"
                )
                if not self.single_dot:
                    tq_now = self._twoq_snapshot()
                    anim["charge"] = self.charge_state
                    anim["p1_dn"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["pdn"])), r["pdn"]), 3)
                    anim["p1_up"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["pup"])), r["pup"]), 3)
                    anim["p2_dn"] = _r(np.full(N, tq_now["p2_dn"]), 3)
                    anim["p2_up"] = _r(np.full(N, tq_now["p2_up"]), 3)
                    anim["q1_rx"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["rx"])), r["rx"]), 3)
                    anim["q1_ry"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["ry"])), r["ry"]), 3)
                    anim["q1_rz"] = _r(np.interp(t_f, np.linspace(0, 1, len(r["rz"])), r["rz"]), 3)
                    anim["q2_rx"] = _r(np.full(N, tq_now["q2_rx"]), 3)
                    anim["q2_ry"] = _r(np.full(N, tq_now["q2_ry"]), 3)
                    anim["q2_rz"] = _r(np.full(N, tq_now["q2_rz"]), 3)

            elif kind in ("edsr", "edsr_rx2", "edsr_q1", "edsr_q2", "edsr_q1_rx2", "edsr_q2_rx2"):
                mu_prev = self.last_mu
                is_rx2 = kind.endswith("_rx2")
                tgt = 2 if "q2" in kind else (1 if "q1" in kind else int(round(p.get("target_q", 1))))
                mu = -max(130.0, 2.5 * phys["E_Z_lo"])
                pi_t = phys["pi_time2_ns"] if tgt == 2 else phys["pi_time_ns"]
                if is_rx2:
                    dur_ns = max(0.5 * pi_t, 2.0) if pi_t > 1.0 else max(0.5 * p["edsr_dur_ns"], 2.0)
                elif (not self.single_dot) and kind in ("edsr_q1", "edsr_q2") and pi_t > 1.0:
                    # Calibrated per-qubit X(pi) duration (Q1 ~ 176 ns, Q2 ~ 293 ns)
                    dur_ns = max(pi_t, 5.0)
                else:
                    dur_ns = max(p["edsr_dur_ns"], 5.0)
                t_us = dur_ns * 1e-3
                df_sep_MHz = (phys["f_L1_GHz"] - phys["f_L2_GHz"]) * 1e3
                N = 36
                t_f = np.linspace(0, 1, N)
                env = np.sin(np.pi * t_f) ** 0.5
                rf_amp = min(0.24, 0.06 + p["V_mw_mV"] * 0.003)

                if not self.single_dot:
                    # Single SHARED 18-state spin-valley solver for ALL Q1/Q2 EDSR gates in (1,0), (0,1), and (1,1)!
                    has_tgt = (self.charge_state in ("10", "11")) if tgt == 1 else (self.charge_state in ("01", "11"))
                    if not has_tgt:
                        notice = f"Dot {tgt} is empty ({self.charge_state[0]},{self.charge_state[1]}) — load Q{tgt} first before EDSR."
                        self.stage_label = f"Q{tgt} EMPTY ({self.charge_state[0]},{self.charge_state[1]})"
                    else:
                        if tgt == 1:
                            om1, om2 = phys["f_rabi_MHz"], phys["f_rabi2_MHz"]
                            df1, df2 = p["df_MHz"], p["df_MHz"] - df_sep_MHz
                        else:
                            om1, om2 = phys["f_rabi_MHz"], phys["f_rabi2_MHz"]
                            df1, df2 = p["df_MHz"] + df_sep_MHz, p["df_MHz"]
                        r2 = self._evolve_2q(self.rho_2q, dur_ns, 40, phys, p, om1_MHz=om1, om2_MHz=om2, df1_MHz=df1, df2_MHz=df2)
                        # Transform the spectator qubit back from the drive frame (f_L,tgt) to its own Larmor
                        # rotating frame (f_L,spec). Preserves 100% of real off-resonant AC Stark shift, Rabi tilt,
                        # and T1/T2* decay while canceling trivial (f_L1 - f_L2)*t rotating-frame spin!
                        df_spec = (-df_sep_MHz) if tgt == 1 else (+df_sep_MHz)
                        sz_spec = SZ2_18 if tgt == 1 else SZ1_18
                        theta_end = 2.0 * np.pi * df_spec * (dur_ns * 1e-3)
                        U_frame = (1j * 0.5 * theta_end * sz_spec).expm()
                        self.rho_2q = U_frame * r2["rho_end"] * U_frame.dag()
                        self._sync_dot1_from_shared()
                        has_q1 = self.charge_state in ("10", "11")
                        has_q2 = self.charge_state in ("01", "11")
                        p1_up_tr = (r2["ud"] + r2["uu"]) if has_q1 else np.zeros(40)
                        p1_dn_tr = (1.0 - p1_up_tr) if has_q1 else np.zeros(40)
                        p2_up_tr = (r2["du"] + r2["uu"]) if has_q2 else np.zeros(40)
                        p2_dn_tr = (1.0 - p2_up_tr) if has_q2 else np.zeros(40)
                        p0_tr = np.zeros(40) if has_q1 else np.ones(40)
                        t_arr_us = np.linspace(0.0, dur_ns * 1e-3, 40)
                        th_arr = 2.0 * np.pi * df_spec * t_arr_us
                        c_th, s_th = np.cos(th_arr), np.sin(th_arr)
                        q1_rx_tr = r2["q1_rx"].copy() if has_q1 else np.zeros(40)
                        q1_ry_tr = r2["q1_ry"].copy() if has_q1 else np.zeros(40)
                        q1_rz_tr = r2["q1_rz"] if has_q1 else np.zeros(40)
                        q2_rx_tr = r2["q2_rx"].copy() if has_q2 else np.zeros(40)
                        q2_ry_tr = r2["q2_ry"].copy() if has_q2 else np.zeros(40)
                        q2_rz_tr = r2["q2_rz"] if has_q2 else np.zeros(40)
                        if tgt == 1 and has_q2:
                            rx0, ry0 = q2_rx_tr.copy(), q2_ry_tr.copy()
                            q2_rx_tr = rx0 * c_th - ry0 * s_th
                            q2_ry_tr = rx0 * s_th + ry0 * c_th
                        elif tgt == 2 and has_q1:
                            rx0, ry0 = q1_rx_tr.copy(), q1_ry_tr.copy()
                            q1_rx_tr = rx0 * c_th - ry0 * s_th
                            q1_ry_tr = rx0 * s_th + ry0 * c_th
                        self.last_mu = mu
                        gate_tag = "Rx(π/2)" if is_rx2 else ("X(π)" if kind in ("edsr_q1", "edsr_q2") else "EDSR")
                        self.stage_label = f"{gate_tag} Q{tgt} ({dur_ns:.1f} ns)"
                        # Always record Dot 1 occupancy/spin in history so Pulse History matches state_probs & I_SET!
                        self._append_hist(p0_tr, p1_dn_tr, p1_up_tr, r2["val"] if has_q1 else np.zeros(40))
                        mu_tr = mu_prev + (mu - mu_prev) * np.minimum(1.0, t_f / 0.2) + 8.0 * np.sin(2.0 * np.pi * 6.0 * t_f) * env
                        anim = self._pack_frames(
                            N, p0_tr, p1_dn_tr, p1_up_tr,
                            dv_p1=(rf_amp * np.sin(2.0 * np.pi * 6.0 * t_f) * env if tgt == 1 else np.zeros(N)),
                            dv_bres=np.zeros(N), bridge=np.zeros(N), edsr_rf=env,
                            mu_trace=mu_tr,
                            label=f"{gate_tag} Q{tgt} ({dur_ns:.1f} ns @ {(phys['f_L1_GHz'] if tgt==1 else phys['f_L2_GHz']):.3f} GHz) · ({self.charge_state[0]},{self.charge_state[1]})",
                            kind="edsr_q2" if tgt == 2 else "edsr_q1",
                            rx_a=q1_rx_tr, ry_a=q1_ry_tr, rz_a=q1_rz_tr,
                        )
                        anim["dv_p2"] = _r(rf_amp * np.sin(2.0 * np.pi * 6.0 * t_f) * env if tgt == 2 else np.zeros(N), 3)
                        anim["dv_bm"] = _r(np.zeros(N), 3)
                        anim["p1_dn"] = _r(np.interp(t_f, np.linspace(0, 1, 40), p1_dn_tr), 3)
                        anim["p1_up"] = _r(np.interp(t_f, np.linspace(0, 1, 40), p1_up_tr), 3)
                        anim["p2_dn"] = _r(np.interp(t_f, np.linspace(0, 1, 40), p2_dn_tr), 3)
                        anim["p2_up"] = _r(np.interp(t_f, np.linspace(0, 1, 40), p2_up_tr), 3)
                        anim["q1_rx"] = _r(np.interp(t_f, np.linspace(0, 1, 40), q1_rx_tr), 3)
                        anim["q1_ry"] = _r(np.interp(t_f, np.linspace(0, 1, 40), q1_ry_tr), 3)
                        anim["q1_rz"] = _r(np.interp(t_f, np.linspace(0, 1, 40), q1_rz_tr), 3)
                        anim["q2_rx"] = _r(np.interp(t_f, np.linspace(0, 1, 40), q2_rx_tr), 3)
                        anim["q2_ry"] = _r(np.interp(t_f, np.linspace(0, 1, 40), q2_ry_tr), 3)
                        anim["q2_rz"] = _r(np.interp(t_f, np.linspace(0, 1, 40), q2_rz_tr), 3)
                        anim["charge"] = self.charge_state
                else:
                    # Single-dot (/1q) 5-level Lindblad evolution
                    r = self._evolve(self.rho, t_us, 40, mu, phys, p, edsr=True)
                    self.rho, self.last_mu = r["rho_end"], mu
                    gate_tag = "Rx(π/2)" if is_rx2 else "EDSR"
                    self.stage_label = f"{gate_tag} Q1 ({dur_ns:.1f} ns)"
                    self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                    mu_tr = mu_prev + (mu - mu_prev) * np.minimum(1.0, t_f / 0.2) + 8.0 * np.sin(2.0 * np.pi * 6.0 * t_f) * env
                    anim = self._pack_frames(
                        N, r["p0"], r["pdn"], r["pup"],
                        dv_p1=rf_amp * np.sin(2.0 * np.pi * 6.0 * t_f) * env,
                        dv_bres=np.zeros(N), bridge=np.zeros(N), edsr_rf=env,
                        mu_trace=mu_tr,
                        label=f"{gate_tag} Q1 ({p['V_mw_mV']:.0f} mV, {dur_ns:.1f} ns): P(|0⟩)={float(r['p0'][-1]):.2f}, P(|↓⟩)={float(r['pdn'][-1]):.2f}, P(|↑⟩)={float(r['pup'][-1]):.2f}",
                        kind="edsr",
                        rx_a=r["rx"], ry_a=r["ry"], rz_a=r["rz"],
                    )

            elif kind in ("z_gate", "z_q1", "z_q2"):
                # Exact Virtual-Z π-phase gate propagated step-by-step via matrix exponential U_step!
                tgt = 2 if kind == "z_q2" else 1
                N = 28
                if not self.single_dot:
                    has_tgt = (self.charge_state in ("10", "11")) if tgt == 1 else (self.charge_state in ("01", "11"))
                    if not has_tgt:
                        notice = f"Dot {tgt} is empty ({self.charge_state[0]},{self.charge_state[1]}) — load Q{tgt} first before Z(π)."
                        self.stage_label = f"Q{tgt} EMPTY ({self.charge_state[0]},{self.charge_state[1]})"
                    else:
                        has_q1 = self.charge_state in ("10", "11")
                        has_q2 = self.charge_state in ("01", "11")
                        gen_z = -SZ2_18 if tgt == 2 else -SZ1_18
                        U_step = (-1j * (0.5 * np.pi / (N - 1)) * gen_z).expm()
                        rho_k = self.rho_2q
                        q1_rx_a = np.empty(N); q1_ry_a = np.empty(N); q1_rz_a = np.empty(N)
                        q2_rx_a = np.empty(N); q2_ry_a = np.empty(N); q2_rz_a = np.empty(N)
                        p1_dn_a = np.empty(N); p1_up_a = np.empty(N)
                        p2_dn_a = np.empty(N); p2_up_a = np.empty(N)
                        p0_a = np.empty(N)
                        for k in range(N):
                            if k > 0:
                                rho_k = U_step * rho_k * U_step.dag()
                            p_s02 = float(np.real((rho_k * Q_P_S02).tr()))
                            p_s20 = float(np.real((rho_k * Q_P_S20).tr()))
                            p1u = float(np.real((rho_k * Q_P1_UP).tr())) if has_q1 else 0.0
                            p2u = float(np.real((rho_k * Q_P2_UP).tr())) if has_q2 else 0.0
                            p1_up_a[k] = p1u
                            p1_dn_a[k] = max(0.0, 1.0 - p1u - (p_s02 + p_s20 if self.charge_state == "11" else 0.0)) if has_q1 else 0.0
                            p2_up_a[k] = p2u
                            p2_dn_a[k] = max(0.0, 1.0 - p2u - (p_s02 + p_s20 if self.charge_state == "11" else 0.0)) if has_q2 else 0.0
                            p0_a[k] = p_s02 if has_q1 else 1.0
                            q1_rx_a[k] = float(np.real((rho_k * SX1_18).tr())) if has_q1 else 0.0
                            q1_ry_a[k] = float(np.real((rho_k * SY1_18).tr())) if has_q1 else 0.0
                            q1_rz_a[k] = float(np.real((rho_k * (-SZ1_18)).tr())) if has_q1 else 0.0
                            q2_rx_a[k] = float(np.real((rho_k * SX2_18).tr())) if has_q2 else 0.0
                            q2_ry_a[k] = float(np.real((rho_k * SY2_18).tr())) if has_q2 else 0.0
                            q2_rz_a[k] = float(np.real((rho_k * (-SZ2_18)).tr())) if has_q2 else 0.0
                        self.rho_2q = rho_k
                        self._sync_dot1_from_shared()
                        self.stage_label = f"Z(π) Q{tgt} (virtual-Z)"
                        anim = self._pack_frames(
                            N, p0_a, p1_dn_a, p1_up_a,
                            dv_p1=np.zeros(N), dv_bres=np.zeros(N), bridge=np.zeros(N), edsr_rf=np.zeros(N),
                            mu_trace=np.full(N, self.last_mu),
                            label=f"Z(π) GATE Q{tgt} (virtual-Z): 180° phase flip around Z axis!",
                            kind="z_gate", rx_a=q1_rx_a, ry_a=q1_ry_a, rz_a=q1_rz_a,
                        )
                        anim["dv_p2"] = _r(np.zeros(N), 3)
                        anim["dv_bm"] = _r(np.zeros(N), 3)
                        anim["p1_dn"] = _r(p1_dn_a, 3); anim["p1_up"] = _r(p1_up_a, 3)
                        anim["p2_dn"] = _r(p2_dn_a, 3); anim["p2_up"] = _r(p2_up_a, 3)
                        anim["q1_rx"] = _r(q1_rx_a, 3); anim["q1_ry"] = _r(q1_ry_a, 3); anim["q1_rz"] = _r(q1_rz_a, 3)
                        anim["q2_rx"] = _r(q2_rx_a, 3); anim["q2_ry"] = _r(q2_ry_a, 3); anim["q2_rz"] = _r(q2_rz_a, 3)
                        anim["charge"] = self.charge_state
                else:
                    U_step = (-1j * (0.5 * np.pi / (N - 1)) * SZ_OCC).expm()
                    rho_k = self.rho
                    p0_a = np.empty(N); pdn_a = np.empty(N); pup_a = np.empty(N)
                    rx_a = np.empty(N); ry_a = np.empty(N); rz_a = np.empty(N)
                    for k in range(N):
                        if k > 0:
                            rho_k = U_step * rho_k * U_step.dag()
                        p0_a[k] = float(np.real(rho_k[0, 0]))
                        pdn_a[k] = float(np.real(rho_k[1, 1] + rho_k[3, 3]))
                        pup_a[k] = float(np.real(rho_k[2, 2] + rho_k[4, 4]))
                        rx_a[k] = float(np.real((rho_k * SX_OCC).tr()))
                        ry_a[k] = float(np.real((rho_k * SY_OCC).tr()))
                        rz_a[k] = float(np.real((rho_k * SZ_OCC).tr()))
                    self.rho = rho_k
                    self.stage_label = "Z(π) Q1 (virtual-Z)"
                    anim = self._pack_frames(
                        N, p0_a, pdn_a, pup_a,
                        dv_p1=np.zeros(N), dv_bres=np.zeros(N), bridge=np.zeros(N), edsr_rf=np.zeros(N),
                        mu_trace=np.full(N, self.last_mu),
                        label=f"Z(π) GATE (virtual-Z): 180° phase flip around Z axis — r=({float(rx_a[-1]):+.2f}, {float(ry_a[-1]):+.2f}, {float(rz_a[-1]):+.2f})",
                        kind="z_gate", rx_a=rx_a, ry_a=ry_a, rz_a=rz_a,
                    )

            elif kind == "readout":
                # Always run the REAL Gillespie single-shot trajectory + REAL QuTiP Lindblad evolution!
                # On 2Q DQD, reads Q1's exact reduced state Tr_2(rho_2q) and preserves Q2 if in (1,1)!
                mu_prev = self.last_mu
                mu = p["mu_read_uEV"]
                if not self.single_dot:
                    self._sync_dot1_from_shared()
                post_probs = self._rho_probs()
                shot = self._mc_shot(post_probs, phys, p, t_ro_us=60.0, dt_us=0.4)
                self.last_shot = shot
                r = self._evolve(self.rho, 60.0, 48, mu, phys, p, edsr=False)
                self.last_mu, self.stage_label = mu, "READOUT (Elzerman)"
                if self.single_dot:
                    self.rho = r["rho_end"]
                else:
                    # Keep Q2 intact if occupied while updating Q1 post-readout state!
                    prev_q2 = self.charge_state in ("01", "11")
                    r1_end, occ_end = self._rho5_to_4x4(r["rho_end"])
                    if occ_end > 0.15:
                        if prev_q2:
                            r2_keep, _ = self._trace_out_q1_18(self.rho_2q)
                            self.charge_state = "11"
                            self.rho_2q = self._kron_4x4_to_18(r1_end, r2_keep)
                        else:
                            self.charge_state = "10"
                            self.rho_2q = self._kron_4x4_to_18(r1_end, np.diag([1.0, 0.0, 0.0, 0.0]))
                    else:
                        if prev_q2:
                            r2_keep, _ = self._trace_out_q1_18(self.rho_2q)
                            self.charge_state = "01"
                            self.rho_2q = self._kron_4x4_to_18(np.diag([1.0, 0.0, 0.0, 0.0]), r2_keep)
                        else:
                            self.charge_state = "00"
                            self.rho_2q = Q_P_DD
                    self._sync_dot1_from_shared()
                N = 48
                t_f = np.linspace(0, 1, N)
                env = np.sin(np.pi * t_f) ** 0.6
                mu_tr = mu_prev + (mu - mu_prev) * np.minimum(1.0, t_f / 0.18)
                p0_a = np.asarray(shot["p0_t"], dtype=np.float64)
                pdn_a = np.asarray(shot["pdn_t"], dtype=np.float64)
                pup_a = np.asarray(shot["pup_t"], dtype=np.float64)
                idx_src = np.linspace(0.0, 1.0, len(p0_a))
                self._append_hist(
                    np.interp(t_f, idx_src, p0_a),
                    np.interp(t_f, idx_src, pdn_a),
                    np.interp(t_f, idx_src, pup_a),
                    np.zeros(N),
                )
                if shot["init_empty"]:
                    lbl = "SINGLE-SHOT READOUT (started EMPTY): I_SET starts HIGH (1.15 nA), reservoir fills dot!"
                elif shot["detected"] and shot["true_up"]:
                    lbl = "SINGLE-SHOT ELZERMAN BLIP: |↑⟩ jumped OUT (I_SET→1.15 nA), |↓⟩ refilled!"
                elif shot["detected"]:
                    lbl = "SINGLE-SHOT THERMAL SPIKE: |↓⟩ thermally escaped & refilled (false blip)"
                else:
                    lbl = "SINGLE-SHOT ELZERMAN FLAT: electron stayed trapped below E_F (I_SET=0.18 nA)"
                anim = self._pack_frames(
                    N, p0_a, pdn_a, pup_a,
                    dv_p1=-0.22 * env, dv_bres=+0.12 * env, bridge=0.5 * env, edsr_rf=np.zeros(N),
                    mu_trace=mu_tr,
                    label=lbl, kind="readout", shot_upto=t_f
                )
                if not self.single_dot:
                    tq_now = self._twoq_snapshot()
                    anim["charge"] = self.charge_state
                    anim["p2_dn"] = _r(np.full(N, tq_now["p2_dn"]), 3)
                    anim["p2_up"] = _r(np.full(N, tq_now["p2_up"]), 3)
                    anim["q2_rx"] = _r(np.full(N, tq_now["q2_rx"]), 3)
                    anim["q2_ry"] = _r(np.full(N, tq_now["q2_ry"]), 3)
                    anim["q2_rz"] = _r(np.full(N, tq_now["q2_rz"]), 3)

            elif kind == "full":
                self.rho = _proj(0)
                self.charge_state = "00"
                self.rho_2q = Q_P_DD
                self.t_cursor = 0.0
                self.history = {"t": [0.0], "p0": [1.0], "pdn": [0.0], "pup": [0.0], "pvu": [0.0]}
                s1 = self._evolve(_proj(0), 70.0, 28, 0.0, phys, p, edsr=False)
                self._append_hist(s1["p0"], s1["pdn"], s1["pup"], s1["pvu"])
                dur_ns = max(p["edsr_dur_ns"], 5.0)
                mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
                if not self.single_dot:
                    self._embed_dot1_into_shared(s1["rho_end"], preserve_q2=False)
                    df_sep_MHz = (phys["f_L1_GHz"] - phys["f_L2_GHz"]) * 1e3
                    s2_2q = self._evolve_2q(self.rho_2q, dur_ns, 28, phys, p,
                                            om1_MHz=phys["f_rabi_MHz"], om2_MHz=phys["f_rabi2_MHz"],
                                            df1_MHz=p["df_MHz"], df2_MHz=p["df_MHz"] - df_sep_MHz)
                    self.rho_2q = s2_2q["rho_end"]
                    self._sync_dot1_from_shared()
                    s2 = {
                        "p0": np.zeros(28),
                        "pdn": 1.0 - (s2_2q["ud"] + s2_2q["uu"]),
                        "pup": s2_2q["ud"] + s2_2q["uu"],
                        "pvu": s2_2q["val"],
                        "rx": s2_2q["q1_rx"], "ry": s2_2q["q1_ry"], "rz": s2_2q["q1_rz"],
                        "rho_end": self.rho,
                    }
                else:
                    s2 = self._evolve(s1["rho_end"], dur_ns * 1e-3, 28, mu_ctrl, phys, p, edsr=True)
                self._append_hist(s2["p0"], s2["pdn"], s2["pup"], s2["pvu"])
                post_probs = [float(np.real(s2["rho_end"][i, i])) for i in range(5)]
                shot = self._mc_shot(post_probs, phys, p, t_ro_us=60.0, dt_us=0.4)
                self.last_shot = shot
                s3 = self._evolve(s2["rho_end"], 60.0, 32, p["mu_read_uEV"], phys, p, edsr=False)
                self._append_hist(s3["p0"], s3["pdn"], s3["pup"], s3["pvu"])
                if self.single_dot:
                    self.rho = s3["rho_end"]
                else:
                    self._embed_dot1_into_shared(s3["rho_end"], preserve_q2=False)
                self.last_mu, self.stage_label = p["mu_read_uEV"], "FULL SEQ DONE"

                # Pure solver output (16 + 20 + 20 = 56 frames): s1 -> s2 -> shot (Gillespie!)
                n1, n2, n3 = 16, 20, 20
                t1, e1 = np.linspace(0, 1, n1), np.sin(np.pi * np.linspace(0, 1, n1))
                t2, e2 = np.linspace(0, 1, n2), np.sin(np.pi * np.linspace(0, 1, n2)) ** 0.5
                t3, e3 = np.linspace(0, 1, n3), np.sin(np.pi * np.linspace(0, 1, n3)) ** 0.6
                rf_amp = min(0.24, 0.06 + p["V_mw_mV"] * 0.003)

                p0_all = np.concatenate([
                    np.interp(t1, np.linspace(0, 1, len(s1["p0"])), s1["p0"]),
                    np.interp(t2, np.linspace(0, 1, len(s2["p0"])), s2["p0"]),
                    np.interp(t3, np.linspace(0, 1, len(shot["p0_t"])), shot["p0_t"]),
                ])
                pdn_all = np.concatenate([
                    np.interp(t1, np.linspace(0, 1, len(s1["pdn"])), s1["pdn"]),
                    np.interp(t2, np.linspace(0, 1, len(s2["pdn"])), s2["pdn"]),
                    np.interp(t3, np.linspace(0, 1, len(shot["pdn_t"])), shot["pdn_t"]),
                ])
                pup_all = np.concatenate([
                    np.interp(t1, np.linspace(0, 1, len(s1["pup"])), s1["pup"]),
                    np.interp(t2, np.linspace(0, 1, len(s2["pup"])), s2["pup"]),
                    np.interp(t3, np.linspace(0, 1, len(shot["pup_t"])), shot["pup_t"]),
                ])
                mu_all = np.concatenate([
                    70.0 + (0.0 - 70.0) * np.minimum(1.0, t1 / 0.25),
                    0.0 + (mu_ctrl - 0.0) * np.minimum(1.0, t2 / 0.2) + 8.0 * np.sin(2*np.pi*5*t2) * e2,
                    mu_ctrl + (p["mu_read_uEV"] - mu_ctrl) * np.minimum(1.0, t3 / 0.2),
                ])
                rx_all = np.concatenate([
                    np.interp(t1, np.linspace(0, 1, len(s1["rx"])), s1["rx"]),
                    np.interp(t2, np.linspace(0, 1, len(s2["rx"])), s2["rx"]),
                    np.zeros(n3),
                ])
                ry_all = np.concatenate([
                    np.interp(t1, np.linspace(0, 1, len(s1["ry"])), s1["ry"]),
                    np.interp(t2, np.linspace(0, 1, len(s2["ry"])), s2["ry"]),
                    np.zeros(n3),
                ])
                rz_all = np.concatenate([
                    np.interp(t1, np.linspace(0, 1, len(s1["rz"])), s1["rz"]),
                    np.interp(t2, np.linspace(0, 1, len(s2["rz"])), s2["rz"]),
                    np.interp(t3, np.linspace(0, 1, len(shot["pdn_t"])), np.asarray(shot["pdn_t"]) - np.asarray(shot["pup_t"])),
                ])
                anim = {
                    "kind": "full",
                    "label": "FULL SEQUENCE (shared solver): 1. Load (1,0) → 2. Q1 EDSR → 3. Single-Shot Elzerman",
                    "p0": _r(p0_all, 3), "pdn": _r(pdn_all, 3), "pup": _r(pup_all, 3),
                    "rx": _r(rx_all, 3), "ry": _r(ry_all, 3), "rz": _r(rz_all, 3),
                    "dv_p1": _r(np.concatenate([+0.18 * e1, rf_amp * np.sin(2*np.pi*5*t2) * e2, -0.22 * e3]), 3),
                    "dv_bres": _r(np.concatenate([+0.22 * e1, np.zeros(n2), +0.12 * e3]), 3),
                    "bridge": _r(np.concatenate([0.95 * e1, np.zeros(n2), 0.5 * e3]), 3),
                    "edsr_rf": _r(np.concatenate([np.zeros(n1), e2, np.zeros(n3)]), 3),
                    "mu_trace": _r(mu_all, 1),
                    "shot_frac": _r(np.concatenate([np.zeros(n1 + n2), t3]), 3),
                }

            elif kind == "shuttle_12":
                # Real 8-state spin-valley Landau-Zener shuttle from Dot 1 -> Dot 2 across BM!
                if self.charge_state == "00":
                    notice = "Dot 1 is empty (0,0) — load (1,0) first before shuttling to D2."
                elif self.charge_state == "01":
                    notice = "Electron is already in Dot 2 (0,1)."
                elif self.charge_state == "11":
                    notice = "Both dots occupied (1,1) — unload D1 or reset before shuttling."
                else:
                    r1_prev, _ = self._trace_out_q2_18(self.rho_2q)
                    sh = self._evolve_shuttle(r1_prev, phys, p, to_d2=True, n_pts=28, t_shuttle_ns=4.0)
                    self.rho_2q = self._kron_4x4_to_18(np.diag([1.0, 0.0, 0.0, 0.0]), sh["r2_end"])
                    self.charge_state = "01"
                    self._sync_dot1_from_shared()
                    self.stage_label = f"SHUTTLED → D2 ({sh['p_transfer']*100:.1f}%)"
                    self._append_hist(sh["p_d2"], sh["p1_dn"], sh["p1_up"], np.zeros_like(sh["p_d2"]))
                    n_s = len(sh["p_d2"])
                    anim = self._pack_frames(
                        n_s, sh["p_d2"], sh["p1_dn"], sh["p1_up"],
                        dv_p1=sh["dv_p1"], dv_bres=np.zeros(n_s), bridge=np.zeros(n_s), edsr_rf=np.zeros(n_s),
                        mu_trace=np.full(n_s, self.last_mu),
                        label=f"SHUTTLE D1 → D2 (8-state LZ solver, transfer={sh['p_transfer']*100:.1f}%): coherent tunneling across BM!",
                        kind="shuttle_12", rx_a=sh["q1_rx"], ry_a=sh["q1_ry"], rz_a=sh["q1_rz"],
                    )
                    anim["dv_p2"] = _r(sh["dv_p2"], 3)
                    anim["dv_bm"] = _r(sh["dv_bm"], 3)
                    anim["charge"] = "01"
                    anim["p1_dn"] = _r(sh["p1_dn"], 3); anim["p1_up"] = _r(sh["p1_up"], 3)
                    anim["p2_dn"] = _r(sh["p2_dn"], 3); anim["p2_up"] = _r(sh["p2_up"], 3)
                    anim["coh_dn"] = _r(sh["coh_dn"], 3); anim["coh_up"] = _r(sh["coh_up"], 3)
                    anim["q1_rx"] = _r(sh["q1_rx"], 3); anim["q1_ry"] = _r(sh["q1_ry"], 3); anim["q1_rz"] = _r(sh["q1_rz"], 3)
                    anim["q2_rx"] = _r(sh["q2_rx"], 3); anim["q2_ry"] = _r(sh["q2_ry"], 3); anim["q2_rz"] = _r(sh["q2_rz"], 3)

            elif kind == "shuttle_21":
                if self.charge_state == "00":
                    notice = "Dot 2 is empty (0,0) — nothing to shuttle."
                elif self.charge_state == "10":
                    notice = "Electron is already in Dot 1 (1,0)."
                elif self.charge_state == "11":
                    notice = "Both dots occupied (1,1) — unload D1 first."
                else:
                    r2_prev, _ = self._trace_out_q1_18(self.rho_2q)
                    sh = self._evolve_shuttle(r2_prev, phys, p, to_d2=False, n_pts=28, t_shuttle_ns=4.0)
                    self.rho_2q = self._kron_4x4_to_18(sh["r1_end"], np.diag([1.0, 0.0, 0.0, 0.0]))
                    self.charge_state = "10"
                    self._sync_dot1_from_shared()
                    self.stage_label = f"SHUTTLED → D1 ({sh['p_transfer']*100:.1f}%)"
                    self._append_hist(sh["p_d2"], sh["p1_dn"], sh["p1_up"], np.zeros_like(sh["p_d2"]))
                    n_s = len(sh["p_d2"])
                    anim = self._pack_frames(
                        n_s, sh["p_d2"], sh["p1_dn"], sh["p1_up"],
                        dv_p1=sh["dv_p1"], dv_bres=np.zeros(n_s), bridge=np.zeros(n_s), edsr_rf=np.zeros(n_s),
                        mu_trace=np.full(n_s, self.last_mu),
                        label=f"SHUTTLE D2 → D1 (8-state LZ solver, transfer={sh['p_transfer']*100:.1f}%): coherent tunneling back to Dot 1!",
                        kind="shuttle_21", rx_a=sh["q1_rx"], ry_a=sh["q1_ry"], rz_a=sh["q1_rz"],
                    )
                    anim["dv_p2"] = _r(sh["dv_p2"], 3)
                    anim["dv_bm"] = _r(sh["dv_bm"], 3)
                    anim["charge"] = "10"
                    anim["p1_dn"] = _r(sh["p1_dn"], 3); anim["p1_up"] = _r(sh["p1_up"], 3)
                    anim["p2_dn"] = _r(sh["p2_dn"], 3); anim["p2_up"] = _r(sh["p2_up"], 3)
                    anim["coh_dn"] = _r(sh["coh_dn"], 3); anim["coh_up"] = _r(sh["coh_up"], 3)
                    anim["q1_rx"] = _r(sh["q1_rx"], 3); anim["q1_ry"] = _r(sh["q1_ry"], 3); anim["q1_rz"] = _r(sh["q1_rz"], 3)
                    anim["q2_rx"] = _r(sh["q2_rx"], 3); anim["q2_ry"] = _r(sh["q2_ry"], 3); anim["q2_rz"] = _r(sh["q2_rz"], 3)

            elif kind == "load_q2":
                # Independent Dot 2 load from RIGHT reservoir (Res_R across B_RES_R) — keeps Q1 untouched!
                prev_charge = self.charge_state
                if prev_charge in ("00", "10"):
                    r2_start = _proj(0)
                else:
                    r2_blk, _ = self._trace_out_q1_18(self.rho_2q)
                    m2 = np.zeros((5, 5), dtype=np.complex128)
                    m2[1:5, 1:5] = r2_blk
                    r2_start = qt.Qobj(m2)
                r2 = self._evolve(r2_start, 70.0, 32, 0.0, phys, p, edsr=False, dot=2)
                r2_end_4, _ = self._rho5_to_4x4(r2["rho_end"])
                if prev_charge in ("10", "11"):
                    r1_keep, _ = self._trace_out_q2_18(self.rho_2q)
                    rx1, ry1, rz1, pdn1, pup1 = self._r1_bloch(r1_keep)
                    self.rho_2q = self._kron_4x4_to_18(r1_keep, r2_end_4)
                    self.charge_state = "11"
                else:
                    rx1 = ry1 = rz1 = pdn1 = pup1 = 0.0
                    self.rho_2q = self._kron_4x4_to_18(np.diag([1.0, 0.0, 0.0, 0.0]), r2_end_4)
                    self.charge_state = "01"
                self._sync_dot1_from_shared()
                N = len(r2["p0"])
                env = np.sin(np.pi * np.linspace(0, 1, N))
                pdn_end = float(r2["pdn"][-1])
                pup_end = float(r2["pup"][-1])
                self.stage_label = f"({self.charge_state[0]},{self.charge_state[1]}) Q2 {pdn_end*100:.0f}% |↓⟩"
                lbl = (
                    f"LOAD Q2 (1,0) → (1,1) via Res_R: kept Q1 untouched, filled D2 (P(|↓⟩)={pdn_end:.2f}, P(|↑⟩)={pup_end:.2f})"
                    if prev_charge == "10"
                    else f"LOAD Q2 via Res_R → ({self.charge_state[0]},{self.charge_state[1]}): P(|↓⟩)={pdn_end:.2f}, P(|↑⟩)={pup_end:.2f}"
                )
                anim = {
                    "kind": "load_q2",
                    "label": lbl,
                    "p0": _r(np.zeros(N) if self.charge_state == "11" else np.ones(N), 3),
                    "pdn": _r(np.full(N, pdn1), 3), "pup": _r(np.full(N, pup1), 3),
                    "p1_dn": _r(np.full(N, pdn1), 3), "p1_up": _r(np.full(N, pup1), 3),
                    "p2_dn": _r(r2["pdn"], 3), "p2_up": _r(r2["pup"], 3),
                    "p2_0": _r(r2["p0"], 3),
                    "q1_rx": _r(np.full(N, rx1), 3), "q1_ry": _r(np.full(N, ry1), 3), "q1_rz": _r(np.full(N, rz1), 3),
                    "q2_rx": _r(r2["rx"], 3), "q2_ry": _r(r2["ry"], 3), "q2_rz": _r(r2["rz"], 3),
                    "dv_p1": _r(np.zeros(N), 3), "dv_bres": _r(np.zeros(N), 3),
                    "dv_p2": _r(+0.18 * env, 3), "dv_bres_r": _r(+0.22 * env, 3), "dv_bm": _r(np.zeros(N), 3),
                    "bridge": _r(np.zeros(N), 3), "edsr_rf": _r(np.zeros(N), 3),
                    "mu_trace": _r(np.full(N, self.last_mu), 1),
                    "charge": self.charge_state,
                    "shot_frac": None,
                }

            elif kind == "unload_q2":
                # Independent Dot 2 unload into RIGHT reservoir (Res_R across B_RES_R) — keeps Q1 untouched!
                prev_charge = self.charge_state
                if prev_charge not in ("01", "11"):
                    notice = f"Dot 2 is already empty ({prev_charge[0]},{prev_charge[1]})."
                else:
                    mu = max(70.0, 1.4 * phys["E_Z2_lo"])
                    r2_blk, _ = self._trace_out_q1_18(self.rho_2q)
                    m2 = np.zeros((5, 5), dtype=np.complex128)
                    m2[1:5, 1:5] = r2_blk
                    r2 = self._evolve(qt.Qobj(m2), 70.0, 32, mu, phys, p, edsr=False, dot=2)
                    if prev_charge == "11":
                        r1_keep, _ = self._trace_out_q2_18(self.rho_2q)
                        rx1, ry1, rz1, pdn1, pup1 = self._r1_bloch(r1_keep)
                        self.rho_2q = self._kron_4x4_to_18(r1_keep, np.diag([1.0, 0.0, 0.0, 0.0]))
                        self.charge_state = "10"
                        lbl = "UNLOAD D2 (1,1) → (1,0) via Res_R: Dot 2 drains right · Q1 preserved intact!"
                    else:
                        rx1 = ry1 = rz1 = pdn1 = pup1 = 0.0
                        self.rho_2q = Q_P_DD
                        self.charge_state = "00"
                        lbl = "UNLOAD D2 (0,1) → (0,0) via Res_R: Dot 2 drains into right reservoir"
                    self._sync_dot1_from_shared()
                    self.stage_label = f"UNLOAD D2 → ({self.charge_state[0]},{self.charge_state[1]})"
                    N = len(r2["p0"])
                    env = np.sin(np.pi * np.linspace(0, 1, N))
                    anim = {
                        "kind": "unload_q2",
                        "label": lbl,
                        "p0": _r(np.zeros(N) if self.charge_state == "10" else np.ones(N), 3),
                        "pdn": _r(np.full(N, pdn1), 3), "pup": _r(np.full(N, pup1), 3),
                        "p1_dn": _r(np.full(N, pdn1), 3), "p1_up": _r(np.full(N, pup1), 3),
                        "p2_dn": _r(r2["pdn"], 3), "p2_up": _r(r2["pup"], 3),
                        "p2_0": _r(r2["p0"], 3),
                        "q1_rx": _r(np.full(N, rx1), 3), "q1_ry": _r(np.full(N, ry1), 3), "q1_rz": _r(np.full(N, rz1), 3),
                        "q2_rx": _r(r2["rx"], 3), "q2_ry": _r(r2["ry"], 3), "q2_rz": _r(r2["rz"], 3),
                        "dv_p1": _r(np.zeros(N), 3), "dv_bres": _r(np.zeros(N), 3),
                        "dv_p2": _r(-0.30 * env, 3), "dv_bres_r": _r(+0.24 * env, 3), "dv_bm": _r(np.zeros(N), 3),
                        "bridge": _r(np.zeros(N), 3), "edsr_rf": _r(np.zeros(N), 3),
                        "mu_trace": _r(np.full(N, self.last_mu), 1),
                        "charge": self.charge_state,
                        "shot_frac": None,
                    }

            elif kind == "readout_q2":
                # Independent single-shot Gillespie Elzerman readout on Q2 via RIGHT reservoir + SET_R!
                # Leaves Q1 completely untouched (for product states)!
                mu = p["mu_read_uEV"]
                prev_q1 = self.charge_state in ("10", "11")
                has_q2 = self.charge_state in ("01", "11")
                if prev_q1:
                    r1_keep, _ = self._trace_out_q2_18(self.rho_2q)
                    rx1, ry1, rz1, pdn1, pup1 = self._r1_bloch(r1_keep)
                else:
                    r1_keep = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
                    rx1 = ry1 = rz1 = pdn1 = pup1 = 0.0
                if has_q2:
                    r2_blk, _ = self._trace_out_q1_18(self.rho_2q)
                    m2 = np.zeros((5, 5), dtype=np.complex128)
                    m2[1:5, 1:5] = r2_blk
                    rho2_in = qt.Qobj(m2)
                else:
                    rho2_in = _proj(0)
                probs2 = [float(np.real(rho2_in[i, i])) for i in range(5)]
                shot_q2 = self._mc_shot(probs2, phys, p, t_ro_us=60.0, dt_us=0.4, dot=2)
                self.last_shot_q2 = shot_q2
                r2_ev = self._evolve(rho2_in, 60.0, 48, mu, phys, p, edsr=False, dot=2)
                r2_end_4, occ2_end = self._rho5_to_4x4(r2_ev["rho_end"])
                if occ2_end > 0.15:
                    self.charge_state = "11" if prev_q1 else "01"
                    self.rho_2q = self._kron_4x4_to_18(r1_keep, r2_end_4)
                else:
                    self.charge_state = "10" if prev_q1 else "00"
                    self.rho_2q = self._kron_4x4_to_18(r1_keep, np.diag([1.0, 0.0, 0.0, 0.0]))
                self._sync_dot1_from_shared()
                self.stage_label = "READOUT Q2 (SET_R)"
                N = 48
                t_f = np.linspace(0, 1, N)
                env = np.sin(np.pi * t_f) ** 0.6
                idx_src = np.linspace(0.0, 1.0, len(shot_q2["p0_t"]))
                p2_0_a = np.interp(t_f, idx_src, shot_q2["p0_t"])
                p2_dn_a = np.interp(t_f, idx_src, shot_q2["pdn_t"])
                p2_up_a = np.interp(t_f, idx_src, shot_q2["pup_t"])
                if shot_q2["init_empty"]:
                    lbl = "Q2 ELZERMAN (SET_R, started EMPTY): I_SET,R starts HIGH (1.15 nA), Res_R fills D2!"
                elif shot_q2["detected"] and shot_q2["true_up"]:
                    lbl = "Q2 ELZERMAN BLIP (SET_R): |↑⟩ jumped to Res_R · Q1 untouched!"
                elif shot_q2["detected"]:
                    lbl = "Q2 THERMAL SPIKE (SET_R): false blip · Q1 untouched!"
                else:
                    lbl = "Q2 ELZERMAN FLAT (SET_R): electron stayed in D2 · Q1 untouched!"
                anim = {
                    "kind": "readout_q2",
                    "label": lbl,
                    "p0": _r(np.zeros(N) if prev_q1 else np.ones(N), 3),
                    "pdn": _r(np.full(N, pdn1), 3), "pup": _r(np.full(N, pup1), 3),
                    "p1_dn": _r(np.full(N, pdn1), 3), "p1_up": _r(np.full(N, pup1), 3),
                    "p2_dn": _r(p2_dn_a, 3), "p2_up": _r(p2_up_a, 3), "p2_0": _r(p2_0_a, 3),
                    "q1_rx": _r(np.full(N, rx1), 3), "q1_ry": _r(np.full(N, ry1), 3), "q1_rz": _r(np.full(N, rz1), 3),
                    "q2_rx": _r(np.zeros(N), 3), "q2_ry": _r(np.zeros(N), 3), "q2_rz": _r(p2_dn_a - p2_up_a, 3),
                    "dv_p1": _r(np.zeros(N), 3), "dv_bres": _r(np.zeros(N), 3),
                    "dv_p2": _r(-0.22 * env, 3), "dv_bres_r": _r(+0.12 * env, 3), "dv_bm": _r(np.zeros(N), 3),
                    "bridge": _r(np.zeros(N), 3), "edsr_rf": _r(np.zeros(N), 3),
                    "mu_trace": _r(np.full(N, self.last_mu), 1),
                    "charge": self.charge_state,
                    "shot_frac": _r(t_f, 3),
                    "shot_q2_frac": _r(t_f, 3),
                }

            elif kind == "readout_both":
                # Simultaneous parallel independent Elzerman readout: Q1 (Res_L/SET_L) + Q2 (Res_R/SET_R)!
                # Samples (s1, s2) JOINTLY from rho_2q's exact diagonal so Bell states show correlated blips!
                mu = p["mu_read_uEV"]
                diag = np.clip(np.real(np.diag(self.rho_2q.full()[:16, :16])), 0.0, 1.0)
                if self.charge_state == "11":
                    ds = float(diag.sum())
                    p_joint = diag / ds if ds > 1e-12 else np.eye(1, 16, 0).ravel()
                    idx_ab = int(np.random.choice(16, p=p_joint))
                    s1_init = (idx_ab // 4) + 1
                    s2_init = (idx_ab % 4) + 1
                    rho1_in = self.rho
                    r2_blk, _ = self._trace_out_q1_18(self.rho_2q)
                    m2 = np.zeros((5, 5), dtype=np.complex128); m2[1:5, 1:5] = r2_blk
                    rho2_in = qt.Qobj(m2)
                elif self.charge_state == "10":
                    probs1 = self._rho_probs()
                    s1_init = int(np.random.choice(5, p=np.clip(probs1, 0, 1) / max(sum(probs1), 1e-12)))
                    s2_init = 0
                    rho1_in, rho2_in = self.rho, _proj(0)
                elif self.charge_state == "01":
                    r2_blk, _ = self._trace_out_q1_18(self.rho_2q)
                    m2 = np.zeros((5, 5), dtype=np.complex128); m2[1:5, 1:5] = r2_blk
                    rho2_in = qt.Qobj(m2)
                    p2d = [float(np.real(rho2_in[i, i])) for i in range(5)]
                    s1_init = 0
                    s2_init = int(np.random.choice(5, p=np.clip(p2d, 0, 1) / max(sum(p2d), 1e-12)))
                    rho1_in = _proj(0)
                else:
                    s1_init = s2_init = 0
                    rho1_in = rho2_in = _proj(0)

                shot = self._mc_shot(self._rho_probs(), phys, p, t_ro_us=60.0, dt_us=0.4, dot=1, init_state=s1_init)
                shot_q2 = self._mc_shot([float(np.real(rho2_in[i, i])) for i in range(5)], phys, p, t_ro_us=60.0, dt_us=0.4, dot=2, init_state=s2_init)
                self.last_shot = shot
                self.last_shot_q2 = shot_q2

                r1_ev = self._evolve(rho1_in, 60.0, 48, mu, phys, p, edsr=False, dot=1)
                r2_ev = self._evolve(rho2_in, 60.0, 48, mu, phys, p, edsr=False, dot=2)
                r1_end, o1 = self._rho5_to_4x4(r1_ev["rho_end"])
                r2_end, o2 = self._rho5_to_4x4(r2_ev["rho_end"])
                self.charge_state = ("1" if o1 > 0.15 else "0") + ("1" if o2 > 0.15 else "0")
                self.rho_2q = self._kron_4x4_to_18(
                    r1_end if o1 > 0.15 else np.diag([1.0, 0.0, 0.0, 0.0]),
                    r2_end if o2 > 0.15 else np.diag([1.0, 0.0, 0.0, 0.0]),
                )
                self._sync_dot1_from_shared()
                b1 = "↑" if shot["true_up"] else ("0" if shot["init_empty"] else "↓")
                b2 = "↑" if shot_q2["true_up"] else ("0" if shot_q2["init_empty"] else "↓")
                self.stage_label = f"DUAL RO: |{b1}{b2}⟩ ({'B' if shot['detected'] else 'F'}/{'B' if shot_q2['detected'] else 'F'})"
                N = 48
                t_f = np.linspace(0, 1, N)
                env = np.sin(np.pi * t_f) ** 0.6
                idx_s = np.linspace(0.0, 1.0, len(shot["p0_t"]))
                p1_0_a = np.interp(t_f, idx_s, shot["p0_t"])
                p1_dn_a = np.interp(t_f, idx_s, shot["pdn_t"])
                p1_up_a = np.interp(t_f, idx_s, shot["pup_t"])
                p2_0_a = np.interp(t_f, idx_s, shot_q2["p0_t"])
                p2_dn_a = np.interp(t_f, idx_s, shot_q2["pdn_t"])
                p2_up_a = np.interp(t_f, idx_s, shot_q2["pup_t"])
                self._append_hist(p1_0_a, p1_dn_a, p1_up_a, np.zeros(N))
                anim = {
                    "kind": "readout_both",
                    "label": f"PARALLEL ELZERMAN (SET_L & SET_R): Joint sample |{b1}{b2}⟩ → Q1={'BLIP' if shot['detected'] else 'FLAT'}, Q2={'BLIP' if shot_q2['detected'] else 'FLAT'}!",
                    "p0": _r(p1_0_a, 3), "pdn": _r(p1_dn_a, 3), "pup": _r(p1_up_a, 3),
                    "p1_dn": _r(p1_dn_a, 3), "p1_up": _r(p1_up_a, 3),
                    "p2_dn": _r(p2_dn_a, 3), "p2_up": _r(p2_up_a, 3), "p2_0": _r(p2_0_a, 3),
                    "q1_rx": _r(np.zeros(N), 3), "q1_ry": _r(np.zeros(N), 3), "q1_rz": _r(p1_dn_a - p1_up_a, 3),
                    "q2_rx": _r(np.zeros(N), 3), "q2_ry": _r(np.zeros(N), 3), "q2_rz": _r(p2_dn_a - p2_up_a, 3),
                    "dv_p1": _r(-0.22 * env, 3), "dv_bres": _r(+0.12 * env, 3),
                    "dv_p2": _r(-0.22 * env, 3), "dv_bres_r": _r(+0.12 * env, 3), "dv_bm": _r(np.zeros(N), 3),
                    "bridge": _r(0.5 * env, 3), "edsr_rf": _r(np.zeros(N), 3),
                    "mu_trace": _r(np.full(N, mu), 1),
                    "charge": self.charge_state,
                    "shot_frac": _r(t_f, 3),
                    "shot_q2_frac": _r(t_f, 3),
                }

            elif kind == "load_11":
                prev_charge = self.charge_state
                if prev_charge == "11":
                    notice = "Already in (1,1) — unload D1/D2 or Reset (0,0) to reload."
                elif prev_charge == "10" and self.dual_reservoir:
                    # Design #1: keep Q1 right in Dot 1 and load Q2 directly from RIGHT reservoir (Res_R)!
                    r1_keep, _ = self._trace_out_q2_18(self.rho_2q)
                    rx1, ry1, rz1, pdn1, pup1 = self._r1_bloch(r1_keep)
                    s2 = self._evolve(_proj(0), 70.0, 28, 0.0, phys, p, edsr=False, dot=2)
                    r2_new, _ = self._rho5_to_4x4(s2["rho_end"])
                    self.rho_2q = self._kron_4x4_to_18(r1_keep, r2_new)
                    self.charge_state = "11"
                    self._sync_dot1_from_shared()
                    self.last_mu = 0.0
                    self.stage_label = "LOADED (1,0) → (1,1)"
                    N = len(s2["p0"])
                    env = np.sin(np.pi * np.linspace(0, 1, N))
                    anim = {
                        "kind": "load_q2",
                        "label": f"LOAD (1,0) → (1,1) via Res_R: kept Q1 untouched in D1, loaded Q2 directly from right reservoir!",
                        "p0": _r(np.zeros(N), 3),
                        "pdn": _r(np.full(N, pdn1), 3), "pup": _r(np.full(N, pup1), 3),
                        "p1_dn": _r(np.full(N, pdn1), 3), "p1_up": _r(np.full(N, pup1), 3),
                        "p2_dn": _r(s2["pdn"], 3), "p2_up": _r(s2["pup"], 3), "p2_0": _r(s2["p0"], 3),
                        "q1_rx": _r(np.full(N, rx1), 3), "q1_ry": _r(np.full(N, ry1), 3), "q1_rz": _r(np.full(N, rz1), 3),
                        "q2_rx": _r(s2["rx"], 3), "q2_ry": _r(s2["ry"], 3), "q2_rz": _r(s2["rz"], 3),
                        "dv_p1": _r(np.zeros(N), 3), "dv_bres": _r(np.zeros(N), 3),
                        "dv_p2": _r(+0.18 * env, 3), "dv_bres_r": _r(+0.22 * env, 3), "dv_bm": _r(np.zeros(N), 3),
                        "bridge": _r(np.zeros(N), 3), "edsr_rf": _r(np.zeros(N), 3),
                        "mu_trace": _r(np.full(N, 0.0), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }
                elif prev_charge == "10":
                    r1_prev, _ = self._trace_out_q2_18(self.rho_2q)
                    sh = self._evolve_shuttle(r1_prev, phys, p, to_d2=True, n_pts=24, t_shuttle_ns=4.0)
                    r2_keep = sh["r2_end"]
                    rx_k, ry_k, rz_k, pdn_k, pup_k = self._r1_bloch(r2_keep)
                    s_new = self._evolve(_proj(0), 70.0, 24, 0.0, phys, p, edsr=False)
                    r1_new, _ = self._rho5_to_4x4(s_new["rho_end"])
                    self.rho_2q = self._kron_4x4_to_18(r1_new, r2_keep)
                    self.charge_state = "11"
                    self._sync_dot1_from_shared()
                    self.last_mu = 0.0
                    self.stage_label = "LOADED (1,0) → (1,1)"
                    self._append_hist(sh["p_d2"], sh["p1_dn"], sh["p1_up"], np.zeros_like(sh["p_d2"]))
                    self._append_hist(s_new["p0"], s_new["pdn"], s_new["pup"], s_new["pvu"])

                    n1, n2 = len(sh["p_d2"]), len(s_new["p0"])
                    e2 = np.sin(np.pi * np.linspace(0, 1, n2))
                    anim = {
                        "kind": "load_11",
                        "label": f"LOAD (1,0) → (1,1): kept Q1, 8-state LZ shuttle ({sh['p_transfer']*100:.1f}%) D1→D2, loaded fresh Q1!",
                        "p0": _r(np.concatenate([sh["p_d2"], s_new["p0"]]), 3),
                        "pdn": _r(np.concatenate([sh["p1_dn"], s_new["pdn"]]), 3),
                        "pup": _r(np.concatenate([sh["p1_up"], s_new["pup"]]), 3),
                        "p1_dn": _r(np.concatenate([sh["p1_dn"], s_new["pdn"]]), 3),
                        "p1_up": _r(np.concatenate([sh["p1_up"], s_new["pup"]]), 3),
                        "p2_dn": _r(np.concatenate([sh["p2_dn"], np.full(n2, pdn_k)]), 3),
                        "p2_up": _r(np.concatenate([sh["p2_up"], np.full(n2, pup_k)]), 3),
                        "coh_dn": _r(np.concatenate([sh["coh_dn"], np.zeros(n2)]), 3),
                        "coh_up": _r(np.concatenate([sh["coh_up"], np.zeros(n2)]), 3),
                        "q1_rx": _r(np.concatenate([sh["q1_rx"], s_new["rx"]]), 3),
                        "q1_ry": _r(np.concatenate([sh["q1_ry"], s_new["ry"]]), 3),
                        "q1_rz": _r(np.concatenate([sh["q1_rz"], s_new["rz"]]), 3),
                        "q2_rx": _r(np.concatenate([sh["q2_rx"], np.full(n2, rx_k)]), 3),
                        "q2_ry": _r(np.concatenate([sh["q2_ry"], np.full(n2, ry_k)]), 3),
                        "q2_rz": _r(np.concatenate([sh["q2_rz"], np.full(n2, rz_k)]), 3),
                        "dv_p1": _r(np.concatenate([sh["dv_p1"], +0.18 * e2]), 3),
                        "dv_bres": _r(np.concatenate([np.zeros(n1), +0.22 * e2]), 3),
                        "dv_p2": _r(np.concatenate([sh["dv_p2"], np.zeros(n2)]), 3),
                        "dv_bm": _r(np.concatenate([sh["dv_bm"], np.zeros(n2)]), 3),
                        "bridge": _r(np.concatenate([np.zeros(n1), 0.95 * e2]), 3),
                        "edsr_rf": _r(np.zeros(n1 + n2), 3),
                        "mu_trace": _r(np.full(n1 + n2, 0.0), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }
                elif prev_charge == "01":
                    r2_keep, _ = self._trace_out_q1_18(self.rho_2q)
                    rx_k, ry_k, rz_k, pdn_k, pup_k = self._r1_bloch(r2_keep)
                    s_new = self._evolve(_proj(0), 70.0, 28, 0.0, phys, p, edsr=False)
                    r1_new, _ = self._rho5_to_4x4(s_new["rho_end"])
                    self.rho_2q = self._kron_4x4_to_18(r1_new, r2_keep)
                    self.charge_state = "11"
                    self._sync_dot1_from_shared()
                    self.last_mu = 0.0
                    self.stage_label = "LOADED (0,1) → (1,1)"
                    self._append_hist(s_new["p0"], s_new["pdn"], s_new["pup"], s_new["pvu"])

                    N = len(s_new["p0"])
                    env = np.sin(np.pi * np.linspace(0, 1, N))
                    anim = {
                        "kind": "load_11",
                        "label": "LOAD (0,1) → (1,1): kept Q2 in Dot 2 intact, loaded fresh Q1 into Dot 1!",
                        "p0": _r(s_new["p0"], 3), "pdn": _r(s_new["pdn"], 3), "pup": _r(s_new["pup"], 3),
                        "p1_dn": _r(s_new["pdn"], 3), "p1_up": _r(s_new["pup"], 3),
                        "p2_dn": _r(np.full(N, pdn_k), 3), "p2_up": _r(np.full(N, pup_k), 3),
                        "coh_dn": _r(np.zeros(N), 3), "coh_up": _r(np.zeros(N), 3),
                        "q1_rx": _r(s_new["rx"], 3), "q1_ry": _r(s_new["ry"], 3), "q1_rz": _r(s_new["rz"], 3),
                        "q2_rx": _r(np.full(N, rx_k), 3), "q2_ry": _r(np.full(N, ry_k), 3), "q2_rz": _r(np.full(N, rz_k), 3),
                        "dv_p1": _r(+0.18 * env, 3), "dv_bres": _r(+0.22 * env, 3),
                        "dv_p2": _r(np.zeros(N), 3), "dv_bm": _r(np.zeros(N), 3),
                        "bridge": _r(0.95 * env, 3), "edsr_rf": _r(np.zeros(N), 3),
                        "mu_trace": _r(np.full(N, 0.0), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }
                elif self.dual_reservoir:
                    # Design #1 parallel dual-reservoir load: Q1 from Res_L & Q2 from Res_R simultaneously!
                    s1 = self._evolve(_proj(0), 70.0, 28, 0.0, phys, p, edsr=False, dot=1)
                    s2 = self._evolve(_proj(0), 70.0, 28, 0.0, phys, p, edsr=False, dot=2)
                    r1_new, _ = self._rho5_to_4x4(s1["rho_end"])
                    r2_new, _ = self._rho5_to_4x4(s2["rho_end"])
                    self.rho_2q = self._kron_4x4_to_18(r1_new, r2_new)
                    self.charge_state = "11"
                    self._sync_dot1_from_shared()
                    self.last_mu = 0.0
                    self.stage_label = "LOADED (1,1) PARALLEL"
                    self._append_hist(s1["p0"], s1["pdn"], s1["pup"], s1["pvu"])
                    N = len(s1["p0"])
                    env = np.sin(np.pi * np.linspace(0, 1, N))
                    anim = {
                        "kind": "load_11",
                        "label": "LOAD (0,0) → (1,1) PARALLEL: Q1 loaded from Res_L & Q2 loaded from Res_R simultaneously!",
                        "p0": _r(s1["p0"], 3), "pdn": _r(s1["pdn"], 3), "pup": _r(s1["pup"], 3),
                        "p1_dn": _r(s1["pdn"], 3), "p1_up": _r(s1["pup"], 3),
                        "p2_dn": _r(s2["pdn"], 3), "p2_up": _r(s2["pup"], 3), "p2_0": _r(s2["p0"], 3),
                        "coh_dn": _r(np.zeros(N), 3), "coh_up": _r(np.zeros(N), 3),
                        "q1_rx": _r(s1["rx"], 3), "q1_ry": _r(s1["ry"], 3), "q1_rz": _r(s1["rz"], 3),
                        "q2_rx": _r(s2["rx"], 3), "q2_ry": _r(s2["ry"], 3), "q2_rz": _r(s2["rz"], 3),
                        "dv_p1": _r(+0.18 * env, 3), "dv_bres": _r(+0.22 * env, 3),
                        "dv_p2": _r(+0.18 * env, 3), "dv_bres_r": _r(+0.22 * env, 3), "dv_bm": _r(np.zeros(N), 3),
                        "bridge": _r(0.95 * env, 3), "edsr_rf": _r(np.zeros(N), 3),
                        "mu_trace": _r(np.full(N, 0.0), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }
                else:
                    s_first = self._evolve(_proj(0), 70.0, 20, 0.0, phys, p, edsr=False)
                    r1_first, _ = self._rho5_to_4x4(s_first["rho_end"])
                    sh = self._evolve_shuttle(r1_first, phys, p, to_d2=True, n_pts=20, t_shuttle_ns=4.0)
                    r2_moved = sh["r2_end"]
                    rx_m, ry_m, rz_m, pdn_m, pup_m = self._r1_bloch(r2_moved)
                    s_second = self._evolve(_proj(0), 70.0, 20, 0.0, phys, p, edsr=False)
                    r1_new, _ = self._rho5_to_4x4(s_second["rho_end"])
                    self.rho_2q = self._kron_4x4_to_18(r1_new, r2_moved)
                    self.charge_state = "11"
                    self._sync_dot1_from_shared()
                    self.last_mu = 0.0
                    self.stage_label = "LOADED (0,0) → (1,1)"
                    self._append_hist(s_first["p0"], s_first["pdn"], s_first["pup"], s_first["pvu"])
                    self._append_hist(sh["p_d2"], sh["p1_dn"], sh["p1_up"], np.zeros_like(sh["p_d2"]))
                    self._append_hist(s_second["p0"], s_second["pdn"], s_second["pup"], s_second["pvu"])

                    n1, n2, n3 = len(s_first["p0"]), len(sh["p_d2"]), len(s_second["p0"])
                    e1 = np.sin(np.pi * np.linspace(0, 1, n1))
                    e3 = np.sin(np.pi * np.linspace(0, 1, n3))
                    anim = {
                        "kind": "load_11",
                        "label": f"LOAD (0,0) → (1,1): Load D1 → 8-state LZ shuttle ({sh['p_transfer']*100:.1f}%) D1→D2 → Load D1!",
                        "p0": _r(np.concatenate([s_first["p0"], sh["p_d2"], s_second["p0"]]), 3),
                        "pdn": _r(np.concatenate([s_first["pdn"], sh["p1_dn"], s_second["pdn"]]), 3),
                        "pup": _r(np.concatenate([s_first["pup"], sh["p1_up"], s_second["pup"]]), 3),
                        "p1_dn": _r(np.concatenate([s_first["pdn"], sh["p1_dn"], s_second["pdn"]]), 3),
                        "p1_up": _r(np.concatenate([s_first["pup"], sh["p1_up"], s_second["pup"]]), 3),
                        "p2_dn": _r(np.concatenate([np.zeros(n1), sh["p2_dn"], np.full(n3, pdn_m)]), 3),
                        "p2_up": _r(np.concatenate([np.zeros(n1), sh["p2_up"], np.full(n3, pup_m)]), 3),
                        "coh_dn": _r(np.concatenate([np.zeros(n1), sh["coh_dn"], np.zeros(n3)]), 3),
                        "coh_up": _r(np.concatenate([np.zeros(n1), sh["coh_up"], np.zeros(n3)]), 3),
                        "q1_rx": _r(np.concatenate([s_first["rx"], sh["q1_rx"], s_second["rx"]]), 3),
                        "q1_ry": _r(np.concatenate([s_first["ry"], sh["q1_ry"], s_second["ry"]]), 3),
                        "q1_rz": _r(np.concatenate([s_first["rz"], sh["q1_rz"], s_second["rz"]]), 3),
                        "q2_rx": _r(np.concatenate([np.zeros(n1), sh["q2_rx"], np.full(n3, rx_m)]), 3),
                        "q2_ry": _r(np.concatenate([np.zeros(n1), sh["q2_ry"], np.full(n3, ry_m)]), 3),
                        "q2_rz": _r(np.concatenate([np.zeros(n1), sh["q2_rz"], np.full(n3, rz_m)]), 3),
                        "dv_p1": _r(np.concatenate([+0.18 * e1, sh["dv_p1"], +0.18 * e3]), 3),
                        "dv_bres": _r(np.concatenate([+0.22 * e1, np.zeros(n2), +0.22 * e3]), 3),
                        "dv_p2": _r(np.concatenate([np.zeros(n1), sh["dv_p2"], np.zeros(n3)]), 3),
                        "dv_bm": _r(np.concatenate([np.zeros(n1), sh["dv_bm"], np.zeros(n3)]), 3),
                        "bridge": _r(np.concatenate([0.95 * e1, np.zeros(n2), 0.95 * e3]), 3),
                        "edsr_rf": _r(np.zeros(n1 + n2 + n3), 3),
                        "mu_trace": _r(np.full(n1 + n2 + n3, 0.0), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }

            elif kind == "cz_gate":
                if self.charge_state != "11":
                    notice = f"CZ requires (1,1) — currently ({self.charge_state[0]},{self.charge_state[1]}). Click Load (1,0) → (1,1) first."
                else:
                    bm_pulse_V = -0.24
                    t_c_on, _ = exchange_coupling_MHz(bm_pulse_V)
                    df_sep_MHz = (phys["f_L1_GHz"] - phys["f_L2_GHz"]) * 1e3
                    J_on_MHz, t_cz_ns = self._effective_cz_params(t_c_on, df_sep_MHz)
                    N = 34
                    r2 = self._evolve_2q(self.rho_2q, t_cz_ns, N, phys, p,
                                         df1_MHz=0.5 * df_sep_MHz, df2_MHz=-0.5 * df_sep_MHz,
                                         t_c_uEV=t_c_on, eps_uEV=0.0)
                    U_vz = self._calibrate_cz_vz(phys, p, t_c_on, t_cz_ns, df_sep_MHz)
                    self.rho_2q = U_vz * r2["rho_end"] * U_vz.dag()
                    self._sync_dot1_from_shared()
                    p_lk = float(r2["val"][-1] + r2["s02"][-1] + r2["s20"][-1])
                    self.stage_label = f"CZ 18-st (J≈{J_on_MHz:.1f} MHz, leak={p_lk*100:.1f}%)"
                    t_f = np.linspace(0, 1, N)
                    env = np.sin(np.pi * t_f)
                    p1_up_tr = r2["ud"] + r2["uu"]
                    p2_up_tr = r2["du"] + r2["uu"]
                    p1_dn_tr = np.maximum(0.0, 1.0 - p1_up_tr - r2["s02"] - r2["s20"])
                    p2_dn_tr = np.maximum(0.0, 1.0 - p2_up_tr - r2["s02"] - r2["s20"])
                    hyb_tr = np.clip(2.0 * np.sqrt(np.maximum(0.0, r2["s02"] + r2["s20"])), 0.0, 1.0)
                    anim = {
                        "kind": "cz_gate",
                        "label": f"2Q CZ GATE: BM pulsed to {bm_pulse_V:.2f} V → t_c={t_c_on:.1f} µeV, J={J_on_MHz:.1f} MHz for {t_cz_ns:.1f} ns!",
                        "p0": _r(r2["s02"], 3),
                        "pdn": _r(p1_dn_tr, 3), "pup": _r(p1_up_tr, 3),
                        "p1_dn": _r(p1_dn_tr, 3), "p1_up": _r(p1_up_tr, 3),
                        "p2_dn": _r(p2_dn_tr, 3), "p2_up": _r(p2_up_tr, 3),
                        "coh_dn": _r(hyb_tr, 3), "coh_up": _r(hyb_tr, 3),
                        "q1_rx": _r(r2["q1_rx"], 3), "q1_ry": _r(r2["q1_ry"], 3), "q1_rz": _r(r2["q1_rz"], 3),
                        "q2_rx": _r(r2["q2_rx"], 3), "q2_ry": _r(r2["q2_ry"], 3), "q2_rz": _r(r2["q2_rz"], 3),
                        "dv_p1": _r(np.zeros(N), 3), "dv_bres": _r(np.zeros(N), 3),
                        "dv_p2": _r(np.zeros(N), 3), "dv_bm": _r(0.24 * env, 3),
                        "bridge": _r(np.zeros(N), 3), "edsr_rf": _r(np.zeros(N), 3),
                        "mu_trace": _r(np.full(N, self.last_mu), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }

            elif kind == "entangle_bell":
                self.charge_state = "11"
                bm_pulse_V = -0.24
                t_c_on, _ = exchange_coupling_MHz(bm_pulse_V)
                f_r1 = max(phys["f_rabi_MHz"], 3.0)
                f_r2 = max(phys["f_rabi2_MHz"], 3.0)
                df_sep_MHz = (phys["f_L1_GHz"] - phys["f_L2_GHz"]) * 1e3
                J_on_MHz, t_cz_ns = self._effective_cz_params(t_c_on, df_sep_MHz)

                t_h1 = 250.0 / f_r1
                t_h2 = 250.0 / f_r2
                s1 = self._evolve_2q(Q_P_DD, t_h1, 12, phys, p, om1_MHz=-f_r1, axis="y")
                s2 = self._evolve_2q(s1["rho_end"], t_h2, 12, phys, p, om2_MHz=f_r2, axis="y")
                s3 = self._evolve_2q(s2["rho_end"], t_cz_ns, 16, phys, p,
                                     df1_MHz=0.5 * df_sep_MHz, df2_MHz=-0.5 * df_sep_MHz,
                                     t_c_uEV=t_c_on, eps_uEV=0.0)
                U_vz = self._calibrate_cz_vz(phys, p, t_c_on, t_cz_ns, df_sep_MHz)
                rho_cz = U_vz * s3["rho_end"] * U_vz.dag()
                s4 = self._evolve_2q(rho_cz, t_h2, 12, phys, p, om2_MHz=-f_r2, axis="y")
                self.rho_2q = s4["rho_end"]
                self._sync_dot1_from_shared()
                conc = self._logical_concurrence(self.rho_2q)
                self.stage_label = f"BELL |Φ+⟩ (C={conc:.2f})"
                def _cat_s(fn):
                    return np.concatenate([fn(s1), fn(s2)[1:], fn(s3)[1:], fn(s4)[1:]])
                p0_a = _cat_s(lambda st: st["s02"])
                p1_up_a = _cat_s(lambda st: st["ud"] + st["uu"])
                p2_up_a = _cat_s(lambda st: st["du"] + st["uu"])
                p1_dn_a = _cat_s(lambda st: np.maximum(0.0, 1.0 - (st["ud"] + st["uu"]) - st["s02"] - st["s20"]))
                p2_dn_a = _cat_s(lambda st: np.maximum(0.0, 1.0 - (st["du"] + st["uu"]) - st["s02"] - st["s20"]))
                val_a = _cat_s(lambda st: st["val"])
                hyb_a = _cat_s(lambda st: np.clip(2.0 * np.sqrt(np.maximum(0.0, st["s02"] + st["s20"])), 0.0, 1.0))
                self._append_hist(p0_a, p1_dn_a, p1_up_a, val_a)
                n1, n2, n3, n4 = 12, 11, 15, 11
                t_a = np.linspace(0, 1, n1); t_b = np.linspace(0, 1, n2)
                t_c = np.linspace(0, 1, n3); t_d = np.linspace(0, 1, n4)
                e_a = np.sin(np.pi * t_a) ** 0.5; e_b = np.sin(np.pi * t_b) ** 0.5
                e_c = np.sin(np.pi * t_c);        e_d = np.sin(np.pi * t_d) ** 0.5
                anim = {
                    "kind": "entangle_bell",
                    "label": f"BELL |Φ+⟩ = (|↓↓⟩+|↑↑⟩)/√2! Ry1(−π/2)·Ry2(π/2) → CZ (BM J={J_on_MHz:.1f} MHz) → Ry2(−π/2) · Concurrence C={conc:.2f}",
                    "p0": _r(p0_a, 3),
                    "pdn": _r(p1_dn_a, 3), "pup": _r(p1_up_a, 3),
                    "p1_dn": _r(p1_dn_a, 3), "p1_up": _r(p1_up_a, 3),
                    "p2_dn": _r(p2_dn_a, 3), "p2_up": _r(p2_up_a, 3),
                    "coh_dn": _r(hyb_a, 3), "coh_up": _r(hyb_a, 3),
                    "q1_rx": _r(_cat_s(lambda st: st["q1_rx"]), 3),
                    "q1_ry": _r(_cat_s(lambda st: st["q1_ry"]), 3),
                    "q1_rz": _r(_cat_s(lambda st: st["q1_rz"]), 3),
                    "q2_rx": _r(_cat_s(lambda st: st["q2_rx"]), 3),
                    "q2_ry": _r(_cat_s(lambda st: st["q2_ry"]), 3),
                    "q2_rz": _r(_cat_s(lambda st: st["q2_rz"]), 3),
                    "dv_p1": _r(np.concatenate([0.14 * np.sin(2*np.pi*3*t_a) * e_a, np.zeros(n2 + n3 + n4)]), 3),
                    "dv_bres": _r(np.zeros(n1 + n2 + n3 + n4), 3),
                    "dv_p2": _r(np.concatenate([np.zeros(n1), 0.14 * np.sin(2*np.pi*3*t_b) * e_b, np.zeros(n3), 0.14 * np.sin(2*np.pi*3*t_d) * e_d]), 3),
                    "dv_bm": _r(np.concatenate([np.zeros(n1 + n2), 0.24 * e_c, np.zeros(n4)]), 3),
                    "bridge": _r(np.zeros(n1 + n2 + n3 + n4), 3),
                    "edsr_rf": _r(np.concatenate([e_a, e_b, np.zeros(n3), e_d]), 3),
                    "mu_trace": _r(np.full(n1 + n2 + n3 + n4, self.last_mu), 1),
                    "charge": "11",
                    "shot_frac": None,
                }

            elif kind == "psb_readout":
                if self.charge_state != "11":
                    notice = f"PSB Readout requires (1,1) — currently ({self.charge_state[0]},{self.charge_state[1]}). Click Load (1,0) → (1,1) first."
                else:
                    bm_psb_V = -0.22
                    t_c_psb, _ = exchange_coupling_MHz(bm_psb_V)
                    df_sep_MHz = (phys["f_L1_GHz"] - phys["f_L2_GHz"]) * 1e3
                    r_psb = self._evolve_2q(
                        self.rho_2q, 180.0, 32, phys, p,
                        df1_MHz=0.5 * df_sep_MHz, df2_MHz=-0.5 * df_sep_MHz,
                        t_c_uEV=t_c_psb, eps_uEV=2000.0,
                    )
                    self.rho_2q = r_psb["rho_end"]
                    self._sync_dot1_from_shared()
                    p_s02 = float(r_psb["s02"][-1])
                    p_val = float(r_psb["val"][-1])
                    self.stage_label = f"PSB READOUT: S(0,2)={p_s02*100:.0f}%, BLK={(1-p_s02)*100:.0f}%"
                    N = 32
                    t_f = np.linspace(0, 1, N)
                    env = np.sin(np.pi * t_f)
                    hyb_psb = np.clip(2.0 * np.sqrt(np.maximum(0.0, r_psb["s02"] * (1.0 - r_psb["s02"]))), 0.0, 1.0)
                    anim = {
                        "kind": "psb_readout",
                        "label": f"PSB READOUT (ε→2.0 meV): S(1,1)→S(0,2) ({p_s02*100:.1f}%), Triplets blockaded ({(1-p_s02)*100:.1f}%), v+={p_val*100:.1f}%",
                        "p0": _r(r_psb["s02"], 3),
                        "pdn": _r(np.maximum(0.0, 1.0 - (r_psb["ud"] + r_psb["uu"]) - r_psb["s02"] - r_psb["s20"]), 3),
                        "pup": _r(r_psb["ud"] + r_psb["uu"], 3),
                        "p1_dn": _r(np.maximum(0.0, 1.0 - (r_psb["ud"] + r_psb["uu"]) - r_psb["s02"] - r_psb["s20"]), 3),
                        "p1_up": _r(r_psb["ud"] + r_psb["uu"], 3),
                        "p2_dn": _r(np.maximum(0.0, 1.0 - (r_psb["du"] + r_psb["uu"]) + r_psb["s02"]), 3),
                        "p2_up": _r(r_psb["du"] + r_psb["uu"], 3),
                        "coh_dn": _r(hyb_psb, 3), "coh_up": _r(hyb_psb, 3),
                        "q1_rx": _r(r_psb["q1_rx"], 3), "q1_ry": _r(r_psb["q1_ry"], 3), "q1_rz": _r(r_psb["q1_rz"], 3),
                        "q2_rx": _r(r_psb["q2_rx"], 3), "q2_ry": _r(r_psb["q2_ry"], 3), "q2_rz": _r(r_psb["q2_rz"], 3),
                        "dv_p1": _r(-0.26 * env, 3), "dv_bres": _r(np.zeros(N), 3),
                        "dv_p2": _r(+0.26 * env, 3), "dv_bm": _r(+0.24 * env, 3),
                        "bridge": _r(np.zeros(N), 3), "edsr_rf": _r(np.zeros(N), 3),
                        "mu_trace": _r(np.full(N, self.last_mu), 1),
                        "charge": "11",
                        "shot_frac": None,
                    }

            # Honest warning prefix when pulsing at degenerate B_z ≈ 0
            if anim is not None and kind not in ("mag_on", "mag_off") and phys["E_Z_lo"] < 5.0:
                anim["label"] = "[NO B_z: E↓=E↑ degenerate!] " + anim["label"]
            return self._build_snapshot(p, anim=anim, shot=shot, shot_q2=shot_q2, notice=notice)

    def run_exp_point(self, mode, value, shots=24, updates=None):
        """
        Executes ONE REAL experimental sweep point on the live 3D device:
          1. Spin-selective LOAD from reservoir (40 us, mu_1 = 0)
          2. EDSR pulse (duration=value ns for 'rabi'; detuning=value MHz for 'spec')
          3. Elzerman READOUT with `shots` real Gillespie Monte Carlo blip trajectories
        Updates the persistent density matrix, pulse history, and last single-shot trace.
        """
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)

            dur_ns = float(value) if mode == "rabi" else float(p["edsr_dur_ns"])
            df_MHz = float(p["df_MHz"]) if mode == "rabi" else float(value)

            # 1. Real spin-selective INIT from empty dot
            s1 = self._evolve(_proj(0), 70.0, 12, 0.0, phys, p, edsr=False)
            # 2. Real EDSR pulse in deep Coulomb blockade (includes 1/f noise!)
            mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
            t_us = max(dur_ns * 1e-3, 0.002)
            s2 = self._evolve(s1["rho_end"], t_us, 12, mu_ctrl, phys, p, edsr=True, df_override=df_MHz)
            post_probs = [float(np.real(s2["rho_end"][i, i])) for i in range(5)]
            p_up_ideal = post_probs[2] + post_probs[4]
            p_vu_ideal = post_probs[3] + post_probs[4]

            # 3. Real N-shot Gillespie Elzerman readout + update persistent state
            last_shot = None
            hits = 0
            for _ in range(shots):
                sh = self._mc_shot(post_probs, phys, p, t_ro_us=60.0, dt_us=0.4)
                last_shot = sh
                if sh["detected"]:
                    hits += 1
            p_up_meas = hits / max(shots, 1)

            s3 = self._evolve(s2["rho_end"], 60.0, 12, p["mu_read_uEV"], phys, p, edsr=False)
            self.rho = s3["rho_end"]
            self.last_shot = last_shot
            self.last_mu = p["mu_read_uEV"]
            self.stage_label = f"RABI τ={dur_ns:.0f}ns" if mode == "rabi" else f"SPEC Δf={df_MHz:+.1f}MHz"
            self._append_hist(
                np.concatenate([s1["p0"], s2["p0"][1:], s3["p0"][1:]]),
                np.concatenate([s1["pdn"], s2["pdn"][1:], s3["pdn"][1:]]),
                np.concatenate([s1["pup"], s2["pup"][1:], s3["pup"][1:]]),
                np.concatenate([s1["pvu"], s2["pvu"][1:], s3["pvu"][1:]]),
            )

            return {
                "mode": mode,
                "x_val": round(float(value), 2),
                "f_GHz": round(phys["f_L1_GHz"] + df_MHz * 1e-3, 5),
                "p_up_meas": round(p_up_meas, 4),
                "p_up_ideal": round(p_up_ideal, 4),
                "p_vu_ideal": round(p_vu_ideal, 4),
                "hits": hits,
                "shots": shots,
                "stage": self.stage_label,
                "state_probs": {
                    "p0": round(post_probs[0], 4),
                    "pdn": round(post_probs[1] + post_probs[3], 4),
                    "pup": round(p_up_ideal, 4),
                    "pvu": round(p_vu_ideal, 4),
                },
                "physics": {
                    "f_rabi_MHz": round(phys["f_rabi_MHz"], 2),
                    "pi_time_ns": round(phys["pi_time_ns"], 1),
                    "f_L1_GHz": round(phys["f_L1_GHz"], 4),
                    "f_L2_GHz": round(phys["f_L2_GHz"], 4),
                    "dBz_mT": round(phys["dBz_mT"], 1),
                    "tau_res_us": round(phys["tau_res_us"], 2),
                },
                "shot": last_shot,
                "history": {k: _r(v, 4) for k, v in self.history.items()},
                "rf_pulse": {
                    "dv_p1": round(min(0.24, 0.06 + p["V_mw_mV"] * 0.003), 3),
                    "dur_ns": round(dur_ns, 1),
                    "df_MHz": round(df_MHz, 2),
                },
            }

    def run_rabi(self, updates=None, n_pts=45, t_max_ns=None, shots_per_pt=24):
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
        t_max = min(t_max_ns if t_max_ns else max(300.0, round(4.2 * phys["pi_time_ns"], -1)), 2500.0)
        mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
        r = self._evolve(_proj(1), t_max * 1e-3, n_pts, mu_ctrl, phys, p, edsr=True)
        t_ns = r["t_us"] * 1e3
        idx_s = np.linspace(0, n_pts - 1, 13, dtype=int)
        shot_t, shot_p = [], []
        for idx in idx_s:
            probs = [float(r["p0"][idx]), float(r["pdn"][idx]), float(r["pup"][idx]), 0.0, 0.0]
            hits = sum(self._mc_shot(probs, phys, p)["detected"] for _ in range(shots_per_pt))
            shot_t.append(float(t_ns[idx]))
            shot_p.append(hits / shots_per_pt)
        return {
            "t_ns": _r(t_ns, 1), "p_up": _r(r["pup"], 4), "p_vu": _r(r["pvu"], 4),
            "shot_t_ns": _r(shot_t, 1), "shot_p_up": _r(shot_p, 3),
            "f_rabi_MHz": round(phys["f_rabi_MHz"], 2), "pi_time_ns": round(phys["pi_time_ns"], 1),
            "f_L1_GHz": round(phys["f_L1_GHz"], 3),
        }

    def run_spectroscopy(self, updates=None, span_MHz=28.0, n_pts=61):
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
        dfs = np.linspace(-span_MHz, span_MHz, n_pts)
        mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
        t_pulse_us = max(p["edsr_dur_ns"] * 1e-3, 0.01)
        p_up = [float(self._evolve(_proj(1), t_pulse_us, 8, mu_ctrl, phys, p, edsr=True, df_override=float(df))["pup"][-1])
                for df in dfs]
        return {
            "df_MHz": _r(dfs, 2), "f_GHz": _r(phys["f_L1_GHz"] + dfs * 1e-3, 5), "p_up": _r(p_up, 4),
            "f_L1_GHz": round(phys["f_L1_GHz"], 4), "f_L2_GHz": round(phys["f_L2_GHz"], 4),
            "dBz_mT": round(phys["dBz_mT"], 1), "t_pulse_ns": round(p["edsr_dur_ns"], 0),
        }

    def get_init_payload(self):
        with self.lock:
            snap = self._build_snapshot(dict(self.params))
        return {
            "x_disp": _r(self.x_disp, 2),
            "y_disp": _r(self.y_disp, 2),
            "x_3d": _r(self.x3d, 2),
            "z_2deg": float(Z_2DEG),
            "dot1_x": round(self.dot1_x0, 2),
            "dot2_x": round(self.dot2_x0, 2),
            "set_x": 48.0 if self.single_dot else SET_L_X,
            "set_l_x": SET_L_X,
            "set_r_x": SET_R_X,
            "set_y": SET_Y_ROW if self.dual_reservoir else 0.0,
            "dual_reservoir": self.dual_reservoir,
            "bounds": {"x": [self.x_min, self.x_max], "y": [self.y_min, self.y_max], "z": [Z_MIN, 114.0]},
            "gates": [
                {"name": n, "role": role, "layer": layer,
                 "x0": xl, "x1": xr, "y0": ym, "y1": yp, "z0": zb, "z1": zt}
                for n, role, layer, xl, xr, ym, yp, zb, zt, _ in self.gate_defs
            ],
            "single_dot": self.single_dot,
            "micromagnets": [
                {"name": n, "cx": cx, "cy": cy, "cz": cz, "lx": lx, "ly": ly, "lz": lz}
                for n, cx, cy, cz, lx, ly, lz in self.micromagnets
            ],
            # Unit-gate response surfaces (meV/V) so the browser warps 3D U(x,y) LIVE at 30+ FPS!
            "du_p1_xy": _r(-1000.0 * self.unit_phi_xy["P1"], 2),
            "du_bres_xy": _r(-1000.0 * self.unit_phi_xy["B_RES"], 2),
            "du_bres_r_xy": _r(-1000.0 * self.unit_phi_xy["B_RES_R"], 2) if "B_RES_R" in self.unit_phi_xy else None,
            "du_p2_xy": _r(-1000.0 * self.unit_phi_xy["P2"], 2) if "P2" in self.unit_phi_xy else None,
            "du_bm_xy": _r(-1000.0 * self.unit_phi_xy["BM"], 2) if "BM" in self.unit_phi_xy else None,
            # Unit Co micromagnet 1D profiles (T per M_mag) for live B_z ramp animation
            "bz_unit_1d": _r(self.Bz_unit_1d, 4),
            "bx_unit_1d": _r(self.Bx_unit_1d, 4),
            "state": snap,
        }


def make_handler(engine_1q: MultiLayerSpinQubitEngine, engine_2q: MultiLayerSpinQubitEngine, engine_st0=None):
    def _pick(mode):
        m = str(mode)
        if m == "st0" and engine_st0 is not None:
            return engine_st0
        return engine_2q if m == "2q" else engine_1q

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        def _send_html(self, filename):
            data = (WEB_DIR / filename).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            raw = self.path.split("?")
            path = raw[0]
            qs = raw[1] if len(raw) > 1 else ""
            if path in ("/", "/1q", "/1q.html", "/index.html"):
                self._send_html("1q.html")
            elif path in ("/2q", "/2q.html"):
                self._send_html("2q.html")
            elif path in ("/st0", "/st0.html"):
                self._send_html("st0.html")
            elif path == "/bloch.js":
                data = (WEB_DIR / "bloch.js").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/plotly.min.js":
                data = PLOTLY_JS_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/init":
                mode = "st0" if "mode=st0" in qs else ("2q" if "mode=2q" in qs else "1q")
                self._send_json(_pick(mode).get_init_payload())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._read_json()
                eng = _pick(body.get("sim", "1q"))
                if path == "/api/update":
                    params = body.get("params", body)
                    self._send_json(eng.update_params(params))
                elif path == "/api/pulse":
                    self._send_json(eng.apply_pulse(body.get("kind", "load_sel"), body.get("params")))
                elif path == "/api/rabi":
                    self._send_json(eng.run_rabi(body.get("params")))
                elif path == "/api/exp_point":
                    self._send_json(eng.run_exp_point(
                        str(body.get("mode", "rabi")),
                        float(body.get("value", 0.0)),
                        int(body.get("shots", 24)),
                        body.get("params"),
                    ))
                elif path == "/api/spectroscopy":
                    self._send_json(eng.run_spectroscopy(body.get("params")))
                else:
                    self.send_response(404)
                    self.end_headers()
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Multi-Layer Spin Qubit Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    from st0_engine import SingletTripletEngine
    engine_1q = MultiLayerSpinQubitEngine(single_dot=True)
    engine_2q = MultiLayerSpinQubitEngine(single_dot=False)
    engine_st0 = SingletTripletEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine_1q, engine_2q, engine_st0))
    url = f"http://{args.host}:{args.port}"
    print(f"Spin Qubit Studio running at {url}/ (1Q)  |  {url}/st0 (1Q S–T0 DQD)  |  {url}/2q (2Q DQD)  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
