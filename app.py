"""
Unified 2D + 3D Spin-Valley Quantum Dot Web Simulator (zero external CDN).

Serves a single-page WebGL frontend (web/index.html) backed by:
  - 3D Laplace variable-permittivity electrostatics (dqd_fields_3d.npz)
  - Exact 3D cobalt micromagnet stray fields (magpylib, in dqd_fields_3d.npz)
  - 4-component spin-valley split-operator Schrödinger evolution (live!)
  - Local spin-valley eigenbasis initialization & readout (no fake leakage)
  - Continuous SET charge sensor + single-shot Elzerman readout
  - Real-unit 4-level QuTiP Lindblad solver (on demand)

Usage:
  /mnt/oldhome/poojith/miniconda3/envs/quantum/bin/python app.py
  Then open http://127.0.0.1:8050 in your browser.
"""

import argparse
from collections import deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
import threading
import webbrowser

import numpy as np
import plotly
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from device_params import (
    X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX, Z_2DEG,
    GATE_SPECS, GATE_Y_LEN, GATE_HEIGHT,
    MICROMAGNET_SPECS, VALLEY_STEP_X, FIELDS_NPZ_PATH,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
PLOTLY_JS_PATH = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


# =============================================================================
# 1. HELPERS: SCREENING, NOISE, SET SENSOR, PAULI ROTATIONS
# =============================================================================
def apply_tf_screening(U_bare, E_F=-8.0, kT=1.2, gamma=0.35, alpha_scr=12.0, sigma=(1.2, 2.2)):
    U_eff = U_bare.copy()
    n_rel = np.zeros_like(U_bare)
    for _ in range(4):
        arg = np.clip((E_F - U_eff) / max(kT, 0.2), -40.0, 40.0)
        n_rel = np.log1p(np.exp(arg)) * kT / 10.0
        U_hartree = alpha_scr * gaussian_filter(n_rel, sigma=sigma)
        U_eff = (1.0 - gamma) * U_eff + gamma * (U_bare + U_hartree)
    return U_eff, n_rel


class PinkNoise1f:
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


def set_current_from_charge(v_set, n1, n2, add_noise=True):
    alpha_set = 0.15
    Ec_set = 1.8
    kT = 0.015
    I_max, I_bg = 1.2, 0.05
    noise_std = 0.025
    # Centered near steepest Coulomb flank at P_SET = 0.24 V (3D Laplace operating point)
    mu_set = alpha_set * (v_set * 1000.0 - 237.5) - 0.22 * n1 - 0.10 * n2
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
    collapsed_up = bool(np.random.rand() < p_up)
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
    return {
        "t_us": np.round(t_axis, 2).tolist(),
        "i_nA": np.round(i_trace, 4).tolist(),
        "threshold": round(threshold, 4),
        "true_up": collapsed_up,
        "detected": detected,
    }


def apply_pauli_rotation_2x2(a, b, hx, hz, dt_step, hbar):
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


def _r2(arr, nd=2):
    return np.round(np.asarray(arr, dtype=np.float64), nd).tolist()


# =============================================================================
# 2. UNIFIED 2D + 3D SIMULATION ENGINE
# =============================================================================
class UnifiedSpinQubitEngine:
    def __init__(self, npz_path=ROOT_DIR / FIELDS_NPZ_PATH):
        self.lock = threading.Lock()
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(
                f"{self.npz_path} not found. Run build_3d_fields.py first."
            )
        data = np.load(self.npz_path)
        self.x3d = data["x"]
        self.y3d = data["y"]
        self.z3d = data["z"]  # Z-up: [-85, 0] nm
        self.gate_names = [str(n) for n in data["gate_names"]]
        self.unit_phi_xz_raw = data["unit_phi_xz"]  # (n_g, nz3, nx3)
        self.unit_phi_xy_raw = data["unit_phi_xy"]  # (n_g, ny3, nx3)
        self.B_xz_unit_raw = data["B_xz_unit"]      # (nz3, nx3, 3)
        self.B_xy_unit_raw = data["B_xy_unit"]      # (ny3, nx3, 3)
        self.dot1_x0 = float(data["x_dot1"])

        # Default operating voltages (P_SET=0.24 aligns all three 2DEG puddles)
        self.default_v = {n: dv for n, _, _, dv in GATE_SPECS}
        self.default_v["P_SET"] = 0.24

        # Physics grid for 4-component spin-valley split-operator (x, z)
        self.nx, self.nz = 160, 44
        self.x = np.linspace(X_MIN, X_MAX, self.nx)
        self.z_depth = np.linspace(15.0, 85.0, self.nz)  # positive depth (z_cad = -z_depth)
        self.z_cad = -self.z_depth
        self.dx = self.x[1] - self.x[0]
        self.dz = self.z_depth[1] - self.z_depth[0]
        self.X, self.Z = np.meshgrid(self.x, self.z_depth)
        self.idx_2deg = int(np.argmin(np.abs(self.z_depth - abs(Z_2DEG))))

        # Interpolate 3D Laplace basis onto physics (nz, nx) grid
        pts_xz = np.stack([-self.Z, self.X], axis=-1)
        self.unit_phi_xz = {}
        for i, name in enumerate(self.gate_names):
            itp = RegularGridInterpolator((self.z3d, self.x3d), self.unit_phi_xz_raw[i],
                                          bounds_error=False, fill_value=0.0)
            self.unit_phi_xz[name] = itp(pts_xz)

        # Compact 3D display grid for WebGL U(x, y) & 2DEG puddles
        self.nx3_disp, self.ny3_disp = 64, 28
        self.x_disp = np.linspace(X_MIN, X_MAX, self.nx3_disp)
        self.y_disp = np.linspace(Y_MIN, Y_MAX, self.ny3_disp)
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

        # Downsampled indices for lightweight 2D (x, z) JSON streaming
        self.sx2 = slice(None, None, 2)  # 80 pts along x
        self.sz2 = slice(None, None, 2)  # 22 pts along z

        # Static vertical quantum well + soft edges
        qw_width = 6.0
        self.U_static_bg = (
            120.0 * (1.0 - np.exp(-0.5 * ((self.Z - abs(Z_2DEG)) / qw_width) ** 2))
            + 300.0 * np.exp(-((self.X - self.x[0]) / 12.0) ** 2)
            + 300.0 * np.exp(-((self.X - self.x[-1]) / 12.0) ** 2)
            + 300.0 * np.exp(-((self.Z - self.z_depth[0]) / 5.0) ** 2)
            + 300.0 * np.exp(-((self.Z - self.z_depth[-1]) / 5.0) ** 2)
        )
        self.mask_dot1 = (self.X >= -220.0) & (self.X < -110.0)
        self.mask_dot2 = (self.X >= -110.0) & (self.X <= 0.0)

        # Split-operator constants (meV, nm, ps) for Si m* = 0.19 m_e
        self.hbar = 0.6582119569
        hbar2_over_2m = 38.10 / 0.19
        self.dt = 0.0045
        self.steps_per_frame = 4
        kx = 2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx)
        kz = 2.0 * np.pi * np.fft.fftfreq(self.nz, d=self.dz)
        KX, KZ = np.meshgrid(kx, kz)
        self.exp_T = np.exp(-1j * hbar2_over_2m * (KX**2 + KZ**2) * self.dt / self.hbar)

        # Spatial g-factor & atomic step valley phase
        self.g_x = 1.998 + 0.008 * np.tanh((self.x + 110.0) / 35.0)
        self.phi_v_x = 0.35 * np.pi * np.tanh((self.x - VALLEY_STEP_X) / 14.0)
        self.cos_hv_2d = np.cos(0.5 * self.phi_v_x)[None, :]
        self.sin_hv_2d = np.sin(0.5 * self.phi_v_x)[None, :]
        self.ZEEMAN_SPEEDUP = 45.0
        self.MU_B_MEV_T = 0.0578838

        # Interpolated 1D unit stray field at 2DEG
        iz3 = int(np.argmin(np.abs(self.z3d - Z_2DEG)))
        self.Bz_unit_1d = np.interp(self.x, self.x3d, self.B_xz_unit_raw[iz3, :, 2])
        self.Bx_unit_1d = np.interp(self.x, self.x3d, self.B_xz_unit_raw[iz3, :, 0])

        # Noise + dynamic state
        self.noise_p1 = PinkNoise1f()
        self.noise_p2 = PinkNoise1f()
        self.params = {
            "P1": self.default_v["P1"],
            "BM": self.default_v["BM"],
            "P2": self.default_v["P2"],
            "P_SET": self.default_v["P_SET"],
            "E_F": -8.0,
            "B0": 0.35,
            "Ev": 3.20,
            "V_mw": 0.14,
            "f_mw": 0.55,
            "noise": 0.015,
            "B_nuc": 0.015,
            "edsr_on": False,
            "screening_on": True,
            "noise_on": True,
        }
        self.t = 0.0
        self.pulse_timer = 0.0
        self.M_mag = 0.85
        self.delta_B_nuc = 0.0
        self.history_len = 120
        self.t_hist = deque([0.0] * self.history_len, maxlen=self.history_len)
        self.pup_hist = deque([0.0] * self.history_len, maxlen=self.history_len)
        self.pv_hist = deque([0.0] * self.history_len, maxlen=self.history_len)
        self.iset_hist = deque(
            [float(set_current_from_charge(self.params["P_SET"], 1.0, 0.0, add_noise=False))] * self.history_len,
            maxlen=self.history_len,
        )
        Bz0, Bx0 = self._mag_field(self.params["B0"], self.M_mag, False)
        self.psi = self._make_initial_spinor(Bz0, Bx0)

    def _mag_field(self, B0_ext, M_mag, use_nuc):
        Bz = B0_ext + M_mag * self.Bz_unit_1d
        if use_nuc:
            Bz = Bz + self.delta_B_nuc
        Bx = M_mag * self.Bx_unit_1d
        return Bz, Bx

    def _local_spin_angle(self, Bz_1d, Bx_1d):
        return np.arctan2(self.g_x * Bx_1d, (self.g_x - 0.015) * Bz_1d)[None, :]

    def _make_initial_spinor(self, Bz_1d, Bx_1d):
        x0, z0 = self.dot1_x0, abs(Z_2DEG)
        env = np.exp(-0.25 * ((self.X - x0) / 12.0) ** 2 - 0.25 * ((self.Z - z0) / 4.8) ** 2).astype(np.complex128)
        env /= np.sqrt(np.sum(np.abs(env) ** 2) * self.dx * self.dz)
        theta = self._local_spin_angle(Bz_1d, Bx_1d)
        cs_up, cs_dn = -np.sin(0.5 * theta), np.cos(0.5 * theta)
        cv_up, cv_dn = -self.sin_hv_2d, self.cos_hv_2d
        psi = np.empty((4, self.nz, self.nx), dtype=np.complex128)
        psi[0] = env * (cs_up * cv_up)
        psi[1] = env * (cs_dn * cv_up)
        psi[2] = env * (cs_up * cv_dn)
        psi[3] = env * (cs_dn * cv_dn)
        return psi

    def _observables(self, Bz_1d, Bx_1d):
        prob = np.sum(np.abs(self.psi) ** 2, axis=0)
        p1 = float(np.sum(prob[self.mask_dot1]) * self.dx * self.dz)
        p2 = float(np.sum(prob[self.mask_dot2]) * self.dx * self.dz)

        vu_up = self.cos_hv_2d * self.psi[0] + self.sin_hv_2d * self.psi[2]
        vu_dn = self.cos_hv_2d * self.psi[1] + self.sin_hv_2d * self.psi[3]
        p_vu = float(np.sum(np.abs(vu_up) ** 2 + np.abs(vu_dn) ** 2) * self.dx * self.dz)

        theta = self._local_spin_angle(Bz_1d, Bx_1d)
        cth, sth = np.cos(0.5 * theta), np.sin(0.5 * theta)
        su_vp = cth * self.psi[0] + sth * self.psi[1]
        sd_vp = -sth * self.psi[0] + cth * self.psi[1]
        su_vm = cth * self.psi[2] + sth * self.psi[3]
        sd_vm = -sth * self.psi[2] + cth * self.psi[3]
        p_up = float(np.sum(np.abs(su_vp) ** 2 + np.abs(su_vm) ** 2) * self.dx * self.dz)
        p_dn = float(np.sum(np.abs(sd_vp) ** 2 + np.abs(sd_vm) ** 2) * self.dx * self.dz)
        coh = np.sum(np.conj(su_vp) * sd_vp + np.conj(su_vm) * sd_vm) * self.dx * self.dz
        return prob, p1, p2, p_up, p_vu, float(2.0 * np.real(coh)), float(-2.0 * np.imag(coh)), p_up - p_dn

    def _compute_3d_xy_slice(self, v_now, E_F, screening_on):
        phi_xy = sum(v_now[n] * self.unit_phi_xy[n] for n in self.gate_names)
        U_bare = -1000.0 * phi_xy
        if screening_on:
            U_xy, n_rel = apply_tf_screening(U_bare, E_F=E_F, sigma=(1.2, 1.8))
        else:
            U_xy = U_bare
            arg = np.clip((E_F - U_xy) / 1.2, -40.0, 40.0)
            n_rel = np.log1p(np.exp(arg)) * 1.2 / 10.0
        return U_xy, n_rel

    def _snapshot(self, v_now, U_xz, prob_xz, Bz_1d, Bx_1d, p1, p2, p_up, p_vu, sx, sy, sz, i_set):
        E_F = self.params["E_F"]
        U_xy, n_xy = self._compute_3d_xy_slice(v_now, E_F, self.params["screening_on"])

        # Project marginal probability density |psi(x, t)|^2 across y using the local well envelope
        prob_x = np.sum(prob_xz, axis=0) * self.dz  # shape (nx,)
        prob_x_disp = np.interp(self.x_disp, self.x, prob_x)
        env_y = np.exp(-0.5 * (self.y_disp / 34.0) ** 2)[:, None]
        prob_xy = env_y * prob_x_disp[None, :]
        pmax = float(np.max(prob_xy))
        prob_xy_norm = prob_xy / max(pmax, 1e-12)

        return {
            "t": round(self.t, 3),
            "M": round(self.M_mag, 3),
            "pulse": self.pulse_timer > 0.0,
            "p1": round(p1, 3),
            "p2": round(p2, 3),
            "p_up": round(p_up, 4),
            "p_vu": round(p_vu, 4),
            "S": [round(sx, 3), round(sy, 3), round(sz, 3)],
            "i_set": round(i_set, 3),
            "E_F": round(E_F, 2),
            "v": {k: round(float(val), 3) for k, val in v_now.items()},
            "U_xy": _r2(U_xy, 1),
            "n_xy": _r2(n_xy, 3),
            "prob_xy": _r2(prob_xy_norm, 3),
            "U_xz": _r2(U_xz[self.sz2, self.sx2], 1),
            "prob_xz": _r2(prob_xz[self.sz2, self.sx2] / max(float(np.max(prob_xz)), 1e-12), 3),
            "Bz": _r2(Bz_1d[self.sx2], 4),
            "Bx": _r2(Bx_1d[self.sx2], 4),
            "t_hist": _r2(list(self.t_hist), 3),
            "pup_hist": _r2(list(self.pup_hist), 4),
            "pv_hist": _r2(list(self.pv_hist), 4),
            "iset_hist": _r2(list(self.iset_hist), 3),
        }

    def get_init_payload(self):
        with self.lock:
            v = dict(self.default_v)
            for k in ("P1", "BM", "P2", "P_SET"):
                v[k] = self.params[k]
            phi_xz = sum(v[n] * self.unit_phi_xz[n] for n in self.gate_names)
            U_xz, _ = apply_tf_screening(-1000.0 * phi_xz, E_F=self.params["E_F"])
            Bz_1d, Bx_1d = self._mag_field(self.params["B0"], self.M_mag, self.params["noise_on"])
            prob, p1, p2, p_up, p_vu, sx, sy, sz = self._observables(Bz_1d, Bx_1d)
            i_set = float(set_current_from_charge(v["P_SET"], p1, p2, add_noise=False))
            snap = self._snapshot(v, U_xz, prob, Bz_1d, Bx_1d, p1, p2, p_up, p_vu, sx, sy, sz, i_set)

            # Downsampled B cones for 3D toggle layer
            cy, cx = slice(2, -2, 6), slice(4, -4, 8)
            Yg, Xg = np.meshgrid(self.y_disp[cy], self.x_disp[cx], indexing="ij")
            b_cones = {
                "x": _r2(Xg.ravel(), 1),
                "y": _r2(Yg.ravel(), 1),
                "z": [float(Z_2DEG + 22.0)] * Xg.size,
                "u": _r2(self.B_xy_disp[cy, cx, 0].ravel(), 4),
                "v": _r2(self.B_xy_disp[cy, cx, 1].ravel(), 4),
                "w": _r2((0.35 + self.B_xy_disp[cy, cx, 2]).ravel(), 4),
            }

            return {
                "params": self.params,
                "x_disp": _r2(self.x_disp, 2),
                "y_disp": _r2(self.y_disp, 2),
                "x_2d": _r2(self.x[self.sx2], 2),
                "z_2d": _r2(self.z_cad[self.sz2], 2),  # Z-up coordinates for both 2D & 3D
                "z_2deg": float(Z_2DEG),
                "bounds": {"x": [X_MIN, X_MAX], "y": [Y_MIN, Y_MAX], "z": [Z_MIN, 92.0]},
                "gates": [
                    {"name": n, "xc": xc, "w": w, "y_len": GATE_Y_LEN, "h": GATE_HEIGHT}
                    for n, xc, w, _ in GATE_SPECS
                ],
                "micromagnets": [
                    {"name": n, "cx": cx, "cy": cy, "cz": cz, "lx": lx, "ly": ly, "lz": lz}
                    for n, cx, cy, cz, lx, ly, lz in MICROMAGNET_SPECS
                ],
                "b_cones": b_cones,
                "snapshot": snap,
                "elzerman": simulate_elzerman_shot(self.params["P_SET"], p_up),
            }

    def step(self, updates=None):
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = bool(val) if k in ("edsr_on", "screening_on", "noise_on") else float(val)

            B0_ext = self.params["B0"]
            if B0_ext > 0.18:
                self.M_mag = min(1.0, self.M_mag + 0.08)
            elif B0_ext < -0.18:
                self.M_mag = max(-1.0, self.M_mag - 0.08)

            Bz_1d, Bx_1d = self._mag_field(B0_ext, self.M_mag, self.params["noise_on"])
            hz_u = (0.5 * self.g_x * self.MU_B_MEV_T * Bz_1d * self.ZEEMAN_SPEEDUP)[None, :]
            hz_l = (0.5 * (self.g_x - 0.015) * self.MU_B_MEV_T * Bz_1d * self.ZEEMAN_SPEEDUP)[None, :]
            hx = (0.5 * self.g_x * self.MU_B_MEV_T * Bx_1d * self.ZEEMAN_SPEEDUP)[None, :]

            Ev = self.params["Ev"]
            hv_z = (0.5 * Ev * np.cos(self.phi_v_x))[None, :]
            hv_x = (0.5 * Ev * np.sin(self.phi_v_x))[None, :]

            psi = self.psi
            U_disp = None
            v = None
            for _ in range(self.steps_per_frame):
                v = dict(self.default_v)
                for k in ("P1", "BM", "P2", "P_SET"):
                    v[k] = self.params[k]
                if self.params["noise_on"]:
                    n_amp = self.params["noise"]
                    v["P1"] += n_amp * self.noise_p1.step()
                    v["P2"] += n_amp * self.noise_p2.step()
                if self.params["edsr_on"]:
                    v["P1"] += self.params["V_mw"] * np.sin(2.0 * np.pi * self.params["f_mw"] * self.t)
                if self.pulse_timer > 0.0:
                    v["P1"] -= 0.16
                    v["P2"] += 0.16
                    v["BM"] += 0.18

                phi_now = sum(v[n] * self.unit_phi_xz[n] for n in self.gate_names)
                U_bare = -1000.0 * phi_now
                if self.params["screening_on"]:
                    U_disp, _ = apply_tf_screening(U_bare, E_F=self.params["E_F"])
                else:
                    U_disp = U_bare

                phase_half = np.exp(-1j * (U_disp + self.U_static_bg) * (0.5 * self.dt) / self.hbar)
                for c in range(4):
                    psi[c] *= phase_half
                psi[0], psi[1] = apply_pauli_rotation_2x2(psi[0], psi[1], hx, hz_u, 0.5 * self.dt, self.hbar)
                psi[2], psi[3] = apply_pauli_rotation_2x2(psi[2], psi[3], hx, hz_l, 0.5 * self.dt, self.hbar)
                psi[0], psi[2] = apply_pauli_rotation_2x2(psi[0], psi[2], hv_x, hv_z, 0.5 * self.dt, self.hbar)
                psi[1], psi[3] = apply_pauli_rotation_2x2(psi[1], psi[3], hv_x, hv_z, 0.5 * self.dt, self.hbar)

                for c in range(4):
                    psi[c] = np.fft.ifft2(np.fft.fft2(psi[c]) * self.exp_T)

                psi[0], psi[2] = apply_pauli_rotation_2x2(psi[0], psi[2], hv_x, hv_z, 0.5 * self.dt, self.hbar)
                psi[1], psi[3] = apply_pauli_rotation_2x2(psi[1], psi[3], hv_x, hv_z, 0.5 * self.dt, self.hbar)
                psi[0], psi[1] = apply_pauli_rotation_2x2(psi[0], psi[1], hx, hz_u, 0.5 * self.dt, self.hbar)
                psi[2], psi[3] = apply_pauli_rotation_2x2(psi[2], psi[3], hx, hz_l, 0.5 * self.dt, self.hbar)
                for c in range(4):
                    psi[c] *= phase_half

                self.t += self.dt
                if self.pulse_timer > 0.0:
                    self.pulse_timer = max(0.0, self.pulse_timer - self.dt)

            self.psi = psi
            prob, p1, p2, p_up, p_vu, sx, sy, sz = self._observables(Bz_1d, Bx_1d)
            i_set = float(set_current_from_charge(v["P_SET"], p1, p2, add_noise=self.params["noise_on"]))
            self.t_hist.append(self.t)
            self.pup_hist.append(p_up)
            self.pv_hist.append(p_vu)
            self.iset_hist.append(i_set)
            return self._snapshot(v, U_disp, prob, Bz_1d, Bx_1d, p1, p2, p_up, p_vu, sx, sy, sz, i_set)

    def trigger_pulse(self):
        with self.lock:
            self.pulse_timer = 0.55
            return {"ok": True, "pulse_timer": self.pulse_timer}

    def run_elzerman(self):
        with self.lock:
            Bz_1d, Bx_1d = self._mag_field(self.params["B0"], self.M_mag, self.params["noise_on"])
            _, _, _, p_up, *_ = self._observables(Bz_1d, Bx_1d)
            return simulate_elzerman_shot(self.params["P_SET"], p_up)

    def reset(self):
        with self.lock:
            self.delta_B_nuc = float(np.random.normal(0.0, self.params["B_nuc"]))
            Bz_1d, Bx_1d = self._mag_field(self.params["B0"], self.M_mag, self.params["noise_on"])
            self.psi = self._make_initial_spinor(Bz_1d, Bx_1d)
            self.t = 0.0
            self.pulse_timer = 0.0
            self.t_hist = deque([0.0] * self.history_len, maxlen=self.history_len)
            self.pup_hist = deque([0.0] * self.history_len, maxlen=self.history_len)
            self.pv_hist = deque([0.0] * self.history_len, maxlen=self.history_len)
            i0 = float(set_current_from_charge(self.params["P_SET"], 1.0, 0.0, add_noise=False))
            self.iset_hist = deque([i0] * self.history_len, maxlen=self.history_len)
            v = dict(self.default_v)
            for k in ("P1", "BM", "P2", "P_SET"):
                v[k] = self.params[k]
            phi_xz = sum(v[n] * self.unit_phi_xz[n] for n in self.gate_names)
            U_xz, _ = apply_tf_screening(-1000.0 * phi_xz, E_F=self.params["E_F"])
            prob, p1, p2, p_up, p_vu, sx, sy, sz = self._observables(Bz_1d, Bx_1d)
            return self._snapshot(v, U_xz, prob, Bz_1d, Bx_1d, p1, p2, p_up, p_vu, sx, sy, sz, i0)

    def run_qutip(self, V_mw_mV=15.0):
        import qutip as qt
        from lindblad_3d import extract_3d_qubit_params, build_4level_rwa_system

        with self.lock:
            b0 = self.params["B0"]
            mm = self.M_mag
            ev = self.params["Ev"]
        p = extract_3d_qubit_params(
            npz_path=self.npz_path, B0_ext=b0, M_mag=mm, E_v_meV=ev
        )
        t_ns = np.linspace(0.0, 1500.0, 160)
        H, psi0, c_ops, e_ops, f_rabi_MHz = build_4level_rwa_system(
            p, V_mw_amp=V_mw_mV * 1e-3, detuning_MHz=0.0, T1_us=100.0, T2_star_us=2.0, T1_v_ns=50.0
        )
        res = qt.mesolve(H, psi0, t_ns, c_ops=c_ops, e_ops=e_ops)
        return {
            "t_ns": _r2(t_ns, 1),
            "p_up": _r2(res.expect[0], 4),
            "p_vu": _r2(res.expect[1], 5),
            "f_rabi_MHz": round(f_rabi_MHz, 2),
            "pi_time_ns": round(500.0 / max(f_rabi_MHz, 1e-9), 1),
            "f_L1_GHz": round(p["dot1"]["f_larmor_lo_GHz"], 3),
            "f_L2_GHz": round(p["dot2"]["f_larmor_lo_GHz"], 3),
            "dBz_mT": round(p["delta_Bz_mT"], 1),
            "dBx_dx": round(p["dot1"]["dBx_dx_mT_nm"], 2),
        }


# =============================================================================
# 3. HTTP SERVER
# =============================================================================
def make_handler(engine: UnifiedSpinQubitEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep terminal clean

        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                html = (WEB_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif path == "/plotly.min.js":
                data = PLOTLY_JS_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/init":
                self._send_json(engine.get_init_payload())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._read_json()
                if path == "/api/step":
                    self._send_json(engine.step(body))
                elif path == "/api/pulse":
                    self._send_json(engine.trigger_pulse())
                elif path == "/api/elzerman":
                    self._send_json(engine.run_elzerman())
                elif path == "/api/reset":
                    self._send_json(engine.reset())
                elif path == "/api/qutip":
                    self._send_json(engine.run_qutip(float(body.get("V_mw_mV", 15.0))))
                else:
                    self.send_response(404)
                    self.end_headers()
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Unified 2D + 3D Spin Qubit Web Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    engine = UnifiedSpinQubitEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Spin Qubit 2D+3D Web Studio running at {url}  (Ctrl+C to stop)")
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
