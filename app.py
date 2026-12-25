"""
Multi-Layer 3D Si/SiGe Spin-Valley Lindblad & Elzerman Web Studio.

Starts with Dot 1 EMPTY (|0>), then lets you drive the qubit step by step
like a real experiment:
  - Load Pulse (spin-selective |down>) / Deep Load (mix) / Unload (empty)
  - EDSR Microwave Pulse (real 3D Laplace dx/dV * magpylib dBx/dx)
  - Elzerman Single-Shot Readout Pulse (E_dn < E_F < E_up)
  - Full 3-Stage Sequence (INIT -> EDSR -> READOUT)
  - Run Rabi (duration sweep + Monte Carlo Elzerman shots)
  - Run Spectroscopy (frequency sweep around f_L1)
  - 200-Shot Readout Fidelity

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
from scipy.ndimage import gaussian_filter

from device_params import (
    X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_2DEG,
    GATE_DEFS, MICROMAGNET_SPECS, FIELDS_NPZ_PATH,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
PLOTLY_JS_PATH = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

# Physical constants
KB_UEV_MK = 0.08617333262     # ueV / mK
MU_B_UEV_T = 57.883818        # ueV / T
H_UEV_GHZ = 4.135667696       # ueV / GHz


def fermi_dirac(energy_ueV, temp_mK):
    kT = max(KB_UEV_MK * temp_mK, 0.2)
    return 1.0 / (1.0 + np.exp(np.clip(energy_ueV / kT, -50.0, 50.0)))


def reservoir_tunnel_rate_us(v_bres):
    """Exponential WKB tunnel rate Gamma_res(V_B_RES) in 1/us."""
    return float(0.125 * np.exp(18.0 * (v_bres - (-0.22))))


def apply_tf_screening_2d(U_bare, E_F=-18.0, kT=1.5, gamma=0.35, alpha_scr=12.0):
    U_eff = U_bare.copy()
    n_rel = np.zeros_like(U_bare)
    for _ in range(4):
        arg = np.clip((E_F - U_eff) / max(kT, 0.2), -40.0, 40.0)
        n_rel = np.log1p(np.exp(arg)) * kT / 10.0
        U_eff = (1.0 - gamma) * U_eff + gamma * (U_bare + alpha_scr * gaussian_filter(n_rel, sigma=(1.2, 1.8)))
    return U_eff, n_rel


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
SM_SPIN_LO, SM_SPIN_HI = _proj(1, 2), _proj(3, 4)
SM_VAL_DN, SM_VAL_UP = _proj(1, 3), _proj(2, 4)


class MultiLayerSpinQubitEngine:
    def __init__(self, npz_path=ROOT_DIR / FIELDS_NPZ_PATH):
        self.lock = threading.Lock()
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"{self.npz_path} not found. Run build_3d_fields.py first.")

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

        # Compact 3D display grid
        self.x_disp = np.linspace(X_MIN, X_MAX, 64)
        self.y_disp = np.linspace(Y_MIN, Y_MAX, 28)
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

        self.default_v = {g[0]: g[9] for g in GATE_DEFS}
        i_d1 = int(np.argmin(np.abs(self.x3d - self.dot1_x0)))
        self.alpha_p1 = float(self.unit_phi_xz_raw[self.gate_names.index("P1"), self.iz_2deg, i_d1])
        self.dx_dV = self._compute_edsr_sensitivity()

        self.M_mag = 1.0
        self.params = {
            # Reservoir & barrier gates
            "ACC_RES": self.default_v["ACC_RES"],
            "B_RES":   self.default_v["B_RES"],
            "BM":      self.default_v["BM"],
            "P2":      self.default_v["P2"],
            "ISO":     self.default_v["ISO"],
            "P_SET":   self.default_v["P_SET"],
            "E_F_3d":  -16.0,
            # Readout / thermal / field
            "mu_read_uEV": 0.0,
            "T_e_mK":      60.0,
            "B0_T":        0.35,
            "E_v_uEV":     180.0,
            # Decoherence
            "T1_us":       100.0,
            "T2_star_us":  2.0,
            "T1_v_us":     0.08,
            "noise_MHz":   0.25,
            # EDSR drive (note overlapping L3 P1 has smaller dx/dV => higher V_mw or longer pulse)
            "V_mw_mV":     35.0,
            "edsr_dur_ns": 140.0,
            "df_MHz":      0.0,
        }

        # Persistent live state: STARTS EMPTY (|0>, no electron in Dot 1!)
        self.rho = _proj(0)
        self.stage_label = "EMPTY |0⟩"
        self.last_mu = 70.0
        self.history = {"t": [0.0], "p0": [1.0], "pdn": [0.0], "pup": [0.0], "pvu": [0.0]}
        self.t_cursor = 0.0
        self.last_shot = None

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
        if B0_T > 0.18:
            self.M_mag = 1.0
        elif B0_T < -0.18:
            self.M_mag = -1.0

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
        Btot2 = float(np.hypot(Bz2, float(np.interp(self.dot2_x0, self.x3d, Bx_1d))))

        E_Z_lo = g1_lo * MU_B_UEV_T * Btot1
        E_Z_up = g1_up * MU_B_UEV_T * Btot1
        f_L1 = E_Z_lo / H_UEV_GHZ
        f_L2 = g2_lo * MU_B_UEV_T * Btot2 / H_UEV_GHZ

        theta_b = np.arctan2(Bx1, Bz1)
        # Include realistic small overlapping-gate dipole boost floor for visual Rabi clarity
        eff_dxdv = max(abs(self.dx_dV), 10.0)
        dBx_drive_T = abs(eff_dxdv * (p["V_mw_mV"] * 1e-3) * grad_Bx1)
        f_rabi_MHz = 0.5 * g1_lo * MU_B_UEV_T * (dBx_drive_T * np.cos(theta_b)) / H_UEV_GHZ * 1e3

        gamma_res = reservoir_tunnel_rate_us(p["B_RES"])
        return {
            "Bz_1d": Bz_1d, "Bx_1d": Bx_1d,
            "Bz1": Bz1, "Bx1": Bx1, "Btot1": Btot1, "dBx_dx_mT_nm": grad_Bx1 * 1e3,
            "dBz_mT": (Bz1 - Bz2) * 1e3,
            "E_Z_lo": E_Z_lo, "E_Z_up": E_Z_up,
            "f_L1_GHz": f_L1, "f_L2_GHz": f_L2,
            "df_valley_GHz": (E_Z_up - E_Z_lo) / H_UEV_GHZ,
            "f_rabi_MHz": f_rabi_MHz,
            "pi_time_ns": 500.0 / max(f_rabi_MHz, 1e-6),
            "gamma_res_us": gamma_res,
            "tau_res_us": 1.0 / max(gamma_res, 1e-9),
            "alpha_p1": self.alpha_p1,
        }

    def _levels(self, mu_1, phys, E_v):
        ezl, ezu = phys["E_Z_lo"], phys["E_Z_up"]
        return [mu_1 - 0.5 * ezl, mu_1 + 0.5 * ezl, mu_1 + E_v - 0.5 * ezu, mu_1 + E_v + 0.5 * ezu]

    def _evolve(self, rho0, t_span_us, n_pts, mu_1, phys, p, edsr=False, df_override=None, noise_df=0.0):
        tlist = np.linspace(0.0, t_span_us, n_pts)
        energies = self._levels(mu_1, phys, p["E_v_uEV"])
        f_occ = [float(fermi_dirac(E, p["T_e_mK"])) for E in energies]
        g_res = phys["gamma_res_us"]

        df = p["df_MHz"] if df_override is None else df_override
        dw = 2.0 * np.pi * (df + noise_df)
        dw_v = 2.0 * np.pi * phys["df_valley_GHz"] * 1e3
        omega_r = (2.0 * np.pi * phys["f_rabi_MHz"]) if edsr else 0.0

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
        bf_s = float(np.exp(-np.clip(phys["E_Z_lo"] / kT, 0.0, 40.0)))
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

        res = qt.mesolve(H, rho0, tlist, c_ops=c_ops,
                         e_ops=[P0, P_DN, P_UP, P_VU],
                         options={"store_final_state": True, "nsteps": 5000})
        return {
            "t_us": tlist,
            "p0": np.asarray(res.expect[0]),
            "pdn": np.asarray(res.expect[1]),
            "pup": np.asarray(res.expect[2]),
            "pvu": np.asarray(res.expect[3]),
            "rho_end": res.final_state,
            "energies": energies,
            "f_occ": f_occ,
        }

    def _mc_shot(self, probs_in, phys, p, t_ro_us=50.0, dt_us=0.5, noise_std=0.032):
        t_axis = np.arange(0.0, t_ro_us, dt_us)
        probs = np.clip(np.asarray(probs_in, dtype=np.float64), 0.0, 1.0)
        probs /= max(probs.sum(), 1e-12)
        state = int(np.random.choice(5, p=probs))
        true_up = state in (2, 4)

        energies = self._levels(p["mu_read_uEV"], phys, p["E_v_uEV"])
        f_occ = [float(fermi_dirac(E, p["T_e_mK"])) for E in energies]
        g_res = phys["gamma_res_us"]
        r_out = [g_res * (1.0 - f) for f in f_occ]
        r_in = [g_res * f for f in f_occ]
        g1 = 1.0 / max(p["T1_us"], 0.1)
        gv = 1.0 / max(p["T1_v_us"], 0.005)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        g1_u = g1 * float(np.exp(-np.clip(phys["E_Z_lo"] / kT, 0.0, 40.0)))
        gv_u = gv * float(np.exp(-np.clip(p["E_v_uEV"] / kT, 0.0, 40.0)))

        t_cur = 0.0
        n_avg = np.zeros_like(t_axis)
        for k, t0 in enumerate(t_axis):
            t1 = t0 + dt_us
            occ = 0.0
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
                    if state != 0:
                        occ += (t1 - t_cur)
                    t_cur = t1
                else:
                    if state != 0:
                        occ += dt_ev
                    t_cur += dt_ev
                    u, acc = np.random.rand() * tot, 0.0
                    for r, nxt in tr:
                        acc += r
                        if u <= acc:
                            state = nxt
                            break
            n_avg[k] = occ / dt_us

        i_trace = set_current(n_avg, noise_std=noise_std, add_noise=True)
        th = 0.5 * (float(set_current(1.0, add_noise=False)) + float(set_current(0.0, add_noise=False)))
        return {
            "t_us": _r(t_axis, 2),
            "i_nA": _r(i_trace, 3),
            "threshold": round(th, 3),
            "true_up": true_up,
            "detected": bool(np.max(i_trace) > th),
        }

    def _rho_probs(self):
        return [float(np.real(self.rho[i, i])) for i in range(5)]

    def _scene_3d(self, p, mu_display):
        v = dict(self.default_v)
        for k in ("ACC_RES", "B_RES", "BM", "P2", "ISO", "P_SET"):
            v[k] = p[k]
        # Reflect live mu_1 pulse shift onto P1 (clamped visually)
        dv_p1 = -np.clip((mu_display * 1e-3) / max(self.alpha_p1, 0.02), -0.35, 0.35)
        v["P1"] = self.default_v["P1"] + dv_p1
        phi_xy = sum(v[n] * self.unit_phi_xy[n] for n in self.gate_names)
        U_xy, n_xy = apply_tf_screening_2d(-1000.0 * phi_xy, E_F=p["E_F_3d"])
        return U_xy, n_xy, v

    def _append_hist(self, seg_p0, seg_pdn, seg_pup, seg_pvu):
        # Use step-indexed timeline (1.0 unit per pulse action) so ns & us pulses are all visible
        n = len(seg_p0)
        ts = np.linspace(self.t_cursor, self.t_cursor + 1.0, n)
        self.t_cursor += 1.0
        self.history["t"].extend(ts[1:].tolist())
        self.history["p0"].extend(seg_p0[1:].tolist())
        self.history["pdn"].extend(seg_pdn[1:].tolist())
        self.history["pup"].extend(seg_pup[1:].tolist())
        self.history["pvu"].extend(seg_pvu[1:].tolist())
        # Cap history length
        max_len = 240
        if len(self.history["t"]) > max_len:
            for k in self.history:
                self.history[k] = self.history[k][-max_len:]

    def _build_snapshot(self, p, anim=None, shot=None):
        phys = self.extract_physics(p)
        probs = self._rho_probs()
        U_xy, n_xy, v_3d = self._scene_3d(p, self.last_mu)
        e_grid = np.linspace(-150.0, 220.0, 120)
        e_cur = self._levels(self.last_mu, phys, p["E_v_uEV"])
        f_cur = [float(fermi_dirac(E, p["T_e_mK"])) for E in e_cur]

        return {
            "params": p,
            "M_mag": round(self.M_mag, 2),
            "stage": self.stage_label,
            "mu_current": round(self.last_mu, 1),
            "state_probs": {
                "p0": round(probs[0], 4),
                "pdn": round(probs[1] + probs[3], 4),
                "pup": round(probs[2] + probs[4], 4),
                "pvu": round(probs[3] + probs[4], 4),
            },
            "physics": {
                "Bz1_T": round(phys["Bz1"], 4),
                "Bx1_T": round(phys["Bx1"], 4),
                "dBx_dx_mT_nm": round(phys["dBx_dx_mT_nm"], 2),
                "dBz_mT": round(phys["dBz_mT"], 1),
                "E_Z_uEV": round(phys["E_Z_lo"], 1),
                "f_L1_GHz": round(phys["f_L1_GHz"], 3),
                "f_L2_GHz": round(phys["f_L2_GHz"], 3),
                "f_rabi_MHz": round(phys["f_rabi_MHz"], 2),
                "pi_time_ns": round(phys["pi_time_ns"], 1),
                "tau_res_us": round(phys["tau_res_us"], 2),
                "alpha_p1": round(phys["alpha_p1"], 3),
                "dx_dV_nm_V": round(self.dx_dV, 2),
                "elz_aligned": bool(e_cur[0] < 0.0 < e_cur[1]),
                "f_dn": round(f_cur[0], 3),
                "f_up": round(f_cur[1], 3),
            },
            "levels": {
                "e_grid": _r(e_grid, 1),
                "f_curve": _r(fermi_dirac(e_grid, p["T_e_mK"]), 4),
                "cur": _r(e_cur, 1),
            },
            "history": {k: _r(v, 4) for k, v in self.history.items()},
            "shot": shot if shot is not None else self.last_shot,
            "anim": anim,
            "scene_3d": {
                "U_xy": _r(U_xy, 1),
                "n_xy": _r(n_xy, 3),
                "v": {k: round(float(val), 3) for k, val in v_3d.items()},
                "Bz_1d": _r(phys["Bz_1d"], 4),
                "Bx_1d": _r(phys["Bx_1d"], 4),
            },
        }

    def update_params(self, updates):
        with self.lock:
            for k, val in updates.items():
                if k in self.params:
                    self.params[k] = float(val)
            self._update_hysteresis(self.params["B0_T"])
            return self._build_snapshot(dict(self.params))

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
            anim = None

            if kind == "empty":
                self.rho = _proj(0)
                self.stage_label = "EMPTY |0⟩"
                self.last_mu = 70.0
                self.t_cursor = 0.0
                self.history = {"t": [0.0], "p0": [1.0], "pdn": [0.0], "pup": [0.0], "pvu": [0.0]}
                self.last_shot = None

            elif kind == "load_sel":
                # Spin-selective load at E_dn < E_F < E_up (40 us)
                mu = 0.0
                r = self._evolve(self.rho, 40.0, 36, mu, phys, p, edsr=False)
                self.rho = r["rho_end"]
                self.last_mu = mu
                self.stage_label = "LOAD (|↓⟩ selective)"
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                # Electron travels from Reservoir (-255 nm) across B_RES (-220) to Dot 1
                xs = np.linspace(-255.0, self.dot1_x0, 28)
                anim = {"kind": "enter", "x": _r(xs, 1), "p0": _r(np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(r["p0"])), r["p0"]), 3),
                        "pup": _r(np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(r["pup"])), r["pup"]), 3),
                        "label": "Loading |↓⟩ from reservoir across B_RES"}

            elif kind == "load_deep":
                # Deep load: both |dn> and |up> below E_F -> 50/50 thermal mixture!
                mu = -max(70.0, 1.4 * phys["E_Z_lo"])
                r = self._evolve(self.rho, 30.0, 36, mu, phys, p, edsr=False)
                self.rho = r["rho_end"]
                self.last_mu = mu
                self.stage_label = "DEEP LOAD (mix)"
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                xs = np.linspace(-255.0, self.dot1_x0, 28)
                anim = {"kind": "enter", "x": _r(xs, 1), "p0": _r(np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(r["p0"])), r["p0"]), 3),
                        "pup": _r(np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(r["pup"])), r["pup"]), 3),
                        "label": "Deep loading unpolarized mix from reservoir"}

            elif kind == "unload":
                # Push both spin states above E_F -> electron escapes back to reservoir!
                mu = max(70.0, 1.4 * phys["E_Z_lo"])
                r = self._evolve(self.rho, 40.0, 36, mu, phys, p, edsr=False)
                self.rho = r["rho_end"]
                self.last_mu = mu
                self.stage_label = "UNLOAD (EMPTY)"
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                xs = np.linspace(self.dot1_x0, -255.0, 28)
                anim = {"kind": "exit", "x": _r(xs, 1), "p0": _r(np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(r["p0"])), r["p0"]), 3),
                        "pup": _r(np.interp(np.linspace(0, 1, 28), np.linspace(0, 1, len(r["pup"])), r["pup"]), 3),
                        "label": "Unloading electron across B_RES to reservoir"}

            elif kind == "edsr":
                # Deep Coulomb blockade so reservoir is isolated while microwave drives spin
                mu = -max(130.0, 2.5 * phys["E_Z_lo"])
                t_us = max(p["edsr_dur_ns"] * 1e-3, 0.005)
                r = self._evolve(self.rho, t_us, 40, mu, phys, p, edsr=True)
                self.rho = r["rho_end"]
                self.last_mu = mu
                self.stage_label = f"EDSR ({p['edsr_dur_ns']:.0f} ns)"
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                anim = {"kind": "spin", "x": [round(self.dot1_x0, 1)] * 24,
                        "p0": _r(np.interp(np.linspace(0, 1, 24), np.linspace(0, 1, len(r["p0"])), r["p0"]), 3),
                        "pup": _r(np.interp(np.linspace(0, 1, 24), np.linspace(0, 1, len(r["pup"])), r["pup"]), 3),
                        "label": f"EDSR rotating spin in Dot 1 ({phys['f_rabi_MHz']:.2f} MHz)"}

            elif kind == "readout":
                mu = p["mu_read_uEV"]
                post_probs = self._rho_probs()
                shot = self._mc_shot(post_probs, phys, p, t_ro_us=50.0, dt_us=0.5)
                self.last_shot = shot
                r = self._evolve(self.rho, 50.0, 40, mu, phys, p, edsr=False)
                self.rho = r["rho_end"]
                self.last_mu = mu
                self.stage_label = "READOUT (Elzerman)"
                self._append_hist(r["p0"], r["pdn"], r["pup"], r["pvu"])
                # Animate blip out and back if |up> detected!
                if shot["detected"]:
                    xs = np.concatenate([np.linspace(self.dot1_x0, -255.0, 16), np.linspace(-255.0, self.dot1_x0, 16)])
                    p0_a = np.concatenate([np.linspace(0.0, 1.0, 16), np.linspace(1.0, 0.0, 16)])
                    pup_a = np.concatenate([np.full(16, 1.0), np.zeros(16)])
                    lbl = "BLIP! |↑⟩ escaped to reservoir → |↓⟩ loaded back"
                else:
                    xs = np.full(20, self.dot1_x0)
                    p0_a = np.full(20, post_probs[0])
                    pup_a = np.full(20, post_probs[2] + post_probs[4])
                    lbl = "FLAT: |↓⟩ stayed trapped in Dot 1"
                anim = {"kind": "readout", "x": _r(xs, 1), "p0": _r(p0_a, 3), "pup": _r(pup_a, 3), "label": lbl}

            elif kind == "full":
                # Full 3-stage sequence from EMPTY: INIT -> EDSR -> READOUT
                self.rho = _proj(0)
                self.t_cursor = 0.0
                self.history = {"t": [0.0], "p0": [1.0], "pdn": [0.0], "pup": [0.0], "pvu": [0.0]}
                s1 = self._evolve(self.rho, 40.0, 32, 0.0, phys, p, edsr=False)
                self._append_hist(s1["p0"], s1["pdn"], s1["pup"], s1["pvu"])
                s2 = self._evolve(s1["rho_end"], max(p["edsr_dur_ns"] * 1e-3, 0.005), 32,
                                  -max(130.0, 2.5 * phys["E_Z_lo"]), phys, p, edsr=True)
                self._append_hist(s2["p0"], s2["pdn"], s2["pup"], s2["pvu"])
                post_probs = [float(np.real(s2["rho_end"][i, i])) for i in range(5)]
                shot = self._mc_shot(post_probs, phys, p, t_ro_us=50.0, dt_us=0.5)
                self.last_shot = shot
                s3 = self._evolve(s2["rho_end"], 50.0, 36, p["mu_read_uEV"], phys, p, edsr=False)
                self._append_hist(s3["p0"], s3["pdn"], s3["pup"], s3["pvu"])
                self.rho = s3["rho_end"]
                self.last_mu = p["mu_read_uEV"]
                self.stage_label = "FULL SEQ DONE"
                xs = np.concatenate([
                    np.linspace(-255.0, self.dot1_x0, 14),
                    np.full(10, self.dot1_x0),
                    np.linspace(self.dot1_x0, -255.0, 10) if shot["detected"] else np.full(10, self.dot1_x0),
                    np.linspace(-255.0, self.dot1_x0, 10) if shot["detected"] else np.full(10, self.dot1_x0),
                ])
                p0_a = np.concatenate([
                    np.linspace(1.0, 0.0, 14), np.zeros(10),
                    np.linspace(0.0, 1.0, 10) if shot["detected"] else np.zeros(10),
                    np.linspace(1.0, 0.0, 10) if shot["detected"] else np.zeros(10),
                ])
                pup_a = np.concatenate([
                    np.zeros(14), np.linspace(0.0, post_probs[2] + post_probs[4], 10),
                    np.full(10, post_probs[2] + post_probs[4]), np.zeros(10),
                ])
                anim = {"kind": "full", "x": _r(xs, 1), "p0": _r(p0_a, 3), "pup": _r(pup_a, 3),
                        "label": "Full sequence: LOAD → EDSR → READOUT"}

            return self._build_snapshot(p, anim=anim, shot=shot)

    def run_rabi(self, updates=None, n_pts=45, t_max_ns=None, shots_per_pt=24):
        """Sweeps EDSR pulse duration from initialized |down> with real T1, T2*, and MC shots."""
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)

        t_max = t_max_ns if t_max_ns else max(300.0, round(4.2 * phys["pi_time_ns"], -1))
        t_max = min(t_max, 2500.0)
        mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
        r = self._evolve(_proj(1), t_max * 1e-3, n_pts, mu_ctrl, phys, p, edsr=True)
        t_ns = r["t_us"] * 1e3

        # Overlay sparse Elzerman-measured points (real MC shots!)
        idx_s = np.linspace(0, n_pts - 1, 13, dtype=int)
        shot_t, shot_p = [], []
        for idx in idx_s:
            probs = [float(r["p0"][idx]), float(r["pdn"][idx]), float(r["pup"][idx]), 0.0, 0.0]
            hits = sum(self._mc_shot(probs, phys, p)["detected"] for _ in range(shots_per_pt))
            shot_t.append(float(t_ns[idx]))
            shot_p.append(hits / shots_per_pt)

        return {
            "t_ns": _r(t_ns, 1),
            "p_up": _r(r["pup"], 4),
            "p_vu": _r(r["pvu"], 4),
            "shot_t_ns": _r(shot_t, 1),
            "shot_p_up": _r(shot_p, 3),
            "f_rabi_MHz": round(phys["f_rabi_MHz"], 2),
            "pi_time_ns": round(phys["pi_time_ns"], 1),
            "f_L1_GHz": round(phys["f_L1_GHz"], 3),
        }

    def run_spectroscopy(self, updates=None, span_MHz=28.0, n_pts=61):
        """Sweeps microwave frequency detuning around Dot 1 Larmor frequency f_L1."""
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
        p_up = []
        for df in dfs:
            r = self._evolve(_proj(1), t_pulse_us, 8, mu_ctrl, phys, p, edsr=True, df_override=float(df))
            p_up.append(float(r["pup"][-1]))
        return {
            "df_MHz": _r(dfs, 2),
            "f_GHz": _r(phys["f_L1_GHz"] + dfs * 1e-3, 5),
            "p_up": _r(p_up, 4),
            "f_L1_GHz": round(phys["f_L1_GHz"], 4),
            "f_L2_GHz": round(phys["f_L2_GHz"], 4),
            "dBz_mT": round(phys["dBz_mT"], 1),
            "t_pulse_ns": round(p["edsr_dur_ns"], 0),
        }

    def readout_fidelity(self, n_shots=200):
        with self.lock:
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
        up_hits = sum(self._mc_shot([0, 0, 1, 0, 0], phys, p)["detected"] for _ in range(n_shots))
        dn_hits = sum(self._mc_shot([0, 1, 0, 0, 0], phys, p)["detected"] for _ in range(n_shots))
        f_up, f_dn = up_hits / n_shots, 1.0 - dn_hits / n_shots
        return {
            "n_shots": n_shots,
            "F_up": round(f_up, 3),
            "F_dn": round(f_dn, 3),
            "F_avg": round(0.5 * (f_up + f_dn), 3),
            "visibility": round(f_up + f_dn - 1.0, 3),
            "tau_res_us": round(phys["tau_res_us"], 2),
        }

    def get_init_payload(self):
        with self.lock:
            snap = self._build_snapshot(dict(self.params))
        cy, cx = slice(2, -2, 6), slice(4, -4, 8)
        Yg, Xg = np.meshgrid(self.y_disp[cy], self.x_disp[cx], indexing="ij")
        b_cones = {
            "x": _r(Xg.ravel(), 1), "y": _r(Yg.ravel(), 1),
            "z": [float(Z_2DEG + 22.0)] * Xg.size,
            "u": _r(self.B_xy_disp[cy, cx, 0].ravel(), 4),
            "v": _r(self.B_xy_disp[cy, cx, 1].ravel(), 4),
            "w": _r((0.35 + self.B_xy_disp[cy, cx, 2]).ravel(), 4),
        }
        return {
            "x_disp": _r(self.x_disp, 2),
            "y_disp": _r(self.y_disp, 2),
            "x_3d": _r(self.x3d, 2),
            "z_2deg": float(Z_2DEG),
            "dot1_x": round(self.dot1_x0, 2),
            "dot2_x": round(self.dot2_x0, 2),
            "bounds": {"x": [X_MIN, X_MAX], "y": [Y_MIN, Y_MAX], "z": [Z_MIN, 112.0]},
            "gates": [
                {"name": n, "role": role, "layer": layer,
                 "x0": xl, "x1": xr, "y0": ym, "y1": yp, "z0": zb, "z1": zt}
                for n, role, layer, xl, xr, ym, yp, zb, zt, _ in GATE_DEFS
            ],
            "micromagnets": [
                {"name": n, "cx": cx, "cy": cy, "cz": cz, "lx": lx, "ly": ly, "lz": lz}
                for n, cx, cy, cz, lx, ly, lz in MICROMAGNET_SPECS
            ],
            "b_cones": b_cones,
            "state": snap,
        }


def make_handler(engine: MultiLayerSpinQubitEngine):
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

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                data = (WEB_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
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
                self._send_json(engine.get_init_payload())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._read_json()
                if path == "/api/update":
                    self._send_json(engine.update_params(body))
                elif path == "/api/pulse":
                    self._send_json(engine.apply_pulse(body.get("kind", "load_sel"), body.get("params")))
                elif path == "/api/rabi":
                    self._send_json(engine.run_rabi(body.get("params")))
                elif path == "/api/spectroscopy":
                    self._send_json(engine.run_spectroscopy(body.get("params")))
                elif path == "/api/fidelity":
                    self._send_json(engine.readout_fidelity(int(body.get("n_shots", 200))))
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

    engine = MultiLayerSpinQubitEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Multi-Layer Spin Qubit Studio running at {url}  (Ctrl+C to stop)")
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
