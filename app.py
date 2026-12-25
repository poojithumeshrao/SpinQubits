"""
5-Level Open-System Lindblad + Reservoir + 3-Stage Elzerman Web Studio.

Uses REAL physical units (GHz, MHz, ueV, mK, ns, us, mT) extracted directly
from the 3D Laplace electrostatics and exact 3D magpylib cobalt micromagnet
stray fields stored in dqd_fields_3d.npz.

Basis (5-level Dot 1 + 2DEG reservoir):
  |0>        : Dot 1 empty (electron in reservoir)
  |1> |d,v-> : spin down, lower valley
  |2> |u,v-> : spin up,   lower valley
  |3> |d,v+> : spin down, upper valley
  |4> |u,v+> : spin up,   upper valley

Proper 3-stage Elzerman pulse sequence:
  1. LOAD    : mu_1 < -E_Z/2  (both E_down, E_up < E_F)  -> Dot 1 loads |down>
  2. EDSR    : mu_1 << -E_Z/2 (deep Coulomb blockade)    -> coherent spin rotation
  3. READOUT : mu_1 ~ 0       (E_down < E_F < E_up)      -> |up> tunnels OUT (SET blip)

Usage:
  /mnt/oldhome/poojith/miniconda3/envs/quantum/bin/python app.py
  Then open http://127.0.0.1:8050 in your browser.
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
    GATE_SPECS, GATE_Y_LEN, GATE_HEIGHT,
    MICROMAGNET_SPECS, VALLEY_STEP_X, FIELDS_NPZ_PATH,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
PLOTLY_JS_PATH = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

# Physical constants
KB_UEV_MK = 0.08617333262     # Boltzmann constant (ueV / mK)
MU_B_UEV_T = 57.883818        # Bohr magneton (ueV / T)
H_UEV_GHZ = 4.135667696       # Planck h (ueV / GHz)


def fermi_dirac(energy_ueV, temp_mK):
    """Fermi-Dirac occupancy f(E - E_F) with E_F = 0."""
    kT = max(KB_UEV_MK * temp_mK, 0.2)
    x = np.clip(energy_ueV / kT, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(x))


def reservoir_tunnel_rate_us(v_bres):
    """
    Exponential WKB tunnel rate Gamma_res(V_B_RES) in 1/us.
      - V_B_RES = -0.22 V -> Gamma_res = 0.125 /us (tau = 8.0 us, sweet spot)
      - V_B_RES = -0.45 V -> Gamma_res = 0.002 /us (tau = 502 us, pinched shut)
      - V_B_RES = -0.05 V -> Gamma_res = 2.67  /us (tau = 0.37 us, too fast for SET)
    """
    return float(0.125 * np.exp(18.0 * (v_bres - (-0.22))))


def apply_tf_screening_2d(U_bare, E_F=-8.0, kT=1.2, gamma=0.35, alpha_scr=12.0):
    U_eff = U_bare.copy()
    n_rel = np.zeros_like(U_bare)
    for _ in range(4):
        arg = np.clip((E_F - U_eff) / max(kT, 0.2), -40.0, 40.0)
        n_rel = np.log1p(np.exp(arg)) * kT / 10.0
        U_hartree = alpha_scr * gaussian_filter(n_rel, sigma=(1.2, 1.8))
        U_eff = (1.0 - gamma) * U_eff + gamma * (U_bare + U_hartree)
    return U_eff, n_rel


def set_current(n_occ, noise_std=0.030, add_noise=True):
    """SET current (nA): I_low ~ 0.18 nA (Dot 1 occupied, N=1), I_high ~ 1.15 nA (empty, N=0)."""
    i_low, i_high = 0.18, 1.15
    val = i_high - (i_high - i_low) * np.asarray(n_occ, dtype=np.float64)
    if add_noise:
        val = val + np.random.normal(0.0, noise_std, size=np.shape(val))
    return val


def _r(arr, nd=4):
    return np.round(np.asarray(arr, dtype=np.float64), nd).tolist()


# Prebuilt 5x5 basis projectors (|0>, |d,v->, |u,v->, |d,v+>, |u,v+>)
def _ket(i):
    return qt.basis(5, i)


def _proj(i, j=None):
    if j is None:
        return qt.basis(5, i) * qt.basis(5, i).dag()
    return qt.basis(5, i) * qt.basis(5, j).dag()


P0, P1, P2, P3, P4 = [_proj(i) for i in range(5)]
P_UP = P2 + P4
P_DN = P1 + P3
P_VU = P3 + P4
SZ_OCC = (P1 - P2) + (P3 - P4)
SX_LO = _proj(1, 2) + _proj(2, 1)
SX_HI = _proj(3, 4) + _proj(4, 3)
SM_SPIN_LO = _proj(1, 2)  # |u,v-> -> |d,v->
SM_SPIN_HI = _proj(3, 4)  # |u,v+> -> |d,v+>
SM_VAL_DN = _proj(1, 3)   # |d,v+> -> |d,v->
SM_VAL_UP = _proj(2, 4)   # |u,v+> -> |u,v->


# =============================================================================
# MAIN 5-LEVEL LINDBLAD + 3D FIELDS ENGINE
# =============================================================================
class LindbladElzermanEngine:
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
        self.dBx_dx_unit = np.gradient(self.Bx_unit_1d, self.x3d)  # T/nm at M=+1

        # Compact 3D display grid for WebGL U(x, y) & 2DEG + reservoir
        self.nx_d, self.ny_d = 64, 28
        self.x_disp = np.linspace(X_MIN, X_MAX, self.nx_d)
        self.y_disp = np.linspace(Y_MIN, Y_MAX, self.ny_d)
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

        # Default voltages & lever arm extracted from 3D Laplace
        self.default_v = {n: dv for n, _, _, dv in GATE_SPECS}
        self.default_v["P_SET"] = 0.24
        i_d1 = int(np.argmin(np.abs(self.x3d - self.dot1_x0)))
        i_p1 = self.gate_names.index("P1")
        self.alpha_p1 = float(self.unit_phi_xz_raw[i_p1, self.iz_2deg, i_d1])  # eV/V (~0.252)

        # EDSR electric-dipole sensitivity dx0/dV_P1 (nm/V) from 3D Laplace
        self.dx_dV = self._compute_edsr_sensitivity()

        self.M_mag = 1.0  # saturated cobalt magnetization state
        self.params = {
            "v_bres": -0.22,      # Reservoir tunnel barrier gate (V)
            "mu_read_uEV": 0.0,   # Readout dot level mu_1 - E_F (0 = centered between E_dn & E_up!)
            "T_e_mK": 60.0,       # Electron temperature (mK)
            "B0_T": 0.35,         # External magnetic field (T)
            "E_v_uEV": 180.0,     # Valley splitting (ueV)
            "T1_us": 100.0,       # Spin relaxation time (us)
            "T2_star_us": 2.0,    # Inhomogeneous dephasing time (us)
            "T1_v_us": 0.08,      # Valley relaxation time (us) = 80 ns
            "V_mw_mV": 15.0,      # EDSR microwave amplitude on P1 (mV)
            "df_MHz": 0.0,        # EDSR frequency detuning (MHz)
            "edsr_dur_ns": 72.0,  # EDSR pulse length (~pi pulse at 15 mV!)
            "noise_MHz": 0.25,    # Quasistatic 1/f + Overhauser detuning sigma (MHz)
            "edsr_on": True,      # Enable EDSR pulse during stage 2
            "P2_V": 0.22,         # Neighboring dot plunger (V)
            "BM_V": -0.18,        # Interdot barrier (V)
            "E_F_3d": -8.0,       # 3D visual Fermi sheet (meV)
        }

    def _compute_edsr_sensitivity(self, dV=0.02):
        mask1 = (self.x3d >= -220) & (self.x3d < -110)
        def x_min(dv):
            phi = np.zeros_like(self.x3d)
            for i, n in enumerate(self.gate_names):
                v = self.default_v[n] + (dv if n == "P1" else 0.0)
                phi += v * self.unit_phi_xz_raw[i, self.iz_2deg, :]
            U = -1000.0 * phi
            idxs = np.where(mask1)[0]
            k = idxs[int(np.argmin(U[idxs]))]
            c = np.polyfit(self.x3d[k-1:k+2], U[k-1:k+2], 2)
            return float(-c[1] / (2.0 * c[0]))
        return (x_min(+dV) - x_min(-dV)) / (2.0 * dV)

    def _update_hysteresis(self, B0_T):
        if B0_T > 0.18:
            self.M_mag = 1.0
        elif B0_T < -0.18:
            self.M_mag = -1.0

    def extract_physics(self, p):
        """Returns real-unit Dot 1/2 fields, Zeeman splitting, Rabi rate, and tunnel rate."""
        B0 = p["B0_T"]
        M = self.M_mag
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

        E_Z_lo = g1_lo * MU_B_UEV_T * Btot1  # ueV
        E_Z_up = g1_up * MU_B_UEV_T * Btot1  # ueV
        f_L1 = E_Z_lo / H_UEV_GHZ            # GHz
        f_L2 = g2_lo * MU_B_UEV_T * Btot2 / H_UEV_GHZ
        df_valley_GHz = (E_Z_up - E_Z_lo) / H_UEV_GHZ

        # Real EDSR Rabi rate from 3D Laplace dx/dV * magpylib dBx/dx
        theta_b = np.arctan2(Bx1, Bz1)
        dBx_drive_T = abs(self.dx_dV * (p["V_mw_mV"] * 1e-3) * grad_Bx1)
        f_rabi_MHz = 0.5 * g1_lo * MU_B_UEV_T * (dBx_drive_T * np.cos(theta_b)) / H_UEV_GHZ * 1e3

        gamma_res = reservoir_tunnel_rate_us(p["v_bres"])  # 1/us
        tau_res_us = 1.0 / max(gamma_res, 1e-9)

        return {
            "Bz_1d": Bz_1d, "Bx_1d": Bx_1d,
            "Bz1": Bz1, "Bx1": Bx1, "Btot1": Btot1, "dBx_dx_mT_nm": grad_Bx1 * 1e3,
            "Bz2": Bz2, "dBz_mT": (Bz1 - Bz2) * 1e3,
            "E_Z_lo": E_Z_lo, "E_Z_up": E_Z_up,
            "f_L1_GHz": f_L1, "f_L2_GHz": f_L2,
            "df_valley_GHz": df_valley_GHz,
            "f_rabi_MHz": f_rabi_MHz,
            "pi_time_ns": 500.0 / max(f_rabi_MHz, 1e-6),
            "gamma_res_us": gamma_res,
            "tau_res_us": tau_res_us,
            "alpha_p1": self.alpha_p1,
        }

    def _level_energies(self, mu_1_uEV, phys, E_v_uEV):
        """Returns [E_d_lo, E_u_lo, E_d_hi, E_u_hi] relative to E_F = 0 (ueV)."""
        ez_l = phys["E_Z_lo"]
        ez_u = phys["E_Z_up"]
        return [
            mu_1_uEV - 0.5 * ez_l,
            mu_1_uEV + 0.5 * ez_l,
            mu_1_uEV + E_v_uEV - 0.5 * ez_u,
            mu_1_uEV + E_v_uEV + 0.5 * ez_u,
        ]

    def _stage_lindblad(self, rho0, t_span_us, n_pts, mu_1_uEV, phys, p, edsr_active=False, noise_df_MHz=0.0):
        """Evolves 5-level density matrix with QuTiP mesolve (units: rad/us and us)."""
        tlist = np.linspace(0.0, t_span_us, n_pts)
        energies = self._level_energies(mu_1_uEV, phys, p["E_v_uEV"])
        f_occ = [float(fermi_dirac(E, p["T_e_mK"])) for E in energies]
        g_res = phys["gamma_res_us"]

        # Coherent Hamiltonian (rad / us)
        dw = 2.0 * np.pi * (p["df_MHz"] + noise_df_MHz)   # MHz == 1/us!
        dw_v = 2.0 * np.pi * phys["df_valley_GHz"] * 1e3  # GHz -> 1/us
        omega_r = (2.0 * np.pi * phys["f_rabi_MHz"]) if edsr_active else 0.0

        H = (
            0.5 * dw * (P1 - P2)
            + 0.5 * (dw + dw_v) * (P3 - P4)
            + 0.5 * omega_r * (SX_LO + SX_HI)
        )

        # Jump operators (all rates in 1/us)
        c_ops = []
        for idx_s in range(4):
            state_i = idx_s + 1
            rate_out = g_res * (1.0 - f_occ[idx_s])
            rate_in = g_res * f_occ[idx_s]
            if rate_out > 1e-12:
                c_ops.append(np.sqrt(rate_out) * _proj(0, state_i))
            if rate_in > 1e-12:
                c_ops.append(np.sqrt(rate_in) * _proj(state_i, 0))

        # Spin relaxation T1 (with small detailed-balance thermal excitation!)
        g1 = 1.0 / max(p["T1_us"], 0.1)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        bf_spin = float(np.exp(-np.clip(phys["E_Z_lo"] / kT, 0.0, 40.0)))
        c_ops.append(np.sqrt(g1) * SM_SPIN_LO)
        c_ops.append(np.sqrt(g1) * SM_SPIN_HI)
        if bf_spin > 1e-8:
            c_ops.append(np.sqrt(g1 * bf_spin) * SM_SPIN_LO.dag())
            c_ops.append(np.sqrt(g1 * bf_spin) * SM_SPIN_HI.dag())

        # Pure dephasing T2*
        g_phi = max(1.0 / max(p["T2_star_us"], 0.01) - 0.5 * g1, 0.0)
        if g_phi > 1e-12:
            c_ops.append(np.sqrt(g_phi / 2.0) * SZ_OCC)

        # Valley relaxation T1_v (with detailed balance)
        gv = 1.0 / max(p["T1_v_us"], 0.005)
        bf_val = float(np.exp(-np.clip(p["E_v_uEV"] / kT, 0.0, 40.0)))
        c_ops.append(np.sqrt(gv) * SM_VAL_DN)
        c_ops.append(np.sqrt(gv) * SM_VAL_UP)
        if bf_val > 1e-8:
            c_ops.append(np.sqrt(gv * bf_val) * SM_VAL_DN.dag())
            c_ops.append(np.sqrt(gv * bf_val) * SM_VAL_UP.dag())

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

    def _simulate_mc_shot(self, post_edsr_probs, phys, p, t_ro_us=50.0, dt_us=0.5, noise_std=0.032):
        """
        True continuous-time Markov jump trajectory (single-shot Elzerman readout)
        using the EXACT same rates as the 5-level Lindblad master equation.
        Includes finite SET integration bin averaging (dt_us) so overly open
        barriers miss short blips naturally!
        """
        t_axis = np.arange(0.0, t_ro_us, dt_us)
        probs = np.clip(np.asarray(post_edsr_probs, dtype=np.float64), 0.0, 1.0)
        probs /= max(probs.sum(), 1e-12)
        state = int(np.random.choice(5, p=probs))
        true_up = state in (2, 4)

        energies = self._level_energies(p["mu_read_uEV"], phys, p["E_v_uEV"])
        f_occ = [float(fermi_dirac(E, p["T_e_mK"])) for E in energies]
        g_res = phys["gamma_res_us"]
        rates_out = [g_res * (1.0 - f) for f in f_occ]
        rates_in = [g_res * f for f in f_occ]
        g1 = 1.0 / max(p["T1_us"], 0.1)
        gv = 1.0 / max(p["T1_v_us"], 0.005)
        kT = max(KB_UEV_MK * p["T_e_mK"], 0.2)
        g1_up = g1 * float(np.exp(-np.clip(phys["E_Z_lo"] / kT, 0.0, 40.0)))
        gv_up = gv * float(np.exp(-np.clip(p["E_v_uEV"] / kT, 0.0, 40.0)))

        # Gillespie event simulation integrated over each SET bin [t_k, t_k + dt_us]
        t_cur = 0.0
        n_avg = np.zeros_like(t_axis)
        for k, t0 in enumerate(t_axis):
            t1 = t0 + dt_us
            occ_time = 0.0
            while t_cur < t1:
                if state == 0:
                    trans = [(r, i + 1) for i, r in enumerate(rates_in)]
                elif state == 1:
                    trans = [(rates_out[0], 0), (g1_up, 2), (gv_up, 3)]
                elif state == 2:
                    trans = [(rates_out[1], 0), (g1, 1), (gv_up, 4)]
                elif state == 3:
                    trans = [(rates_out[2], 0), (g1_up, 4), (gv, 1)]
                else:  # state == 4
                    trans = [(rates_out[3], 0), (g1, 3), (gv, 2)]

                tot = sum(r for r, _ in trans)
                dt_ev = np.random.exponential(1.0 / tot) if tot > 1e-12 else 1e9
                if t_cur + dt_ev >= t1:
                    if state != 0:
                        occ_time += (t1 - t_cur)
                    t_cur = t1
                else:
                    if state != 0:
                        occ_time += dt_ev
                    t_cur += dt_ev
                    u = np.random.rand() * tot
                    acc = 0.0
                    for r, nxt in trans:
                        acc += r
                        if u <= acc:
                            state = nxt
                            break
            n_avg[k] = occ_time / dt_us

        i_trace = set_current(n_avg, noise_std=noise_std, add_noise=True)
        i_thresh = 0.5 * (float(set_current(1.0, add_noise=False)) + float(set_current(0.0, add_noise=False)))
        detected = bool(np.max(i_trace) > i_thresh)
        return {
            "t_us": _r(t_axis, 2),
            "i_nA": _r(i_trace, 3),
            "threshold": round(i_thresh, 3),
            "true_up": true_up,
            "detected": detected,
            "n_avg": _r(n_avg, 3),
        }

    def _compute_3d_scene_data(self, p, mu_read_stage=0.0):
        v = dict(self.default_v)
        # Visually show B_RES pinching/opening the barrier left of Dot 1 (BL gate)
        v["BL"] = p["v_bres"]
        v["BM"] = p["BM_V"]
        v["P2"] = p["P2_V"]
        # Visually nudge P1 slightly when pulsing levels across E_F
        v["P1"] = self.default_v["P1"] - (mu_read_stage * 1e-3) / max(self.alpha_p1, 0.05)

        phi_xy = sum(v[n] * self.unit_phi_xy[n] for n in self.gate_names)
        U_bare = -1000.0 * phi_xy
        U_xy, n_xy = apply_tf_screening_2d(U_bare, E_F=p["E_F_3d"])
        return U_xy, n_xy, v

    def run_sequence(self, updates=None, sample_noise=False):
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = bool(val) if k == "edsr_on" else float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)

            noise_df = float(np.random.normal(0.0, p["noise_MHz"])) if sample_noise else 0.0

            # 3-Stage Elzerman Pulse Sequence
            # Stage 1: INIT / LOAD (40 us at spin-selective Elzerman position mu_1 = 0
            # so E_dn < E_F < E_up loads |down> with high fidelity instead of a 50/50 mix!)
            mu_load = 0.0
            rho_init = _proj(0)  # Start empty to visibly demonstrate loading!
            s1 = self._stage_lindblad(rho_init, 40.0, 45, mu_load, phys, p, edsr_active=False)

            # Stage 2: EDSR / CONTROL (deep Coulomb blockade mu_1 = -130 ueV)
            mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
            t_edsr_us = max(p["edsr_dur_ns"] * 1e-3, 0.005)
            s2 = self._stage_lindblad(s1["rho_end"], t_edsr_us, 55, mu_ctrl, phys, p,
                                      edsr_active=p["edsr_on"], noise_df_MHz=noise_df)
            post_probs = [float(np.real(s2["rho_end"][i, i])) for i in range(5)]

            # Stage 3: READOUT (50 us, mu_1 = mu_read_uEV; default 0 => E_dn < E_F < E_up)
            mu_read = p["mu_read_uEV"]
            s3 = self._stage_lindblad(s2["rho_end"], 50.0, 65, mu_read, phys, p, edsr_active=False)

            # Normalized sequence axis: [0..1]=LOAD, [1..2]=EDSR, [2..3]=READOUT
            t_seq = np.concatenate([
                np.linspace(0.0, 1.0, len(s1["t_us"])),
                np.linspace(1.0, 2.0, len(s2["t_us"])),
                np.linspace(2.0, 3.0, len(s3["t_us"])),
            ])
            p0_seq = np.concatenate([s1["p0"], s2["p0"], s3["p0"]])
            pdn_seq = np.concatenate([s1["pdn"], s2["pdn"], s3["pdn"]])
            pup_seq = np.concatenate([s1["pup"], s2["pup"], s3["pup"]])
            pvu_seq = np.concatenate([s1["pvu"], s2["pvu"], s3["pvu"]])

            # Single-shot Elzerman MC jump trace
            shot = self._simulate_mc_shot(post_probs, phys, p, t_ro_us=50.0, dt_us=0.5)

            # Energy ladder + Fermi-Dirac curve (for the live Elzerman diagram!)
            e_grid = np.linspace(-150.0, 220.0, 140)
            f_curve = fermi_dirac(e_grid, p["T_e_mK"])
            e_read = self._level_energies(mu_read, phys, p["E_v_uEV"])
            e_load = self._level_energies(mu_load, phys, p["E_v_uEV"])
            e_ctrl = self._level_energies(mu_ctrl, phys, p["E_v_uEV"])

            # 3D scene snapshot
            U_xy, n_xy, v_3d = self._compute_3d_scene_data(p, mu_read_stage=mu_read)

            # Elzerman condition check: E_down < 0 < E_up
            elz_aligned = (e_read[0] < 0.0 < e_read[1])

            return {
                "params": p,
                "M_mag": round(self.M_mag, 2),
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
                    "gamma_res_us": round(phys["gamma_res_us"], 4),
                    "kT_uEV": round(KB_UEV_MK * p["T_e_mK"], 2),
                    "alpha_p1": round(phys["alpha_p1"], 3),
                    "elz_aligned": bool(elz_aligned),
                    "f_up_read": round(float(s3["f_occ"][1]), 3),
                    "f_dn_read": round(float(s3["f_occ"][0]), 3),
                },
                "sequence": {
                    "t_norm": _r(t_seq, 3),
                    "p0": _r(p0_seq, 4),
                    "pdn": _r(pdn_seq, 4),
                    "pup": _r(pup_seq, 4),
                    "pvu": _r(pvu_seq, 4),
                    "p_up_after_edsr": round(post_probs[2] + post_probs[4], 4),
                    "p_dn_after_edsr": round(post_probs[1] + post_probs[3], 4),
                    "p_empty_after_load": round(float(s1["p0"][-1]), 4),
                    "mu_load": round(mu_load, 1),
                    "mu_ctrl": round(mu_ctrl, 1),
                    "mu_read": round(mu_read, 1),
                    "t_edsr_ns": round(p["edsr_dur_ns"], 1),
                },
                "levels": {
                    "e_grid": _r(e_grid, 1),
                    "f_curve": _r(f_curve, 4),
                    "read": _r(e_read, 1),
                    "load": _r(e_load, 1),
                    "ctrl": _r(e_ctrl, 1),
                },
                "shot": shot,
                "scene_3d": {
                    "U_xy": _r(U_xy, 1),
                    "n_xy": _r(n_xy, 3),
                    "v": {k: round(float(val), 3) for k, val in v_3d.items()},
                    "Bz_1d": _r(phys["Bz_1d"], 4),
                    "Bx_1d": _r(phys["Bx_1d"], 4),
                },
            }

    def single_shot(self, updates=None):
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = bool(val) if k == "edsr_on" else float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
            noise_df = float(np.random.normal(0.0, p["noise_MHz"]))
            mu_load = 0.0
            mu_ctrl = -max(130.0, 2.5 * phys["E_Z_lo"])
            s1 = self._stage_lindblad(_proj(0), 40.0, 14, mu_load, phys, p, edsr_active=False)
            s2 = self._stage_lindblad(s1["rho_end"], max(p["edsr_dur_ns"] * 1e-3, 0.005), 16,
                                      mu_ctrl, phys, p, edsr_active=p["edsr_on"], noise_df_MHz=noise_df)
            post_probs = [float(np.real(s2["rho_end"][i, i])) for i in range(5)]
            return self._simulate_mc_shot(post_probs, phys, p)

    def readout_fidelity(self, n_shots=200):
        """Measures single-shot Elzerman visibility F = F_up + F_dn - 1 for current settings."""
        with self.lock:
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
        up_hits = sum(self._simulate_mc_shot([0, 0, 1, 0, 0], phys, p)["detected"] for _ in range(n_shots))
        dn_hits = sum(self._simulate_mc_shot([0, 1, 0, 0, 0], phys, p)["detected"] for _ in range(n_shots))
        f_up = up_hits / n_shots
        f_dn = 1.0 - (dn_hits / n_shots)
        vis = f_up + f_dn - 1.0
        f_avg = 0.5 * (f_up + f_dn)
        return {
            "n_shots": n_shots,
            "F_up": round(f_up, 3),
            "F_dn": round(f_dn, 3),
            "F_avg": round(f_avg, 3),
            "visibility": round(vis, 3),
            "tau_res_us": round(phys["tau_res_us"], 2),
        }

    def get_init_payload(self):
        seq = self.run_sequence()
        cy, cx = slice(2, -2, 6), slice(4, -4, 8)
        Yg, Xg = np.meshgrid(self.y_disp[cy], self.x_disp[cx], indexing="ij")
        b_cones = {
            "x": _r(Xg.ravel(), 1),
            "y": _r(Yg.ravel(), 1),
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
            "bounds": {"x": [X_MIN, X_MAX], "y": [Y_MIN, Y_MAX], "z": [Z_MIN, 92.0]},
            "gates": [
                {"name": ("B_RES" if n == "BL" else n), "key": n,
                 "xc": xc, "w": w, "y_len": GATE_Y_LEN, "h": GATE_HEIGHT}
                for n, xc, w, _ in GATE_SPECS
            ],
            "micromagnets": [
                {"name": n, "cx": cx, "cy": cy, "cz": cz, "lx": lx, "ly": ly, "lz": lz}
                for n, cx, cy, cz, lx, ly, lz in MICROMAGNET_SPECS
            ],
            "b_cones": b_cones,
            "state": seq,
        }


# =============================================================================
# HTTP SERVER
# =============================================================================
def make_handler(engine: LindbladElzermanEngine):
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
                if path == "/api/sequence":
                    self._send_json(engine.run_sequence(body, sample_noise=False))
                elif path == "/api/shot":
                    self._send_json(engine.single_shot(body))
                elif path == "/api/fidelity":
                    self._send_json(engine.readout_fidelity(int(body.get("n_shots", 200))))
                else:
                    self.send_response(404)
                    self.end_headers()
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="5-Level Lindblad + Reservoir + Elzerman Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    engine = LindbladElzermanEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Spin Qubit Lindblad + Elzerman Studio running at {url}  (Ctrl+C to stop)")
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
