"""
Single-Qubit Singlet–Triplet (S–T0) Double Quantum Dot Engine with Pauli Spin Blockade (PSB) Readout.

Exact 5-level Hilbert space in the two-electron subspace:
  0 : |S(1,1)⟩  — singlet charge-separated state  (|↑↓⟩ - |↓↑⟩) / √2
  1 : |T0(1,1)⟩ — unpolarized triplet             (|↑↓⟩ + |↓↑⟩) / √2
  2 : |T-(1,1)⟩ — polarized triplet               |↓↓⟩   (energy -E_Z)
  3 : |T+(1,1)⟩ — polarized triplet               |↑↑⟩   (energy +E_Z)
  4 : |S(0,2)⟩  — doubly occupied singlet in Dot 2 (energy -ε, PSB readout / init state)

Exact S–T0 Hamiltonian (units: µeV converted to rad/µs via 2π / h):
  H = diag(0, 0, -E_Z, +E_Z, -ε)
      + √2 · t_c(V_BM) · (|S(1,1)⟩⟨S(0,2)| + h.c.)      [inter-dot tunnel coupling]
      + 0.5 · g μ_B ΔB_z · (|S(1,1)⟩⟨T0| + h.c.)        [X-axis drive: S ↔ T0]
      + 0.5 · g μ_B ΔB_x_eff · (|S(1,1)⟩⟨T-| + |S(1,1)⟩⟨T+| + h.c.)  [S–T- crossing!]

Detuning convention:
  ε < 0 : (1,1) manipulation regime (J ≈ 0, ΔB_z drives S ↔ T0 rotations)
  ε = 0 : (1,1) ↔ (0,2) charge transition (exchange J(ε) = (ε + √(ε² + 8 t_c²))/2 = √2 t_c)
  ε > 0 : (0,2) Pauli Spin Blockade (PSB) readout & |S(0,2)⟩ initialization regime
          (S(1,1) → S(0,2) charges Dot 2 and shifts I_SET; triplets remain blockaded in (1,1)!)

Reuses the exact 3D Laplace + magpylib field maps from dqd_fields_3d.npz.
"""

from pathlib import Path
import threading

import numpy as np
import qutip as qt
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import expm

from device_params import (
    X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_2DEG,
    GATE_DEFS, MICROMAGNET_SPECS, FIELDS_NPZ_PATH,
)

ROOT_DIR = Path(__file__).resolve().parent

# Physical constants (matched to app.py)
KB_UEV_MK = 0.08617333262     # µeV / mK
MU_B_UEV_T = 57.883818        # µeV / T
H_UEV_GHZ = 4.135667696       # µeV / GHz
K_UEV_TO_RAD_US = 2.0 * np.pi / H_UEV_GHZ * 1e3  # 1 µeV -> rad/µs

# SET current levels for DQD charge sensing (SET at x = +160 nm sits next to Dot 2 at x = -55 nm):
#   I_SET(n1, n2) = 1.15 - 0.10 * n1 - 0.45 * n2
#     (0,0) empty      : 1.15 nA
#     (1,0) 1st e- D1  : 1.05 nA
#     (0,1) 1st e- D2  : 0.70 nA
#     (1,1) Triplet T  : 0.60 nA  (PSB blockaded!)
#     (0,2) Singlet S  : 0.25 nA  (PSB unblocked -> tunnels into D2!)
I_SET_00 = 1.15
I_SET_S02 = 0.25
I_SET_11 = 0.60
I_SET_THRESHOLD = 0.5 * (I_SET_S02 + I_SET_11)  # 0.425 nA

# 5-level basis: 0=|S(1,1)>, 1=|T0>, 2=|T->, 3=|T+>, 4=|S(0,2)>
DIM_ST = 5
IDX_S11, IDX_T0, IDX_TM, IDX_TP, IDX_S02 = 0, 1, 2, 3, 4


def _e5(i, j=None):
    return qt.basis(DIM_ST, i) * qt.basis(DIM_ST, i if j is None else j).dag()


P_S11 = _e5(IDX_S11)
P_T0 = _e5(IDX_T0)
P_TM = _e5(IDX_TM)
P_TP = _e5(IDX_TP)
P_S02 = _e5(IDX_S02)
P_11 = P_S11 + P_T0 + P_TM + P_TP

# Key S–T0 operators
OP_TUNNEL = _e5(IDX_S11, IDX_S02) + _e5(IDX_S02, IDX_S11)   # √2 t_c
OP_DBZ = _e5(IDX_S11, IDX_T0) + _e5(IDX_T0, IDX_S11)        # S ↔ T0 (X-axis)
OP_STM = _e5(IDX_S11, IDX_TM) + _e5(IDX_TM, IDX_S11)        # S ↔ T- (spin-flip ΔBx)
OP_STP = _e5(IDX_S11, IDX_TP) + _e5(IDX_TP, IDX_S11)        # S ↔ T+
OP_SIGMA_X_ST = OP_DBZ
OP_SIGMA_Y_ST = -1j * _e5(IDX_S11, IDX_T0) + 1j * _e5(IDX_T0, IDX_S11)
OP_SIGMA_Z_ST = P_S11 - P_T0                                 # +1 = |S>, -1 = |T0>
OP_DEPH_MAG = P_S11 + P_S02 - P_T0                           # magnetic noise distinguishes S vs T0
OP_DEPH_CH = P_S02                                           # charge noise acts on |S(0,2)>


def _r(arr, nd=4):
    return np.round(np.asarray(arr, dtype=np.float64), nd).tolist()


def tc_uev_from_vbm(v_bm):
    """Exponential inter-dot tunnel coupling t_c(V_BM) in µeV (sweet spot ~-0.42 V -> ~1.8 µeV)."""
    return float(np.clip(1.8 * np.exp(10.5 * (v_bm - (-0.42))), 0.2, 40.0))


def exchange_from_eps_tc(eps_uEV, t_c_uEV):
    """
    Exact hybridized singlet–triplet energies in µeV from the 2x2 {S(1,1), S(0,2)} block:
      E_S(ε)     = (-ε - √(ε² + 8 t_c²)) / 2
      E_S*(ε)    = (-ε + √(ε² + 8 t_c²)) / 2
      J(ε)       = E_T0 - E_S(ε) = (ε + √(ε² + 8 t_c²)) / 2
      cos²(θ)    = charge admixture weight of |S(0,2)⟩ in the ground singlet |S⟩
    """
    eps = np.asarray(eps_uEV, dtype=np.float64)
    sq = np.sqrt(eps * eps + 8.0 * (t_c_uEV ** 2))
    e_s = 0.5 * (-eps - sq)
    e_s_exc = 0.5 * (-eps + sq)
    J = -e_s
    # Ground singlet eigenvector: |S⟩ = sin(θ/2)|S(1,1)⟩ + cos(θ/2)|S(0,2)⟩
    # For ε << 0: E_S ≈ 0, |S⟩ ≈ |S(1,1)⟩ (p_s02 ≈ 0).
    # For ε >> 0: E_S ≈ -ε, |S⟩ ≈ |S(0,2)⟩ (p_s02 ≈ 1).
    p_s02 = 0.5 * (1.0 + eps / np.maximum(sq, 1e-12))
    return e_s, e_s_exc, J, p_s02


def set_current_from_occ(n1, n2, noise_std=0.030, add_noise=True):
    """Linear capacitive SET current (nA) matching Dot 2 proximity to SET sensor."""
    val = I_SET_00 - 0.10 * np.asarray(n1, dtype=np.float64) - 0.45 * np.asarray(n2, dtype=np.float64)
    if add_noise:
        val = val + np.random.normal(0.0, noise_std, size=np.shape(val))
    return val


def set_current_dqd(p_s02, noise_std=0.030, add_noise=True):
    """SET current (nA) inside the 2-electron PSB subspace: 0.60 nA in (1,1), 0.25 nA in (0,2)."""
    p02 = np.asarray(p_s02, dtype=np.float64)
    return set_current_from_occ(1.0 - p02, 1.0 + p02, noise_std=noise_std, add_noise=add_noise)


class SingletTripletEngine:
    def __init__(self, npz_path=None):
        # Import helper physics functions lazily to avoid circular import
        from app import apply_tf_screening_2d, compute_real_dot1_clouds
        self._apply_tf = apply_tf_screening_2d
        self._compute_clouds = compute_real_dot1_clouds

        self.lock = threading.Lock()
        self.x_min, self.x_max = X_MIN, X_MAX
        self.gate_defs = GATE_DEFS
        self.micromagnets = MICROMAGNET_SPECS
        self.npz_path = Path(npz_path) if npz_path else (ROOT_DIR / FIELDS_NPZ_PATH)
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

        # 3D display grid (identical to 2Q studio)
        self.x_disp = np.linspace(self.x_min, self.x_max, 72)
        self.y_disp = np.linspace(Y_MIN, Y_MAX, 32)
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

        # Start with magnet OFF (B0 = 0 T: T-, T0, T+ degenerate!) and initialized in |S(0,2)⟩
        self.M_mag = 0.0
        self.params = {
            "ACC_RES":     self.default_v["ACC_RES"],
            "B_RES":       self.default_v["B_RES"],
            "BM":          -0.44,    # tunnel barrier V -> t_c ≈ 1.46 µeV (clean S-T0 sweet spot!)
            "P2":          self.default_v["P2"],
            "ISO":         self.default_v["ISO"],
            "P_SET":       self.default_v["P_SET"],
            "E_F_3d":      -14.0,
            "eps_uEV":     300.0,    # detuning ε (µeV): >0 is (0,2) PSB/init, <0 is (1,1) manipulation
            "eps_read_uEV": 320.0,   # PSB readout detuning point (µeV)
            "eps_ctrl_uEV": -400.0,  # (1,1) control detuning (J_ctrl ≈ 2.6 MHz << f_ΔBz ≈ 31.0 MHz!)
            "eps_j_uEV":    -60.0,   # exchange J(ε) detuning (J ≈ 17 MHz)
            "dBz_scale":    0.045,   # tunable effective ΔB_z fraction (f_ΔBz ≈ 31.0 MHz, true π ≈ 16.05 ns)
            "t_dbz_ns":     16.0,    # calibrated X π-pulse duration (ns) — zero overshoot!
            "t_j_ns":       14.0,    # calibrated exchange J π-pulse duration (ns)
            "B0_T":         0.00,    # external B field (T)
            "T_e_mK":       60.0,    # electron temperature (mK)
            "T1_st_us":     35.0,    # T0 / T- → S relaxation time (µs) during PSB readout
            "T2_star_ns":   450.0,   # magnetic dephasing T2* (ns) for S–T0
            "charge_noise_uEV": 3.5, # RMS charge noise σ_ε (µeV)
        }

        # Start EMPTY (0,0) with magnet OFF (B0 = 0 T: T-, T0, T+ degenerate!)
        self.charge_state = "00"  # "00" = empty (no electrons), "2e" = 2 electrons loaded in S-T subspace
        self.rho = 0.0 * P_S02
        self.stage_label = "NO B_z · EMPTY (0,0)"
        self.history = {"t": [0.0], "ps11": [0.0], "ps02": [0.0], "pt0": [0.0], "ptm": [0.0], "ptp": [0.0], "iset": [I_SET_00]}
        self.t_cursor = 0.0
        self.last_shot = None

    def _update_hysteresis(self, B0_T):
        if B0_T >= 0.15:
            self.M_mag = 1.0
        elif B0_T <= -0.15:
            self.M_mag = -1.0
        elif abs(B0_T) < 0.03:
            self.M_mag = 0.0

    def extract_physics(self, p):
        B0, M = float(p["B0_T"]), float(self.M_mag)
        Bz_1d = B0 + M * self.Bz_unit_1d
        Bx_1d = M * self.Bx_unit_1d

        g1 = 1.998 + 0.008 * np.tanh((self.dot1_x0 + 110.0) / 35.0) - 0.015
        g2 = 1.998 + 0.008 * np.tanh((self.dot2_x0 + 110.0) / 35.0) - 0.015
        g_avg = 0.5 * (g1 + g2)

        Bz1 = float(np.interp(self.dot1_x0, self.x3d, Bz_1d))
        Bx1 = float(np.interp(self.dot1_x0, self.x3d, Bx_1d))
        Bz2 = float(np.interp(self.dot2_x0, self.x3d, Bz_1d))
        Bx2 = float(np.interp(self.dot2_x0, self.x3d, Bx_1d))
        B_avg = 0.5 * (np.hypot(Bz1, Bx1) + np.hypot(Bz2, Bx2))

        E_Z_uEV = g_avg * MU_B_UEV_T * B_avg
        # Raw cobalt micromagnet ΔB_z(D1 - D2) scaled cleanly by user tuning knob (models real micro-magnet/Overhauser trim)
        dBz_raw_T = Bz1 - Bz2
        dBz_eff_T = dBz_raw_T * float(p.get("dBz_scale", 0.04))
        dBx_raw_T = Bx1 - Bx2
        dBx_eff_T = dBx_raw_T * 0.25  # transverse spin-flip coupling at S–T- crossing

        # ΔB_z energy in µeV (drives S ↔ T0 at f_dbz_MHz = g μ_B |ΔB_z| / h)
        dBz_uEV = g_avg * MU_B_UEV_T * dBz_eff_T
        dBx_uEV = g_avg * MU_B_UEV_T * dBx_eff_T
        f_dbz_MHz = abs(dBz_uEV) / H_UEV_GHZ * 1e3

        t_c_uEV = tc_uev_from_vbm(p["BM"])
        # Symmetric-barrier X-gate: pinch BM by -0.16 V during ΔB_z pulse so J_xgate ≈ 0 (< 0.1 MHz)!
        t_c_xgate_uEV = tc_uev_from_vbm(p["BM"] - 0.16)
        # Immediately after X-gate: pulse to high-J park (ε = -15 µeV, BM +0.10 V) to pin S/T0 against always-on ΔB_z!
        eps_park_uEV = -15.0
        t_c_park_uEV = tc_uev_from_vbm(p["BM"] + 0.10)

        eps_now = float(p["eps_uEV"])
        e_s, e_s_exc, J_now, p_s02_eq = exchange_from_eps_tc(eps_now, t_c_uEV)
        _, _, J_ctrl, _ = exchange_from_eps_tc(float(p["eps_ctrl_uEV"]), t_c_xgate_uEV)
        _, _, J_park, _ = exchange_from_eps_tc(eps_park_uEV, t_c_park_uEV)
        _, _, J_j, _ = exchange_from_eps_tc(float(p["eps_j_uEV"]), t_c_uEV)
        _, _, J_ro, p_s02_ro = exchange_from_eps_tc(float(p["eps_read_uEV"]), t_c_uEV)

        f_J_MHz = float(J_now) / H_UEV_GHZ * 1e3
        f_J_ctrl_MHz = float(J_ctrl) / H_UEV_GHZ * 1e3
        f_J_park_MHz = float(J_park) / H_UEV_GHZ * 1e3
        f_J_j_MHz = float(J_j) / H_UEV_GHZ * 1e3
        f_eff_MHz = float(np.hypot(f_J_MHz, f_dbz_MHz))
        # Exact effective precession frequency at the J≈0 X-gate point
        f_eff_ctrl_MHz = float(np.hypot(f_J_ctrl_MHz, f_dbz_MHz))
        # Exact effective precession frequency at the exchange J pulse point (includes ΔB_z!)
        f_eff_j_MHz = float(np.hypot(f_J_j_MHz, f_dbz_MHz))

        # Exact S–T- crossing detuning: J(ε_ST-) = E_Z => ε_ST- = E_Z - 2 t_c^2 / E_Z
        if E_Z_uEV > 0.5:
            eps_stm = float(E_Z_uEV - (2.0 * t_c_uEV ** 2) / E_Z_uEV)
        else:
            eps_stm = 0.0

        return {
            "Bz_1d": Bz_1d, "Bx_1d": Bx_1d,
            "Bz1": Bz1, "Bx1": Bx1, "Bz2": Bz2, "Bx2": Bx2,
            "E_Z_uEV": E_Z_uEV,
            "dBz_raw_mT": dBz_raw_T * 1e3,
            "dBz_eff_mT": dBz_eff_T * 1e3,
            "dBz_uEV": dBz_uEV,
            "dBx_uEV": dBx_uEV,
            "f_dbz_MHz": f_dbz_MHz,
            "f_eff_ctrl_MHz": f_eff_ctrl_MHz,
            "pi_dbz_ns": (500.0 / f_eff_ctrl_MHz) if f_dbz_MHz > 0.05 else 0.0,
            "t_c_uEV": t_c_uEV,
            "t_c_xgate_uEV": t_c_xgate_uEV,
            "t_c_park_uEV": t_c_park_uEV,
            "eps_park_uEV": eps_park_uEV,
            "J_uEV": float(J_now),
            "J_MHz": f_J_MHz,
            "J_ctrl_MHz": f_J_ctrl_MHz,
            "J_park_MHz": f_J_park_MHz,
            "J_j_MHz": f_J_j_MHz,
            "pi_j_ns": (500.0 / f_eff_j_MHz) if f_eff_j_MHz > 0.05 else 0.0,
            "f_eff_MHz": f_eff_MHz,
            "p_s02_eq": float(p_s02_eq),
            "p_s02_ro": float(p_s02_ro),
            "e_s_now": float(e_s),
            "e_s_exc_now": float(e_s_exc),
            "eps_stm_uEV": eps_stm,
            "psb_ready": bool(p["eps_read_uEV"] > 60.0 and p_s02_ro > 0.85),
            "zeeman_ready": bool(E_Z_uEV >= 10.0),
        }

    def _hamiltonian(self, eps_uEV, phys, include_dbz=True, tc_override=None):
        tc = phys["t_c_uEV"] if tc_override is None else float(tc_override)
        ez = phys["E_Z_uEV"]
        dbz = phys["dBz_uEV"] if include_dbz else 0.0
        dbx = phys["dBx_uEV"] if include_dbz else 0.0
        H_uEV = (
            (-ez) * P_TM
            + (+ez) * P_TP
            + (-float(eps_uEV)) * P_S02
            + (np.sqrt(2.0) * tc) * OP_TUNNEL
            + (0.5 * dbz) * OP_DBZ
            + (0.5 * dbx) * (OP_STM + OP_STP)
        )
        return H_uEV * K_UEV_TO_RAD_US

    def _ground_singlet_ket(self, eps_uEV, t_c_uEV):
        """Returns the exact dressed ground singlet eigenstate |S(ε)⟩ = α|S(1,1)⟩ + β|S(0,2)⟩."""
        _, _, _, p_s02 = exchange_from_eps_tc(eps_uEV, t_c_uEV)
        p_s02 = float(p_s02)
        a = np.sqrt(max(0.0, 1.0 - p_s02))
        b = -np.sqrt(max(0.0, p_s02))  # minus sign for positive √2 t_c ground state
        return (a * qt.basis(DIM_ST, IDX_S11) + b * qt.basis(DIM_ST, IDX_S02)).unit()

    def _evolve_st(self, rho0, t_ns, n_pts, eps_uEV, phys, p, include_dbz=True, tc_override=None):
        """Exact stiffness-free 5-level S–T0 Lindblad propagation (25x25 Liouvillian expm)."""
        t_us = max(float(t_ns) * 1e-3, 1e-5)
        tlist = np.linspace(0.0, t_us, n_pts)
        H = self._hamiltonian(eps_uEV, phys, include_dbz=include_dbz, tc_override=tc_override)

        # Realistic dissipation:
        #   - Magnetic dephasing (1/T2*): acts on S vs T0 coherence
        #   - Charge dephasing: proportional to |dJ/dε| * σ_ε (strong near ε ≥ 0, quiet deep in (1,1)!)
        #   - Singlet-triplet relaxation T1_ST: T0/T-/T+ -> S(0,2)/S(1,1)
        g_t1 = 1.0 / max(float(p["T1_st_us"]), 0.2)
        g_mag = 1.0 / max(float(p["T2_star_ns"]) * 1e-3, 0.01)  # 1/us
        tc = max(phys["t_c_uEV"] if tc_override is None else float(tc_override), 0.2)
        sq = np.sqrt(eps_uEV * eps_uEV + 8.0 * tc * tc)
        dJ_deps = 0.5 * (1.0 + eps_uEV / sq)
        sig_J_rad_us = abs(dJ_deps * float(p["charge_noise_uEV"])) * K_UEV_TO_RAD_US
        # Charge-noise Gaussian dephasing approximated with effective Markov rate for smooth damping
        g_ch = 0.35 * sig_J_rad_us
        g_inelastic = 0.04 * g_ch if eps_uEV > 50.0 else 0.0  # phonon-assisted S(1,1)→S(0,2) in PSB window!

        kT = max(KB_UEV_MK * float(p["T_e_mK"]), 0.2)
        bf_st = float(np.exp(-np.clip(abs(phys["J_uEV"]) / kT, 0.0, 40.0)))
        c_ops = [
            np.sqrt(g_mag / 2.0) * OP_DEPH_MAG,
            np.sqrt(g_t1) * _e5(IDX_S11, IDX_T0),
            np.sqrt(g_t1) * _e5(IDX_S11, IDX_TM),
            np.sqrt(g_t1) * _e5(IDX_S11, IDX_TP),
        ]
        if bf_st > 1e-6:
            c_ops.append(np.sqrt(g_t1 * bf_st) * _e5(IDX_T0, IDX_S11))
        if g_ch > 1e-6:
            c_ops.append(np.sqrt(g_ch) * OP_DEPH_CH)
        if g_inelastic > 1e-6:
            c_ops.append(np.sqrt(g_inelastic) * _e5(IDX_S02, IDX_S11))
        # Fast charge relaxation into |S(0,2)⟩ when deep in PSB window (ε > 50 µeV)
        if eps_uEV > 50.0:
            c_ops.append(np.sqrt(12.0) * _e5(IDX_S02, IDX_S11))

        L_dense = qt.liouvillian(H, c_ops).full()
        v0 = qt.operator_to_vector(rho0).full().ravel()
        e_mats = [qt.operator_to_vector(op).full().ravel() for op in (P_S11, P_T0, P_TM, P_TP, P_S02, OP_SIGMA_X_ST, OP_SIGMA_Y_ST, OP_SIGMA_Z_ST)]
        dt = t_us / max(n_pts - 1, 1)
        P_step = expm(L_dense * dt)
        vecs = np.empty((n_pts, v0.size), dtype=np.complex128)
        vecs[0] = v0
        for step in range(1, n_pts):
            vecs[step] = P_step @ vecs[step - 1]
        exp_vals = [np.real(vecs @ em.conj()) for em in e_mats]
        rho_end = qt.vector_to_operator(qt.Qobj(vecs[-1].reshape((-1, 1)), dims=qt.operator_to_vector(rho0).dims))
        return {
            "t_ns": tlist * 1e3,
            "rho_end": rho_end,
            "ps11": exp_vals[0],
            "pt0": exp_vals[1],
            "ptm": exp_vals[2],
            "ptp": exp_vals[3],
            "ps02": exp_vals[4],
            "rx": exp_vals[5],
            "ry": exp_vals[6],
            "rz": exp_vals[7],
        }

    def _evolve_adiabatic_st(
        self, rho0, eps_start, tc_start, bm_start,
        eps_target, tc_target, bm_target,
        t_ramp_ns, t_hold_ns, phys, p,
        n_ramp=16, n_hold=20, ramp_out=True, calibrate_pi=False,
    ):
        """
        Piecewise-constant Lindblad evolution along a C² quintic smootherstep adiabatic ramp
        (log-space detuning in the (1,1) regime + linear V_BM / exponential t_c) to keep |S⟩
        in the instantaneous dressed ground state |S(ε(t))⟩ without diabatic |S*⟩ ringing.
        """
        f_dbz = phys["f_dbz_MHz"]
        _, _, J_tgt, _ = exchange_from_eps_tc(eps_target, tc_target)
        f_eff_tgt = float(np.hypot(float(J_tgt) / H_UEV_GHZ * 1e3, f_dbz))
        t_ramp = max(float(t_ramp_ns), 0.05)
        dt_r = t_ramp / max(n_ramp, 1)

        def _interp_pt(u, e0, e1, t0, t1, b0, b1):
            s = (u ** 3) * (10.0 + u * (-15.0 + 6.0 * u))
            if e0 < -1.0 and e1 < -1.0:
                ek = -abs(e0) * ((abs(e1) / abs(e0)) ** s)
            else:
                ek = e0 + (e1 - e0) * s
            t0_s = max(float(t0), 1e-6)
            tk = t0_s * ((max(float(t1), 1e-6) / t0_s) ** s)
            bk = b0 + (b1 - b0) * s
            return float(ek), float(tk), float(bk)

        phi_1 = 0.0
        if calibrate_pi:
            for k in range(n_ramp):
                ek, tk, _ = _interp_pt((k + 0.5) / n_ramp, eps_start, eps_target, tc_start, tc_target, bm_start, bm_target)
                _, _, Jk, _ = exchange_from_eps_tc(ek, tk)
                phi_1 += float(np.hypot(float(Jk) / H_UEV_GHZ * 1e3, f_dbz)) * dt_r * 1e-3
            t_hold_ns = max(0.05, (0.5 - (2.0 if ramp_out else 1.0) * phi_1) / max(f_eff_tgt, 1.0) * 1e3)
        else:
            t_hold_ns = max(float(t_hold_ns), 0.05)

        rho = rho0
        ps11, ps02, pt0, ptm, ptp = [], [], [], [], []
        rx, ry, rz = [], [], []
        eps_a, bm_a = [], []

        def _push(r_seg, ek, bk, skip_first=False):
            st = 1 if skip_first else 0
            ps11.extend(r_seg["ps11"][st:])
            ps02.extend(r_seg["ps02"][st:])
            pt0.extend(r_seg["pt0"][st:])
            ptm.extend(r_seg["ptm"][st:])
            ptp.extend(r_seg["ptp"][st:])
            rx.extend(r_seg["rx"][st:])
            ry.extend(r_seg["ry"][st:])
            rz.extend(r_seg["rz"][st:])
            n_add = len(r_seg["ps11"]) - st
            eps_a.extend([ek] * n_add)
            bm_a.extend([bk] * n_add)

        for k in range(n_ramp):
            ek, tk, bk = _interp_pt((k + 0.5) / n_ramp, eps_start, eps_target, tc_start, tc_target, bm_start, bm_target)
            r_seg = self._evolve_st(rho, dt_r, 2, ek, phys, p, include_dbz=True, tc_override=tk)
            _push(r_seg, ek, bk, skip_first=(k > 0))
            rho = r_seg["rho_end"]

        r_hold = self._evolve_st(rho, t_hold_ns, n_hold, eps_target, phys, p, include_dbz=True, tc_override=tc_target)
        _push(r_hold, float(eps_target), float(bm_target), skip_first=True)
        rho = r_hold["rho_end"]

        if ramp_out:
            for k in range(n_ramp):
                ek, tk, bk = _interp_pt((k + 0.5) / n_ramp, eps_target, eps_start, tc_target, tc_start, bm_target, bm_start)
                r_seg = self._evolve_st(rho, dt_r, 2, ek, phys, p, include_dbz=True, tc_override=tk)
                _push(r_seg, ek, bk, skip_first=True)
                rho = r_seg["rho_end"]

        return {
            "rho_end": rho,
            "ps11": np.asarray(ps11, dtype=np.float64),
            "ps02": np.asarray(ps02, dtype=np.float64),
            "pt0": np.asarray(pt0, dtype=np.float64),
            "ptm": np.asarray(ptm, dtype=np.float64),
            "ptp": np.asarray(ptp, dtype=np.float64),
            "rx": np.asarray(rx, dtype=np.float64),
            "ry": np.asarray(ry, dtype=np.float64),
            "rz": np.asarray(rz, dtype=np.float64),
            "eps_a": np.asarray(eps_a, dtype=np.float64),
            "bm_a": np.asarray(bm_a, dtype=np.float64),
            "t_hold_ns": t_hold_ns,
            "t_total_ns": t_hold_ns + (2.0 if ramp_out else 1.0) * t_ramp,
            "hold_ps02": np.asarray(r_hold["ps02"], dtype=np.float64),
        }

    def _mc_psb_shot(self, probs_in, phys, p, t_ro_us=25.0, dt_us=0.25, noise_std=0.032):
        """
        Real Gillespie single-shot Pauli Spin Blockade (PSB) readout trajectory!
        Projects onto {S(1,1), T0, T-, T+, S(0,2)} at ε_read > 0:
          - S(1,1) rapidly relaxes into S(0,2) (~0.08 µs) -> I_SET drops to ~0.22 nA!
          - Triplets T0, T-, T+ remain blockaded in (1,1) (~0.88 nA) until T1_ST relaxation occurs!
        """
        t_axis = np.arange(0.0, t_ro_us, dt_us)
        probs = np.clip(np.asarray(probs_in, dtype=np.float64), 0.0, 1.0)
        probs /= max(probs.sum(), 1e-12)
        state = int(np.random.choice(DIM_ST, p=probs))
        names = ["S", "T0", "T-", "T+", "S"]
        true_label = names[state]
        true_is_singlet = state in (IDX_S11, IDX_S02)

        # Charge transition & triplet relaxation rates (1/us)
        eps_ro = float(p["eps_read_uEV"])
        _, _, _, p_s02_ro = exchange_from_eps_tc(eps_ro, phys["t_c_uEV"])
        p_s02_ro = float(p_s02_ro)
        # Fast tunneling S(1,1) -> S(0,2) when ε_read > 0
        r_charge = 12.0 * p_s02_ro if eps_ro > 20.0 else 0.5 * p_s02_ro
        # Triplet relaxation to S(0,2) during readout (produces real PSB fidelity errors!)
        g_t1 = 1.0 / max(float(p["T1_st_us"]), 0.2)
        # When B0 ≈ 0, T-/T0/T+ mix rapidly into S if degenerate
        g_t1_eff = g_t1 if phys["E_Z_uEV"] >= 5.0 else g_t1 * 4.0

        t_cur = 0.0
        ps02_t = np.zeros_like(t_axis)
        p11_t = np.zeros_like(t_axis)
        pt_t = np.zeros_like(t_axis)
        for k, t0 in enumerate(t_axis):
            t1 = t0 + dt_us
            acc_s02 = 0.0
            acc_t = 0.0
            while t_cur < t1:
                if state == IDX_S11:
                    tr = [(r_charge, IDX_S02)] if r_charge > 1e-6 else []
                elif state in (IDX_T0, IDX_TM, IDX_TP):
                    tr = [(g_t1_eff, IDX_S02)]
                else:
                    # S(0,2) stays trapped in (0,2) during PSB readout
                    tr = []
                tot = sum(r for r, _ in tr)
                dt_ev = np.random.exponential(1.0 / tot) if tot > 1e-12 else 1e9
                seg = min(dt_ev, t1 - t_cur)
                if state == IDX_S02:
                    acc_s02 += seg
                elif state in (IDX_T0, IDX_TM, IDX_TP):
                    acc_t += seg
                t_cur += seg
                if dt_ev < (t1 - (t_cur - seg)) and tr:
                    state = tr[0][1]
            ps02_t[k] = acc_s02 / dt_us
            p11_t[k] = 1.0 - ps02_t[k]
            pt_t[k] = acc_t / dt_us

        i_trace = set_current_dqd(ps02_t, noise_std=noise_std, add_noise=True)
        # Integrate readout window after initial 0.8 µs charge settling
        i_mean = float(np.mean(i_trace[min(3, len(i_trace) - 1):]))
        det_triplet = bool(i_mean >= I_SET_THRESHOLD)
        return {
            "t_us": _r(t_axis, 2),
            "i_nA": _r(i_trace, 3),
            "ps02_t": _r(ps02_t, 3),
            "p11_t": _r(p11_t, 3),
            "pt_t": _r(pt_t, 3),
            "threshold": round(I_SET_THRESHOLD, 3),
            "i_mean": round(i_mean, 3),
            "true_state": true_label,
            "true_is_singlet": true_is_singlet,
            "detected_triplet": det_triplet,
            "detected_label": "T" if det_triplet else "S",
            "correct": bool((det_triplet and not true_is_singlet) or (not det_triplet and true_is_singlet)),
        }

    def _rho_probs(self):
        return [float(np.real(self.rho[i, i])) for i in range(DIM_ST)]

    def _bloch_st(self):
        """Effective S–T0 Bloch vector (rx, ry, rz) inside the {|S⟩, |T0⟩} logical subspace."""
        rx = float(np.real((self.rho * OP_SIGMA_X_ST).tr()))
        ry = float(np.real((self.rho * OP_SIGMA_Y_ST).tr()))
        rz = float(np.real((self.rho * OP_SIGMA_Z_ST).tr()))
        return round(rx, 4), round(ry, 4), round(rz, 4)

    def _scene_3d(self, p):
        v = dict(self.default_v)
        for k in ("ACC_RES", "B_RES", "BM", "P2", "ISO", "P_SET"):
            if k in v:
                v[k] = float(p[k])
        # Apply live detuning ε visually across P1 (-) and P2 (+)
        dv_tilt = float(p["eps_uEV"]) / 2200.0  # ~±0.14 V across ±300 µeV
        v["P1"] = v["P1"] - 0.5 * dv_tilt
        v["P2"] = v["P2"] + 0.5 * dv_tilt
        phi_xy = sum(v[n] * self.unit_phi_xy[n] for n in self.gate_names)
        U_xy, n_xy = self._apply_tf(-1000.0 * phi_xy, E_F=p["E_F_3d"])
        psi_dot1, psi_dot2, bridge_xy, x_d1, x_d2 = self._compute_clouds(self.x_disp, self.y_disp, U_xy, p["E_F_3d"])
        return U_xy, n_xy, psi_dot1, psi_dot2, bridge_xy, x_d1, x_d2, v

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

    def _append_hist(self, ps11, ps02, pt0, ptm, ptp, iset_arr=None):
        ps11 = np.asarray(ps11, dtype=np.float64)
        ps02 = np.asarray(ps02, dtype=np.float64)
        pt0 = np.asarray(pt0, dtype=np.float64)
        ptm = np.asarray(ptm, dtype=np.float64)
        ptp = np.asarray(ptp, dtype=np.float64)
        if iset_arr is None:
            if self.charge_state == "00":
                iset_arr = np.full_like(ps11, I_SET_00)
            else:
                n1 = ps11 + pt0 + ptm + ptp
                n2 = n1 + 2.0 * ps02
                iset_arr = set_current_from_occ(n1, n2, add_noise=False)
        else:
            iset_arr = np.asarray(iset_arr, dtype=np.float64)
        ts = np.linspace(self.t_cursor, self.t_cursor + 1.0, len(ps11))
        self.t_cursor += 1.0
        self.history["t"].extend(ts[1:].tolist())
        self.history["ps11"].extend(ps11[1:].tolist())
        self.history["ps02"].extend(ps02[1:].tolist())
        self.history["pt0"].extend(pt0[1:].tolist())
        self.history["ptm"].extend(ptm[1:].tolist())
        self.history["ptp"].extend(ptp[1:].tolist())
        self.history["iset"].extend(iset_arr[1:].tolist())
        if len(self.history["t"]) > 240:
            for k in self.history:
                self.history[k] = self.history[k][-240:]

    def _energy_diagram(self, phys):
        """Computes exact S & T energy levels across detuning ε ∈ [-500, +450] µeV."""
        eps_grid = np.linspace(-500.0, 450.0, 140)
        e_s, e_s_exc, J_grid, p_s02_grid = exchange_from_eps_tc(eps_grid, phys["t_c_uEV"])
        ez = phys["E_Z_uEV"]
        return {
            "eps_grid": _r(eps_grid, 1),
            "e_s": _r(e_s, 2),
            "e_s_exc": _r(e_s_exc, 2),
            "e_t0": _r(np.zeros_like(eps_grid), 2),
            "e_tm": _r(np.full_like(eps_grid, -ez), 2),
            "e_tp": _r(np.full_like(eps_grid, +ez), 2),
            "J_grid": _r(J_grid, 2),
            "p_s02_grid": _r(p_s02_grid, 3),
            "eps_stm": round(phys["eps_stm_uEV"], 1),
            "eps_now": round(float(self.params["eps_uEV"]), 1),
            "e_s_now": round(phys["e_s_now"], 2),
        }

    def _build_snapshot(self, p, anim=None, shot=None):
        phys = self.extract_physics(p)
        probs = self._rho_probs()
        p_s11, p_t0, p_tm, p_tp, p_s02 = probs
        p_s_tot = p_s11 + p_s02
        p_t_tot = p_t0 + p_tm + p_tp
        rx, ry, rz = self._bloch_st() if self.charge_state == "2e" else (0.0, 0.0, 0.0)

        # Dot 1 and Dot 2 electron densities for the 3D potential view:
        if self.charge_state == "00":
            d1_s = d1_t = d2_s = d2_t = 0.0
            i_set_now = I_SET_00
        else:
            d1_s = p_s11
            d1_t = p_t_tot
            d2_s = p_s11 + 2.0 * p_s02
            d2_t = p_t_tot
            n1_now = p_s11 + p_t_tot
            n2_now = n1_now + 2.0 * p_s02
            i_set_now = float(set_current_from_occ(n1_now, n2_now, add_noise=False))

        U_xy, n_xy, psi_dot1, psi_dot2, bridge_xy, _, _, v_3d = self._scene_3d(p)
        return {
            "params": p,
            "M_mag": round(self.M_mag, 2),
            "charge_state": self.charge_state,
            "stage": self.stage_label,
            "state_probs": {
                "ps11": round(p_s11, 4),
                "ps02": round(p_s02, 4),
                "ps": round(p_s_tot, 4),
                "pt0": round(p_t0, 4),
                "ptm": round(p_tm, 4),
                "ptp": round(p_tp, 4),
                "pt": round(p_t_tot, 4),
                "d1_s": round(d1_s, 4),
                "d1_t": round(d1_t, 4),
                "d2_s": round(d2_s, 4),
                "d2_t": round(d2_t, 4),
                "rx": rx, "ry": ry, "rz": rz,
            },
            "physics": {
                "Bz1_T": round(phys["Bz1"], 4),
                "Bx1_T": round(phys["Bx1"], 4),
                "E_Z_uEV": round(phys["E_Z_uEV"], 2),
                "dBz_raw_mT": round(phys["dBz_raw_mT"], 1),
                "dBz_eff_mT": round(phys["dBz_eff_mT"], 2),
                "dBz_uEV": round(phys["dBz_uEV"], 3),
                "f_dbz_MHz": round(phys["f_dbz_MHz"], 2),
                "pi_dbz_ns": round(phys["pi_dbz_ns"], 1),
                "t_c_uEV": round(phys["t_c_uEV"], 2),
                "J_uEV": round(phys["J_uEV"], 2),
                "J_MHz": round(phys["J_MHz"], 2),
                "J_ctrl_MHz": round(phys["J_ctrl_MHz"], 3),
                "J_park_MHz": round(phys["J_park_MHz"], 1),
                "J_j_MHz": round(phys["J_j_MHz"], 2),
                "pi_j_ns": round(phys["pi_j_ns"], 1),
                "f_eff_MHz": round(phys["f_eff_MHz"], 2),
                "p_s02_eq": round(phys["p_s02_eq"], 3),
                "p_s02_ro": round(phys["p_s02_ro"], 3),
                "eps_stm_uEV": round(phys["eps_stm_uEV"], 1),
                "psb_ready": phys["psb_ready"],
                "zeeman_ready": phys["zeeman_ready"],
                "i_set_now": round(i_set_now, 3),
            },
            "levels": self._energy_diagram(phys),
            "history": {k: _r(v, 4) for k, v in self.history.items()},
            "shot": shot if shot is not None else self.last_shot,
            "anim": anim,
            "scene_3d": {
                "U_xy": _r(U_xy, 1),
                "n_xy": _r(n_xy, 3),
                "psi_dot1": _r(psi_dot1, 3),
                "psi_dot2": _r(psi_dot2, 3),
                "bridge_xy": _r(bridge_xy, 3),
                "v": {k: round(float(val), 3) for k, val in v_3d.items()},
                "Bz_1d": _r(phys["Bz_1d"], 4),
                "Bx_1d": _r(phys["Bx_1d"], 4),
                "b_cones": self._b_cones_now(p["B0_T"]),
            },
        }

    def _pack_st_frames(self, n_frames, ps11_a, ps02_a, pt0_a, ptm_a, ptp_a, eps_a, dv_bm_a, label, kind,
                        shot_upto=None, dv_bres_a=None, bridge_a=None, d1_s_a=None, d2_s_a=None, iset_a=None,
                        rx_a=None, ry_a=None, rz_a=None):
        s = np.linspace(0.0, 1.0, n_frames)
        idx_src = np.linspace(0.0, 1.0, len(ps11_a))
        ps11 = np.interp(s, idx_src, ps11_a)
        ps02 = np.interp(s, idx_src, ps02_a)
        pt0 = np.interp(s, idx_src, pt0_a)
        ptm = np.interp(s, idx_src, ptm_a)
        ptp = np.interp(s, idx_src, ptp_a)
        pt = pt0 + ptm + ptp
        eps_f = np.interp(s, np.linspace(0.0, 1.0, len(eps_a)), eps_a)
        dv_bm = np.interp(s, np.linspace(0.0, 1.0, len(dv_bm_a)), dv_bm_a)
        dv_bres = np.interp(s, np.linspace(0.0, 1.0, len(dv_bres_a)), dv_bres_a) if dv_bres_a is not None else np.zeros(n_frames)
        bridge = np.interp(s, np.linspace(0.0, 1.0, len(bridge_a)), bridge_a) if bridge_a is not None else np.zeros(n_frames)
        d1_s = np.interp(s, np.linspace(0.0, 1.0, len(d1_s_a)), d1_s_a) if d1_s_a is not None else ps11
        d2_s = np.interp(s, np.linspace(0.0, 1.0, len(d2_s_a)), d2_s_a) if d2_s_a is not None else (ps11 + 1.85 * ps02)
        rx = np.interp(s, np.linspace(0.0, 1.0, len(rx_a)), rx_a) if rx_a is not None else np.zeros(n_frames)
        ry = np.interp(s, np.linspace(0.0, 1.0, len(ry_a)), ry_a) if ry_a is not None else np.zeros(n_frames)
        rz = np.interp(s, np.linspace(0.0, 1.0, len(rz_a)), rz_a) if rz_a is not None else (ps11 - pt0)
        if iset_a is not None:
            iset_f = np.interp(s, np.linspace(0.0, 1.0, len(iset_a)), iset_a)
        else:
            n1 = np.maximum(0.0, d1_s + pt)
            n2 = np.maximum(0.0, d2_s + pt)
            iset_f = set_current_from_occ(n1, n2, add_noise=False)
        dv_tilt = eps_f / 2200.0
        return {
            "kind": kind,
            "label": label,
            "ps11": _r(ps11, 3),
            "ps02": _r(ps02, 3),
            "pt0": _r(pt0, 3),
            "ptm": _r(ptm, 3),
            "ptp": _r(ptp, 3),
            "pt": _r(pt, 3),
            "rx": _r(rx, 3),
            "ry": _r(ry, 3),
            "rz": _r(rz, 3),
            "d1_s": _r(d1_s, 3),
            "d2_s": _r(d2_s, 3),
            "bridge": _r(bridge, 3),
            "iset": _r(iset_f, 3),
            "eps_trace": _r(eps_f, 1),
            "dv_p1": _r(-0.5 * dv_tilt, 3),
            "dv_p2": _r(+0.5 * dv_tilt, 3),
            "dv_bm": _r(dv_bm, 3),
            "dv_bres": _r(dv_bres, 3),
            "shot_frac": _r(shot_upto, 3) if shot_upto is not None else None,
        }

    def _build_sequential_load_2e(self, eps_ro):
        """
        Physical 4-stage sequential 2-electron loading from the 2DEG reservoir into |S(0,2)⟩:
          1. (0,0) -> (1,0): B_RES opens, P1 dips -> e- #1 tunnels into Dot 1 (WKB bridge!)
          2. (1,0) -> (0,1): BM opens, P1 up / P2 down -> e- #1 shuttles to Dot 2
          3. (0,1) -> (1,1): B_RES opens, P1 dips -> e- #2 tunnels into Dot 1 (WKB bridge!)
          4. (1,1) -> (0,2): ε pulses to +ε_PSB, BM opens -> e- #2 joins e- #1 in Dot 2 as |S(0,2)⟩
        """
        n_seg = 12
        s = np.linspace(0.0, 1.0, n_seg)
        env = np.sin(np.pi * s)
        z = np.zeros(n_seg)

        # Dot occupancies (d1, d2) through all 4 stages
        d1 = np.concatenate([s, 1.0 - s, s, 1.0 - s])
        d2 = np.concatenate([z, s, np.ones(n_seg), 1.0 + s])
        # Gate pulses (B_RES opens on stages 1 & 3; BM opens on stages 2 & 4; ε tilts)
        dv_bres = np.concatenate([0.24 * env, z, 0.24 * env, z])
        dv_bm = np.concatenate([z, 0.20 * env, z, 0.14 * env])
        bridge = np.concatenate([0.95 * env, z, 0.95 * env, z])
        eps_tr = np.concatenate([
            np.full(n_seg, -120.0),
            np.linspace(-120.0, +160.0, n_seg),
            np.linspace(+160.0, -140.0, n_seg),
            np.linspace(-140.0, eps_ro, n_seg),
        ])
        ps11 = np.concatenate([z, z, s, 1.0 - s])
        ps02 = np.concatenate([z, z, z, s])
        iset = set_current_from_occ(d1, d2, add_noise=False)
        return d1, d2, dv_bres, dv_bm, bridge, eps_tr, ps11, ps02, iset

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

            if kind in ("empty", "reset"):
                self.charge_state = "00"
                self.rho = 0.0 * P_S02
                self.params["eps_uEV"] = 0.0
                self.stage_label = "NO B_z · EMPTY (0,0)" if phys["E_Z_uEV"] < 5.0 else "EMPTY (0,0)"
                self.t_cursor = 0.0
                self.history = {"t": [0.0], "ps11": [0.0], "ps02": [0.0], "pt0": [0.0], "ptm": [0.0], "ptp": [0.0], "iset": [I_SET_00]}
                self.last_shot = None

            elif kind in ("mag_on", "mag_off"):
                b_start = float(p["B0_T"])
                m_start = float(self.M_mag)
                cs_tag = "EMPTY (0,0)" if self.charge_state == "00" else self.stage_label.split(" · ")[-1]
                if kind == "mag_on":
                    b_target = 0.35 if abs(b_start) < 0.10 else b_start
                    m_target = 1.0 if b_target >= 0 else -1.0
                    lbl = f"MAGNET RAMP ON: B0 {b_start:+.2f} → {b_target:+.2f} T · T− & T+ split from T0! Co ΔB_z enables S ↔ T0!"
                    self.stage_label = f"B_z ON · {cs_tag}"
                else:
                    b_target = 0.0
                    m_target = 0.0
                    lbl = f"MAGNET OFF: B0 {b_start:+.2f} → 0.00 T · T−, T0, T+ collapse to degeneracy!"
                    self.stage_label = "NO B_z · EMPTY (0,0)" if self.charge_state == "00" else "NO B_z · DEGENERATE"

                self.params["B0_T"] = b_target
                self.M_mag = m_target
                p = dict(self.params)
                N = 34
                s = np.linspace(0.0, 1.0, N)
                smooth = 0.5 * (1.0 - np.cos(np.pi * s))
                b_arr = b_start + (b_target - b_start) * smooth
                if kind == "mag_on":
                    m_arr = m_start + (m_target - m_start) * (0.5 * (1.0 + np.tanh((np.abs(b_arr) - 0.17) / 0.035)))
                    m_arr[-1] = m_target
                else:
                    m_arr = m_start * (1.0 - smooth)
                    m_arr[-1] = 0.0

                g1 = 1.998 + 0.008 * np.tanh((self.dot1_x0 + 110.0) / 35.0) - 0.015
                g2 = 1.998 + 0.008 * np.tanh((self.dot2_x0 + 110.0) / 35.0) - 0.015
                g_avg = 0.5 * (g1 + g2)
                bz_u1 = float(np.interp(self.dot1_x0, self.x3d, self.Bz_unit_1d))
                bx_u1 = float(np.interp(self.dot1_x0, self.x3d, self.Bx_unit_1d))
                bz_u2 = float(np.interp(self.dot2_x0, self.x3d, self.Bz_unit_1d))
                bx_u2 = float(np.interp(self.dot2_x0, self.x3d, self.Bx_unit_1d))
                b_avg_arr = 0.5 * (np.hypot(b_arr + m_arr * bz_u1, m_arr * bx_u1) + np.hypot(b_arr + m_arr * bz_u2, m_arr * bx_u2))
                ez_arr = g_avg * MU_B_UEV_T * b_avg_arr
                dbz_eff_arr = m_arr * (bz_u1 - bz_u2) * float(p["dBz_scale"]) * 1e3
                fdbz_arr = np.abs(g_avg * MU_B_UEV_T * dbz_eff_arr * 1e-3) / H_UEV_GHZ * 1e3

                pr = self._rho_probs()
                d_zero = np.zeros(N) if self.charge_state == "00" else None
                iset_m = np.full(N, I_SET_00) if self.charge_state == "00" else None
                anim = self._pack_st_frames(
                    N, np.full(N, pr[0]), np.full(N, pr[4]), np.full(N, pr[1]),
                    np.full(N, pr[2]), np.full(N, pr[3]),
                    np.full(N, p["eps_uEV"]), np.zeros(N), lbl, "magnet",
                    d1_s_a=d_zero, d2_s_a=d_zero, iset_a=iset_m,
                )
                anim["b0_trace"] = _r(b_arr, 3)
                anim["m_trace"] = _r(m_arr, 3)
                anim["ez_trace"] = _r(ez_arr, 2)
                anim["dbz_trace"] = _r(dbz_eff_arr, 2)
                anim["fdbz_trace"] = _r(fdbz_arr, 2)

            elif kind == "init_s":
                eps_prev = float(p["eps_uEV"])
                eps_ro = float(p["eps_read_uEV"])
                self.params["eps_uEV"] = eps_ro
                p = dict(self.params)
                phys = self.extract_physics(p)
                if self.charge_state == "00":
                    # Sequential 2-electron load from 2DEG reservoir: (0,0) -> (1,0) -> (0,1) -> (1,1) -> |S(0,2)⟩!
                    d1, d2, dv_bres, dv_bm, bridge, eps_tr, ps11, ps02, iset = self._build_sequential_load_2e(eps_ro)
                    self.charge_state = "2e"
                    self.rho = P_S02.copy()
                    self.stage_label = "LOADED |S(0,2)⟩ (2e⁻)"
                    z_tr = np.zeros_like(ps11)
                    self._append_hist(ps11, ps02, z_tr, z_tr, z_tr, iset_arr=iset)
                    anim = self._pack_st_frames(
                        len(d1), ps11, ps02, z_tr, z_tr, z_tr,
                        eps_tr, dv_bm,
                        "LOAD 2e⁻ → |S(0,2)⟩: 1. e⁻#1→D1 (1,0) → 2. Shuttle→D2 (0,1) → 3. e⁻#2→D1 (1,1) → 4. ε>+ε_PSB |S(0,2)⟩!",
                        "load_2e", dv_bres_a=dv_bres, bridge_a=bridge, d1_s_a=d1, d2_s_a=d2, iset_a=iset,
                    )
                else:
                    # Already 2 electrons loaded -> re-initialize directly into |S(0,2)⟩
                    r = self._evolve_st(self.rho, 600.0, 32, eps_ro, phys, p, include_dbz=False)
                    self.rho = P_S02.copy()
                    self.stage_label = "INIT |S(0,2)⟩"
                    ps02_r = np.linspace(float(r["ps02"][0]), 1.0, 32)
                    self._append_hist(r["ps11"], ps02_r, r["pt0"], r["ptm"], r["ptp"])
                    N = 30
                    eps_tr = np.linspace(eps_prev, eps_ro, N)
                    anim = self._pack_st_frames(
                        N, r["ps11"], ps02_r, r["pt0"], r["ptm"], r["ptp"],
                        eps_tr, 0.04 * np.sin(np.pi * np.linspace(0, 1, N)),
                        f"RE-INIT |S(0,2)⟩: ε pulsed to +{eps_ro:.0f} µeV → both electrons reset to Dot 2 singlet!",
                        "init_s",
                    )

            elif kind in ("sep_s", "dbz_pulse", "rx2_gate", "z_gate", "j_pulse", "st_minus", "psb_readout") and self.charge_state == "00":
                # Honest guard: cannot manipulate or PSB-read an empty (0,0) double dot!
                N = 10
                anim = self._pack_st_frames(
                    N, np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N),
                    np.full(N, p["eps_uEV"]), np.zeros(N),
                    "[EMPTY (0,0)!] Click 'Load 2e⁻ → |S(0,2)⟩' first to load 2 electrons from the reservoir.",
                    "empty_warn", d1_s_a=np.zeros(N), d2_s_a=np.zeros(N), iset_a=np.full(N, I_SET_00),
                )

            elif kind == "sep_s":
                # Separate |S(0,2)⟩ → |S(1,1)⟩ rapidly into (1,1) (fast enough to skip S–T- crossing!)
                eps_prev = float(p["eps_uEV"])
                eps_ctrl = float(p["eps_ctrl_uEV"])
                self.params["eps_uEV"] = eps_ctrl
                p = dict(self.params)
                phys = self.extract_physics(p)
                ket_s11 = self._ground_singlet_ket(eps_ctrl, phys["t_c_uEV"])
                N = 30
                s = np.linspace(0.0, 1.0, N)
                eps_tr = eps_prev + (eps_ctrl - eps_prev) * s
                # Show realistic charge transfer from |S(0,2)⟩ to |S(1,1)⟩ across ε = 0
                _, _, _, p_s02_tr = exchange_from_eps_tc(eps_tr, phys["t_c_uEV"])
                pr_in = self._rho_probs()
                w_s = pr_in[IDX_S11] + pr_in[IDX_S02]
                ps11_tr = w_s * (1.0 - p_s02_tr)
                ps02_tr = w_s * p_s02_tr
                pt0_tr = np.full(N, pr_in[IDX_T0])
                ptm_tr = np.full(N, pr_in[IDX_TM])
                ptp_tr = np.full(N, pr_in[IDX_TP])
                self.rho = (w_s * (ket_s11 * ket_s11.dag())
                            + pr_in[IDX_T0] * P_T0
                            + pr_in[IDX_TM] * P_TM
                            + pr_in[IDX_TP] * P_TP)
                self.stage_label = f"SEPARATED |S(1,1)⟩ (ε={eps_ctrl:.0f} µeV)"
                self._append_hist(ps11_tr, ps02_tr, pt0_tr, ptm_tr, ptp_tr)
                anim = self._pack_st_frames(
                    N, ps11_tr, ps02_tr, pt0_tr, ptm_tr, ptp_tr,
                    eps_tr, 0.14 * np.sin(np.pi * s),
                    f"SEPARATE → |S(1,1)⟩: ε swept {eps_prev:.0f} → {eps_ctrl:.0f} µeV across avoided crossing (1 electron returns to Dot 1)!",
                    "sep_s",
                )

            elif kind == "init_st_mix":
                # Load 2 electrons into unpolarized (1,1) spin mix: 25% each of S, T0, T-, T+
                eps_ctrl = float(p["eps_ctrl_uEV"])
                self.params["eps_uEV"] = eps_ctrl
                self.charge_state = "2e"
                self.rho = 0.25 * (P_S11 + P_T0 + P_TM + P_TP)
                self.stage_label = "MIXED (1,1): 25% S · 75% T"
                self._append_hist(np.full(12, 0.25), np.zeros(12), np.full(12, 0.25), np.full(12, 0.25), np.full(12, 0.25))
                N = 20
                anim = self._pack_st_frames(
                    N, np.full(N, 0.25), np.zeros(N), np.full(N, 0.25), np.full(N, 0.25), np.full(N, 0.25),
                    np.full(N, eps_ctrl), np.zeros(N),
                    "LOADED UNPOLARIZED (1,1) MIX: 25% |S⟩, 25% |T0⟩, 25% |T−⟩, 25% |T+⟩ — click PSB Readout to see contrast!",
                    "init_mix",
                )

            elif kind in ("dbz_pulse", "rx2_gate"):
                # Textbook hardware S–T0 X-gate / Rx(π/2) pulse:
                #   1. Drop from high-J park (ε_park = -15 µeV, BM +0.10 V) where J >> f_ΔBz
                #   2. Drop to J ≈ 0 (ε_ctrl = -400 µeV, BM -0.16 V -> t_c ≈ 0.27 µeV, J_ctrl < 0.1 MHz!)
                #   3. Immediately jump back to high-J park (ε_park = -15 µeV, BM +0.10 V -> J_park >> f_ΔBz)
                is_rx2 = (kind == "rx2_gate")
                eps_ctrl = float(p["eps_ctrl_uEV"])
                eps_park = float(phys["eps_park_uEV"])
                if is_rx2:
                    t_ns = max(0.5 * phys["pi_dbz_ns"], 1.0) if phys["pi_dbz_ns"] > 1.0 else max(0.5 * float(p["t_dbz_ns"]), 1.0)
                else:
                    t_ns = max(float(p["t_dbz_ns"]), 1.0)
                self.params["eps_uEV"] = eps_park
                p = dict(self.params)
                phys = self.extract_physics(p)
                r = self._evolve_st(self.rho, t_ns, 36, eps_ctrl, phys, p, include_dbz=True, tc_override=phys["t_c_xgate_uEV"])
                self.rho = r["rho_end"]
                p_s_end = float(r["ps11"][-1] + r["ps02"][-1])
                p_t0_end = float(r["pt0"][-1])
                gate_lbl = "Rx(π/2)" if is_rx2 else "X-GATE"
                self.stage_label = f"{gate_lbl} ({t_ns:.1f} ns) · J-PARK"
                self._append_hist(r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"])
                n_edge = 5
                n_mid = 30
                N = n_edge + n_mid + n_edge
                eps_box = np.concatenate([np.full(n_edge, eps_park), np.full(n_mid, eps_ctrl), np.full(n_edge, eps_park)])
                bm_box = np.concatenate([np.full(n_edge, +0.10), np.full(n_mid, -0.16), np.full(n_edge, +0.10)])
                s_mid = np.linspace(0.0, 1.0, n_mid)
                s_src = np.linspace(0.0, 1.0, len(r["ps11"]))
                def _pad(arr):
                    a = np.asarray(arr, dtype=np.float64)
                    return np.concatenate([np.full(n_edge, a[0]), np.interp(s_mid, s_src, a), np.full(n_edge, a[-1])])
                pi_c = phys["pi_dbz_ns"]
                rot_deg = 180.0 * (t_ns / pi_c) if pi_c > 0 else 0.0
                anim = self._pack_st_frames(
                    N, _pad(r["ps11"]), _pad(r["ps02"]), _pad(r["pt0"]), _pad(r["ptm"]), _pad(r["ptp"]),
                    eps_box, bm_box,
                    f"{gate_lbl} ({t_ns:.1f} ns ≈ {rot_deg:.0f}°): J≈{phys['J_ctrl_MHz']:.2f} MHz during rot → parked at J={phys['J_park_MHz']:.0f} MHz! P(S)={p_s_end:.2f}, P(T0)={p_t0_end:.2f}",
                    "dbz_pulse", rx_a=_pad(r["rx"]), ry_a=_pad(r["ry"]), rz_a=_pad(r["rz"]),
                )

            elif kind == "z_gate":
                # Physical Exchange Z(π) gate with C² adiabatic edge ramps into ε = -25 µeV, BM +0.10 V:
                # ramps smoothly from (1,1) so |S⟩ tracks the dressed ground state instead of ringing into |S*⟩.
                eps_ctrl = float(p["eps_ctrl_uEV"])
                eps_z = -25.0
                tc_z = phys["t_c_park_uEV"]
                _, _, J_z_uEV, _ = exchange_from_eps_tc(eps_z, tc_z)
                f_jz = float(J_z_uEV) / H_UEV_GHZ * 1e3
                self.params["eps_uEV"] = float(phys["eps_park_uEV"])
                p = dict(self.params)
                phys = self.extract_physics(p)
                r = self._evolve_adiabatic_st(
                    self.rho, eps_ctrl, phys["t_c_xgate_uEV"], -0.16,
                    eps_z, tc_z, +0.10,
                    t_ramp_ns=0.65, t_hold_ns=0.0, phys=phys, p=p,
                    n_ramp=16, n_hold=20, ramp_out=True, calibrate_pi=True,
                )
                self.rho = r["rho_end"]
                self.stage_label = f"Z(π) ({r['t_total_ns']:.2f} ns, J={f_jz:.0f} MHz)"
                self._append_hist(r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"])
                N = len(r["ps11"])
                anim = self._pack_st_frames(
                    N, r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"],
                    r["eps_a"], r["bm_a"],
                    f"EXCHANGE Z(π) GATE (adiabatic {r['t_hold_ns']:.2f} ns hold + 0.65 ns C² ramps @ ε={eps_z:.0f} µeV, J={f_jz:.0f} MHz ≫ f_ΔBz): 180° phase flip on S–T0 equator!",
                    "j_pulse", rx_a=r["rx"], ry_a=r["ry"], rz_a=r["rz"],
                )

            elif kind == "j_pulse":
                # Exchange J(ε) Z-rotation with C² adiabatic edge ramps into ε_j so S(1,1)↔S(0,2) stays smooth.
                eps_ctrl = float(p["eps_ctrl_uEV"])
                eps_j = float(p["eps_j_uEV"])
                t_ns = max(float(p["t_j_ns"]), 2.0)
                t_ramp = min(0.65, max(0.30, 0.25 * t_ns))
                self.params["eps_uEV"] = eps_j
                p = dict(self.params)
                phys = self.extract_physics(p)
                r = self._evolve_adiabatic_st(
                    self.rho, eps_ctrl, phys["t_c_xgate_uEV"], -0.16,
                    eps_j, phys["t_c_uEV"], 0.0,
                    t_ramp_ns=t_ramp, t_hold_ns=t_ns, phys=phys, p=p,
                    n_ramp=14, n_hold=22, ramp_out=True, calibrate_pi=False,
                )
                self.rho = r["rho_end"]
                self.stage_label = f"J(ε) PULSE ({t_ns:.0f} ns, J={phys['J_MHz']:.1f} MHz)"
                self._append_hist(r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"])
                N = len(r["ps11"])
                anim = self._pack_st_frames(
                    N, r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"],
                    r["eps_a"], r["bm_a"],
                    f"EXCHANGE J(ε) Z-ROT (adiabatic {t_ns:.0f} ns hold + {t_ramp:.2f} ns C² ramps @ ε={eps_j:.0f} µeV): J={phys['J_MHz']:.1f} MHz rotates phase on S–T0 equator!",
                    "j_pulse", rx_a=r["rx"], ry_a=r["ry"], rz_a=r["rz"],
                )

            elif kind == "st_minus":
                # Park detuning RIGHT AT the S–T- avoided crossing where J(ε) = E_Z!
                eps_prev = float(p["eps_uEV"])
                eps_stm = float(np.clip(phys["eps_stm_uEV"], -300.0, 350.0))
                self.params["eps_uEV"] = eps_stm
                p = dict(self.params)
                phys = self.extract_physics(p)
                r = self._evolve_st(self.rho, 240.0, 38, eps_stm, phys, p, include_dbz=True)
                self.rho = r["rho_end"]
                ptm_end = float(r["ptm"][-1])
                self.stage_label = f"S–T− CROSSING (P(T−)={ptm_end:.2f})"
                self._append_hist(r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"])
                N = 36
                eps_tr = np.linspace(eps_prev, eps_stm, N)
                anim = self._pack_st_frames(
                    N, r["ps11"], r["ps02"], r["pt0"], r["ptm"], r["ptp"],
                    eps_tr, 0.08 * np.sin(np.pi * np.linspace(0, 1, N)),
                    f"S–T− CROSSING (ε={eps_stm:+.1f} µeV, J≈E_Z={phys['E_Z_uEV']:.1f} µeV): ΔB_x mixes |S⟩ ↔ |T−⟩ (P(T−)={ptm_end:.2f})!",
                    "st_minus", rx_a=r["rx"], ry_a=r["ry"], rz_a=r["rz"],
                )

            elif kind == "psb_readout":
                # Pauli Spin Blockade (PSB) readout: pulse ε -> ε_read > 0!
                eps_prev = float(p["eps_uEV"])
                eps_ro = float(p["eps_read_uEV"])
                self.params["eps_uEV"] = eps_ro
                p = dict(self.params)
                phys = self.extract_physics(p)
                probs_in = self._rho_probs()
                shot = self._mc_psb_shot(probs_in, phys, p, t_ro_us=25.0, dt_us=0.25)
                self.last_shot = shot
                r = self._evolve_st(self.rho, 250.0, 32, eps_ro, phys, p, include_dbz=False)
                self.rho = r["rho_end"]
                N = 40
                t_f = np.linspace(0.0, 1.0, N)
                ps02_a = np.asarray(shot["ps02_t"], dtype=np.float64)
                p11_a = np.asarray(shot["p11_t"], dtype=np.float64)
                pt_a = np.asarray(shot["pt_t"], dtype=np.float64)
                eps_tr = eps_prev + (eps_ro - eps_prev) * np.minimum(1.0, t_f / 0.14)
                self._append_hist(
                    np.interp(t_f, np.linspace(0, 1, len(p11_a)), np.maximum(0.0, p11_a - pt_a)),
                    np.interp(t_f, np.linspace(0, 1, len(ps02_a)), ps02_a),
                    np.interp(t_f, np.linspace(0, 1, len(pt_a)), pt_a),
                    np.zeros(N), np.zeros(N),
                )
                self.stage_label = f"PSB RO: {shot['detected_label']} (true {shot['true_state']})"
                if shot["detected_triplet"]:
                    lbl = f"PSB BLOCKADED → TRIPLET |{shot['true_state']}⟩: electron stays in Dot 1, I_SET HIGH ({shot['i_mean']:.2f} nA)!"
                else:
                    lbl = f"PSB UNBLOCKED → SINGLET |S(0,2)⟩ (true {shot['true_state']}): tunnels to Dot 2, I_SET LOW ({shot['i_mean']:.2f} nA)!"
                anim = self._pack_st_frames(
                    N, np.maximum(0.0, p11_a - pt_a), ps02_a, pt_a, np.zeros(len(pt_a)), np.zeros(len(pt_a)),
                    eps_tr, 0.10 * np.sin(np.pi * t_f), lbl, "psb_readout", shot_upto=t_f,
                )

            elif kind == "full":
                # Full textbook S–T0 sequence starting from EMPTY (0,0):
                # 1. Load 2e- sequentially -> |S(0,2)⟩  2. Separate -> |S(1,1)⟩  3. ΔB_z(π)  4. PSB Readout!
                eps_ro = float(p["eps_read_uEV"])
                eps_ctrl = float(p["eps_ctrl_uEV"])
                t_pi = phys["pi_dbz_ns"] if phys["pi_dbz_ns"] > 2.0 else float(p["t_dbz_ns"])
                t_pi = min(t_pi, 300.0)
                self.params["eps_uEV"] = eps_ro
                self.charge_state = "2e"
                p = dict(self.params)
                phys = self.extract_physics(p)
                self.t_cursor = 0.0
                self.history = {"t": [0.0], "ps11": [0.0], "ps02": [0.0], "pt0": [0.0], "ptm": [0.0], "ptp": [0.0], "iset": [I_SET_00]}

                # Stage 0: Sequential 2e- load (0,0)->(1,0)->(0,1)->(1,1)->(0,2)
                d1_0, d2_0, dv_br0, dv_bm0, br0, eps0, ps11_0, ps02_0, iset0 = self._build_sequential_load_2e(eps_ro)
                z0 = np.zeros_like(ps11_0)
                self._append_hist(ps11_0, ps02_0, z0, z0, z0, iset_arr=iset0)
                # Stage 1: Separate |S(0,2)⟩ -> |S(1,1)⟩
                n1 = 10
                eps1 = np.linspace(eps_ro, eps_ctrl, n1)
                _, _, _, ps02_1 = exchange_from_eps_tc(eps1, phys["t_c_uEV"])
                ps11_1 = 1.0 - ps02_1
                self._append_hist(ps11_1, ps02_1, np.zeros(n1), np.zeros(n1), np.zeros(n1))
                # Stage 2: Pure J≈0 ΔB_z π-pulse (BM pinched -0.16 V)
                ket_s11 = self._ground_singlet_ket(eps_ctrl, phys["t_c_xgate_uEV"])
                s2 = self._evolve_st(ket_s11 * ket_s11.dag(), t_pi, 18, eps_ctrl, phys, p, include_dbz=True, tc_override=phys["t_c_xgate_uEV"])
                self._append_hist(s2["ps11"], s2["ps02"], s2["pt0"], s2["ptm"], s2["ptp"])
                # Stage 3: PSB readout shot
                probs_post = [float(np.real(s2["rho_end"][i, i])) for i in range(DIM_ST)]
                shot = self._mc_psb_shot(probs_post, phys, p, t_ro_us=25.0, dt_us=0.25)
                self.last_shot = shot
                r3 = self._evolve_st(s2["rho_end"], 250.0, 18, eps_ro, phys, p, include_dbz=False)
                self.rho = r3["rho_end"]
                n3 = 18
                t3 = np.linspace(0, 1, n3)
                ps02_3 = np.interp(t3, np.linspace(0, 1, len(shot["ps02_t"])), shot["ps02_t"])
                p11_3 = np.interp(t3, np.linspace(0, 1, len(shot["p11_t"])), shot["p11_t"])
                pt_3 = np.interp(t3, np.linspace(0, 1, len(shot["pt_t"])), shot["pt_t"])
                ps11_3 = np.maximum(0.0, p11_3 - pt_3)
                self._append_hist(ps11_3, ps02_3, pt_3, np.zeros(n3), np.zeros(n3))
                self.stage_label = f"FULL S–T0: {shot['detected_label']} (true {shot['true_state']})"

                ps11_all = np.concatenate([ps11_0, ps11_1, s2["ps11"], ps11_3])
                ps02_all = np.concatenate([ps02_0, ps02_1, s2["ps02"], ps02_3])
                pt0_all = np.concatenate([z0, np.zeros(n1), s2["pt0"], pt_3])
                ptm_all = np.concatenate([z0, np.zeros(n1), s2["ptm"], np.zeros(n3)])
                ptp_all = np.concatenate([z0, np.zeros(n1), s2["ptp"], np.zeros(n3)])
                eps_all = np.concatenate([eps0, eps1, np.full(18, eps_ctrl), np.full(n3, eps_ro)])
                sf_all = np.concatenate([np.zeros(len(ps11_0) + n1 + 18), t3])
                bm_all = np.concatenate([dv_bm0, 0.12 * np.sin(np.pi * np.linspace(0, 1, n1)), np.zeros(18), 0.08 * np.sin(np.pi * t3)])
                br_all = np.concatenate([dv_br0, np.zeros(n1 + 18 + n3)])
                bridge_all = np.concatenate([br0, np.zeros(n1 + 18 + n3)])
                d1_all = np.concatenate([d1_0, ps11_1, s2["ps11"], ps11_3])
                d2_all = np.concatenate([d2_0, ps11_1 + 1.85 * ps02_1, s2["ps11"] + 1.85 * s2["ps02"], ps11_3 + 1.85 * ps02_3])
                iset_all = np.concatenate([iset0, set_current_dqd(ps02_1, add_noise=False), set_current_dqd(s2["ps02"], add_noise=False), set_current_dqd(ps02_3, add_noise=False)])
                rx_all = np.concatenate([z0, np.zeros(n1), s2["rx"], np.zeros(n3)])
                ry_all = np.concatenate([z0, np.zeros(n1), s2["ry"], np.zeros(n3)])
                rz_all = np.concatenate([z0, ps11_1, s2["rz"], ps11_3 - pt_3])
                anim = self._pack_st_frames(
                    len(ps11_all), ps11_all, ps02_all, pt0_all, ptm_all, ptp_all, eps_all, bm_all,
                    f"FULL S–T0 SEQ: Load 2e⁻→|S(0,2)⟩ → Sep |S(1,1)⟩ → ΔB_z({t_pi:.0f} ns) → PSB ({shot['detected_label']}, true {shot['true_state']})",
                    "full", shot_upto=sf_all, dv_bres_a=br_all, bridge_a=bridge_all, d1_s_a=d1_all, d2_s_a=d2_all, iset_a=iset_all,
                    rx_a=rx_all, ry_a=ry_all, rz_a=rz_all,
                )

            if anim is not None and kind not in ("mag_on", "mag_off") and phys["E_Z_uEV"] < 5.0:
                anim["label"] = "[NO B_z: T−/T0/T+ degenerate!] " + anim["label"]
            return self._build_snapshot(p, anim=anim, shot=shot)

    def run_exp_point(self, mode, value, shots=24, updates=None):
        """
        Executes ONE live S–T0 experimental sweep point with real PSB Monte Carlo readout:
          - mode='dbz' : Init |S(1,1)⟩ → evolve under ΔB_z for τ = value ns → PSB readout
          - mode='josc': Exchange Ramsey: Init |S(1,1)⟩ → ΔB_z(π/2) → J(ε_j) for τ = value ns → ΔB_z(π/2) → PSB readout
        """
        with self.lock:
            if updates:
                for k, val in updates.items():
                    if k in self.params:
                        self.params[k] = float(val)
            p = dict(self.params)
            self._update_hysteresis(p["B0_T"])
            phys = self.extract_physics(p)
            eps_ctrl = float(p["eps_ctrl_uEV"])
            eps_j = float(p["eps_j_uEV"])
            tau_ns = max(float(value), 0.0)

            ket_s11 = self._ground_singlet_ket(eps_ctrl, phys["t_c_uEV"])
            rho_init = ket_s11 * ket_s11.dag()

            if mode == "josc":
                t_half = max(0.5 * phys["pi_dbz_ns"], 2.0) if phys["pi_dbz_ns"] > 1.0 else 16.0
                s1 = self._evolve_st(rho_init, t_half, 10, eps_ctrl, phys, p, include_dbz=True, tc_override=phys["t_c_xgate_uEV"])
                s2 = self._evolve_st(s1["rho_end"], max(tau_ns, 0.5), 14, eps_j, phys, p, include_dbz=True)
                s3 = self._evolve_st(s2["rho_end"], t_half, 10, eps_ctrl, phys, p, include_dbz=True, tc_override=phys["t_c_xgate_uEV"])
                rho_post = s3["rho_end"]
                self.params["eps_uEV"] = eps_j
                self.stage_label = f"J-RAMSEY τ={tau_ns:.0f}ns"
                self._append_hist(s2["ps11"], s2["ps02"], s2["pt0"], s2["ptm"], s2["ptp"])
            else:
                s1 = self._evolve_st(rho_init, max(tau_ns, 0.5), 16, eps_ctrl, phys, p, include_dbz=True, tc_override=phys["t_c_xgate_uEV"])
                rho_post = s1["rho_end"]
                self.params["eps_uEV"] = float(phys["eps_park_uEV"])
                self.stage_label = f"ΔB_z OSC τ={tau_ns:.0f}ns"
                self._append_hist(s1["ps11"], s1["ps02"], s1["pt0"], s1["ptm"], s1["ptp"])

            probs_post = [float(np.real(rho_post[i, i])) for i in range(DIM_ST)]
            p_t_ideal = probs_post[IDX_T0] + probs_post[IDX_TM] + probs_post[IDX_TP]
            p_s_ideal = probs_post[IDX_S11] + probs_post[IDX_S02]

            hits_t = 0
            last_shot = None
            for _ in range(shots):
                sh = self._mc_psb_shot(probs_post, phys, p, t_ro_us=25.0, dt_us=0.25)
                last_shot = sh
                if sh["detected_triplet"]:
                    hits_t += 1
            p_t_meas = hits_t / max(shots, 1)

            self.charge_state = "2e"
            self.rho = rho_post
            self.last_shot = last_shot
            return {
                "mode": mode,
                "x_val": round(tau_ns, 2),
                "p_t_meas": round(p_t_meas, 4),
                "p_t_ideal": round(p_t_ideal, 4),
                "p_s_ideal": round(p_s_ideal, 4),
                "hits": hits_t,
                "shots": shots,
                "stage": self.stage_label,
                "state_probs": {
                    "ps11": round(probs_post[IDX_S11], 4),
                    "ps02": round(probs_post[IDX_S02], 4),
                    "ps": round(p_s_ideal, 4),
                    "pt0": round(probs_post[IDX_T0], 4),
                    "ptm": round(probs_post[IDX_TM], 4),
                    "ptp": round(probs_post[IDX_TP], 4),
                    "pt": round(p_t_ideal, 4),
                },
                "physics": {
                    "f_dbz_MHz": round(phys["f_dbz_MHz"], 2),
                    "pi_dbz_ns": round(phys["pi_dbz_ns"], 1),
                    "J_j_MHz": round(phys["J_j_MHz"], 2),
                    "pi_j_ns": round(phys["pi_j_ns"], 1),
                    "E_Z_uEV": round(phys["E_Z_uEV"], 2),
                },
                "levels": self._energy_diagram(phys),
                "shot": last_shot,
                "history": {k: _r(v, 4) for k, v in self.history.items()},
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
            "set_x": 160.0,
            "bounds": {"x": [self.x_min, self.x_max], "y": [Y_MIN, Y_MAX], "z": [Z_MIN, 114.0]},
            "gates": [
                {"name": n, "role": role, "layer": layer,
                 "x0": xl, "x1": xr, "y0": ym, "y1": yp, "z0": zb, "z1": zt}
                for n, role, layer, xl, xr, ym, yp, zb, zt, _ in self.gate_defs
            ],
            "single_dot": False,
            "mode": "st0",
            "micromagnets": [
                {"name": n, "cx": cx, "cy": cy, "cz": cz, "lx": lx, "ly": ly, "lz": lz}
                for n, cx, cy, cz, lx, ly, lz in self.micromagnets
            ],
            "du_p1_xy": _r(-1000.0 * self.unit_phi_xy["P1"], 2),
            "du_bres_xy": _r(-1000.0 * self.unit_phi_xy["B_RES"], 2),
            "du_p2_xy": _r(-1000.0 * self.unit_phi_xy["P2"], 2),
            "du_bm_xy": _r(-1000.0 * self.unit_phi_xy["BM"], 2),
            "bz_unit_1d": _r(self.Bz_unit_1d, 4),
            "bx_unit_1d": _r(self.Bx_unit_1d, 4),
            "state": snap,
        }
