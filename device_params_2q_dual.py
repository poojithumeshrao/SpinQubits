"""
Shared 3D physical geometry parameters for the Design #1 Symmetric Dual-Reservoir
Si/SiGe Double Quantum Dot + Parallel RF-SET Row + Cobalt Micromagnets.

Top-down (x-y) layout (units: nm):
  y = +85 .. +115 : SCR_N (back screening gate)
  y =   0 nm      : [ACC_RES (Res_L)] | B_RES | Q1 (P1) | BM | Q2 (P2) | B_RES_R | [ACC_RES_R (Res_R)]
  y = -118 .. -62 : SCR_MID (y-screening wall: blocks tunneling, passes capacitive field)
  y = -165 nm     : [SET_L (senses Q1)]   [SET_R (senses Q2)]

Both qubits have their own dedicated reservoir and parallel charge sensor, enabling
independent Elzerman readout of Q1 (left) and Q2 (right) without disturbing an
unentangled neighbor, while keeping P1 | BM | P2 directly adjacent for CZ, Bell, PSB,
and coherent shuttling.
"""

X_MIN, X_MAX = -280.0, 60.0
Y_MIN, Y_MAX = -220.0, 120.0
Z_MIN, Z_MAX = -85.0, 0.0

Z_2DEG = -45.0
QW_HALF_THICK = 5.0

EPS_OXIDE = 9.0
EPS_SIGE = 13.1
EPS_SI = 11.7

SET_Y_ROW = -165.0
SET_L_X = -165.0
SET_R_X = -55.0

# (name, role, layer_idx, x_left, x_right, y_min, y_max, z_bot, z_top, default_V)
GATE_DEFS_2Q_DUAL = [
    # Layer 1 (z = 0..10 nm): screening gates + symmetric Left/Right reservoir accumulators
    ("SCR_N",     "screening",   1, -224.0,    4.0,   58.0,  115.0,  0.0, 10.0, -0.10),
    ("SCR_MID",   "screening",   1, -224.0,    4.0, -118.0,  -62.0,  0.0, 10.0, -0.22),
    ("ACC_RES",   "reservoir",   1, -280.0, -242.0,  -55.0,  115.0,  0.0, 10.0,  0.14),
    ("ACC_RES_R", "reservoir",   1,   22.0,   60.0,  -55.0,  115.0,  0.0, 10.0,  0.14),

    # Layer 2 (z = 14..24 nm): qubit-row barriers + parallel SET barriers
    ("B_RES",     "res_barrier", 2, -234.0, -206.0,  -54.0,   68.0, 14.0, 24.0, -0.58),
    ("BM",        "barrier",     2, -124.0,  -96.0,  -54.0,   68.0, 14.0, 24.0, -0.45),
    ("B_RES_R",   "res_barrier", 2,  -14.0,   14.0,  -54.0,   68.0, 14.0, 24.0, -0.58),
    ("BL_SET_L",  "barrier",     2, -218.0, -196.0, -205.0, -125.0, 14.0, 24.0, -0.22),
    ("BR_SET_L",  "barrier",     2, -134.0, -112.0, -205.0, -125.0, 14.0, 24.0, -0.24),
    ("BL_SET_R",  "barrier",     2, -108.0,  -86.0, -205.0, -125.0, 14.0, 24.0, -0.22),
    ("BR_SET_R",  "barrier",     2,  -24.0,   -2.0, -205.0, -125.0, 14.0, 24.0, -0.24),

    # Layer 3 (z = 28..38 nm): overlapping plungers (Q1, Q2, SET_L, SET_R)
    ("P1",        "plunger",     3, -196.0, -134.0,  -48.0,   52.0, 28.0, 38.0,  1.05),
    ("P2",        "plunger",     3,  -86.0,  -24.0,  -48.0,   52.0, 28.0, 38.0,  1.05),
    ("P_SET_L",   "plunger",     3, -190.0, -140.0, -200.0, -130.0, 28.0, 38.0,  0.96),
    ("P_SET_R",   "plunger",     3,  -80.0,  -30.0, -200.0, -130.0, 28.0, 38.0,  0.96),
]

# Cobalt micromagnets placed above Layer 3 (z_bot = 54 nm)
MICROMAGNET_SPECS_2Q_DUAL = [
    ("Co_Left",  -160.0, 0.0, 81.5, 62.0, 220.0, 55.0),
    ("Co_Right",    5.0, 0.0, 74.0, 52.0, 220.0, 40.0),
]
CO_MU0_MS_T = 1.72

FIELDS_2Q_DUAL_NPZ_PATH = "dqd_fields_2q_dual.npz"
