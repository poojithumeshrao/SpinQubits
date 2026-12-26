"""
Compact 3D physical geometry for the dedicated 1-Qubit Single-Dot + SET +
2DEG Reservoir + SINGLE Cobalt Micromagnet device (used by / and /1q).

Units: nanometers (nm). Footprint is compact (x in [-260, 120] nm) with the
SET placed directly beside Dot 1 and a single offset cobalt micromagnet above
Layer 3 generating the transverse EDSR gradient dBx/dx at Dot 1.
"""

X_MIN, X_MAX = -260.0, 120.0
Y_MIN, Y_MAX = -140.0, 140.0
Z_MIN, Z_MAX = -85.0, 0.0
Z_2DEG = -45.0

EPS_OXIDE = 9.0
EPS_SIGE = 13.1
EPS_SI = 11.7

# 10 clean overlapping aluminum gates across 3 vertical layers (0 intra-layer collisions)
# (name, role, layer_idx, x_left, x_right, y_min, y_max, z_bot, z_top, default_V)
GATE_DEFS_1Q = [
    # Layer 1 (z = 0..10 nm): screening + unshielded reservoir accumulation
    ("SCR_N",   "screening",   1, -212.0,  112.0,   58.0,  125.0,  0.0, 10.0, -0.10),
    ("SCR_S",   "screening",   1, -212.0,  112.0, -125.0,  -58.0,  0.0, 10.0, -0.10),
    ("ACC_RES", "reservoir",   1, -260.0, -228.0, -125.0,  125.0,  0.0, 10.0,  0.14),

    # Layer 2 (z = 14..24 nm): barriers & SET isolation
    ("B_RES",   "res_barrier", 2, -220.0, -192.0, -110.0,  110.0, 14.0, 24.0, -0.58),
    ("B_RIGHT", "barrier",     2, -112.0,  -84.0, -110.0,  110.0, 14.0, 24.0, -0.42),
    ("ISO",     "isolation",   2,  -64.0,  -36.0, -110.0,  110.0, 14.0, 24.0, -0.18),
    ("BL_SET",  "barrier",     2,  -16.0,   12.0, -110.0,  110.0, 14.0, 24.0, -0.22),
    ("BR_SET",  "barrier",     2,   84.0,  112.0, -110.0,  110.0, 14.0, 24.0, -0.24),

    # Layer 3 (z = 28..38 nm): single qubit plunger + adjacent SET plunger
    ("P1",      "plunger",     3, -182.0, -122.0,  -85.0,   85.0, 28.0, 38.0,  1.05),
    ("P_SET",   "plunger",     3,   20.0,   76.0,  -85.0,   85.0, 28.0, 38.0,  0.96),
]

# SINGLE Cobalt micromagnet hovering above Layer 3 (z = 54..104 nm), offset over
# the right edge of Dot 1 so Dot 1 sits squarely on the steep transverse dBx/dx edge!
MICROMAGNET_SPECS_1Q = [
    ("Co_Single", -102.0, 0.0, 79.0, 72.0, 260.0, 50.0),
]
CO_MU0_MS_T = 1.72

FIELDS_1Q_NPZ_PATH = "dqd_fields_1q.npz"
