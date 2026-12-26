"""
Shared 3D physical geometry parameters for the multi-layer overlapping-gate
Si/SiGe Double Quantum Dot + SET + 2DEG Reservoir + Cobalt Micromagnet device.

Units: nanometers (nm). In the Build123d STEP model, 1 mm = 1 nm so geometry
stays cleanly above OpenCASCADE's geometric confusion tolerance.

Vertical heterostructure & overlapping aluminum gate stack (Z-up):
  z = -85 .. -50 nm : SiGe bottom substrate / buffer
  z = -50 .. -40 nm : Strained Si quantum well (2DEG center at z = -45 nm)
  z = -40 .. -10 nm : SiGe upper spacer
  z = -10 ..   0 nm : Primary Al2O3 gate dielectric (10 nm)
  Layer 1 (z =  0 .. 10 nm): Screening gates (SCR_N, SCR_S) + Reservoir accum (ACC_RES)
  Layer 2 (z = 14 .. 24 nm): Barrier gates (B_RES, BM, BR, ISO, BL_SET, BR_SET)
  Layer 3 (z = 28 .. 38 nm): Overlapping plunger gates (P1, P2, P_SET)
  Spacer  (z = 38 .. 54 nm): Isolation gap / standoff pillars
  Magnets (z = 54 ..104 / 94 nm): Cobalt micromagnets (magpylib exact 3D)
"""

X_MIN, X_MAX = -280.0, 240.0
Y_MIN, Y_MAX = -140.0, 140.0
Z_MIN, Z_MAX = -85.0, 0.0

Z_2DEG = -45.0
QW_HALF_THICK = 5.0  # Si quantum well spans [-50, -40] nm

# Relative static permittivities
EPS_OXIDE = 9.0      # Al2O3 gate dielectric
EPS_SIGE = 13.1      # Si0.7Ge0.3 barrier/substrate
EPS_SI = 11.7        # Strained Si quantum well

# Overlapping gate definitions:
# (name, role, layer_idx, x_left, x_right, y_min, y_max, z_bot, z_top, default_V)
# Note: Plungers intentionally overlap the edges of neighboring barriers by ~4-6 nm,
# separated vertically by 4 nm Al2O3 inter-layer oxide!
GATE_DEFS = [
    # Layer 1: Screening gates + Reservoir accumulation gate (z = 0..10 nm)
    # ACC_RES stops at -242 nm so B_RES has an unshielded window down to the 2DEG!
    ("SCR_N",   "screening",   1, -224.0, 232.0,   58.0,  125.0,  0.0, 10.0, -0.10),
    ("SCR_S",   "screening",   1, -224.0, 232.0, -125.0,  -58.0,  0.0, 10.0, -0.10),
    ("ACC_RES", "reservoir",   1, -280.0, -242.0, -125.0,  125.0, 0.0, 10.0,  0.14),

    # Layer 2: Barrier gates (z = 14..24 nm)
    ("B_RES",   "res_barrier", 2, -234.0, -206.0, -110.0,  110.0, 14.0, 24.0, -0.58),
    ("BM",      "barrier",     2, -124.0,  -96.0, -110.0,  110.0, 14.0, 24.0, -0.45),
    ("BR",      "barrier",     2,  -14.0,   14.0, -110.0,  110.0, 14.0, 24.0, -0.25),
    ("ISO",     "isolation",   2,   33.0,   63.0, -110.0,  110.0, 14.0, 24.0, -0.12),
    ("BL_SET",  "barrier",     2,   91.0,  119.0, -110.0,  110.0, 14.0, 24.0, -0.22),
    ("BR_SET",  "barrier",     2,  201.0,  229.0, -110.0,  110.0, 14.0, 24.0, -0.24),

    # Layer 3: Plunger gates (z = 28..38 nm), slight edge overlap over barriers
    ("P1",      "plunger",     3, -196.0, -134.0,  -85.0,   85.0, 28.0, 38.0,  1.05),
    ("P2",      "plunger",     3,  -86.0,  -24.0,  -85.0,   85.0, 28.0, 38.0,  1.12),
    ("P_SET",   "plunger",     3,  128.0,  192.0,  -85.0,   85.0, 28.0, 38.0,  0.96),
]

# Effective z-distance from 2DEG for interlayer Al2O3 attenuation in Laplace BC
# (each gate's voltage is projected through the extra interlayer oxide at z > 0)
GATE_SPECS = [
    (name, 0.5 * (xl + xr), xr - xl, dv)
    for name, _, _, xl, xr, _, _, _, _, dv in GATE_DEFS
]
GATE_Y_LEN = 180.0
GATE_HEIGHT = 10.0

# Cobalt micromagnets placed above Layer 3 (z_bot = 54 nm, clear of z = 38 nm plungers)
# Positioned so Dot 1 sits on peak transverse EDSR gradient with strong dBz(D1-D2).
# (name, center_x_nm, center_y_nm, center_z_nm, len_x_nm, len_y_nm, len_z_nm)
MICROMAGNET_SPECS = [
    ("Co_Left",  -160.0, 0.0, 81.5, 62.0, 260.0, 55.0),  # z = 54..109 nm
    ("Co_Right",    5.0, 0.0, 74.0, 52.0, 260.0, 40.0),  # z = 54..94 nm
]
CO_MU0_MS_T = 1.72   # Cobalt saturation polarization mu0*M_s (Tesla)

# Atomic Si/SiGe interface step location (x in nm)
VALLEY_STEP_X = -135.0

FIELDS_NPZ_PATH = "dqd_fields_3d.npz"
STEP_PATH = "dqd_device_3d.step"
