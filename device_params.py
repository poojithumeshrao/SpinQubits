"""
Shared 3D physical geometry parameters for the Si/SiGe Double Quantum Dot +
SET + Cobalt Micromagnet device.

Units: nanometers (nm). In the Build123d STEP model, 1 mm = 1 nm so geometry
stays cleanly above OpenCASCADE's geometric confusion tolerance.
Coordinate convention (Z-up):
  z = -85 .. -50 nm : SiGe bottom substrate / buffer
  z = -50 .. -40 nm : Strained Si quantum well (2DEG center at z = -45 nm)
  z = -40 .. -10 nm : SiGe upper spacer
  z = -10 ..   0 nm : Oxide gate dielectric (Al2O3 / SiO2)
  z =   0 .. +12 nm : Metallic surface gate fingers
  z = +32 .. +77 nm : Cobalt micromagnet strips (supported by spacer pillars)
"""

X_MIN, X_MAX = -260.0, 240.0
Y_MIN, Y_MAX = -130.0, 130.0
Z_MIN, Z_MAX = -85.0, 0.0

Z_2DEG = -45.0
QW_HALF_THICK = 5.0  # Si quantum well spans [-50, -40] nm

# Relative static permittivities
EPS_OXIDE = 9.0      # Al2O3 gate dielectric
EPS_SIGE = 13.1      # Si0.7Ge0.3 barrier/substrate
EPS_SI = 11.7        # Strained Si quantum well

# (name, x_center_nm, width_nm, default_voltage_V)
GATE_SPECS = [
    ("BL",     -220.0, 28.0, -0.35),
    ("P1",     -165.0, 48.0,  0.22),
    ("BM",     -110.0, 28.0, -0.18),
    ("P2",      -55.0, 48.0,  0.22),
    ("BR",        0.0, 28.0, -0.35),
    ("ISO",      48.0, 30.0, -0.50),
    ("BL_SET",  105.0, 28.0, -0.30),
    ("P_SET",   160.0, 52.0,  0.16),
    ("BR_SET",  215.0, 28.0, -0.30),
]

GATE_Y_LEN = 180.0   # nm along y ([-90, +90])
GATE_HEIGHT = 12.0   # nm (z = 0 .. +12)

# Two cobalt micromagnet strips placed laterally over the DQD region
# (name, center_x_nm, center_y_nm, center_z_nm, len_x_nm, len_y_nm, len_z_nm)
# Positioned so Dot 1 sits right on the peak transverse EDSR gradient (~-1.26 mT/nm)
# with +53 mT Bz difference between Dot 1 and Dot 2 for individual addressability.
MICROMAGNET_SPECS = [
    ("Co_Left",  -155.0, 0.0, 59.5, 62.0, 240.0, 55.0),
    ("Co_Right",    5.0, 0.0, 52.0, 52.0, 240.0, 40.0),
]
CO_MU0_MS_T = 1.72   # Cobalt saturation polarization mu0*M_s (Tesla)

# Atomic Si/SiGe interface step location (x in nm)
VALLEY_STEP_X = -135.0

# Grid defaults for 3D electrostatic/magnetostatic export (.npz)
FIELDS_NPZ_PATH = "dqd_fields_3d.npz"
STEP_PATH = "dqd_device_3d.step"
