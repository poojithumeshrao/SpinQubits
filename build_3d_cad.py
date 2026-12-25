from build123d import *

X_MIN, X_MAX = -280.0, 240.0

def make_box(x0, x1, y0, y1, z0, z1, color_hex, label):
    lx, ly, lz = x1 - x0, y1 - y0, z1 - z0
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    with BuildPart() as bp:
        with Locations((cx, cy, cz)):
            Box(lx, ly, lz)
    s = bp.part
    s.label = label
    s.color = Color(color_hex)
    return s

solids = []

# 1. Semiconductor heterostructure stack (Z-up)
solids.append(make_box(X_MIN, X_MAX, -140, 140, -85, -50, "#475569", "SiGe_Substrate"))
solids.append(make_box(X_MIN, X_MAX, -140, 140, -50, -40, "#00b4d8", "Si_Quantum_Well_2DEG"))
solids.append(make_box(X_MIN, X_MAX, -140, 140, -40, -10, "#64748b", "SiGe_Spacer"))
solids.append(make_box(X_MIN, X_MAX, -140, 140, -10,   0, "#cbd5e1", "Al2O3_Gate_Dielectric"))

# 2. Multi-layer overlapping aluminum gates (4 nm inter-layer oxide gaps, 4 nm lateral clearance on L1)
role_colors = {
    "screening":   "#475569",
    "reservoir":   "#06b6d4",
    "res_barrier": "#f59e0b",
    "barrier":     "#ef4444",
    "isolation":   "#dc2626",
    "plunger":     "#2563eb",
}
gate_defs = [
    ("SCR_N",   "screening",   -224.0, 232.0,   58.0,  125.0,  0.0, 10.0),
    ("SCR_S",   "screening",   -224.0, 232.0, -125.0,  -58.0,  0.0, 10.0),
    ("ACC_RES", "reservoir",   -280.0, -228.0, -125.0, 125.0,  0.0, 10.0),
    ("B_RES",   "res_barrier", -234.0, -206.0, -110.0, 110.0, 14.0, 24.0),
    ("BM",      "barrier",     -124.0,  -96.0, -110.0, 110.0, 14.0, 24.0),
    ("BR",      "barrier",      -14.0,   14.0, -110.0, 110.0, 14.0, 24.0),
    ("ISO",     "isolation",     33.0,   63.0, -110.0, 110.0, 14.0, 24.0),
    ("BL_SET",  "barrier",       91.0,  119.0, -110.0, 110.0, 14.0, 24.0),
    ("BR_SET",  "barrier",      201.0,  229.0, -110.0, 110.0, 14.0, 24.0),
    ("P1",      "plunger",     -210.0, -118.0,  -85.0,  85.0, 28.0, 38.0),
    ("P2",      "plunger",     -100.0,  -10.0,  -85.0,  85.0, 28.0, 38.0),
    ("P_SET",   "plunger",      115.0,  205.0,  -85.0,  85.0, 28.0, 38.0),
]
for name, role, x0, x1, y0, y1, z0, z1 in gate_defs:
    solids.append(make_box(x0, x1, y0, y1, z0, z1, role_colors[role], f"Gate_{name}"))

# Inter-layer Al2O3 spacer rails linking Layer 1 -> Layer 2 -> Layer 3
solids.append(make_box(-224, 229,  100,  110, 10, 14, "#94a3b8", "Oxide_L1_L2_N"))
solids.append(make_box(-224, 229, -110, -100, 10, 14, "#94a3b8", "Oxide_L1_L2_S"))
solids.append(make_box(-210, 205,   70,   84, 24, 28, "#94a3b8", "Oxide_L2_L3_N"))
solids.append(make_box(-210, 205,  -84,  -70, 24, 28, "#94a3b8", "Oxide_L2_L3_S"))

# 3. Cobalt micromagnets hovering cleanly above Layer 3
mm_specs = [
    ("Co_Left",  -160.0, 62.0, 260.0, 54.0, 109.0),
    ("Co_Right",    5.0, 52.0, 260.0, 54.0,  94.0),
]
for name, mcx, mlx, mly, z_bot, z_top in mm_specs:
    x0, x1 = mcx - 0.5 * mlx, mcx + 0.5 * mlx
    solids.append(make_box(x0, x1, -0.5 * mly, 0.5 * mly, z_bot, z_top, "#b08968", f"Micromagnet_{name}"))
    for side, y0, y1 in [("NegY", -138.0, -126.0), ("PosY", 126.0, 138.0)]:
        solids.append(make_box(x0 + 4.0, x1 - 4.0, y0, y1, 0.0, z_bot, "#adb5bd", f"Standoff_{name}_{side}"))

result = Compound(children=solids)
