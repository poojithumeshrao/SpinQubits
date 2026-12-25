from build123d import *

# Scale: 1 CAD mm == 1 nm (keeps sub-micron dimensions far above OCCT tolerances)
X_MIN, X_MAX = -260.0, 240.0
LX = X_MAX - X_MIN
CX = 0.5 * (X_MIN + X_MAX)
LY = 260.0  # y in [-130, +130] nm

def make_slab(z_bot, z_top, color_hex, label):
    h = z_top - z_bot
    cz = 0.5 * (z_bot + z_top)
    with BuildPart() as bp:
        with Locations((CX, 0.0, cz)):
            Box(LX, LY, h)
    s = bp.part
    s.label = label
    s.color = Color(color_hex)
    return s

solids = []

# 1. Semiconductor heterostructure stack (Z-up)
solids.append(make_slab(-85.0, -50.0, "#5c677d", "SiGe_Substrate"))
solids.append(make_slab(-50.0, -40.0, "#00b4d8", "Si_Quantum_Well_2DEG"))
solids.append(make_slab(-40.0, -10.0, "#7d8597", "SiGe_Spacer"))
solids.append(make_slab(-10.0,   0.0, "#ced4da", "Al2O3_Gate_Dielectric"))

# 2. Surface metallic gates (aluminum fingers)
gate_specs = [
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

GATE_Y_LEN = 180.0
GATE_H = 12.0

for name, xc, w, v in gate_specs:
    col = "#e63946" if v < 0 else "#1d4ed8"
    with BuildPart() as bp:
        with Locations((xc, 0.0, 0.5 * GATE_H)):
            Box(w, GATE_Y_LEN, GATE_H)
        top_edges = bp.edges().filter_by(Axis.Y).sort_by(Axis.Z)[-2:]
        fillet(top_edges, radius=1.5)
    g = bp.part
    g.label = f"Gate_{name}"
    g.color = Color(col)
    solids.append(g)

# 3. Optimized cobalt micromagnets (synced with device_params.py & magpylib)
# Co_Left sits over Dot 1 for peak EDSR gradient (-1.26 mT/nm);
# Co_Right is offset & thinner to yield +53 mT Bz difference between D1 and D2.
mm_specs = [
    ("Co_Left",  -155.0, 62.0, 240.0, 32.0, 87.0),
    ("Co_Right",    5.0, 52.0, 240.0, 32.0, 72.0),
]

for name, mcx, mlx, mly, z_bot, z_top in mm_specs:
    mh = z_top - z_bot
    mcz = 0.5 * (z_bot + z_top)
    with BuildPart() as bp_m:
        with Locations((mcx, 0.0, mcz)):
            Box(mlx, mly, mh)
        chamfer(bp_m.edges().sort_by(Axis.Z)[-4:], length=2.0)
    m = bp_m.part
    m.label = f"Micromagnet_{name}"
    m.color = Color("#b08968")
    solids.append(m)

    for side, sy in [("NegY", -108.0), ("PosY", 108.0)]:
        with BuildPart() as bp_p:
            with Locations((mcx, sy, 0.5 * z_bot)):
                Box(mlx - 8.0, 20.0, z_bot)
        p = bp_p.part
        p.label = f"Standoff_{name}_{side}"
        p.color = Color("#adb5bd")
        solids.append(p)

result = Compound(children=solids)
