"""
Exports precomputed 3D Laplace + magpylib field datasets into compact JSON files
inside docs/ so the pure-JavaScript GitHub Pages build runs 100% client-side with
zero server required.

Usage:
  /mnt/oldhome/poojith/miniconda3/envs/quantum/bin/python export_static_data.py
"""

import json
from pathlib import Path
import numpy as np

from app import MultiLayerSpinQubitEngine, _r
from device_params import Y_MIN, Y_MAX, Z_MIN, Z_2DEG

OUT_DIR = Path(__file__).resolve().parent / "docs"
OUT_DIR.mkdir(exist_ok=True)


def export_mode(single_dot: bool, filename: str):
    eng = MultiLayerSpinQubitEngine(single_dot=single_dot)
    cy, cx = slice(2, -2, 6), slice(4, -4, 7)
    Yg, Xg = np.meshgrid(eng.y_disp[cy], eng.x_disp[cx], indexing="ij")
    payload = {
        "single_dot": eng.single_dot,
        "x_disp": _r(eng.x_disp, 2),
        "y_disp": _r(eng.y_disp, 2),
        "x_3d": _r(eng.x3d, 2),
        "z_2deg": float(Z_2DEG),
        "dot1_x": round(eng.dot1_x0, 2),
        "dot2_x": round(eng.dot2_x0, 2),
        "set_x": 48.0 if eng.single_dot else 160.0,
        "alpha_p1": round(eng.alpha_p1, 5),
        "dx_dV": round(eng.dx_dV, 4),
        "bounds": {"x": [eng.x_min, eng.x_max], "y": [Y_MIN, Y_MAX], "z": [Z_MIN, 114.0]},
        "gates": [
            {"name": n, "role": role, "layer": layer,
             "x0": xl, "x1": xr, "y0": ym, "y1": yp, "z0": zb, "z1": zt, "dv": dv}
            for n, role, layer, xl, xr, ym, yp, zb, zt, dv in eng.gate_defs
        ],
        "micromagnets": [
            {"name": n, "cx": cxm, "cy": cym, "cz": czm, "lx": lx, "ly": ly, "lz": lz}
            for n, cxm, cym, czm, lx, ly, lz in eng.micromagnets
        ],
        "gate_names": eng.gate_names,
        # Unit-gate 2D response surfaces (V/V) interpolated onto the exact 32x72 display grid
        "unit_phi_xy": {n: _r(eng.unit_phi_xy[n], 4) for n in eng.gate_names},
        # Unit Co micromagnet fields (T per M_mag)
        "bz_unit_1d": _r(eng.Bz_unit_1d, 4),
        "bx_unit_1d": _r(eng.Bx_unit_1d, 4),
        "dbx_dx_unit": _r(eng.dBx_dx_unit, 6),
        "cones_x": _r(Xg.ravel(), 1),
        "cones_y": _r(Yg.ravel(), 1),
        "cones_bx": _r(eng.B_xy_disp[cy, cx, 0].ravel(), 4),
        "cones_by": _r(eng.B_xy_disp[cy, cx, 1].ravel(), 4),
        "cones_bz": _r(eng.B_xy_disp[cy, cx, 2].ravel(), 4),
    }
    out_path = OUT_DIR / filename
    txt = json.dumps(payload, separators=(",", ":"))
    out_path.write_text(txt, encoding="utf-8")
    print(f"Wrote {out_path} ({len(txt) / 1024:.1f} KB)")


if __name__ == "__main__":
    export_mode(single_dot=True, filename="fields_1q.json")
    export_mode(single_dot=False, filename="fields_2q.json")
    (OUT_DIR / ".nojekyll").write_text("", encoding="utf-8")
    print("Wrote docs/.nojekyll")
