"""
Solves the exact 3D variable-permittivity Laplace electrostatics + single cobalt
micromagnet magpylib stray field for the compact 1-dot + SET device defined in
device_params_1q.py.

Outputs:
  - dqd_fields_1q.npz : unit-gate 3D basis potentials & single-magnet B(x,y,z)
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import magpylib as magpy

from device_params_1q import (
    X_MIN, X_MAX, Y_MAX, Z_MIN, Z_2DEG,
    EPS_OXIDE, EPS_SIGE, EPS_SI,
    GATE_DEFS_1Q, MICROMAGNET_SPECS_1Q, CO_MU0_MS_T,
    FIELDS_1Q_NPZ_PATH,
)

Z_TOP_OXIDE = 40.0


def permittivity_profile(z_val):
    if z_val > -10.0:
        return EPS_OXIDE
    if -50.0 <= z_val <= -40.0:
        return EPS_SI
    return EPS_SIGE


def solve_fields_1q(nx=77, ny=29, nz=26):
    t0 = time.perf_counter()
    x = np.linspace(X_MIN, X_MAX, nx)
    y_half = np.linspace(0.0, Y_MAX, ny)
    z = np.linspace(Z_MIN, Z_TOP_OXIDE, nz)
    dx, dy, dz = x[1] - x[0], y_half[1] - y_half[0], z[1] - z[0]

    eps_z = np.array([permittivity_profile(zi) for zi in z])
    eps_zp = np.zeros(nz)
    eps_zm = np.zeros(nz)
    for k in range(nz - 1):
        ef = 2.0 * eps_z[k] * eps_z[k + 1] / (eps_z[k] + eps_z[k + 1])
        eps_zp[k] = ef
        eps_zm[k + 1] = ef
    eps_zp[-1] = eps_z[-1]
    eps_zm[0] = eps_z[0]

    K, J, I = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    def flat(k, j, i):
        return (k * ny + j) * nx + i

    gate_masks = {}
    is_gate = np.zeros((nz, ny, nx), dtype=bool)
    X_g, Y_g, Z_g = x[I], y_half[J], z[K]
    for name, _, _, xl, xr, ym, yp, zb, zt, _ in GATE_DEFS_1Q:
        m = (
            (X_g >= xl) & (X_g <= xr)
            & (Y_g >= max(0.0, ym)) & (Y_g <= yp)
            & (Z_g >= zb) & (Z_g <= zt)
            & (~is_gate)
        )
        if not np.any(m) and ym >= -1e-6:
            kz = int(np.argmin(np.abs(z - 0.5 * (zb + zt))))
            m = (K == kz) & (X_g >= xl) & (X_g <= xr) & (Y_g >= max(0.0, ym)) & (Y_g <= yp) & (~is_gate)
        gate_masks[name] = m
        is_gate |= m

    is_dir = (K == 0) | is_gate
    is_eq = ~is_dir

    N = nx * ny * nz
    rows, cols, vals = [], [], []
    diag = np.zeros(N, dtype=np.float64)
    idx_all = flat(K, J, I).ravel()
    idx2, idy2, idz2 = 1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz)

    def add_nb(act, kn, jn, in_, coeff):
        src = flat(K[act], J[act], I[act])
        dst = flat(kn[act], jn[act], in_[act])
        c = coeff[act]
        rows.append(src)
        cols.append(dst)
        vals.append(-c)
        np.add.at(diag, src, c)

    cx = eps_z[K] * idx2
    add_nb(is_eq & (I > 0), K, J, np.maximum(I - 1, 0), np.where(I == nx - 1, 2.0 * cx, cx))
    add_nb(is_eq & (I < nx - 1), K, J, np.minimum(I + 1, nx - 1), np.where(I == 0, 2.0 * cx, cx))
    cy = eps_z[K] * idy2
    add_nb(is_eq & (J > 0), K, np.maximum(J - 1, 0), I, np.where(J == ny - 1, 2.0 * cy, cy))
    add_nb(is_eq & (J < ny - 1), K, np.minimum(J + 1, ny - 1), I, np.where(J == 0, 2.0 * cy, cy))
    czm, czp = eps_zm[K] * idz2, eps_zp[K] * idz2
    add_nb(is_eq & (K > 0), np.maximum(K - 1, 0), J, I, np.where(K == nz - 1, 2.0 * czm, czm))
    add_nb(is_eq & (K < nz - 1), np.minimum(K + 1, nz - 1), J, I, np.where(K == 0, 2.0 * czp, czp))

    eq_i, dir_i = idx_all[is_eq.ravel()], idx_all[is_dir.ravel()]
    rows.extend([eq_i, dir_i])
    cols.extend([eq_i, dir_i])
    vals.extend([diag[eq_i], np.ones_like(dir_i, dtype=np.float64)])
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    solve_lu = spla.factorized(A)

    iz_2deg = int(np.argmin(np.abs(z - Z_2DEG)))
    y_full = np.concatenate([-y_half[:0:-1], y_half])
    gate_names = [g[0] for g in GATE_DEFS_1Q]
    unit_phi_xz = np.zeros((len(gate_names), nz, nx), dtype=np.float64)
    unit_phi_xy = np.zeros((len(gate_names), len(y_full), nx), dtype=np.float64)

    for gi, name in enumerate(gate_names):
        if name == "SCR_S":
            # Mirrored in SCR_N on symmetric y>=0 half-domain (store zeros to avoid double-counting)
            continue
        rhs = np.zeros(N, dtype=np.float64)
        rhs[gate_masks[name].ravel()] = 1.0
        sol = solve_lu(rhs).reshape(nz, ny, nx)
        unit_phi_xz[gi] = sol[:, 0, :]
        xy_half = sol[iz_2deg, :, :]
        unit_phi_xy[gi] = np.concatenate([xy_half[:0:-1, :], xy_half], axis=0)

    # Exact 3D stray field from the SINGLE cobalt micromagnet (magpylib)
    coll = magpy.Collection()
    for _, mx, my, mz, mlx, mly, mlz in MICROMAGNET_SPECS_1Q:
        coll.add(magpy.magnet.Cuboid(
            polarization=(CO_MU0_MS_T, 0.0, 0.0),
            dimension=(mlx, mly, mlz),
            position=(mx, my, mz),
        ))
    Xg_xz, Zg_xz = np.meshgrid(x, z, indexing="xy")
    pts_xz = np.stack([Xg_xz, np.zeros_like(Xg_xz), Zg_xz], axis=-1)
    B_xz_unit = coll.getB(pts_xz)
    Xg_xy, Yg_xy = np.meshgrid(x, y_full, indexing="xy")
    pts_xy = np.stack([Xg_xy, Yg_xy, np.full_like(Xg_xy, Z_2DEG)], axis=-1)
    B_xy_unit = coll.getB(pts_xy)

    # Locate exact Dot 1 minimum inside [-195, -108] nm
    phi_0 = sum(g[9] * unit_phi_xz[i, iz_2deg, :] for i, g in enumerate(GATE_DEFS_1Q))
    U_1d = -1000.0 * phi_0
    m1 = (x >= -195.0) & (x <= -108.0)
    x_d1 = float(x[m1][int(np.argmin(U_1d[m1]))])

    Bz_1d = B_xz_unit[iz_2deg, :, 2]
    Bx_1d = B_xz_unit[iz_2deg, :, 0]
    dBx_dx = np.gradient(Bx_1d, x)
    print(f"Solved compact 1Q 3D Laplace ({nx}x{ny}x{nz}) + single Co magnet in {time.perf_counter()-t0:.2f}s")
    print(f"Dot 1 center x = {x_d1:.1f} nm | U(D1) = {float(np.interp(x_d1, x, U_1d)):.1f} meV")
    print(f"Single Co @ D1: Bz={float(np.interp(x_d1, x, Bz_1d))*1e3:+.1f} mT, Bx={float(np.interp(x_d1, x, Bx_1d))*1e3:+.1f} mT, dBx/dx={float(np.interp(x_d1, x, dBx_dx))*1e3:+.2f} mT/nm")
    for label, xl, xr in [("ACC_RES", -255, -230), ("B_RES", -218, -195), ("Dot1", -175, -130),
                          ("B_RIGHT", -110, -86), ("ISO", -62, -38), ("BL_SET", -14, 10),
                          ("SET", 25, 70), ("BR_SET", 86, 110)]:
        mm = (x >= xl) & (x <= xr)
        fn = np.min if label in ("ACC_RES", "Dot1", "SET") else np.max
        print(f"  {label:8s}: {float(fn(U_1d[mm])):6.1f} meV")

    np.savez_compressed(
        FIELDS_1Q_NPZ_PATH,
        x=x, y=y_full, z=z,
        gate_names=np.array(gate_names),
        unit_phi_xz=unit_phi_xz,
        unit_phi_xy=unit_phi_xy,
        B_xz_unit=B_xz_unit,
        B_xy_unit=B_xy_unit,
        x_dot1=np.array(x_d1),
        x_dot2=np.array(48.0),  # SET center placeholder
    )
    print(f"Saved {FIELDS_1Q_NPZ_PATH}")


if __name__ == "__main__":
    solve_fields_1q()
