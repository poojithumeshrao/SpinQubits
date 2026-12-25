"""
Computes TRUE 3D multi-layer overlapping-gate electrostatics (variable-permittivity
3D Laplace covering z in [-85, +40] nm with internal 3D Dirichlet gate electrodes
across Layer 1, Layer 2, and Layer 3) and exact 3D cobalt micromagnet stray fields
(magpylib) matching device_params.py and dqd_device_3d.step.

Outputs:
  - dqd_fields_3d.npz : unit-gate 3D basis potentials & unit-magnetization B(x,y,z)
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import magpylib as magpy

from device_params import (
    X_MIN, X_MAX, Y_MAX, Z_MIN, Z_2DEG,
    EPS_OXIDE, EPS_SIGE, EPS_SI,
    GATE_DEFS, MICROMAGNET_SPECS, CO_MU0_MS_T,
    FIELDS_NPZ_PATH,
)

Z_TOP_OXIDE = 40.0  # covers all 3 overlapping Al gate layers (z = 0..38 nm)


def permittivity_profile(z_val):
    """Relative permittivity eps_r(z) across SiGe / Si QW / Al2O3 stack."""
    if z_val > -10.0:
        return EPS_OXIDE
    if -50.0 <= z_val <= -40.0:
        return EPS_SI
    return EPS_SIGE


def build_multilayer_3d_laplace(x, y, z):
    """
    Symmetric 7-point finite-volume discretization of:
        -div(eps(z) grad(phi)) = 0
    on half-domain y in [0, Y_MAX] (Neumann mirror symmetry at y = 0), with
    3D internal Dirichlet regions for every gate across Layers 1, 2, and 3!
    """
    nx, ny, nz = len(x), len(y), len(z)
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]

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

    # Assign each node to at most one 3D gate electrode (lower layers checked first
    # so there is zero ambiguity at discrete grid faces)
    gate_masks = {}
    is_gate = np.zeros((nz, ny, nx), dtype=bool)
    X_g = x[I]
    Y_g = y[J]
    Z_g = z[K]
    for name, role, layer, xl, xr, ym, yp, zb, zt, _ in GATE_DEFS:
        # Mirror symmetry in y: restrict to y >= 0
        m = (
            (X_g >= xl) & (X_g <= xr)
            & (Y_g >= max(0.0, ym)) & (Y_g <= yp)
            & (Z_g >= zb) & (Z_g <= zt)
            & (~is_gate)
        )
        # Ensure at least one z-slice is captured on coarse grids (nearest z layer)
        if not np.any(m):
            kz = int(np.argmin(np.abs(z - 0.5 * (zb + zt))))
            m = (
                (K == kz)
                & (X_g >= xl) & (X_g <= xr)
                & (Y_g >= max(0.0, ym)) & (Y_g <= yp)
                & (~is_gate)
            )
        gate_masks[name] = m
        is_gate |= m

    is_dirichlet = (K == 0) | is_gate
    is_eq = ~is_dirichlet

    rows, cols, vals = [], [], []
    N = nx * ny * nz
    diag = np.zeros(N, dtype=np.float64)
    idx_all = flat(K, J, I).ravel()

    inv_dx2, inv_dy2, inv_dz2 = 1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz)

    def add_neighbor(active, kn, jn, in_, coeff):
        src = flat(K[active], J[active], I[active])
        dst = flat(kn[active], jn[active], in_[active])
        c = coeff[active]
        rows.append(src)
        cols.append(dst)
        vals.append(-c)
        np.add.at(diag, src, c)

    cx = eps_z[K] * inv_dx2
    add_neighbor(is_eq & (I > 0), K, J, np.maximum(I - 1, 0), np.where(I == nx - 1, 2.0 * cx, cx))
    add_neighbor(is_eq & (I < nx - 1), K, J, np.minimum(I + 1, nx - 1), np.where(I == 0, 2.0 * cx, cx))

    cy = eps_z[K] * inv_dy2
    add_neighbor(is_eq & (J > 0), K, np.maximum(J - 1, 0), I, np.where(J == ny - 1, 2.0 * cy, cy))
    add_neighbor(is_eq & (J < ny - 1), K, np.minimum(J + 1, ny - 1), I, np.where(J == 0, 2.0 * cy, cy))

    czm, czp = eps_zm[K] * inv_dz2, eps_zp[K] * inv_dz2
    add_neighbor(is_eq & (K > 0), np.maximum(K - 1, 0), J, I, np.where(K == nz - 1, 2.0 * czm, czm))
    add_neighbor(is_eq & (K < nz - 1), np.minimum(K + 1, nz - 1), J, I, np.where(K == 0, 2.0 * czp, czp))

    eq_idx = idx_all[is_eq.ravel()]
    dir_idx = idx_all[is_dirichlet.ravel()]
    rows.extend([eq_idx, dir_idx])
    cols.extend([eq_idx, dir_idx])
    vals.extend([diag[eq_idx], np.ones_like(dir_idx, dtype=np.float64)])

    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return A, gate_masks


def solve_unit_gate_potentials(x, y, z):
    t0 = time.perf_counter()
    nx, ny, nz = len(x), len(y), len(z)
    print(f"Building multi-layer 3D Laplace ({nx} x {ny} x {nz} = {nx*ny*nz:,} nodes)...")
    A, gate_masks = build_multilayer_3d_laplace(x, y, z)
    print(f"  Matrix built in {time.perf_counter()-t0:.2f}s (nnz={A.nnz:,}). Factorizing...")
    t1 = time.perf_counter()
    solve = spla.factorized(A)
    print(f"  LU factorization done in {time.perf_counter()-t1:.2f}s.")

    iz_2deg = int(np.argmin(np.abs(z - Z_2DEG)))
    unit_phi_3d = {}
    for name, role, layer, *_ in GATE_DEFS:
        if name == "SCR_S":
            # Symmetric half-domain solution SCR_N already includes SCR_S; store zero here to avoid double-counting.
            unit_phi_3d[name] = np.zeros((nz, ny, nx), dtype=np.float32)
            print(f"  L{layer} {name:7s} ({role:11s}) | mirrored in SCR_N")
            continue
        rhs = gate_masks[name].ravel().astype(np.float64)
        sol = solve(rhs).reshape((nz, ny, nx))
        unit_phi_3d[name] = sol.astype(np.float32)
        print(f"  L{layer} {name:7s} ({role:11s}) | nodes={int(rhs.sum()):4d} | max@2DEG={sol[iz_2deg, 0, :].max():.4f}")
    return unit_phi_3d


def compute_3d_micromagnet_fields(x, y_full, z):
    magnets = [
        magpy.magnet.Cuboid(
            polarization=(0.0, 0.0, CO_MU0_MS_T),
            dimension=(lx, ly, lz),
            position=(cx, cy, cz),
        )
        for _, cx, cy, cz, lx, ly, lz in MICROMAGNET_SPECS
    ]
    col = magpy.Collection(*magnets)
    X_xz, Z_xz = np.meshgrid(x, z)
    B_xz = col.getB(np.stack([X_xz, np.zeros_like(X_xz), Z_xz], axis=-1))
    X_xy, Y_xy = np.meshgrid(x, y_full)
    B_xy = col.getB(np.stack([X_xy, Y_xy, np.full_like(X_xy, Z_2DEG)], axis=-1))
    return B_xz, B_xy


def main():
    # Half-domain y >= 0, full z including all 3 overlapping Al gate layers ([-85, +40] nm)
    nx, ny_half, nz = 92, 16, 30
    x = np.linspace(X_MIN, X_MAX, nx)
    y_half = np.linspace(0.0, Y_MAX, ny_half)
    z = np.linspace(Z_MIN, Z_TOP_OXIDE, nz)
    iz_2deg = int(np.argmin(np.abs(z - Z_2DEG)))

    unit_phi_3d = solve_unit_gate_potentials(x, y_half, z)
    y_full = np.concatenate([-y_half[:0:-1], y_half])
    B_xz_unit, B_xy_unit = compute_3d_micromagnet_fields(x, y_full, z)

    # Save semiconductor + oxide slices needed by app.py / lindblad_3d.py / simulate.py
    gate_names = np.array([g[0] for g in GATE_DEFS])
    unit_phi_xz = np.stack([unit_phi_3d[n][:, 0, :] for n in gate_names], axis=0)
    unit_phi_xy_h = np.stack([unit_phi_3d[n][iz_2deg, :, :] for n in gate_names], axis=0)
    unit_phi_xy = np.concatenate([unit_phi_xy_h[:, :0:-1, :], unit_phi_xy_h], axis=1)

    # Summarize Dot 1 / Dot 2 / Reservoir physics
    phi0 = sum(g[9] * unit_phi_3d[g[0]][iz_2deg, 0, :] for g in GATE_DEFS)
    U0 = -1000.0 * phi0
    mask1 = (x >= -210) & (x < -115)
    mask2 = (x >= -105) & (x <= -10)
    x_d1 = float(x[np.where(mask1)[0][np.argmin(U0[mask1])]])
    x_d2 = float(x[np.where(mask2)[0][np.argmin(U0[mask2])]])
    i_d1 = int(np.argmin(np.abs(x - x_d1)))
    i_d2 = int(np.argmin(np.abs(x - x_d2)))
    i_res = int(np.argmin(np.abs(x - (-255.0))))

    Bz_2d = B_xz_unit[iz_2deg, :, 2]
    Bx_2d = B_xz_unit[iz_2deg, :, 0]
    dBx_dx = np.gradient(Bx_2d, x)
    print("\n=== Multi-Layer 3D Field Summary at 2DEG (y=0, z=-45 nm, M=+1) ===")
    print(f"Reservoir (-255 nm): U={U0[i_res]:+.1f} meV")
    print(f"Dot 1 ({x_d1:.1f} nm): U={U0[i_d1]:+.1f} meV | Bz={Bz_2d[i_d1]:+.4f} T | Bx={Bx_2d[i_d1]:+.4f} T | dBx/dx={dBx_dx[i_d1]*1000:+.2f} mT/nm")
    print(f"Dot 2 ({x_d2:.1f} nm): U={U0[i_d2]:+.1f} meV | Bz={Bz_2d[i_d2]:+.4f} T | Bx={Bx_2d[i_d2]:+.4f} T | dBx/dx={dBx_dx[i_d2]*1000:+.2f} mT/nm")
    print(f"dBz(D1-D2) = {(Bz_2d[i_d1]-Bz_2d[i_d2])*1000:+.1f} mT")
    print(f"Lever arms: P1->D1={unit_phi_3d['P1'][iz_2deg,0,i_d1]:.3f}, P2->D2={unit_phi_3d['P2'][iz_2deg,0,i_d2]:.3f}, "
          f"B_RES->D1={unit_phi_3d['B_RES'][iz_2deg,0,i_d1]:.3f}")

    np.savez_compressed(
        FIELDS_NPZ_PATH,
        x=x, y=y_full, z=z, z_2deg=np.float64(Z_2DEG),
        gate_names=gate_names,
        unit_phi_xz=unit_phi_xz.astype(np.float32),
        unit_phi_xy=unit_phi_xy.astype(np.float32),
        B_xz_unit=B_xz_unit.astype(np.float32),
        B_xy_unit=B_xy_unit.astype(np.float32),
        x_dot1=np.float64(x_d1),
        x_dot2=np.float64(x_d2),
    )
    print(f"Saved {FIELDS_NPZ_PATH}")


if __name__ == "__main__":
    main()
