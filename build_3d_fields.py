"""
Computes real 3D electrostatics (variable-permittivity 3D Laplace FEM/FD) and
exact 3D magnetostatics (magpylib finite rectangular cobalt micromagnets) for
the geometry defined in device_params.py and built into dqd_device_3d.step.

Outputs:
  - dqd_fields_3d.npz         : unit-gate 3D basis potentials, 2D (x,z) & (x,y)
                                slices, and unit-magnetization stray B(x,y,z)
  - dqd_fields_3d_preview.png : diagnostic plot of the 3D fields
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import magpylib as magpy

from device_params import (
    X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX, Z_2DEG,
    EPS_OXIDE, EPS_SIGE, EPS_SI,
    GATE_SPECS, GATE_Y_LEN,
    MICROMAGNET_SPECS, CO_MU0_MS_T,
    FIELDS_NPZ_PATH,
)


def permittivity_profile(z_val):
    """Returns relative permittivity eps_r(z) for the Si/SiGe/Al2O3 stack."""
    if z_val > -10.0:
        return EPS_OXIDE
    if -50.0 <= z_val <= -40.0:
        return EPS_SI
    return EPS_SIGE


def build_3d_laplace_operator(x, y, z):
    """
    Builds the symmetric 7-point finite-volume matrix for:
        -div( eps(z) grad(phi) ) = 0
    on half-domain y in [0, Y_MAX] with Neumann symmetry at y = 0,
    Neumann on far side boundaries, and placeholder identity rows on
    Dirichlet boundaries (z = Z_MIN grounded substrate; top gate nodes).
    """
    nx, ny, nz = len(x), len(y), len(z)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dz = z[1] - z[0]

    eps_z = np.array([permittivity_profile(zi) for zi in z])

    # Precompute harmonic-mean face permittivities along z
    eps_zp = np.zeros(nz)
    eps_zm = np.zeros(nz)
    for k in range(nz - 1):
        e_face = 2.0 * eps_z[k] * eps_z[k + 1] / (eps_z[k] + eps_z[k + 1])
        eps_zp[k] = e_face
        eps_zm[k + 1] = e_face
    eps_zp[-1] = eps_z[-1]
    eps_zm[0] = eps_z[0]

    def flat(k, j, i):
        return (k * ny + j) * nx + i

    K, J, I = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    idx = flat(K, J, I).ravel()

    # Interior vs bottom Dirichlet vs top surface (Neumann in gaps, Dirichlet on gates)
    # Gate mask on top face (k == nz - 1)
    gate_masks = {}
    top_is_gate = np.zeros((ny, nx), dtype=bool)
    for name, xc, w, _ in GATE_SPECS:
        mx = np.abs(x - xc) <= 0.5 * w
        my = y <= 0.5 * GATE_Y_LEN
        m2 = np.outer(my, mx)
        gate_masks[name] = m2
        top_is_gate |= m2

    is_dirichlet = (K == 0) | ((K == nz - 1) & top_is_gate)
    is_eq = ~is_dirichlet

    rows, cols, vals = [], [], []

    # Diagonal accumulator for equation nodes
    diag = np.zeros(nx * ny * nz, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    def add_neighbor(mask_active, k_n, j_n, i_n, coeff_arr):
        src = flat(K[mask_active], J[mask_active], I[mask_active])
        dst = flat(k_n[mask_active], j_n[mask_active], i_n[mask_active])
        c = coeff_arr[mask_active]
        rows.append(src)
        cols.append(dst)
        vals.append(-c)
        np.add.at(diag, src, c)

    # X neighbors (Neumann at i=0 and i=nx-1 => mirror doubles inward coupling)
    cx = eps_z[K] * inv_dx2
    add_neighbor(is_eq & (I > 0), K, J, np.maximum(I - 1, 0),
                 np.where(I == nx - 1, 2.0 * cx, cx))
    add_neighbor(is_eq & (I < nx - 1), K, J, np.minimum(I + 1, nx - 1),
                 np.where(I == 0, 2.0 * cx, cx))

    # Y neighbors (Neumann at j=0 symmetry plane and j=ny-1 far wall)
    cy = eps_z[K] * inv_dy2
    add_neighbor(is_eq & (J > 0), K, np.maximum(J - 1, 0), I,
                 np.where(J == ny - 1, 2.0 * cy, cy))
    add_neighbor(is_eq & (J < ny - 1), K, np.minimum(J + 1, ny - 1), I,
                 np.where(J == 0, 2.0 * cy, cy))

    # Z neighbors (Neumann on top gap surface k=nz-1 where not gate)
    cz_m = eps_zm[K] * inv_dz2
    cz_p = eps_zp[K] * inv_dz2
    add_neighbor(is_eq & (K > 0), np.maximum(K - 1, 0), J, I,
                 np.where(K == nz - 1, 2.0 * cz_m, cz_m))
    add_neighbor(is_eq & (K < nz - 1), np.minimum(K + 1, nz - 1), J, I, cz_p)

    # Add diagonal entries for equation rows and 1.0 for Dirichlet rows
    eq_idx = idx[is_eq.ravel()]
    dir_idx = idx[is_dirichlet.ravel()]
    rows.append(eq_idx)
    cols.append(eq_idx)
    vals.append(diag[eq_idx])

    rows.append(dir_idx)
    cols.append(dir_idx)
    vals.append(np.ones_like(dir_idx, dtype=np.float64))

    N = nx * ny * nz
    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )
    return A, gate_masks


def solve_unit_gate_potentials(x, y, z):
    t0 = time.perf_counter()
    nx, ny, nz = len(x), len(y), len(z)
    print(f"Building 3D Laplace matrix ({nx} x {ny} x {nz} = {nx*ny*nz:,} nodes)...")
    A, gate_masks = build_3d_laplace_operator(x, y, z)
    print(f"  Matrix built in {time.perf_counter() - t0:.2f}s (nnz={A.nnz:,}). Factorizing...")

    # Jacobi-preconditioned CG is fast, Wait: A is slightly non-symmetric at
    # Neumann boundary rows, so BiCGSTAB or sparse LU is exact. Let's try LU first.
    t1 = time.perf_counter()
    solve = spla.factorized(A)
    print(f"  LU factorization done in {time.perf_counter() - t1:.2f}s.")

    unit_phi_3d = {}
    top_offset = (nz - 1) * ny * nx
    for name, _, _, _ in GATE_SPECS:
        rhs = np.zeros(nx * ny * nz, dtype=np.float64)
        mask_flat = gate_masks[name].ravel()
        rhs[top_offset:][mask_flat] = 1.0
        sol = solve(rhs).reshape((nz, ny, nx))
        unit_phi_3d[name] = sol.astype(np.float32)
        print(f"  Solved gate {name:6s} | max@2DEG={sol[np.argmin(np.abs(z - Z_2DEG)), 0, :].max():.4f}")

    return unit_phi_3d


def compute_3d_micromagnet_fields(x, y, z):
    """
    Exact analytical 3D stray field B(x,y,z) [Tesla] for saturated cobalt
    rectangular bars (polarization along +z with mu0*M_s = CO_MU0_MS_T) using magpylib.
    """
    magnets = []
    for name, cx, cy, cz, lx, ly, lz in MICROMAGNET_SPECS:
        m = magpy.magnet.Cuboid(
            polarization=(0.0, 0.0, CO_MU0_MS_T),
            dimension=(lx, ly, lz),
            position=(cx, cy, cz),
        )
        magnets.append(m)
    col = magpy.Collection(*magnets)

    # Evaluate on the 2D (z, x) plane at y = 0 (exact match for simulate.py)
    X_xz, Z_xz = np.meshgrid(x, z)
    pts_xz = np.stack([X_xz, np.zeros_like(X_xz), Z_xz], axis=-1)
    B_xz = col.getB(pts_xz)  # shape (nz, nx, 3), units: Tesla

    # Evaluate on the 2D (y, x) plane at z = Z_2DEG (for 3D/in-plane inspection)
    X_xy, Y_xy = np.meshgrid(x, y)
    pts_xy = np.stack([X_xy, Y_xy, np.full_like(X_xy, Z_2DEG)], axis=-1)
    B_xy = col.getB(pts_xy)  # shape (ny, nx, 3), units: Tesla

    return B_xz, B_xy, col


def main():
    # Half-domain in y (symmetry plane y = 0)
    nx, ny_half, nz = 96, 17, 26
    x = np.linspace(X_MIN, X_MAX, nx)
    y_half = np.linspace(0.0, Y_MAX, ny_half)
    z = np.linspace(Z_MIN, Z_MAX, nz)
    idx_2deg = int(np.argmin(np.abs(z - Z_2DEG)))

    unit_phi_3d = solve_unit_gate_potentials(x, y_half, z)

    # Compute exact 3D stray magnetic field (unit magnetization M = +1)
    y_full = np.concatenate([-y_half[:0:-1], y_half])
    B_xz_unit, B_xy_unit, _ = compute_3d_micromagnet_fields(x, y_full, z)

    # Summarize physics at the 2DEG (y=0, z=Z_2DEG)
    phi0_2deg = sum(v * unit_phi_3d[n][idx_2deg, 0, :] for n, _, _, v in GATE_SPECS)
    U0_2deg = -1000.0 * phi0_2deg
    mask1 = (x >= -220) & (x < -110)
    mask2 = (x >= -110) & (x <= 0)
    x_d1 = x[np.where(mask1)[0][np.argmin(U0_2deg[mask1])]]
    x_d2 = x[np.where(mask2)[0][np.argmin(U0_2deg[mask2])]]
    i_d1 = int(np.argmin(np.abs(x - x_d1)))
    i_d2 = int(np.argmin(np.abs(x - x_d2)))

    Bz_2deg = B_xz_unit[idx_2deg, :, 2]
    Bx_2deg = B_xz_unit[idx_2deg, :, 0]
    dBx_dx = np.gradient(Bx_2deg, x)

    print("\n=== 3D Field Summary at 2DEG (y=0, z=-45 nm, M=+1) ===")
    print(f"Dot 1 min: x = {x_d1:.1f} nm | U = {U0_2deg[i_d1]:.1f} meV | "
          f"Bz_stray = {Bz_2deg[i_d1]:+.4f} T | Bx_stray = {Bx_2deg[i_d1]:+.4f} T | "
          f"dBx/dx = {dBx_dx[i_d1]*1000:+.2f} mT/nm")
    print(f"Dot 2 min: x = {x_d2:.1f} nm | U = {U0_2deg[i_d2]:.1f} meV | "
          f"Bz_stray = {Bz_2deg[i_d2]:+.4f} T | Bx_stray = {Bx_2deg[i_d2]:+.4f} T | "
          f"dBx/dx = {dBx_dx[i_d2]*1000:+.2f} mT/nm")
    print(f"SET (x=160 nm): Bz_stray = {Bz_2deg[np.argmin(np.abs(x-160))]:+.4f} T | "
          f"Bx_stray = {Bx_2deg[np.argmin(np.abs(x-160))]:+.4f} T (bounded!)")

    # Lever arms alpha_{dot, gate} = dU/dV = -1000 * phi_i [meV/V]
    alpha_p1_d1 = float(unit_phi_3d["P1"][idx_2deg, 0, i_d1])
    alpha_p2_d1 = float(unit_phi_3d["P2"][idx_2deg, 0, i_d1])
    alpha_p1_d2 = float(unit_phi_3d["P1"][idx_2deg, 0, i_d2])
    alpha_p2_d2 = float(unit_phi_3d["P2"][idx_2deg, 0, i_d2])
    print(f"Lever arms (eV/V): a11={alpha_p1_d1:.3f}, a12={alpha_p2_d1:.3f}, "
          f"a21={alpha_p1_d2:.3f}, a22={alpha_p2_d2:.3f}")

    # Save .npz package
    gate_names = np.array([n for n, _, _, _ in GATE_SPECS])
    unit_phi_xz = np.stack([unit_phi_3d[n][:, 0, :] for n in gate_names], axis=0)
    unit_phi_xy_half = np.stack([unit_phi_3d[n][idx_2deg, :, :] for n in gate_names], axis=0)
    unit_phi_xy = np.concatenate([unit_phi_xy_half[:, :0:-1, :], unit_phi_xy_half], axis=1)

    np.savez_compressed(
        FIELDS_NPZ_PATH,
        x=x,
        y=y_full,
        z=z,
        z_2deg=np.float64(Z_2DEG),
        gate_names=gate_names,
        unit_phi_xz=unit_phi_xz.astype(np.float32),       # (n_gates, nz, nx)
        unit_phi_xy=unit_phi_xy.astype(np.float32),       # (n_gates, ny, nx) at z=Z_2DEG
        B_xz_unit=B_xz_unit.astype(np.float32),           # (nz, nx, 3) at y=0, M=+1
        B_xy_unit=B_xy_unit.astype(np.float32),           # (ny, nx, 3) at z=Z_2DEG, M=+1
        x_dot1=np.float64(x_d1),
        x_dot2=np.float64(x_d2),
    )
    print(f"\nSaved {FIELDS_NPZ_PATH}")

    # Diagnostic preview figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    U0_xz = -1000.0 * sum(v * unit_phi_xz[i] for i, (_, _, _, v) in enumerate(GATE_SPECS))
    U0_xy = -1000.0 * sum(v * unit_phi_xy[i] for i, (_, _, _, v) in enumerate(GATE_SPECS))

    im0 = axes[0, 0].pcolormesh(x, z, U0_xz, shading="auto", cmap="RdBu_r", vmin=-220, vmax=260)
    axes[0, 0].axhline(Z_2DEG, color="lime", ls="--", lw=1.2)
    axes[0, 0].set_title("3D Laplace U(x, y=0, z) [meV]")
    axes[0, 0].set_xlabel("x (nm)")
    axes[0, 0].set_ylabel("z (nm)")
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].pcolormesh(x, y_full, U0_xy, shading="auto", cmap="RdBu_r", vmin=-180, vmax=220)
    axes[0, 1].axvline(x_d1, color="cyan", ls=":", lw=1.0)
    axes[0, 1].axvline(x_d2, color="orange", ls=":", lw=1.0)
    axes[0, 1].set_title("3D Laplace U(x, y, z=-45 nm) [meV]")
    axes[0, 1].set_xlabel("x (nm)")
    axes[0, 1].set_ylabel("y (nm)")
    plt.colorbar(im1, ax=axes[0, 1])

    axes[1, 0].plot(x, Bz_2deg, lw=2.0, label="$B_{z,\\mathrm{stray}}(x)$")
    axes[1, 0].plot(x, Bx_2deg, lw=1.8, ls="--", label="$B_{x,\\mathrm{stray}}(x)$")
    axes[1, 0].axvline(x_d1, color="cyan", ls=":", label="Dot 1")
    axes[1, 0].axvline(x_d2, color="orange", ls=":", label="Dot 2")
    axes[1, 0].set_title("Exact 3D Cobalt Stray Field (magpylib, M=+1)")
    axes[1, 0].set_xlabel("x (nm)")
    axes[1, 0].set_ylabel("B (T)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(x, dBx_dx * 1000.0, color="#d62728", lw=2.0, label="$\\partial B_x / \\partial x$")
    axes[1, 1].axvline(x_d1, color="cyan", ls=":", label="Dot 1")
    axes[1, 1].axvline(x_d2, color="orange", ls=":", label="Dot 2")
    axes[1, 1].set_title("Transverse EDSR Field Gradient (mT/nm)")
    axes[1, 1].set_xlabel("x (nm)")
    axes[1, 1].set_ylabel("mT / nm")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("dqd_fields_3d_preview.png", dpi=130)
    print("Saved dqd_fields_3d_preview.png")


if __name__ == "__main__":
    main()
