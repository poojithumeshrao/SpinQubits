"""
4-Level Spin-Valley Lindblad Master Equation Solver (QuTiP) driven directly
by the real 3D electrostatics (3D Laplace) and 3D magnetostatics (magpylib)
stored in dqd_fields_3d.npz.

Unlike simulate.py (which uses ZEEMAN_SPEEDUP=45 for live picosecond viewing),
this script runs on TRUE physical units (GHz, ns, us, mT, meV) with realistic
T1, T2*, and valley relaxation collapse operators.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qutip as qt

from device_params import GATE_SPECS, VALLEY_STEP_X, FIELDS_NPZ_PATH

# Physical constants
MU_B_MEV_T = 0.057883818     # meV / T
H_MEV_GHZ = 4.135667696e-3   # meV / GHz  (h = 4.1357 ueV/GHz)
HBAR2_OVER_2M = 38.10 / 0.19 # meV * nm^2 (Si transverse mass m* = 0.19 m_e)


def extract_3d_qubit_params(npz_path=FIELDS_NPZ_PATH, B0_ext=0.35, M_mag=1.0,
                            E_v_meV=0.20, dV_probe=0.02):
    """
    Extracts effective single-dot and double-dot spin-valley Hamiltonian
    parameters directly from the precomputed 3D Laplace + magpylib fields.
    """
    data = np.load(npz_path)
    x = data["x"]
    z = data["z"]
    z_2deg = float(data["z_2deg"])
    gate_names = [str(n) for n in data["gate_names"]]
    unit_phi_xz = data["unit_phi_xz"]
    B_xz_unit = data["B_xz_unit"]

    iz = int(np.argmin(np.abs(z - z_2deg)))
    Bz_1d = B0_ext + M_mag * B_xz_unit[iz, :, 2]
    Bx_1d = M_mag * B_xz_unit[iz, :, 0]
    dBx_dx = np.gradient(Bx_1d, x)  # T / nm

    # Equilibrium potential along 2DEG
    voltages = {n: v for n, _, _, v in GATE_SPECS}
    def eval_U(dv_p1=0.0):
        phi = np.zeros_like(x)
        for i, n in enumerate(gate_names):
            v = voltages[n] + (dv_p1 if n == "P1" else 0.0)
            phi += v * unit_phi_xz[i, iz, :]
        return -1000.0 * phi  # meV

    U0 = eval_U(0.0)
    mask1 = (x >= -220) & (x < -110)
    mask2 = (x >= -110) & (x <= 0)

    def parabolic_min(U, mask):
        idxs = np.where(mask)[0]
        k = idxs[int(np.argmin(U[idxs]))]
        k0 = max(k - 1, 0)
        k1 = min(k + 1, len(x) - 1)
        coeffs = np.polyfit(x[k0:k1 + 1], U[k0:k1 + 1], 2)
        x_min = -coeffs[1] / (2.0 * coeffs[0])
        curv = 2.0 * coeffs[0]  # d2U/dx2 in meV / nm^2
        return float(x_min), float(curv)

    x_d1, curv_d1 = parabolic_min(U0, mask1)
    x_d2, curv_d2 = parabolic_min(U0, mask2)

    # EDSR electric-dipole displacement sensitivity dx0/dV_P1 [nm/V]
    x_p, _ = parabolic_min(eval_U(+dV_probe), mask1)
    x_m, _ = parabolic_min(eval_U(-dV_probe), mask1)
    dx_dV = (x_p - x_m) / (2.0 * dV_probe)

    # Local magnetic fields, g-factors, and valley step phase
    def dot_info(xd, curv):
        g_up = 1.998 + 0.008 * np.tanh((xd + 110.0) / 35.0)
        g_lo = g_up - 0.015
        Bz = float(np.interp(xd, x, Bz_1d))
        Bx = float(np.interp(xd, x, Bx_1d))
        B_tot = float(np.hypot(Bz, Bx))
        grad_Bx = float(np.interp(xd, x, dBx_dx))  # T / nm
        phi_v = float(0.35 * np.pi * np.tanh((xd - VALLEY_STEP_X) / 14.0))
        hw_orb = float(np.sqrt(max(2.0 * HBAR2_OVER_2M * curv, 0.0)))
        f_larmor_lo = g_lo * MU_B_MEV_T * B_tot / H_MEV_GHZ  # GHz
        f_larmor_up = g_up * MU_B_MEV_T * B_tot / H_MEV_GHZ  # GHz
        return {
            "x_nm": xd, "Bz_T": Bz, "Bx_T": Bx, "B_tot_T": B_tot,
            "dBx_dx_mT_nm": grad_Bx * 1e3, "g_lo": g_lo, "g_up": g_up,
            "phi_v_rad": phi_v, "hw_orb_meV": hw_orb,
            "f_larmor_lo_GHz": f_larmor_lo, "f_larmor_up_GHz": f_larmor_up,
        }

    d1 = dot_info(x_d1, curv_d1)
    d2 = dot_info(x_d2, curv_d2)
    return {
        "dot1": d1,
        "dot2": d2,
        "dx_dV_nm_per_V": dx_dV,
        "E_v_meV": E_v_meV,
        "delta_Bz_mT": (d1["Bz_T"] - d2["Bz_T"]) * 1e3,
        "delta_fL_GHz": d1["f_larmor_lo_GHz"] - d2["f_larmor_lo_GHz"],
    }


def build_4level_rwa_system(params, V_mw_amp=0.015, detuning_MHz=0.0,
                            T1_us=100.0, T2_star_us=2.0, T1_v_ns=50.0):
    """
    Builds the 4-level (spin x valley) rotating-frame Lindblad system for Dot 1.
    Basis: |spin> x |valley> where spin in {|up_B>, |down_B>} and
    valley in {|v_upper>, |v_lower>} (local eigenbasis).
    """
    d1 = params["dot1"]
    # Driven transverse field amplitude in Tesla (from real 3D Laplace + magpylib)
    delta_Bx_T = abs(params["dx_dV_nm_per_V"] * V_mw_amp * d1["dBx_dx_mT_nm"] * 1e-3)
    # RWA Rabi frequency: f_R = 0.5 * g * mu_B * delta_Bx / h  (in GHz -> MHz)
    # Account for tiny field tilt theta = atan2(Bx, Bz) -> perpendicular component cos(theta)
    theta_b = np.arctan2(d1["Bx_T"], d1["Bz_T"])
    f_rabi_GHz = 0.5 * d1["g_lo"] * MU_B_MEV_T * (delta_Bx_T * np.cos(theta_b)) / H_MEV_GHZ
    omega_r = 2.0 * np.pi * f_rabi_GHz  # rad / ns
    delta_w = 2.0 * np.pi * (detuning_MHz * 1e-3)  # rad / ns

    # Valley-dependent Larmor frequency difference (Zeeman shift between v- and v+)
    df_v_GHz = d1["f_larmor_up_GHz"] - d1["f_larmor_lo_GHz"]
    dw_v = 2.0 * np.pi * df_v_GHz  # rad / ns

    # Pauli operators on |spin> x |valley>
    sz_s = qt.tensor(qt.sigmaz(), qt.qeye(2))
    sx_s = qt.tensor(qt.sigmax(), qt.qeye(2))
    sm_s = qt.tensor(qt.destroy(2), qt.qeye(2))  # |1>=|down> -> |0>=|up>? Use basis(2,1) as |up>
    # Consistent with spin_qubits.ipynb: |0> = |down> (sz=+1), |1> = |up> (sz=-1)
    # So destroy(2): |1> (|up>) -> |0> (|down>)
    p_up_op = qt.tensor(qt.basis(2, 1) * qt.basis(2, 1).dag(), qt.qeye(2))
    p_vu_op = qt.tensor(qt.qeye(2), qt.basis(2, 1) * qt.basis(2, 1).dag())
    proj_v_upper = qt.tensor(qt.qeye(2), qt.basis(2, 1) * qt.basis(2, 1).dag())
    proj_v_lower = qt.tensor(qt.qeye(2), qt.basis(2, 0) * qt.basis(2, 0).dag())
    sm_v = qt.tensor(qt.qeye(2), qt.destroy(2))  # |v_upper> -> |v_lower>

    # Rotating-frame Hamiltonian (rad / ns):
    #   H = 0.5 * delta_w * sz (lower valley)
    #     + 0.5 * (delta_w + dw_v) * sz (upper valley)
    #     + 0.5 * omega_r * sx
    #     + tiny valley-flip coupling induced by driving across the step d(phi_v)/dx
    dphi_dx = (0.35 * np.pi / 14.0) / np.cosh((d1["x_nm"] - VALLEY_STEP_X) / 14.0) ** 2
    dphi_drive = params["dx_dV_nm_per_V"] * V_mw_amp * dphi_dx
    # Projective off-diagonal valley drive ~ (Ev/2) * dphi_drive (strongly detuned in RWA
    # unless E_v ~ E_Z; scale by Lorentzian proximity factor for effective mixing)
    f_v_GHz = params["E_v_meV"] / H_MEV_GHZ
    v_detune_GHz = abs(f_v_GHz - d1["f_larmor_lo_GHz"])
    g_v_eff = 0.5 * (params["E_v_meV"] / H_MEV_GHZ) * 2.0 * np.pi * dphi_drive
    g_sv_leak = g_v_eff * (0.05 / np.hypot(v_detune_GHz, 0.05))
    sx_v = qt.tensor(qt.qeye(2), qt.sigmax())

    H = (
        0.5 * delta_w * sz_s * proj_v_lower
        + 0.5 * (delta_w + dw_v) * sz_s * proj_v_upper
        + 0.5 * omega_r * sx_s
        + 0.5 * g_sv_leak * sx_v
    )

    # Decoherence rates (in 1 / ns)
    gamma_1 = 1.0 / (T1_us * 1e3)
    gamma_phi = max(1.0 / (T2_star_us * 1e3) - 0.5 * gamma_1, 0.0)
    gamma_v = 1.0 / T1_v_ns
    c_ops = [
        np.sqrt(gamma_1) * sm_s,
        np.sqrt(gamma_phi / 2.0) * sz_s,
        np.sqrt(gamma_v) * sm_v,
    ]
    psi0 = qt.tensor(qt.basis(2, 0), qt.basis(2, 0))  # |down_B, v_lower>
    return H, psi0, c_ops, [p_up_op, p_vu_op], f_rabi_GHz * 1e3  # Rabi in MHz


def main():
    params = extract_3d_qubit_params(B0_ext=0.35, M_mag=1.0, E_v_meV=0.20)
    d1, d2 = params["dot1"], params["dot2"]

    print("=== Extracted 3D Spin-Valley Parameters (real units, NO speedup) ===")
    print(f"Dot 1 (x={d1['x_nm']:.1f} nm): Bz={d1['Bz_T']:.4f} T, Bx={d1['Bx_T']:+.4f} T, "
          f"dBx/dx={d1['dBx_dx_mT_nm']:+.2f} mT/nm, f_L(v-)={d1['f_larmor_lo_GHz']:.3f} GHz, "
          f"hw_orb={d1['hw_orb_meV']:.2f} meV")
    print(f"Dot 2 (x={d2['x_nm']:.1f} nm): Bz={d2['Bz_T']:.4f} T, Bx={d2['Bx_T']:+.4f} T, "
          f"dBx/dx={d2['dBx_dx_mT_nm']:+.2f} mT/nm, f_L(v-)={d2['f_larmor_lo_GHz']:.3f} GHz, "
          f"hw_orb={d2['hw_orb_meV']:.2f} meV")
    print(f"Addressability: dBz(D1-D2)={params['delta_Bz_mT']:+.1f} mT | "
          f"df_L={params['delta_fL_GHz']:+.3f} GHz")
    print(f"EDSR sensitivity: dx0/dV_P1 = {params['dx_dV_nm_per_V']:.2f} nm/V")

    # 1. Resonant Rabi oscillations (V_mw = 15 mV, T1=100 us, T2*=2 us)
    V_mw = 0.015
    t_ns = np.linspace(0.0, 2000.0, 250)
    H, psi0, c_ops, e_ops, f_rabi_MHz = build_4level_rwa_system(
        params, V_mw_amp=V_mw, detuning_MHz=0.0, T1_us=100.0, T2_star_us=2.0, T1_v_ns=50.0
    )
    res = qt.mesolve(H, psi0, t_ns, c_ops=c_ops, e_ops=e_ops)
    p_up = np.asarray(res.expect[0])
    p_vu = np.asarray(res.expect[1])
    pi_time_ns = 500.0 / f_rabi_MHz if f_rabi_MHz > 0 else np.inf
    print(f"\nEDSR Drive (V_mw={V_mw*1e3:.0f} mV): f_Rabi={f_rabi_MHz:.2f} MHz | "
          f"pi-time={pi_time_ns:.1f} ns | max P(up)={p_up.max():.4f} | max P(v+)={p_vu.max():.5f}")

    # 2. 2D Rabi Chevron (detuning vs duration)
    detunings_MHz = np.linspace(-6.0, 6.0, 31)
    t_chev = np.linspace(0.0, 1200.0, 80)
    chevron = np.zeros((len(detunings_MHz), len(t_chev)))
    for i, df in enumerate(detunings_MHz):
        Hi, psi0i, c_opsi, e_opsi, _ = build_4level_rwa_system(
            params, V_mw_amp=V_mw, detuning_MHz=df, T1_us=100.0, T2_star_us=2.0, T1_v_ns=50.0
        )
        ri = qt.mesolve(Hi, psi0i, t_chev, c_ops=c_opsi, e_ops=[e_opsi[0]])
        chevron[i, :] = np.asarray(ri.expect[0])

    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(t_ns, p_up, color="#9467bd", lw=2.0, label="$P(|\\uparrow_B\\rangle)$")
    axes[0].plot(t_ns, p_vu, color="#ff7f0e", lw=1.6, ls="--", label="$P(v_+)$ leakage")
    axes[0].set_title(f"4-Level Spin-Valley Rabi ($f_R$={f_rabi_MHz:.2f} MHz, $T_2^*$ = 2 $\\mu$s)")
    axes[0].set_xlabel("EDSR Pulse Duration (ns)")
    axes[0].set_ylabel("Population")
    axes[0].set_ylim(-0.04, 1.04)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    im = axes[1].imshow(
        chevron, origin="lower",
        extent=[t_chev[0], t_chev[-1], detunings_MHz[0], detunings_MHz[-1]],
        aspect="auto", cmap="magma", vmin=0.0, vmax=1.0
    )
    axes[1].set_title("Spin-Valley EDSR Rabi Chevron (QuTiP Lindblad)")
    axes[1].set_xlabel("EDSR Pulse Duration (ns)")
    axes[1].set_ylabel("Detuning $\\Delta f$ (MHz)")
    plt.colorbar(im, ax=axes[1], label="$P(|\\uparrow_B\\rangle)$")

    plt.tight_layout()
    plt.savefig("lindblad_3d_results.png", dpi=130)
    print("Saved lindblad_3d_results.png")


if __name__ == "__main__":
    main()
