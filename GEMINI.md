# Workspace Instructions

## Python Environment
- Always use the `quantum` conda environment when running Python scripts, tests, notebooks, or numerical verifications in this workspace:
  - Python binary: `/mnt/oldhome/poojith/miniconda3/envs/quantum/bin/python`
  - Or via conda: `conda run -n quantum python`
- Do not fall back to the system `python3` environment (which lacks `numpy`, `scipy`, `matplotlib`, and `qutip`).

## Simulation-Driven Animations (Zero Hardcoding)
- 100% of animations in this project must reflect the true electron density, probabilities, coherences, and Bloch vectors computed directly by the quantum simulation — **never** hardcode animations anywhere.
- Never use fake/hardcoded effects:
  - No linear probability ramps (`t`, `1 - t`) or constant placeholder segments (`np.full` / `Array(N).fill`) standing in for time-evolving simulation stages (e.g., shuttling, `CZ`, `Bell`, `PSB`).
  - No hardcoded Gaussian blobs or fixed-coordinate glows (`exp(-((x - x0)/w)^2)`). All dot and tunneling densities (`psi_dot1`, `psi_dot2`, `bridge_xy`, `bridge_12_xy`) must be solved on the real potential `U(x, y)` and weighted strictly by solver probabilities/coherences (`p1`, `p2`, `2|ρ_{D1,D2}|`, `S(0,2)`/`S(2,0)` hybridization).
  - No bypassing barrier/Hamiltonian physics (e.g., shuttling and `(1,0) → (1,1)` transfer must run the time-dependent Landau–Zener master equation so a closed barrier genuinely blocks tunneling).
  - No lighting up the reservoir WKB bridge during closed-system inter-dot transitions (`ΔN_tot = 0`); gate it strictly on real dot–reservoir electron flux.
  - Propagate unitary gates (including virtual-Z) step-by-step via the matrix exponential / density matrix rather than hardcoded trig trajectories.
- Keep the Python backend (`app.py`) and static browser engine (`docs/engine.js`) physically consistent and always rebuild `docs/` via `build_docs.py` after editing `web/*.html`.

## Typography & Subscripts
- Never display raw ASCII underscores (`_`) for physics subscripts in user-facing UI text (e.g., write `E<sub>F</sub>`, `E<sub>Z</sub>`, `I<sub>SET</sub>`, `B<sub>z</sub>`, `B<sub>x</sub>`, `ΔB<sub>RES</sub>`, `f<sub>L1</sub>`, `τ<sub>J</sub>`, `τ<sub>res</sub>` instead of `E_F`, `E_Z`, `I_SET`, `B_z`, `B_x`, `ΔB_RES`, `f_L1`, `τ_J`, `τ_res`).
- In DOM elements, always use `.innerHTML = fmtSubs(...)` (never raw `.textContent` when strings may contain physics symbols). Keep `fmtSubs` supporting Greek symbols (`Δ`, `ε`, `σ`, `μ`, `τ`).
- In Plotly **2D SVG** elements (trace `name`, `xaxis.title`, `yaxis.title`, 2D annotations), use HTML `<sub>...</sub>` / `<sup>...</sup>` directly. Note that WebGL `scatter3d` `mode: "text"` and native browser `title="..."` attributes do not render HTML tags, so never put literal `<sub>` tags in those.
- After UI edits, grep `web/*.html` for stray underscores in Plotly `name:`/`title:` strings and `.textContent =` assignments before rebuilding `docs/`.

## Verification
- After changing simulation physics or parameters (e.g., in `simulate.py`, `app.py`, `docs/engine.js`, or `spin_qubits.ipynb`), run headless checks using the `quantum` environment (with `matplotlib.use("Agg")` and a stubbed `plt.show()` for matplotlib scripts) and `node` for `docs/engine.js` to verify actual physical observables (norm/probability conservation, `P(↑)`, `P(v+)`, resonance behavior, closed-barrier blockade, coherence peaking at avoided crossings, and zero hardcoded animation fallbacks) rather than relying on syntax checks alone.

## Git Workflow
- After completing and verifying a change, automatically create clean, atomic conventional commits (e.g., `feat:`, `fix:`, `chore:`) on the current branch without waiting to be asked. Never stage generated artifacts excluded by `.gitignore`.
