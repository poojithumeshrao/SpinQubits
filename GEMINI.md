# Workspace Instructions

## Python Environment
- Always use the `quantum` conda environment when running Python scripts, tests, notebooks, or numerical verifications in this workspace:
  - Python binary: `/mnt/oldhome/poojith/miniconda3/envs/quantum/bin/python`
  - Or via conda: `conda run -n quantum python`
- Do not fall back to the system `python3` environment (which lacks `numpy`, `scipy`, `matplotlib`, and `qutip`).

## Verification
- After changing simulation physics or parameters (e.g., in `simulate.py` or `spin_qubits.ipynb`), run a headless check using the `quantum` environment with `matplotlib.use("Agg")` and a stubbed `plt.show()` to step `update()` and verify the actual physical observables (e.g., norm conservation, `P(↑)`, `P(v+)`, and resonance behavior) rather than relying on syntax checks alone.

## Git Workflow
- After completing and verifying a change, automatically create clean, atomic conventional commits (e.g., `feat:`, `fix:`, `chore:`) on the current branch without waiting to be asked. Never stage generated artifacts excluded by `.gitignore`.
