# Spin Qubit 3D Studio — Interactive Si/SiGe Quantum Dot Simulation

An interactive, physics-accurate **3D spin qubit simulation** running directly in the browser (zero server required), plus an optional local Python/QuTiP backend.

## Live Demo (GitHub Pages)
- **1-Qubit Single-Dot Studio:** https://poojithumeshrao.github.io/SpinQubits/
- **2-Qubit Double-Dot Studio:** https://poojithumeshrao.github.io/SpinQubits/2q.html

## What You Can Simulate
- **3D gate electrostatics & 2DEG confinement** — Thomas–Fermi screened potential $U(x, y)$ across overlapping screening, barrier, plunger, and SET gates
- **Cobalt micromagnet field & Zeeman splitting** — real magnetic field hysteresis ($B_0$, $M_{\mathrm{Co}}$) and transverse gradient $dB_x/dx$ enabling EDSR
- **5-level spin–valley Lindblad master equation** — exact matrix-exponential propagation with $T_1$, $T_2^*$, valley splitting $E_v$, electron temperature $T_e$, and reservoir coupling $\tau_{\mathrm{res}}$
- **Live SET charge sensor current ($I_{\mathrm{SET}}$)** — see Coulomb blockade stop the current when an electron enters Dot 1, and watch real square blips during **single-shot Gillespie Elzerman readout**
- **Experiments** — live **Rabi oscillations** and **EDSR spectroscopy** built point-by-point from Elzerman shots
- **2-Qubit operations** (`2q.html`) — electron shuttling, selective Q1/Q2 EDSR, exchange **CZ gate**, entangled **Bell state $|\Phi^+\rangle$** with Wootters concurrence, spin–valley hotspots ($E_v \approx E_Z$), and **Pauli Spin Blockade (PSB)** readout

## Run Locally
### Static browser version (no Python needed)
```bash
python3 -m http.server -d docs 8080
```
Open `http://127.0.0.1:8080/` (1Q) and `http://127.0.0.1:8080/2q.html` (2Q).

### Local Python / QuTiP backend (full 18-state 2Q solver)
```bash
python app.py
```
Open `http://127.0.0.1:8050/`.

### Rebuild static GitHub Pages bundle
After editing `web/*.html`:
```bash
python3 build_docs.py
```
After changing chip geometry (`device_params*.py`, `build_3d_fields*.py`):
```bash
python export_static_data.py
```
