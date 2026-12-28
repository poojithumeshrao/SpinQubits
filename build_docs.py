"""Build static GitHub Pages HTML bundles (docs/index.html, docs/2q.html) from web/*.html."""

from pathlib import Path

BASE_URL = "https://poojithumeshrao.github.io/SpinQubits"

SEO_META = {
    "1q": {
        "url": f"{BASE_URL}/",
        "title": "Spin Qubit Simulation — Interactive 3D Si/SiGe Quantum Dot Studio",
        "description": (
            "Free interactive 3D spin qubit simulation in the browser. Explore Si/SiGe quantum dot "
            "electrostatics, cobalt micromagnet Zeeman splitting, EDSR Rabi oscillations, spin-valley "
            "Lindblad master equation dynamics, and single-shot Elzerman readout with live SET current."
        ),
        "keywords": (
            "spin qubit simulation, spin qubit simulator, quantum dot simulator, Si/SiGe spin qubit, "
            "EDSR, Elzerman readout, Rabi oscillations, Lindblad master equation, micromagnet, 2DEG"
        ),
        "app_name": "Spin Qubit 3D Studio (1Q Single Dot)",
        "noscript": (
            "Interactive 3D spin qubit simulation running live in your browser: Si/SiGe single quantum dot "
            "electrostatics, single cobalt micromagnet Zeeman splitting and EDSR drive, 5-level spin-valley "
            "Lindblad master equation solver, live Single-Electron Transistor (SET) current, and Monte Carlo "
            "Elzerman single-shot readout."
        ),
    },
    "st0": {
        "url": f"{BASE_URL}/st0.html",
        "title": "1-Qubit Singlet–Triplet (S–T0) Spin Qubit Simulation — DQD & PSB Readout",
        "description": (
            "Interactive 1-qubit Si/SiGe double quantum dot Singlet–Triplet (S–T0) spin qubit simulation. "
            "Explore S and T energy levels vs detuning ε, ΔBz rotations, exchange J(ε) Ramsey oscillations, "
            "the S–T− avoided crossing, and single-shot Pauli spin blockade (PSB) readout via live SET current."
        ),
        "keywords": (
            "singlet triplet qubit, S-T0 qubit simulation, double quantum dot, Pauli spin blockade, PSB readout, "
            "exchange oscillation, Si/SiGe quantum dot, spin qubit simulator"
        ),
        "app_name": "Spin Qubit 3D Studio (1Q S–T0 DQD)",
        "noscript": (
            "Interactive 1-qubit Singlet–Triplet (S–T0) double quantum dot simulation with S and T energy levels, "
            "ΔB<sub>z</sub> and exchange J(ε) rotations, S–T− avoided crossing leakage, and Pauli spin blockade (PSB) readout."
        ),
    },
    "2q": {
        "url": f"{BASE_URL}/2q.html",
        "title": "2-Qubit Spin Qubit Simulation — Double Quantum Dot, CZ, Bell State & PSB",
        "description": (
            "Interactive 2-qubit Si/SiGe double quantum dot spin qubit simulation in your browser. "
            "Simulate electron shuttling, selective Q1/Q2 EDSR, Fermi-Hubbard exchange CZ gates, "
            "Bell state entanglement, spin-valley hotspots, and Pauli spin blockade (PSB) readout."
        ),
        "keywords": (
            "2 qubit spin qubit simulation, double quantum dot simulator, Pauli spin blockade, "
            "Si/SiGe CZ gate, Bell state quantum dot, spin-valley hotspot, Fermi-Hubbard"
        ),
        "app_name": "Spin Qubit 3D Studio (2Q Double Dot)",
        "noscript": (
            "Interactive 2-qubit Si/SiGe double quantum dot spin qubit simulation: adiabatic shuttling, "
            "selective EDSR on Q1 and Q2, Fermi-Hubbard exchange CZ gate, entangled Bell state preparation "
            "with Wootters concurrence, spin-valley hotspot relaxation, and Pauli spin blockade readout."
        ),
    },
}


def build_seo_block(mode: str) -> str:
    m = SEO_META[mode]
    return f"""  <title>{m['title']}</title>
  <meta name="description" content="{m['description']}" />
  <meta name="keywords" content="{m['keywords']}" />
  <meta name="author" content="Poojith U Rao" />
  <meta name="robots" content="index, follow" />
  <meta name="google-site-verification" content="lFsGB39ErpmQ3plVKRNRYoJrIiFiKcHu1QCqTmdOUm0" />
  <link rel="canonical" href="{m['url']}" />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="{m['title']}" />
  <meta property="og:description" content="{m['description']}" />
  <meta property="og:url" content="{m['url']}" />
  <meta property="og:site_name" content="Spin Qubit 3D Studio" />
  <meta name="twitter:card" content="summary" />
  <meta name="twitter:title" content="{m['title']}" />
  <meta name="twitter:description" content="{m['description']}" />
  <script type="application/ld+json">
  {{
    "@context": "https://schema.org",
    "@type": "WebApplication",
    "name": "{m['app_name']}",
    "url": "{m['url']}",
    "description": "{m['description']}",
    "applicationCategory": "EducationalApplication",
    "operatingSystem": "Any (Web Browser)",
    "isAccessibleForFree": true,
    "offers": {{ "@type": "Offer", "price": "0", "priceCurrency": "USD" }},
    "author": {{ "@type": "Person", "name": "Poojith U Rao" }},
    "codeRepository": "https://github.com/poojithumeshrao/SpinQubits"
  }}
  </script>"""


def build_static(src: str, dst: str, json_file: str, mode: str) -> None:
    txt = Path(src).read_text(encoding="utf-8")

    # Replace title with full SEO block
    title_start = txt.index("  <title>")
    title_end = txt.index("</title>", title_start) + len("</title>")
    txt = txt[:title_start] + build_seo_block(mode) + txt[title_end:]

    # Replace local Plotly with CDN + pure-JS engine + Bloch renderer
    old_plotly = '<script src="/plotly.min.js"></script>'
    new_plotly = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>\n  <script src="./engine.js"></script>'
    assert old_plotly in txt, f"missing plotly tag in {src}"
    txt = txt.replace(old_plotly, new_plotly, 1)
    txt = txt.replace('<script src="/bloch.js"></script>', '<script src="./bloch.js"></script>')

    # Update nav links and add STATIC badge
    txt = txt.replace('href="/1q"', 'href="./index.html"')
    txt = txt.replace('href="/st0"', 'href="./st0.html"')
    txt = txt.replace('href="/2q"', 'href="./2q.html"')
    txt = txt.replace(
        "</h1>",
        ' <span style="font-size:9px;font-weight:700;padding:1px 5px;border-radius:4px;'
        'background:#062b1f;color:#34d399;border:1px solid #047857;vertical-align:middle;'
        'margin-left:4px;">STATIC</span></h1>',
        1,
    )

    # Add crawlable noscript summary right after <body>
    ns = (
        f'\n  <noscript><p style="padding:12px;color:#e2e8f0;background:#0f172a;">'
        f'{SEO_META[mode]["noscript"]} Enable JavaScript to run the live 3D simulation.</p></noscript>'
    )
    txt = txt.replace("<body>", "<body>" + ns, 1)

    # Replace server fetch() calls with in-browser SpinQubitEngine calls
    old_sync = (
        "async function syncParams() {\n"
        '  const r = await fetch("/api/update", { method: "POST", headers: { "Content-Type": "application/json" }, '
        "body: JSON.stringify({ sim: SIM_MODE, params: readParams() }) });\n"
        "  const st = await r.json();\n"
        "  if (!st.error) renderState(st);\n"
        "}"
    )
    new_sync = (
        "let simEngine = null;\n"
        "async function syncParams() {\n"
        "  if (!simEngine) return;\n"
        "  const st = simEngine.updateParams(readParams());\n"
        "  if (!st.error) renderState(st);\n"
        "}"
    )
    assert old_sync in txt, f"missing syncParams in {src}"
    txt = txt.replace(old_sync, new_sync, 1)

    old_pulse = (
        '  const r = await fetch("/api/pulse", { method: "POST", headers: { "Content-Type": "application/json" }, '
        "body: JSON.stringify({ sim: SIM_MODE, kind, params }) });\n"
        "  const st = await r.json();"
    )
    new_pulse = "  if (!simEngine) return;\n  const st = simEngine.applyPulse(kind, params);"
    assert old_pulse in txt, f"missing pulse fetch in {src}"
    txt = txt.replace(old_pulse, new_pulse, 1)

    old_exp = (
        '    const r = await fetch("/api/exp_point", {\n'
        '      method: "POST", headers: { "Content-Type": "application/json" },\n'
        "      body: JSON.stringify({ sim: SIM_MODE, mode, value: val, shots: 24, params: readParams() }),\n"
        "    });\n"
        "    const pt = await r.json();"
    )
    new_exp = "    const pt = simEngine.runExpPoint(mode, val, 24, readParams());"
    assert old_exp in txt, f"missing exp_point fetch in {src}"
    txt = txt.replace(old_exp, new_exp, 1)

    old_boot = (
        "async function boot() {\n"
        "  const r = await fetch(`/api/init?mode=${SIM_MODE}`);\n"
        "  meta = await r.json();\n"
        "  buildSliders(meta.state.params);\n"
        "  initPlots(meta);\n"
        "}"
    )
    engine_cls = "ST0QubitEngine" if mode == "st0" else "SpinQubitEngine"
    new_boot = (
        "async function boot() {\n"
        '  const statusEl = document.getElementById("animStatus");\n'
        f'  if (statusEl) statusEl.textContent = "Loading precomputed 3D field maps ({json_file})...";\n'
        f'  const r = await fetch("./{json_file}");\n'
        f'  if (!r.ok) throw new Error("Failed to load {json_file}: HTTP " + r.status);\n'
        "  const fieldData = await r.json();\n"
        f"  simEngine = new {engine_cls}(fieldData);\n"
        "  meta = simEngine.getInitPayload();\n"
        "  buildSliders(meta.state.params);\n"
        "  initPlots(meta);\n"
        "}"
    )
    assert old_boot in txt, f"missing boot fetch in {src}"
    txt = txt.replace(old_boot, new_boot, 1)

    assert "/api/" not in txt and "/plotly.min.js" not in txt
    Path(dst).write_text(txt, encoding="utf-8")
    print(f"Built {dst} ({len(txt):,} bytes)")


if __name__ == "__main__":
    import shutil
    shutil.copy2("web/bloch.js", "docs/bloch.js")
    print("Copied web/bloch.js -> docs/bloch.js")
    build_static("web/1q.html", "docs/index.html", "fields_1q.json", "1q")
    build_static("web/st0.html", "docs/st0.html", "fields_2q.json", "st0")
    build_static("web/2q.html", "docs/2q.html", "fields_2q_dual.json", "2q")
