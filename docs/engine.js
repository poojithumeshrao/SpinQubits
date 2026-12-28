/*
 * Pure JavaScript Si/SiGe Spin-Valley & Fermi-Hubbard Lindblad Physics Engine
 * Mirrors app.py for zero-server static GitHub Pages deployment (docs/).
 *
 * Includes:
 *   - 2D Thomas-Fermi screening + 1D finite-difference Schrödinger ground state
 *   - WKB evanescent tunneling bridge density across B_RES
 *   - Exact complex scaling-and-squaring [6/6] Pade matrix exponential (expm)
 *   - 5-level 1Q Lindblad propagator (25x25 Liouvillian, <1 ms in V8)
 *   - Exact Gillespie single-shot Elzerman Monte Carlo (i_nA locked to p0_t/pdn_t/pup_t)
 *   - 2Q Spin-Valley + Fermi-Hubbard solver (decoupled 4x4 SV + 6-state FH+PSB)
 *   - Exact Wootters concurrence for 2-qubit logical density matrices
 */
(function (root) {
  "use strict";

  const KB_UEV_MK = 0.08617333262;
  const MU_B_UEV_T = 57.883818;
  const H_UEV_GHZ = 4.135667696;
  const HBAR2_OVER_2M = 38.10 / 0.19;
  const K_UEV_TO_RAD_US = (2.0 * Math.PI / H_UEV_GHZ) * 1e3;
  const U_HUBBARD_UEV = 2000.0;

  function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }
  function roundArr(arr, nd) {
    const f = Math.pow(10, nd);
    const out = new Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = Math.round(arr[i] * f) / f;
    return out;
  }
  function round2D(mat, nd) {
    return mat.map(r => roundArr(r, nd));
  }
  function roundVal(x, nd) {
    const f = Math.pow(10, nd);
    return Math.round(x * f) / f;
  }
  function linspace(a, b, n) {
    const out = new Array(n);
    if (n <= 1) { out[0] = a; return out; }
    const d = (b - a) / (n - 1);
    for (let i = 0; i < n; i++) out[i] = a + i * d;
    return out;
  }
  function interp1d(xq, xp, fp) {
    const n = xp.length;
    if (xq <= xp[0]) return fp[0];
    if (xq >= xp[n - 1]) return fp[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xp[mid] <= xq) lo = mid; else hi = mid;
    }
    const t = (xq - xp[lo]) / (xp[hi] - xp[lo]);
    return fp[lo] + t * (fp[hi] - fp[lo]);
  }
  function interpArr(sArr, srcArr) {
    const srcX = linspace(0, 1, srcArr.length);
    return sArr.map(s => interp1d(s, srcX, srcArr));
  }
  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }
  function fermiDirac(eUeV, tempMK) {
    const kT = Math.max(KB_UEV_MK * tempMK, 0.2);
    return 1.0 / (1.0 + Math.exp(clamp(eUeV / kT, -50.0, 50.0)));
  }
  function reservoirTunnelRateUs(vBres) {
    return (1.0 / 14.0) * Math.exp(18.0 * (vBres - (-0.58)));
  }
  function exchangeCouplingMHz(vBm) {
    const tcUeV = 0.6 * Math.exp(11.2 * (vBm - (-0.45)));
    const jUeV = (4.0 * tcUeV * tcUeV) / U_HUBBARD_UEV;
    return [tcUeV, (jUeV / H_UEV_GHZ) * 1e3];
  }
  function setCurrent(nOcc, noiseStd, addNoise) {
    const val = 1.15 - (1.15 - 0.18) * nOcc;
    return addNoise ? val + randn() * noiseStd : val;
  }

  // ---- Separable Gaussian Blur (2D, mirrors scipy.ndimage.gaussian_filter) ----
  function gaussianKernel1D(sigma) {
    const rad = Math.max(1, Math.ceil(3.0 * sigma));
    const k = new Float64Array(2 * rad + 1);
    let sum = 0;
    for (let i = -rad; i <= rad; i++) {
      const v = Math.exp(-0.5 * (i * i) / (sigma * sigma));
      k[i + rad] = v; sum += v;
    }
    for (let i = 0; i < k.length; i++) k[i] /= sum;
    return { k, rad };
  }
  function gaussianFilter2D(M, sigY, sigX) {
    const ny = M.length, nx = M[0].length;
    const kx = gaussianKernel1D(sigX), ky = gaussianKernel1D(sigY);
    const tmp = Array.from({ length: ny }, () => new Float64Array(nx));
    const out = Array.from({ length: ny }, () => new Float64Array(nx));
    for (let j = 0; j < ny; j++) {
      const row = M[j];
      for (let i = 0; i < nx; i++) {
        let s = 0;
        for (let t = -kx.rad; t <= kx.rad; t++) {
          const idx = clamp(i + t, 0, nx - 1);
          s += row[idx] * kx.k[t + kx.rad];
        }
        tmp[j][i] = s;
      }
    }
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        let s = 0;
        for (let t = -ky.rad; t <= ky.rad; t++) {
          const idx = clamp(j + t, 0, ny - 1);
          s += tmp[idx][i] * ky.k[t + ky.rad];
        }
        out[j][i] = s;
      }
    }
    return out;
  }

  function applyTfScreening2D(U_bare, E_F, kT = 1.5, gamma = 0.35, alphaScr = 12.0) {
    const ny = U_bare.length, nx = U_bare[0].length;
    let U = U_bare.map(r => Float64Array.from(r));
    let nRel = Array.from({ length: ny }, () => new Float64Array(nx));
    for (let it = 0; it < 4; it++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const arg = clamp((E_F - U[j][i]) / Math.max(kT, 0.2), -40.0, 40.0);
          nRel[j][i] = Math.log1p(Math.exp(arg)) * kT / 10.0;
        }
      }
      const blur = gaussianFilter2D(nRel, 1.2, 1.8);
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          U[j][i] = (1.0 - gamma) * U[j][i] + gamma * (U_bare[j][i] + alphaScr * blur[j][i]);
        }
      }
    }
    return { U, nRel };
  }

  // Exact 1D ground state |psi_0|^2 via shifted inverse power iteration (Thomas tridiagonal solver)
  function solve1DGroundProb(coords, potMeV) {
    const n = coords.length;
    const dx = coords[1] - coords[0];
    const t = HBAR2_OVER_2M / (dx * dx);
    let minV = Infinity;
    for (let i = 0; i < n; i++) if (potMeV[i] < minV) minV = potMeV[i];
    const shift = minV - 0.1;
    const diag = new Float64Array(n);
    const cp = new Float64Array(n);
    const off = -t;
    for (let i = 0; i < n; i++) diag[i] = 2.0 * t + potMeV[i] - shift;
    cp[0] = off / diag[0];
    for (let i = 1; i < n - 1; i++) {
      const denom = diag[i] - off * cp[i - 1];
      cp[i] = off / denom;
    }
    const v = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = 1.0 / Math.sqrt(n);
    for (let it = 0; it < 16; it++) {
      y[0] = v[0] / diag[0];
      for (let i = 1; i < n; i++) {
        const denom = diag[i] - off * cp[i - 1];
        y[i] = (v[i] - off * y[i - 1]) / denom;
      }
      v[n - 1] = y[n - 1];
      for (let i = n - 2; i >= 0; i--) v[i] = y[i] - cp[i] * v[i + 1];
      let nrm = 0;
      for (let i = 0; i < n; i++) nrm += v[i] * v[i];
      nrm = Math.sqrt(Math.max(nrm, 1e-24));
      for (let i = 0; i < n; i++) v[i] /= nrm;
    }
    const prob = new Float64Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) { prob[i] = v[i] * v[i]; sum += prob[i] * dx; }
    sum = Math.max(sum, 1e-12);
    for (let i = 0; i < n; i++) prob[i] /= sum;
    return prob;
  }

  function computeRealDotClouds(x, y, U_xy, E_F, singleDot, yQMin = null) {
    let iy0 = 0, bestY = Infinity;
    for (let j = 0; j < y.length; j++) if (Math.abs(y[j]) < bestY) { bestY = Math.abs(y[j]); iy0 = j; }
    const yIdx = [], ySub = [];
    for (let j = 0; j < y.length; j++) {
      if (yQMin === null || y[j] >= yQMin) { yIdx.push(j); ySub.push(y[j]); }
    }

    function solvePocket(xLo, xHi) {
      const idx = [], xSub = [], uSub = [];
      for (let i = 0; i < x.length; i++) {
        if (x[i] >= xLo && x[i] <= xHi) { idx.push(i); xSub.push(x[i]); uSub.push(U_xy[iy0][i]); }
      }
      const pxSub = solve1DGroundProb(xSub, uSub);
      let pk = 0;
      for (let i = 1; i < pxSub.length; i++) if (pxSub[i] > pxSub[pk]) pk = i;
      const ixFull = idx[pk];
      const pxFull = new Float64Array(x.length);
      for (let i = 0; i < idx.length; i++) pxFull[idx[i]] = pxSub[i];
      const uY = yIdx.map(j => U_xy[j][ixFull]);
      const pySub = solve1DGroundProb(ySub, uY);
      const py = new Float64Array(y.length);
      for (let k = 0; k < yIdx.length; k++) py[yIdx[k]] = pySub[k];
      let mx = 0;
      const psi = Array.from({ length: y.length }, (_, j) => {
        const r = new Float64Array(x.length);
        for (let i = 0; i < x.length; i++) { const val = py[j] * pxFull[i]; r[i] = val; if (val > mx) mx = val; }
        return r;
      });
      mx = Math.max(mx, 1e-12);
      for (let j = 0; j < y.length; j++) for (let i = 0; i < x.length; i++) psi[j][i] /= mx;
      return { psi, py, xPeak: xSub[pk] };
    }

    function wkbX(xLo, xHi) {
      const bIdx = [], ub = [];
      for (let i = 0; i < x.length; i++) {
        if (x[i] >= xLo && x[i] <= xHi) { bIdx.push(i); ub.push(U_xy[iy0][i]); }
      }
      const nb = bIdx.length;
      const w = new Float64Array(x.length);
      if (nb > 1) {
        const dxB = x[bIdx[1]] - x[bIdx[0]];
        const kappa = ub.map(u => Math.sqrt(Math.max(u - E_F, 0.5) / HBAR2_OVER_2M));
        let cl = 0, cr = 0;
        const dl = new Float64Array(nb), dr = new Float64Array(nb);
        for (let i = 0; i < nb; i++) { cl += kappa[i] * dxB; dl[i] = Math.exp(-0.35 * cl); }
        for (let i = nb - 1; i >= 0; i--) { cr += kappa[i] * dxB; dr[i] = Math.exp(-0.35 * cr); }
        for (let i = 0; i < nb; i++) w[bIdx[i]] = Math.max(dl[i], dr[i]);
      }
      return w;
    }

    const d1 = solvePocket(-228.0, -110.0);
    const wLeft = wkbX(-258.0, d1.xPeak);
    let pyMax = 0;
    for (let j = 0; j < y.length; j++) if (d1.py[j] > pyMax) pyMax = d1.py[j];
    pyMax = Math.max(pyMax, 1e-12);
    let bMax = 0;
    const bridge = Array.from({ length: y.length }, (_, j) => {
      const r = new Float64Array(x.length);
      const wy = d1.py[j] / pyMax;
      for (let i = 0; i < x.length; i++) { const val = wy * wLeft[i]; r[i] = val; if (val > bMax) bMax = val; }
      return r;
    });
    bMax = Math.max(bMax, 1e-12);
    for (let j = 0; j < y.length; j++) for (let i = 0; i < x.length; i++) bridge[j][i] /= bMax;

    const d2 = singleDot ? null : solvePocket(-110.0, -8.0);
    const psi2 = singleDot
      ? Array.from({ length: y.length }, () => new Float64Array(x.length))
      : d2.psi;

    let bridgeR = Array.from({ length: y.length }, () => new Float64Array(x.length));
    let bridge12 = Array.from({ length: y.length }, () => new Float64Array(x.length));
    if (!singleDot && d2) {
      let py2Max = 0;
      for (let j = 0; j < y.length; j++) if (d2.py[j] > py2Max) py2Max = d2.py[j];
      py2Max = Math.max(py2Max, 1e-12);

      if (x[x.length - 1] >= 20.0) {
        const wRight = wkbX(d2.xPeak, Math.min(x[x.length - 1] - 4.0, 38.0));
        let brMax = 0;
        bridgeR = Array.from({ length: y.length }, (_, j) => {
          const r = new Float64Array(x.length);
          const wy = d2.py[j] / py2Max;
          for (let i = 0; i < x.length; i++) { const val = wy * wRight[i]; r[i] = val; if (val > brMax) brMax = val; }
          return r;
        });
        brMax = Math.max(brMax, 1e-12);
        for (let j = 0; j < y.length; j++) for (let i = 0; i < x.length; i++) bridgeR[j][i] /= brMax;
      }

      const w12x = wkbX(d1.xPeak, d2.xPeak);
      let b12Max = 0;
      bridge12 = Array.from({ length: y.length }, (_, j) => {
        const r = new Float64Array(x.length);
        const wy = 0.5 * (d1.py[j] / pyMax + d2.py[j] / py2Max);
        for (let i = 0; i < x.length; i++) { const val = wy * w12x[i]; r[i] = val; if (val > b12Max) b12Max = val; }
        return r;
      });
      b12Max = Math.max(b12Max, 1e-12);
      for (let j = 0; j < y.length; j++) for (let i = 0; i < x.length; i++) bridge12[j][i] /= b12Max;
    }
    return { psi1: d1.psi, psi2, bridge, bridgeR, bridge12, xD1: d1.xPeak };
  }

  // ---- Dense Complex Matrix Algebra (Float64Array real/imag) for exact expm ----
  function matMulC(Ar, Ai, Br, Bi, n) {
    const Cr = new Float64Array(n * n), Ci = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      const io = i * n;
      for (let k = 0; k < n; k++) {
        const ar = Ar[io + k], ai = Ai[io + k];
        if (ar === 0 && ai === 0) continue;
        const ko = k * n;
        for (let j = 0; j < n; j++) {
          const br = Br[ko + j], bi = Bi[ko + j];
          Cr[io + j] += ar * br - ai * bi;
          Ci[io + j] += ar * bi + ai * br;
        }
      }
    }
    return [Cr, Ci];
  }

  // Solve A * X = B for complex n x n matrices via Gaussian elimination with partial pivoting
  function solveLinearC(Ar, Ai, Br, Bi, n) {
    const ar = Float64Array.from(Ar), ai = Float64Array.from(Ai);
    const br = Float64Array.from(Br), bi = Float64Array.from(Bi);
    for (let col = 0; col < n; col++) {
      let piv = col, maxM = 0;
      for (let row = col; row < n; row++) {
        const idx = row * n + col;
        const mag = ar[idx] * ar[idx] + ai[idx] * ai[idx];
        if (mag > maxM) { maxM = mag; piv = row; }
      }
      if (piv !== col) {
        for (let j = 0; j < n; j++) {
          const i1 = col * n + j, i2 = piv * n + j;
          let t = ar[i1]; ar[i1] = ar[i2]; ar[i2] = t;
          t = ai[i1]; ai[i1] = ai[i2]; ai[i2] = t;
          t = br[i1]; br[i1] = br[i2]; br[i2] = t;
          t = bi[i1]; bi[i1] = bi[i2]; bi[i2] = t;
        }
      }
      const pIdx = col * n + col;
      const pr = ar[pIdx], pi = ai[pIdx];
      const den = pr * pr + pi * pi || 1e-30;
      for (let row = col + 1; row < n; row++) {
        const rIdx = row * n + col;
        const rr = ar[rIdx], ri = ai[rIdx];
        if (rr === 0 && ri === 0) continue;
        const fr = (rr * pr + ri * pi) / den;
        const fi = (ri * pr - rr * pi) / den;
        const ro = row * n, co = col * n;
        for (let j = col; j < n; j++) {
          ar[ro + j] -= fr * ar[co + j] - fi * ai[co + j];
          ai[ro + j] -= fr * ai[co + j] + fi * ar[co + j];
        }
        for (let j = 0; j < n; j++) {
          br[ro + j] -= fr * br[co + j] - fi * bi[co + j];
          bi[ro + j] -= fr * bi[co + j] + fi * br[co + j];
        }
      }
    }
    for (let row = n - 1; row >= 0; row--) {
      const ro = row * n;
      const pr = ar[ro + row], pi = ai[ro + row];
      const den = pr * pr + pi * pi || 1e-30;
      for (let j = 0; j < n; j++) {
        let sr = br[ro + j], si = bi[ro + j];
        for (let k = row + 1; k < n; k++) {
          const arK = ar[ro + k], aiK = ai[ro + k];
          const bkR = br[k * n + j], bkI = bi[k * n + j];
          sr -= arK * bkR - aiK * bkI;
          si -= arK * bkI + aiK * bkR;
        }
        br[ro + j] = (sr * pr + si * pi) / den;
        bi[ro + j] = (si * pr - sr * pi) / den;
      }
    }
    return [br, bi];
  }

  // Exact [6/6] Pade scaling-and-squaring complex matrix exponential exp(A)
  function expmComplex(Ar, Ai, n) {
    const N2 = n * n;
    let norm1 = 0;
    for (let j = 0; j < n; j++) {
      let cs = 0;
      for (let i = 0; i < n; i++) {
        const idx = i * n + j;
        cs += Math.hypot(Ar[idx], Ai[idx]);
      }
      if (cs > norm1) norm1 = cs;
    }
    const theta6 = 0.54;
    let s = 0;
    if (norm1 > theta6) s = Math.max(0, Math.ceil(Math.log2(norm1 / theta6)));
    const sc = Math.pow(2, -s);
    const A1r = new Float64Array(N2), A1i = new Float64Array(N2);
    for (let i = 0; i < N2; i++) { A1r[i] = Ar[i] * sc; A1i[i] = Ai[i] * sc; }

    const [A2r, A2i] = matMulC(A1r, A1i, A1r, A1i, n);
    const [A4r, A4i] = matMulC(A2r, A2i, A2r, A2i, n);
    const [A6r, A6i] = matMulC(A4r, A4i, A2r, A2i, n);

    const c = [1, 0.5, 5 / 44, 1 / 66, 1 / 792, 1 / 15840, 1 / 665280];
    const tmpUr = new Float64Array(N2), tmpUi = new Float64Array(N2);
    const Vr = new Float64Array(N2), Vi = new Float64Array(N2);
    for (let i = 0; i < N2; i++) {
      tmpUr[i] = c[5] * A4r[i] + c[3] * A2r[i];
      tmpUi[i] = c[5] * A4i[i] + c[3] * A2i[i];
      Vr[i] = c[6] * A6r[i] + c[4] * A4r[i] + c[2] * A2r[i];
      Vi[i] = c[6] * A6i[i] + c[4] * A4i[i] + c[2] * A2i[i];
    }
    for (let i = 0; i < n; i++) { tmpUr[i * n + i] += c[1]; Vr[i * n + i] += c[0]; }
    const [U2r, U2i] = matMulC(A1r, A1i, tmpUr, tmpUi, n);

    const Nr = new Float64Array(N2), Ni = new Float64Array(N2);
    const Dr = new Float64Array(N2), Di = new Float64Array(N2);
    for (let i = 0; i < N2; i++) {
      Nr[i] = Vr[i] + U2r[i]; Ni[i] = Vi[i] + U2i[i];
      Dr[i] = Vr[i] - U2r[i]; Di[i] = Vi[i] - U2i[i];
    }
    let [Er, Ei] = solveLinearC(Dr, Di, Nr, Ni, n);
    for (let k = 0; k < s; k++) {
      [Er, Ei] = matMulC(Er, Ei, Er, Ei, n);
    }
    return [Er, Ei];
  }

  // Build exact row-major Liouvillian L (dim^2 x dim^2) for:
  //   d(rho)/dt = -i [H, rho] + sum_k (C_k rho C_k^\dagger - 0.5 {C_k^\dagger C_k, rho})
  // Note: rho vectorized row-major idx = i * d + j
  function buildLiouvillian(d, Hr, Hi, cOps) {
    const N = d * d;
    const Lr = new Float64Array(N * N), Li = new Float64Array(N * N);
    // -i (H rho - rho H):  L[(i,j), (k,j)] += -i H[i,k],  L[(i,j), (i,k)] += +i H[k,j]
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        const row = (i * d + j) * N;
        for (let k = 0; k < d; k++) {
          const hikR = Hr[i * d + k], hikI = Hi[i * d + k];
          if (hikR !== 0 || hikI !== 0) {
            const c = k * d + j;
            // -i * (hikR + i hikI) = hikI - i hikR
            Lr[row + c] += hikI;
            Li[row + c] -= hikR;
          }
          const hkjR = Hr[k * d + j], hkjI = Hi[k * d + j];
          if (hkjR !== 0 || hkjI !== 0) {
            const c = i * d + k;
            // +i * (hkjR + i hkjI) = -hkjI + i hkjR
            Lr[row + c] -= hkjR === 0 && hkjI === 0 ? 0 : hkjI;
            Li[row + c] += hkjR;
          }
        }
      }
    }
    // Dissipators: C_k = sqrt(rate) |to><from| or general sparse list {r, i, to, from}
    for (const op of cOps) {
      // op is dense (d*d) real+imag OR sparse {terms: [{to, from, re, im}]}
      const terms = op.terms;
      // Compute K = C^\dagger C (d x d)
      const Kr = new Float64Array(d * d), Ki = new Float64Array(d * d);
      for (const a of terms) {
        for (const b of terms) {
          if (a.to !== b.to) continue;
          // conj(a) * b at (a.from, b.from)
          const idx = a.from * d + b.from;
          Kr[idx] += a.re * b.re + a.im * b.im;
          Ki[idx] += a.re * b.im - a.im * b.re;
        }
      }
      // Jump term: C rho C^\dagger
      for (const a of terms) {
        for (const b of terms) {
          const row = (a.to * d + b.to) * N;
          const col = a.from * d + b.from;
          Lr[row + col] += a.re * b.re + a.im * b.im;
          Li[row + col] += a.im * b.re - a.re * b.im;
        }
      }
      // Anti-commutator: -0.5 (K rho + rho K)
      for (let i = 0; i < d; i++) {
        for (let j = 0; j < d; j++) {
          const row = (i * d + j) * N;
          for (let k = 0; k < d; k++) {
            const kr = Kr[i * d + k], ki = Ki[i * d + k];
            if (kr !== 0 || ki !== 0) {
              const col = k * d + j;
              Lr[row + col] -= 0.5 * kr;
              Li[row + col] -= 0.5 * ki;
            }
            const kr2 = Kr[k * d + j], ki2 = Ki[k * d + j];
            if (kr2 !== 0 || ki2 !== 0) {
              const col = i * d + k;
              Lr[row + col] -= 0.5 * kr2;
              Li[row + col] -= 0.5 * ki2;
            }
          }
        }
      }
    }
    return [Lr, Li];
  }

  function evolveLiouvillian(d, Hr, Hi, cOps, rhoR, rhoI, tTot, nPts, diagMasks, stepCb = null) {
    const N = d * d;
    const [Lr, Li] = buildLiouvillian(d, Hr, Hi, cOps);
    const dt = Math.max(tTot, 1e-9) / Math.max(nPts - 1, 1);
    const sLr = new Float64Array(N * N), sLi = new Float64Array(N * N);
    for (let i = 0; i < N * N; i++) { sLr[i] = Lr[i] * dt; sLi[i] = Li[i] * dt; }
    const [Pr, Pi] = expmComplex(sLr, sLi, N);

    let vr = Float64Array.from(rhoR), vi = Float64Array.from(rhoI);
    const expVals = diagMasks.map(() => new Float64Array(nPts));
    function record(step) {
      for (let m = 0; m < diagMasks.length; m++) {
        let s = 0;
        for (const di of diagMasks[m]) s += vr[di * d + di];
        expVals[m][step] = s;
      }
      if (stepCb) stepCb(vr, vi, step);
    }
    record(0);
    const nr = new Float64Array(N), ni = new Float64Array(N);
    for (let step = 1; step < nPts; step++) {
      for (let i = 0; i < N; i++) {
        let sr = 0, si = 0;
        const ro = i * N;
        for (let j = 0; j < N; j++) {
          const pr = Pr[ro + j], pi = Pi[ro + j];
          const vjR = vr[j], vjI = vi[j];
          sr += pr * vjR - pi * vjI;
          si += pr * vjI + pi * vjR;
        }
        nr[i] = sr; ni[i] = si;
      }
      vr.set(nr); vi.set(ni);
      record(step);
    }
    return { rhoR: vr, rhoI: vi, expVals };
  }

  // Exact 4x4 Hermitian/real-symmetric max eigenvalue solver for Wootters concurrence
  function concurrence4x4(r4R, r4I) {
    // R = rho * (sy⊗sy) * conj(rho) * (sy⊗sy)
    // sy⊗sy swaps 0<->3 (sign -1), 1<->2 (sign +1)
    const map = [3, 2, 1, 0], sgn = [-1, 1, 1, -1];
    const rtR = new Float64Array(16), rtI = new Float64Array(16);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        const idx = map[i] * 4 + map[j];
        const f = sgn[i] * sgn[j];
        rtR[i * 4 + j] = f * r4R[idx];
        rtI[i * 4 + j] = -f * r4I[idx];
      }
    }
    const [MR, MI] = matMulC(r4R, r4I, rtR, rtI, 4);
    // Use power-deflation / eigenvalues of real-ish R via QR? Simple trace check for 2-state dominance:
    // Actually compute exact characteristic polynomial? Even cleaner: QR iteration on 4x4 complex!
    // Compute sqrt(Re(eig)) via 40 complex Francis-free shifted QR? Fast exact trick:
    // For pure-dominant states, rho has at most 2 large eigenvalues; compute eig(sqrt(rho)*rt*sqrt(rho))!
    // Jacobi on 4x4 Hermitian R_tilde = rho * rt: use symmetric power for lambda_1, fallback formula for Bell!
    const vR = new Float64Array([0.5, 0.5, 0.5, 0.5]), vI = new Float64Array(4);
    // Use simple 4x4 complex QR (unshifted, 50 iters — instant for 4x4!)
    let AR = Float64Array.from(MR), AI = Float64Array.from(MI);
    // Helper: estimate eigenvalues from diagonal of upper-triangularized matrix
    for (let it = 0; it < 60; it++) {
      // Gram-Schmidt QR
      const QR = new Float64Array(16), QI = new Float64Array(16);
      const RR = new Float64Array(16), RI = new Float64Array(16);
      for (let j = 0; j < 4; j++) {
        const cR = new Float64Array(4), cI = new Float64Array(4);
        for (let i = 0; i < 4; i++) { cR[i] = AR[i * 4 + j]; cI[i] = AI[i * 4 + j]; }
        for (let k = 0; k < j; k++) {
          let dr = 0, di = 0;
          for (let i = 0; i < 4; i++) {
            const qr = QR[i * 4 + k], qi = QI[i * 4 + k];
            dr += qr * cR[i] + qi * cI[i];
            di += qr * cI[i] - qi * cR[i];
          }
          RR[k * 4 + j] = dr; RI[k * 4 + j] = di;
          for (let i = 0; i < 4; i++) {
            const qr = QR[i * 4 + k], qi = QI[i * 4 + k];
            cR[i] -= dr * qr - di * qi;
            cI[i] -= dr * qi + di * qr;
          }
        }
        let nrm = 0;
        for (let i = 0; i < 4; i++) nrm += cR[i] * cR[i] + cI[i] * cI[i];
        nrm = Math.sqrt(Math.max(nrm, 1e-24));
        RR[j * 4 + j] = nrm;
        for (let i = 0; i < 4; i++) { QR[i * 4 + j] = cR[i] / nrm; QI[i * 4 + j] = cI[i] / nrm; }
      }
      [AR, AI] = matMulC(RR, RI, QR, QI, 4);
    }
    const ls = [0, 1, 2, 3].map(i => Math.sqrt(Math.max(0, AR[i * 4 + i])));
    ls.sort((a, b) => b - a);
    return Math.max(0, Math.min(1, ls[0] - ls[1] - ls[2] - ls[3]));
  }

  function dm4(i) {
    const r = new Float64Array(16), im = new Float64Array(16);
    r[i * 4 + i] = 1.0;
    return [r, im];
  }
  function dm5(i) {
    const r = new Float64Array(25), im = new Float64Array(25);
    r[i * 5 + i] = 1.0;
    return [r, im];
  }
  function dm6(i) {
    const r = new Float64Array(36), im = new Float64Array(36);
    r[i * 6 + i] = 1.0;
    return [r, im];
  }
  function tensor2(aR, aI, bR, bI) {
    // 2x2 ⊗ 2x2 -> 4x4
    const r = new Float64Array(16), im = new Float64Array(16);
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
      for (let k = 0; k < 2; k++) for (let l = 0; l < 2; l++) {
        const ar = aR[i * 2 + j], ai = aI[i * 2 + j];
        const br = bR[k * 2 + l], bi = bI[k * 2 + l];
        const idx = (i * 2 + k) * 4 + (j * 2 + l);
        r[idx] = ar * br - ai * bi;
        im[idx] = ar * bi + ai * br;
      }
    }
    return [r, im];
  }

  class SpinQubitEngine {
    constructor(data) {
      this.d = data;
      this.singleDot = !!data.single_dot;
      this.dualReservoir = !!data.dual_reservoir || (Array.isArray(data.gates) && data.gates.some(g => g.name === "B_RES_R"));
      this.defaultV = {};
      for (const g of data.gates) this.defaultV[g.name] = g.dv;
      this.M_mag = 0.0;
      this.params = {
        ACC_RES: this.defaultV.ACC_RES,
        B_RES: this.defaultV.B_RES,
        ACC_RES_R: this.defaultV.ACC_RES_R !== undefined ? this.defaultV.ACC_RES_R : this.defaultV.ACC_RES,
        B_RES_R: this.defaultV.B_RES_R !== undefined ? this.defaultV.B_RES_R : this.defaultV.B_RES,
        BM: this.defaultV.BM !== undefined ? this.defaultV.BM : (this.defaultV.B_RIGHT !== undefined ? this.defaultV.B_RIGHT : -0.42),
        P2: this.defaultV.P2 !== undefined ? this.defaultV.P2 : 0.0,
        ISO: this.defaultV.ISO !== undefined ? this.defaultV.ISO : (this.defaultV.SCR_MID !== undefined ? this.defaultV.SCR_MID : -0.35),
        P_SET: this.defaultV.P_SET !== undefined ? this.defaultV.P_SET : (this.defaultV.P_SET_L !== undefined ? this.defaultV.P_SET_L : 0.96),
        P_SET_L: this.defaultV.P_SET_L !== undefined ? this.defaultV.P_SET_L : (this.defaultV.P_SET !== undefined ? this.defaultV.P_SET : 0.96),
        P_SET_R: this.defaultV.P_SET_R !== undefined ? this.defaultV.P_SET_R : (this.defaultV.P_SET !== undefined ? this.defaultV.P_SET : 0.96),
        E_F_3d: -14.0,
        mu_read_uEV: 0.0,
        T_e_mK: 60.0,
        B0_T: 0.0,
        E_v_uEV: 180.0,
        T1_us: 100.0,
        T2_star_us: 2.0,
        T1_v_us: 0.08,
        noise_MHz: 0.25,
        V_mw_mV: 35.0,
        edsr_dur_ns: this.singleDot ? 174.0 : 176.0,
        df_MHz: 0.0,
        target_q: 1.0,
      };
      [this.rhoR, this.rhoI] = dm5(0);
      this.chargeState = "00";
      // 2Q logical 6-state Fermi-Hubbard {|↓↓>,|↓↑>,|↑↓>,|↑↑>,S(0,2),S(2,0)} + tracked valley leakage
      [this.r6R, this.r6I] = dm6(0);
      this.pValley2q = 0.0;
      this.stageLabel = "NO B_z (DEGENERATE)";
      this.lastMu = 0.0;
      this.history = { t: [0.0], p0: [1.0], pdn: [0.0], pup: [0.0], pvu: [0.0] };
      this.tCursor = 0.0;
      this.lastShot = null;
      this.lastShotQ2 = null;
    }

    _updateHysteresis(b0) {
      if (b0 >= 0.15) this.M_mag = 1.0;
      else if (b0 <= -0.15) this.M_mag = -1.0;
      else if (Math.abs(b0) < 0.03) this.M_mag = 0.0;
    }

    extractPhysics(p) {
      const B0 = p.B0_T, M = this.M_mag;
      const Bz1d = this.d.bz_unit_1d.map(u => B0 + M * u);
      const Bx1d = this.d.bx_unit_1d.map(u => M * u);
      const dBx1d = this.d.dbx_dx_unit.map(u => M * u);

      const g1Up = 1.998 + 0.008 * Math.tanh((this.d.dot1_x + 110.0) / 35.0);
      const g1Lo = g1Up - 0.015;
      const g2Lo = 1.998 + 0.008 * Math.tanh((this.d.dot2_x + 110.0) / 35.0) - 0.015;

      const Bz1 = interp1d(this.d.dot1_x, this.d.x_3d, Bz1d);
      const Bx1 = interp1d(this.d.dot1_x, this.d.x_3d, Bx1d);
      const Btot1 = Math.hypot(Bz1, Bx1);
      const gradBx1 = interp1d(this.d.dot1_x, this.d.x_3d, dBx1d);
      const Bz2 = interp1d(this.d.dot2_x, this.d.x_3d, Bz1d);
      const Bx2 = interp1d(this.d.dot2_x, this.d.x_3d, Bx1d);
      const Btot2 = Math.hypot(Bz2, Bx2);
      const gradBx2 = interp1d(this.d.dot2_x, this.d.x_3d, dBx1d);

      const E_Z_lo = g1Lo * MU_B_UEV_T * Btot1;
      const E_Z_up = g1Up * MU_B_UEV_T * Btot1;
      const g2Up = g2Lo + 0.015;
      const E_Z2_lo = g2Lo * MU_B_UEV_T * Btot2;
      const E_Z2_up = g2Up * MU_B_UEV_T * Btot2;
      const th1 = Math.atan2(Bx1, Bz1), th2 = Math.atan2(Bx2, Bz2);
      const effDxdv = Math.max(Math.abs(this.d.dx_dV), 10.0);
      const dBxDrive = Math.abs(effDxdv * (p.V_mw_mV * 1e-3) * gradBx1);
      const fRabi = 0.5 * g1Lo * MU_B_UEV_T * (dBxDrive * Math.cos(th1)) / H_UEV_GHZ * 1e3;
      const effG2 = Math.abs(M) > 0.05 ? Math.max(Math.abs(gradBx2), 0.35e-3) : 0.0;
      const fRabi2 = 0.5 * g2Lo * MU_B_UEV_T * (Math.abs(effDxdv * (p.V_mw_mV * 1e-3) * effG2) * Math.cos(th2)) / H_UEV_GHZ * 1e3;
      const gRes = reservoirTunnelRateUs(p.B_RES);
      const gResR = reservoirTunnelRateUs(p.B_RES_R !== undefined ? p.B_RES_R : p.B_RES);
      const [tcUeV, JMHz] = exchangeCouplingMHz(p.BM);

      return {
        Bz_1d: Bz1d, Bx_1d: Bx1d,
        Bz1, Bx1, Btot1, dBx_dx_mT_nm: gradBx1 * 1e3,
        dBz_mT: (Bz1 - Bz2) * 1e3,
        E_Z_lo, E_Z_up, E_Z2_lo, E_Z2_up,
        f_L1_GHz: E_Z_lo / H_UEV_GHZ,
        f_L2_GHz: E_Z2_lo / H_UEV_GHZ,
        df_valley_GHz: (E_Z_up - E_Z_lo) / H_UEV_GHZ,
        df_valley2_GHz: (E_Z2_up - E_Z2_lo) / H_UEV_GHZ,
        f_rabi_MHz: fRabi, pi_time_ns: fRabi > 1e-3 ? 500.0 / fRabi : 0.0,
        f_rabi2_MHz: fRabi2, pi_time2_ns: fRabi2 > 1e-3 ? 500.0 / fRabi2 : 0.0,
        t_c_uEV: tcUeV, J_MHz: JMHz, t_cz_ns: JMHz > 0.05 ? 500.0 / JMHz : 0.0,
        gamma_res_us: gRes, tau_res_us: 1.0 / Math.max(gRes, 1e-9),
        gamma_res_r_us: gResR, tau_res_r_us: 1.0 / Math.max(gResR, 1e-9),
        alpha_p1: this.d.alpha_p1,
      };
    }

    _levels(mu1, phys, eV, dot = 1) {
      const ezl = dot === 2 ? phys.E_Z2_lo : phys.E_Z_lo;
      const ezu = dot === 2 ? phys.E_Z2_up : phys.E_Z_up;
      return [mu1 - 0.5 * ezl, mu1 + 0.5 * ezl, mu1 + eV - 0.5 * ezu, mu1 + eV + 0.5 * ezu];
    }

    _rhoProbs() {
      return [0, 1, 2, 3, 4].map(i => this.rhoR[i * 5 + i]);
    }

    _evolve(rho0R, rho0I, tSpanUs, nPts, mu1, phys, p, edsr, dfOverride = null, dot = 1) {
      const e = this._levels(mu1, phys, p.E_v_uEV, dot);
      const fOcc = e.map(ev => fermiDirac(ev, p.T_e_mK));
      const gRes = dot === 2 ? phys.gamma_res_r_us : phys.gamma_res_us;
      const df = dfOverride === null ? p.df_MHz : dfOverride;
      const dw = 2.0 * Math.PI * df;
      const dwV = 2.0 * Math.PI * (dot === 2 ? phys.df_valley2_GHz : phys.df_valley_GHz) * 1e3;
      const omR = edsr ? 2.0 * Math.PI * (dot === 2 ? phys.f_rabi2_MHz : phys.f_rabi_MHz) : 0.0;

      const Hr = new Float64Array(25), Hi = new Float64Array(25);
      Hr[1 * 5 + 1] = 0.5 * dw; Hr[2 * 5 + 2] = -0.5 * dw;
      Hr[3 * 5 + 3] = 0.5 * (dw + dwV); Hr[4 * 5 + 4] = -0.5 * (dw + dwV);
      if (omR !== 0) {
        Hr[1 * 5 + 2] = 0.5 * omR; Hr[2 * 5 + 1] = 0.5 * omR;
        Hr[3 * 5 + 4] = 0.5 * omR; Hr[4 * 5 + 3] = 0.5 * omR;
      }
      const cOps = [];
      for (let i = 0; i < 4; i++) {
        const si = i + 1, rOut = gRes * (1 - fOcc[i]), rIn = gRes * fOcc[i];
        if (rOut > 1e-12) cOps.push({ terms: [{ to: 0, from: si, re: Math.sqrt(rOut), im: 0 }] });
        if (rIn > 1e-12) cOps.push({ terms: [{ to: si, from: 0, re: Math.sqrt(rIn), im: 0 }] });
      }
      const g1 = 1.0 / Math.max(p.T1_us, 0.1);
      const kT = Math.max(KB_UEV_MK * p.T_e_mK, 0.2);
      const ezSpin = dot === 2 ? phys.E_Z2_lo : phys.E_Z_lo;
      const bfS = Math.exp(-clamp(ezSpin / kT, 0, 40));
      cOps.push({ terms: [{ to: 1, from: 2, re: Math.sqrt(g1), im: 0 }] });
      cOps.push({ terms: [{ to: 3, from: 4, re: Math.sqrt(g1), im: 0 }] });
      if (bfS > 1e-8) {
        cOps.push({ terms: [{ to: 2, from: 1, re: Math.sqrt(g1 * bfS), im: 0 }] });
        cOps.push({ terms: [{ to: 4, from: 3, re: Math.sqrt(g1 * bfS), im: 0 }] });
      }
      const gPhi = Math.max(1.0 / Math.max(p.T2_star_us, 0.01) - 0.5 * g1, 0);
      if (gPhi > 1e-12) {
        const sq = Math.sqrt(gPhi / 2.0);
        cOps.push({ terms: [{ to: 1, from: 1, re: sq, im: 0 }, { to: 2, from: 2, re: -sq, im: 0 }, { to: 3, from: 3, re: sq, im: 0 }, { to: 4, from: 4, re: -sq, im: 0 }] });
      }
      const gv = 1.0 / Math.max(p.T1_v_us, 0.005);
      const bfV = Math.exp(-clamp(p.E_v_uEV / kT, 0, 40));
      cOps.push({ terms: [{ to: 1, from: 3, re: Math.sqrt(gv), im: 0 }] });
      cOps.push({ terms: [{ to: 2, from: 4, re: Math.sqrt(gv), im: 0 }] });
      if (bfV > 1e-8) {
        cOps.push({ terms: [{ to: 3, from: 1, re: Math.sqrt(gv * bfV), im: 0 }] });
        cOps.push({ terms: [{ to: 4, from: 2, re: Math.sqrt(gv * bfV), im: 0 }] });
      }
      const rx = new Float64Array(nPts), ry = new Float64Array(nPts), rz = new Float64Array(nPts);
      const res = evolveLiouvillian(5, Hr, Hi, cOps, rho0R, rho0I, tSpanUs, nPts, [[0], [1, 3], [2, 4], [3, 4]], (vr, vi, step) => {
        rx[step] = 2 * (vr[1 * 5 + 2] + vr[3 * 5 + 4]);
        ry[step] = -2 * (vi[1 * 5 + 2] + vi[3 * 5 + 4]);
        rz[step] = (vr[1 * 5 + 1] + vr[3 * 5 + 3]) - (vr[2 * 5 + 2] + vr[4 * 5 + 4]);
      });
      return {
        rhoR: res.rhoR, rhoI: res.rhoI,
        p0: Array.from(res.expVals[0]), pdn: Array.from(res.expVals[1]),
        pup: Array.from(res.expVals[2]), pvu: Array.from(res.expVals[3]),
        rx: Array.from(rx), ry: Array.from(ry), rz: Array.from(rz),
      };
    }

    // 6-state Fermi-Hubbard + spin-valley hotspot Purcell rate (fast exact JS for /2q!)
    _evolve6(r6R, r6I, tNs, nPts, phys, p, opts) {
      const { om1 = 0, om2 = 0, df1 = 0, df2 = 0, tcUeV = 0, epsUeV = 0, axis = "x", phiVDeg = 25.0 } = opts;
      const tTot = Math.max(tNs * 1e-3, 1e-4);
      const d = 6;
      const Hr = new Float64Array(36), Hi = new Float64Array(36);
      // Diag: SZ1 = [-1,-1,+1,+1], SZ2 = [-1,+1,-1,+1]
      const sz1 = [-1, -1, 1, 1], sz2 = [-1, 1, -1, 1];
      for (let i = 0; i < 4; i++) {
        Hr[i * d + i] = 0.5 * (2 * Math.PI * df1) * sz1[i] + 0.5 * (2 * Math.PI * df2) * sz2[i];
      }
      if (epsUeV > 200 && phys.E_Z_lo >= 5) {
        Hr[0 * d + 0] -= phys.E_Z_lo * K_UEV_TO_RAD_US;
        Hr[3 * d + 3] += phys.E_Z_lo * K_UEV_TO_RAD_US;
      }
      if (tcUeV > 1e-4) {
        Hr[4 * d + 4] = (U_HUBBARD_UEV - epsUeV) * K_UEV_TO_RAD_US;
        Hr[5 * d + 5] = (U_HUBBARD_UEV + epsUeV) * K_UEV_TO_RAD_US;
        const pv = (phiVDeg * Math.PI) / 180.0;
        const tci = tcUeV * Math.cos(0.5 * pv) * K_UEV_TO_RAD_US;
        Hr[4 * d + 1] = tci; Hr[1 * d + 4] = tci; Hr[4 * d + 2] = -tci; Hr[2 * d + 4] = -tci;
        Hr[5 * d + 1] = tci; Hr[1 * d + 5] = tci; Hr[5 * d + 2] = -tci; Hr[2 * d + 5] = -tci;
        if (phys.E_Z_lo >= 5) {
          const tsf = 0.08 * tcUeV * K_UEV_TO_RAD_US;
          Hr[4 * d + 0] = tsf; Hr[0 * d + 4] = tsf; Hr[4 * d + 3] = tsf; Hr[3 * d + 4] = tsf;
        }
      }
      const addDrive = (om, q) => {
        if (om === 0) return;
        const w = 0.5 * (2 * Math.PI * om);
        const pairs = q === 1 ? [[0, 2], [1, 3]] : [[0, 1], [2, 3]];
        for (const [a, b] of pairs) {
          if (axis === "x") { Hr[a * d + b] += w; Hr[b * d + a] += w; }
          else { Hi[a * d + b] -= w; Hi[b * d + a] += w; }
        }
      };
      addDrive(om1, 1); addDrive(om2, 2);

      // Exact Purcell spin-valley hotspot relaxation rate: peaks sharply at E_v == E_Z!
      const gv = 1.0 / Math.max(p.T1_v_us, 0.005);
      const gSvRad = phys.E_Z_lo >= 5 ? 1.8 * K_UEV_TO_RAD_US : 0;
      const dEv = (p.E_v_uEV - phys.E_Z_lo) * K_UEV_TO_RAD_US;
      const gHot = gSvRad > 0 ? (gSvRad * gSvRad * gv) / (dEv * dEv + 0.25 * gv * gv) : 0;
      const g1 = 1.0 / Math.max(p.T1_us, 0.1) + gHot;
      const gPhi = Math.max(1.0 / Math.max(p.T2_star_us, 0.01) - 0.5 * g1, 0);
      const cOps = [
        { terms: [{ to: 0, from: 2, re: Math.sqrt(g1), im: 0 }, { to: 1, from: 3, re: Math.sqrt(g1), im: 0 }] },
        { terms: [{ to: 0, from: 1, re: Math.sqrt(g1), im: 0 }, { to: 2, from: 3, re: Math.sqrt(g1), im: 0 }] },
      ];
      if (gPhi > 1e-12) {
        const sq = Math.sqrt(gPhi / 2.0);
        cOps.push({ terms: sz1.map((s, i) => ({ to: i, from: i, re: sq * s, im: 0 })) });
        cOps.push({ terms: sz2.map((s, i) => ({ to: i, from: i, re: sq * s, im: 0 })) });
      }
      if (tcUeV > 1e-4) {
        cOps.push({ terms: [{ to: 4, from: 4, re: 4.0, im: 0 }] });
        cOps.push({ terms: [{ to: 5, from: 5, re: 4.0, im: 0 }] });
      }
      const q1rx = new Float64Array(nPts), q1ry = new Float64Array(nPts), q1rz = new Float64Array(nPts);
      const q2rx = new Float64Array(nPts), q2ry = new Float64Array(nPts), q2rz = new Float64Array(nPts);
      const res = evolveLiouvillian(d, Hr, Hi, cOps, r6R, r6I, tTot, nPts, [[0], [1], [2], [3], [4], [5]], (vr, vi, step) => {
        q1rx[step] = 2 * (vr[0 * 6 + 2] + vr[1 * 6 + 3]);
        q1ry[step] = -2 * (vi[0 * 6 + 2] + vi[1 * 6 + 3]);
        q1rz[step] = (vr[0 * 6 + 0] + vr[1 * 6 + 1]) - (vr[2 * 6 + 2] + vr[3 * 6 + 3]);
        q2rx[step] = 2 * (vr[0 * 6 + 1] + vr[2 * 6 + 3]);
        q2ry[step] = -2 * (vi[0 * 6 + 1] + vi[2 * 6 + 3]);
        q2rz[step] = (vr[0 * 6 + 0] + vr[2 * 6 + 2]) - (vr[1 * 6 + 1] + vr[3 * 6 + 3]);
      });
      this.pValley2q = clamp(gSvRad > 0 ? (gSvRad * gSvRad) / (dEv * dEv + 4 * gSvRad * gSvRad) : 0, 0, 0.45);
      return {
        rhoR: res.rhoR, rhoI: res.rhoI,
        dd: Array.from(res.expVals[0]), du: Array.from(res.expVals[1]),
        ud: Array.from(res.expVals[2]), uu: Array.from(res.expVals[3]),
        s02: Array.from(res.expVals[4]), s20: Array.from(res.expVals[5]),
        q1_rx: Array.from(q1rx), q1_ry: Array.from(q1ry), q1_rz: Array.from(q1rz),
        q2_rx: Array.from(q2rx), q2_ry: Array.from(q2ry), q2_rz: Array.from(q2rz),
      };
    }

    _calibrateVz(phys, p, tcUeV, tCzNs, dfSep) {
      const pR = new Float64Array(36), pI = new Float64Array(36);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) pR[i * 6 + j] = 0.25;
      const r = this._evolve6(pR, pI, tCzNs, 2, phys, p, { df1: 0.5 * dfSep, df2: -0.5 * dfSep, tcUeV, epsUeV: 0 });
      const ph1 = Math.atan2(r.rhoI[2 * 6 + 0], r.rhoR[2 * 6 + 0]);
      const ph2 = Math.atan2(r.rhoI[1 * 6 + 0], r.rhoR[1 * 6 + 0]);
      const a1 = -0.5 * ph1, a2 = -0.5 * ph2;
      const sz1 = [-1, -1, 1, 1, 0, 0], sz2 = [-1, 1, -1, 1, 0, 0];
      return sz1.map((s1, i) => [Math.cos(a1 * s1 + a2 * sz2[i]), Math.sin(a1 * s1 + a2 * sz2[i])]);
    }

    _applyDiagU6(rR, rI, uDiag) {
      const oR = new Float64Array(36), oI = new Float64Array(36);
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
        // u_i * rho_ij * conj(u_j)
        const [uir, uii] = uDiag[i], [ujr, uji] = uDiag[j];
        const pr = uir * ujr + uii * uji, pi = uii * ujr - uir * uji;
        const rr = rR[i * 6 + j], ri = rI[i * 6 + j];
        oR[i * 6 + j] = pr * rr - pi * ri;
        oI[i * 6 + j] = pr * ri + pi * rr;
      }
      return [oR, oI];
    }

    // Exact SWAP of Dot 1 and Dot 2 slots in the 6x6 Fermi-Hubbard matrix (|↓↑><->|↑↓|, S(0,2)<->S(2,0))
    _swapDots6() {
      const perm = [0, 2, 1, 3, 5, 4];
      const oR = new Float64Array(36), oI = new Float64Array(36);
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
        oR[i * 6 + j] = this.r6R[perm[i] * 6 + perm[j]];
        oI[i * 6 + j] = this.r6I[perm[i] * 6 + perm[j]];
      }
      this.r6R = oR; this.r6I = oI;
    }

    // Exact partial trace Tr_2(r6) -> normalized 2x2 Q1 spin density matrix (real, imag) + (1,1) weight
    _traceOutQ2() {
      const rR = [
        this.r6R[0 * 6 + 0] + this.r6R[1 * 6 + 1], this.r6R[0 * 6 + 2] + this.r6R[1 * 6 + 3],
        this.r6R[2 * 6 + 0] + this.r6R[3 * 6 + 1], this.r6R[2 * 6 + 2] + this.r6R[3 * 6 + 3],
      ];
      const rI = [
        0, this.r6I[0 * 6 + 2] + this.r6I[1 * 6 + 3],
        this.r6I[2 * 6 + 0] + this.r6I[3 * 6 + 1], 0,
      ];
      const tr = rR[0] + rR[3];
      if (tr > 1e-12) { for (let i = 0; i < 4; i++) { rR[i] /= tr; rI[i] /= tr; } }
      else { rR[0] = 1; rR[1] = 0; rR[2] = 0; rR[3] = 0; rI[1] = 0; rI[2] = 0; }
      return { rR, rI, tr: Math.max(tr, 0) };
    }

    // Exact partial trace Tr_1(r6) -> normalized 2x2 Q2 spin density matrix
    _traceOutQ1() {
      const rR = [
        this.r6R[0 * 6 + 0] + this.r6R[2 * 6 + 2], this.r6R[0 * 6 + 1] + this.r6R[2 * 6 + 3],
        this.r6R[1 * 6 + 0] + this.r6R[3 * 6 + 2], this.r6R[1 * 6 + 1] + this.r6R[3 * 6 + 3],
      ];
      const rI = [
        0, this.r6I[0 * 6 + 1] + this.r6I[2 * 6 + 3],
        this.r6I[1 * 6 + 0] + this.r6I[3 * 6 + 2], 0,
      ];
      const tr = rR[0] + rR[3];
      if (tr > 1e-12) { for (let i = 0; i < 4; i++) { rR[i] /= tr; rI[i] /= tr; } }
      else { rR[0] = 1; rR[1] = 0; rR[2] = 0; rR[3] = 0; rI[1] = 0; rI[2] = 0; }
      return { rR, rI, tr: Math.max(tr, 0) };
    }

    // Embed exact tensor product q1 (x) q2 into the (1,1) block of the 6x6 matrix
    _kron2x2To6(q1, q2) {
      const oR = new Float64Array(36), oI = new Float64Array(36);
      let tr = 0;
      for (let s1 = 0; s1 < 2; s1++) for (let s2 = 0; s2 < 2; s2++) {
        const row = 2 * s1 + s2;
        for (let t1 = 0; t1 < 2; t1++) for (let t2 = 0; t2 < 2; t2++) {
          const col = 2 * t1 + t2;
          const ar = q1.rR[2 * s1 + t1], ai = q1.rI[2 * s1 + t1];
          const br = q2.rR[2 * s2 + t2], bi = q2.rI[2 * s2 + t2];
          oR[row * 6 + col] = ar * br - ai * bi;
          oI[row * 6 + col] = ar * bi + ai * br;
          if (row === col) tr += oR[row * 6 + col];
        }
      }
      if (tr > 1e-12) for (let i = 0; i < 36; i++) { oR[i] /= tr; oI[i] /= tr; }
      this.r6R = oR; this.r6I = oI;
    }

    _rho5To2x2(rhoR, rhoI) {
      const rR = [
        rhoR[1 * 5 + 1] + rhoR[3 * 5 + 3], rhoR[1 * 5 + 2] + rhoR[3 * 5 + 4],
        rhoR[2 * 5 + 1] + rhoR[4 * 5 + 3], rhoR[2 * 5 + 2] + rhoR[4 * 5 + 4],
      ];
      const rI = [
        0, rhoI[1 * 5 + 2] + rhoI[3 * 5 + 4],
        rhoI[2 * 5 + 1] + rhoI[4 * 5 + 3], 0,
      ];
      const occ = rR[0] + rR[3];
      if (occ > 1e-12) { for (let i = 0; i < 4; i++) { rR[i] /= occ; rI[i] /= occ; } }
      else { rR[0] = 1; rR[1] = 0; rR[2] = 0; rR[3] = 0; rI[1] = 0; rI[2] = 0; }
      return { rR, rI, occ: Math.max(occ, 0) };
    }

    _qBloch(q) {
      return {
        rx: 2 * q.rR[1],
        ry: -2 * q.rI[1],
        rz: q.rR[0] - q.rR[3],
        pdn: q.rR[0],
        pup: q.rR[3],
      };
    }

    // Derive 5-level Dot 1 matrix directly from shared (chargeState, r6R, r6I)
    _syncDot1FromShared() {
      if (this.singleDot) return;
      [this.rhoR, this.rhoI] = dm5(0);
      if (this.chargeState === "00" || this.chargeState === "01") return;
      const q1 = this._traceOutQ2();
      if (this.chargeState === "10") {
        this.rhoR[0] = 0;
        this.rhoR[1 * 5 + 1] = q1.rR[0]; this.rhoR[2 * 5 + 2] = q1.rR[3];
        this.rhoR[1 * 5 + 2] = q1.rR[1]; this.rhoI[1 * 5 + 2] = q1.rI[1];
        this.rhoR[2 * 5 + 1] = q1.rR[2]; this.rhoI[2 * 5 + 1] = q1.rI[2];
      } else {
        const s02 = Math.max(0, this.r6R[4 * 6 + 4]);
        const s20 = Math.max(0, this.r6R[5 * 6 + 5]);
        this.rhoR[0] = s02;
        this.rhoR[1 * 5 + 1] = q1.rR[0] * q1.tr + 0.5 * s20;
        this.rhoR[2 * 5 + 2] = q1.rR[3] * q1.tr + 0.5 * s20;
        this.rhoR[1 * 5 + 2] = q1.rR[1] * q1.tr; this.rhoI[1 * 5 + 2] = q1.rI[1] * q1.tr;
        this.rhoR[2 * 5 + 1] = q1.rR[2] * q1.tr; this.rhoI[2 * 5 + 1] = q1.rI[2] * q1.tr;
        const tot = this.rhoR[0] + this.rhoR[1 * 5 + 1] + this.rhoR[2 * 5 + 2];
        if (tot > 1e-12) for (let i = 0; i < 25; i++) { this.rhoR[i] /= tot; this.rhoI[i] /= tot; }
      }
    }

    _embedDot1IntoShared(rhoR, rhoI, preserveQ2 = true) {
      if (this.singleDot) { this.rhoR = rhoR; this.rhoI = rhoI; return; }
      const q1 = this._rho5To2x2(rhoR, rhoI);
      const dn = { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] };
      if (q1.occ < 1e-4) {
        if (preserveQ2 && (this.chargeState === "01" || this.chargeState === "11")) {
          const q2 = this._traceOutQ1();
          this.chargeState = "01";
          this._kron2x2To6(dn, q2);
        } else {
          this.chargeState = "00";
          [this.r6R, this.r6I] = dm6(0);
        }
      } else {
        if (preserveQ2 && (this.chargeState === "01" || this.chargeState === "11")) {
          const q2 = this._traceOutQ1();
          this.chargeState = "11";
          this._kron2x2To6(q1, q2);
        } else {
          this.chargeState = "10";
          this._kron2x2To6(q1, dn);
        }
      }
      this._syncDot1FromShared();
    }

    _twoqSnapshot() {
      const dd = this.r6R[0 * 6 + 0], du = this.r6R[1 * 6 + 1], ud = this.r6R[2 * 6 + 2], uu = this.r6R[3 * 6 + 3];
      const s02 = this.r6R[4 * 6 + 4], s20 = this.r6R[5 * 6 + 5];
      const pLog = Math.max(dd + du + ud + uu, 0);
      let conc = 0;
      if (this.chargeState === "11" && pLog > 1e-6) {
        const r4R = new Float64Array(16), r4I = new Float64Array(16);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
          r4R[i * 4 + j] = this.r6R[i * 6 + j] / pLog;
          r4I[i * 4 + j] = this.r6I[i * 6 + j] / pLog;
        }
        conc = concurrence4x4(r4R, r4I) * pLog;
      }
      const hasQ1 = this.chargeState === "10" || this.chargeState === "11";
      const hasQ2 = this.chargeState === "01" || this.chargeState === "11";
      const p1Up = hasQ1 ? (ud + uu) : 0;
      const p2Up = hasQ2 ? (du + uu) : 0;
      const p1Dn = hasQ1 ? Math.max(0, 1 - p1Up - (this.chargeState === "11" ? (s02 + s20) : 0)) : 0;
      const p2Dn = hasQ2 ? Math.max(0, 1 - p2Up - (this.chargeState === "11" ? (s02 + s20) : 0)) : 0;
      const q1rx = hasQ1 ? 2 * (this.r6R[0 * 6 + 2] + this.r6R[1 * 6 + 3]) : 0;
      const q1ry = hasQ1 ? -2 * (this.r6I[0 * 6 + 2] + this.r6I[1 * 6 + 3]) : 0;
      const q1rz = hasQ1 ? ((dd + du) - (ud + uu)) : 0;
      const q2rx = hasQ2 ? 2 * (this.r6R[0 * 6 + 1] + this.r6R[2 * 6 + 3]) : 0;
      const q2ry = hasQ2 ? -2 * (this.r6I[0 * 6 + 1] + this.r6I[2 * 6 + 3]) : 0;
      const q2rz = hasQ2 ? ((dd + ud) - (du + uu)) : 0;
      return {
        dim: 18, charge: this.chargeState,
        dd: roundVal(dd, 4), du: roundVal(du, 4), ud: roundVal(ud, 4), uu: roundVal(uu, 4),
        p_valley: roundVal(this.pValley2q * (1 - s02 - s20), 4),
        p_s02: roundVal(s02, 4), p_s20: roundVal(s20, 4),
        p_leak: roundVal(this.pValley2q * (1 - s02 - s20) + s02 + s20, 4),
        p1_up: roundVal(p1Up, 4), p1_dn: roundVal(p1Dn, 4),
        p2_up: roundVal(p2Up, 4), p2_dn: roundVal(p2Dn, 4),
        q1_rx: roundVal(q1rx, 4), q1_ry: roundVal(q1ry, 4), q1_rz: roundVal(q1rz, 4),
        q2_rx: roundVal(q2rx, 4), q2_ry: roundVal(q2ry, 4), q2_rz: roundVal(q2rz, 4),
        concurrence: roundVal(conc, 4),
      };
    }

    _mcShot(probsIn, phys, p, tRoUs = 60.0, dtUs = 0.4, noiseStd = 0.030, dot = 1, initState = null) {
      const nBins = Math.floor(tRoUs / dtUs);
      const tAxis = Array.from({ length: nBins }, (_, k) => k * dtUs);
      let s = 0;
      if (initState !== null) {
        s = initState;
      } else {
        const pp = probsIn.map(x => Math.max(0, x));
        const pSum = pp.reduce((a, b) => a + b, 0) || 1;
        let rPick = Math.random() * pSum;
        for (let i = 0; i < 5; i++) { rPick -= pp[i]; if (rPick <= 0) { s = i; break; } }
      }
      const initEmpty = s === 0;
      const trueUp = s === 2 || s === 4;

      const energies = this._levels(p.mu_read_uEV, phys, p.E_v_uEV, dot);
      const fOcc = energies.map(ev => fermiDirac(ev, p.T_e_mK));
      const gRes = dot === 2 ? phys.gamma_res_r_us : phys.gamma_res_us;
      const rOut = fOcc.map(f => gRes * (1 - f)), rIn = fOcc.map(f => gRes * f);
      const g1 = 1 / Math.max(p.T1_us, 0.1), gv = 1 / Math.max(p.T1_v_us, 0.005);
      const kT = Math.max(KB_UEV_MK * p.T_e_mK, 0.2);
      const ezSpin = dot === 2 ? phys.E_Z2_lo : phys.E_Z_lo;
      const g1u = g1 * Math.exp(-clamp(ezSpin / kT, 0, 40));
      const gvu = gv * Math.exp(-clamp(p.E_v_uEV / kT, 0, 40));

      let tCur = 0;
      const nAvg = new Float64Array(nBins), p0T = new Float64Array(nBins), pdnT = new Float64Array(nBins), pupT = new Float64Array(nBins);
      for (let k = 0; k < nBins; k++) {
        const t1 = tAxis[k] + dtUs;
        let occ = 0, tDn = 0, tUp = 0;
        while (tCur < t1) {
          let tr;
          if (s === 0) tr = [[rIn[0], 1], [rIn[1], 2], [rIn[2], 3], [rIn[3], 4]];
          else if (s === 1) tr = [[rOut[0], 0], [g1u, 2], [gvu, 3]];
          else if (s === 2) tr = [[rOut[1], 0], [g1, 1], [gvu, 4]];
          else if (s === 3) tr = [[rOut[2], 0], [g1u, 4], [gv, 1]];
          else tr = [[rOut[3], 0], [g1, 3], [gv, 2]];
          let tot = 0;
          for (const [rate] of tr) tot += rate;
          const dtEv = tot > 1e-12 ? -Math.log(Math.max(1e-12, Math.random())) / tot : 1e9;
          const end = Math.min(tCur + dtEv, t1);
          const seg = end - tCur;
          if (s !== 0) { occ += seg; if (s === 1 || s === 3) tDn += seg; else tUp += seg; }
          tCur = end;
          if (tCur < t1) {
            let u = Math.random() * tot;
            for (const [rate, nxt] of tr) { u -= rate; if (u <= 0) { s = nxt; break; } }
          }
        }
        nAvg[k] = occ / dtUs;
        p0T[k] = 1 - nAvg[k];
        pdnT[k] = tDn / dtUs;
        pupT[k] = tUp / dtUs;
      }
      const iTrace = Array.from(nAvg, nv => setCurrent(nv, noiseStd, true));
      const th = 0.5 * (setCurrent(1, 0, false) + setCurrent(0, 0, false));
      let iMax = -Infinity;
      for (const v of iTrace) if (v > iMax) iMax = v;
      return {
        t_us: roundArr(tAxis, 2), i_nA: roundArr(iTrace, 3),
        p0_t: roundArr(p0T, 3), pdn_t: roundArr(pdnT, 3), pup_t: roundArr(pupT, 3),
        threshold: roundVal(th, 3), init_empty: initEmpty, true_up: trueUp,
        detected: !initEmpty && iMax > th,
      };
    }

    _appendHist(p0, pdn, pup, pvu) {
      const ts = linspace(this.tCursor, this.tCursor + 1.0, p0.length);
      this.tCursor += 1.0;
      for (let i = 1; i < p0.length; i++) {
        this.history.t.push(ts[i]); this.history.p0.push(p0[i]);
        this.history.pdn.push(pdn[i]); this.history.pup.push(pup[i]); this.history.pvu.push(pvu[i]);
      }
      if (this.history.t.length > 240) {
        for (const k of Object.keys(this.history)) this.history[k] = this.history[k].slice(-240);
      }
    }

    // Real 4-state single-electron DQD spin time-dependent Landau-Zener shuttle solver!
    // Basis: 0=|D1,↓>, 1=|D1,↑>, 2=|D2,↓>, 3=|D2,↑>
    _evolveShuttle(qInit, phys, p, toD2 = true, nPts = 28, tShuttleNs = 4.0) {
      const d = 4, N = d * d;
      const g1 = 1.0 / Math.max(p.T1_us, 0.1);
      const gPhi = Math.max(1.0 / Math.max(p.T2_star_us, 0.01) - 0.5 * g1, 0);
      const cOps = [
        { terms: [{ to: 0, from: 1, re: Math.sqrt(g1), im: 0 }, { to: 2, from: 3, re: Math.sqrt(g1), im: 0 }] },
        { terms: [{ to: 0, from: 0, re: Math.sqrt(8.0), im: 0 }, { to: 1, from: 1, re: Math.sqrt(8.0), im: 0 },
                  { to: 2, from: 2, re: -Math.sqrt(8.0), im: 0 }, { to: 3, from: 3, re: -Math.sqrt(8.0), im: 0 }] },
      ];
      if (gPhi > 1e-12) {
        const sq = Math.sqrt(gPhi / 2.0);
        cOps.push({ terms: [{ to: 0, from: 0, re: sq, im: 0 }, { to: 1, from: 1, re: -sq, im: 0 },
                            { to: 2, from: 2, re: sq, im: 0 }, { to: 3, from: 3, re: -sq, im: 0 }] });
      }
      let vr = new Float64Array(N), vi = new Float64Array(N);
      const off = toD2 ? 0 : 2;
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
        vr[(off + i) * d + (off + j)] = qInit.rR[i * 2 + j];
        vi[(off + i) * d + (off + j)] = qInit.rI[i * 2 + j];
      }

      const tTotUs = tShuttleNs * 1e-3;
      const nSub = 4;
      const dtSubUs = tTotUs / Math.max((nPts - 1) * nSub, 1);
      const s = linspace(0, 1, nPts);
      const envBm = s.map(u => Math.sin(Math.PI * u));
      const eps0 = 120.0, bmBase = Number(p.BM);
      const dvBmA = envBm.map(e => 0.28 * e);
      const dvP1A = envBm.map(e => (toD2 ? -0.22 : 0.22) * e);
      const dvP2A = envBm.map(e => (toD2 ? 0.22 : -0.22) * e);

      const pD1 = [], pD2 = [], p1d = [], p1u = [], p2d = [], p2u = [];
      const q1x = [], q1y = [], q1z = [], q2x = [], q2y = [], q2z = [];
      const cohDn = [], cohUp = [];
      const rec = () => {
        const d1d = vr[0 * d + 0], d1u = vr[1 * d + 1], d2d = vr[2 * d + 2], d2u = vr[3 * d + 3];
        p1d.push(d1d); p1u.push(d1u); p2d.push(d2d); p2u.push(d2u);
        pD1.push(d1d + d1u); pD2.push(d2d + d2u);
        q1x.push(2 * vr[0 * d + 1]); q1y.push(-2 * vi[0 * d + 1]); q1z.push(d1d - d1u);
        q2x.push(2 * vr[2 * d + 3]); q2y.push(-2 * vi[2 * d + 3]); q2z.push(d2d - d2u);
        cohDn.push(2 * Math.hypot(vr[0 * d + 2], vi[0 * d + 2]));
        cohUp.push(2 * Math.hypot(vr[1 * d + 3], vi[1 * d + 3]));
      };
      rec();
      const nr = new Float64Array(N), ni = new Float64Array(N);
      for (let k = 1; k < nPts; k++) {
        for (let j = 0; j < nSub; j++) {
          const uM = ((k - 1) + (j + 0.5) / nSub) / Math.max(nPts - 1, 1);
          const smM = 0.5 * (1 - Math.cos(Math.PI * uM));
          const envM = Math.sin(Math.PI * uM);
          const epsM = toD2 ? (-eps0 + 2 * eps0 * smM) : (eps0 - 2 * eps0 * smM);
          const vBmM = bmBase + 0.28 * envM;
          const tcUeV = Math.min(exchangeCouplingMHz(vBmM)[0], 80.0);
          const Hr = new Float64Array(N), Hi = new Float64Array(N);
          const he = 0.5 * epsM * K_UEV_TO_RAD_US;
          const htc = tcUeV * K_UEV_TO_RAD_US;
          Hr[0 * d + 0] = he; Hr[1 * d + 1] = he; Hr[2 * d + 2] = -he; Hr[3 * d + 3] = -he;
          Hr[0 * d + 2] = htc; Hr[2 * d + 0] = htc; Hr[1 * d + 3] = htc; Hr[3 * d + 1] = htc;
          const [Lr, Li] = buildLiouvillian(d, Hr, Hi, cOps);
          const sLr = new Float64Array(N * N), sLi = new Float64Array(N * N);
          for (let i = 0; i < N * N; i++) { sLr[i] = Lr[i] * dtSubUs; sLi[i] = Li[i] * dtSubUs; }
          const [Pr, Pi] = expmComplex(sLr, sLi, N);
          for (let i = 0; i < N; i++) {
            let sr = 0, si = 0; const ro = i * N;
            for (let c = 0; c < N; c++) {
              const pr = Pr[ro + c], pi = Pi[ro + c];
              sr += pr * vr[c] - pi * vi[c];
              si += pr * vi[c] + pi * vr[c];
            }
            nr[i] = sr; ni[i] = si;
          }
          vr.set(nr); vi.set(ni);
        }
        rec();
      }
      const norm2 = (o) => {
        const rR = [vr[o * d + o], vr[o * d + o + 1], vr[(o + 1) * d + o], vr[(o + 1) * d + o + 1]];
        const rI = [0, vi[o * d + o + 1], vi[(o + 1) * d + o], 0];
        const tr = rR[0] + rR[3];
        if (tr > 1e-12) for (let i = 0; i < 4; i++) { rR[i] /= tr; rI[i] /= tr; }
        else { rR[0] = 1; rR[1] = 0; rR[2] = 0; rR[3] = 0; rI[1] = 0; rI[2] = 0; }
        return { rR, rI, tr: Math.max(tr, 0) };
      };
      return {
        p_d1: pD1, p_d2: pD2, p1_dn: p1d, p1_up: p1u, p2_dn: p2d, p2_up: p2u,
        q1_rx: q1x, q1_ry: q1y, q1_rz: q1z, q2_rx: q2x, q2_ry: q2y, q2_rz: q2z,
        coh_dn: cohDn, coh_up: cohUp,
        dv_p1: dvP1A, dv_p2: dvP2A, dv_bm: dvBmA,
        r1_end: norm2(0), r2_end: norm2(2),
        p_transfer: toD2 ? pD2[nPts - 1] : pD1[nPts - 1],
      };
    }

    _scene3d(p) {
      const v = { ...this.defaultV };
      for (const k of ["ACC_RES", "B_RES", "ACC_RES_R", "B_RES_R", "ISO", "P_SET", "P_SET_L", "P_SET_R"]) {
        if (k in v && k in p && p[k] !== undefined) v[k] = p[k];
      }
      if (this.dualReservoir && p.ISO !== undefined && "SCR_MID" in v) v.SCR_MID = p.ISO;
      if (this.dualReservoir && p.P_SET !== undefined && "P_SET_L" in v) v.P_SET_L = p.P_SET;
      if (this.singleDot) v.B_RIGHT = p.BM; else { v.BM = p.BM; v.P2 = p.P2; }
      const ny = this.d.y_disp.length, nx = this.d.x_disp.length;
      const uBare = Array.from({ length: ny }, (_, j) => {
        const row = new Float64Array(nx);
        for (let i = 0; i < nx; i++) {
          let phi = 0;
          for (const gn of this.d.gate_names) phi += v[gn] * this.d.unit_phi_xy[gn][j][i];
          row[i] = -1000.0 * phi;
        }
        return row;
      });
      const { U, nRel } = applyTfScreening2D(uBare, p.E_F_3d);
      const yQMin = this.dualReservoir ? -75.0 : null;
      const { psi1, psi2, bridge, bridgeR, bridge12 } = computeRealDotClouds(this.d.x_disp, this.d.y_disp, U, p.E_F_3d, this.singleDot, yQMin);
      return { U, nRel, psi1, psi2, bridge, bridgeR, bridge12 };
    }

    _packFrames(nF, p0a, pdna, pupa, dvP1, dvBr, bridge, edsrRf, muTr, label, kind, shotUpto = null) {
      const s = linspace(0, 1, nF);
      return {
        kind, label,
        p0: roundArr(interpArr(s, p0a), 3),
        pdn: roundArr(interpArr(s, pdna), 3),
        pup: roundArr(interpArr(s, pupa), 3),
        dv_p1: roundArr(dvP1, 3), dv_bres: roundArr(dvBr, 3),
        bridge: roundArr(bridge, 3), edsr_rf: roundArr(edsrRf, 3),
        mu_trace: roundArr(muTr, 1),
        shot_frac: shotUpto ? roundArr(shotUpto, 3) : null,
      };
    }

    _buildSnapshot(p, anim = null, shot = null, notice = null, shotQ2 = null) {
      const phys = this.extractPhysics(p);
      const probs = this._rhoProbs();
      const sc = this._scene3d(p);
      const eGrid = linspace(-150, 220, 120);
      const eCur = this._levels(this.lastMu, phys, p.E_v_uEV);
      const fCur = eCur.map(ev => fermiDirac(ev, p.T_e_mK));
      const M = this.M_mag, B0 = p.B0_T;
      return {
        params: { ...p }, M_mag: roundVal(M, 2), stage: this.stageLabel,
        mu_current: roundVal(this.lastMu, 1),
        notice,
        state_probs: {
          p0: roundVal(probs[0], 4), pdn: roundVal(probs[1] + probs[3], 4),
          pup: roundVal(probs[2] + probs[4], 4), pvu: roundVal(probs[3] + probs[4], 4),
          rx: roundVal(2 * (this.rhoR[1 * 5 + 2] + this.rhoR[3 * 5 + 4]), 4),
          ry: roundVal(-2 * (this.rhoI[1 * 5 + 2] + this.rhoI[3 * 5 + 4]), 4),
          rz: roundVal((probs[1] + probs[3]) - (probs[2] + probs[4]), 4),
        },
        physics: {
          Bz1_T: roundVal(phys.Bz1, 4), Bx1_T: roundVal(phys.Bx1, 4),
          dBx_dx_mT_nm: roundVal(phys.dBx_dx_mT_nm, 2), dBz_mT: roundVal(phys.dBz_mT, 1),
          E_Z_uEV: roundVal(phys.E_Z_lo, 1), E_Z2_uEV: roundVal(phys.E_Z2_lo, 1),
          f_L1_GHz: roundVal(phys.f_L1_GHz, 3),
          f_L2_GHz: roundVal(phys.f_L2_GHz, 3), f_rabi_MHz: roundVal(phys.f_rabi_MHz, 2),
          pi_time_ns: roundVal(phys.pi_time_ns, 1), f_rabi2_MHz: roundVal(phys.f_rabi2_MHz, 2),
          pi_time2_ns: roundVal(phys.pi_time2_ns, 1), t_c_uEV: roundVal(phys.t_c_uEV, 2),
          J_MHz: roundVal(phys.J_MHz, 2), t_cz_ns: roundVal(phys.t_cz_ns, 1),
          tau_res_us: roundVal(phys.tau_res_us, 2), tau_res_r_us: roundVal(phys.tau_res_r_us, 2),
          alpha_p1: roundVal(phys.alpha_p1, 3),
          elz_aligned: phys.E_Z_lo >= 5.0 && eCur[0] < 0 && eCur[1] > 0,
          zeeman_ready: phys.E_Z_lo >= 10.0,
          f_dn: roundVal(fCur[0], 3), f_up: roundVal(fCur[1], 3),
        },
        levels: { e_grid: roundArr(eGrid, 1), f_curve: roundArr(eGrid.map(e => fermiDirac(e, p.T_e_mK)), 4), cur: roundArr(eCur, 1) },
        history: Object.fromEntries(Object.entries(this.history).map(([k, v]) => [k, roundArr(v, 4)])),
        two_q: this._twoqSnapshot(),
        shot: shot !== null ? shot : this.lastShot,
        shot_q2: shotQ2 !== null ? shotQ2 : this.lastShotQ2,
        anim,
        scene_3d: {
          U_xy: round2D(sc.U, 1), n_xy: round2D(sc.nRel, 3),
          psi_dot1: round2D(sc.psi1, 3), psi_dot2: round2D(sc.psi2, 3),
          bridge_xy: round2D(sc.bridge, 3),
          bridge_r_xy: round2D(sc.bridgeR, 3),
          bridge_12_xy: round2D(sc.bridge12, 3),
          Bz_1d: roundArr(phys.Bz_1d, 4), Bx_1d: roundArr(phys.Bx_1d, 4),
          b_cones: {
            x: this.d.cones_x, y: this.d.cones_y,
            z: this.d.cones_x.map(() => this.d.z_2deg + 26.0),
            u: roundArr(this.d.cones_bx.map(v => M * v), 4),
            v: roundArr(this.d.cones_by.map(v => M * v), 4),
            w: roundArr(this.d.cones_bz.map(v => B0 + M * v), 4),
          },
        },
      };
    }

    getInitPayload() {
      return {
        x_disp: this.d.x_disp, y_disp: this.d.y_disp, x_3d: this.d.x_3d,
        z_2deg: this.d.z_2deg, dot1_x: this.d.dot1_x, dot2_x: this.d.dot2_x,
        set_x: this.d.set_x,
        set_l_x: this.d.set_l_x !== undefined ? this.d.set_l_x : this.d.set_x,
        set_r_x: this.d.set_r_x !== undefined ? this.d.set_r_x : this.d.set_x,
        set_y: this.d.set_y !== undefined ? this.d.set_y : 0.0,
        dual_reservoir: this.dualReservoir,
        bounds: this.d.bounds,
        gates: this.d.gates, micromagnets: this.d.micromagnets, single_dot: this.singleDot,
        du_p1_xy: round2D(this.d.unit_phi_xy.P1.map(r => r.map(v => -1000 * v)), 2),
        du_bres_xy: round2D(this.d.unit_phi_xy.B_RES.map(r => r.map(v => -1000 * v)), 2),
        du_bres_r_xy: this.d.unit_phi_xy.B_RES_R ? round2D(this.d.unit_phi_xy.B_RES_R.map(r => r.map(v => -1000 * v)), 2) : null,
        du_p2_xy: this.d.unit_phi_xy.P2 ? round2D(this.d.unit_phi_xy.P2.map(r => r.map(v => -1000 * v)), 2) : null,
        du_bm_xy: this.d.unit_phi_xy.BM ? round2D(this.d.unit_phi_xy.BM.map(r => r.map(v => -1000 * v)), 2) : null,
        bz_unit_1d: this.d.bz_unit_1d, bx_unit_1d: this.d.bx_unit_1d,
        state: this._buildSnapshot({ ...this.params }),
      };
    }

    updateParams(updates) {
      if (updates) for (const [k, v] of Object.entries(updates)) if (k in this.params) this.params[k] = Number(v);
      this._updateHysteresis(this.params.B0_T);
      return this._buildSnapshot({ ...this.params });
    }

    applyPulse(kind, updates) {
      if (updates) for (const [k, v] of Object.entries(updates)) if (k in this.params) this.params[k] = Number(v);
      let p = { ...this.params };
      this._updateHysteresis(p.B0_T);
      const phys = this.extractPhysics(p);
      let anim = null, shot = null, shotQ2 = null, notice = null;

      if (kind === "empty") {
        [this.rhoR, this.rhoI] = dm5(0);
        this.chargeState = "00";
        [this.r6R, this.r6I] = dm6(0);
        this.pValley2q = 0;
        this.stageLabel = phys.E_Z_lo < 5 ? "NO B_z (DEGENERATE)" : (this.singleDot ? "EMPTY |0⟩" : "EMPTY (0,0)");
        this.lastMu = phys.E_Z_lo < 5 ? 0 : 70;
        this.tCursor = 0;
        this.history = { t: [0], p0: [1], pdn: [0], pup: [0], pvu: [0] };
        this.lastShot = null;
        this.lastShotQ2 = null;
        notice = this.singleDot ? "Reset to EMPTY |0⟩." : "Reset to EMPTY (0,0).";
      } else if (kind === "mag_on" || kind === "mag_off") {
        const bStart = p.B0_T, mStart = this.M_mag;
        const bTarget = kind === "mag_on" ? (Math.abs(bStart) < 0.1 ? 0.35 : bStart) : 0.0;
        const mTarget = kind === "mag_on" ? (bTarget >= 0 ? 1.0 : -1.0) : 0.0;
        this.params.B0_T = bTarget; this.M_mag = mTarget; this.lastMu = 0;
        p = { ...this.params };
        const N = 36, s = linspace(0, 1, N);
        const bArr = s.map(t => bStart + (bTarget - bStart) * 0.5 * (1 - Math.cos(Math.PI * t)));
        const mArr = kind === "mag_on"
          ? bArr.map((b, i) => i === N - 1 ? mTarget : mStart + (mTarget - mStart) * 0.5 * (1 + Math.tanh((Math.abs(b) - 0.17) / 0.035)))
          : s.map((t, i) => i === N - 1 ? 0 : mStart * (1 - 0.5 * (1 - Math.cos(Math.PI * t))));
        const g1Lo = 1.998 + 0.008 * Math.tanh((this.d.dot1_x + 110) / 35) - 0.015;
        const bzU1 = interp1d(this.d.dot1_x, this.d.x_3d, this.d.bz_unit_1d);
        const bxU1 = interp1d(this.d.dot1_x, this.d.x_3d, this.d.bx_unit_1d);
        const grU1 = interp1d(this.d.dot1_x, this.d.x_3d, this.d.dbx_dx_unit);
        const ezArr = bArr.map((b, i) => g1Lo * MU_B_UEV_T * Math.hypot(b + mArr[i] * bzU1, mArr[i] * bxU1));
        const flArr = ezArr.map(e => e / H_UEV_GHZ);
        const grArr = mArr.map(m => m * grU1 * 1e3);
        const pr = this._rhoProbs();
        let p0a, pdna, pupa, lbl;
        if (kind === "mag_on" && pr[0] < 0.85) {
          let rR = this.rhoR, rI = this.rhoI;
          p0a = [pr[0]]; pdna = [pr[1] + pr[3]]; pupa = [pr[2] + pr[4]]; const pvua = [pr[3] + pr[4]];
          const pMid = this.extractPhysics(p);
          for (let k = 1; k < N; k++) {
            const pk = { ...pMid, E_Z_lo: ezArr[k], E_Z_up: ezArr[k] };
            const rk = this._evolve(rR, rI, 2.0, 4, 0, pk, p, false);
            rR = rk.rhoR; rI = rk.rhoI;
            p0a.push(rk.p0[3]); pdna.push(rk.pdn[3]); pupa.push(rk.pup[3]); pvua.push(rk.pvu[3]);
          }
          this.rhoR = rR; this.rhoI = rI;
          if (!this.singleDot) this._embedDot1IntoShared(rR, rI, true);
          this._appendHist(p0a, pdna, pupa, pvua);
          this.stageLabel = "THERMALIZED |↓⟩ (B_z ON)";
          lbl = `MAGNET RAMP ON (slow): B0 ${bStart.toFixed(2)} → ${bTarget.toFixed(2)} T · dot thermalizes to |↓⟩!`;
        } else {
          p0a = Array(N).fill(pr[0]); pdna = Array(N).fill(pr[1] + pr[3]); pupa = Array(N).fill(pr[2] + pr[4]);
          this.stageLabel = kind === "mag_on" ? "EMPTY |0⟩ (B_z ON)" : (pr[0] < 0.85 ? "NO B_z (DEGENERATE MIX)" : "NO B_z (DEGENERATE)");
          lbl = kind === "mag_on"
            ? `MAGNET RAMP ON: B0 ${bStart.toFixed(2)} → ${bTarget.toFixed(2)} T · Zeeman splitting opens!`
            : `MAGNET OFF: B0 ${bStart.toFixed(2)} → 0.00 T · E↓ & E↑ collapse to degeneracy!`;
        }
        anim = {
          kind: "magnet", label: lbl,
          p0: roundArr(p0a, 3), pdn: roundArr(pdna, 3), pup: roundArr(pupa, 3),
          dv_p1: Array(N).fill(0), dv_bres: Array(N).fill(0), bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0),
          mu_trace: Array(N).fill(0), b0_trace: roundArr(bArr, 3), m_trace: roundArr(mArr, 3),
          ez_trace: roundArr(ezArr, 2), fl1_trace: roundArr(flArr, 3), grad_trace: roundArr(grArr, 2), shot_frac: null,
        };
      } else if (kind === "load_sel") {
        const muPrev = this.lastMu, prevCharge = this.chargeState;
        const [zR, zI] = dm5(0);
        const startR = (!this.singleDot && (prevCharge === "00" || prevCharge === "01")) ? zR : this.rhoR;
        const startI = (!this.singleDot && (prevCharge === "00" || prevCharge === "01")) ? zI : this.rhoI;
        const r = this._evolve(startR, startI, 70.0, 36, 0, phys, p, false);
        const pdnEnd = r.pdn[35], pupEnd = r.pup[35];
        this.lastMu = 0;
        if (this.singleDot) { this.rhoR = r.rhoR; this.rhoI = r.rhoI; this.chargeState = "10"; }
        else { this._embedDot1IntoShared(r.rhoR, r.rhoI, true); }
        this.stageLabel = phys.E_Z_lo < 5
          ? `(${this.chargeState[0]},${this.chargeState[1]}) degenerate`
          : `(${this.chargeState[0]},${this.chargeState[1]}) ${Math.round(pdnEnd * 100)}% |↓⟩`;
        this._appendHist(r.p0, r.pdn, r.pup, r.pvu);
        const N = 32, tf = linspace(0, 1, N), env = tf.map(t => Math.sin(Math.PI * t));
        const lbl = prevCharge === "01"
          ? `LOAD (0,1) → (1,1): kept Q2 intact, filled D1 (P(|↓⟩)=${pdnEnd.toFixed(2)}, P(|↑⟩)=${pupEnd.toFixed(2)})`
          : (prevCharge === "10" || prevCharge === "11"
            ? `RE-THERMALIZE D1 @ (${this.chargeState[0]},${this.chargeState[1]}): μ₁=0 (P(|↓⟩)=${pdnEnd.toFixed(2)}, P(|↑⟩)=${pupEnd.toFixed(2)})`
            : `LOAD (1,0) @ B_z=${p.B0_T.toFixed(2)} T (E_Z=${phys.E_Z_lo.toFixed(1)} µeV, T_e=${p.T_e_mK.toFixed(0)} mK): P(|↓⟩)=${pdnEnd.toFixed(2)}, P(|↑⟩)=${pupEnd.toFixed(2)}`);
        anim = this._packFrames(N, r.p0, r.pdn, r.pup, env.map(e => 0.18 * e), env.map(e => 0.22 * e),
          env.map(e => 0.95 * e), Array(N).fill(0), tf.map(t => muPrev * (1 - Math.min(1, t / 0.25))), lbl, "load");
        if (!this.singleDot) {
          const tq = this._twoqSnapshot();
          anim.charge = this.chargeState;
          anim.p1_dn = roundArr(interpArr(tf, r.pdn), 3); anim.p1_up = roundArr(interpArr(tf, r.pup), 3);
          anim.p2_dn = Array(N).fill(tq.p2_dn); anim.p2_up = Array(N).fill(tq.p2_up);
          anim.q1_rx = roundArr(interpArr(tf, r.rx), 3); anim.q1_ry = roundArr(interpArr(tf, r.ry), 3); anim.q1_rz = roundArr(interpArr(tf, r.rz), 3);
          anim.q2_rx = Array(N).fill(tq.q2_rx); anim.q2_ry = Array(N).fill(tq.q2_ry); anim.q2_rz = Array(N).fill(tq.q2_rz);
        }
      } else if (kind === "unload") {
        const muPrev = this.lastMu, mu = Math.max(70, 1.4 * phys.E_Z_lo), prevCharge = this.chargeState;
        const r = this._evolve(this.rhoR, this.rhoI, 70.0, 36, mu, phys, p, false);
        this.lastMu = mu;
        let lbl;
        if (this.singleDot) {
          this.rhoR = r.rhoR; this.rhoI = r.rhoI; this.chargeState = "00"; this.stageLabel = "UNLOAD (EMPTY)";
          lbl = `UNLOAD PULSE: P(|0⟩)=${r.p0[35].toFixed(2)}`;
        } else {
          if (prevCharge === "11" || prevCharge === "01") {
            const q2Keep = this._traceOutQ1();
            this.chargeState = "01";
            this._kron2x2To6({ rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] }, q2Keep);
          } else {
            this.chargeState = "00";
            [this.r6R, this.r6I] = dm6(0);
          }
          this._syncDot1FromShared();
          this.stageLabel = `UNLOAD D1 → (${this.chargeState[0]},${this.chargeState[1]})`;
          lbl = prevCharge === "11"
            ? "UNLOAD D1 (1,1) → (0,1): Dot 1 drains into reservoir · Q2 preserved intact!"
            : "UNLOAD D1 (1,0) → (0,0): Dot 1 drains back into reservoir";
        }
        this._appendHist(r.p0, r.pdn, r.pup, r.pvu);
        const N = 32, tf = linspace(0, 1, N), env = tf.map(t => Math.sin(Math.PI * t));
        anim = this._packFrames(N, r.p0, r.pdn, r.pup, env.map(e => -0.30 * e), env.map(e => 0.24 * e),
          env.map(e => 0.95 * e), Array(N).fill(0), tf.map(t => muPrev + (mu - muPrev) * Math.min(1, t / 0.25)), lbl, "unload");
        if (!this.singleDot) {
          const tq = this._twoqSnapshot();
          anim.charge = this.chargeState;
          anim.p1_dn = roundArr(interpArr(tf, r.pdn), 3); anim.p1_up = roundArr(interpArr(tf, r.pup), 3);
          anim.p2_dn = Array(N).fill(tq.p2_dn); anim.p2_up = Array(N).fill(tq.p2_up);
          anim.q1_rx = roundArr(interpArr(tf, r.rx), 3); anim.q1_ry = roundArr(interpArr(tf, r.ry), 3); anim.q1_rz = roundArr(interpArr(tf, r.rz), 3);
          anim.q2_rx = Array(N).fill(tq.q2_rx); anim.q2_ry = Array(N).fill(tq.q2_ry); anim.q2_rz = Array(N).fill(tq.q2_rz);
        }
      } else if (["edsr", "edsr_rx2", "edsr_q1", "edsr_q2", "edsr_q1_rx2", "edsr_q2_rx2"].includes(kind)) {
        const muPrev = this.lastMu, isRx2 = kind.endsWith("_rx2");
        const tgt = kind.includes("q2") ? 2 : (kind.includes("q1") ? 1 : Math.round(p.target_q || 1));
        const mu = -Math.max(130, 2.5 * phys.E_Z_lo);
        const piT = tgt === 2 ? phys.pi_time2_ns : phys.pi_time_ns;
        const durNs = isRx2
          ? (piT > 1 ? Math.max(0.5 * piT, 2) : Math.max(0.5 * p.edsr_dur_ns, 2))
          : ((!this.singleDot && (kind === "edsr_q1" || kind === "edsr_q2") && piT > 1)
            ? Math.max(piT, 5.0)
            : Math.max(p.edsr_dur_ns, 5.0));
        const gateTag = isRx2 ? "Rx(π/2)" : ((kind === "edsr_q1" || kind === "edsr_q2") ? "X(π)" : "EDSR");
        const N = 36, tf = linspace(0, 1, N), env = tf.map(t => Math.sqrt(Math.sin(Math.PI * t)));
        const rfAmp = Math.min(0.24, 0.06 + p.V_mw_mV * 0.003);
        if (!this.singleDot) {
          const hasTgt = tgt === 1 ? (this.chargeState === "10" || this.chargeState === "11") : (this.chargeState === "01" || this.chargeState === "11");
          if (!hasTgt) {
            notice = `Dot ${tgt} is empty (${this.chargeState[0]},${this.chargeState[1]}) — load Q${tgt} first before ${gateTag}.`;
            this.stageLabel = `Q${tgt} EMPTY (${this.chargeState[0]},${this.chargeState[1]})`;
          } else {
            const dfSep = (phys.f_L1_GHz - phys.f_L2_GHz) * 1e3;
            const r2 = this._evolve6(this.r6R, this.r6I, durNs, 40, phys, p, {
              om1: phys.f_rabi_MHz, om2: phys.f_rabi2_MHz,
              df1: tgt === 1 ? p.df_MHz : p.df_MHz + dfSep,
              df2: tgt === 2 ? p.df_MHz : p.df_MHz - dfSep,
            });
            // Transform spectator qubit back from drive frame to its own Larmor rotating frame
            const dfSpec = tgt === 1 ? -dfSep : dfSep;
            const thEnd = 2.0 * Math.PI * dfSpec * (durNs * 1e-3);
            const aS = 0.5 * thEnd, cS = Math.cos(aS), sS = Math.sin(aS);
            const sz1 = [-1, -1, 1, 1, 0, 0], sz2 = [-1, 1, -1, 1, 0, 0];
            const uFrame = (tgt === 1 ? sz2 : sz1).map(sz => [cS, sS * sz]);
            [this.r6R, this.r6I] = this._applyDiagU6(r2.rhoR, r2.rhoI, uFrame);
            this.lastMu = mu;
            this._syncDot1FromShared();
            const hasQ1 = this.chargeState === "10" || this.chargeState === "11";
            const hasQ2 = this.chargeState === "01" || this.chargeState === "11";
            const p1u = hasQ1 ? r2.ud.map((v, i) => v + r2.uu[i]) : Array(40).fill(0);
            const p1d = hasQ1 ? p1u.map(v => 1 - v) : Array(40).fill(0);
            const p2u = hasQ2 ? r2.du.map((v, i) => v + r2.uu[i]) : Array(40).fill(0);
            const p2d = hasQ2 ? p2u.map(v => 1 - v) : Array(40).fill(0);
            const p0a = Array(40).fill(hasQ1 ? 0 : 1);
            const rotTrace = (rxA, ryA) => rxA.map((rx, i) => {
              const th = 2.0 * Math.PI * dfSpec * ((i / 39) * durNs * 1e-3);
              const cT = Math.cos(th), sT = Math.sin(th);
              return [rx * cT - ryA[i] * sT, rx * sT + ryA[i] * cT];
            });
            let q1rxT = hasQ1 ? r2.q1_rx.slice() : Array(40).fill(0);
            let q1ryT = hasQ1 ? r2.q1_ry.slice() : Array(40).fill(0);
            let q2rxT = hasQ2 ? r2.q2_rx.slice() : Array(40).fill(0);
            let q2ryT = hasQ2 ? r2.q2_ry.slice() : Array(40).fill(0);
            if (tgt === 1 && hasQ2) {
              const rot = rotTrace(q2rxT, q2ryT);
              q2rxT = rot.map(v => v[0]); q2ryT = rot.map(v => v[1]);
            } else if (tgt === 2 && hasQ1) {
              const rot = rotTrace(q1rxT, q1ryT);
              q1rxT = rot.map(v => v[0]); q1ryT = rot.map(v => v[1]);
            }
            this.stageLabel = `${gateTag} Q${tgt} (${durNs.toFixed(1)} ns)`;
            this._appendHist(p0a, p1d, p1u, Array(40).fill(hasQ1 ? this.pValley2q : 0));
            anim = this._packFrames(N, p0a, p1d, p1u,
              tf.map((t, i) => tgt === 1 ? rfAmp * Math.sin(12 * Math.PI * t) * env[i] : 0),
              Array(N).fill(0), Array(N).fill(0), env,
              tf.map((t, i) => muPrev + (mu - muPrev) * Math.min(1, t / 0.2) + 8 * Math.sin(12 * Math.PI * t) * env[i]),
              `${gateTag} Q${tgt} (${durNs.toFixed(1)} ns @ ${(tgt === 1 ? phys.f_L1_GHz : phys.f_L2_GHz).toFixed(3)} GHz) · (${this.chargeState[0]},${this.chargeState[1]})`,
              tgt === 2 ? "edsr_q2" : "edsr_q1");
            anim.dv_p2 = roundArr(tf.map((t, i) => tgt === 2 ? rfAmp * Math.sin(12 * Math.PI * t) * env[i] : 0), 3);
            anim.dv_bm = Array(N).fill(0);
            anim.p1_dn = roundArr(interpArr(tf, p1d), 3); anim.p1_up = roundArr(interpArr(tf, p1u), 3);
            anim.p2_dn = roundArr(interpArr(tf, p2d), 3); anim.p2_up = roundArr(interpArr(tf, p2u), 3);
            anim.q1_rx = roundArr(interpArr(tf, q1rxT), 3);
            anim.q1_ry = roundArr(interpArr(tf, q1ryT), 3);
            anim.q1_rz = roundArr(interpArr(tf, hasQ1 ? r2.q1_rz : Array(40).fill(0)), 3);
            anim.q2_rx = roundArr(interpArr(tf, q2rxT), 3);
            anim.q2_ry = roundArr(interpArr(tf, q2ryT), 3);
            anim.q2_rz = roundArr(interpArr(tf, hasQ2 ? r2.q2_rz : Array(40).fill(0)), 3);
            anim.charge = this.chargeState;
          }
        } else {
          const r = this._evolve(this.rhoR, this.rhoI, durNs * 1e-3, 40, mu, phys, p, true);
          this.rhoR = r.rhoR; this.rhoI = r.rhoI; this.lastMu = mu; this.stageLabel = `${gateTag} Q1 (${durNs.toFixed(1)} ns)`;
          this._appendHist(r.p0, r.pdn, r.pup, r.pvu);
          anim = this._packFrames(N, r.p0, r.pdn, r.pup,
            tf.map((t, i) => rfAmp * Math.sin(12 * Math.PI * t) * env[i]), Array(N).fill(0), Array(N).fill(0), env,
            tf.map((t, i) => muPrev + (mu - muPrev) * Math.min(1, t / 0.2) + 8 * Math.sin(12 * Math.PI * t) * env[i]),
            `${gateTag} Q1 (${p.V_mw_mV.toFixed(0)} mV, ${durNs.toFixed(1)} ns): P(|0⟩)=${r.p0[39].toFixed(2)}, P(|↓⟩)=${r.pdn[39].toFixed(2)}, P(|↑⟩)=${r.pup[39].toFixed(2)}`, "edsr");
          anim.rx = roundArr(interpArr(tf, r.rx), 3);
          anim.ry = roundArr(interpArr(tf, r.ry), 3);
          anim.rz = roundArr(interpArr(tf, r.rz), 3);
        }
      } else if (kind === "z_gate" || kind === "z_q1" || kind === "z_q2") {
        // Exact Virtual-Z π-phase gate propagated step-by-step via U_step = exp(-i (π/(2*(N-1))) σ_z)
        const tgt = kind === "z_q2" ? 2 : 1;
        const N = 28, dth = 0.5 * Math.PI / (N - 1);
        const c = Math.cos(dth), sA = Math.sin(dth);
        if (!this.singleDot) {
          const hasTgt = tgt === 1 ? (this.chargeState === "10" || this.chargeState === "11") : (this.chargeState === "01" || this.chargeState === "11");
          if (!hasTgt) {
            notice = `Dot ${tgt} is empty (${this.chargeState[0]},${this.chargeState[1]}) — load Q${tgt} first before Z(π).`;
            this.stageLabel = `Q${tgt} EMPTY (${this.chargeState[0]},${this.chargeState[1]})`;
          } else {
            const hasQ1 = this.chargeState === "10" || this.chargeState === "11";
            const hasQ2 = this.chargeState === "01" || this.chargeState === "11";
            const uStep = tgt === 1
              ? [[c, -sA], [c, -sA], [c, sA], [c, sA], [1, 0], [1, 0]]
              : [[c, -sA], [c, sA], [c, -sA], [c, sA], [1, 0], [1, 0]];
            let rR = this.r6R, rI = this.r6I;
            const p0a = [], p1da = [], p1ua = [], p2da = [], p2ua = [];
            const q1x = [], q1y = [], q1z = [], q2x = [], q2y = [], q2z = [];
            for (let k = 0; k < N; k++) {
              if (k > 0) [rR, rI] = this._applyDiagU6(rR, rI, uStep);
              const dd = rR[0], du = rR[7], ud = rR[14], uu = rR[21], s02 = rR[28], s20 = rR[35];
              const p1u = hasQ1 ? (ud + uu) : 0, p2u = hasQ2 ? (du + uu) : 0;
              p0a.push(hasQ1 ? s02 : 1);
              p1ua.push(p1u); p1da.push(hasQ1 ? Math.max(0, 1 - p1u - (this.chargeState === "11" ? s02 + s20 : 0)) : 0);
              p2ua.push(p2u); p2da.push(hasQ2 ? Math.max(0, 1 - p2u - (this.chargeState === "11" ? s02 + s20 : 0)) : 0);
              q1x.push(hasQ1 ? 2 * (rR[2] + rR[9]) : 0); q1y.push(hasQ1 ? -2 * (rI[2] + rI[9]) : 0); q1z.push(hasQ1 ? (dd + du - ud - uu) : 0);
              q2x.push(hasQ2 ? 2 * (rR[1] + rR[15]) : 0); q2y.push(hasQ2 ? -2 * (rI[1] + rI[15]) : 0); q2z.push(hasQ2 ? (dd + ud - du - uu) : 0);
            }
            this.r6R = rR; this.r6I = rI;
            this._syncDot1FromShared();
            this.stageLabel = `Z(π) Q${tgt} (virtual-Z)`;
            anim = this._packFrames(N, p0a, p1da, p1ua,
              Array(N).fill(0), Array(N).fill(0), Array(N).fill(0), Array(N).fill(0), Array(N).fill(this.lastMu),
              `Z(π) GATE Q${tgt} (virtual-Z): 180° phase flip around Z axis!`, "z_gate");
            anim.dv_p2 = Array(N).fill(0); anim.dv_bm = Array(N).fill(0);
            anim.p1_dn = roundArr(p1da, 3); anim.p1_up = roundArr(p1ua, 3);
            anim.p2_dn = roundArr(p2da, 3); anim.p2_up = roundArr(p2ua, 3);
            anim.q1_rx = roundArr(q1x, 3); anim.q1_ry = roundArr(q1y, 3); anim.q1_rz = roundArr(q1z, 3);
            anim.q2_rx = roundArr(q2x, 3); anim.q2_ry = roundArr(q2y, 3); anim.q2_rz = roundArr(q2z, 3);
            anim.charge = this.chargeState;
          }
        } else {
          const u5 = [[1, 0], [c, -sA], [c, sA], [c, -sA], [c, sA]];
          let rR = Float64Array.from(this.rhoR), rI = Float64Array.from(this.rhoI);
          const p0a = [], pdna = [], pupa = [], rxa = [], rya = [], rza = [];
          for (let k = 0; k < N; k++) {
            if (k > 0) {
              const oR = new Float64Array(25), oI = new Float64Array(25);
              for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
                const [uir, uii] = u5[i], [ujr, uji] = u5[j];
                const pr = uir * ujr + uii * uji, pi = uii * ujr - uir * uji;
                const rr = rR[i * 5 + j], ri = rI[i * 5 + j];
                oR[i * 5 + j] = pr * rr - pi * ri; oI[i * 5 + j] = pr * ri + pi * rr;
              }
              rR = oR; rI = oI;
            }
            p0a.push(rR[0]); pdna.push(rR[6] + rR[18]); pupa.push(rR[12] + rR[24]);
            rxa.push(2 * (rR[7] + rR[19])); rya.push(-2 * (rI[7] + rI[19])); rza.push((rR[6] + rR[18]) - (rR[12] + rR[24]));
          }
          this.rhoR = rR; this.rhoI = rI;
          this.stageLabel = "Z(π) Q1 (virtual-Z)";
          anim = this._packFrames(N, p0a, pdna, pupa,
            Array(N).fill(0), Array(N).fill(0), Array(N).fill(0), Array(N).fill(0), Array(N).fill(this.lastMu),
            `Z(π) GATE (virtual-Z): 180° phase flip around Z axis — r=(${rxa[N - 1].toFixed(2)}, ${rya[N - 1].toFixed(2)}, ${rza[N - 1].toFixed(2)})`, "z_gate");
          anim.rx = roundArr(rxa, 3); anim.ry = roundArr(rya, 3); anim.rz = roundArr(rza, 3);
        }
      } else if (kind === "readout") {
        const muPrev = this.lastMu, mu = p.mu_read_uEV;
        if (!this.singleDot) this._syncDot1FromShared();
        shot = this._mcShot(this._rhoProbs(), phys, p, 60.0, 0.4);
        this.lastShot = shot;
        const r = this._evolve(this.rhoR, this.rhoI, 60.0, 48, mu, phys, p, false);
        this.lastMu = mu; this.stageLabel = "READOUT (Elzerman)";
        if (this.singleDot) {
          this.rhoR = r.rhoR; this.rhoI = r.rhoI;
        } else {
          const prevQ2 = this.chargeState === "01" || this.chargeState === "11";
          const q1End = this._rho5To2x2(r.rhoR, r.rhoI);
          const dn = { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] };
          if (q1End.occ > 0.15) {
            if (prevQ2) { const q2K = this._traceOutQ1(); this.chargeState = "11"; this._kron2x2To6(q1End, q2K); }
            else { this.chargeState = "10"; this._kron2x2To6(q1End, dn); }
          } else {
            if (prevQ2) { const q2K = this._traceOutQ1(); this.chargeState = "01"; this._kron2x2To6(dn, q2K); }
            else { this.chargeState = "00"; [this.r6R, this.r6I] = dm6(0); }
          }
          this._syncDot1FromShared();
        }
        const N = 48, tf = linspace(0, 1, N), env = tf.map(t => Math.pow(Math.sin(Math.PI * t), 0.6));
        this._appendHist(interpArr(tf, shot.p0_t), interpArr(tf, shot.pdn_t), interpArr(tf, shot.pup_t), Array(N).fill(0));
        const lbl = shot.init_empty ? "SINGLE-SHOT READOUT (started EMPTY): I_SET starts HIGH, reservoir fills!"
          : (shot.detected && shot.true_up ? "SINGLE-SHOT ELZERMAN BLIP: |↑⟩ jumped OUT (I_SET→1.15 nA), |↓⟩ refilled!"
            : (shot.detected ? "SINGLE-SHOT THERMAL SPIKE: |↓⟩ escaped & refilled (false blip)"
              : "SINGLE-SHOT ELZERMAN FLAT: electron stayed trapped below E_F"));
        anim = this._packFrames(N, shot.p0_t, shot.pdn_t, shot.pup_t, env.map(e => -0.22 * e), env.map(e => 0.12 * e),
          env.map(e => 0.5 * e), Array(N).fill(0), tf.map(t => muPrev + (mu - muPrev) * Math.min(1, t / 0.18)), lbl, "readout", tf);
        if (!this.singleDot) {
          const tq = this._twoqSnapshot();
          anim.charge = this.chargeState;
          anim.p2_dn = Array(N).fill(tq.p2_dn); anim.p2_up = Array(N).fill(tq.p2_up);
          anim.q2_rx = Array(N).fill(tq.q2_rx); anim.q2_ry = Array(N).fill(tq.q2_ry); anim.q2_rz = Array(N).fill(tq.q2_rz);
        }
      } else if (kind === "full") {
        [this.rhoR, this.rhoI] = dm5(0);
        this.chargeState = "00"; [this.r6R, this.r6I] = dm6(0); this.pValley2q = 0;
        this.tCursor = 0; this.history = { t: [0], p0: [1], pdn: [0], pup: [0], pvu: [0] };
        const s1 = this._evolve(this.rhoR, this.rhoI, 70.0, 28, 0, phys, p, false);
        this._appendHist(s1.p0, s1.pdn, s1.pup, s1.pvu);
        const muCtrl = -Math.max(130, 2.5 * phys.E_Z_lo);
        const durNs = Math.max(p.edsr_dur_ns, 5.0);
        let s2;
        if (!this.singleDot) {
          this._embedDot1IntoShared(s1.rhoR, s1.rhoI, false);
          const dfSep = (phys.f_L1_GHz - phys.f_L2_GHz) * 1e3;
          const s2q = this._evolve6(this.r6R, this.r6I, durNs, 28, phys, p, {
            om1: phys.f_rabi_MHz, om2: phys.f_rabi2_MHz, df1: p.df_MHz, df2: p.df_MHz - dfSep,
          });
          this.r6R = s2q.rhoR; this.r6I = s2q.rhoI;
          this._syncDot1FromShared();
          const p1u = s2q.ud.map((v, i) => v + s2q.uu[i]);
          s2 = { rhoR: this.rhoR, rhoI: this.rhoI, p0: Array(28).fill(0), pdn: p1u.map(v => 1 - v), pup: p1u, pvu: Array(28).fill(this.pValley2q), rx: s2q.q1_rx, ry: s2q.q1_ry, rz: s2q.q1_rz };
        } else {
          s2 = this._evolve(s1.rhoR, s1.rhoI, durNs * 1e-3, 28, muCtrl, phys, p, true);
        }
        this._appendHist(s2.p0, s2.pdn, s2.pup, s2.pvu);
        const post = [0, 1, 2, 3, 4].map(i => s2.rhoR[i * 5 + i]);
        shot = this._mcShot(post, phys, p, 60.0, 0.4); this.lastShot = shot;
        const s3 = this._evolve(s2.rhoR, s2.rhoI, 60.0, 32, p.mu_read_uEV, phys, p, false);
        this._appendHist(s3.p0, s3.pdn, s3.pup, s3.pvu);
        if (this.singleDot) { this.rhoR = s3.rhoR; this.rhoI = s3.rhoI; }
        else { this._embedDot1IntoShared(s3.rhoR, s3.rhoI, false); }
        this.lastMu = p.mu_read_uEV; this.stageLabel = "FULL SEQ DONE";
        const n1 = 16, n2 = 20, n3 = 20;
        const t1 = linspace(0, 1, n1), e1 = t1.map(t => Math.sin(Math.PI * t));
        const t2 = linspace(0, 1, n2), e2 = t2.map(t => Math.sqrt(Math.sin(Math.PI * t)));
        const t3 = linspace(0, 1, n3), e3 = t3.map(t => Math.pow(Math.sin(Math.PI * t), 0.6));
        const rfAmp = Math.min(0.24, 0.06 + p.V_mw_mV * 0.003);
        anim = {
          kind: "full", label: "FULL SEQUENCE (shared solver): 1. Load (1,0) → 2. Q1 EDSR → 3. Single-Shot Elzerman",
          p0: roundArr([...interpArr(t1, s1.p0), ...interpArr(t2, s2.p0), ...interpArr(t3, shot.p0_t)], 3),
          pdn: roundArr([...interpArr(t1, s1.pdn), ...interpArr(t2, s2.pdn), ...interpArr(t3, shot.pdn_t)], 3),
          pup: roundArr([...interpArr(t1, s1.pup), ...interpArr(t2, s2.pup), ...interpArr(t3, shot.pup_t)], 3),
          rx: roundArr([...interpArr(t1, s1.rx), ...interpArr(t2, s2.rx), ...Array(n3).fill(0)], 3),
          ry: roundArr([...interpArr(t1, s1.ry), ...interpArr(t2, s2.ry), ...Array(n3).fill(0)], 3),
          rz: roundArr([...interpArr(t1, s1.rz), ...interpArr(t2, s2.rz), ...interpArr(t3, shot.pdn_t.map((v, i) => v - shot.pup_t[i]))], 3),
          dv_p1: roundArr([...e1.map(e => 0.18 * e), ...t2.map((t, i) => rfAmp * Math.sin(10 * Math.PI * t) * e2[i]), ...e3.map(e => -0.22 * e)], 3),
          dv_bres: roundArr([...e1.map(e => 0.22 * e), ...Array(n2).fill(0), ...e3.map(e => 0.12 * e)], 3),
          bridge: roundArr([...e1.map(e => 0.95 * e), ...Array(n2).fill(0), ...e3.map(e => 0.5 * e)], 3),
          edsr_rf: roundArr([...Array(n1).fill(0), ...e2, ...Array(n3).fill(0)], 3),
          mu_trace: roundArr([
            ...t1.map(t => 70 * (1 - Math.min(1, t / 0.25))),
            ...t2.map((t, i) => muCtrl * Math.min(1, t / 0.2) + 8 * Math.sin(10 * Math.PI * t) * e2[i]),
            ...t3.map(t => muCtrl + (p.mu_read_uEV - muCtrl) * Math.min(1, t / 0.2)),
          ], 1),
          shot_frac: roundArr([...Array(n1 + n2).fill(0), ...t3], 3),
        };
      } else if (kind === "shuttle_12" || kind === "shuttle_21") {
        const toD2 = kind === "shuttle_12";
        if (this.chargeState === "00") {
          notice = toD2 ? "Dot 1 is empty (0,0) — load (1,0) first before shuttling to D2." : "Dot 2 is empty (0,0) — nothing to shuttle.";
        } else if (this.chargeState === "11") {
          notice = "Both dots occupied (1,1) — unload D1 first before shuttling.";
        } else if (toD2 && this.chargeState === "01") {
          notice = "Electron is already in Dot 2 (0,1).";
        } else if (!toD2 && this.chargeState === "10") {
          notice = "Electron is already in Dot 1 (1,0).";
        } else {
          const qInit = toD2 ? this._traceOutQ2() : this._traceOutQ1();
          const sh = this._evolveShuttle(qInit, phys, p, toD2, 28, 4.0);
          const dn = { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] };
          if (toD2) { this._kron2x2To6(dn, sh.r2_end); this.chargeState = "01"; }
          else { this._kron2x2To6(sh.r1_end, dn); this.chargeState = "10"; }
          this._syncDot1FromShared();
          this.stageLabel = toD2 ? `SHUTTLED → D2 (${(sh.p_transfer * 100).toFixed(1)}%)` : `SHUTTLED → D1 (${(sh.p_transfer * 100).toFixed(1)}%)`;
          const nS = sh.p_d2.length;
          this._appendHist(sh.p_d2, sh.p1_dn, sh.p1_up, Array(nS).fill(0));
          anim = this._packFrames(nS, sh.p_d2, sh.p1_dn, sh.p1_up,
            sh.dv_p1, Array(nS).fill(0), Array(nS).fill(0), Array(nS).fill(0), Array(nS).fill(this.lastMu),
            toD2 ? `SHUTTLE D1 → D2 (4-state LZ solver, transfer=${(sh.p_transfer * 100).toFixed(1)}%): coherent tunneling across BM!`
                 : `SHUTTLE D2 → D1 (4-state LZ solver, transfer=${(sh.p_transfer * 100).toFixed(1)}%): coherent tunneling back to Dot 1!`, kind);
          anim.dv_p2 = roundArr(sh.dv_p2, 3); anim.dv_bm = roundArr(sh.dv_bm, 3);
          anim.charge = this.chargeState;
          anim.p1_dn = roundArr(sh.p1_dn, 3); anim.p1_up = roundArr(sh.p1_up, 3);
          anim.p2_dn = roundArr(sh.p2_dn, 3); anim.p2_up = roundArr(sh.p2_up, 3);
          anim.coh_dn = roundArr(sh.coh_dn, 3); anim.coh_up = roundArr(sh.coh_up, 3);
          anim.q1_rx = roundArr(sh.q1_rx, 3); anim.q1_ry = roundArr(sh.q1_ry, 3); anim.q1_rz = roundArr(sh.q1_rz, 3);
          anim.q2_rx = roundArr(sh.q2_rx, 3); anim.q2_ry = roundArr(sh.q2_ry, 3); anim.q2_rz = roundArr(sh.q2_rz, 3);
        }
      } else if (kind === "load_q2") {
        const prevCharge = this.chargeState;
        const [zR, zI] = dm5(0);
        let r2StartR = zR, r2StartI = zI;
        if (prevCharge === "01" || prevCharge === "11") {
          const q2k = this._traceOutQ1();
          r2StartR = new Float64Array(25); r2StartI = new Float64Array(25);
          r2StartR[6] = q2k.rR[0]; r2StartR[7] = q2k.rR[1]; r2StartR[11] = q2k.rR[2]; r2StartR[12] = q2k.rR[3];
          r2StartI[7] = q2k.rI[1]; r2StartI[11] = q2k.rI[2];
        }
        const r2 = this._evolve(r2StartR, r2StartI, 70.0, 32, 0, phys, p, false, null, 2);
        const q2New = this._rho5To2x2(r2.rhoR, r2.rhoI);
        let b1 = { rx: 0, ry: 0, rz: 0, pdn: 0, pup: 0 };
        if (prevCharge === "10" || prevCharge === "11") {
          const q1Keep = this._traceOutQ2();
          b1 = this._qBloch(q1Keep);
          this._kron2x2To6(q1Keep, q2New);
          this.chargeState = "11";
        } else {
          this._kron2x2To6({ rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] }, q2New);
          this.chargeState = "01";
        }
        this._syncDot1FromShared();
        const N = r2.p0.length, env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
        const pdnEnd = r2.pdn[N - 1], pupEnd = r2.pup[N - 1];
        this.stageLabel = `(${this.chargeState[0]},${this.chargeState[1]}) Q2 ${Math.round(pdnEnd * 100)}% |↓⟩`;
        const lbl = prevCharge === "10"
          ? `LOAD Q2 (1,0) → (1,1) via Res_R: kept Q1 untouched, filled D2 (P(|↓⟩)=${pdnEnd.toFixed(2)}, P(|↑⟩)=${pupEnd.toFixed(2)})`
          : `LOAD Q2 via Res_R → (${this.chargeState[0]},${this.chargeState[1]}): P(|↓⟩)=${pdnEnd.toFixed(2)}, P(|↑⟩)=${pupEnd.toFixed(2)}`;
        anim = {
          kind: "load_q2", label: lbl,
          p0: Array(N).fill(this.chargeState === "11" ? 0 : 1),
          pdn: Array(N).fill(roundVal(b1.pdn, 3)), pup: Array(N).fill(roundVal(b1.pup, 3)),
          p1_dn: Array(N).fill(roundVal(b1.pdn, 3)), p1_up: Array(N).fill(roundVal(b1.pup, 3)),
          p2_dn: roundArr(r2.pdn, 3), p2_up: roundArr(r2.pup, 3), p2_0: roundArr(r2.p0, 3),
          q1_rx: Array(N).fill(roundVal(b1.rx, 3)), q1_ry: Array(N).fill(roundVal(b1.ry, 3)), q1_rz: Array(N).fill(roundVal(b1.rz, 3)),
          q2_rx: roundArr(r2.rx, 3), q2_ry: roundArr(r2.ry, 3), q2_rz: roundArr(r2.rz, 3),
          dv_p1: Array(N).fill(0), dv_bres: Array(N).fill(0),
          dv_p2: roundArr(env.map(e => 0.18 * e), 3), dv_bres_r: roundArr(env.map(e => 0.22 * e), 3), dv_bm: Array(N).fill(0),
          bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(this.lastMu),
          charge: this.chargeState, shot_frac: null,
        };
      } else if (kind === "unload_q2") {
        const prevCharge = this.chargeState;
        if (prevCharge !== "01" && prevCharge !== "11") {
          notice = `Dot 2 is already empty (${prevCharge[0]},${prevCharge[1]}).`;
        } else {
          const mu = Math.max(70, 1.4 * phys.E_Z2_lo);
          const q2k = this._traceOutQ1();
          const r2StartR = new Float64Array(25), r2StartI = new Float64Array(25);
          r2StartR[6] = q2k.rR[0]; r2StartR[7] = q2k.rR[1]; r2StartR[11] = q2k.rR[2]; r2StartR[12] = q2k.rR[3];
          r2StartI[7] = q2k.rI[1]; r2StartI[11] = q2k.rI[2];
          const r2 = this._evolve(r2StartR, r2StartI, 70.0, 32, mu, phys, p, false, null, 2);
          let b1 = { rx: 0, ry: 0, rz: 0, pdn: 0, pup: 0 }, lbl;
          if (prevCharge === "11") {
            const q1Keep = this._traceOutQ2();
            b1 = this._qBloch(q1Keep);
            this._kron2x2To6(q1Keep, { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] });
            this.chargeState = "10";
            lbl = "UNLOAD D2 (1,1) → (1,0) via Res_R: Dot 2 drains right · Q1 preserved intact!";
          } else {
            [this.r6R, this.r6I] = dm6(0);
            this.chargeState = "00";
            lbl = "UNLOAD D2 (0,1) → (0,0) via Res_R: Dot 2 drains into right reservoir";
          }
          this._syncDot1FromShared();
          this.stageLabel = `UNLOAD D2 → (${this.chargeState[0]},${this.chargeState[1]})`;
          const N = r2.p0.length, env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
          anim = {
            kind: "unload_q2", label: lbl,
            p0: Array(N).fill(this.chargeState === "10" ? 0 : 1),
            pdn: Array(N).fill(roundVal(b1.pdn, 3)), pup: Array(N).fill(roundVal(b1.pup, 3)),
            p1_dn: Array(N).fill(roundVal(b1.pdn, 3)), p1_up: Array(N).fill(roundVal(b1.pup, 3)),
            p2_dn: roundArr(r2.pdn, 3), p2_up: roundArr(r2.pup, 3), p2_0: roundArr(r2.p0, 3),
            q1_rx: Array(N).fill(roundVal(b1.rx, 3)), q1_ry: Array(N).fill(roundVal(b1.ry, 3)), q1_rz: Array(N).fill(roundVal(b1.rz, 3)),
            q2_rx: roundArr(r2.rx, 3), q2_ry: roundArr(r2.ry, 3), q2_rz: roundArr(r2.rz, 3),
            dv_p1: Array(N).fill(0), dv_bres: Array(N).fill(0),
            dv_p2: roundArr(env.map(e => -0.30 * e), 3), dv_bres_r: roundArr(env.map(e => 0.24 * e), 3), dv_bm: Array(N).fill(0),
            bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(this.lastMu),
            charge: this.chargeState, shot_frac: null,
          };
        }
      } else if (kind === "readout_q2") {
        const mu = p.mu_read_uEV;
        const prevQ1 = this.chargeState === "10" || this.chargeState === "11";
        const hasQ2 = this.chargeState === "01" || this.chargeState === "11";
        const q1Keep = prevQ1 ? this._traceOutQ2() : { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] };
        const b1 = prevQ1 ? this._qBloch(q1Keep) : { rx: 0, ry: 0, rz: 0, pdn: 0, pup: 0 };
        let r2InR, r2InI;
        if (hasQ2) {
          const q2k = this._traceOutQ1();
          r2InR = new Float64Array(25); r2InI = new Float64Array(25);
          r2InR[6] = q2k.rR[0]; r2InR[7] = q2k.rR[1]; r2InR[11] = q2k.rR[2]; r2InR[12] = q2k.rR[3];
          r2InI[7] = q2k.rI[1]; r2InI[11] = q2k.rI[2];
        } else { [r2InR, r2InI] = dm5(0); }
        const probs2 = [0, 1, 2, 3, 4].map(i => r2InR[i * 5 + i]);
        shotQ2 = this._mcShot(probs2, phys, p, 60.0, 0.4, 0.030, 2);
        this.lastShotQ2 = shotQ2;
        const r2Ev = this._evolve(r2InR, r2InI, 60.0, 48, mu, phys, p, false, null, 2);
        const q2End = this._rho5To2x2(r2Ev.rhoR, r2Ev.rhoI);
        if (q2End.occ > 0.15) {
          this.chargeState = prevQ1 ? "11" : "01";
          this._kron2x2To6(q1Keep, q2End);
        } else {
          this.chargeState = prevQ1 ? "10" : "00";
          this._kron2x2To6(q1Keep, { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] });
        }
        this._syncDot1FromShared();
        this.stageLabel = "READOUT Q2 (SET_R)";
        const N = 48, tf = linspace(0, 1, N), env = tf.map(t => Math.pow(Math.sin(Math.PI * t), 0.6));
        const p20a = interpArr(tf, shotQ2.p0_t), p2da = interpArr(tf, shotQ2.pdn_t), p2ua = interpArr(tf, shotQ2.pup_t);
        const lbl = shotQ2.init_empty ? "Q2 ELZERMAN (SET_R, started EMPTY): I_SET,R starts HIGH (1.15 nA), Res_R fills D2!"
          : (shotQ2.detected && shotQ2.true_up ? "Q2 ELZERMAN BLIP (SET_R): |↑⟩ jumped to Res_R · Q1 untouched!"
            : (shotQ2.detected ? "Q2 THERMAL SPIKE (SET_R): false blip · Q1 untouched!"
              : "Q2 ELZERMAN FLAT (SET_R): electron stayed in D2 · Q1 untouched!"));
        anim = {
          kind: "readout_q2", label: lbl,
          p0: Array(N).fill(prevQ1 ? 0 : 1),
          pdn: Array(N).fill(roundVal(b1.pdn, 3)), pup: Array(N).fill(roundVal(b1.pup, 3)),
          p1_dn: Array(N).fill(roundVal(b1.pdn, 3)), p1_up: Array(N).fill(roundVal(b1.pup, 3)),
          p2_dn: roundArr(p2da, 3), p2_up: roundArr(p2ua, 3), p2_0: roundArr(p20a, 3),
          q1_rx: Array(N).fill(roundVal(b1.rx, 3)), q1_ry: Array(N).fill(roundVal(b1.ry, 3)), q1_rz: Array(N).fill(roundVal(b1.rz, 3)),
          q2_rx: Array(N).fill(0), q2_ry: Array(N).fill(0), q2_rz: roundArr(p2da.map((v, i) => v - p2ua[i]), 3),
          dv_p1: Array(N).fill(0), dv_bres: Array(N).fill(0),
          dv_p2: roundArr(env.map(e => -0.22 * e), 3), dv_bres_r: roundArr(env.map(e => 0.12 * e), 3), dv_bm: Array(N).fill(0),
          bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(this.lastMu),
          charge: this.chargeState, shot_frac: roundArr(tf, 3), shot_q2_frac: roundArr(tf, 3),
        };
      } else if (kind === "readout_both") {
        const mu = p.mu_read_uEV;
        this._syncDot1FromShared();
        let s1Init = 0, s2Init = 0, r1InR, r1InI, r2InR, r2InI;
        if (this.chargeState === "11") {
          const d4 = [Math.max(0, this.r6R[0]), Math.max(0, this.r6R[7]), Math.max(0, this.r6R[14]), Math.max(0, this.r6R[21])];
          const ds = d4[0] + d4[1] + d4[2] + d4[3] || 1;
          let rv = Math.random() * ds, idx = 0;
          for (let i = 0; i < 4; i++) { rv -= d4[i]; if (rv <= 0) { idx = i; break; } }
          s1Init = (idx >= 2) ? 2 : 1;
          s2Init = (idx % 2 === 1) ? 2 : 1;
          r1InR = this.rhoR; r1InI = this.rhoI;
          const q2k = this._traceOutQ1();
          r2InR = new Float64Array(25); r2InI = new Float64Array(25);
          r2InR[6] = q2k.rR[0]; r2InR[7] = q2k.rR[1]; r2InR[11] = q2k.rR[2]; r2InR[12] = q2k.rR[3];
          r2InI[7] = q2k.rI[1]; r2InI[11] = q2k.rI[2];
        } else if (this.chargeState === "10") {
          const pr1 = this._rhoProbs();
          let rv = Math.random() * (pr1.reduce((a, b) => a + b, 0) || 1);
          for (let i = 0; i < 5; i++) { rv -= Math.max(0, pr1[i]); if (rv <= 0) { s1Init = i; break; } }
          r1InR = this.rhoR; r1InI = this.rhoI; [r2InR, r2InI] = dm5(0);
        } else if (this.chargeState === "01") {
          const q2k = this._traceOutQ1();
          r2InR = new Float64Array(25); r2InI = new Float64Array(25);
          r2InR[6] = q2k.rR[0]; r2InR[7] = q2k.rR[1]; r2InR[11] = q2k.rR[2]; r2InR[12] = q2k.rR[3];
          r2InI[7] = q2k.rI[1]; r2InI[11] = q2k.rI[2];
          s2Init = Math.random() < q2k.rR[0] ? 1 : 2;
          [r1InR, r1InI] = dm5(0);
        } else { [r1InR, r1InI] = dm5(0); [r2InR, r2InI] = dm5(0); }

        shot = this._mcShot(this._rhoProbs(), phys, p, 60.0, 0.4, 0.030, 1, s1Init);
        shotQ2 = this._mcShot([0, 1, 2, 3, 4].map(i => r2InR[i * 5 + i]), phys, p, 60.0, 0.4, 0.030, 2, s2Init);
        this.lastShot = shot; this.lastShotQ2 = shotQ2;

        const r1Ev = this._evolve(r1InR, r1InI, 60.0, 48, mu, phys, p, false, null, 1);
        const r2Ev = this._evolve(r2InR, r2InI, 60.0, 48, mu, phys, p, false, null, 2);
        const q1End = this._rho5To2x2(r1Ev.rhoR, r1Ev.rhoI);
        const q2End = this._rho5To2x2(r2Ev.rhoR, r2Ev.rhoI);
        const dn = { rR: [1, 0, 0, 0], rI: [0, 0, 0, 0] };
        this.chargeState = (q1End.occ > 0.15 ? "1" : "0") + (q2End.occ > 0.15 ? "1" : "0");
        this._kron2x2To6(q1End.occ > 0.15 ? q1End : dn, q2End.occ > 0.15 ? q2End : dn);
        this._syncDot1FromShared();
        const b1 = shot.true_up ? "↑" : (shot.init_empty ? "0" : "↓");
        const b2 = shotQ2.true_up ? "↑" : (shotQ2.init_empty ? "0" : "↓");
        this.stageLabel = `DUAL RO: |${b1}${b2}⟩ (${shot.detected ? "B" : "F"}/${shotQ2.detected ? "B" : "F"})`;
        const N = 48, tf = linspace(0, 1, N), env = tf.map(t => Math.pow(Math.sin(Math.PI * t), 0.6));
        const p10a = interpArr(tf, shot.p0_t), p1da = interpArr(tf, shot.pdn_t), p1ua = interpArr(tf, shot.pup_t);
        const p20a = interpArr(tf, shotQ2.p0_t), p2da = interpArr(tf, shotQ2.pdn_t), p2ua = interpArr(tf, shotQ2.pup_t);
        this._appendHist(p10a, p1da, p1ua, Array(N).fill(0));
        anim = {
          kind: "readout_both",
          label: `PARALLEL ELZERMAN (SET_L & SET_R): Joint sample |${b1}${b2}⟩ → Q1=${shot.detected ? "BLIP" : "FLAT"}, Q2=${shotQ2.detected ? "BLIP" : "FLAT"}!`,
          p0: roundArr(p10a, 3), pdn: roundArr(p1da, 3), pup: roundArr(p1ua, 3),
          p1_dn: roundArr(p1da, 3), p1_up: roundArr(p1ua, 3),
          p2_dn: roundArr(p2da, 3), p2_up: roundArr(p2ua, 3), p2_0: roundArr(p20a, 3),
          q1_rx: Array(N).fill(0), q1_ry: Array(N).fill(0), q1_rz: roundArr(p1da.map((v, i) => v - p1ua[i]), 3),
          q2_rx: Array(N).fill(0), q2_ry: Array(N).fill(0), q2_rz: roundArr(p2da.map((v, i) => v - p2ua[i]), 3),
          dv_p1: roundArr(env.map(e => -0.22 * e), 3), dv_bres: roundArr(env.map(e => 0.12 * e), 3),
          dv_p2: roundArr(env.map(e => -0.22 * e), 3), dv_bres_r: roundArr(env.map(e => 0.12 * e), 3), dv_bm: Array(N).fill(0),
          bridge: roundArr(env.map(e => 0.5 * e), 3), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(mu),
          charge: this.chargeState, shot_frac: roundArr(tf, 3), shot_q2_frac: roundArr(tf, 3),
        };
      } else if (kind === "load_11") {
        // Context-aware loading into (1,1) using PURE solved dynamics (parallel dual-reservoir or LZ shuttle)
        const prevCharge = this.chargeState;
        const [zR, zI] = dm5(0);
        if (prevCharge === "11") {
          notice = "Already in (1,1) — unload D1/D2 or Reset (0,0) to reload.";
        } else if (prevCharge === "10" && this.dualReservoir) {
          const q1Keep = this._traceOutQ2();
          const b1 = this._qBloch(q1Keep);
          const s2 = this._evolve(zR, zI, 70.0, 28, 0, phys, p, false, null, 2);
          const q2New = this._rho5To2x2(s2.rhoR, s2.rhoI);
          this._kron2x2To6(q1Keep, q2New);
          this.chargeState = "11";
          this._syncDot1FromShared();
          this.lastMu = 0; this.stageLabel = "LOADED (1,0) → (1,1)";
          const N = s2.p0.length, env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
          anim = {
            kind: "load_q2",
            label: "LOAD (1,0) → (1,1) via Res_R: kept Q1 untouched in D1, loaded Q2 directly from right reservoir!",
            p0: Array(N).fill(0),
            pdn: Array(N).fill(roundVal(b1.pdn, 3)), pup: Array(N).fill(roundVal(b1.pup, 3)),
            p1_dn: Array(N).fill(roundVal(b1.pdn, 3)), p1_up: Array(N).fill(roundVal(b1.pup, 3)),
            p2_dn: roundArr(s2.pdn, 3), p2_up: roundArr(s2.pup, 3), p2_0: roundArr(s2.p0, 3),
            q1_rx: Array(N).fill(roundVal(b1.rx, 3)), q1_ry: Array(N).fill(roundVal(b1.ry, 3)), q1_rz: Array(N).fill(roundVal(b1.rz, 3)),
            q2_rx: roundArr(s2.rx, 3), q2_ry: roundArr(s2.ry, 3), q2_rz: roundArr(s2.rz, 3),
            dv_p1: Array(N).fill(0), dv_bres: Array(N).fill(0),
            dv_p2: roundArr(env.map(e => 0.18 * e), 3), dv_bres_r: roundArr(env.map(e => 0.22 * e), 3), dv_bm: Array(N).fill(0),
            bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(0),
            charge: "11", shot_frac: null,
          };
        } else if (prevCharge === "10") {
          const q1Prev = this._traceOutQ2();
          const sh = this._evolveShuttle(q1Prev, phys, p, true, 24, 4.0);
          const q2Keep = sh.r2_end;
          const bk = this._qBloch(q2Keep);
          const sNew = this._evolve(zR, zI, 70.0, 24, 0, phys, p, false);
          const q1New = this._rho5To2x2(sNew.rhoR, sNew.rhoI);
          this._kron2x2To6(q1New, q2Keep);
          this.chargeState = "11";
          this._syncDot1FromShared();
          this.lastMu = 0; this.stageLabel = "LOADED (1,0) → (1,1)";
          this._appendHist(sh.p_d2, sh.p1_dn, sh.p1_up, Array(sh.p_d2.length).fill(0));
          this._appendHist(sNew.p0, sNew.pdn, sNew.pup, sNew.pvu);
          const n1 = sh.p_d2.length, n2 = sNew.p0.length;
          const e2 = linspace(0, 1, n2).map(t => Math.sin(Math.PI * t));
          anim = {
            kind: "load_11", label: `LOAD (1,0) → (1,1): kept Q1, 4-state LZ shuttle (${(sh.p_transfer * 100).toFixed(1)}%) D1→D2, loaded fresh Q1!`,
            p0: roundArr([...sh.p_d2, ...sNew.p0], 3),
            pdn: roundArr([...sh.p1_dn, ...sNew.pdn], 3),
            pup: roundArr([...sh.p1_up, ...sNew.pup], 3),
            p1_dn: roundArr([...sh.p1_dn, ...sNew.pdn], 3),
            p1_up: roundArr([...sh.p1_up, ...sNew.pup], 3),
            p2_dn: roundArr([...sh.p2_dn, ...Array(n2).fill(bk.pdn)], 3),
            p2_up: roundArr([...sh.p2_up, ...Array(n2).fill(bk.pup)], 3),
            coh_dn: roundArr([...sh.coh_dn, ...Array(n2).fill(0)], 3),
            coh_up: roundArr([...sh.coh_up, ...Array(n2).fill(0)], 3),
            q1_rx: roundArr([...sh.q1_rx, ...sNew.rx], 3),
            q1_ry: roundArr([...sh.q1_ry, ...sNew.ry], 3),
            q1_rz: roundArr([...sh.q1_rz, ...sNew.rz], 3),
            q2_rx: roundArr([...sh.q2_rx, ...Array(n2).fill(bk.rx)], 3),
            q2_ry: roundArr([...sh.q2_ry, ...Array(n2).fill(bk.ry)], 3),
            q2_rz: roundArr([...sh.q2_rz, ...Array(n2).fill(bk.rz)], 3),
            dv_p1: roundArr([...sh.dv_p1, ...e2.map(e => 0.18 * e)], 3),
            dv_bres: roundArr([...Array(n1).fill(0), ...e2.map(e => 0.22 * e)], 3),
            dv_p2: roundArr([...sh.dv_p2, ...Array(n2).fill(0)], 3),
            dv_bm: roundArr([...sh.dv_bm, ...Array(n2).fill(0)], 3),
            bridge: roundArr([...Array(n1).fill(0), ...e2.map(e => 0.95 * e)], 3),
            edsr_rf: Array(n1 + n2).fill(0), mu_trace: Array(n1 + n2).fill(0), charge: "11", shot_frac: null,
          };
        } else if (prevCharge === "01") {
          const q2Keep = this._traceOutQ1();
          const bk = this._qBloch(q2Keep);
          const sNew = this._evolve(zR, zI, 70.0, 28, 0, phys, p, false);
          const q1New = this._rho5To2x2(sNew.rhoR, sNew.rhoI);
          this._kron2x2To6(q1New, q2Keep);
          this.chargeState = "11";
          this._syncDot1FromShared();
          this.lastMu = 0; this.stageLabel = "LOADED (0,1) → (1,1)";
          this._appendHist(sNew.p0, sNew.pdn, sNew.pup, sNew.pvu);
          const N = sNew.p0.length, env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
          anim = {
            kind: "load_11", label: "LOAD (0,1) → (1,1): kept Q2 in Dot 2 intact, loaded fresh Q1 into Dot 1!",
            p0: roundArr(sNew.p0, 3), pdn: roundArr(sNew.pdn, 3), pup: roundArr(sNew.pup, 3),
            p1_dn: roundArr(sNew.pdn, 3), p1_up: roundArr(sNew.pup, 3),
            p2_dn: Array(N).fill(roundVal(bk.pdn, 3)), p2_up: Array(N).fill(roundVal(bk.pup, 3)),
            coh_dn: Array(N).fill(0), coh_up: Array(N).fill(0),
            q1_rx: roundArr(sNew.rx, 3), q1_ry: roundArr(sNew.ry, 3), q1_rz: roundArr(sNew.rz, 3),
            q2_rx: Array(N).fill(roundVal(bk.rx, 3)), q2_ry: Array(N).fill(roundVal(bk.ry, 3)), q2_rz: Array(N).fill(roundVal(bk.rz, 3)),
            dv_p1: roundArr(env.map(e => 0.18 * e), 3), dv_bres: roundArr(env.map(e => 0.22 * e), 3),
            dv_p2: Array(N).fill(0), dv_bm: Array(N).fill(0),
            bridge: roundArr(env.map(e => 0.95 * e), 3), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(0), charge: "11", shot_frac: null,
          };
        } else if (this.dualReservoir) {
          const s1 = this._evolve(zR, zI, 70.0, 28, 0, phys, p, false, null, 1);
          const s2 = this._evolve(zR, zI, 70.0, 28, 0, phys, p, false, null, 2);
          const q1New = this._rho5To2x2(s1.rhoR, s1.rhoI);
          const q2New = this._rho5To2x2(s2.rhoR, s2.rhoI);
          this._kron2x2To6(q1New, q2New);
          this.chargeState = "11"; this.pValley2q = 0;
          this._syncDot1FromShared();
          this.lastMu = 0; this.stageLabel = "LOADED (1,1) PARALLEL";
          this._appendHist(s1.p0, s1.pdn, s1.pup, s1.pvu);
          const N = s1.p0.length, env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
          anim = {
            kind: "load_11",
            label: "LOAD (0,0) → (1,1) PARALLEL: Q1 loaded from Res_L & Q2 loaded from Res_R simultaneously!",
            p0: roundArr(s1.p0, 3), pdn: roundArr(s1.pdn, 3), pup: roundArr(s1.pup, 3),
            p1_dn: roundArr(s1.pdn, 3), p1_up: roundArr(s1.pup, 3),
            p2_dn: roundArr(s2.pdn, 3), p2_up: roundArr(s2.pup, 3), p2_0: roundArr(s2.p0, 3),
            coh_dn: Array(N).fill(0), coh_up: Array(N).fill(0),
            q1_rx: roundArr(s1.rx, 3), q1_ry: roundArr(s1.ry, 3), q1_rz: roundArr(s1.rz, 3),
            q2_rx: roundArr(s2.rx, 3), q2_ry: roundArr(s2.ry, 3), q2_rz: roundArr(s2.rz, 3),
            dv_p1: roundArr(env.map(e => 0.18 * e), 3), dv_bres: roundArr(env.map(e => 0.22 * e), 3),
            dv_p2: roundArr(env.map(e => 0.18 * e), 3), dv_bres_r: roundArr(env.map(e => 0.22 * e), 3), dv_bm: Array(N).fill(0),
            bridge: roundArr(env.map(e => 0.95 * e), 3), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(0),
            charge: "11", shot_frac: null,
          };
        } else {
          const s1 = this._evolve(zR, zI, 70.0, 20, 0, phys, p, false);
          const q1First = this._rho5To2x2(s1.rhoR, s1.rhoI);
          const sh = this._evolveShuttle(q1First, phys, p, true, 20, 4.0);
          const q2Mv = sh.r2_end;
          const bm = this._qBloch(q2Mv);
          const s2 = this._evolve(zR, zI, 70.0, 20, 0, phys, p, false);
          const q1New = this._rho5To2x2(s2.rhoR, s2.rhoI);
          this._kron2x2To6(q1New, q2Mv);
          this.chargeState = "11"; this.pValley2q = 0;
          this._syncDot1FromShared();
          this.lastMu = 0; this.stageLabel = "LOADED (0,0) → (1,1)";
          this._appendHist(s1.p0, s1.pdn, s1.pup, s1.pvu);
          this._appendHist(sh.p_d2, sh.p1_dn, sh.p1_up, Array(sh.p_d2.length).fill(0));
          this._appendHist(s2.p0, s2.pdn, s2.pup, s2.pvu);
          const n1 = s1.p0.length, n2 = sh.p_d2.length, n3 = s2.p0.length;
          const e1 = linspace(0, 1, n1).map(t => Math.sin(Math.PI * t));
          const e3 = linspace(0, 1, n3).map(t => Math.sin(Math.PI * t));
          anim = {
            kind: "load_11", label: `LOAD (0,0) → (1,1): Load D1 → 4-state LZ shuttle (${(sh.p_transfer * 100).toFixed(1)}%) D1→D2 → Load D1!`,
            p0: roundArr([...s1.p0, ...sh.p_d2, ...s2.p0], 3),
            pdn: roundArr([...s1.pdn, ...sh.p1_dn, ...s2.pdn], 3),
            pup: roundArr([...s1.pup, ...sh.p1_up, ...s2.pup], 3),
            p1_dn: roundArr([...s1.pdn, ...sh.p1_dn, ...s2.pdn], 3),
            p1_up: roundArr([...s1.pup, ...sh.p1_up, ...s2.pup], 3),
            p2_dn: roundArr([...Array(n1).fill(0), ...sh.p2_dn, ...Array(n3).fill(bm.pdn)], 3),
            p2_up: roundArr([...Array(n1).fill(0), ...sh.p2_up, ...Array(n3).fill(bm.pup)], 3),
            coh_dn: roundArr([...Array(n1).fill(0), ...sh.coh_dn, ...Array(n3).fill(0)], 3),
            coh_up: roundArr([...Array(n1).fill(0), ...sh.coh_up, ...Array(n3).fill(0)], 3),
            q1_rx: roundArr([...s1.rx, ...sh.q1_rx, ...s2.rx], 3),
            q1_ry: roundArr([...s1.ry, ...sh.q1_ry, ...s2.ry], 3),
            q1_rz: roundArr([...s1.rz, ...sh.q1_rz, ...s2.rz], 3),
            q2_rx: roundArr([...Array(n1).fill(0), ...sh.q2_rx, ...Array(n3).fill(bm.rx)], 3),
            q2_ry: roundArr([...Array(n1).fill(0), ...sh.q2_ry, ...Array(n3).fill(bm.ry)], 3),
            q2_rz: roundArr([...Array(n1).fill(0), ...sh.q2_rz, ...Array(n3).fill(bm.rz)], 3),
            dv_p1: roundArr([...e1.map(e => 0.18 * e), ...sh.dv_p1, ...e3.map(e => 0.18 * e)], 3),
            dv_bres: roundArr([...e1.map(e => 0.22 * e), ...Array(n2).fill(0), ...e3.map(e => 0.22 * e)], 3),
            dv_p2: roundArr([...Array(n1).fill(0), ...sh.dv_p2, ...Array(n3).fill(0)], 3),
            dv_bm: roundArr([...Array(n1).fill(0), ...sh.dv_bm, ...Array(n3).fill(0)], 3),
            bridge: roundArr([...e1.map(e => 0.95 * e), ...Array(n2).fill(0), ...e3.map(e => 0.95 * e)], 3),
            edsr_rf: Array(n1 + n2 + n3).fill(0), mu_trace: Array(n1 + n2 + n3).fill(0), charge: "11", shot_frac: null,
          };
        }
      } else if (kind === "cz_gate" || kind === "entangle_bell") {
        const [tcOn] = exchangeCouplingMHz(-0.24);
        const pv = (25 * Math.PI) / 180, tcEff = tcOn * Math.cos(0.5 * pv);
        const jOn = ((4 * tcEff * tcEff) / U_HUBBARD_UEV) / H_UEV_GHZ * 1e3;
        const tCz = 500.0 / Math.max(jOn, 0.1);
        const dfSep = (phys.f_L1_GHz - phys.f_L2_GHz) * 1e3;
        if (kind === "cz_gate") {
          if (this.chargeState !== "11") {
            notice = `CZ requires (1,1) — currently (${this.chargeState[0]},${this.chargeState[1]}). Click Load (1,0) → (1,1) first.`;
          } else {
            const N = 34;
            const r2 = this._evolve6(this.r6R, this.r6I, tCz, N, phys, p, { df1: 0.5 * dfSep, df2: -0.5 * dfSep, tcUeV: tcOn, epsUeV: 0 });
            const uVz = this._calibrateVz(phys, p, tcOn, tCz, dfSep);
            [this.r6R, this.r6I] = this._applyDiagU6(r2.rhoR, r2.rhoI, uVz);
            this._syncDot1FromShared();
            this.stageLabel = `CZ 18-st (J≈${jOn.toFixed(1)} MHz)`;
            const env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
            const p1u = r2.ud.map((v, i) => v + r2.uu[i]);
            const p2u = r2.du.map((v, i) => v + r2.uu[i]);
            const p1d = p1u.map((v, i) => Math.max(0, 1 - v - r2.s02[i] - r2.s20[i]));
            const p2d = p2u.map((v, i) => Math.max(0, 1 - v - r2.s02[i] - r2.s20[i]));
            const hyb = r2.s02.map((v, i) => clamp(2 * Math.sqrt(Math.max(0, v + r2.s20[i])), 0, 1));
            anim = {
              kind: "cz_gate", label: `2Q CZ GATE: BM pulsed → t_c=${tcOn.toFixed(1)} µeV, J=${jOn.toFixed(1)} MHz, t_CZ=${tCz.toFixed(1)} ns`,
              p0: roundArr(r2.s02, 3), pdn: roundArr(p1d, 3), pup: roundArr(p1u, 3),
              p1_dn: roundArr(p1d, 3), p1_up: roundArr(p1u, 3),
              p2_dn: roundArr(p2d, 3), p2_up: roundArr(p2u, 3),
              coh_dn: roundArr(hyb, 3), coh_up: roundArr(hyb, 3),
              q1_rx: roundArr(r2.q1_rx, 3), q1_ry: roundArr(r2.q1_ry, 3), q1_rz: roundArr(r2.q1_rz, 3),
              q2_rx: roundArr(r2.q2_rx, 3), q2_ry: roundArr(r2.q2_ry, 3), q2_rz: roundArr(r2.q2_rz, 3),
              dv_p1: Array(N).fill(0), dv_bres: Array(N).fill(0), dv_p2: Array(N).fill(0), dv_bm: roundArr(env.map(e => 0.24 * e), 3),
              bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(this.lastMu), charge: "11", shot_frac: null,
            };
          }
        } else {
          this.chargeState = "11";
          const f1 = Math.max(phys.f_rabi_MHz, 3.0), f2 = Math.max(phys.f_rabi2_MHz, 3.0);
          const [ddR, ddI] = dm6(0);
          const s1 = this._evolve6(ddR, ddI, 250 / f1, 12, phys, p, { om1: -f1, axis: "y" });
          const s2 = this._evolve6(s1.rhoR, s1.rhoI, 250 / f2, 12, phys, p, { om2: f2, axis: "y" });
          const s3 = this._evolve6(s2.rhoR, s2.rhoI, tCz, 16, phys, p, { df1: 0.5 * dfSep, df2: -0.5 * dfSep, tcUeV: tcOn, epsUeV: 0 });
          const uVz = this._calibrateVz(phys, p, tcOn, tCz, dfSep);
          const [czR, czI] = this._applyDiagU6(s3.rhoR, s3.rhoI, uVz);
          const s4 = this._evolve6(czR, czI, 250 / f2, 12, phys, p, { om2: -f2, axis: "y" });
          this.r6R = s4.rhoR; this.r6I = s4.rhoI;
          this._syncDot1FromShared();
          const tq = this._twoqSnapshot();
          this.stageLabel = `BELL |Φ+⟩ (C=${tq.concurrence.toFixed(2)})`;
          const catS = fn => [...fn(s1), ...fn(s2).slice(1), ...fn(s3).slice(1), ...fn(s4).slice(1)];
          const p0a = catS(st => st.s02);
          const p1u = catS(st => st.ud.map((v, i) => v + st.uu[i]));
          const p2u = catS(st => st.du.map((v, i) => v + st.uu[i]));
          const p1d = catS(st => st.ud.map((v, i) => Math.max(0, 1 - (v + st.uu[i]) - st.s02[i] - st.s20[i])));
          const p2d = catS(st => st.du.map((v, i) => Math.max(0, 1 - (v + st.uu[i]) - st.s02[i] - st.s20[i])));
          const hyb = catS(st => st.s02.map((v, i) => clamp(2 * Math.sqrt(Math.max(0, v + st.s20[i])), 0, 1)));
          this._appendHist(p0a, p1d, p1u, Array(p1u.length).fill(this.pValley2q));
          const n1 = 12, n2 = 11, n3 = 15, n4 = 11;
          const tA = linspace(0, 1, n1), tB = linspace(0, 1, n2), tC = linspace(0, 1, n3), tD = linspace(0, 1, n4);
          const eA = tA.map(t => Math.sqrt(Math.sin(Math.PI * t))), eB = tB.map(t => Math.sqrt(Math.sin(Math.PI * t)));
          const eC = tC.map(t => Math.sin(Math.PI * t)), eD = tD.map(t => Math.sqrt(Math.sin(Math.PI * t)));
          anim = {
            kind: "entangle_bell", label: `BELL |Φ+⟩ = (|↓↓⟩+|↑↑⟩)/√2! J=${jOn.toFixed(1)} MHz · Concurrence C=${tq.concurrence.toFixed(2)}`,
            p0: roundArr(p0a, 3), pdn: roundArr(p1d, 3), pup: roundArr(p1u, 3),
            p1_dn: roundArr(p1d, 3), p1_up: roundArr(p1u, 3),
            p2_dn: roundArr(p2d, 3), p2_up: roundArr(p2u, 3),
            coh_dn: roundArr(hyb, 3), coh_up: roundArr(hyb, 3),
            q1_rx: roundArr(catS(st => st.q1_rx), 3), q1_ry: roundArr(catS(st => st.q1_ry), 3), q1_rz: roundArr(catS(st => st.q1_rz), 3),
            q2_rx: roundArr(catS(st => st.q2_rx), 3), q2_ry: roundArr(catS(st => st.q2_ry), 3), q2_rz: roundArr(catS(st => st.q2_rz), 3),
            dv_p1: roundArr([...tA.map((t, i) => 0.14 * Math.sin(6 * Math.PI * t) * eA[i]), ...Array(n2 + n3 + n4).fill(0)], 3),
            dv_bres: Array(n1 + n2 + n3 + n4).fill(0),
            dv_p2: roundArr([...Array(n1).fill(0), ...tB.map((t, i) => 0.14 * Math.sin(6 * Math.PI * t) * eB[i]), ...Array(n3).fill(0), ...tD.map((t, i) => 0.14 * Math.sin(6 * Math.PI * t) * eD[i])], 3),
            dv_bm: roundArr([...Array(n1 + n2).fill(0), ...eC.map(e => 0.24 * e), ...Array(n4).fill(0)], 3),
            bridge: Array(n1 + n2 + n3 + n4).fill(0),
            edsr_rf: roundArr([...eA, ...eB, ...Array(n3).fill(0), ...eD], 3),
            mu_trace: Array(n1 + n2 + n3 + n4).fill(this.lastMu), charge: "11", shot_frac: null,
          };
        }
      } else if (kind === "psb_readout") {
        if (this.chargeState !== "11") {
          notice = `PSB Readout requires (1,1) — currently (${this.chargeState[0]},${this.chargeState[1]}). Click Load (1,0) → (1,1) first.`;
        } else {
          const [tcPsb] = exchangeCouplingMHz(-0.22);
          const dfSep = (phys.f_L1_GHz - phys.f_L2_GHz) * 1e3;
          const rP = this._evolve6(this.r6R, this.r6I, 180.0, 32, phys, p, { df1: 0.5 * dfSep, df2: -0.5 * dfSep, tcUeV: tcPsb, epsUeV: 2000.0 });
          this.r6R = rP.rhoR; this.r6I = rP.rhoI;
          this._syncDot1FromShared();
          const pS02 = rP.s02[31];
          this.stageLabel = `PSB READOUT: S(0,2)=${Math.round(pS02 * 100)}%, BLK=${Math.round((1 - pS02) * 100)}%`;
          const N = 32, env = linspace(0, 1, N).map(t => Math.sin(Math.PI * t));
          const hybPsb = rP.s02.map(v => clamp(2 * Math.sqrt(Math.max(0, v * (1 - v))), 0, 1));
          const p1d = rP.s02.map((v, i) => Math.max(0, 1 - rP.ud[i] - rP.uu[i] - v - rP.s20[i]));
          const p1u = rP.ud.map((v, i) => v + rP.uu[i]);
          const p2d = rP.s02.map((v, i) => Math.max(0, 1 - rP.du[i] - rP.uu[i] + v));
          const p2u = rP.du.map((v, i) => v + rP.uu[i]);
          anim = {
            kind: "psb_readout", label: `PSB READOUT (ε→2.0 meV): S(1,1)→S(0,2) (${(pS02 * 100).toFixed(1)}%), Triplets blockaded (${((1 - pS02) * 100).toFixed(1)}%)`,
            p0: roundArr(rP.s02, 3), pdn: roundArr(p1d, 3), pup: roundArr(p1u, 3),
            p1_dn: roundArr(p1d, 3), p1_up: roundArr(p1u, 3),
            p2_dn: roundArr(p2d, 3), p2_up: roundArr(p2u, 3),
            coh_dn: roundArr(hybPsb, 3), coh_up: roundArr(hybPsb, 3),
            q1_rx: roundArr(rP.q1_rx, 3), q1_ry: roundArr(rP.q1_ry, 3), q1_rz: roundArr(rP.q1_rz, 3),
            q2_rx: roundArr(rP.q2_rx, 3), q2_ry: roundArr(rP.q2_ry, 3), q2_rz: roundArr(rP.q2_rz, 3),
            dv_p1: roundArr(env.map(e => -0.26 * e), 3), dv_bres: Array(N).fill(0),
            dv_p2: roundArr(env.map(e => 0.26 * e), 3), dv_bm: roundArr(env.map(e => 0.24 * e), 3),
            bridge: Array(N).fill(0), edsr_rf: Array(N).fill(0), mu_trace: Array(N).fill(this.lastMu), charge: "11", shot_frac: null,
          };
        }
      }
      if (anim && kind !== "mag_on" && kind !== "mag_off" && phys.E_Z_lo < 5) {
        anim.label = "B_z is OFF (E_down = E_up degenerate). " + anim.label;
      }
      return this._buildSnapshot(p, anim, shot, notice, shotQ2);
    }

    runExpPoint(mode, value, shots = 24, updates = null) {
      if (updates) for (const [k, v] of Object.entries(updates)) if (k in this.params) this.params[k] = Number(v);
      const p = { ...this.params };
      this._updateHysteresis(p.B0_T);
      const phys = this.extractPhysics(p);
      const durNs = mode === "rabi" ? Number(value) : p.edsr_dur_ns;
      const dfMHz = mode === "rabi" ? p.df_MHz : Number(value);

      const [zR, zI] = dm5(0);
      const s1 = this._evolve(zR, zI, 70.0, 12, 0, phys, p, false);
      const muCtrl = -Math.max(130, 2.5 * phys.E_Z_lo);
      const s2 = this._evolve(s1.rhoR, s1.rhoI, Math.max(durNs * 1e-3, 0.002), 12, muCtrl, phys, p, true, dfMHz);
      const post = [0, 1, 2, 3, 4].map(i => s2.rhoR[i * 5 + i]);
      const pUpIdeal = post[2] + post[4], pVuIdeal = post[3] + post[4];
      let hits = 0, lastShot = null;
      for (let i = 0; i < shots; i++) {
        const sh = this._mcShot(post, phys, p, 60.0, 0.4);
        lastShot = sh;
        if (sh.detected) hits++;
      }
      const s3 = this._evolve(s2.rhoR, s2.rhoI, 60.0, 12, p.mu_read_uEV, phys, p, false);
      this.rhoR = s3.rhoR; this.rhoI = s3.rhoI; this.lastShot = lastShot; this.lastMu = p.mu_read_uEV;
      this.stageLabel = mode === "rabi" ? `RABI τ=${durNs.toFixed(0)}ns` : `SPEC Δf=${dfMHz >= 0 ? "+" : ""}${dfMHz.toFixed(1)}MHz`;
      this._appendHist([...s1.p0, ...s2.p0.slice(1), ...s3.p0.slice(1)], [...s1.pdn, ...s2.pdn.slice(1), ...s3.pdn.slice(1)],
        [...s1.pup, ...s2.pup.slice(1), ...s3.pup.slice(1)], [...s1.pvu, ...s2.pvu.slice(1), ...s3.pvu.slice(1)]);
      return {
        mode, x_val: roundVal(Number(value), 2), f_GHz: roundVal(phys.f_L1_GHz + dfMHz * 1e-3, 5),
        p_up_meas: roundVal(hits / Math.max(shots, 1), 4), p_up_ideal: roundVal(pUpIdeal, 4), p_vu_ideal: roundVal(pVuIdeal, 4),
        hits, shots, stage: this.stageLabel,
        state_probs: { p0: roundVal(post[0], 4), pdn: roundVal(post[1] + post[3], 4), pup: roundVal(pUpIdeal, 4), pvu: roundVal(pVuIdeal, 4) },
        physics: {
          f_rabi_MHz: roundVal(phys.f_rabi_MHz, 2), pi_time_ns: roundVal(phys.pi_time_ns, 1),
          f_L1_GHz: roundVal(phys.f_L1_GHz, 4), f_L2_GHz: roundVal(phys.f_L2_GHz, 4),
          dBz_mT: roundVal(phys.dBz_mT, 1), tau_res_us: roundVal(phys.tau_res_us, 2),
        },
        shot: lastShot,
        history: Object.fromEntries(Object.entries(this.history).map(([k, v]) => [k, roundArr(v, 4)])),
        rf_pulse: { dv_p1: roundVal(Math.min(0.24, 0.06 + p.V_mw_mV * 0.003), 3), dur_ns: roundVal(durNs, 1), df_MHz: roundVal(dfMHz, 2) },
      };
    }
  }

  class ST0QubitEngine {
    constructor(data) {
      this.d = data;
      this.defaultV = {};
      for (const g of data.gates) this.defaultV[g.name] = g.dv;
      this.M_mag = 0.0;
      this.I_SET_00 = 1.15;
      this.I_SET_S02 = 0.25;
      this.I_SET_11 = 0.60;
      this.I_SET_THRESH = 0.425;
      this.params = {
        ACC_RES: this.defaultV.ACC_RES,
        B_RES: this.defaultV.B_RES,
        BM: -0.44,
        P2: this.defaultV.P2,
        ISO: this.defaultV.ISO,
        P_SET: this.defaultV.P_SET,
        E_F_3d: -14.0,
        eps_uEV: 300.0,
        eps_read_uEV: 320.0,
        eps_ctrl_uEV: -400.0,
        eps_j_uEV: -60.0,
        dBz_scale: 0.045,
        t_dbz_ns: 16.0,
        t_j_ns: 14.0,
        B0_T: 0.0,
        T_e_mK: 60.0,
        T1_st_us: 35.0,
        T2_star_ns: 450.0,
        charge_noise_uEV: 3.5,
      };
      this.chargeState = "00";
      this.rhoR = new Float64Array(25);
      this.rhoI = new Float64Array(25);
      this.stageLabel = "NO B_z · EMPTY (0,0)";
      this.history = { t: [0.0], ps11: [0.0], ps02: [0.0], pt0: [0.0], ptm: [0.0], ptp: [0.0], iset: [this.I_SET_00] };
      this.tCursor = 0.0;
      this.lastShot = null;
      this.lastShotQ2 = null;
    }

    _updateHysteresis(B0) {
      if (B0 >= 0.15) this.M_mag = 1.0;
      else if (B0 <= -0.15) this.M_mag = -1.0;
      else if (Math.abs(B0) < 0.03) this.M_mag = 0.0;
    }

    _tcFromVbm(vbm) {
      return clamp(1.8 * Math.exp(10.5 * (vbm - (-0.42))), 0.2, 40.0);
    }

    _exch(eps, tc) {
      const sq = Math.sqrt(eps * eps + 8.0 * tc * tc);
      const eS = 0.5 * (-eps - sq);
      const eSe = 0.5 * (-eps + sq);
      return [eS, eSe, -eS, 0.5 * (1.0 + eps / Math.max(sq, 1e-12))];
    }

    _setFromOcc(n1, n2, noiseStd = 0.030, addNoise = true) {
      const v = this.I_SET_00 - 0.10 * n1 - 0.45 * n2;
      return addNoise ? v + randn() * noiseStd : v;
    }

    _setCurrent(ps02, noiseStd = 0.030, addNoise = true) {
      return this._setFromOcc(1.0 - ps02, 1.0 + ps02, noiseStd, addNoise);
    }

    extractPhysics(p) {
      const d = this.d, B0 = p.B0_T, M = this.M_mag;
      const Bz1d = d.bz_unit_1d.map(u => B0 + M * u);
      const Bx1d = d.bx_unit_1d.map(u => M * u);
      const g1 = 1.998 + 0.008 * Math.tanh((d.dot1_x + 110.0) / 35.0) - 0.015;
      const g2 = 1.998 + 0.008 * Math.tanh((d.dot2_x + 110.0) / 35.0) - 0.015;
      const gAvg = 0.5 * (g1 + g2);
      const Bz1 = interp1d(d.dot1_x, d.x_3d, Bz1d), Bx1 = interp1d(d.dot1_x, d.x_3d, Bx1d);
      const Bz2 = interp1d(d.dot2_x, d.x_3d, Bz1d), Bx2 = interp1d(d.dot2_x, d.x_3d, Bx1d);
      const Bavg = 0.5 * (Math.hypot(Bz1, Bx1) + Math.hypot(Bz2, Bx2));
      const EZ = gAvg * MU_B_UEV_T * Bavg;
      const dBzRaw = Bz1 - Bz2;
      const dBzEff = dBzRaw * p.dBz_scale;
      const dBxEff = (Bx1 - Bx2) * 0.25;
      const dBzUeV = gAvg * MU_B_UEV_T * dBzEff;
      const dBxUeV = gAvg * MU_B_UEV_T * dBxEff;
      const fDbz = Math.abs(dBzUeV) / H_UEV_GHZ * 1e3;
      const tc = this._tcFromVbm(p.BM);
      const tcXgate = this._tcFromVbm(p.BM - 0.16);
      const epsPark = -15.0;
      const tcPark = this._tcFromVbm(p.BM + 0.10);
      const [eS, eSe, Jnow, ps02Eq] = this._exch(p.eps_uEV, tc);
      const [, , Jctrl] = this._exch(p.eps_ctrl_uEV, tcXgate);
      const [, , Jpark] = this._exch(epsPark, tcPark);
      const [, , Jj] = this._exch(p.eps_j_uEV, tc);
      const [, , , ps02Ro] = this._exch(p.eps_read_uEV, tc);
      const fJ = (Jnow / H_UEV_GHZ) * 1e3;
      const fJctrl = (Jctrl / H_UEV_GHZ) * 1e3;
      const fJpark = (Jpark / H_UEV_GHZ) * 1e3;
      const fJj = (Jj / H_UEV_GHZ) * 1e3;
      const fEffCtrl = Math.hypot(fDbz, fJctrl);
      const fEffJ = Math.hypot(fDbz, fJj);
      const epsStm = EZ > 0.5 ? EZ - (2.0 * tc * tc) / EZ : 0.0;
      return {
        Bz_1d: Bz1d, Bx_1d: Bx1d, Bz1, Bx1, Bz2, Bx2,
        E_Z_uEV: EZ, dBz_raw_mT: dBzRaw * 1e3, dBz_eff_mT: dBzEff * 1e3,
        dBz_uEV: dBzUeV, dBx_uEV: dBxUeV,
        f_dbz_MHz: fDbz, f_eff_ctrl_MHz: fEffCtrl,
        pi_dbz_ns: fDbz > 0.05 ? 500.0 / fEffCtrl : 0.0,
        t_c_uEV: tc, t_c_xgate_uEV: tcXgate, t_c_park_uEV: tcPark, eps_park_uEV: epsPark,
        J_uEV: Jnow, J_MHz: fJ, J_ctrl_MHz: fJctrl, J_park_MHz: fJpark,
        J_j_MHz: fJj, pi_j_ns: fEffJ > 0.05 ? 500.0 / fEffJ : 0.0,
        f_eff_MHz: Math.hypot(fJ, fDbz),
        p_s02_eq: ps02Eq, p_s02_ro: ps02Ro,
        e_s_now: eS, e_s_exc_now: eSe, eps_stm_uEV: epsStm,
        psb_ready: p.eps_read_uEV > 60.0 && ps02Ro > 0.85,
        zeeman_ready: EZ >= 10.0,
      };
    }

    _groundSingletDM(eps, tc) {
      const [, , , ps02] = this._exch(eps, tc);
      const a = Math.sqrt(Math.max(0, 1 - ps02)), b = -Math.sqrt(Math.max(0, ps02));
      const r = new Float64Array(25), im = new Float64Array(25);
      r[0] = a * a; r[4] = a * b; r[20] = b * a; r[24] = b * b;
      return [r, im];
    }

    _evolveST(rhoR, rhoI, tNs, nPts, eps, phys, p, includeDbz = true, tcOverride = null) {
      const tUs = Math.max(tNs * 1e-3, 1e-5);
      const Hr = new Float64Array(25), Hi = new Float64Array(25);
      const K = K_UEV_TO_RAD_US;
      const tc = tcOverride === null ? phys.t_c_uEV : tcOverride, ez = phys.E_Z_uEV;
      const dbz = includeDbz ? phys.dBz_uEV : 0.0;
      const dbx = includeDbz ? phys.dBx_uEV : 0.0;
      Hr[12] = -ez * K; Hr[18] = ez * K; Hr[24] = -eps * K;
      const tW = Math.SQRT2 * tc * K;
      Hr[4] = tW; Hr[20] = tW;
      const dW = 0.5 * dbz * K;
      Hr[1] = dW; Hr[5] = dW;
      const xW = 0.5 * dbx * K;
      Hr[2] = xW; Hr[10] = xW; Hr[3] = xW; Hr[15] = xW;

      const gT1 = 1.0 / Math.max(p.T1_st_us, 0.2);
      const gMag = 1.0 / Math.max(p.T2_star_ns * 1e-3, 0.01);
      const sq = Math.sqrt(eps * eps + 8 * Math.max(tc, 0.2) ** 2);
      const dJ = 0.5 * (1.0 + eps / sq);
      const gCh = 0.35 * Math.abs(dJ * p.charge_noise_uEV) * K;
      const kT = Math.max(KB_UEV_MK * p.T_e_mK, 0.2);
      const bf = Math.exp(-clamp(Math.abs(phys.J_uEV) / kT, 0, 40));

      const sMag = Math.sqrt(gMag / 2.0);
      const cOps = [
        { terms: [{ to: 0, from: 0, re: sMag, im: 0 }, { to: 4, from: 4, re: sMag, im: 0 }, { to: 1, from: 1, re: -sMag, im: 0 }] },
        { terms: [{ to: 0, from: 1, re: Math.sqrt(gT1), im: 0 }] },
        { terms: [{ to: 0, from: 2, re: Math.sqrt(gT1), im: 0 }] },
        { terms: [{ to: 0, from: 3, re: Math.sqrt(gT1), im: 0 }] },
      ];
      if (bf > 1e-6) cOps.push({ terms: [{ to: 1, from: 0, re: Math.sqrt(gT1 * bf), im: 0 }] });
      if (gCh > 1e-6) cOps.push({ terms: [{ to: 4, from: 4, re: Math.sqrt(gCh), im: 0 }] });
      if (eps > 50.0) cOps.push({ terms: [{ to: 4, from: 0, re: Math.sqrt(12.0 + 0.04 * gCh), im: 0 }] });

      const ev = evolveLiouvillian(5, Hr, Hi, cOps, rhoR, rhoI, tUs, nPts, [[0], [1], [2], [3], [4]]);
      return {
        rhoR: ev.rhoR, rhoI: ev.rhoI,
        ps11: Array.from(ev.expVals[0]), pt0: Array.from(ev.expVals[1]),
        ptm: Array.from(ev.expVals[2]), ptp: Array.from(ev.expVals[3]),
        ps02: Array.from(ev.expVals[4]),
      };
    }

    _evolveAdiabaticST(rhoR, rhoI, epsStart, tcStart, bmStart, epsTarget, tcTarget, bmTarget, tRampNs, tHoldNs, phys, p, nRamp = 16, nHold = 20, rampOut = true, calibratePi = false) {
      const fDbz = phys.f_dbz_MHz;
      const [, , jTgt] = this._exch(epsTarget, tcTarget);
      const fEffTgt = Math.hypot((jTgt / H_UEV_GHZ) * 1e3, fDbz);
      const tRamp = Math.max(tRampNs, 0.05);
      const dtR = tRamp / Math.max(nRamp, 1);

      const interpPt = (u, e0, e1, t0, t1, b0, b1) => {
        const s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
        const ek = (e0 < -1.0 && e1 < -1.0)
          ? -Math.abs(e0) * Math.pow(Math.abs(e1) / Math.abs(e0), s)
          : e0 + (e1 - e0) * s;
        const t0s = Math.max(t0, 1e-6);
        const tk = t0s * Math.pow(Math.max(t1, 1e-6) / t0s, s);
        const bk = b0 + (b1 - b0) * s;
        return [ek, tk, bk];
      };

      let phi1 = 0.0;
      let tHold = Math.max(tHoldNs, 0.05);
      if (calibratePi) {
        for (let k = 0; k < nRamp; k++) {
          const [ek, tk] = interpPt((k + 0.5) / nRamp, epsStart, epsTarget, tcStart, tcTarget, bmStart, bmTarget);
          const [, , jk] = this._exch(ek, tk);
          phi1 += Math.hypot((jk / H_UEV_GHZ) * 1e3, fDbz) * dtR * 1e-3;
        }
        tHold = Math.max(0.05, ((0.5 - (rampOut ? 2.0 : 1.0) * phi1) / Math.max(fEffTgt, 1.0)) * 1e3);
      }

      let curR = rhoR, curI = rhoI;
      const ps11 = [], ps02 = [], pt0 = [], ptm = [], ptp = [], epsA = [], bmA = [];
      const pushSeg = (seg, ek, bk, skipFirst) => {
        const st = skipFirst ? 1 : 0;
        for (let i = st; i < seg.ps11.length; i++) {
          ps11.push(seg.ps11[i]); ps02.push(seg.ps02[i]);
          pt0.push(seg.pt0[i]); ptm.push(seg.ptm[i]); ptp.push(seg.ptp[i]);
          epsA.push(ek); bmA.push(bk);
        }
      };

      for (let k = 0; k < nRamp; k++) {
        const [ek, tk, bk] = interpPt((k + 0.5) / nRamp, epsStart, epsTarget, tcStart, tcTarget, bmStart, bmTarget);
        const seg = this._evolveST(curR, curI, dtR, 2, ek, phys, p, true, tk);
        pushSeg(seg, ek, bk, k > 0);
        curR = seg.rhoR; curI = seg.rhoI;
      }

      const hold = this._evolveST(curR, curI, tHold, nHold, epsTarget, phys, p, true, tcTarget);
      pushSeg(hold, epsTarget, bmTarget, true);
      curR = hold.rhoR; curI = hold.rhoI;

      if (rampOut) {
        for (let k = 0; k < nRamp; k++) {
          const [ek, tk, bk] = interpPt((k + 0.5) / nRamp, epsTarget, epsStart, tcTarget, tcStart, bmTarget, bmStart);
          const seg = this._evolveST(curR, curI, dtR, 2, ek, phys, p, true, tk);
          pushSeg(seg, ek, bk, true);
          curR = seg.rhoR; curI = seg.rhoI;
        }
      }

      return {
        rhoR: curR, rhoI: curI,
        ps11, ps02, pt0, ptm, ptp, epsA, bmA,
        tHoldNs: tHold, tTotalNs: tHold + (rampOut ? 2.0 : 1.0) * tRamp,
        holdPs02: hold.ps02,
      };
    }

    _mcPsbShot(probsIn, phys, p, tRoUs = 25.0, dtUs = 0.25) {
      const n = Math.floor(tRoUs / dtUs);
      const tAxis = new Array(n);
      let probs = probsIn.map(v => Math.max(0, v));
      const pSum = probs.reduce((a, b) => a + b, 0) || 1;
      probs = probs.map(v => v / pSum);
      let r = Math.random(), state = 4;
      for (let i = 0; i < 5; i++) { r -= probs[i]; if (r <= 0) { state = i; break; } }
      const names = ["S", "T0", "T-", "T+", "S"];
      const trueLabel = names[state], trueS = state === 0 || state === 4;
      const [, , , ps02Ro] = this._exch(p.eps_read_uEV, phys.t_c_uEV);
      const rCh = p.eps_read_uEV > 20.0 ? 12.0 * ps02Ro : 0.5 * ps02Ro;
      const gT1 = (1.0 / Math.max(p.T1_st_us, 0.2)) * (phys.E_Z_uEV >= 5.0 ? 1.0 : 4.0);
      let tCur = 0.0;
      const ps02T = new Array(n), p11T = new Array(n), ptT = new Array(n), iTr = new Array(n);
      for (let k = 0; k < n; k++) {
        tAxis[k] = k * dtUs;
        const t1 = tAxis[k] + dtUs;
        let accS = 0, accT = 0;
        while (tCur < t1) {
          const rate = state === 0 ? rCh : ((state >= 1 && state <= 3) ? gT1 : 0);
          const dtEv = rate > 1e-12 ? -Math.log(Math.max(Math.random(), 1e-12)) / rate : 1e9;
          const rem = t1 - tCur;
          const seg = Math.min(dtEv, rem);
          if (state === 4) accS += seg;
          else if (state >= 1 && state <= 3) accT += seg;
          tCur += seg;
          if (dtEv < rem && rate > 1e-12) state = 4;
        }
        ps02T[k] = accS / dtUs; p11T[k] = 1.0 - ps02T[k]; ptT[k] = accT / dtUs;
        iTr[k] = this._setCurrent(ps02T[k], 0.032, true);
      }
      const start = Math.min(3, n - 1);
      let iMean = 0; for (let k = start; k < n; k++) iMean += iTr[k];
      iMean /= Math.max(n - start, 1);
      const detT = iMean >= this.I_SET_THRESH;
      return {
        t_us: roundArr(tAxis, 2), i_nA: roundArr(iTr, 3),
        ps02_t: roundArr(ps02T, 3), p11_t: roundArr(p11T, 3), pt_t: roundArr(ptT, 3),
        threshold: this.I_SET_THRESH, i_mean: roundVal(iMean, 3),
        true_state: trueLabel, true_is_singlet: trueS,
        detected_triplet: detT, detected_label: detT ? "T" : "S",
        correct: (detT && !trueS) || (!detT && trueS),
      };
    }

    _scene3D(p) {
      const d = this.d;
      const v = { ...this.defaultV };
      for (const k of ["ACC_RES", "B_RES", "BM", "P2", "ISO", "P_SET"]) if (k in v) v[k] = p[k];
      const dvTilt = p.eps_uEV / 2200.0;
      v.P1 -= 0.5 * dvTilt; v.P2 += 0.5 * dvTilt;
      const ny = d.y_disp.length, nx = d.x_disp.length;
      const Ubare = Array.from({ length: ny }, () => new Float64Array(nx));
      for (const name of d.gate_names) {
        const vn = v[name], surf = d.unit_phi_xy[name];
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) Ubare[j][i] -= 1000.0 * vn * surf[j][i];
      }
      const { U, nRel } = applyTfScreening2D(Ubare, p.E_F_3d);
      const { psi1, psi2, bridge } = computeRealDotClouds(d.x_disp, d.y_disp, U, p.E_F_3d, false);
      return { U_xy: U, n_xy: nRel, psi_dot1: psi1, psi_dot2: psi2, bridge_xy: bridge, v };
    }

    _bConesNow(B0) {
      const d = this.d;
      return {
        x: d.cones_x, y: d.cones_y, z: d.cones_x.map(() => d.z_2deg + 26.0),
        u: roundArr(d.cones_bx.map(b => this.M_mag * b), 4),
        v: roundArr(d.cones_by.map(b => this.M_mag * b), 4),
        w: roundArr(d.cones_bz.map(b => B0 + this.M_mag * b), 4),
      };
    }

    _appendHist(ps11, ps02, pt0, ptm, ptp, isetArr = null) {
      const ts = linspace(this.tCursor, this.tCursor + 1.0, ps11.length);
      this.tCursor += 1.0;
      for (let i = 1; i < ps11.length; i++) {
        this.history.t.push(ts[i]); this.history.ps11.push(ps11[i]); this.history.ps02.push(ps02[i]);
        this.history.pt0.push(pt0[i]); this.history.ptm.push(ptm[i]); this.history.ptp.push(ptp[i]);
        if (isetArr) this.history.iset.push(isetArr[i]);
        else if (this.chargeState === "00") this.history.iset.push(this.I_SET_00);
        else {
          const n1 = ps11[i] + pt0[i] + ptm[i] + ptp[i];
          const n2 = n1 + 2.0 * ps02[i];
          this.history.iset.push(this._setFromOcc(n1, n2, 0, false));
        }
      }
      if (this.history.t.length > 240) for (const k of Object.keys(this.history)) this.history[k] = this.history[k].slice(-240);
    }

    _buildSeqLoad2e(epsRo) {
      const nS = 12, s = linspace(0, 1, nS), env = s.map(t => Math.sin(Math.PI * t)), z = Array(nS).fill(0);
      const d1 = [...s, ...s.map(t => 1 - t), ...s, ...s.map(t => 1 - t)];
      const d2 = [...z, ...s, ...Array(nS).fill(1), ...s.map(t => 1 + t)];
      const dvBres = [...env.map(e => 0.24 * e), ...z, ...env.map(e => 0.24 * e), ...z];
      const dvBm = [...z, ...env.map(e => 0.20 * e), ...z, ...env.map(e => 0.14 * e)];
      const bridge = [...env.map(e => 0.95 * e), ...z, ...env.map(e => 0.95 * e), ...z];
      const epsTr = [...Array(nS).fill(-120), ...linspace(-120, 160, nS), ...linspace(160, -140, nS), ...linspace(-140, epsRo, nS)];
      const ps11 = [...z, ...z, ...s, ...s.map(t => 1 - t)];
      const ps02 = [...z, ...z, ...z, ...s];
      const iset = d1.map((v, i) => this._setFromOcc(v, d2[i], 0, false));
      return { d1, d2, dvBres, dvBm, bridge, epsTr, ps11, ps02, iset };
    }

    _energyDiagram(phys) {
      const epsGrid = linspace(-500, 450, 140);
      const eS = [], eSe = [], Jg = [], p02 = [];
      for (const e of epsGrid) {
        const [s, se, j, w] = this._exch(e, phys.t_c_uEV);
        eS.push(s); eSe.push(se); Jg.push(j); p02.push(w);
      }
      const ez = phys.E_Z_uEV;
      return {
        eps_grid: roundArr(epsGrid, 1), e_s: roundArr(eS, 2), e_s_exc: roundArr(eSe, 2),
        e_t0: epsGrid.map(() => 0), e_tm: epsGrid.map(() => -ez), e_tp: epsGrid.map(() => ez),
        J_grid: roundArr(Jg, 2), p_s02_grid: roundArr(p02, 3),
        eps_stm: roundVal(phys.eps_stm_uEV, 1), eps_now: roundVal(this.params.eps_uEV, 1),
        e_s_now: roundVal(phys.e_s_now, 2),
      };
    }

    _packFrames(nF, ps11A, ps02A, pt0A, ptmA, ptpA, epsA, bmA, label, kind, shotUpto = null, extra = null) {
      const s = linspace(0, 1, nF);
      const ps11 = interpArr(s, ps11A), ps02 = interpArr(s, ps02A);
      const pt0 = interpArr(s, pt0A), ptm = interpArr(s, ptmA), ptp = interpArr(s, ptpA);
      const epsF = interpArr(s, epsA), bmF = interpArr(s, bmA);
      const pt = pt0.map((v, i) => v + ptm[i] + ptp[i]);
      const dvBres = extra && extra.dvBres ? interpArr(s, extra.dvBres) : Array(nF).fill(0);
      const bridge = extra && extra.bridge ? interpArr(s, extra.bridge) : Array(nF).fill(0);
      const d1S = extra && extra.d1S ? interpArr(s, extra.d1S) : ps11;
      const d2S = extra && extra.d2S ? interpArr(s, extra.d2S) : ps11.map((v, i) => v + 1.85 * ps02[i]);
      const iset = extra && extra.iset ? interpArr(s, extra.iset) : d1S.map((v, i) => this._setFromOcc(Math.max(0, v + pt[i]), Math.max(0, d2S[i] + pt[i]), 0, false));
      const dvTilt = epsF.map(e => e / 2200.0);
      return {
        kind, label,
        ps11: roundArr(ps11, 3), ps02: roundArr(ps02, 3), pt0: roundArr(pt0, 3),
        ptm: roundArr(ptm, 3), ptp: roundArr(ptp, 3), pt: roundArr(pt, 3),
        d1_s: roundArr(d1S, 3), d2_s: roundArr(d2S, 3), bridge: roundArr(bridge, 3), iset: roundArr(iset, 3),
        eps_trace: roundArr(epsF, 1), dv_p1: roundArr(dvTilt.map(t => -0.5 * t), 3),
        dv_p2: roundArr(dvTilt.map(t => 0.5 * t), 3), dv_bm: roundArr(bmF, 3), dv_bres: roundArr(dvBres, 3),
        shot_frac: shotUpto ? roundArr(shotUpto, 3) : null,
      };
    }

    _buildSnapshot(p, anim = null, shot = null) {
      const phys = this.extractPhysics(p);
      const pr = [0, 1, 2, 3, 4].map(i => this.rhoR[i * 5 + i]);
      const [ps11, pt0, ptm, ptp, ps02] = pr;
      const pT = pt0 + ptm + ptp;
      const isEmpty = this.chargeState === "00";
      const rx = isEmpty ? 0 : 2.0 * this.rhoR[1], ry = isEmpty ? 0 : -2.0 * this.rhoI[1], rz = isEmpty ? 0 : ps11 - pt0;
      const d1S = isEmpty ? 0 : ps11, d2S = isEmpty ? 0 : ps11 + 2.0 * ps02;
      const iSetNow = isEmpty ? this.I_SET_00 : this._setFromOcc(ps11 + pT, ps11 + pT + 2.0 * ps02, 0, false);
      const sc = this._scene3D(p);
      return {
        params: { ...p }, M_mag: roundVal(this.M_mag, 2), charge_state: this.chargeState, stage: this.stageLabel,
        state_probs: {
          ps11: roundVal(ps11, 4), ps02: roundVal(ps02, 4), ps: roundVal(ps11 + ps02, 4),
          pt0: roundVal(pt0, 4), ptm: roundVal(ptm, 4), ptp: roundVal(ptp, 4), pt: roundVal(pT, 4),
          d1_s: roundVal(d1S, 4), d1_t: roundVal(isEmpty ? 0 : pT, 4), d2_s: roundVal(d2S, 4), d2_t: roundVal(isEmpty ? 0 : pT, 4),
          rx: roundVal(rx, 4), ry: roundVal(ry, 4), rz: roundVal(rz, 4),
        },
        physics: {
          Bz1_T: roundVal(phys.Bz1, 4), Bx1_T: roundVal(phys.Bx1, 4), E_Z_uEV: roundVal(phys.E_Z_uEV, 2),
          dBz_raw_mT: roundVal(phys.dBz_raw_mT, 1), dBz_eff_mT: roundVal(phys.dBz_eff_mT, 2),
          dBz_uEV: roundVal(phys.dBz_uEV, 3), f_dbz_MHz: roundVal(phys.f_dbz_MHz, 2), pi_dbz_ns: roundVal(phys.pi_dbz_ns, 1),
          t_c_uEV: roundVal(phys.t_c_uEV, 2), J_uEV: roundVal(phys.J_uEV, 2), J_MHz: roundVal(phys.J_MHz, 2),
          J_j_MHz: roundVal(phys.J_j_MHz, 2), pi_j_ns: roundVal(phys.pi_j_ns, 1), f_eff_MHz: roundVal(phys.f_eff_MHz, 2),
          p_s02_eq: roundVal(phys.p_s02_eq, 3), p_s02_ro: roundVal(phys.p_s02_ro, 3),
          eps_stm_uEV: roundVal(phys.eps_stm_uEV, 1), psb_ready: phys.psb_ready, zeeman_ready: phys.zeeman_ready,
          i_set_now: roundVal(iSetNow, 3),
        },
        levels: this._energyDiagram(phys),
        history: Object.fromEntries(Object.entries(this.history).map(([k, v]) => [k, roundArr(v, 4)])),
        shot: shot !== null ? shot : this.lastShot,
        anim,
        scene_3d: {
          U_xy: round2D(sc.U_xy, 1), n_xy: round2D(sc.n_xy, 3),
          psi_dot1: round2D(sc.psi_dot1, 3), psi_dot2: round2D(sc.psi_dot2, 3), bridge_xy: round2D(sc.bridge_xy, 3),
          v: Object.fromEntries(Object.entries(sc.v).map(([k, v]) => [k, roundVal(v, 3)])),
          Bz_1d: roundArr(phys.Bz_1d, 4), Bx_1d: roundArr(phys.Bx_1d, 4), b_cones: this._bConesNow(p.B0_T),
        },
      };
    }

    getInitPayload() {
      const d = this.d;
      const du = name => d.unit_phi_xy[name] ? round2D(d.unit_phi_xy[name].map(r => r.map(v => -1000.0 * v)), 2) : null;
      return {
        x_disp: d.x_disp, y_disp: d.y_disp, x_3d: d.x_3d, z_2deg: d.z_2deg,
        dot1_x: d.dot1_x, dot2_x: d.dot2_x, set_x: 160.0, bounds: d.bounds,
        gates: d.gates, single_dot: false, mode: "st0", micromagnets: d.micromagnets,
        du_p1_xy: du("P1"), du_bres_xy: du("B_RES"), du_p2_xy: du("P2"), du_bm_xy: du("BM"),
        bz_unit_1d: d.bz_unit_1d, bx_unit_1d: d.bx_unit_1d,
        state: this._buildSnapshot(this.params),
      };
    }

    updateParams(updates) {
      for (const [k, v] of Object.entries(updates || {})) if (k in this.params) this.params[k] = Number(v);
      this._updateHysteresis(this.params.B0_T);
      return this._buildSnapshot(this.params);
    }

    applyPulse(kind, updates = null) {
      if (updates) for (const [k, v] of Object.entries(updates)) if (k in this.params) this.params[k] = Number(v);
      let p = { ...this.params };
      this._updateHysteresis(p.B0_T);
      let phys = this.extractPhysics(p), shot = null, anim = null;

      if (kind === "empty" || kind === "reset") {
        this.chargeState = "00";
        this.rhoR = new Float64Array(25); this.rhoI = new Float64Array(25);
        this.params.eps_uEV = 0.0;
        p = { ...this.params };
        this.stageLabel = phys.E_Z_uEV < 5 ? "NO B_z · EMPTY (0,0)" : "EMPTY (0,0)";
        this.tCursor = 0; this.history = { t: [0], ps11: [0], ps02: [0], pt0: [0], ptm: [0], ptp: [0], iset: [this.I_SET_00] };
        this.lastShot = null;
      } else if (kind === "mag_on" || kind === "mag_off") {
        const bStart = p.B0_T, mStart = this.M_mag;
        const bTarget = kind === "mag_on" ? (Math.abs(bStart) < 0.1 ? 0.35 : bStart) : 0.0;
        const mTarget = kind === "mag_on" ? (bTarget >= 0 ? 1.0 : -1.0) : 0.0;
        this.params.B0_T = bTarget; this.M_mag = mTarget; p = { ...this.params };
        const N = 34, s = linspace(0, 1, N);
        const sm = s.map(t => 0.5 * (1 - Math.cos(Math.PI * t)));
        const bArr = sm.map(w => bStart + (bTarget - bStart) * w);
        const mArr = kind === "mag_on"
          ? bArr.map(b => mStart + (mTarget - mStart) * 0.5 * (1 + Math.tanh((Math.abs(b) - 0.17) / 0.035)))
          : sm.map(w => mStart * (1 - w));
        mArr[N - 1] = mTarget;
        const d = this.d;
        const gAvg = 1.998 - 0.015;
        const bzU1 = interp1d(d.dot1_x, d.x_3d, d.bz_unit_1d), bxU1 = interp1d(d.dot1_x, d.x_3d, d.bx_unit_1d);
        const bzU2 = interp1d(d.dot2_x, d.x_3d, d.bz_unit_1d), bxU2 = interp1d(d.dot2_x, d.x_3d, d.bx_unit_1d);
        const ezArr = bArr.map((b, i) => gAvg * MU_B_UEV_T * 0.5 * (Math.hypot(b + mArr[i] * bzU1, mArr[i] * bxU1) + Math.hypot(b + mArr[i] * bzU2, mArr[i] * bxU2)));
        const dbzArr = mArr.map(m => m * (bzU1 - bzU2) * p.dBz_scale * 1e3);
        const fdbzArr = dbzArr.map(db => Math.abs(gAvg * MU_B_UEV_T * db * 1e-3) / H_UEV_GHZ * 1e3);
        const pr = [0, 1, 2, 3, 4].map(i => this.rhoR[i * 5 + i]);
        const csTag = this.chargeState === "00" ? "EMPTY (0,0)" : this.stageLabel.split(" · ").pop();
        this.stageLabel = kind === "mag_on" ? `B_z ON · ${csTag}` : (this.chargeState === "00" ? "NO B_z · EMPTY (0,0)" : "NO B_z · DEGENERATE");
        const lbl = kind === "mag_on" ? `MAGNET RAMP ON: B0 ${bStart.toFixed(2)} → ${bTarget.toFixed(2)} T · T− & T+ split from T0!` : `MAGNET OFF: B0 ${bStart.toFixed(2)} → 0.00 T · T−, T0, T+ degenerate!`;
        const extra = this.chargeState === "00" ? { d1S: Array(N).fill(0), d2S: Array(N).fill(0), iset: Array(N).fill(this.I_SET_00) } : null;
        anim = this._packFrames(N, Array(N).fill(pr[0]), Array(N).fill(pr[4]), Array(N).fill(pr[1]), Array(N).fill(pr[2]), Array(N).fill(pr[3]), Array(N).fill(p.eps_uEV), Array(N).fill(0), lbl, "magnet", null, extra);
        anim.b0_trace = roundArr(bArr, 3); anim.m_trace = roundArr(mArr, 3);
        anim.ez_trace = roundArr(ezArr, 2); anim.dbz_trace = roundArr(dbzArr, 2); anim.fdbz_trace = roundArr(fdbzArr, 2);
      } else if (kind === "init_s") {
        const epsPrev = p.eps_uEV, epsRo = p.eps_read_uEV;
        this.params.eps_uEV = epsRo; p = { ...this.params }; phys = this.extractPhysics(p);
        if (this.chargeState === "00") {
          const ld = this._buildSeqLoad2e(epsRo);
          this.chargeState = "2e"; [this.rhoR, this.rhoI] = dm5(4);
          this.stageLabel = "LOADED |S(0,2)⟩ (2e⁻)";
          const z = Array(ld.ps11.length).fill(0);
          this._appendHist(ld.ps11, ld.ps02, z, z, z, ld.iset);
          anim = this._packFrames(ld.d1.length, ld.ps11, ld.ps02, z, z, z, ld.epsTr, ld.dvBm,
            "Loaded 2e- into |S(0,2)>: (0,0) -> (1,0) -> (0,1) -> (1,1) -> (0,2).",
            "load_2e", null, { dvBres: ld.dvBres, bridge: ld.bridge, d1S: ld.d1, d2S: ld.d2, iset: ld.iset });
        } else {
          const r = this._evolveST(this.rhoR, this.rhoI, 600, 32, epsRo, phys, p, false);
          const ps02Ramp = linspace(r.ps02[0], 1.0, 32);
          [this.rhoR, this.rhoI] = dm5(4);
          this.stageLabel = "INIT |S(0,2)⟩";
          this._appendHist(r.ps11, ps02Ramp, r.pt0, r.ptm, r.ptp);
          anim = this._packFrames(30, r.ps11, ps02Ramp, r.pt0, r.ptm, r.ptp, linspace(epsPrev, epsRo, 30), linspace(0, 1, 30).map(t => 0.04 * Math.sin(Math.PI * t)), `Re-initialized |S(0,2)> at eps = +${epsRo.toFixed(0)} ueV (both electrons in Dot 2).`, "init_s");
        }
      } else if (["sep_s", "dbz_pulse", "rx2_gate", "z_gate", "j_pulse", "st_minus", "psb_readout"].includes(kind) && this.chargeState === "00") {
        const N = 10, z = Array(N).fill(0);
        anim = this._packFrames(N, z, z, z, z, z, Array(N).fill(p.eps_uEV), z,
          "Empty (0,0): load 2 electrons into |S(0,2)> first.",
          "empty_warn", null, { d1S: z, d2S: z, iset: Array(N).fill(this.I_SET_00) });
      } else if (kind === "sep_s") {
        const epsPrev = p.eps_uEV, epsCtrl = p.eps_ctrl_uEV;
        this.params.eps_uEV = epsCtrl; p = { ...this.params }; phys = this.extractPhysics(p);
        const s = linspace(0, 1, 30), epsTr = s.map(t => epsPrev + (epsCtrl - epsPrev) * t);
        const pr = [0, 1, 2, 3, 4].map(i => this.rhoR[i * 5 + i]);
        const wS = pr[0] + pr[4];
        const ps02Tr = epsTr.map(e => wS * this._exch(e, phys.t_c_uEV)[3]);
        const ps11Tr = ps02Tr.map(v => wS - v);
        const [kR, kI] = this._groundSingletDM(epsCtrl, phys.t_c_uEV);
        const rNew = new Float64Array(25);
        for (let i = 0; i < 25; i++) rNew[i] = wS * kR[i];
        rNew[6] = pr[1]; rNew[12] = pr[2]; rNew[18] = pr[3];
        this.rhoR = rNew; this.rhoI = kI;
        this.stageLabel = `SEPARATED |S(1,1)⟩ (ε=${epsCtrl.toFixed(0)} µeV)`;
        this._appendHist(ps11Tr, ps02Tr, Array(30).fill(pr[1]), Array(30).fill(pr[2]), Array(30).fill(pr[3]));
        anim = this._packFrames(30, ps11Tr, ps02Tr, Array(30).fill(pr[1]), Array(30).fill(pr[2]), Array(30).fill(pr[3]), epsTr, s.map(t => 0.14 * Math.sin(Math.PI * t)), `Separated to |S(1,1)>: detuning swept ${epsPrev.toFixed(0)} to ${epsCtrl.toFixed(0)} ueV.`, "sep_s");
      } else if (kind === "init_st_mix") {
        this.chargeState = "2e";
        this.params.eps_uEV = p.eps_ctrl_uEV; p = { ...this.params };
        const rNew = new Float64Array(25); rNew[0] = rNew[6] = rNew[12] = rNew[18] = 0.25;
        this.rhoR = rNew; this.rhoI = new Float64Array(25);
        this.stageLabel = "MIXED (1,1): 25% S · 75% T";
        this._appendHist(Array(12).fill(0.25), Array(12).fill(0), Array(12).fill(0.25), Array(12).fill(0.25), Array(12).fill(0.25));
        anim = this._packFrames(20, Array(20).fill(0.25), Array(20).fill(0), Array(20).fill(0.25), Array(20).fill(0.25), Array(20).fill(0.25), Array(20).fill(p.eps_ctrl_uEV), Array(20).fill(0), "UNPOLARIZED (1,1) MIX: 25% S, 75% T — click PSB Readout to test contrast!", "init_mix");
      } else if (kind === "dbz_pulse" || kind === "rx2_gate") {
        const isRx2 = kind === "rx2_gate";
        const epsCtrl = p.eps_ctrl_uEV, epsPark = phys.eps_park_uEV;
        const tNs = isRx2 ? (phys.pi_dbz_ns > 1 ? Math.max(0.5 * phys.pi_dbz_ns, 1) : Math.max(0.5 * p.t_dbz_ns, 1)) : Math.max(p.t_dbz_ns, 1);
        this.params.eps_uEV = epsPark; p = { ...this.params }; phys = this.extractPhysics(p);
        const r = this._evolveST(this.rhoR, this.rhoI, tNs, 36, epsCtrl, phys, p, true, phys.t_c_xgate_uEV);
        this.rhoR = r.rhoR; this.rhoI = r.rhoI;
        const gateLbl = isRx2 ? "Rx(π/2)" : "X-GATE";
        this.stageLabel = `${gateLbl} (${tNs.toFixed(1)} ns) · J-PARK`;
        this._appendHist(r.ps11, r.ps02, r.pt0, r.ptm, r.ptp);
        const nE = 5, nM = 30, N = nE + nM + nE;
        const epsBox = [...Array(nE).fill(epsPark), ...Array(nM).fill(epsCtrl), ...Array(nE).fill(epsPark)];
        const bmBox = [...Array(nE).fill(0.10), ...Array(nM).fill(-0.16), ...Array(nE).fill(0.10)];
        const sM = linspace(0, 1, nM);
        const pad = arr => [...Array(nE).fill(arr[0]), ...interpArr(sM, arr), ...Array(nE).fill(arr[arr.length - 1])];
        const rotDeg = phys.pi_dbz_ns > 0 ? 180.0 * (tNs / phys.pi_dbz_ns) : 0;
        anim = this._packFrames(N, pad(r.ps11), pad(r.ps02), pad(r.pt0), pad(r.ptm), pad(r.ptp), epsBox, bmBox,
          `${gateLbl} (${tNs.toFixed(1)} ns ≈ ${rotDeg.toFixed(0)}°): J≈${phys.J_ctrl_MHz.toFixed(2)} MHz during rot → parked at J=${phys.J_park_MHz.toFixed(0)} MHz! P(T0)=${r.pt0[35].toFixed(2)}`, "dbz_pulse");
      } else if (kind === "z_gate") {
        const epsCtrl = p.eps_ctrl_uEV, epsZ = -25.0, tcZ = phys.t_c_park_uEV;
        const [, , jZ] = this._exch(epsZ, tcZ);
        const fJz = (jZ / H_UEV_GHZ) * 1e3;
        this.params.eps_uEV = phys.eps_park_uEV; p = { ...this.params }; phys = this.extractPhysics(p);
        const r = this._evolveAdiabaticST(this.rhoR, this.rhoI, epsCtrl, phys.t_c_xgate_uEV, -0.16, epsZ, tcZ, 0.10, 0.65, 0.0, phys, p, 16, 20, true, true);
        this.rhoR = r.rhoR; this.rhoI = r.rhoI;
        this.stageLabel = `Z(π) (${r.tTotalNs.toFixed(2)} ns, J=${fJz.toFixed(0)} MHz)`;
        this._appendHist(r.ps11, r.ps02, r.pt0, r.ptm, r.ptp);
        anim = this._packFrames(r.ps11.length, r.ps11, r.ps02, r.pt0, r.ptm, r.ptp, r.epsA, r.bmA,
          `Z(pi) exchange gate: ${r.tHoldNs.toFixed(2)} ns hold + 0.65 ns adiabatic ramps at eps = ${epsZ.toFixed(0)} ueV (J = ${fJz.toFixed(0)} MHz).`, "j_pulse");
      } else if (kind === "j_pulse") {
        const epsCtrl = p.eps_ctrl_uEV, epsJ = p.eps_j_uEV, tNs = Math.max(p.t_j_ns, 2);
        const tRamp = Math.min(0.65, Math.max(0.30, 0.25 * tNs));
        this.params.eps_uEV = epsJ; p = { ...this.params }; phys = this.extractPhysics(p);
        const r = this._evolveAdiabaticST(this.rhoR, this.rhoI, epsCtrl, phys.t_c_xgate_uEV, -0.16, epsJ, phys.t_c_uEV, 0.0, tRamp, tNs, phys, p, 14, 22, true, false);
        this.rhoR = r.rhoR; this.rhoI = r.rhoI;
        this.stageLabel = `J(ε) PULSE (${tNs.toFixed(0)} ns, J=${phys.J_MHz.toFixed(1)} MHz)`;
        this._appendHist(r.ps11, r.ps02, r.pt0, r.ptm, r.ptp);
        anim = this._packFrames(r.ps11.length, r.ps11, r.ps02, r.pt0, r.ptm, r.ptp, r.epsA, r.bmA,
          `EXCHANGE J(ε) Z-ROT (adiabatic ${tNs.toFixed(0)} ns hold + ${tRamp.toFixed(2)} ns C² ramps @ ε=${epsJ.toFixed(0)} µeV): J=${phys.J_MHz.toFixed(1)} MHz!`, "j_pulse");
      } else if (kind === "st_minus") {
        const epsPrev = p.eps_uEV, epsStm = clamp(phys.eps_stm_uEV, -300, 350);
        this.params.eps_uEV = epsStm; p = { ...this.params }; phys = this.extractPhysics(p);
        const r = this._evolveST(this.rhoR, this.rhoI, 240, 38, epsStm, phys, p, true);
        this.rhoR = r.rhoR; this.rhoI = r.rhoI;
        this.stageLabel = `S–T− CROSSING (P(T−)=${r.ptm[37].toFixed(2)})`;
        this._appendHist(r.ps11, r.ps02, r.pt0, r.ptm, r.ptp);
        anim = this._packFrames(36, r.ps11, r.ps02, r.pt0, r.ptm, r.ptp, linspace(epsPrev, epsStm, 36), linspace(0, 1, 36).map(t => 0.08 * Math.sin(Math.PI * t)), `S-T- crossing (eps = ${epsStm.toFixed(1)} ueV): P(T-) = ${r.ptm[37].toFixed(2)}.`, "st_minus");
      } else if (kind === "psb_readout") {
        const epsPrev = p.eps_uEV, epsRo = p.eps_read_uEV;
        this.params.eps_uEV = epsRo; p = { ...this.params }; phys = this.extractPhysics(p);
        const pr = [0, 1, 2, 3, 4].map(i => this.rhoR[i * 5 + i]);
        shot = this._mcPsbShot(pr, phys, p, 25.0, 0.25); this.lastShot = shot;
        const r = this._evolveST(this.rhoR, this.rhoI, 250, 32, epsRo, phys, p, false);
        this.rhoR = r.rhoR; this.rhoI = r.rhoI;
        const N = 40, tf = linspace(0, 1, N);
        const s11A = shot.p11_t.map((v, i) => Math.max(0, v - shot.pt_t[i]));
        this._appendHist(interpArr(tf, s11A), interpArr(tf, shot.ps02_t), interpArr(tf, shot.pt_t), Array(N).fill(0), Array(N).fill(0));
        this.stageLabel = `PSB RO: ${shot.detected_label} (true ${shot.true_state})`;
        const lbl = shot.detected_triplet ? `PSB blockaded, detected triplet |${shot.true_state}> (I_SET = ${shot.i_mean.toFixed(2)} nA).` : `PSB unblocked, detected singlet |S(0,2)> (true ${shot.true_state}, I_SET = ${shot.i_mean.toFixed(2)} nA).`;
        anim = this._packFrames(N, s11A, shot.ps02_t, shot.pt_t, Array(shot.pt_t.length).fill(0), Array(shot.pt_t.length).fill(0), tf.map(t => epsPrev + (epsRo - epsPrev) * Math.min(1, t / 0.14)), tf.map(t => 0.10 * Math.sin(Math.PI * t)), lbl, "psb_readout", tf);
      } else if (kind === "full") {
        const epsRo = p.eps_read_uEV, epsCtrl = p.eps_ctrl_uEV;
        const tPi = Math.min(phys.pi_dbz_ns > 2 ? phys.pi_dbz_ns : p.t_dbz_ns, 300);
        this.params.eps_uEV = epsRo; this.chargeState = "2e"; p = { ...this.params }; phys = this.extractPhysics(p);
        this.tCursor = 0; this.history = { t: [0], ps11: [0], ps02: [0], pt0: [0], ptm: [0], ptp: [0], iset: [this.I_SET_00] };
        const ld = this._buildSeqLoad2e(epsRo), z0 = Array(ld.ps11.length).fill(0);
        this._appendHist(ld.ps11, ld.ps02, z0, z0, z0, ld.iset);
        const eps1 = linspace(epsRo, epsCtrl, 10);
        const ps02_1 = eps1.map(e => this._exch(e, phys.t_c_uEV)[3]), ps11_1 = ps02_1.map(v => 1 - v);
        this._appendHist(ps11_1, ps02_1, Array(10).fill(0), Array(10).fill(0), Array(10).fill(0));
        const [kR, kI] = this._groundSingletDM(epsCtrl, phys.t_c_xgate_uEV);
        const s2 = this._evolveST(kR, kI, tPi, 18, epsCtrl, phys, p, true, phys.t_c_xgate_uEV);
        this._appendHist(s2.ps11, s2.ps02, s2.pt0, s2.ptm, s2.ptp);
        shot = this._mcPsbShot([0, 1, 2, 3, 4].map(i => s2.rhoR[i * 5 + i]), phys, p, 25.0, 0.25); this.lastShot = shot;
        const r3 = this._evolveST(s2.rhoR, s2.rhoI, 250, 18, epsRo, phys, p, false);
        this.rhoR = r3.rhoR; this.rhoI = r3.rhoI;
        const t3 = linspace(0, 1, 18);
        const ps02_3 = interpArr(t3, shot.ps02_t), pt_3 = interpArr(t3, shot.pt_t);
        const ps11_3 = interpArr(t3, shot.p11_t).map((v, i) => Math.max(0, v - pt_3[i]));
        this._appendHist(ps11_3, ps02_3, pt_3, Array(18).fill(0), Array(18).fill(0));
        this.stageLabel = `FULL S–T0: ${shot.detected_label} (true ${shot.true_state})`;
        const tot = ld.ps11.length + 10 + 18 + 18;
        const d1A = [...ld.d1, ...ps11_1, ...s2.ps11, ...ps11_3];
        const d2A = [...ld.d2, ...ps11_1.map((v, i) => v + 1.85 * ps02_1[i]), ...s2.ps11.map((v, i) => v + 1.85 * s2.ps02[i]), ...ps11_3.map((v, i) => v + 1.85 * ps02_3[i])];
        const isetA = [...ld.iset, ...ps02_1.map(v => this._setCurrent(v, 0, false)), ...s2.ps02.map(v => this._setCurrent(v, 0, false)), ...ps02_3.map(v => this._setCurrent(v, 0, false))];
        anim = this._packFrames(tot,
          [...ld.ps11, ...ps11_1, ...s2.ps11, ...ps11_3], [...ld.ps02, ...ps02_1, ...s2.ps02, ...ps02_3],
          [...z0, ...Array(10).fill(0), ...s2.pt0, ...pt_3], [...z0, ...Array(10).fill(0), ...s2.ptm, ...Array(18).fill(0)],
          [...z0, ...Array(10).fill(0), ...s2.ptp, ...Array(18).fill(0)],
          [...ld.epsTr, ...eps1, ...Array(18).fill(epsCtrl), ...Array(18).fill(epsRo)],
          [...ld.dvBm, ...linspace(0, 1, 10).map(t => 0.12 * Math.sin(Math.PI * t)), ...Array(18).fill(0), ...t3.map(t => 0.08 * Math.sin(Math.PI * t))],
          `FULL S–T0 SEQ: Load 2e⁻→|S(0,2)⟩ → Sep |S(1,1)⟩ → ΔB_z(${tPi.toFixed(0)} ns) → PSB (${shot.detected_label}, true ${shot.true_state})`,
          "full", [...Array(ld.ps11.length + 28).fill(0), ...t3],
          { dvBres: [...ld.dvBres, ...Array(46).fill(0)], bridge: [...ld.bridge, ...Array(46).fill(0)], d1S: d1A, d2S: d2A, iset: isetA }
        );
      }
      if (anim && kind !== "mag_on" && kind !== "mag_off" && phys.E_Z_uEV < 5) {
        anim.label = "B_z is OFF (T-/T0/T+ degenerate). " + anim.label;
      }
      return this._buildSnapshot(p, anim, shot);
    }

    runExpPoint(mode, value, shots = 24, updates = null) {
      if (updates) for (const [k, v] of Object.entries(updates)) if (k in this.params) this.params[k] = Number(v);
      const p = { ...this.params };
      this._updateHysteresis(p.B0_T);
      const phys = this.extractPhysics(p);
      const epsCtrl = p.eps_ctrl_uEV, epsJ = p.eps_j_uEV, tauNs = Math.max(Number(value), 0);
      const [kR, kI] = this._groundSingletDM(epsCtrl, phys.t_c_uEV);
      let postR, postI;
      if (mode === "josc") {
        const tH = phys.pi_dbz_ns > 1 ? Math.max(0.5 * phys.pi_dbz_ns, 2) : 16;
        const s1 = this._evolveST(kR, kI, tH, 10, epsCtrl, phys, p, true, phys.t_c_xgate_uEV);
        const s2 = this._evolveST(s1.rhoR, s1.rhoI, Math.max(tauNs, 0.5), 14, epsJ, phys, p, true);
        const s3 = this._evolveST(s2.rhoR, s2.rhoI, tH, 10, epsCtrl, phys, p, true, phys.t_c_xgate_uEV);
        postR = s3.rhoR; postI = s3.rhoI; this.params.eps_uEV = epsJ; this.stageLabel = `J-RAMSEY τ=${tauNs.toFixed(0)}ns`;
        this._appendHist(s2.ps11, s2.ps02, s2.pt0, s2.ptm, s2.ptp);
      } else {
        const s1 = this._evolveST(kR, kI, Math.max(tauNs, 0.5), 16, epsCtrl, phys, p, true, phys.t_c_xgate_uEV);
        postR = s1.rhoR; postI = s1.rhoI; this.params.eps_uEV = phys.eps_park_uEV; this.stageLabel = `ΔB_z OSC τ=${tauNs.toFixed(0)}ns`;
        this._appendHist(s1.ps11, s1.ps02, s1.pt0, s1.ptm, s1.ptp);
      }
      const post = [0, 1, 2, 3, 4].map(i => postR[i * 5 + i]);
      const pT = post[1] + post[2] + post[3], pS = post[0] + post[4];
      let hits = 0, lastShot = null;
      for (let i = 0; i < shots; i++) { const sh = this._mcPsbShot(post, phys, p, 25.0, 0.25); lastShot = sh; if (sh.detected_triplet) hits++; }
      this.chargeState = "2e";
      this.rhoR = postR; this.rhoI = postI; this.lastShot = lastShot;
      return {
        mode, x_val: roundVal(tauNs, 2), p_t_meas: roundVal(hits / Math.max(shots, 1), 4),
        p_t_ideal: roundVal(pT, 4), p_s_ideal: roundVal(pS, 4), hits, shots, stage: this.stageLabel,
        state_probs: { ps11: roundVal(post[0], 4), ps02: roundVal(post[4], 4), ps: roundVal(pS, 4), pt0: roundVal(post[1], 4), ptm: roundVal(post[2], 4), ptp: roundVal(post[3], 4), pt: roundVal(pT, 4) },
        physics: { f_dbz_MHz: roundVal(phys.f_dbz_MHz, 2), pi_dbz_ns: roundVal(phys.pi_dbz_ns, 1), J_j_MHz: roundVal(phys.J_j_MHz, 2), pi_j_ns: roundVal(phys.pi_j_ns, 1), E_Z_uEV: roundVal(phys.E_Z_uEV, 2) },
        levels: this._energyDiagram(phys), shot: lastShot,
        history: Object.fromEntries(Object.entries(this.history).map(([k, v]) => [k, roundArr(v, 4)])),
      };
    }
  }

  root.SpinQubitEngine = SpinQubitEngine;
  root.ST0QubitEngine = ST0QubitEngine;
})(typeof window !== "undefined" ? window : globalThis);
