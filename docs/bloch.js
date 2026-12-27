/*
 * Zero-dependency HiDPI 3D Live Bloch Sphere Renderer (HTML5 Canvas)
 * Always-visible, 60 FPS, interactive drag-to-orbit, double-click to reset view.
 * Zero extra WebGL contexts (never competes with Plotly plot3d).
 */
(function (root) {
  "use strict";

  class LiveBlochSphere {
    constructor(canvas, opts = {}) {
      this.canvas = typeof canvas === "string" ? document.getElementById(canvas) : canvas;
      if (!this.canvas) return;
      this.ctx = this.canvas.getContext("2d");
      this.labels = {
        zp: opts.zp || "|↓⟩",
        zm: opts.zm || "|↑⟩",
        xp: opts.xp || "|+⟩",
        xm: opts.xm || "|−⟩",
        yp: opts.yp || "+i",
        ym: opts.ym || "−i",
      };
      this.title = opts.title || "";
      this.readoutEl = opts.readoutEl
        ? (typeof opts.readoutEl === "string" ? document.getElementById(opts.readoutEl) : opts.readoutEl)
        : null;
      this.defaultAz = opts.az !== undefined ? opts.az : 0.62;
      this.defaultEl = opts.el !== undefined ? opts.el : 0.34;
      this.az = this.defaultAz;
      this.el = this.defaultEl;
      this.vec = [0, 0, 0];
      this.trail = [];
      this.maxTrail = opts.maxTrail || 56;
      this.emptyTag = "";
      this._bindInteractions();
      this.render();
    }

    _bindInteractions() {
      let dragging = false, sx = 0, sy = 0, startAz = 0, startEl = 0;
      this.canvas.style.cursor = "grab";
      this.canvas.addEventListener("pointerdown", (e) => {
        dragging = true;
        sx = e.clientX; sy = e.clientY;
        startAz = this.az; startEl = this.el;
        this.canvas.style.cursor = "grabbing";
        this.canvas.setPointerCapture?.(e.pointerId);
      });
      window.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        this.az = startAz + (e.clientX - sx) * 0.012;
        this.el = Math.max(-1.25, Math.min(1.25, startEl + (e.clientY - sy) * 0.012));
        this.render();
      });
      window.addEventListener("pointerup", () => {
        if (!dragging) return;
        dragging = false;
        this.canvas.style.cursor = "grab";
      });
      this.canvas.addEventListener("dblclick", () => {
        this.az = this.defaultAz;
        this.el = this.defaultEl;
        this.render();
      });
    }

    resetTrail() {
      this.trail = [];
    }

    setState(rx, ry, rz, opts = {}) {
      const x = Number.isFinite(rx) ? rx : 0;
      const y = Number.isFinite(ry) ? ry : 0;
      const z = Number.isFinite(rz) ? rz : 0;
      // Clamp tiny numerical drift slightly past unit sphere
      const r = Math.hypot(x, y, z);
      const scale = r > 1.001 ? 1.0 / r : 1.0;
      this.vec = [x * scale, y * scale, z * scale];
      this.emptyTag = opts.tag || "";
      if (opts.clearTrail) this.trail = [];
      if (opts.pushTrail !== false) {
        const prev = this.trail[this.trail.length - 1];
        if (!prev || Math.hypot(prev[0] - this.vec[0], prev[1] - this.vec[1], prev[2] - this.vec[2]) > 0.015) {
          this.trail.push([this.vec[0], this.vec[1], this.vec[2]]);
          if (this.trail.length > this.maxTrail) this.trail.shift();
        }
      }
      this.render();
      if (this.readoutEl) {
        const mag = Math.min(1.0, Math.hypot(this.vec[0], this.vec[1], this.vec[2]));
        const tag = this.emptyTag ? ` · ${this.emptyTag}` : (mag < 0.08 ? " · mixed/0" : "");
        this.readoutEl.textContent =
          `(${this.vec[0] >= 0 ? "+" : ""}${this.vec[0].toFixed(2)}, ` +
          `${this.vec[1] >= 0 ? "+" : ""}${this.vec[1].toFixed(2)}, ` +
          `${this.vec[2] >= 0 ? "+" : ""}${this.vec[2].toFixed(2)})  |r|=${mag.toFixed(2)}${tag}`;
      }
    }

    _project(x, y, z, cx, cy, R) {
      // Standard Bloch convention: X forward-left, Y forward-right, Z up
      const ca = Math.cos(this.az), sa = Math.sin(this.az);
      const ce = Math.cos(this.el), se = Math.sin(this.el);
      const rx = -x * sa + y * ca;
      const ry = x * ca + y * sa;
      const py = ry * ce - z * se;     // depth (+ toward viewer)
      const pz = ry * se + z * ce;     // vertical (+ up)
      const persp = 3.6 / (3.6 - py * 0.48);
      return { sx: cx + rx * R * persp, sy: cy - pz * R * persp, depth: py };
    }

    _drawRing(fnPt, cx, cy, R, frontStyle, backStyle, width = 1.0, n = 72) {
      const ctx = this.ctx;
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const a = (i / n) * Math.PI * 2;
        const [x, y, z] = fnPt(a);
        pts.push(this._project(x, y, z, cx, cy, R));
      }
      ctx.lineWidth = width;
      for (let i = 0; i < n; i++) {
        const p0 = pts[i], p1 = pts[i + 1];
        const isFront = (p0.depth + p1.depth) >= 0;
        ctx.beginPath();
        ctx.strokeStyle = isFront ? frontStyle : backStyle;
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.stroke();
      }
    }

    render() {
      if (!this.canvas || !this.ctx) return;
      const rect = this.canvas.getBoundingClientRect();
      const w = Math.max(96, Math.round(rect.width || this.canvas.width || 180));
      const h = Math.max(96, Math.round(rect.height || this.canvas.height || 180));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
        this.canvas.width = w * dpr;
        this.canvas.height = h * dpr;
      }
      const ctx = this.ctx;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.52;
      const R = Math.min(w, h) * 0.36;

      // Translucent sphere body with subtle studio lighting
      const grad = ctx.createRadialGradient(cx - R * 0.32, cy - R * 0.36, R * 0.08, cx, cy, R * 1.06);
      grad.addColorStop(0, "rgba(56, 189, 248, 0.16)");
      grad.addColorStop(0.55, "rgba(15, 23, 42, 0.28)");
      grad.addColorStop(1, "rgba(7, 13, 25, 0.52)");
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.42)";
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Equator (XY) and meridians (XZ, YZ)
      this._drawRing(a => [Math.cos(a), Math.sin(a), 0], cx, cy, R, "rgba(56,189,248,0.48)", "rgba(56,189,248,0.16)", 1.0);
      this._drawRing(a => [Math.cos(a), 0, Math.sin(a)], cx, cy, R, "rgba(148,163,184,0.22)", "rgba(148,163,184,0.09)", 0.8);
      this._drawRing(a => [0, Math.cos(a), Math.sin(a)], cx, cy, R, "rgba(148,163,184,0.22)", "rgba(148,163,184,0.09)", 0.8);

      // X, Y, Z axes
      const axes = [
        { a: [-1.06, 0, 0], b: [1.06, 0, 0], col: "rgba(148,163,184,0.42)" },
        { a: [0, -1.06, 0], b: [0, 1.06, 0], col: "rgba(148,163,184,0.42)" },
        { a: [0, 0, -1.06], b: [0, 0, 1.06], col: "rgba(226,232,240,0.52)" },
      ];
      ctx.setLineDash([2.5, 2.5]);
      ctx.lineWidth = 0.85;
      for (const ax of axes) {
        const p0 = this._project(ax.a[0], ax.a[1], ax.a[2], cx, cy, R);
        const p1 = this._project(ax.b[0], ax.b[1], ax.b[2], cx, cy, R);
        ctx.beginPath();
        ctx.strokeStyle = ax.col;
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Pole labels
      const lbls = [
        { p: [0, 0, 1.24], t: this.labels.zp, c: "#38bdf8" },
        { p: [0, 0, -1.24], t: this.labels.zm, c: "#d946ef" },
        { p: [1.22, 0, 0], t: this.labels.xp, c: "#94a3b8" },
        { p: [-1.22, 0, 0], t: this.labels.xm, c: "#64748b" },
        { p: [0, 1.22, 0], t: this.labels.yp, c: "#94a3b8" },
        { p: [0, -1.22, 0], t: this.labels.ym, c: "#64748b" },
      ];
      const fs = Math.max(8, Math.min(10.5, R * 0.165));
      ctx.font = `700 ${fs.toFixed(1)}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const lb of lbls) {
        const pt = this._project(lb.p[0], lb.p[1], lb.p[2], cx, cy, R);
        ctx.fillStyle = lb.c;
        ctx.fillText(lb.t, pt.sx, pt.sy);
      }

      // Optional compact title at top-left
      if (this.title) {
        ctx.font = "800 9px Inter, system-ui, sans-serif";
        ctx.textAlign = "left";
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(this.title, 5, 9);
      }

      // Trajectory trail
      if (this.trail.length > 1) {
        for (let i = 1; i < this.trail.length; i++) {
          const p0 = this._project(this.trail[i - 1][0], this.trail[i - 1][1], this.trail[i - 1][2], cx, cy, R);
          const p1 = this._project(this.trail[i][0], this.trail[i][1], this.trail[i][2], cx, cy, R);
          const alpha = 0.12 + 0.65 * (i / this.trail.length);
          ctx.beginPath();
          ctx.strokeStyle = `rgba(250, 204, 21, ${alpha.toFixed(2)})`;
          ctx.lineWidth = 1.6;
          ctx.moveTo(p0.sx, p0.sy);
          ctx.lineTo(p1.sx, p1.sy);
          ctx.stroke();
        }
      }

      // State vector arrow
      const [vx, vy, vz] = this.vec;
      const mag = Math.hypot(vx, vy, vz);
      const o = this._project(0, 0, 0, cx, cy, R);
      const tip = this._project(vx, vy, vz, cx, cy, R);

      // Color smoothly blends cyan (+Z) -> emerald (equator) -> violet (-Z), amber when mixed inside
      let vecCol = "#38bdf8";
      if (mag < 0.20) vecCol = "#94a3b8";
      else if (vz < -0.25) vecCol = "#e879f9";
      else if (Math.abs(vz) <= 0.25) vecCol = "#34d399";
      if (mag >= 0.20 && mag < 0.72) vecCol = "#fbbf24";

      // Drop-shadow projection onto XY equator for instant 3D intuition
      if (mag > 0.08) {
        const eq = this._project(vx, vy, 0, cx, cy, R);
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.strokeStyle = "rgba(250, 204, 21, 0.28)";
        ctx.lineWidth = 0.9;
        ctx.moveTo(o.sx, o.sy);
        ctx.lineTo(eq.sx, eq.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Origin dot
      ctx.beginPath();
      ctx.arc(o.sx, o.sy, 2.2, 0, Math.PI * 2);
      ctx.fillStyle = "#e2e8f0";
      ctx.fill();

      if (mag > 0.03) {
        ctx.beginPath();
        ctx.strokeStyle = vecCol;
        ctx.lineWidth = 2.6;
        ctx.moveTo(o.sx, o.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.stroke();

        // Arrowhead
        const ang = Math.atan2(tip.sy - o.sy, tip.sx - o.sx);
        const ah = Math.min(8.5, Math.max(5, Math.hypot(tip.sx - o.sx, tip.sy - o.sy) * 0.35));
        ctx.beginPath();
        ctx.fillStyle = vecCol;
        ctx.moveTo(tip.sx, tip.sy);
        ctx.lineTo(tip.sx - ah * Math.cos(ang - 0.42), tip.sy - ah * Math.sin(ang - 0.42));
        ctx.lineTo(tip.sx - ah * Math.cos(ang + 0.42), tip.sy - ah * Math.sin(ang + 0.42));
        ctx.closePath();
        ctx.fill();

        // Glowing tip dot
        ctx.beginPath();
        ctx.arc(tip.sx, tip.sy, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.shadowColor = vecCol;
        ctx.shadowBlur = 10;
        ctx.fill();
        ctx.shadowBlur = 0;
      } else {
        // Empty / maximally mixed/entangled center glow
        ctx.beginPath();
        ctx.arc(o.sx, o.sy, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(251, 191, 36, 0.72)";
        ctx.fill();
      }
    }
  }

  root.LiveBlochSphere = LiveBlochSphere;
})(typeof window !== "undefined" ? window : globalThis);
