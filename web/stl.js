/* ==========================================================================
   Nodus STL viewer — dependency-free binary/ASCII STL parser + canvas renderer.
   Painter's algorithm, flat shading, drag to orbit, wheel/pinch to zoom.
   Only redraws on interaction (no idle animation loop) so it stays cheap on
   low-memory machines.
   ========================================================================== */
(function (global) {
  "use strict";

  const MAX_VIEW_FACES = 14000;
  const SHADE_STEPS = 32;
  const SHADES = (function () {
    const out = [];
    for (let i = 0; i < SHADE_STEPS; i++) {
      const s = i / (SHADE_STEPS - 1);
      const r = Math.round(52 + 176 * s + 18 * Math.pow(s, 3));
      const g = Math.round(66 + 168 * s + 12 * Math.pow(s, 3));
      const b = Math.round(72 + 156 * s);
      out.push(`rgb(${r},${g},${b})`);
    }
    return out;
  })();

  function parseSTL(buffer) {
    if (!(buffer instanceof ArrayBuffer)) {
      throw new Error("STL 数据格式不正确");
    }
    if (!buffer.byteLength) throw new Error("STL 文件为空");

    let positions = null;
    let ascii = false;
    let count = 0;

    if (buffer.byteLength >= 84) {
      const dv = new DataView(buffer);
      const n = dv.getUint32(80, true);
      if (n > 0 && 84 + n * 50 === buffer.byteLength && n < 50000000) {
        count = n;
        positions = new Float32Array(n * 9);
        let src = 84;
        let dst = 0;
        for (let i = 0; i < n; i++) {
          src += 12; // facet normal
          for (let v = 0; v < 3; v++) {
            positions[dst++] = dv.getFloat32(src, true);
            positions[dst++] = dv.getFloat32(src + 4, true);
            positions[dst++] = dv.getFloat32(src + 8, true);
            src += 12;
          }
          src += 2; // attribute byte count
        }
      }
    }

    if (!positions) {
      const text = new TextDecoder("utf-8", { fatal: false }).decode(buffer);
      if (!/facet|vertex/i.test(text)) {
        throw new Error("无法识别的 STL（既不是二进制也不是 ASCII）");
      }
      ascii = true;
      const verts = [];
      const re = /vertex\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)/g;
      let m;
      while ((m = re.exec(text)) !== null) {
        verts.push(+m[1], +m[2], +m[3]);
        if (verts.length > 60_000_000) throw new Error("STL 过大");
      }
      if (!verts.length || verts.length % 9 !== 0) {
        throw new Error("ASCII STL 顶点数量不完整");
      }
      positions = new Float32Array(verts);
      count = verts.length / 9;
    }

    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < positions.length; i += 3) {
      const x = positions[i], y = positions[i + 1], z = positions[i + 2];
      if (x < min[0]) min[0] = x;
      if (y < min[1]) min[1] = y;
      if (z < min[2]) min[2] = z;
      if (x > max[0]) max[0] = x;
      if (y > max[1]) max[1] = y;
      if (z > max[2]) max[2] = z;
    }
    if (!isFinite(min[0])) throw new Error("STL 没有有效顶点");
    const size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    const center = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
    const radius = Math.max(1e-6, Math.hypot(size[0], size[1], size[2]) / 2);

    return {
      positions,
      triangles: count,
      ascii,
      min,
      max,
      size,
      center,
      radius,
    };
  }

  class Viewer {
    constructor(container) {
      this.container = container;
      this.canvas = document.createElement("canvas");
      this.canvas.setAttribute("aria-label", "STL 三维预览，可拖动旋转、滚轮缩放");
      this.canvas.style.touchAction = "none";
      container.appendChild(this.canvas);
      this.hud = document.createElement("div");
      this.hud.className = "stl-hud";
      this.hud.textContent = "等待 STL …";
      container.appendChild(this.hud);
      this.hint = document.createElement("div");
      this.hint.className = "stl-hint";
      this.hint.textContent = "拖动旋转 · 滚轮缩放 · 双击复位";
      container.appendChild(this.hint);

      this.ctx = this.canvas.getContext("2d");
      this.mesh = null;
      this.faces = null; // sampled face ids
      this.rotX = -0.48;
      this.rotY = 0.62;
      this.zoom = 1;
      this.dragging = false;
      this.pointers = new Map();
      this.lastX = 0;
      this.lastY = 0;
      this.pinchDist = 0;
      this.destroyed = false;
      this._raf = 0;

      this._onPointerDown = this.onPointerDown.bind(this);
      this._onPointerMove = this.onPointerMove.bind(this);
      this._onPointerUp = this.onPointerUp.bind(this);
      this._onWheel = this.onWheel.bind(this);
      this._onDblClick = this.resetView.bind(this);
      this._onResize = () => this.resize();

      this.canvas.addEventListener("pointerdown", this._onPointerDown);
      this.canvas.addEventListener("pointermove", this._onPointerMove);
      this.canvas.addEventListener("pointerup", this._onPointerUp);
      this.canvas.addEventListener("pointercancel", this._onPointerUp);
      this.canvas.addEventListener("pointerleave", this._onPointerUp);
      this.canvas.addEventListener("wheel", this._onWheel, { passive: false });
      this.canvas.addEventListener("dblclick", this._onDblClick);

      if (typeof ResizeObserver !== "undefined") {
        this._observer = new ResizeObserver(this._onResize);
        this._observer.observe(container);
      } else {
        global.addEventListener("resize", this._onResize);
      }
      this.resize();
    }

    async load(url) {
      this.hud.textContent = "读取 STL …";
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) {
        const text = await res.text().catch(() => "");
        throw new Error(`STL 读取失败（HTTP ${res.status}）${text ? "：" + text.slice(0, 120) : ""}`);
      }
      const buffer = await res.arrayBuffer();
      if (this.destroyed) return;
      this.setMesh(parseSTL(buffer));
    }

    setMesh(mesh) {
      this.mesh = mesh;
      const total = mesh.triangles;
      const limit = Math.min(total, MAX_VIEW_FACES);
      const stride = Math.max(1, Math.floor(total / limit));
      const ids = new Uint32Array(Math.ceil(total / stride));
      let k = 0;
      for (let i = 0; i < total; i += stride) ids[k++] = i;
      this.faces = ids.subarray(0, k);
      this.zoom = 1;
      this.rotX = -0.48;
      this.rotY = 0.62;
      const s = mesh.size;
      this.hud.textContent =
        `△ ${k.toLocaleString()}${stride > 1 ? " / " + total.toLocaleString() : ""} · ` +
        `${s[0].toFixed(1)} × ${s[1].toFixed(1)} × ${s[2].toFixed(1)}`;
      this.draw();
    }

    resetView() {
      this.rotX = -0.48;
      this.rotY = 0.62;
      this.zoom = 1;
      this.draw();
    }

    resize() {
      const rect = this.container.getBoundingClientRect();
      const dpr = Math.min(2, global.devicePixelRatio || 1);
      const w = Math.max(1, Math.round(rect.width));
      const h = Math.max(1, Math.round(rect.height));
      if (this.canvas.width !== Math.round(w * dpr) ||
          this.canvas.height !== Math.round(h * dpr)) {
        this.canvas.width = Math.round(w * dpr);
        this.canvas.height = Math.round(h * dpr);
      }
      this.canvas.style.width = w + "px";
      this.canvas.style.height = h + "px";
      this.w = w;
      this.h = h;
      this.dpr = dpr;
      this.draw();
    }

    schedule() {
      if (this._raf || this.destroyed) return;
      this._raf = requestAnimationFrame(() => {
        this._raf = 0;
        this.draw();
      });
    }

    draw() {
      if (!this.ctx || !this.w || !this.h) return;
      const { ctx, w, h, dpr } = this;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const mesh = this.mesh;
      if (!mesh || !this.faces || !this.faces.length) return;

      const pos = mesh.positions;
      const n = this.faces.length;
      if (!this._sx || this._sx.length !== n * 6) {
        this._sx = new Float32Array(n * 6);
        this._sy = new Float32Array(n * 6);
        this._depth = new Float32Array(n);
        this._order = new Uint32Array(n);
        this._tmp = new Float32Array(n * 9);
      }
      const sx = this._sx, sy = this._sy, depth = this._depth, order = this._order;
      const tmp = this._tmp;

      const cosX = Math.cos(this.rotX), sinX = Math.sin(this.rotX);
      const cosY = Math.cos(this.rotY), sinY = Math.sin(this.rotY);
      const cx = w / 2, cy = h / 2;
      const d = mesh.radius * 3.6;
      const base = Math.min(w, h) * 0.43 * this.zoom / mesh.radius;
      const c0 = mesh.center[0], c1 = mesh.center[1], c2 = mesh.center[2];

      const light = [-0.38, 0.62, 0.69];
      const ll = Math.hypot(light[0], light[1], light[2]);
      const lx = light[0] / ll, ly = light[1] / ll, lz = light[2] / ll;

      for (let f = 0; f < n; f++) {
        const face = this.faces[f];
        const o = face * 9;
        let zsum = 0;
        for (let v = 0; v < 3; v++) {
          const px = pos[o + v * 3] - c0;
          const py = pos[o + v * 3 + 1] - c1;
          const pz = pos[o + v * 3 + 2] - c2;
          const x1 = px * cosY + pz * sinY;
          const z1 = -px * sinY + pz * cosY;
          const y1 = py * cosX - z1 * sinX;
          const z2 = py * sinX + z1 * cosX;
          const persp = d / Math.max(d * 0.35, d - z2);
          const tx = x1 * base * persp;
          const ty = y1 * base * persp;
          tmp[f * 9 + v * 3] = x1;
          tmp[f * 9 + v * 3 + 1] = y1;
          tmp[f * 9 + v * 3 + 2] = z2;
          sx[f * 6 + v * 2] = cx + tx;
          sy[f * 6 + v * 2 + 1] = cy - ty;
          zsum += z2;
        }
        depth[f] = zsum / 3;
        order[f] = f;
      }

      const sorted = Array.prototype.slice.call(order);
      sorted.sort((a, b) => depth[a] - depth[b]);

      ctx.lineJoin = "round";
      ctx.lineWidth = 0.6;
      for (let i = 0; i < n; i++) {
        const f = sorted[i];
        const o = f * 9;
        const ax = tmp[o + 3] - tmp[o], ay = tmp[o + 4] - tmp[o + 1], az = tmp[o + 5] - tmp[o + 2];
        const bx = tmp[o + 6] - tmp[o], by = tmp[o + 7] - tmp[o + 1], bz = tmp[o + 8] - tmp[o + 2];
        let nx = ay * bz - az * by;
        let ny = az * bx - ax * bz;
        let nz = ax * by - ay * bx;
        const len = Math.hypot(nx, ny, nz) || 1;
        nx /= len; ny /= len; nz /= len;
        const dot = Math.abs(nx * lx + ny * ly + nz * lz);
        const shade = 0.14 + 0.86 * Math.pow(dot, 0.82);
        const idx = Math.min(SHADE_STEPS - 1, Math.max(0, (shade * (SHADE_STEPS - 1)) | 0));
        const color = SHADES[idx];
        const b6 = f * 6;
        ctx.beginPath();
        ctx.moveTo(sx[b6], sy[b6 + 1]);
        ctx.lineTo(sx[b6 + 2], sy[b6 + 3]);
        ctx.lineTo(sx[b6 + 4], sy[b6 + 5]);
        ctx.closePath();
        ctx.fillStyle = color;
        ctx.fill();
        if (this.zoom > 2.2) {
          ctx.strokeStyle = "rgba(8,12,14,.45)";
          ctx.stroke();
        }
      }
    }

    onPointerDown(ev) {
      this.canvas.setPointerCapture && this.canvas.setPointerCapture(ev.pointerId);
      this.pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (this.pointers.size === 1) {
        this.dragging = true;
        this.lastX = ev.clientX;
        this.lastY = ev.clientY;
      } else if (this.pointers.size === 2) {
        const pts = Array.from(this.pointers.values());
        this.pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) || 1;
      }
    }

    onPointerMove(ev) {
      if (!this.pointers.has(ev.pointerId)) return;
      this.pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (this.pointers.size >= 2) {
        const pts = Array.from(this.pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) || 1;
        if (this.pinchDist) {
          this.zoom = Math.min(8, Math.max(0.25, this.zoom * (dist / this.pinchDist)));
        }
        this.pinchDist = dist;
        this.schedule();
        return;
      }
      if (!this.dragging) return;
      const dx = ev.clientX - this.lastX;
      const dy = ev.clientY - this.lastY;
      this.lastX = ev.clientX;
      this.lastY = ev.clientY;
      this.rotY += dx * 0.008;
      this.rotX = Math.max(-1.52, Math.min(1.52, this.rotX + dy * 0.008));
      this.schedule();
    }

    onPointerUp(ev) {
      this.pointers.delete(ev.pointerId);
      if (!this.pointers.size) {
        this.dragging = false;
        this.pinchDist = 0;
      }
    }

    onWheel(ev) {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
      this.zoom = Math.min(8, Math.max(0.25, this.zoom * factor));
      this.schedule();
    }

    destroy() {
      this.destroyed = true;
      if (this._raf) cancelAnimationFrame(this._raf);
      if (this._observer) this._observer.disconnect();
      else global.removeEventListener("resize", this._onResize);
      this.canvas.removeEventListener("pointerdown", this._onPointerDown);
      this.canvas.removeEventListener("pointermove", this._onPointerMove);
      this.canvas.removeEventListener("pointerup", this._onPointerUp);
      this.canvas.removeEventListener("pointercancel", this._onPointerUp);
      this.canvas.removeEventListener("pointerleave", this._onPointerUp);
      this.canvas.removeEventListener("wheel", this._onWheel);
      this.canvas.removeEventListener("dblclick", this._onDblClick);
      this.container.replaceChildren();
    }
  }

  function mount(container) {
    return new Viewer(container);
  }

  global.NodusSTL = { parse: parseSTL, mount, MAX_VIEW_FACES };
})(window);
