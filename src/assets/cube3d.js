/**
 * Magi 3D Rubik's Cube Renderer & Move Animator (Pure Canvas 2D + Exact 3D Projection)
 *
 * Matches `src/cube/moves.py` sticker indices (0..53) and all 12 QTM moves (0..11)
 * 1-to-1 using exact 3D Rodrigues rotation around each face's outward normal.
 */

(function (global) {
  const FACE_NORMALS = [
    [0, 1, 0],   // 0: U
    [1, 0, 0],   // 1: R
    [0, 0, 1],   // 2: F
    [0, -1, 0],  // 3: D
    [-1, 0, 0],  // 4: L
    [0, 0, -1],  // 5: B
  ];

  // Crisp matte Rubik's colors (tuned for dark obsidian UI)
  const STICKER_PALETTE = [
    [241, 245, 249], // 0: U - White
    [239, 68, 68],   // 1: R - Red
    [34, 197, 94],   // 2: F - Green
    [250, 204, 21],  // 3: D - Yellow
    [249, 115, 22],  // 4: L - Orange
    [59, 130, 246],  // 5: B - Blue
  ];

  function faceUVto3D(faceIdx, u, v, d = 1.5) {
    switch (faceIdx) {
      case 0: return [u, d, v];    // U
      case 1: return [d, -v, -u];  // R
      case 2: return [u, -v, d];   // F
      case 3: return [u, -d, -v];  // D
      case 4: return [-d, -v, u];  // L
      default: return [-u, -v, -d]; // B
    }
  }

  function rotAroundAxis(vec, axis, angle) {
    const [vx, vy, vz] = vec;
    const [kx, ky, kz] = axis;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const dot = kx * vx + ky * vy + kz * vz;
    const cx = ky * vz - kz * vy;
    const cy = kz * vx - kx * vz;
    const cz = kx * vy - ky * vx;
    return [
      vx * c + cx * s + kx * dot * (1 - c),
      vy * c + cy * s + ky * dot * (1 - c),
      vz * c + cz * s + kz * dot * (1 - c),
    ];
  }

  // Precompute all 54 stickers (both dark cubie backing quad + colored sticker quad)
  const STICKERS = [];
  for (let f = 0; f < 6; f++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const idx = f * 9 + r * 3 + c;
        const u = c - 1;
        const v = r - 1;
        const sOuter = 0.495;
        const sInner = 0.425;
        STICKERS.push({
          idx,
          face: f,
          center: faceUVto3D(f, u, v, 1.5),
          normal: FACE_NORMALS[f],
          outer: [
            faceUVto3D(f, u - sOuter, v - sOuter, 1.49),
            faceUVto3D(f, u + sOuter, v - sOuter, 1.49),
            faceUVto3D(f, u + sOuter, v + sOuter, 1.49),
            faceUVto3D(f, u - sOuter, v + sOuter, 1.49),
          ],
          inner: [
            faceUVto3D(f, u - sInner, v - sInner, 1.505),
            faceUVto3D(f, u + sInner, v - sInner, 1.505),
            faceUVto3D(f, u + sInner, v + sInner, 1.505),
            faceUVto3D(f, u - sInner, v + sInner, 1.505),
          ],
        });
      }
    }
  }

  // Derive exact 12 QTM move permutations & layer masks from 3D geometry
  // Move order matches src/cube/moves.py: 0:U, 1:U', 2:R, 3:R', 4:F, 5:F', 6:D, 7:D', 8:L, 9:L', 10:B, 11:B'
  const MOVE_DATA = [];
  for (let m = 0; m < 12; m++) {
    const faceIdx = Math.floor(m / 2);
    const isCCW = (m % 2) === 1;
    const axis = FACE_NORMALS[faceIdx];
    const targetAngle = isCCW ? Math.PI / 2 : -Math.PI / 2;

    const layerSet = new Set();
    const perm = Array.from({ length: 54 }, (_, i) => i);

    for (const st of STICKERS) {
      const dot = st.center[0] * axis[0] + st.center[1] * axis[1] + st.center[2] * axis[2];
      if (dot <= 0.5) continue;
      layerSet.add(st.idx);
      const rc = rotAroundAxis(st.center, axis, targetAngle);
      let best = -1, bestD = 1e9;
      for (const cand of STICKERS) {
        const dx = cand.center[0] - rc[0];
        const dy = cand.center[1] - rc[1];
        const dz = cand.center[2] - rc[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD) { bestD = d2; best = cand.idx; }
      }
      // perm[dest] = src so newState[i] = oldState[perm[i]]
      perm[best] = st.idx;
    }

    MOVE_DATA.push({ faceIdx, axis, targetAngle, layerSet, perm });
  }

  function applyPerm(colors, perm) {
    const out = new Array(54);
    for (let i = 0; i < 54; i++) out[i] = colors[perm[i]];
    return out;
  }

  function solvedColors() {
    const arr = new Array(54);
    for (let i = 0; i < 54; i++) arr[i] = Math.floor(i / 9);
    return arr;
  }

  class Cube3D {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.width = opts.width || 240;
      this.height = opts.height || 200;
      this.scaleFactor = opts.scale || 245;
      this.speedMs = opts.speedMs || 340;
      this.autoLoop = opts.autoLoop ?? true;
      this.idleOrbit = opts.idleOrbit ?? true;
      this.onStepChange = opts.onStepChange || null;

      this.yaw = opts.yaw ?? -0.56;
      this.pitch = opts.pitch ?? 0.46;

      this.initialColors = solvedColors();
      this.colors = solvedColors();
      this.moves = [];
      this.moveNames = [];
      this.predDistances = [];
      this.stepIndex = 0;
      this.playing = false;
      this.anim = null;
      this.manualQueue = [];
      this.pauseUntil = 0;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;

      this._setupHiDPI();
      this._bindPointer();
      this.draw(0);
    }

    _setupHiDPI() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(this.width * dpr);
      this.canvas.height = Math.round(this.height * dpr);
      this.canvas.style.width = `${this.width}px`;
      this.canvas.style.height = `${this.height}px`;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    _bindPointer() {
      this.canvas.addEventListener("pointerdown", (e) => {
        this.dragging = true;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.canvas.setPointerCapture(e.pointerId);
      });
      this.canvas.addEventListener("pointermove", (e) => {
        if (!this.dragging) return;
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.yaw += dx * 0.011;
        this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch + dy * 0.011));
      });
      this.canvas.addEventListener("pointerup", () => { this.dragging = false; });
      this.canvas.addEventListener("pointercancel", () => { this.dragging = false; });
    }

    loadTrace(trace, autoPlay = true) {
      this.manualQueue = [];
      this.initialColors = (trace.initial_colors || solvedColors()).slice();
      this.colors = this.initialColors.slice();
      this.moves = (trace.moves || []).slice();
      this.moveNames = (trace.move_names || []).slice();
      this.predDistances = (trace.pred_distances || []).slice();
      this.stepIndex = 0;
      this.anim = null;
      this.playing = autoPlay && this.moves.length > 0;
      this.pauseUntil = performance.now() + 450;
      this._emitStep();
    }

    setStaticColors(colors) {
      this.manualQueue = [];
      this.moves = [];
      this.moveNames = [];
      this.predDistances = [];
      this.stepIndex = 0;
      this.anim = null;
      this.playing = false;
      this.initialColors = (colors || solvedColors()).slice();
      this.colors = this.initialColors.slice();
      this._emitStep();
    }

    queueManualMove(moveId, durationMs = 170) {
      // Stop any trace playback and enqueue a smooth single manual move
      this.playing = false;
      this.moves = [];
      this.moveNames = [];
      this.predDistances = [];
      this.stepIndex = 0;
      this.manualQueue.push({ moveId, durationMs });
    }

    replay() {
      this.colors = this.initialColors.slice();
      this.stepIndex = 0;
      this.anim = null;
      this.playing = this.moves.length > 0;
      this.pauseUntil = performance.now() + 260;
      this._emitStep();
    }

    play() {
      if (this.stepIndex >= this.moves.length) {
        this.replay();
        return;
      }
      this.playing = true;
      this.pauseUntil = 0;
    }

    pause() {
      this.playing = false;
    }

    stepForward() {
      this.playing = false;
      if (this.anim) {
        this.colors = applyPerm(this.colors, MOVE_DATA[this.anim.moveId].perm);
        this.stepIndex++;
        this.anim = null;
      }
      if (this.stepIndex < this.moves.length) {
        this.anim = {
          moveId: this.moves[this.stepIndex],
          start: performance.now(),
          duration: Math.max(140, this.speedMs),
        };
      }
      this._emitStep();
    }

    setSpeed(msPerMove) {
      this.speedMs = Math.max(70, msPerMove);
    }

    _emitStep() {
      if (!this.onStepChange) return;
      const dist = this.predDistances[Math.min(this.stepIndex, Math.max(0, this.predDistances.length - 1))];
      this.onStepChange(this.stepIndex, this.moves.length, dist);
    }

    tick(now) {
      if (!this.dragging && this.idleOrbit) {
        this.yaw += 0.0022;
      }

      if (this.anim) {
        const t = (now - this.anim.start) / this.anim.duration;
        if (t >= 1) {
          this.colors = applyPerm(this.colors, MOVE_DATA[this.anim.moveId].perm);
          const wasManual = this.anim.isManual;
          this.anim = null;
          if (!wasManual) {
            this.stepIndex++;
            this._emitStep();
            if (this.stepIndex >= this.moves.length) {
              if (this.autoLoop && this.playing) {
                this.pauseUntil = now + 2200;
              } else {
                this.playing = false;
              }
            }
          }
        }
      } else if (this.manualQueue.length > 0) {
        const next = this.manualQueue.shift();
        this.anim = {
          moveId: next.moveId,
          start: now,
          duration: next.durationMs,
          isManual: true,
        };
      } else if (this.playing && now >= this.pauseUntil) {
        if (this.stepIndex < this.moves.length) {
          this.anim = {
            moveId: this.moves[this.stepIndex],
            start: now,
            duration: this.speedMs,
          };
          this._emitStep();
        } else if (this.autoLoop) {
          this.colors = this.initialColors.slice();
          this.stepIndex = 0;
          this.pauseUntil = now + 550;
          this._emitStep();
        }
      }

      this.draw(now);
    }

    _rotateView(pt) {
      const [x, y, z] = pt;
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
      const x1 = x * cy + z * sy;
      const z1 = -x * sy + z * cy;
      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const y2 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;
      return [x1, y2, z2];
    }

    _project(pt) {
      const [x, y, z] = this._rotateView(pt);
      const dist = 7.4;
      const s = this.scaleFactor / (dist - z);
      return { sx: this.width * 0.5 + x * s, sy: this.height * 0.5 - y * s, z };
    }

    draw(now) {
      const ctx = this.ctx;
      ctx.clearRect(0, 0, this.width, this.height);

      let animMove = null;
      let animAngle = 0;
      if (this.anim) {
        const rawT = Math.max(0, Math.min(1, (now - this.anim.start) / this.anim.duration));
        const eased = rawT < 0.5 ? 2 * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 2) / 2;
        animMove = MOVE_DATA[this.anim.moveId];
        animAngle = animMove.targetAngle * eased;
      }

      const polys = [];
      for (const st of STICKERS) {
        const active = animMove && animMove.layerSet.has(st.idx);
        const tf = (v) => (active ? rotAroundAxis(v, animMove.axis, animAngle) : v);

        const tNormal = tf(st.normal);
        const [nx, ny, nz] = this._rotateView(tNormal);
        if (nz < -0.1) continue;

        // Subtle directional shading (key light from upper-front-left)
        const shade = Math.max(0.62, Math.min(1.06, 0.78 + 0.24 * nz + 0.14 * ny - 0.08 * nx));

        const pOuter = st.outer.map((v) => this._project(tf(v)));
        const pInner = st.inner.map((v) => this._project(tf(v)));
        const zDepth = (pOuter[0].z + pOuter[1].z + pOuter[2].z + pOuter[3].z) * 0.25;

        polys.push({
          z: zDepth,
          pOuter,
          pInner,
          colorId: this.colors[st.idx] ?? 0,
          shade,
        });
      }

      polys.sort((a, b) => a.z - b.z);

      for (const p of polys) {
        // Dark cubie body tile
        ctx.beginPath();
        ctx.moveTo(p.pOuter[0].sx, p.pOuter[0].sy);
        ctx.lineTo(p.pOuter[1].sx, p.pOuter[1].sy);
        ctx.lineTo(p.pOuter[2].sx, p.pOuter[2].sy);
        ctx.lineTo(p.pOuter[3].sx, p.pOuter[3].sy);
        ctx.closePath();
        ctx.fillStyle = "#0b0e15";
        ctx.fill();
        ctx.lineWidth = 0.8;
        ctx.strokeStyle = "#141a26";
        ctx.stroke();

        // Colored sticker inset
        const rgb = STICKER_PALETTE[p.colorId] || STICKER_PALETTE[0];
        const r = Math.min(255, Math.round(rgb[0] * p.shade));
        const g = Math.min(255, Math.round(rgb[1] * p.shade));
        const b = Math.min(255, Math.round(rgb[2] * p.shade));

        ctx.beginPath();
        ctx.moveTo(p.pInner[0].sx, p.pInner[0].sy);
        ctx.lineTo(p.pInner[1].sx, p.pInner[1].sy);
        ctx.lineTo(p.pInner[2].sx, p.pInner[2].sy);
        ctx.lineTo(p.pInner[3].sx, p.pInner[3].sy);
        ctx.closePath();
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fill();
      }
    }
  }

  Cube3D.MOVE_NAMES = ["U", "U'", "R", "R'", "F", "F'", "D", "D'", "L", "L'", "B", "B'"];
  Cube3D.solvedColors = solvedColors;
  Cube3D.applyMoveColors = (colors, moveId) => applyPerm(colors, MOVE_DATA[moveId].perm);
  global.MagiCube3D = Cube3D;
})(window);
