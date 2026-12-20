/**
 * Magi Live Dashboard Controller
 * Polls `/api/state`, manages the 6 live 3D showcase cubes + interactive sandbox cube,
 * and renders crisp dark-theme HiDPI metric charts with zero external chart libraries.
 */

(function () {
  const state = {
    data: null,
    showcaseCubes: [],
    lastShowcaseStep: -1,
    autoSync: true,
    speedMs: 320,
    sandboxCube: null,
    sandboxTrace: null,
    manualCube: null,
    manualTargetCube: null,
    manualMoves: [],          // user's manual move IDs from solved
    manualColors: null,       // exact 54 colors of user's scramble
    manualResults: [],        // table rows with full replay traces
    activeTab: "arena",
  };

  const $ = (id) => document.getElementById(id);

  // ---------- Tab Navigation ----------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      state.activeTab = target;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "metrics") renderAllCharts();
    });
  });

  // ---------- Top Controls ----------
  $("btn-pause").addEventListener("click", async () => {
    const isPaused = state.data && state.data.status === "paused";
    await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: isPaused ? "resume" : "pause" }),
    });
    pollState();
  });

  $("btn-save").addEventListener("click", async () => {
    const btn = $("btn-save");
    btn.textContent = "Saving...";
    await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "save" }),
    });
    setTimeout(() => { btn.textContent = "Save Checkpoint"; }, 900);
  });

  $("toggle-autosync").addEventListener("change", (e) => {
    state.autoSync = e.target.checked;
  });

  $("speed-slider").addEventListener("input", (e) => {
    // Slider 1 (slow 650ms) .. 10 (fast 100ms)
    const v = Number(e.target.value);
    state.speedMs = Math.round(710 - v * 60);
    state.showcaseCubes.forEach((item) => item.cube.setSpeed(state.speedMs));
    if (state.sandboxCube) state.sandboxCube.setSpeed(state.speedMs);
    if (state.manualCube) state.manualCube.setSpeed(state.speedMs);
  });

  $("btn-replay-all").addEventListener("click", () => {
    state.showcaseCubes.forEach((item) => item.cube.replay());
  });

  // ---------- Build 6 Showcase 3D Cards ----------
  function initShowcaseGrid() {
    const grid = $("showcase-grid");
    grid.innerHTML = "";
    for (let i = 0; i < 6; i++) {
      const card = document.createElement("div");
      card.className = "cube-card";
      card.innerHTML = `
        <div class="cube-card-head">
          <span class="cube-card-title" id="sc-title-${i}">Waiting for eval...</span>
          <span class="badge badge-trying" id="sc-badge-${i}">Pending</span>
        </div>
        <div class="cube-canvas-wrap">
          <canvas id="sc-canvas-${i}"></canvas>
          <div class="cube-hud">
            <span id="sc-step-${i}">0 / 0</span>
            <span id="sc-dist-${i}">d̂ --</span>
          </div>
        </div>
        <div class="cube-moves-strip" id="sc-moves-${i}"></div>
        <div class="cube-card-foot">
          <span id="sc-meta-${i}">--</span>
          <button class="btn btn-sm" id="sc-replay-${i}">Replay</button>
        </div>
      `;
      grid.appendChild(card);

      const canvas = $(`sc-canvas-${i}`);
      const cube = new MagiCube3D(canvas, {
        width: 280,
        height: 196,
        scale: 255,
        speedMs: state.speedMs,
        autoLoop: true,
        idleOrbit: true,
        onStepChange: (idx, total, dist) => updateMoveRibbon(i, idx, total, dist),
      });

      $(`sc-replay-${i}`).addEventListener("click", () => cube.replay());
      state.showcaseCubes.push({ cube, moveEls: [] });
    }
  }

  function updateMoveRibbon(cardIdx, stepIdx, total, dist) {
    $(`sc-step-${cardIdx}`).textContent = `${stepIdx} / ${total}`;
    $(`sc-dist-${cardIdx}`).textContent = dist !== undefined ? `d̂ ${Number(dist).toFixed(1)}` : "d̂ --";
    const els = state.showcaseCubes[cardIdx].moveEls;
    for (let k = 0; k < els.length; k++) {
      els[k].className =
        k < stepIdx ? "move-chip done" : k === stepIdx ? "move-chip current" : "move-chip";
    }
    if (els[stepIdx]) {
      els[stepIdx].scrollIntoView({ block: "nearest", inline: "center" });
    }
  }

  function syncShowcase(cubes) {
    if (!cubes || !cubes.length) return;
    const latestStep = cubes[0].step_trained ?? 0;
    if (!state.autoSync && state.lastShowcaseStep !== -1) return;
    if (latestStep === state.lastShowcaseStep) return;
    state.lastShowcaseStep = latestStep;
    $("showcase-sync-label").textContent = `Synced to Step ${latestStep.toLocaleString()}`;

    cubes.slice(0, 6).forEach((tr, i) => {
      const item = state.showcaseCubes[i];
      if (!item) return;
      $(`sc-title-${i}`).textContent = tr.label || `Depth ${tr.scramble_depth}`;
      const badge = $(`sc-badge-${i}`);
      badge.textContent = tr.solved ? `Solved · ${tr.steps}m` : `Unsolved · ${tr.steps}m`;
      badge.className = tr.solved ? "badge badge-solved" : "badge badge-trying";
      $(`sc-meta-${i}`).textContent = `${tr.elapsed_ms} ms · d=${tr.scramble_depth}`;

      const strip = $(`sc-moves-${i}`);
      strip.innerHTML = "";
      item.moveEls = (tr.move_names || []).map((mn) => {
        const sp = document.createElement("span");
        sp.className = "move-chip";
        sp.textContent = mn;
        strip.appendChild(sp);
        return sp;
      });
      if (!item.moveEls.length) {
        strip.innerHTML = `<span class="muted-note">Already solved</span>`;
      }
      item.cube.loadTrace(tr, true);
    });
  }

  // ---------- Interactive Sandbox 3D Cube ----------
  function initSandbox() {
    const canvas = $("sandbox-canvas");
    state.sandboxCube = new MagiCube3D(canvas, {
      width: 310,
      height: 270,
      scale: 310,
      speedMs: state.speedMs,
      autoLoop: false,
      idleOrbit: true,
      onStepChange: (idx, total, dist) => {
        $("sb-step").textContent = `${idx} / ${total}`;
        $("sb-dist").textContent = dist !== undefined ? Number(dist).toFixed(2) : "--";
        const chips = $("sb-moves").children;
        for (let k = 0; k < chips.length; k++) {
          chips[k].className =
            k < idx ? "move-chip done" : k === idx ? "move-chip current" : "move-chip";
        }
      },
    });

    $("sb-depth").addEventListener("input", (e) => {
      $("sb-depth-val").textContent = e.target.value;
    });

    $("btn-sb-solve").addEventListener("click", runSandboxSolve);
    $("btn-sb-play").addEventListener("click", () => state.sandboxCube.play());
    $("btn-sb-pause").addEventListener("click", () => state.sandboxCube.pause());
    $("btn-sb-step").addEventListener("click", () => state.sandboxCube.stepForward());
    $("btn-sb-replay").addEventListener("click", () => state.sandboxCube.replay());
  }

  async function runSandboxSolve() {
    const btn = $("btn-sb-solve");
    btn.disabled = true;
    btn.textContent = "Solving on GPU...";
    try {
      const resp = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          depth: Number($("sb-depth").value),
          mode: $("sb-mode").value,
          num_syms: Number($("sb-syms").value),
          restarts: 2,
        }),
      });
      const tr = await resp.json();
      if (tr.error) throw new Error(tr.error);
      state.sandboxTrace = tr;
      $("sb-status").textContent = tr.solved ? "SOLVED" : "UNSOLVED";
      $("sb-status").style.color = tr.solved ? "#34d399" : "#fbbf24";
      $("sb-time").textContent = `${tr.elapsed_ms} ms`;
      $("sb-scramble").textContent = (tr.scramble_moves || []).join(" ") || "--";

      const strip = $("sb-moves");
      strip.innerHTML = "";
      (tr.move_names || []).forEach((mn) => {
        const sp = document.createElement("span");
        sp.className = "move-chip";
        sp.textContent = mn;
        strip.appendChild(sp);
      });
      state.sandboxCube.loadTrace(tr, true);
    } catch (err) {
      $("sb-status").textContent = "ERROR";
      $("sb-status").style.color = "#f43f5e";
      console.error(err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Scramble & Watch AI Solve";
    }
  }

  // ---------- Manual Lab (Interactive Scrambler + Best-Loss Tester + Table) ----------
  function recomputeManualColors() {
    let c = MagiCube3D.solvedColors();
    for (const m of state.manualMoves) c = MagiCube3D.applyMoveColors(c, m);
    state.manualColors = c;
    return c;
  }

  function renderManualScrambleChips() {
    const names = state.manualMoves.map((m) => MagiCube3D.MOVE_NAMES[m]);
    $("ml-move-count").textContent = `${names.length} move${names.length === 1 ? "" : "s"}`;
    const strip = $("ml-your-moves");
    if (!names.length) {
      strip.innerHTML = `<span class="muted-note">Solved cube — click face buttons above to scramble!</span>`;
      return;
    }
    strip.innerHTML = names.map((n) => `<span class="move-chip done">${n}</span>`).join("");
    strip.scrollLeft = strip.scrollWidth;
  }

  function applyManualMove(moveId, animate = true) {
    // If we were showing a previous AI playback, snap back to user's manual state first
    if ($("ml-cube-mode-title").dataset.playback === "1") {
      $("ml-cube-mode-title").dataset.playback = "0";
      $("ml-cube-mode-title").textContent = "Your Cube (Manual Scramble)";
      state.manualCube.setStaticColors(state.manualColors);
    }
    state.manualMoves.push(moveId);
    recomputeManualColors();
    if (animate) state.manualCube.queueManualMove(moveId, 165);
    else state.manualCube.setStaticColors(state.manualColors);
    state.manualTargetCube.setStaticColors(state.manualColors);
    $("ml-target-label").textContent = "Your Scramble";
    $("ml-hud-step").textContent = `${state.manualMoves.length} manual turns`;
    renderManualScrambleChips();
  }

  function initManualLab() {
    state.manualColors = MagiCube3D.solvedColors();
    state.manualCube = new MagiCube3D($("ml-main-canvas"), {
      width: 320,
      height: 265,
      scale: 305,
      speedMs: state.speedMs,
      autoLoop: false,
      idleOrbit: false,
      onStepChange: (idx, total, dist) => {
        if ($("ml-cube-mode-title").dataset.playback !== "1") return;
        $("ml-hud-step").textContent = `AI step ${idx} / ${total}`;
        $("ml-hud-dist").textContent = dist !== undefined ? `d̂ ${Number(dist).toFixed(2)}` : "Drag to orbit";
        $("ml-res-dist").textContent = dist !== undefined ? Number(dist).toFixed(2) : "--";
        const chips = $("ml-ai-moves").children;
        for (let k = 0; k < chips.length; k++) {
          chips[k].className =
            k < idx ? "move-chip done" : k === idx ? "move-chip current" : "move-chip";
        }
      },
    });

    state.manualTargetCube = new MagiCube3D($("ml-target-canvas"), {
      width: 174,
      height: 165,
      scale: 185,
      speedMs: 200,
      autoLoop: false,
      idleOrbit: true,
    });
    state.manualTargetCube.setStaticColors(MagiCube3D.solvedColors());

    // Build 12 face turn buttons: CW row (0,2,4,6,8,10), then CCW row (1,3,5,7,9,11)
    const btnGrid = $("ml-move-buttons");
    const order = [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11];
    order.forEach((mId) => {
      const b = document.createElement("button");
      b.className = `move-btn ${mId % 2 === 1 ? "ccw" : ""}`;
      b.textContent = MagiCube3D.MOVE_NAMES[mId];
      b.addEventListener("click", () => applyManualMove(mId, true));
      btnGrid.appendChild(b);
    });

    // Keyboard shortcuts (U R F D L B; Shift for prime) while on Manual Lab tab
    window.addEventListener("keydown", (e) => {
      if (state.activeTab !== "manual") return;
      if (document.activeElement && ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
      const map = { u: 0, r: 2, f: 4, d: 6, l: 8, b: 10 };
      const k = e.key.toLowerCase();
      if (k in map) {
        e.preventDefault();
        applyManualMove(map[k] + (e.shiftKey ? 1 : 0), true);
      } else if (e.key === "Backspace" && state.manualMoves.length) {
        e.preventDefault();
        $("ml-undo").click();
      }
    });

    $("ml-undo").addEventListener("click", () => {
      if (!state.manualMoves.length) return;
      state.manualMoves.pop();
      recomputeManualColors();
      $("ml-cube-mode-title").dataset.playback = "0";
      $("ml-cube-mode-title").textContent = "Your Cube (Manual Scramble)";
      state.manualCube.setStaticColors(state.manualColors);
      state.manualTargetCube.setStaticColors(state.manualColors);
      $("ml-hud-step").textContent = `${state.manualMoves.length} manual turns`;
      renderManualScrambleChips();
    });

    $("ml-reset").addEventListener("click", () => {
      state.manualMoves = [];
      recomputeManualColors();
      $("ml-cube-mode-title").dataset.playback = "0";
      $("ml-cube-mode-title").textContent = "Your Cube (Manual Scramble)";
      state.manualCube.setStaticColors(state.manualColors);
      state.manualTargetCube.setStaticColors(state.manualColors);
      $("ml-hud-step").textContent = "Manual mode";
      renderManualScrambleChips();
    });

    function addRandomMoves(count) {
      for (let i = 0; i < count; i++) {
        const prev = state.manualMoves.length ? state.manualMoves[state.manualMoves.length - 1] : -1;
        let m = Math.floor(Math.random() * 12);
        while (prev >= 0 && m === (prev ^ 1)) m = Math.floor(Math.random() * 12);
        applyManualMove(m, count === 1);
      }
    }

    $("ml-rand1").addEventListener("click", () => addRandomMoves(1));
    $("ml-rand5").addEventListener("click", () => addRandomMoves(5));

    $("ml-apply-text").addEventListener("click", () => {
      const raw = $("ml-text-moves").value.trim();
      if (!raw) return;
      const nameToId = {};
      MagiCube3D.MOVE_NAMES.forEach((n, i) => { nameToId[n] = i; });
      for (const tok of raw.split(/\s+/)) {
        const up = tok.toUpperCase().replace("’", "'");
        if (up.endsWith("2") && up.slice(0, -1) in nameToId) {
          const m = nameToId[up.slice(0, -1)];
          applyManualMove(m, false);
          applyManualMove(m, false);
        } else if (up in nameToId) {
          applyManualMove(nameToId[up], false);
        }
      }
      $("ml-text-moves").value = "";
    });

    $("ml-run-solve").addEventListener("click", () => runManualTest("manual_to_solve"));
    $("ml-run-target").addEventListener("click", () => runManualTest("solved_to_manual"));

    $("ml-play").addEventListener("click", () => state.manualCube.play());
    $("ml-pause").addEventListener("click", () => state.manualCube.pause());
    $("ml-step").addEventListener("click", () => state.manualCube.stepForward());
    $("ml-replay").addEventListener("click", () => state.manualCube.replay());
    $("ml-back-edit").addEventListener("click", () => {
      $("ml-cube-mode-title").dataset.playback = "0";
      $("ml-cube-mode-title").textContent = "Your Cube (Manual Scramble)";
      state.manualCube.setStaticColors(state.manualColors);
      state.manualTargetCube.setStaticColors(state.manualColors);
      $("ml-target-label").textContent = "Your Scramble";
      $("ml-hud-step").textContent = `${state.manualMoves.length} manual turns`;
    });

    $("ml-clear-table").addEventListener("click", () => {
      state.manualResults = [];
      renderManualResultsTable();
    });
  }

  function showManualTrace(row) {
    const tr = row.trace;
    $("ml-cube-mode-title").dataset.playback = "1";
    $("ml-cube-mode-title").textContent =
      row.mode === "solved_to_manual"
        ? "AI Playback: Solved ⟹ Your Scramble"
        : "AI Playback: Your Scramble ⟹ Solved";

    state.manualTargetCube.setStaticColors(tr.target_colors || MagiCube3D.solvedColors());
    $("ml-target-label").textContent =
      row.mode === "solved_to_manual" ? "Target: Your Scramble" : "Target: Solved";

    $("ml-res-status").textContent = tr.solved ? "SOLVED" : "UNSOLVED";
    $("ml-res-status").style.color = tr.solved ? "#34d399" : "#fbbf24";
    $("ml-res-steps").textContent = `${tr.steps} moves`;
    $("ml-res-time").textContent = `${tr.elapsed_ms} ms`;

    const strip = $("ml-ai-moves");
    strip.innerHTML = "";
    if (!tr.move_names || !tr.move_names.length) {
      strip.innerHTML = `<span class="muted-note">Already matched target (0 moves)</span>`;
    } else {
      tr.move_names.forEach((mn) => {
        const sp = document.createElement("span");
        sp.className = "move-chip";
        sp.textContent = mn;
        strip.appendChild(sp);
      });
    }
    state.manualCube.loadTrace(tr, true);
  }

  function renderManualResultsTable() {
    const tbody = $("ml-results-tbody");
    if (!state.manualResults.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="muted-note">No manual tests run yet — scramble the cube and click either button above.</td></tr>`;
      return;
    }
    tbody.innerHTML = state.manualResults.map((r, idx) => {
      const dirLabel = r.mode === "solved_to_manual" ? "Solved ⟹ My Scramble" : "My Scramble ⟹ Solve";
      const mLabel = r.trace.model_source === "best_loss"
        ? `Best Loss (s${r.trace.step_trained}${r.trace.model_loss ? ` · ${r.trace.model_loss}` : ""})`
        : `Live (s${r.trace.step_trained})`;
      const aiStr = (r.trace.move_names || []).slice(0, 14).join(" ") + ((r.trace.move_names || []).length > 14 ? " ..." : "");
      const badgeCls = r.trace.solved ? "badge badge-solved" : "badge badge-trying";
      return `
        <tr>
          <td>${state.manualResults.length - idx}</td>
          <td>${dirLabel}</td>
          <td>${mLabel}</td>
          <td>${r.yourMoves || "(solved)"}</td>
          <td>${aiStr || "(0 moves)"}</td>
          <td>${r.trace.steps}</td>
          <td>${r.trace.elapsed_ms}ms</td>
          <td><span class="${badgeCls}">${r.trace.solved ? "SOLVED" : "UNSOLVED"}</span></td>
          <td><button class="btn btn-sm" data-replay-idx="${idx}">Replay</button></td>
        </tr>`;
    }).join("");

    tbody.querySelectorAll("button[data-replay-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const row = state.manualResults[Number(btn.dataset.replayIdx)];
        if (row) showManualTrace(row);
      });
    });
  }

  async function runManualTest(mode) {
    const b1 = $("ml-run-solve");
    const b2 = $("ml-run-target");
    b1.disabled = true;
    b2.disabled = true;
    try {
      const colors = recomputeManualColors();
      const depth = Math.max(1, Math.min(26, state.manualMoves.length || 4));
      const resp = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          depth,
          mode,
          colors,
          model_source: $("ml-model-source").value,
          num_syms: Number($("ml-syms").value),
          restarts: 2,
        }),
      });
      const tr = await resp.json();
      if (tr.error) throw new Error(tr.error);
      const row = {
        mode,
        yourMoves: state.manualMoves.map((m) => MagiCube3D.MOVE_NAMES[m]).join(" "),
        trace: tr,
      };
      state.manualResults.unshift(row);
      if (state.manualResults.length > 30) state.manualResults.pop();
      renderManualResultsTable();
      showManualTrace(row);
    } catch (err) {
      $("ml-res-status").textContent = "ERROR";
      $("ml-res-status").style.color = "#f43f5e";
      console.error(err);
    } finally {
      b1.disabled = false;
      b2.disabled = false;
    }
  }

  // ---------- Crisp Zero-Dependency HiDPI Canvas Charts ----------
  function setupChartCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawLineChart(canvasId, points, series, opts = {}) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const { ctx, w, h } = setupChartCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 46, padR = 14, padT = 14, padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    if (!points || points.length < 2) {
      ctx.fillStyle = "#525e75";
      ctx.font = "12px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("Waiting for training points...", w * 0.5, h * 0.5);
      return;
    }

    let minY = opts.minY ?? Infinity;
    let maxY = opts.maxY ?? -Infinity;
    for (const s of series) {
      for (const p of points) {
        const v = p[s.key];
        if (typeof v === "number" && isFinite(v)) {
          if (opts.minY === undefined) minY = Math.min(minY, v);
          if (opts.maxY === undefined) maxY = Math.max(maxY, v);
        }
      }
    }
    if (!isFinite(minY) || !isFinite(maxY)) return;
    if (Math.abs(maxY - minY) < 1e-6) { maxY += 1; minY = Math.max(0, minY - 1); }
    else if (opts.maxY === undefined) {
      const m = (maxY - minY) * 0.08;
      maxY += m;
      minY = Math.max(0, minY - m);
    }

    const minX = points[0].step;
    const maxX = points[points.length - 1].step;
    const xOf = (x) => padL + ((x - minX) / Math.max(1, maxX - minX)) * plotW;
    const yOf = (y) => padT + (1 - (y - minY) / (maxY - minY)) * plotH;

    // Subtle hairline horizontal grid
    ctx.strokeStyle = "#1d1d21";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#6c6c75";
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const y = padT + frac * plotH;
      const val = maxY - frac * (maxY - minY);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(val >= 100 ? Math.round(val).toString() : val.toFixed(1), padL - 7, y);
    }

    // X axis labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const sx = minX + ((maxX - minX) * i) / 4;
      ctx.fillText(Math.round(sx).toLocaleString(), xOf(sx), h - padB + 7);
    }

    // Draw series
    for (const s of series) {
      ctx.beginPath();
      let started = false;
      for (const p of points) {
        const v = p[s.key];
        if (typeof v !== "number" || !isFinite(v)) continue;
        const x = xOf(p.step), y = yOf(v);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      ctx.stroke();

      if (s.fill) {
        ctx.lineTo(xOf(points[points.length - 1].step), padT + plotH);
        ctx.lineTo(xOf(points[0].step), padT + plotH);
        ctx.closePath();
        ctx.fillStyle = s.fill;
        ctx.fill();
      }
    }
  }

  function drawDepthBarChart(canvasId, byDepth) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const { ctx, w, h } = setupChartCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const entries = Object.entries(byDepth || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
    if (!entries.length) {
      ctx.fillStyle = "#525e75";
      ctx.font = "12px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("Waiting for first evaluation...", w * 0.5, h * 0.5);
      return;
    }

    const padL = 40, padR = 14, padT = 22, padB = 28;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Horizontal 0..100% grid
    ctx.strokeStyle = "#1d1d21";
    ctx.fillStyle = "#6c6c75";
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const pct of [0, 25, 50, 75, 100]) {
      const y = padT + (1 - pct / 100) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${pct}%`, padL - 6, y);
    }

    const slotW = plotW / entries.length;
    const barW = Math.min(30, slotW * 0.56);

    entries.forEach(([depth, info], idx) => {
      const rate = info.solve_rate || 0;
      const cx = padL + slotW * (idx + 0.5);
      const bh = (rate / 100) * plotH;
      const y = padT + plotH - bh;

      ctx.fillStyle = rate >= 80 ? "#f2f2f3" : rate >= 45 ? "#94949e" : "#45454d";
      ctx.beginPath();
      ctx.roundRect(cx - barW / 2, y, barW, Math.max(2, bh), [2, 2, 0, 0]);
      ctx.fill();

      ctx.fillStyle = "#d4d4d8";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(`${Math.round(rate)}%`, cx, Math.max(padT, y - 4));

      ctx.fillStyle = "#71717a";
      ctx.textBaseline = "top";
      ctx.fillText(`d${depth}`, cx, padT + plotH + 7);
    });
  }

  function renderAllCharts() {
    if (!state.data) return;
    const hist = state.data.history || [];
    const evals = state.data.eval_history || [];
    const cur = state.data.current || {};

    drawLineChart("chart-losses", hist, [
      { key: "loss_total", color: "#f2f2f3", width: 2.0 },
      { key: "loss_q", color: "#e5533d", width: 1.4 },
      { key: "loss_v", color: "#4ade80", width: 1.4 },
      { key: "loss_pi", color: "#eab308", width: 1.4 },
      { key: "loss_wm", color: "#71717a", width: 1.2 },
    ]);

    drawLineChart("chart-solve", evals, [
      { key: "overall_solve_rate", color: "#4ade80", width: 2.0, fill: "rgba(74, 222, 128, 0.06)" },
    ], { minY: 0, maxY: 100 });

    drawDepthBarChart("chart-depth", cur.by_depth || (evals.length ? evals[evals.length - 1].by_depth : {}));

    drawLineChart("chart-physics", hist, [
      { key: "wm_cubie_acc", color: "#f2f2f3", width: 1.8, fill: "rgba(242, 242, 243, 0.04)" },
      { key: "wm_exact_acc", color: "#71717a", width: 1.5 },
    ], { minY: 0, maxY: 100 });
  }

  // ---------- Render Diagnostics & Header ----------
  function renderUI(data) {
    const info = data.model_info || {};
    const cur = data.current || {};
    const paramsM = info.parameters ? `${(info.parameters / 1e6).toFixed(1)}M` : "--";

    $("brand-sub").textContent = `${paramsM} params · ${info.preset || "--"} · ${info.gpu_name || "--"}`;

    const st = data.status || "initializing";
    $("status-text").textContent = st;
    $("status-dot").className = `status-dot ${st}`;
    $("btn-pause").textContent = st === "paused" ? "Resume" : "Pause";
    $("phase-badge").textContent = cur.phase || "Starting...";

    // KPIs
    const step = cur.step || 0;
    const total = info.total_steps || 0;
    $("kpi-step").textContent = step.toLocaleString();
    $("kpi-step-sub").textContent = total ? `of ${total.toLocaleString()}` : "--";

    $("kpi-depth").textContent = cur.cur_depth ? `d ≤ ${cur.cur_depth}` : "--";
    $("kpi-depth-sub").textContent = `target d=${info.max_depth || 26}`;

    $("kpi-solve").textContent = cur.overall_solve_rate !== undefined ? `${cur.overall_solve_rate.toFixed(1)}%` : "--";
    $("kpi-solve-sub").textContent = "zero-search eval";

    $("kpi-phys").textContent = cur.wm_cubie_acc !== undefined ? `${cur.wm_cubie_acc.toFixed(1)}%` : "--";
    $("kpi-phys-sub").textContent = cur.wm_exact_acc !== undefined ? `exact ${cur.wm_exact_acc.toFixed(1)}%` : "world model";

    $("kpi-speed").textContent = cur.cubes_per_sec ? `${Math.round(cur.cubes_per_sec).toLocaleString()}` : "--";
    $("kpi-speed-sub").textContent = "cubes / sec";

    $("kpi-vram").textContent = cur.vram_mb ? `${Math.round(cur.vram_mb)} MB` : "--";
    $("kpi-vram-sub").textContent = info.vram_total_mb ? `of ${Math.round(info.vram_total_mb)} MB` : "VRAM";

    if ($("ml-best-pill")) {
      $("ml-best-pill").textContent = cur.best_loss !== undefined && cur.best_loss !== null
        ? `Best-Loss Model: loss ${Number(cur.best_loss).toFixed(3)} @ step ${Number(cur.best_loss_step || 0).toLocaleString()}`
        : `Best-Loss Model: step ${step.toLocaleString()}`;
    }

    // Specs panel
    $("spec-list").innerHTML = [
      ["Preset", info.preset || "--"],
      ["Parameters", info.parameters ? info.parameters.toLocaleString() : "--"],
      ["Hidden / FFN", `${info.hidden_dim || "--"} / ${info.ffn_dim || "--"}`],
      ["Looped Depth", `${info.num_blocks || "--"} blocks × ${info.num_loops || "--"} loops (${info.effective_layers || "--"} eff.)`],
      ["Batch Size", info.batch_size || "--"],
      ["Learning Rate", cur.lr ? cur.lr.toExponential(2) : "--"],
      ["Total Cubes Seen", cur.total_cubes_seen ? cur.total_cubes_seen.toLocaleString() : "0"],
      ["Loop-Heal Buffer", `${(cur.hard_buffer_size || 0).toLocaleString()} / 16,384`],
      ["Last Checkpoint", data.last_checkpoint || "None yet"],
    ].map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join("");

    // Depth table
    const byDepth = cur.by_depth || {};
    const rows = Object.entries(byDepth).sort((a, b) => Number(a[0]) - Number(b[0]));
    $("depth-tbody").innerHTML = rows.length
      ? rows.map(([d, v]) => `
        <tr>
          <td>d = ${d}</td>
          <td>${v.solve_rate.toFixed(1)}%</td>
          <td style="width:42%"><div class="bar-track"><div class="bar-fill" style="width:${v.solve_rate}%"></div></div></td>
          <td>${v.avg_moves ? v.avg_moves.toFixed(1) : "--"}</td>
        </tr>`).join("")
      : `<tr><td colspan="4" class="muted-note">Waiting for evaluation...</td></tr>`;

    syncShowcase(data.showcase_cubes);
    if (state.activeTab === "metrics") renderAllCharts();
  }

  async function pollState() {
    try {
      const resp = await fetch("/api/state", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      state.data = data;
      renderUI(data);
    } catch (_) {
      // Server may be starting up or closed
    }
  }

  // ---------- Unified 60fps Animation Loop ----------
  function animate(now) {
    if (state.activeTab === "arena") {
      for (const item of state.showcaseCubes) item.cube.tick(now);
      if (state.sandboxCube) state.sandboxCube.tick(now);
    } else if (state.activeTab === "manual") {
      if (state.manualCube) state.manualCube.tick(now);
      if (state.manualTargetCube) state.manualTargetCube.tick(now);
    }
    requestAnimationFrame(animate);
  }

  window.addEventListener("resize", () => {
    if (state.activeTab === "metrics") renderAllCharts();
  });

  initShowcaseGrid();
  initSandbox();
  initManualLab();
  pollState();
  setInterval(pollState, 1200);
  requestAnimationFrame(animate);
})();
