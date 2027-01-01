/* Zero-dependency Interactive 3D Spinning Ascent Spire Engine (LocalGravity + ScienceBot + MathWhiz) */
(function (global) {
  "use strict";

  const STATUS_COLORS = {
    mastered:   { fill: "#34d399", glow: "rgba(52,211,153,0.55)",  badge: "#10b981", text: "#a7f3d0", label: "MASTERED" },
    active:     { fill: "#38bdf8", glow: "rgba(56,189,248,0.60)",  badge: "#0284c7", text: "#bae6fd", label: "ACTIVE CLIMB" },
    bottleneck: { fill: "#fbbf24", glow: "rgba(251,191,36,0.65)",  badge: "#d97706", text: "#fde68a", label: "CHOKE POINT" },
    summit:     { fill: "#c084fc", glow: "rgba(192,132,252,0.75)", badge: "#9333ea", text: "#f3e8ff", label: "SUMMIT APEX" },
    locked:     { fill: "#64748b", glow: "rgba(100,116,139,0.35)", badge: "#475569", text: "#cbd5e1", label: "LOCKED" },
  };

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function mountAscent3D(containerOrId, opts) {
    const root = typeof containerOrId === "string" ? document.getElementById(containerOrId) : containerOrId;
    if (!root) return null;
    opts = opts || {};
    const primaryUrl = opts.apiUrl || "/api/ascent-graph";
    const fallbackUrl = opts.fallbackUrl || "";
    const defaultFocus = opts.defaultFocus || "all";
    const defaultSelected = opts.defaultSelected || (defaultFocus !== "all" ? defaultFocus : "summit_riemann");
    const title = opts.title || "3D Millennium & Frontier Ascent Spire";
    const compact = !!opts.compact;

    root.innerHTML = `
      <div class="ascent3d-shell" style="background:linear-gradient(160deg,rgba(7,12,26,0.96),rgba(15,23,42,0.94));border:1px solid rgba(56,189,248,0.32);border-radius:12px;padding:10px 12px;color:#e2e8f0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:7px;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong style="color:#7dd3fc;font-size:0.9rem;">🌌 ${esc(title)}</strong>
            <span class="a3d-hub-badge" style="font-size:0.70rem;padding:2px 8px;border-radius:999px;background:rgba(16,185,129,0.14);border:1px solid rgba(52,211,153,0.4);color:#6ee7b7;">🔌 Connecting…</span>
          </div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
            <button type="button" class="a3d-btn a3d-spin-btn" style="padding:3px 8px;border-radius:6px;border:1px solid rgba(148,163,184,0.35);background:rgba(30,41,59,0.85);color:#e2e8f0;font-size:0.72rem;cursor:pointer;">⏸ Pause Spin</button>
            <button type="button" class="a3d-btn a3d-reset-btn" style="padding:3px 8px;border-radius:6px;border:1px solid rgba(148,163,184,0.35);background:rgba(30,41,59,0.85);color:#e2e8f0;font-size:0.72rem;cursor:pointer;">↺ Reset</button>
            <button type="button" class="a3d-btn a3d-refresh-btn" style="padding:3px 8px;border-radius:6px;border:1px solid rgba(56,189,248,0.45);background:rgba(14,116,144,0.28);color:#7dd3fc;font-size:0.72rem;cursor:pointer;">↻ Live Sync</button>
          </div>
        </div>
        <div class="a3d-overall-bar" style="padding:8px 10px;border-radius:9px;background:rgba(15,23,42,0.85);border:1px solid rgba(56,189,248,0.26);margin-bottom:8px;"></div>
        <div class="a3d-leaderboard" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px;margin-bottom:8px;"></div>
        <div class="a3d-avenues" style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px;"></div>
        <div style="display:grid;grid-template-columns:${compact ? "1fr" : "minmax(290px,1.45fr) minmax(265px,1fr)"};gap:10px;align-items:stretch;">
          <div style="position:relative;border-radius:10px;overflow:hidden;background:radial-gradient(circle at 50% 42%,rgba(30,58,138,0.35),rgba(2,6,23,0.96) 72%);border:1px solid rgba(56,189,248,0.22);min-height:${compact ? "330px" : "385px"};">
            <canvas class="a3d-canvas" style="width:100%;height:${compact ? "330px" : "385px"};display:block;cursor:grab;touch-action:none;"></canvas>
            <div style="position:absolute;left:8px;bottom:6px;font-size:0.68rem;color:#94a3b8;pointer-events:none;background:rgba(2,6,23,0.68);padding:2px 7px;border-radius:6px;">
              Bottom = Built (L0) · Middle = ★ Live Now (L2) · Top = 👑 Millennium Apex (L5) · Click any node
            </div>
            <div style="position:absolute;right:8px;top:6px;display:flex;gap:6px;flex-wrap:wrap;font-size:0.66rem;pointer-events:none;background:rgba(2,6,23,0.68);padding:3px 7px;border-radius:6px;">
              <span style="color:#ffffff;">★ Live Now</span>
              <span style="color:#34d399;">● Done</span>
              <span style="color:#38bdf8;">● Climbing</span>
              <span style="color:#fbbf24;">● Next Gate</span>
              <span style="color:#c084fc;">● Apex</span>
            </div>
          </div>
          <div class="a3d-cover" style="border-radius:10px;background:rgba(15,23,42,0.88);border:1px solid rgba(148,163,184,0.24);padding:10px 12px;display:flex;flex-direction:column;justify-content:space-between;font-size:0.78rem;overflow-y:auto;max-height:${compact ? "360px" : "385px"};">
            <div style="color:#94a3b8;">Loading live 4-brain ascent telemetry…</div>
          </div>
        </div>
      </div>
    `;

    const canvas = root.querySelector(".a3d-canvas");
    const ctx = canvas.getContext("2d");
    const hubBadge = root.querySelector(".a3d-hub-badge");
    const overallEl = root.querySelector(".a3d-overall-bar");
    const lbEl = root.querySelector(".a3d-leaderboard");
    const avEl = root.querySelector(".a3d-avenues");
    const coverEl = root.querySelector(".a3d-cover");
    const spinBtn = root.querySelector(".a3d-spin-btn");
    const resetBtn = root.querySelector(".a3d-reset-btn");
    const refreshBtn = root.querySelector(".a3d-refresh-btn");

    let graph = null;
    let rotY = 0.55;
    let rotX = 0.34;
    let zoom = 1.0;
    let autoSpin = true;
    let dragging = false;
    let moved = false;
    let lastX = 0, lastY = 0;
    let selectedId = defaultSelected;
    let focusAvenue = defaultFocus;
    let focusTier = null;
    let projected = [];
    let animTime = 0;
    let rafId = 0;

    function getHighlightSet() {
      if (!graph) return null;
      if (focusTier !== null) {
        return new Set(graph.nodes.filter((n) => Number(n.tier) === focusTier).map((n) => n.id));
      }
      const targetId = focusAvenue;
      if (!targetId || targetId === "all") return null;
      const keep = new Set([targetId]);
      // Walk prerequisites downward (ancestors)
      let changed = true;
      while (changed) {
        changed = false;
        for (const e of graph.edges) {
          if (keep.has(e.to) && !keep.has(e.from)) {
            keep.add(e.from);
            changed = true;
          }
        }
      }
      // Also include direct upward unlocks from targetId
      const down = new Set([targetId]);
      changed = true;
      while (changed) {
        changed = false;
        for (const e of graph.edges) {
          if (down.has(e.from) && !down.has(e.to)) {
            down.add(e.to);
            keep.add(e.to);
            changed = true;
          }
        }
      }
      return keep;
    }

    function renderCover(nodeId) {
      if (!graph || !coverEl) return;
      const node = graph.nodes.find((n) => n.id === nodeId) || graph.nodes[graph.nodes.length - 1];
      if (!node) return;
      const st = STATUS_COLORS[node.status] || STATUS_COLORS.active;
      const cov = node.cover || {};
      const prereqs = graph.edges.filter((e) => e.to === node.id).map((e) => graph.nodes.find((n) => n.id === e.from)).filter(Boolean);
      const unlocks = graph.edges.filter((e) => e.from === node.id).map((e) => graph.nodes.find((n) => n.id === e.to)).filter(Boolean);
      const checklistHtml = (cov.what_it_takes || []).map((item) => {
        const mark = item.done ? `<span style="color:#34d399;font-weight:700;">✓</span>` : `<span style="color:#fbbf24;font-weight:700;">○</span>`;
        const col = item.done ? "#cbd5e1" : "#f8fafc";
        return `<li style="margin-bottom:4px;color:${col};">${mark} ${esc(item.text)}</li>`;
      }).join("");
      const preHtml = prereqs.length
        ? prereqs.map((p) => {
            const pc = (STATUS_COLORS[p.status] || STATUS_COLORS.active).fill;
            return `<button type="button" class="a3d-jump" data-id="${esc(p.id)}" style="padding:2px 7px;border-radius:999px;border:1px solid ${pc};background:rgba(15,23,42,0.9);color:${pc};font-size:0.69rem;cursor:pointer;">↑ ${esc(p.short)} (${Number(p.pct || 0).toFixed(0)}%)</button>`;
          }).join(" ")
        : `<span style="color:#64748b;font-size:0.71rem;">Base Floor Primitive</span>`;
      const unlHtml = unlocks.length
        ? unlocks.map((u) => {
            const uc = (STATUS_COLORS[u.status] || STATUS_COLORS.active).fill;
            return `<button type="button" class="a3d-jump" data-id="${esc(u.id)}" style="padding:2px 7px;border-radius:999px;border:1px solid ${uc};background:rgba(15,23,42,0.9);color:${uc};font-size:0.69rem;cursor:pointer;">→ ${esc(u.short)}</button>`;
          }).join(" ")
        : `<span style="color:#c084fc;font-size:0.71rem;font-weight:700;">Summit Apex Target</span>`;

      const pct = Math.max(0, Math.min(100, Number(node.pct || 0)));
      const relBadge = node.relation_badge || `${st.label} · L${node.tier}`;
      const relNote = node.relation_note || "";
      const cDone = Number(node.checklist_done ?? (cov.what_it_takes || []).filter((i) => i.done).length);
      const cTot = Number(node.checklist_total ?? (cov.what_it_takes || []).length);
      const relBg = node.is_current ? "rgba(56,189,248,0.16)" : (node.levels_above_current > 0 ? "rgba(192,132,252,0.14)" : "rgba(52,211,153,0.14)");
      const relBdr = node.is_current ? "rgba(56,189,248,0.55)" : (node.levels_above_current > 0 ? "rgba(192,132,252,0.45)" : "rgba(52,211,153,0.45)");
      const relCol = node.is_current ? "#e0f2fe" : (node.levels_above_current > 0 ? "#f3e8ff" : "#a7f3d0");
      coverEl.innerHTML = `
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
            <span style="padding:2px 8px;border-radius:999px;font-size:0.67rem;font-weight:800;background:${st.glow};color:#fff;border:1px solid ${st.fill};">${esc(relBadge)}</span>
            <span style="font-size:0.78rem;font-weight:800;color:${st.fill};">${pct.toFixed(1)}%</span>
          </div>
          <div style="font-size:0.95rem;font-weight:800;color:#f8fafc;margin-bottom:3px;">${esc(node.label)}</div>
          ${relNote ? `<div style="padding:5px 8px;border-radius:7px;background:${relBg};border:1px solid ${relBdr};font-size:0.71rem;color:${relCol};margin-bottom:6px;line-height:1.35;">${esc(relNote)}</div>` : ""}
          <div style="font-size:0.73rem;color:#94a3b8;margin-bottom:7px;">${esc(cov.tagline || "")}</div>
          <div style="margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;font-size:0.72rem;margin-bottom:3px;">
              <span style="color:#cbd5e1;">Target Progress</span>
              <strong style="color:${st.text};">${esc(node.progress_text || "")}</strong>
            </div>
            <div style="height:7px;background:#020617;border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);">
              <div style="height:100%;width:${pct}%;background:linear-gradient(90deg,${st.fill},#e2e8f0);transition:width 0.35s ease;"></div>
            </div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
            <span style="font-size:0.73rem;font-weight:700;color:#7dd3fc;">What It Takes to Hit This Target</span>
            <span style="font-size:0.69rem;color:#94a3b8;">${cDone}/${cTot} steps done</span>
          </div>
          <ul style="list-style:none;padding:0;margin:0 0 8px 0;font-size:0.74rem;line-height:1.4;">${checklistHtml}</ul>
          <div style="padding:6px 8px;border-radius:7px;background:rgba(251,191,36,0.08);border:1px solid rgba(251,191,36,0.28);font-size:0.72rem;color:#fde68a;margin-bottom:7px;">
            <strong>Current Blocker / Status:</strong> ${esc(cov.blocker || "")}
          </div>
          <div style="margin-bottom:6px;">
            <div style="font-size:0.69rem;color:#94a3b8;margin-bottom:3px;">Avenues Feeding From Below:</div>
            <div style="display:flex;gap:4px;flex-wrap:wrap;">${preHtml}</div>
          </div>
          <div>
            <div style="font-size:0.69rem;color:#94a3b8;margin-bottom:3px;">Next Level Unlocked Above:</div>
            <div style="display:flex;gap:4px;flex-wrap:wrap;">${unlHtml}</div>
          </div>
        </div>
      `;
      coverEl.querySelectorAll(".a3d-jump").forEach((b) => {
        b.addEventListener("click", () => {
          focusTier = null;
          selectedId = b.dataset.id;
          focusAvenue = selectedId;
          syncAvenuePills();
          renderCover(selectedId);
        });
      });
    }

    function syncAvenuePills() {
      if (avEl) {
        avEl.querySelectorAll(".a3d-av-pill").forEach((b) => {
          const active = focusTier === null && b.dataset.av === focusAvenue;
          b.style.background = active ? "rgba(56,189,248,0.25)" : "rgba(15,23,42,0.85)";
          b.style.borderColor = active ? "#38bdf8" : "rgba(148,163,184,0.28)";
          b.style.color = active ? "#e0f2fe" : "#94a3b8";
        });
      }
      if (overallEl) {
        overallEl.querySelectorAll(".a3d-tier-pill").forEach((b) => {
          const t = Number(b.dataset.tier);
          const active = focusTier === t;
          b.style.outline = active ? "2px solid #ffffff" : "none";
          b.style.background = active ? "rgba(56,189,248,0.28)" : b.dataset.bg;
        });
      }
    }

    function renderMeta() {
      if (!graph) return;
      const hub = graph.hub || {};
      const sv = hub.services || {};
      const connCount = [sv.localgravity, sv.sciencebot, sv.mathwhiz, sv.horizonbot].filter(Boolean).length;
      hubBadge.textContent = hub.connected
        ? `🔌 ${hub.name || "LocalGravity"} · ${connCount}/4 Brains Live`
        : `⚠ ${hub.name || "Standalone"} · ${connCount}/4 Brains`;
      hubBadge.style.color = hub.connected ? "#6ee7b7" : "#fde68a";

      if (overallEl) {
        const sum = graph.summary || {};
        const ovPct = Number(sum.overall_pct ?? 0);
        const tDone = Number(sum.targets_done ?? 0);
        const tTot = Number(sum.targets_total ?? (graph.nodes || []).length);
        const tDonePct = Number(sum.targets_done_pct ?? (tTot ? (100 * tDone / tTot) : 0));
        const cDone = Number(sum.checklist_done ?? 0);
        const cTot = Number(sum.checklist_total ?? 0);
        const cPct = Number(sum.checklist_pct ?? 0);
        const tiers = Array.isArray(sum.tiers) ? sum.tiers : [];
        const tierPills = tiers.map((tr) => {
          const bg = tr.done >= tr.total
            ? "rgba(16,185,129,0.16)"
            : (tr.is_current_band ? "rgba(56,189,248,0.18)" : (tr.tier === 5 ? "rgba(168,85,247,0.16)" : "rgba(30,41,59,0.75)"));
          const bdr = tr.done >= tr.total
            ? "rgba(52,211,153,0.45)"
            : (tr.is_current_band ? "rgba(56,189,248,0.65)" : (tr.tier === 5 ? "rgba(192,132,252,0.45)" : "rgba(148,163,184,0.28)"));
          const txt = tr.done >= tr.total ? "#6ee7b7" : (tr.is_current_band ? "#e0f2fe" : (tr.tier === 5 ? "#e9d5ff" : "#cbd5e1"));
          const mark = tr.done >= tr.total ? "✓" : (tr.is_current_band ? "★" : "");
          return `<button type="button" class="a3d-tier-pill" data-tier="${tr.tier}" data-bg="${bg}" title="Filter ${esc(tr.name)} (${tr.done}/${tr.total} done, ${tr.avg_pct}% progress)" style="flex:1;min-width:92px;padding:4px 6px;border-radius:7px;border:1px solid ${bdr};background:${bg};color:${txt};font-size:0.68rem;cursor:pointer;text-align:left;">
            <div style="display:flex;justify-content:space-between;font-weight:700;"><span>${mark ? mark + " " : ""}${esc(tr.code)}</span><span>${tr.avg_pct.toFixed(0)}%</span></div>
            <div style="font-size:0.64rem;opacity:0.86;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(tr.name)} (${tr.done}/${tr.total})</div>
          </button>`;
        }).join("");
        overallEl.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:5px;">
            <div style="display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;">
              <strong style="font-size:0.84rem;color:#f8fafc;">🎯 Overall Ascent Progress: <span style="color:#38bdf8;">${ovPct.toFixed(1)}%</span></strong>
              <span style="font-size:0.74rem;color:#6ee7b7;font-weight:700;">${tDone}/${tTot} Targets Completed (${tDonePct.toFixed(0)}%)</span>
            </div>
            <span style="font-size:0.72rem;color:#94a3b8;">Checklist Steps: <strong style="color:#e2e8f0;">${cDone}/${cTot} (${cPct.toFixed(0)}%)</strong> · Standing on <strong style="color:#7dd3fc;">L2 ★ Live Now</strong> (3 levels below Apex)</span>
          </div>
          <div style="height:8px;background:#020617;border-radius:999px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);margin-bottom:7px;">
            <div style="height:100%;width:${Math.max(2, Math.min(100, ovPct))}%;background:linear-gradient(90deg,#10b981,#38bdf8,#c084fc);transition:width 0.35s ease;"></div>
          </div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">${tierPills}</div>
        `;
        overallEl.querySelectorAll(".a3d-tier-pill").forEach((b) => {
          b.addEventListener("click", () => {
            const t = Number(b.dataset.tier);
            focusTier = focusTier === t ? null : t;
            if (focusTier !== null) {
              const firstOnTier = graph.nodes.find((n) => Number(n.tier) === focusTier);
              if (firstOnTier) selectedId = firstOnTier.id;
              focusAvenue = "all";
            }
            syncAvenuePills();
            renderCover(selectedId);
          });
        });
      }

      if (lbEl && Array.isArray(graph.leaderboard)) {
        lbEl.innerHTML = graph.leaderboard.map((b, idx) => {
          const medal = idx === 0 ? "🥇" : (idx === 1 ? "🥈" : (idx === 2 ? "🥉" : "⚡"));
          const bpct = b.brain_pct != null ? `${Number(b.brain_pct).toFixed(0)}%` : `${b.score} pts`;
          return `<div style="padding:5px 8px;border-radius:8px;background:rgba(15,23,42,0.85);border:1px solid ${b.color}55;font-size:0.71rem;">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:4px;">
              <strong style="color:${b.color};">${medal} ${esc(b.name)}</strong>
              <span style="color:#f8fafc;font-weight:800;">${bpct}</span>
            </div>
            ${b.current_level ? `<div style="color:#e2e8f0;font-size:0.67rem;margin-top:2px;">Now: <strong>${esc(b.current_level)}</strong> → <span style="color:#fde68a;">${esc(b.next_target || "")}</span></div>` : ""}
            <div style="color:#94a3b8;font-size:0.66rem;margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(b.metric)}</div>
          </div>`;
        }).join("");
      }

      if (avEl && Array.isArray(graph.focus_avenues)) {
        avEl.innerHTML = graph.focus_avenues.map((av) =>
          `<button type="button" class="a3d-av-pill" data-av="${esc(av.id)}" style="padding:3px 9px;border-radius:999px;border:1px solid rgba(148,163,184,0.28);background:rgba(15,23,42,0.85);color:#94a3b8;font-size:0.71rem;font-weight:600;cursor:pointer;">${esc(av.label)}</button>`
        ).join("");
        avEl.querySelectorAll(".a3d-av-pill").forEach((b) => {
          b.addEventListener("click", () => {
            focusTier = null;
            focusAvenue = b.dataset.av;
            if (focusAvenue !== "all") selectedId = focusAvenue;
            syncAvenuePills();
            renderCover(selectedId);
          });
        });
        syncAvenuePills();
      }
      renderCover(selectedId);
    }

    function project3D(x, y, z, W, H) {
      const cy = Math.cos(rotY), sy = Math.sin(rotY);
      const x1 = x * cy - z * sy;
      const z1 = x * sy + z * cy;
      const cx = Math.cos(rotX), sx = Math.sin(rotX);
      const y2 = y * cx - z1 * sx;
      const z2 = y * sx + z1 * cx;
      const dist = 4.4 / zoom;
      const persp = dist / Math.max(0.6, dist - z2);
      const scale = Math.min(W, H) * 0.36 * persp;
      return { sx: W * 0.5 + x1 * scale, sy: H * 0.52 - y2 * scale, z: z2, persp };
    }

    function nodeXYZ(n) {
      const rad = (Number(n.angle || 0) * Math.PI) / 180.0;
      const r = Number(n.radius || 0.8);
      const y = (Number(n.tier || 0) - 2.45) * 0.44;
      return { x: Math.cos(rad) * r, y, z: Math.sin(rad) * r };
    }

    function drawFrame() {
      rafId = requestAnimationFrame(drawFrame);
      if (!graph) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = canvas.clientWidth || 360;
      const ch = canvas.clientHeight || 350;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      animTime += 0.016;
      if (autoSpin && !dragging) rotY += 0.0042;

      // Draw translucent 3D altitude rings (Tier 0 .. Tier 5) + left-edge altimeter level tags
      const ringSpecs = [
        { tier: 0, r: 1.05, col: "rgba(52,211,153,0.16)",  lbl: "L0 BASE",      lblCol: "#6ee7b7" },
        { tier: 1, r: 0.96, col: "rgba(56,189,248,0.14)",  lbl: "L1 SKILLS",    lblCol: "#94a3b8" },
        { tier: 2, r: 0.85, col: "rgba(56,189,248,0.34)",  lbl: "L2 ★ NOW",     lblCol: "#7dd3fc" },
        { tier: 3, r: 0.72, col: "rgba(251,191,36,0.24)",  lbl: "L3 NEXT +1",   lblCol: "#fde68a" },
        { tier: 4, r: 0.56, col: "rgba(192,132,252,0.18)", lbl: "L4 FRONTIER",  lblCol: "#d8b4fe" },
        { tier: 5, r: 0.34, col: "rgba(216,180,254,0.36)", lbl: "L5 👑 APEX",   lblCol: "#f3e8ff" },
      ];
      for (const rs of ringSpecs) {
        const y = (rs.tier - 2.45) * 0.44;
        const isFocusTier = focusTier === rs.tier;
        ctx.beginPath();
        for (let k = 0; k <= 48; k++) {
          const a = (k / 48) * Math.PI * 2;
          const p = project3D(Math.cos(a) * rs.r, y, Math.sin(a) * rs.r, cw, ch);
          if (k === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.strokeStyle = isFocusTier ? "#ffffff" : rs.col;
        ctx.lineWidth = isFocusTier ? 2.2 : (rs.tier === 2 || rs.tier === 5 ? 1.6 : 1.0);
        ctx.stroke();

        // Altimeter label on left edge aligned with ring's vertical center
        const centerP = project3D(0, y, 0, cw, ch);
        ctx.font = `${rs.tier === 2 || rs.tier === 5 || isFocusTier ? "800" : "600"} 9px system-ui, sans-serif`;
        ctx.textAlign = "left";
        ctx.fillStyle = isFocusTier ? "#ffffff" : rs.lblCol;
        ctx.globalAlpha = focusTier !== null && !isFocusTier ? 0.35 : 0.9;
        ctx.fillText(rs.lbl, 8, centerP.sy + 3);
      }
      ctx.globalAlpha = 1.0;

      const highlightSet = getHighlightSet();
      const posMap = {};
      projected = [];
      for (const n of graph.nodes) {
        const xyz = nodeXYZ(n);
        const p = project3D(xyz.x, xyz.y, xyz.z, cw, ch);
        const item = { node: n, ...p, xyz };
        posMap[n.id] = item;
        projected.push(item);
      }

      // Draw directed 3D avenue edges + animated ascent pulses
      for (const e of graph.edges) {
        const a = posMap[e.from], b = posMap[e.to];
        if (!a || !b) continue;
        const onPath = !highlightSet || (highlightSet.has(e.from) && highlightSet.has(e.to));
        const stB = STATUS_COLORS[b.node.status] || STATUS_COLORS.active;
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.strokeStyle = onPath ? stB.fill : "rgba(100,116,139,0.16)";
        ctx.globalAlpha = onPath ? (highlightSet ? 0.85 : 0.42) : 0.14;
        ctx.lineWidth = onPath ? (highlightSet ? 2.1 : 1.25) : 0.8;
        ctx.stroke();
        if (onPath && (b.node.status === "active" || b.node.status === "summit" || b.node.status === "bottleneck")) {
          const t = (animTime * 0.45 + (e.from.length * 0.17)) % 1.0;
          const px = a.sx + (b.sx - a.sx) * t;
          const py = a.sy + (b.sy - a.sy) * t;
          ctx.beginPath();
          ctx.arc(px, py, 2.3, 0, Math.PI * 2);
          ctx.fillStyle = stB.fill;
          ctx.globalAlpha = 0.9;
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1.0;

      // Depth-sort nodes back-to-front
      projected.sort((u, v) => u.z - v.z);
      for (const item of projected) {
        const n = item.node;
        const st = STATUS_COLORS[n.status] || STATUS_COLORS.active;
        const onPath = !highlightSet || highlightSet.has(n.id);
        const isSel = n.id === selectedId;
        const baseR = (n.status === "summit" ? 10.5 : (n.tier === 2 ? 8.8 : 7.4)) * Math.max(0.72, Math.min(1.35, item.persp));
        item.hitR = baseR + 7;

        ctx.globalAlpha = onPath ? 1.0 : 0.18;

        // Pulsing halo for active/summit/selected nodes
        if (isSel || (onPath && (n.status === "active" || n.status === "summit" || n.status === "bottleneck"))) {
          const pulse = 1.0 + 0.22 * Math.sin(animTime * 3.2 + n.tier);
          ctx.beginPath();
          ctx.arc(item.sx, item.sy, baseR * (isSel ? 1.85 : 1.45) * pulse, 0, Math.PI * 2);
          ctx.fillStyle = st.glow;
          ctx.globalAlpha = onPath ? (isSel ? 0.42 : 0.22) : 0.05;
          ctx.fill();
          ctx.globalAlpha = onPath ? 1.0 : 0.18;
        }

        // Core glowing sphere
        const grad = ctx.createRadialGradient(item.sx - baseR * 0.3, item.sy - baseR * 0.3, 1, item.sx, item.sy, baseR);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.35, st.fill);
        grad.addColorStop(1, "#0f172a");
        ctx.beginPath();
        ctx.arc(item.sx, item.sy, baseR, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();

        // Live progress ring arc around node
        const pct = Math.max(0, Math.min(100, Number(n.pct || 0))) / 100.0;
        ctx.beginPath();
        ctx.arc(item.sx, item.sy, baseR + 2.8, -Math.PI / 2, -Math.PI / 2 + pct * Math.PI * 2);
        ctx.strokeStyle = isSel ? "#ffffff" : st.fill;
        ctx.lineWidth = isSel ? 2.4 : 1.7;
        ctx.stroke();

        // White dashed beacon ring for ★ Live Now nodes so "where we are" stands out immediately
        if (n.is_current && onPath) {
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(item.sx, item.sy, baseR + 6.0, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(255,255,255,0.82)";
          ctx.lineWidth = 1.25;
          ctx.stroke();
          ctx.restore();
        }

        // Label (always visible on foreground, summit, selected, or focused avenue)
        if (isSel || n.status === "summit" || (onPath && (highlightSet || item.z > -0.25))) {
          ctx.font = `${isSel || n.status === "summit" ? "700 10.5px" : "600 9.5px"} system-ui, sans-serif`;
          ctx.textAlign = "center";
          ctx.fillStyle = isSel ? "#ffffff" : st.text;
          ctx.fillText(n.short || n.label, item.sx, item.sy - baseR - 5);
        }
      }
      ctx.globalAlpha = 1.0;
    }

    canvas.addEventListener("pointerdown", (ev) => {
      dragging = true; moved = false;
      lastX = ev.clientX; lastY = ev.clientY;
      canvas.style.cursor = "grabbing";
      canvas.setPointerCapture(ev.pointerId);
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      const dx = ev.clientX - lastX, dy = ev.clientY - lastY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
      rotY += dx * 0.009;
      rotX = Math.max(-1.1, Math.min(1.1, rotX + dy * 0.009));
      lastX = ev.clientX; lastY = ev.clientY;
    });
    canvas.addEventListener("pointerup", (ev) => {
      dragging = false;
      canvas.style.cursor = "grab";
      if (!moved) {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
        // Hit test front-to-back
        for (let i = projected.length - 1; i >= 0; i--) {
          const it = projected[i];
          const d = Math.hypot(mx - it.sx, my - it.sy);
          if (d <= (it.hitR || 14)) {
            focusTier = null;
            selectedId = it.node.id;
            focusAvenue = selectedId;
            syncAvenuePills();
            renderCover(selectedId);
            break;
          }
        }
      }
    });
    canvas.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      zoom = Math.max(0.65, Math.min(1.85, zoom * (ev.deltaY > 0 ? 0.92 : 1.08)));
    }, { passive: false });

    spinBtn.addEventListener("click", () => {
      autoSpin = !autoSpin;
      spinBtn.textContent = autoSpin ? "⏸ Pause Spin" : "▶ Spin";
    });
    resetBtn.addEventListener("click", () => {
      rotY = 0.55; rotX = 0.34; zoom = 1.0;
      focusTier = null;
      focusAvenue = "all";
      selectedId = defaultSelected;
      syncAvenuePills();
      renderCover(selectedId);
    });

    async function loadGraph() {
      const urls = [primaryUrl, fallbackUrl].filter(Boolean);
      for (const u of urls) {
        try {
          const r = await fetch(u, { cache: "no-store" });
          if (!r.ok) continue;
          graph = await r.json();
          renderMeta();
          return;
        } catch (_) {}
      }
      hubBadge.textContent = "⚠ LocalGravity Hub Offline";
      hubBadge.style.color = "#fca5a5";
    }

    refreshBtn.addEventListener("click", loadGraph);
    loadGraph();
    const timer = setInterval(loadGraph, 25000);
    drawFrame();

    return { reload: loadGraph, destroy: () => { cancelAnimationFrame(rafId); clearInterval(timer); } };
  }

  global.mountAscent3D = mountAscent3D;
})(window);
