/* LocalGravity Special Frontier Ringtones & Multi-Channel Notification Center */
(function (global) {
  "use strict";

  const TONE_CATALOG = [
    { id: "cosmic_fanfare", label: "🌌 Cosmic Frontier Fanfare (Sci-Fi Chord)" },
    { id: "theorem_chime",  label: "📐 Millennium Theorem Chime (Crystal Bells)" },
    { id: "horizon_pulse",  label: "🕳️ Event Horizon Chirp (LIGO Gravitational Wave)" },
    { id: "sonar_ping",     label: "📡 Deep Lab Sonar Ping" },
    { id: "synth_aurora",   label: "✨ Aurora Harmonic Bells" },
    { id: "retro_levelup",  label: "🎮 Arcade Breakthrough Level-Up" },
    { id: "custom",         label: "🎵 Custom Uploaded Audio / URL" },
    { id: "silent",         label: "🔇 Silent (Visual / Vibrate Only)" },
  ];

  const CUSTOM_AUDIO_KEY = "lg_custom_ringtone_dataurl_v1";
  const SEEN_IDS_KEY = "lg_frontier_seen_ids_v1";

  let audioCtx = null;
  let prefs = null;
  let latestEvents = [];
  let seenIds = new Set();
  let initializedCursor = false;
  let unreadCount = 0;
  let pollTimer = null;
  let openTabCallback = null;

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function ensureAudioCtx() {
    const AC = global.AudioContext || global.webkitAudioContext;
    if (!AC) return null;
    if (!audioCtx) audioCtx = new AC();
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  // Unlock WebAudio cleanly on first user interaction (mobile & desktop browsers)
  ["pointerdown", "keydown", "touchstart"].forEach((evt) => {
    window.addEventListener(evt, () => {
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    }, { passive: true, once: false });
  });

  function playNote(ctx, freq, startOffset, duration, type, gainVal, endFreq) {
    const now = ctx.currentTime + startOffset;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type || "sine";
    osc.frequency.setValueAtTime(freq, now);
    if (endFreq && endFreq !== freq) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreq), now + duration);
    }
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(gainVal, now + Math.min(0.025, duration * 0.2));
    g.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + duration + 0.04);
  }

  function playRingtone(toneId, volumeOverride) {
    const vol = Math.max(0.05, Math.min(1.0, volumeOverride != null ? volumeOverride : Number((prefs && prefs.volume) ?? 0.85)));
    if (!toneId || toneId === "silent") return;

    if (toneId === "custom") {
      const customSrc = (prefs && prefs.custom_tone_url) || localStorage.getItem(CUSTOM_AUDIO_KEY) || "";
      if (customSrc) {
        try {
          const a = new Audio(customSrc);
          a.volume = vol;
          a.play().catch(() => {});
          return;
        } catch (_) {}
      }
      toneId = "cosmic_fanfare";
    }

    const ctx = ensureAudioCtx();
    if (!ctx) return;
    const v = 0.28 * vol;

    if (toneId === "cosmic_fanfare") {
      // Shimmering Lydian frontier arpeggio + warm harmonic chord
      const seq = [
        [523.25, 0.00, 0.26, "triangle", v],
        [659.25, 0.09, 0.28, "triangle", v],
        [783.99, 0.18, 0.30, "triangle", v],
        [987.77, 0.27, 0.42, "sine", v * 0.95],
        [1046.5, 0.36, 0.72, "sine", v * 1.05],
        [523.25, 0.36, 0.78, "sine", v * 0.55],
        [783.99, 0.36, 0.75, "sine", v * 0.45],
      ];
      seq.forEach(([f, s, d, t, gv]) => playNote(ctx, f, s, d, t, gv));
    } else if (toneId === "theorem_chime") {
      // Crystalline mathematical bell triad with pure octave shimmer
      const seq = [
        [659.25, 0.00, 0.45, "sine", v],
        [1318.5, 0.00, 0.30, "sine", v * 0.35],
        [880.00, 0.16, 0.48, "sine", v],
        [1174.66, 0.32, 0.65, "sine", v * 1.05],
        [1760.0, 0.32, 0.52, "sine", v * 0.4],
      ];
      seq.forEach(([f, s, d, t, gv]) => playNote(ctx, f, s, d, t, gv));
    } else if (toneId === "horizon_pulse") {
      // LIGO-style rising gravitational-wave chirp + deep ringdown bloom
      playNote(ctx, 110, 0.00, 0.48, "sine", v * 0.95, 580);
      playNote(ctx, 165, 0.05, 0.44, "triangle", v * 0.45, 870);
      playNote(ctx, 580, 0.46, 0.55, "sine", v * 0.85, 440);
      playNote(ctx, 880, 0.50, 0.65, "sine", v * 0.55, 880);
    } else if (toneId === "sonar_ping") {
      playNote(ctx, 1180, 0.00, 0.55, "sine", v);
      playNote(ctx, 1180, 0.34, 0.65, "sine", v * 0.65);
    } else if (toneId === "synth_aurora") {
      [587.33, 739.99, 880.0, 1174.66, 1479.98].forEach((f, i) => {
        playNote(ctx, f, i * 0.11, 0.65, "sine", v * 0.82);
        playNote(ctx, f * 2, i * 0.11, 0.32, "sine", v * 0.22);
      });
    } else if (toneId === "retro_levelup") {
      const notes = [523.25, 659.25, 783.99, 1046.5, 783.99, 1046.5];
      const times = [0.00, 0.08, 0.16, 0.24, 0.36, 0.44];
      const durs  = [0.09, 0.09, 0.09, 0.12, 0.09, 0.38];
      notes.forEach((f, i) => playNote(ctx, f, times[i], durs[i], "square", v * 0.55));
    }
  }

  function loadSeenIds() {
    try {
      const raw = JSON.parse(localStorage.getItem(SEEN_IDS_KEY) || "[]");
      if (Array.isArray(raw)) seenIds = new Set(raw.slice(-200));
    } catch (_) {}
  }

  function saveSeenIds() {
    try {
      localStorage.setItem(SEEN_IDS_KEY, JSON.stringify(Array.from(seenIds).slice(-200)));
    } catch (_) {}
  }

  function updateBellBadge() {
    const badge = document.getElementById("frontierBellBadge");
    if (!badge) return;
    if (unreadCount > 0) {
      badge.textContent = unreadCount > 9 ? "9+" : String(unreadCount);
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }
  }

  function showFrontierToast(ev) {
    let stack = document.getElementById("frontierToastStack");
    if (!stack) {
      stack = document.createElement("div");
      stack.id = "frontierToastStack";
      stack.style.cssText =
        "position:fixed;top:56px;right:14px;z-index:9999;display:flex;flex-direction:column;gap:8px;max-width:min(360px,92vw);pointer-events:none;";
      document.body.appendChild(stack);
    }
    const accent =
      ev.kind === "math_proof" ? "#38bdf8" : (ev.kind === "horizon_discovery" ? "#c084fc" : "#4ade80");
    const card = document.createElement("div");
    card.style.cssText =
      `pointer-events:auto;background:linear-gradient(145deg,rgba(11,17,32,0.97),rgba(17,24,39,0.96));` +
      `border:1px solid ${accent};box-shadow:0 12px 32px rgba(0,0,0,0.65),0 0 18px ${accent}33;` +
      `border-radius:12px;padding:10px 12px;color:#f8fafc;cursor:pointer;animation:fadeIn 0.2s ease;`;
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:3px;">
        <span style="font-size:11px;font-weight:800;color:${accent};letter-spacing:0.04em;">${esc(ev.badge || "FRONTIER FIND")}</span>
        <button type="button" class="ft-close" style="background:none;border:none;color:#94a3b8;cursor:pointer;font-size:13px;padding:0 4px;">✕</button>
      </div>
      <div style="font-size:13px;font-weight:700;line-height:1.3;margin-bottom:3px;">${esc(ev.title)}</div>
      <div style="font-size:11.5px;color:#94a3b8;line-height:1.35;">${esc(ev.brain || "")} · ${esc((ev.summary || "").slice(0, 110))}</div>
    `;
    card.addEventListener("click", (e) => {
      if (e.target.closest(".ft-close")) {
        card.remove();
        return;
      }
      if (openTabCallback && ev.tab) openTabCallback(ev.tab);
      card.remove();
    });
    stack.appendChild(card);
    setTimeout(() => { if (card.parentNode) card.remove(); }, 11000);
  }

  async function fireBrowserNotification(ev) {
    if (!("Notification" in global) || Notification.permission !== "granted") return;
    const title = `${ev.badge || "Frontier Find"} — ${ev.brain || "LocalGravity"}`;
    const body = `${ev.title}\n${(ev.summary || "").slice(0, 140)}`;
    try {
      if (navigator.serviceWorker && navigator.serviceWorker.ready) {
        const reg = await navigator.serviceWorker.ready;
        if (reg && reg.showNotification) {
          await reg.showNotification(title, {
            body,
            icon: "/static/icon-192.png",
            badge: "/static/icon-192.png",
            tag: ev.id,
            vibrate: [180, 70, 180, 70, 320],
            data: { tab: ev.tab || "science", id: ev.id },
          });
          return;
        }
      }
    } catch (_) {}
    try {
      const n = new Notification(title, { body, icon: "/static/icon-192.png", tag: ev.id });
      n.onclick = () => {
        window.focus();
        if (openTabCallback && ev.tab) openTabCallback(ev.tab);
      };
    } catch (_) {}
  }

  async function triggerAlert(ev, isTest) {
    const p = prefs || {};
    if (!isTest) {
      if (p.enabled === false) return;
      if (ev.kind === "frontier_science" && p.notify_science_frontier === false) return;
      if (ev.kind === "math_proof" && p.notify_math_proof === false) return;
      if (ev.kind === "horizon_discovery" && p.notify_horizon === false) return;
    }

    const toneId = (p.tones && p.tones[ev.kind]) || (ev.kind === "math_proof" ? "theorem_chime" : (ev.kind === "horizon_discovery" ? "horizon_pulse" : "cosmic_fanfare"));
    playRingtone(toneId, p.volume);

    if (p.vibrate !== false && navigator.vibrate) {
      try { navigator.vibrate([180, 70, 180, 70, 320]); } catch (_) {}
    }
    if (p.toast_banner !== false) {
      showFrontierToast(ev);
    }
    if (p.browser_push !== false) {
      fireBrowserNotification(ev);
    }
    if (!isTest && p.ntfy_enabled && p.ntfy_topic) {
      fetch("/api/alerts/ntfy", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: `${ev.badge || "Frontier Find"}: ${ev.brain || "LocalGravity"}`,
          message: `${ev.title}\n${ev.summary || ""}`,
          topic: p.ntfy_topic,
          tags: ev.kind === "math_proof" ? "triangular_ruler,trophy" : "sparkles,microscope",
        }),
      }).catch(() => {});
    }
  }

  async function pollFrontierAlerts() {
    try {
      const r = await fetch("/api/alerts/frontier?limit=25", { cache: "no-store" });
      if (!r.ok) return;
      const data = await r.json();
      if (data.prefs && !prefs) prefs = data.prefs;
      const evs = Array.isArray(data.events) ? data.events : [];
      latestEvents = evs;

      if (!initializedCursor) {
        // First load after page open: record existing IDs without spamming historical chimes
        evs.forEach((e) => seenIds.add(e.id));
        saveSeenIds();
        initializedCursor = true;
      } else {
        const fresh = evs.filter((e) => !seenIds.has(e.id));
        if (fresh.length) {
          fresh.forEach((e) => seenIds.add(e.id));
          saveSeenIds();
          unreadCount += fresh.length;
          updateBellBadge();
          // Trigger ringtone & notification for the newest fresh find
          triggerAlert(fresh[0], false);
        }
      }
      renderAlertsModalFeed();
    } catch (_) {}
  }

  function renderToneOptions(selected) {
    return TONE_CATALOG.map((t) =>
      `<option value="${esc(t.id)}"${t.id === selected ? " selected" : ""}>${esc(t.label)}</option>`
    ).join("");
  }

  function renderAlertsModalFeed() {
    const feed = document.getElementById("frontierAlertsFeed");
    if (!feed) return;
    if (!latestEvents.length) {
      feed.innerHTML = `<div class="muted small" style="padding:10px;text-align:center;">No frontier finds recorded yet.</div>`;
      return;
    }
    feed.innerHTML = latestEvents.slice(0, 18).map((ev) => {
      const col = ev.kind === "math_proof" ? "#38bdf8" : (ev.kind === "horizon_discovery" ? "#c084fc" : "#4ade80");
      const when = ev.ts ? new Date(ev.ts * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      return `
        <div class="fa-feed-row" data-tab="${esc(ev.tab || "science")}" style="padding:8px 10px;border-radius:8px;background:rgba(15,23,42,0.8);border:1px solid ${col}44;cursor:pointer;margin-bottom:6px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:2px;">
            <span style="font-size:11px;font-weight:800;color:${col};">${esc(ev.badge)}</span>
            <span style="font-size:11px;color:#94a3b8;">${esc(ev.brain)} · ${esc(when)}</span>
          </div>
          <div style="font-size:12.5px;font-weight:700;color:#f8fafc;">${esc(ev.title)}</div>
          <div style="font-size:11.5px;color:#94a3b8;margin-top:2px;">${esc((ev.summary || "").slice(0, 130))}</div>
        </div>
      `;
    }).join("");
    feed.querySelectorAll(".fa-feed-row").forEach((el) => {
      el.addEventListener("click", () => {
        closeAlertsModal();
        if (openTabCallback && el.dataset.tab) openTabCallback(el.dataset.tab);
      });
    });
  }

  function renderAlertsModal() {
    let modal = document.getElementById("frontierAlertsModal");
    if (!modal) {
      modal = document.createElement("div");
      modal.id = "frontierAlertsModal";
      modal.className = "modal-backdrop hidden";
      document.body.appendChild(modal);
    }
    const p = prefs || {};
    const tones = p.tones || {};
    const perm = ("Notification" in global) ? Notification.permission : "unsupported";
    const hasCustom = Boolean(p.custom_tone_url || localStorage.getItem(CUSTOM_AUDIO_KEY));

    modal.innerHTML = `
      <div class="modal" style="max-width:620px;">
        <div class="modal-header">
          <div>
            <h2>🔔 Frontier Find Ringtones &amp; Notifications</h2>
            <p class="muted small">Special chimes, PWA push alerts, phone haptics &amp; ntfy for new ScienceBot, MathWhiz &amp; HorizonBot breakthroughs.</p>
          </div>
          <button class="icon-btn" id="closeAlertsModalBtn">✕</button>
        </div>
        <div class="modal-body" style="gap:12px;">
          <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px;border-radius:10px;background:rgba(15,23,42,0.85);border:1px solid rgba(56,189,248,0.3);">
            <label class="checkbox-label" style="margin:0;">
              <input type="checkbox" id="faEnabledChk" ${p.enabled !== false ? "checked" : ""} />
              <strong>Enable Live Frontier Alerts</strong>
            </label>
            <div style="display:flex;align-items:center;gap:6px;margin-left:auto;">
              <span class="small muted">Volume</span>
              <input type="range" id="faVolumeRange" min="0.1" max="1" step="0.05" value="${Number(p.volume ?? 0.85)}" style="width:95px;" />
            </div>
            <button type="button" class="btn-primary" id="faTestAllBtn" style="padding:5px 11px;font-size:12px;">🔔 Test Frontier Alert</button>
          </div>

          <div class="section-divider" style="margin-top:2px;">Special Ringtones Per Breakthrough Type</div>
          <div style="display:grid;gap:8px;">
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <label class="checkbox-label" style="min-width:175px;margin:0;"><input type="checkbox" id="faNotifySci" ${p.notify_science_frontier !== false ? "checked" : ""} /> <span style="color:#4ade80;font-weight:700;">🧬 ScienceBot Frontier</span></label>
              <select id="faToneSci" style="flex:1;min-width:180px;">${renderToneOptions(tones.frontier_science || "cosmic_fanfare")}</select>
              <button type="button" class="mini-btn" data-test-tone="frontier_science">▶ Play</button>
            </div>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <label class="checkbox-label" style="min-width:175px;margin:0;"><input type="checkbox" id="faNotifyMath" ${p.notify_math_proof !== false ? "checked" : ""} /> <span style="color:#38bdf8;font-weight:700;">📐 MathWhiz Lean Proof</span></label>
              <select id="faToneMath" style="flex:1;min-width:180px;">${renderToneOptions(tones.math_proof || "theorem_chime")}</select>
              <button type="button" class="mini-btn" data-test-tone="math_proof">▶ Play</button>
            </div>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <label class="checkbox-label" style="min-width:175px;margin:0;"><input type="checkbox" id="faNotifyBh" ${p.notify_horizon !== false ? "checked" : ""} /> <span style="color:#c084fc;font-weight:700;">🕳️ HorizonBot Black Hole</span></label>
              <select id="faToneBh" style="flex:1;min-width:180px;">${renderToneOptions(tones.horizon_discovery || "horizon_pulse")}</select>
              <button type="button" class="mini-btn" data-test-tone="horizon_discovery">▶ Play</button>
            </div>
          </div>

          <div style="padding:8px 10px;border-radius:8px;background:rgba(15,23,42,0.65);border:1px solid rgba(148,163,184,0.2);display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <span class="small muted">Custom Ringtone (.mp3/.wav):</span>
            <input type="file" id="faCustomFile" accept="audio/*" style="font-size:11.5px;max-width:210px;" />
            <span class="small" id="faCustomStatus" style="color:${hasCustom ? "#6ee7b7" : "#94a3b8"};">${hasCustom ? "✓ Custom tone loaded" : "Optional"}</span>
          </div>

          <div class="section-divider">Notification Channels &amp; Possibilities</div>
          <div style="display:grid;gap:7px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <label class="checkbox-label" style="margin:0;"><input type="checkbox" id="faBrowserPush" ${p.browser_push !== false ? "checked" : ""} /> <span><strong>Browser / Phone PWA Push Notification</strong> (status: <code>${esc(perm)}</code>)</span></label>
              <button type="button" class="mini-btn" id="faReqPermBtn">Enable Push</button>
            </div>
            <label class="checkbox-label" style="margin:0;"><input type="checkbox" id="faVibrate" ${p.vibrate !== false ? "checked" : ""} /> <span><strong>Phone Haptic Vibration</strong> (distinct frontier pulse pattern on Android/PWA)</span></label>
            <label class="checkbox-label" style="margin:0;"><input type="checkbox" id="faToast" ${p.toast_banner !== false ? "checked" : ""} /> <span><strong>Floating In-App Alert Banner</strong> (click banner to jump straight to discovery)</span></label>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <label class="checkbox-label" style="margin:0;"><input type="checkbox" id="faNtfyEnabled" ${p.ntfy_enabled ? "checked" : ""} /> <span><strong>ntfy Remote Phone Push</strong> (rings phone even when tab is closed)</span></label>
              <input type="text" id="faNtfyTopic" value="${esc(p.ntfy_topic || "sidequestai-lamont-8793")}" placeholder="ntfy topic" style="width:185px;padding:4px 8px;border-radius:6px;background:var(--bg-0);color:var(--text);border:1px solid var(--border-strong);font-size:12px;" />
              <button type="button" class="mini-btn" id="faTestNtfyBtn">Send Test</button>
            </div>
          </div>

          <div class="section-divider">Recent Verified Frontier Finds &amp; Proofs</div>
          <div id="frontierAlertsFeed" style="max-height:220px;overflow-y:auto;"></div>
        </div>
        <div class="modal-footer">
          <button class="btn-secondary" id="faCancelBtn">Close</button>
          <button class="btn-primary" id="faSaveBtn">Save Alert Preferences</button>
        </div>
      </div>
    `;

    modal.querySelector("#closeAlertsModalBtn").onclick = closeAlertsModal;
    modal.querySelector("#faCancelBtn").onclick = closeAlertsModal;
    modal.addEventListener("click", (e) => { if (e.target === modal) closeAlertsModal(); });

    modal.querySelectorAll("[data-test-tone]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.testTone;
        const selId = k === "math_proof" ? "faToneMath" : (k === "horizon_discovery" ? "faToneBh" : "faToneSci");
        const chosen = modal.querySelector("#" + selId).value;
        const vol = Number(modal.querySelector("#faVolumeRange").value || 0.85);
        playRingtone(chosen, vol);
      });
    });

    modal.querySelector("#faTestAllBtn").onclick = () => {
      const chosen = modal.querySelector("#faToneSci").value;
      const vol = Number(modal.querySelector("#faVolumeRange").value || 0.85);
      if (prefs) { prefs.tones = prefs.tones || {}; prefs.tones.frontier_science = chosen; prefs.volume = vol; }
      triggerAlert({
        id: "test:" + Date.now(),
        kind: "frontier_science",
        badge: "★ TEST FRONTIER FIND",
        brain: "ScienceBot Mk9",
        title: "Simulated Frontier Breakthrough Alert!",
        summary: "Your special ringtone, banner & notification channels are armed and ready.",
        tab: "science",
      }, true);
    };

    modal.querySelector("#faReqPermBtn").onclick = async () => {
      if (!("Notification" in global)) return;
      const res = await Notification.requestPermission();
      renderAlertsModal();
      if (res === "granted") {
        fireBrowserNotification({
          id: "perm:" + Date.now(),
          badge: "🔔 ALERTS ARMED",
          brain: "LocalGravity",
          title: "Frontier Push Notifications Enabled!",
          summary: "You'll be notified the instant ScienceBot, MathWhiz, or HorizonBot hits a breakthrough.",
          tab: "ascent",
        });
      }
    };

    modal.querySelector("#faTestNtfyBtn").onclick = async () => {
      const topic = modal.querySelector("#faNtfyTopic").value.trim();
      const btn = modal.querySelector("#faTestNtfyBtn");
      btn.textContent = "Sending…";
      try {
        const r = await fetch("/api/alerts/ntfy", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: "LocalGravity Frontier Ringtone Test",
            message: "Remote ntfy phone alerts from LocalGravity are connected!",
            topic,
          }),
        });
        const d = await r.json();
        btn.textContent = d.ok ? "✓ Sent!" : "Failed";
      } catch (_) {
        btn.textContent = "Failed";
      }
      setTimeout(() => { btn.textContent = "Send Test"; }, 2200);
    };

    modal.querySelector("#faCustomFile").onchange = (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          localStorage.setItem(CUSTOM_AUDIO_KEY, String(reader.result || ""));
          modal.querySelector("#faCustomStatus").textContent = "✓ Loaded: " + file.name;
          modal.querySelector("#faCustomStatus").style.color = "#6ee7b7";
        } catch (_) {
          modal.querySelector("#faCustomStatus").textContent = "File too large for local storage (<2MB)";
          modal.querySelector("#faCustomStatus").style.color = "#fca5a5";
        }
      };
      reader.readAsDataURL(file);
    };

    modal.querySelector("#faSaveBtn").onclick = async () => {
      const updated = {
        enabled: modal.querySelector("#faEnabledChk").checked,
        volume: Number(modal.querySelector("#faVolumeRange").value || 0.85),
        tones: {
          frontier_science: modal.querySelector("#faToneSci").value,
          math_proof: modal.querySelector("#faToneMath").value,
          horizon_discovery: modal.querySelector("#faToneBh").value,
        },
        notify_science_frontier: modal.querySelector("#faNotifySci").checked,
        notify_math_proof: modal.querySelector("#faNotifyMath").checked,
        notify_horizon: modal.querySelector("#faNotifyBh").checked,
        browser_push: modal.querySelector("#faBrowserPush").checked,
        vibrate: modal.querySelector("#faVibrate").checked,
        toast_banner: modal.querySelector("#faToast").checked,
        ntfy_enabled: modal.querySelector("#faNtfyEnabled").checked,
        ntfy_topic: modal.querySelector("#faNtfyTopic").value.trim(),
      };
      try {
        const r = await fetch("/api/alerts/prefs", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(updated),
        });
        if (r.ok) prefs = await r.json();
      } catch (_) {
        prefs = Object.assign({}, prefs || {}, updated);
      }
      closeAlertsModal();
    };

    renderAlertsModalFeed();
  }

  function openAlertsModal() {
    unreadCount = 0;
    updateBellBadge();
    renderAlertsModal();
    const modal = document.getElementById("frontierAlertsModal");
    if (modal) modal.classList.remove("hidden");
  }

  function closeAlertsModal() {
    const modal = document.getElementById("frontierAlertsModal");
    if (modal) modal.classList.add("hidden");
  }

  async function initFrontierNotifications(opts) {
    opts = opts || {};
    openTabCallback = opts.onOpenTab || null;
    loadSeenIds();
    try {
      const r = await fetch("/api/alerts/prefs", { cache: "no-store" });
      if (r.ok) prefs = await r.json();
    } catch (_) {}

    const bellBtn = document.getElementById("frontierBellBtn");
    if (bellBtn) bellBtn.addEventListener("click", openAlertsModal);

    if (navigator.serviceWorker) {
      navigator.serviceWorker.addEventListener("message", (ev) => {
        if (ev.data && ev.data.type === "lg_open_tab" && openTabCallback) {
          openTabCallback(ev.data.tab);
        }
      });
    }

    await pollFrontierAlerts();
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(pollFrontierAlerts, 15000);
  }

  global.LocalGravityAlerts = {
    init: initFrontierNotifications,
    openModal: openAlertsModal,
    playRingtone,
    pollNow: pollFrontierAlerts,
  };
})(window);
