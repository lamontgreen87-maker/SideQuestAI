/**
 * LocalGravity frontend — Self-hosted Antigravity clone + Full Windows PC Remote over Tailscale.
 */
(function () {
  const { escapeHtml, renderMarkdown, renderDiffHtml, enhanceContainer } = window.LGMarkdown;

  const state = {
    authenticated: false,
    conversations: [],
    activeConvId: null,
    activeConv: null,
    messages: [],
    artifacts: [],
    activeArtifactId: null,
    artifactRawMode: false,
    pendingArtifactApproval: null,
    diffs: [],
    settings: {},
    providerStatus: null,
    tailscale: null,
    presets: [],
    tips: [],
    planMode: false,
    streaming: false,
    openFilePath: null,
    defaultWorkspace: "",
    screenMeta: null, // { screen_width, screen_height, url, filename }
    autoScreenTimer: null,
    pendingImages: [], // [{ url, filename }]
    artifactComments: {}, // { [artifactId]: { [sectionId]: [{ label, text }] } }
    fs: {
      active: false,
      mode: "sling", // "sling" (trackpad + inertia) | "direct" (tap exact spot)
      dragging: false,
      sensitivity: 1.6,
      qualityPreset: "hd", // "hd" (1920/82) | "ultra" (native/92) | "fast" (1280/65)
      screenW: 1920,
      screenH: 1080,
      curX: 960,
      curY: 540,
      vx: 0,
      vy: 0,
      flingRaf: null,
      moveTimer: null,
      moveDirty: false,
      moveInFlight: false,
      touchActive: false,
      lastMoveSentAt: 0,
      cursorPollTimer: null,
      kbOpen: false,
      mods: { ctrl: false, alt: false, shift: false, win: false },
      caps: false,
      drawerText: "",
      drawerDraftMode: false, // false = live send + preview, true = compose in drawer then Send
      autocorrect: true,
      lastSwipedLen: 0, // length of last inserted swiped word (for 1-tap suggestion swap)
      lastAutoUndo: null, // { raw, fixed, suffix } for 1-tap undo chip
      toastTimer: null,
    },
    gamepad: {
      enabled: true,
      mode: "auto", // auto | xinput | ds4 | desktop | wasd
      mapProfile: localStorage.getItem("lg_gp_map_profile") || "auto", // auto | standard | android_backbone | ps_raw | custom
      customMaps: JSON.parse(localStorage.getItem("lg_gp_custom_maps") || "{}"),
      calibrating: false,
      calibStep: 0,
      calibDraft: {},
      calibWaitRelease: false,
      calibBaseAxes: [],
      connected: false,
      name: "",
      xinputReady: false,
      activeBackend: "desktop",
      inFlight: false,
      lastSig: "",
      lastSendAt: 0,
      rafId: null,
    },
  };

  const $ = (id) => document.getElementById(id);

  // ---- API Helpers ----
  async function api(path, opts = {}) {
    const res = await fetch(path, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    if (res.status === 401 && !path.startsWith("/api/auth/")) {
      showAuthGate();
      throw new Error("Authentication required");
    }
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const j = await res.json();
        if (j.detail) detail = j.detail;
      } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  function showAuthGate() {
    state.authenticated = false;
    $("authGate").classList.remove("hidden");
    setTimeout(() => $("passcodeInput").focus(), 50);
  }

  function hideAuthGate() {
    state.authenticated = true;
    $("authGate").classList.add("hidden");
    $("authError").classList.add("hidden");
  }

  // ---- Initialization ----
  async function init() {
    bindEvents();
    const authStatus = await api("/api/auth/status");
    if (!authStatus.authenticated) {
      showAuthGate();
      return;
    }
    hideAuthGate();
    await bootstrapApp();
  }

  async function bootstrapApp() {
    const [health, settings, presetData] = await Promise.all([
      api("/api/health"),
      api("/api/settings"),
      api("/api/presets"),
    ]);
    state.defaultWorkspace = health.default_workspace;
    state.settings = settings;
    state.presets = presetData.presets || [];
    state.tips = presetData.tips || [];

    updateApprovalModeButton();
    updateCpuOnlyButton();
    renderPresetsInModal();

    await refreshProviderStatus();
    await loadConversations();

    if (state.conversations.length === 0) {
      await createNewConversation(state.defaultWorkspace);
    } else {
      await selectConversation(state.conversations[0].id);
    }

    setInterval(() => {
      if (state.authenticated) refreshProviderStatus();
    }, 20000);

    // Initialize Frontier Find Ringtones & Multi-Channel Notifications
    if (window.LocalGravityAlerts && typeof window.LocalGravityAlerts.init === "function") {
      window.LocalGravityAlerts.init({
        onOpenTab: (tab) => {
          switchInspectorTab(tab);
          $("inspector").classList.add("open");
          syncMobileNav(tab);
        },
      });
    }

    // Deep-link from PWA notification click (`/?tab=science`, `/?tab=mathbot`, etc.)
    const urlTab = new URLSearchParams(window.location.search).get("tab");
    if (urlTab) {
      switchInspectorTab(urlTab);
      $("inspector").classList.add("open");
      syncMobileNav(urlTab);
    }
  }

  // ---- Provider & Settings ----
  async function refreshProviderStatus() {
    try {
      const status = await api("/api/provider/status");
      state.providerStatus = status;
      const dot = $("providerDot");
      const text = $("providerStatusText");
      dot.classList.remove("online", "offline");

      if (status.reachable) {
        dot.classList.add("online");
        const count = (status.models || []).length;
        text.textContent = `${status.provider.toUpperCase()} online (${count} models)`;
      } else {
        dot.classList.add("offline");
        text.textContent = `${status.provider.toUpperCase()} offline`;
      }

      const vram = Number(status.vram_used_gb || 0);
      const vramLabel = status.reachable
        ? vram > 0
          ? `${vram.toFixed(1)} / 16 GB`
          : `Idle / 16 GB`
        : `Offline`;
      $("vramText").textContent = vramLabel;
      $("teleVram").textContent = vramLabel;

      const sel = $("quickModelSelect");
      const current = state.settings.model || "";
      const ids = (status.models || []).map((m) => m.id).filter(Boolean);
      if (current && !ids.includes(current)) ids.unshift(current);
      if (ids.length === 0) ids.push("qwen2.5-coder:14b");
      sel.innerHTML = ids
        .map((id) => {
          const label =
            id === "navi-agent"
              ? "✨ Navi · Multi-Brain Head"
              : id === "lawrence-agent"
              ? "⚡ Lawrence 4-Brain Agent"
              : id;
          return `<option value="${escapeHtml(id)}" ${id === current ? "selected" : ""}>${escapeHtml(label)}</option>`;
        })
        .join("");
      refreshClusterStatus();
    } catch {
      $("providerDot").classList.add("offline");
      $("providerStatusText").textContent = "Provider check failed";
    }
  }

  function updateApprovalModeButton() {
    const mode = state.settings.approval_mode || "ask_commands";
    const btn = $("approvalModeBtn");
    btn.classList.remove("auto");
    if (mode === "auto") {
      btn.textContent = "Auto-Approve";
      btn.classList.add("auto");
    } else if (mode === "ask_all") {
      btn.textContent = "Ask All";
    } else {
      btn.textContent = "Ask Commands";
    }
  }

  function updateCpuOnlyButton() {
    const btn = $("cpuOnlyBtn");
    if (!btn) return;
    const cpu = Boolean(state.settings.cpu_only);
    btn.textContent = cpu ? "CPU Safe" : "GPU";
    btn.classList.toggle("auto", cpu);
  }

  // ---- Conversations ----
  async function loadConversations() {
    state.conversations = await api("/api/conversations");
    renderConversationList();
  }

  function renderConversationList() {
    const list = $("convList");
    list.innerHTML = state.conversations
      .map(
        (c) => `
        <div class="conv-item ${c.id === state.activeConvId ? "active" : ""}" data-conv-id="${c.id}">
          <span class="conv-item-title">${escapeHtml(c.title)}</span>
          <button class="conv-del-btn" data-del-conv="${c.id}" title="Delete">✕</button>
        </div>`
      )
      .join("");
  }

  async function createNewConversation(workspacePath) {
    const ws = workspacePath || (state.activeConv && state.activeConv.workspace_path) || state.defaultWorkspace;
    const conv = await api("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ workspace_path: ws }),
    });
    await loadConversations();
    await selectConversation(conv.id);
    $("sidebar").classList.remove("open");
  }

  async function selectConversation(convId) {
    const data = await api(`/api/conversations/${convId}`);
    state.activeConvId = convId;
    state.activeConv = data.conversation;
    state.messages = data.messages || [];
    state.artifacts = data.artifacts || [];
    state.pendingArtifactApproval = null;

    state.diffs = [];
    for (const m of state.messages) {
      if (m.role === "tool" && m.metadata && m.metadata.diff) {
        state.diffs.push({ path: m.metadata.path || m.tool_name, diff: m.metadata.diff });
      }
    }

    $("convTitle").textContent = state.activeConv.title;
    $("workspacePathLabel").textContent = state.activeConv.workspace_path;
    $("workspacePathLabel").title = state.activeConv.workspace_path;

    renderConversationList();
    renderSteps(state.activeConv.steps || []);
    setFocus(state.activeConv.focus || "");
    renderChatMessages();
    renderArtifacts();
    renderDiffs();
    loadFileTree();
    loadGitStatus();
  }

  // ---- Focus & Live Steps Checklist ----
  function setFocus(text) {
    const pill = $("focusPill");
    if (text && text.trim()) {
      $("focusText").textContent = text;
      pill.classList.remove("hidden");
    } else {
      pill.classList.add("hidden");
    }
  }

  function renderSteps(steps) {
    const bar = $("stepsBar");
    if (!steps || steps.length === 0) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    const done = steps.filter((s) => s.status === "done").length;
    const pct = Math.round((done / steps.length) * 100);
    $("stepsCount").textContent = `${done}/${steps.length}`;
    $("stepsProgressFill").style.width = `${pct}%`;

    const iconMap = { done: "✓", in_progress: "◌", pending: "○", skipped: "–", failed: "✕" };
    $("stepsList").innerHTML = steps
      .map(
        (s) => `
        <li class="step-item ${escapeHtml(s.status)}">
          <span class="step-badge">${iconMap[s.status] || "○"}</span>
          <span>${escapeHtml(s.title)}</span>
        </li>`
      )
      .join("");
  }

  // ---- Chat Stream Rendering ----
  function renderChatMessages() {
    const stream = $("chatStream");
    const empty = $("emptyState");
    Array.from(stream.children).forEach((el) => {
      if (el.id !== "emptyState") el.remove();
    });

    if (state.messages.length === 0) {
      empty.classList.remove("hidden");
      return;
    }
    empty.classList.add("hidden");

    for (const msg of state.messages) {
      if (msg.role === "user") appendUserMessage(msg);
      else if (msg.role === "assistant") appendAssistantMessage(msg);
      else if (msg.role === "tool") appendToolResultCard(msg.tool_call_id, msg.tool_name, msg.content, msg.metadata || {});
    }
    scrollChatToBottom();
  }

  function appendUserMessage(msg) {
    $("emptyState").classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row";
    const isPlan = msg.metadata && msg.metadata.plan_mode;
    const isFeedback = msg.metadata && msg.metadata.artifact_feedback;
    const imgs = (msg.metadata && msg.metadata.images) || [];
    const badge = isFeedback
      ? `<div class="msg-user-meta">Artifact Review</div>`
      : isPlan
      ? `<div class="msg-user-meta">Plan Mode</div>`
      : "";
    const imgsHtml = imgs.length
      ? `<div class="msg-user-images">${imgs
          .map(
            (im) =>
              `<a href="${escapeHtml(im.url)}" target="_blank"><img src="${escapeHtml(im.url)}" alt="${escapeHtml(im.filename || "attached image")}" /></a>`
          )
          .join("")}</div>`
      : "";
    row.innerHTML = `<div class="msg-user">${badge}${imgsHtml}${escapeHtml(msg.content)}</div>`;
    $("chatStream").appendChild(row);
  }

  function appendAssistantMessage(msg) {
    const row = document.createElement("div");
    row.className = "msg-row msg-assistant";

    if (msg.thought && msg.thought.trim()) {
      const sec = msg.metadata && msg.metadata.elapsed_sec ? ` (${msg.metadata.elapsed_sec}s)` : "";
      row.innerHTML += `
        <details class="thought-box">
          <summary>Thought process${sec}</summary>
          <div class="thought-content">${escapeHtml(msg.thought)}</div>
        </details>`;
    }

    if (msg.content && msg.content.trim()) {
      const body = document.createElement("div");
      body.className = "markdown-body";
      body.innerHTML = renderMarkdown(msg.content);
      row.appendChild(body);
      enhanceContainer(body);
    }

    const metrics = msg.metadata && msg.metadata.metrics;
    if (metrics && (metrics.tokens_per_sec || metrics.completion_tokens)) {
      const parts = [];
      if (metrics.tokens_per_sec) parts.push(`${metrics.tokens_per_sec} tok/s`);
      if (metrics.completion_tokens) parts.push(`${metrics.completion_tokens} tok`);
      if (msg.metadata.elapsed_sec) parts.push(`${msg.metadata.elapsed_sec}s`);
      const foot = document.createElement("div");
      foot.className = "msg-footer";
      foot.textContent = parts.join(" · ");
      row.appendChild(foot);
    }

    $("chatStream").appendChild(row);
  }

  async function refreshClusterStatus() {
    try {
      const st = await api("/api/cluster/status");
      const setChip = (id, text, online) => {
        const el = $(id);
        if (!el) return;
        el.textContent = text;
        el.classList.toggle("online", Boolean(online));
      };
      const law = st.lawrence || {};
      const sci = st.sciencebot || {};
      const cb = st.codebot || {};
      const mw = st.mathbot || {};
      setChip("chipLawrence", `🧠 Lawrence${law.online ? " · Live" : ""}`, law.online);
      setChip("chipScienceBot", `🧬 ${sci.generation || "Mk8"}${sci.verified ? ` · ${sci.verified} ok` : ""}`, sci.online || sci.in_vram);
      setChip("chipCodeBot", `💻 CodeBot${cb.in_vram ? " · Hot" : ""}`, cb.online || cb.in_vram);
      setChip("chipMathBot", `📐 MathBot${mw.lean4_verified ? ` · ${mw.lean4_verified.toLocaleString()} Lean` : ""}`, mw.online);
    } catch {}
  }

  function clearTurnQueueTimer(row) {
    if (!row) return;
    if (row._queueTimer) {
      clearInterval(row._queueTimer);
      row._queueTimer = null;
    }
    const pill = row.querySelector(".queue-thinking-pill");
    if (pill) pill.classList.add("hidden");
  }

  function createStreamingAssistantNode(turnId) {
    $("emptyState").classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row msg-assistant";
    row.dataset.turnId = turnId;
    row.innerHTML = `
      <div class="queue-thinking-pill" role="status" aria-live="polite">
        <span class="think-orbit" aria-hidden="true"></span>
        <span class="queue-thinking-label">Filtering through GPU queue…</span>
        <span class="queue-thinking-timer">0s</span>
      </div>
      <details class="thought-box hidden" open>
        <summary>Thinking…</summary>
        <div class="thought-content"></div>
      </details>
      <div class="markdown-body stream-body"></div>
      <div class="msg-footer"></div>`;
    const startedAt = Date.now();
    row._queueTimer = setInterval(() => {
      const el = row.querySelector(".queue-thinking-timer");
      if (!el || !document.body.contains(row)) {
        clearTurnQueueTimer(row);
        return;
      }
      el.textContent = `${Math.max(0, Math.floor((Date.now() - startedAt) / 1000))}s`;
    }, 1000);
    $("chatStream").appendChild(row);
    scrollChatToBottom();
    return row;
  }

  function appendToolStartCard(tcId, name, args) {
    const row = document.createElement("div");
    row.className = "msg-row";
    row.dataset.toolCardId = tcId;
    const summaryArg =
      args.path ||
      args.command ||
      args.pattern ||
      (args.action && args.source ? `${args.action} ${args.source}` : "") ||
      (name === "run_python" ? "Python snippet" : "") ||
      args.filename ||
      args.role ||
      args.url ||
      args.action ||
      args.title ||
      args.query ||
      args.focus ||
      (args.steps ? `${args.steps.length} steps` : "");
    const openLive = name === "run_command" || name === "run_python" || name === "invoke_subagent";
    row.innerHTML = `
      <details class="tool-card" ${openLive ? "open" : ""}>
        <summary>
          <span class="tool-left">
            <span class="tool-name">${escapeHtml(name)}</span>
            <span class="tool-arg-summary">${escapeHtml(String(summaryArg))}</span>
          </span>
          <span class="tool-status running">Running</span>
        </summary>
        <div class="tool-body"><pre class="tool-pre live-tool-pre">${openLive ? "" : "Executing…"}</pre></div>
      </details>`;
    $("chatStream").appendChild(row);
    scrollChatToBottom();
    return row;
  }

  function appendToolOutputDelta(tcId, delta) {
    const row = tcId ? document.querySelector(`[data-tool-card-id="${tcId}"]`) : null;
    if (!row) return;
    const pre = row.querySelector(".live-tool-pre");
    if (pre) {
      pre.textContent += delta;
      pre.scrollTop = pre.scrollHeight;
      scrollChatToBottom();
    }
  }

  function appendToolResultCard(tcId, name, output, meta) {
    let row = tcId ? document.querySelector(`[data-tool-card-id="${tcId}"]`) : null;
    if (!row) {
      row = document.createElement("div");
      row.className = "msg-row";
      $("chatStream").appendChild(row);
    }
    const ok = meta.ok !== false && !meta.denied;
    const statusCls = ok ? "ok" : "err";
    const statusText = meta.denied ? "Denied" : ok ? "Done" : "Failed";
    const summaryArg = meta.path || (meta.artifact && meta.artifact.filename) || meta.filename || "";

    let extraHtml = "";
    if (meta.diff) {
      extraHtml += `<div style="margin-top:8px;">${renderDiffHtml(meta.diff)}</div>`;
    }
    if (meta.url && String(meta.url).startsWith("/api/screenshots/")) {
      extraHtml += `<a href="${escapeHtml(meta.url)}" target="_blank"><img class="inline-screenshot" src="${escapeHtml(meta.url)}" alt="PC Screenshot" /></a>`;
    }

    const shouldOpen = Boolean(meta.diff || (meta.url && String(meta.url).startsWith("/api/screenshots/")));
    row.innerHTML = `
      <details class="tool-card" ${shouldOpen ? "open" : ""}>
        <summary>
          <span class="tool-left">
            <span class="tool-name">${escapeHtml(name || "tool")}</span>
            <span class="tool-arg-summary">${escapeHtml(summaryArg)}</span>
          </span>
          <span class="tool-status ${statusCls}">${statusText}</span>
        </summary>
        <div class="tool-body">
          <pre class="tool-pre">${escapeHtml(output)}</pre>
          ${extraHtml}
        </div>
      </details>`;

    if (meta.artifact) appendInlineArtifactCard(meta.artifact);
    scrollChatToBottom();
  }

  function appendInlineArtifactCard(artifact) {
    const row = document.createElement("div");
    row.className = "msg-row";
    const statusLabel =
      artifact.approval_status === "pending"
        ? "Awaiting Review"
        : artifact.approval_status === "approved"
        ? "Approved"
        : artifact.artifact_type || "Artifact";
    row.innerHTML = `
      <div class="artifact-inline-card" data-open-artifact="${artifact.id}">
        <div>
          <strong>📄 ${escapeHtml(artifact.title || artifact.filename)}</strong>
          <div class="muted small">${escapeHtml(artifact.summary || artifact.filename)}</div>
        </div>
        <span class="status-tag ${escapeHtml(artifact.approval_status || "none")}" style="display:inline-block;">${escapeHtml(statusLabel)}</span>
      </div>`;
    $("chatStream").appendChild(row);
  }

  function appendToolApprovalCard(ev) {
    const row = document.createElement("div");
    row.className = "msg-row";
    const cmdText =
      ev.name === "run_command"
        ? ev.arguments.command
        : ev.name === "run_python"
        ? ev.arguments.code
        : `${ev.name}(${JSON.stringify(ev.arguments, null, 2)})`;
    const isPower = ev.name === "power_control";
    row.innerHTML = `
      <div class="approval-card" data-approval-card="${ev.approval_id}">
        <div class="approval-title">⚠ Approval Required — ${escapeHtml(ev.name)}</div>
        <pre class="approval-cmd">${escapeHtml(cmdText)}</pre>
        <div class="approval-actions">
          <button class="btn-primary" data-approve="${ev.approval_id}">Allow Once</button>
          ${isPower ? "" : `<button class="btn-secondary" data-approve-always="${ev.approval_id}">Always Allow</button>`}
          <button class="btn-danger" data-deny="${ev.approval_id}">Deny</button>
        </div>
      </div>`;
    $("chatStream").appendChild(row);
    scrollChatToBottom();
  }

  function appendQuestionCard(ev) {
    const row = document.createElement("div");
    row.className = "msg-row";
    const qs = ev.questions || [];
    const blocksHtml = qs
      .map((q, qi) => {
        const multi = Boolean(q.multi_select);
        const opts = (q.options || [])
          .map(
            (opt) =>
              `<button type="button" class="q-opt-btn" data-q-idx="${qi}" data-q-multi="${multi ? "1" : "0"}" data-q-val="${escapeHtml(opt)}">${escapeHtml(opt)}</button>`
          )
          .join("");
        return `
          <div class="q-block" data-q-block="${qi}" data-q-text="${escapeHtml(q.question)}">
            <div class="q-title">${qi + 1}. ${escapeHtml(q.question)} ${multi ? '<span class="muted small">(multi-select)</span>' : ""}</div>
            <div class="q-opts">${opts}</div>
            <input type="text" class="q-other-input" data-q-other="${qi}" placeholder="Or type a custom answer…" />
          </div>`;
      })
      .join("");

    row.innerHTML = `
      <div class="question-card" data-question-card="${ev.approval_id}">
        ${blocksHtml}
        <div class="approval-actions">
          <button class="btn-primary" data-submit-question="${ev.approval_id}">Submit Answer(s)</button>
          <button class="btn-secondary" data-dismiss-question="${ev.approval_id}">Skip</button>
        </div>
      </div>`;
    $("chatStream").appendChild(row);
    scrollChatToBottom();
  }

  function updateContextMeter(promptTokens, numCtx) {
    const btn = $("ctxMeterBtn");
    if (!btn) return;
    const p = Number(promptTokens || 0);
    const max = Number(numCtx || state.settings.num_ctx || 8192);
    if (!p) {
      btn.classList.add("hidden");
      return;
    }
    const fmt = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}K` : String(n));
    const pct = p / Math.max(1, max);
    btn.textContent = `${fmt(p)} / ${fmt(max)} ctx`;
    btn.classList.remove("hidden", "warn", "high");
    if (pct >= 0.85) btn.classList.add("high");
    else if (pct >= 0.65) btn.classList.add("warn");
  }

  function scrollChatToBottom() {
    const el = $("chatStream");
    el.scrollTop = el.scrollHeight;
  }

  // ---- Image Attachments (Phone Camera/Gallery, Paste & PC Screen) ----
  function renderPendingImages() {
    const strip = $("attachStrip");
    if (!state.pendingImages.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    strip.classList.remove("hidden");
    strip.innerHTML = state.pendingImages
      .map(
        (im, idx) => `
        <div class="attach-thumb">
          <img src="${escapeHtml(im.url)}" alt="${escapeHtml(im.filename)}" />
          <button class="attach-remove" data-remove-img="${idx}" title="Remove">✕</button>
        </div>`
      )
      .join("");
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
  }

  async function uploadAndAttachFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
    for (const file of files.slice(0, 4 - state.pendingImages.length)) {
      try {
        const dataUrl = await readFileAsDataUrl(file);
        const uploaded = await api("/api/uploads/image", {
          method: "POST",
          body: JSON.stringify({ filename: file.name || "photo.jpg", data_url: dataUrl }),
        });
        if (uploaded.ok) {
          state.pendingImages.push({ url: uploaded.url, filename: uploaded.filename });
          renderPendingImages();
        }
      } catch (err) {
        appendErrorBanner(`Image upload failed: ${err.message}`);
      }
    }
  }

  async function attachLivePcScreen() {
    const btn = $("attachPcScreenBtn");
    btn.disabled = true;
    try {
      const res = await api("/api/pc/screenshot", { method: "POST" });
      if (res.ok && res.url) {
        state.pendingImages.push({ url: res.url, filename: res.filename });
        renderPendingImages();
        $("promptInput").focus();
      } else {
        appendErrorBanner(res.output || "Could not capture PC screen.");
      }
    } catch (err) {
      appendErrorBanner(`Screen capture failed: ${err.message}`);
    } finally {
      btn.disabled = false;
    }
  }

  // ---- Streaming Agent Turn ----
  async function sendMessage(overrideText, forcePlan) {
    if (state.streaming || !state.activeConvId) return;
    const input = $("promptInput");
    const text = (overrideText !== undefined ? overrideText : input.value).trim();
    const attached = overrideText === undefined ? state.pendingImages.slice() : [];
    if (!text && attached.length === 0) return;

    // Intercept client-side slash commands (/plan, /compact, /learn, /memory)
    if (overrideText === undefined && text.startsWith("/")) {
      const handled = await handleSlashCommand(text);
      if (handled) {
        input.value = "";
        input.style.height = "auto";
        $("slashMenu").classList.add("hidden");
        return;
      }
    }

    if (overrideText === undefined) {
      input.value = "";
      input.style.height = "auto";
      state.pendingImages = [];
      renderPendingImages();
    }

    const usePlan = forcePlan !== undefined ? forcePlan : state.planMode;
    setStreaming(true);
    setFocus("Filtering through GPU queue…");

    let currentTurnNode = null;
    let streamContent = "";
    let streamThought = "";

    try {
      const resp = await fetch(`/api/conversations/${state.activeConvId}/chat`, {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          plan_mode: usePlan,
          model: $("quickModelSelect").value || state.settings.model,
          images: attached,
        }),
      });
      if (resp.status === 401) {
        showAuthGate();
        return;
      }
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const block of parts) {
          const line = block.trim();
          if (!line.startsWith("data:")) continue;
          let ev;
          try {
            ev = JSON.parse(line.slice(5).trim());
          } catch {
            continue;
          }
          handleStreamEvent(ev);
        }
      }
    } catch (err) {
      clearTurnQueueTimer(currentTurnNode);
      appendErrorBanner(err.message || String(err));
    } finally {
      clearTurnQueueTimer(currentTurnNode);
      setStreaming(false);
      setFocus("");
      refreshProviderStatus();
      loadFileTree();
      loadGitStatus();
    }

    function handleStreamEvent(ev) {
      switch (ev.type) {
        case "user_message":
          state.messages.push(ev.message);
          appendUserMessage(ev.message);
          scrollChatToBottom();
          break;
        case "conversation_updated":
          state.activeConv = ev.conversation;
          $("convTitle").textContent = ev.conversation.title;
          loadConversations();
          break;
        case "assistant_start":
          clearTurnQueueTimer(currentTurnNode);
          streamContent = "";
          streamThought = "";
          currentTurnNode = createStreamingAssistantNode(ev.turn_id);
          break;
        case "queue_status":
          if (currentTurnNode) {
            const lbl = currentTurnNode.querySelector(".queue-thinking-label");
            const shortModel = String(ev.model || "").replace(/:latest$/i, "");
            const routed = String(ev.routed_label || "").trim();
            const loaded = (ev.loaded_models || []).map((m) => String(m).replace(/:latest$/i, ""));
            let msg = `Waiting on ${routed || shortModel || "GPU"}…`;
            if (ev.cpu_only) {
              msg = `Thinking on CPU (GPU free for Lawrence)…`;
            } else if (ev.lawrence_active && ev.co_resident) {
              msg = routed ? `⚡ ${routed} (0 GB extra VRAM)…` : `Sharing RX 9060 XT with Lawrence (${shortModel})…`;
            } else if (ev.lawrence_active) {
              const busy = loaded.filter((m) => /sciencebot|codebot|mathwhiz/i.test(m)).slice(0, 2).join(" + ") || "Lawrence";
              msg = `In GPU queue behind ${busy} (${ev.vram_used_gb || 0} GB)…`;
            } else if (routed || shortModel) {
              msg = `Thinking (${routed || shortModel})…`;
            }
            if (lbl) lbl.textContent = msg;
            setFocus(msg);
          }
          break;
        case "thought_delta":
          if (currentTurnNode) {
            streamThought += ev.delta;
            const lbl = currentTurnNode.querySelector(".queue-thinking-label");
            if (lbl && lbl.textContent !== "Thinking…") {
              lbl.textContent = "Thinking…";
              setFocus("Thinking…");
            }
            const box = currentTurnNode.querySelector(".thought-box");
            box.classList.remove("hidden");
            box.querySelector(".thought-content").textContent = streamThought;
            scrollChatToBottom();
          }
          break;
        case "content_delta":
          if (currentTurnNode) {
            if (!streamContent) {
              clearTurnQueueTimer(currentTurnNode);
              setFocus("Responding…");
            }
            streamContent += ev.delta;
            currentTurnNode.querySelector(".stream-body").innerHTML = renderMarkdown(streamContent);
            scrollChatToBottom();
          }
          break;
        case "assistant_end":
          clearTurnQueueTimer(currentTurnNode);
          state.messages.push(ev.message);
          if (currentTurnNode) {
            enhanceContainer(currentTurnNode.querySelector(".stream-body"));
            const box = currentTurnNode.querySelector(".thought-box");
            if (streamThought) {
              box.open = false;
              box.querySelector("summary").textContent = `Thought for ${ev.elapsed_sec}s`;
            }
            const m = ev.metrics || {};
            const info = [];
            if (ev.routed_label) info.push(`⚡ ${ev.routed_label}`);
            if (m.tokens_per_sec) info.push(`${m.tokens_per_sec} tok/s`);
            if (m.completion_tokens) info.push(`${m.completion_tokens} tok`);
            if (ev.elapsed_sec) info.push(`${ev.elapsed_sec}s`);
            if (m.prompt_tokens) {
              updateContextMeter(m.prompt_tokens, m.num_ctx);
            }
            if (info.length) {
              currentTurnNode.querySelector(".msg-footer").textContent = info.join(" · ");
              $("metricsHint").textContent = info.join(" · ");
            }
          }
          break;
        case "question_required":
          appendQuestionCard(ev);
          break;
        case "tool_start":
          appendToolStartCard(ev.tool_call_id, ev.name, ev.arguments || {});
          break;
        case "tool_output_delta":
          appendToolOutputDelta(ev.tool_call_id, ev.delta || "");
          break;
        case "subagent_update":
          if (ev.subagent) {
            setFocus(`Subagent [${ev.subagent.role}]: ${ev.subagent.status}`);
            loadSubagents();
          }
          break;
        case "tool_result":
          state.messages.push(ev.message);
          appendToolResultCard(ev.tool_call_id, ev.name, ev.result.output, ev.result);
          if (ev.result && ev.result.diff) {
            state.diffs.push({ path: ev.result.path || ev.name, diff: ev.result.diff });
            renderDiffs();
          }
          break;
        case "steps":
          renderSteps(ev.steps);
          break;
        case "focus":
          setFocus(ev.focus);
          break;
        case "artifact_updated":
          upsertArtifact(ev.artifact);
          openArtifactInInspector(ev.artifact.id);
          break;
        case "approval_required":
          if (ev.kind === "tool") {
            appendToolApprovalCard(ev);
          } else if (ev.kind === "artifact") {
            state.pendingArtifactApproval = {
              approval_id: ev.approval_id,
              artifact_id: ev.artifact.id,
            };
            upsertArtifact(ev.artifact);
            openArtifactInInspector(ev.artifact.id);
            renderArtifactApprovalBanner();
          }
          break;
        case "cancelled":
          appendErrorBanner("Stopped by user.");
          break;
        case "error":
          appendErrorBanner(ev.message);
          break;
      }
    }
  }

  function appendErrorBanner(msg) {
    const row = document.createElement("div");
    row.className = "msg-row";
    row.innerHTML = `<div class="md-alert caution"><div class="md-alert-title">ERROR</div><div>${escapeHtml(msg)}</div></div>`;
    $("chatStream").appendChild(row);
    scrollChatToBottom();
  }

  function appendQuestionCard(ev) {
    const row = document.createElement("div");
    row.className = "msg-row";
    const qs = ev.questions || [];
    const blocksHtml = qs
      .map((q, qi) => {
        const multi = Boolean(q.multi_select);
        const opts = (q.options || [])
          .map(
            (opt) =>
              `<button type="button" class="q-opt-btn" data-q-idx="${qi}" data-q-multi="${multi ? "1" : "0"}" data-q-val="${escapeHtml(opt)}">${escapeHtml(opt)}</button>`
          )
          .join("");
        return `
          <div class="q-block" data-q-block="${qi}" data-q-text="${escapeHtml(q.question)}">
            <div class="q-title">${qi + 1}. ${escapeHtml(q.question)} ${multi ? '<span class="muted small">(multi-select)</span>' : ""}</div>
            <div class="q-opts">${opts}</div>
            <input type="text" class="q-other-input" data-q-other="${qi}" placeholder="Or type a custom answer…" />
          </div>`;
      })
      .join("");

    row.innerHTML = `
      <div class="question-card" data-question-card="${ev.approval_id}">
        ${blocksHtml}
        <div class="approval-actions">
          <button class="btn-primary" data-submit-question="${ev.approval_id}">Submit Answer(s)</button>
          <button class="btn-secondary" data-dismiss-question="${ev.approval_id}">Skip</button>
        </div>
      </div>`;
    $("chatStream").appendChild(row);
    scrollChatToBottom();
  }

  function updateContextMeter(promptTokens, numCtx) {
    const btn = $("ctxMeterBtn");
    if (!btn) return;
    const p = Number(promptTokens || 0);
    const max = Number(numCtx || state.settings.num_ctx || 8192);
    if (!p) {
      btn.classList.add("hidden");
      return;
    }
    const fmt = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}K` : String(n));
    const pct = p / Math.max(1, max);
    btn.textContent = `${fmt(p)} / ${fmt(max)} ctx`;
    btn.classList.remove("hidden", "warn", "high");
    if (pct >= 0.85) btn.classList.add("high");
    else if (pct >= 0.65) btn.classList.add("warn");
  }

  function setStreaming(active) {
    state.streaming = active;
    $("sendBtn").disabled = active;
    $("stopBtn").classList.toggle("hidden", !active);
  }

  // ---- PC Remote Control Portal ----
  async function loadPCRemoteData() {
    await Promise.all([refreshTelemetry(), refreshWindows(), refreshProcesses(), refreshGamepadStatus()]);
  }

  // ---- Backbone / HTML5 Gamepad Passthrough ----
  async function refreshGamepadStatus() {
    try {
      const st = await api("/api/pc/gamepad/status");
      const gp = state.gamepad;
      gp.xinputReady = Boolean(st.xinput_ready);
      gp.activeBackend = st.active_backend || "desktop";
      gp.mode = st.mode || gp.mode;
      const sel = $("gamepadModeSelect");
      if (sel) sel.value = gp.mode;

      const hint = $("gamepadDriverHint");
      if (hint) {
        hint.textContent = gp.xinputReady
          ? "✓ ViGEmBus + vgamepad ready — supports both PlayStation (DS4) & Xbox 360!"
          : "Using built-in Mouse/KB fallback. For native PlayStation DS4 / Xbox 360 in games, run .\\install_backbone_xbox.ps1 on PC.";
        hint.style.color = gp.xinputReady ? "#6ee7b7" : "#fcd34d";
      }
      updateGamepadUi();
    } catch {}
  }

  function updateGamepadUi() {
    const gp = state.gamepad;
    const statusEl = $("gamepadStatusText");
    const fsBtn = $("fsPadBtn");
    const toggleBtn = $("gamepadToggleBtn");

    if (toggleBtn) {
      toggleBtn.textContent = gp.enabled ? "Pass: On" : "Pass: Off";
      toggleBtn.classList.toggle("active", gp.enabled);
    }

    const modeLabel =
      gp.activeBackend === "ds4"
        ? "PS4 DS4"
        : gp.activeBackend === "xinput"
        ? "Xbox 360"
        : gp.activeBackend === "wasd"
        ? "WASD"
        : "Mouse/KB";

    if (statusEl) {
      statusEl.textContent = gp.connected
        ? `Connected: ${gp.name} (${modeLabel})`
        : "Plug in Backbone (Xbox or PlayStation) & press any button…";
    }
    if (fsBtn) {
      fsBtn.classList.toggle("pad-connected", gp.connected && gp.enabled);
      fsBtn.textContent = gp.connected ? `🎮 ${modeLabel}` : "🎮 Pad";
    }
  }

  function applyDeadzone(v, dz = 0.09) {
    if (Math.abs(v) < dz) return 0;
    const sign = v < 0 ? -1 : 1;
    return sign * ((Math.abs(v) - dz) / (1 - dz));
  }

  function readActiveGamepad() {
    if (!navigator.getGamepads) return null;
    const pads = navigator.getGamepads();
    for (let i = 0; i < pads.length; i++) {
      if (pads[i] && pads[i].connected) return pads[i];
    }
    return null;
  }

  const CALIB_STEPS = [
    { idx: 0, label: "✕ (Cross / A)" },
    { idx: 1, label: "○ (Circle / B)" },
    { idx: 2, label: "□ (Square / X)" },
    { idx: 3, label: "△ (Triangle / Y)" },
    { idx: 4, label: "L1 (LB)" },
    { idx: 5, label: "R1 (RB)" },
    { idx: 6, label: "L2 (LT)" },
    { idx: 7, label: "R2 (RT)" },
    { idx: 8, label: "Share / Select" },
    { idx: 9, label: "Options / Start" },
    { idx: 10, label: "L3 (Left Stick Click)" },
    { idx: 11, label: "R3 (Right Stick Click)" },
    { idx: 12, label: "D-Pad UP" },
    { idx: 13, label: "D-Pad DOWN" },
    { idx: 14, label: "D-Pad LEFT" },
    { idx: 15, label: "D-Pad RIGHT" },
    { idx: 16, label: "PS / Backbone Button" },
  ];

  function readCustomBinding(pad, binding) {
    if (!binding) return { pressed: false, value: 0 };
    if (binding.type === "btn") {
      const b = pad.buttons[binding.index];
      const v = b ? b.value || (b.pressed ? 1 : 0) : 0;
      return { pressed: Boolean(b && (b.pressed || v > 0.45)), value: v };
    }
    if (binding.type === "axis") {
      const raw = pad.axes[binding.index] || 0;
      if (binding.trigger) {
        const v = Math.max(0, Math.min(1, (raw + 1) / 2));
        return { pressed: v > 0.35, value: v };
      }
      const hit = binding.dir > 0 ? raw > 0.5 : raw < -0.5;
      return { pressed: hit, value: hit ? Math.abs(raw) : 0 };
    }
    return { pressed: false, value: 0 };
  }

  /**
   * Normalize HTML5 Gamepad across W3C Standard, Android Backbone USB-C (Generic.kl),
   * Sony PS Raw HID, and user-calibrated custom button maps.
   */
  function normalizeGamepadState(pad) {
    const gp = state.gamepad;
    let btnMask = 0;
    let lt = 0;
    let rt = 0;
    let lx = applyDeadzone(pad.axes[0] || 0);
    let ly = applyDeadzone(pad.axes[1] || 0);
    let rx = applyDeadzone(pad.axes[2] || 0);
    let ry = applyDeadzone(pad.axes[3] || 0);

    const savedCustom = gp.customMaps[pad.id || "default"];
    let profile = gp.mapProfile || "auto";
    if (profile === "auto") {
      if (savedCustom && Object.keys(savedCustom).length >= 4) {
        profile = "custom";
      } else if (pad.mapping === "standard") {
        profile = "standard";
      } else {
        profile = "android_backbone";
      }
    }

    if (profile === "custom" && savedCustom) {
      for (const [stdIdxStr, binding] of Object.entries(savedCustom)) {
        const sIdx = Number(stdIdxStr);
        const r = readCustomBinding(pad, binding);
        if (r.pressed) btnMask |= 1 << sIdx;
        if (sIdx === 6) lt = Math.max(lt, r.value);
        if (sIdx === 7) rt = Math.max(rt, r.value);
      }
      if (pad.axes.length >= 6 && Math.abs(pad.axes[3] || 0) > 0.9 && Math.abs(pad.axes[5] || 0) < 0.2) {
        ry = applyDeadzone(pad.axes[5] || 0);
      }
    } else if (profile === "android_backbone") {
      // Android Generic.kl / evdev layout used by USB-C PlayStation & Xbox Backbones when mapping == ""
      const mapPairs = [
        [0, 0],
        [1, 1],
        [3, 2],
        [4, 3],
        [6, 4],
        [7, 5],
        [8, 6],
        [9, 7],
        [10, 8],
        [11, 9],
        [12, 16],
        [13, 10],
        [14, 11],
      ];
      for (const [rIdx, sIdx] of mapPairs) {
        const b = pad.buttons[rIdx];
        if (b && (b.pressed || b.value > 0.45)) btnMask |= 1 << sIdx;
      }
      if (pad.buttons.length >= 16) {
        for (let d = 12; d <= 15; d++) {
          const b = pad.buttons[d];
          if (b && (b.pressed || b.value > 0.45)) btnMask |= 1 << d;
        }
      }
      const bL2 = pad.buttons[8] ? pad.buttons[8].value || (pad.buttons[8].pressed ? 1 : 0) : 0;
      const bR2 = pad.buttons[9] ? pad.buttons[9].value || (pad.buttons[9].pressed ? 1 : 0) : 0;
      const aL2 = pad.axes.length >= 6 ? Math.max(0, (pad.axes[4] + 1) / 2) : 0;
      const aR2 = pad.axes.length >= 6 ? Math.max(0, (pad.axes[5] + 1) / 2) : 0;
      lt = Math.max(bL2, (aL2 > 0.12 && aL2 < 0.48) || aL2 > 0.52 ? aL2 : 0);
      rt = Math.max(bR2, (aR2 > 0.12 && aR2 < 0.48) || aR2 > 0.52 ? aR2 : 0);
      if (lt > 0.35) btnMask |= 1 << 6;
      if (rt > 0.35) btnMask |= 1 << 7;

      if (pad.axes.length >= 8) {
        if (pad.axes[6] < -0.5) btnMask |= 1 << 14;
        if (pad.axes[6] > 0.5) btnMask |= 1 << 15;
        if (pad.axes[7] < -0.5) btnMask |= 1 << 12;
        if (pad.axes[7] > 0.5) btnMask |= 1 << 13;
      }
    } else if (profile === "ps_raw") {
      const rawToStd = [
        [1, 0], [2, 1], [0, 2], [3, 3], [4, 4], [5, 5],
        [6, 6], [7, 7], [8, 8], [9, 9], [10, 10], [11, 11],
        [12, 16], [13, 17],
      ];
      for (const [rIdx, sIdx] of rawToStd) {
        const b = pad.buttons[rIdx];
        if (b && (b.pressed || b.value > 0.5)) btnMask |= 1 << sIdx;
      }
      rx = applyDeadzone(pad.axes[2] || 0);
      ry = applyDeadzone(pad.axes[5] !== undefined ? pad.axes[5] : pad.axes[3] || 0);
      const axL2 = pad.axes[3] !== undefined && pad.axes.length >= 6 ? (pad.axes[3] + 1) / 2 : 0;
      const axR2 = pad.axes[4] !== undefined && pad.axes.length >= 6 ? (pad.axes[4] + 1) / 2 : 0;
      lt = Math.max(pad.buttons[6] ? pad.buttons[6].value || 0 : 0, axL2 > 0.05 ? axL2 : 0);
      rt = Math.max(pad.buttons[7] ? pad.buttons[7].value || 0 : 0, axR2 > 0.05 ? axR2 : 0);
      if (lt > 0.35) btnMask |= 1 << 6;
      if (rt > 0.35) btnMask |= 1 << 7;
      if (pad.axes.length >= 10 && Math.abs(pad.axes[9]) <= 1.05) {
        const h = pad.axes[9];
        if (h < -0.85 || h > 0.85) btnMask |= 1 << 12;
        if (h > -0.85 && h < -0.05) btnMask |= 1 << 15;
        if (h > -0.25 && h < 0.55) btnMask |= 1 << 13;
        if (h > 0.3 && h <= 1.05) btnMask |= 1 << 14;
      }
    } else {
      const bLen = Math.min(18, pad.buttons.length);
      for (let i = 0; i < bLen; i++) {
        const b = pad.buttons[i];
        if (b && (b.pressed || b.value > 0.5)) btnMask |= 1 << i;
      }
      lt = pad.buttons[6] ? pad.buttons[6].value || 0 : 0;
      rt = pad.buttons[7] ? pad.buttons[7].value || 0 : 0;
      if (pad.buttons.length <= 12 && pad.axes.length >= 8) {
        if (pad.axes[6] < -0.5) btnMask |= 1 << 14;
        if (pad.axes[6] > 0.5) btnMask |= 1 << 15;
        if (pad.axes[7] < -0.5) btnMask |= 1 << 12;
        if (pad.axes[7] > 0.5) btnMask |= 1 << 13;
      }
    }

    return {
      profile,
      buttons: btnMask,
      lt: Number(Math.max(0, Math.min(1, lt)).toFixed(2)),
      rt: Number(Math.max(0, Math.min(1, rt)).toFixed(2)),
      lx: Number(lx.toFixed(2)),
      ly: Number(ly.toFixed(2)),
      rx: Number(rx.toFixed(2)),
      ry: Number(ry.toFixed(2)),
    };
  }

  function updateCalibUi() {
    const gp = state.gamepad;
    const promptEl = $("gamepadCalibPrompt");
    const skipBtn = $("gamepadCalibSkipBtn");
    const resetBtn = $("gamepadCalibResetBtn");
    const calibBtn = $("gamepadCalibBtn");
    const hasCustom = Boolean(gp.customMaps[gp.name || "default"]);
    if (resetBtn) resetBtn.classList.toggle("hidden", !hasCustom && !gp.calibrating);
    if (!gp.calibrating) {
      if (promptEl) promptEl.textContent = "";
      if (skipBtn) skipBtn.classList.add("hidden");
      if (calibBtn) calibBtn.textContent = "⚙ Map Buttons";
      return;
    }
    const step = CALIB_STEPS[gp.calibStep];
    if (calibBtn) calibBtn.textContent = "Cancel Map";
    if (skipBtn) skipBtn.classList.remove("hidden");
    if (promptEl && step) {
      promptEl.textContent = `Step ${gp.calibStep + 1}/${CALIB_STEPS.length}: Press ${step.label} on your Backbone…`;
    }
  }

  function finishCalibration() {
    const gp = state.gamepad;
    const key = gp.name || "default";
    gp.customMaps[key] = { ...gp.calibDraft };
    localStorage.setItem("lg_gp_custom_maps", JSON.stringify(gp.customMaps));
    gp.mapProfile = "custom";
    localStorage.setItem("lg_gp_map_profile", "custom");
    if ($("gamepadMapSelect")) $("gamepadMapSelect").value = "custom";
    gp.calibrating = false;
    updateCalibUi();
    showFsToast("✓ Backbone buttons calibrated & saved!");
  }

  function processCalibrationTick(pad) {
    const gp = state.gamepad;
    const pressedBtns = [];
    for (let i = 0; i < pad.buttons.length; i++) {
      const b = pad.buttons[i];
      if (b && (b.pressed || b.value > 0.6)) pressedBtns.push(i);
    }
    let movedAxis = null;
    for (let j = 4; j < pad.axes.length; j++) {
      const base = gp.calibBaseAxes[j] || 0;
      const diff = (pad.axes[j] || 0) - base;
      if (Math.abs(diff) > 0.65) {
        movedAxis = { index: j, dir: diff > 0 ? 1 : -1, trigger: base < -0.7 };
        break;
      }
    }

    if (gp.calibWaitRelease) {
      if (pressedBtns.length === 0 && !movedAxis) {
        gp.calibWaitRelease = false;
      }
      return;
    }

    const step = CALIB_STEPS[gp.calibStep];
    if (!step) {
      finishCalibration();
      return;
    }
    if (pressedBtns.length > 0) {
      gp.calibDraft[step.idx] = { type: "btn", index: pressedBtns[0] };
      gp.calibStep++;
      gp.calibWaitRelease = true;
      if (gp.calibStep >= CALIB_STEPS.length) finishCalibration();
      else updateCalibUi();
    } else if (movedAxis) {
      gp.calibDraft[step.idx] = { type: "axis", ...movedAxis };
      gp.calibStep++;
      gp.calibWaitRelease = true;
      if (gp.calibStep >= CALIB_STEPS.length) finishCalibration();
      else updateCalibUi();
    }
  }

  function startGamepadPollLoop() {
    const gp = state.gamepad;
    if (gp.rafId) return;

    async function sendGamepadPacket(pkt) {
      gp.inFlight = true;
      gp.lastSendAt = performance.now();
      try {
        const res = await fetch("/api/pc/gamepad", {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(pkt),
        });
        if (res.ok) {
          const data = await res.json();
          if (data.backend && data.backend !== gp.activeBackend) {
            gp.activeBackend = data.backend;
            updateGamepadUi();
          }
        }
      } catch {
      } finally {
        gp.inFlight = false;
      }
    }

    function tick() {
      const pad = readActiveGamepad();
      if (pad) {
        if (!gp.connected || gp.name !== pad.id) {
          gp.connected = true;
          gp.name = pad.id || "Backbone Controller";
          updateGamepadUi();
          if (state.fs.active) showFsToast(`🎮 ${gp.name} connected`);
        }

        if (gp.calibrating) {
          processCalibrationTick(pad);
        }

        if (gp.enabled && !gp.calibrating && state.authenticated && !gp.inFlight) {
          const norm = normalizeGamepadState(pad);
          const { buttons: btnMask, lt, rt, lx, ly, rx, ry } = norm;
          const readout = $("gamepadLiveReadout");
          if (readout && !$("insRemotePane").classList.contains("hidden")) {
            const rawPressed = [];
            for (let bi = 0; bi < pad.buttons.length; bi++) {
              if (pad.buttons[bi] && (pad.buttons[bi].pressed || pad.buttons[bi].value > 0.45)) rawPressed.push(`B${bi}`);
            }
            const rawAxes = [];
            for (let ai = 0; ai < pad.axes.length; ai++) {
              const av = pad.axes[ai] || 0;
              if (Math.abs(av) > 0.25) rawAxes.push(`A${ai}=${av.toFixed(1)}`);
            }
            readout.textContent = `[${norm.profile} | map:${pad.mapping || "raw"}] raw:${rawPressed.join(",") || "-"} ${rawAxes.join(" ")} → std:0x${btnMask.toString(16)}`;
          }

          const sig = `${btnMask}|${lt}|${rt}|${lx}|${ly}|${rx}|${ry}`;
          const sticksMoving = lx !== 0 || ly !== 0 || rx !== 0 || ry !== 0;
          const now = performance.now();
          const isVirtualPad = gp.activeBackend === "xinput" || gp.activeBackend === "ds4";
          const minInterval = isVirtualPad ? 16 : 28;

          if ((sig !== gp.lastSig || (sticksMoving && !isVirtualPad)) && now - gp.lastSendAt >= minInterval) {
            gp.lastSig = sig;
            sendGamepadPacket({
              name: gp.name,
              mode: gp.mode,
              buttons: btnMask,
              lx,
              ly,
              rx,
              ry,
              lt,
              rt,
            });
          }
        }
      } else if (gp.connected) {
        gp.connected = false;
        gp.name = "";
        gp.lastSig = "";
        const readout = $("gamepadLiveReadout");
        if (readout) readout.textContent = "";
        updateGamepadUi();
        fetch("/api/pc/gamepad/disconnect", { method: "POST", credentials: "same-origin" }).catch(() => {});
      }

      gp.rafId = requestAnimationFrame(tick);
    }

    gp.rafId = requestAnimationFrame(tick);
  }

  function bindGamepadControls() {
    window.addEventListener("gamepadconnected", (e) => {
      state.gamepad.connected = true;
      state.gamepad.name = (e.gamepad && e.gamepad.id) || "Backbone Controller";
      updateGamepadUi();
      refreshGamepadStatus();
      if (state.fs.active) showFsToast(`🎮 ${state.gamepad.name} connected`);
    });
    window.addEventListener("gamepaddisconnected", () => {
      state.gamepad.connected = false;
      state.gamepad.name = "";
      state.gamepad.lastSig = "";
      updateGamepadUi();
      fetch("/api/pc/gamepad/disconnect", { method: "POST", credentials: "same-origin" }).catch(() => {});
    });

    $("gamepadModeSelect").addEventListener("change", async (e) => {
      state.gamepad.mode = e.target.value;
      const st = await api("/api/pc/gamepad/mode", {
        method: "POST",
        body: JSON.stringify({ mode: state.gamepad.mode }),
      });
      state.gamepad.activeBackend = st.active_backend || state.gamepad.mode;
      updateGamepadUi();
    });

    $("gamepadToggleBtn").addEventListener("click", () => {
      state.gamepad.enabled = !state.gamepad.enabled;
      if (!state.gamepad.enabled) {
        fetch("/api/pc/gamepad/disconnect", { method: "POST", credentials: "same-origin" }).catch(() => {});
      }
      updateGamepadUi();
    });

    $("fsPadBtn").addEventListener("click", async () => {
      const modes = state.gamepad.xinputReady ? ["ds4", "xinput", "desktop", "wasd"] : ["desktop", "wasd", "auto"];
      const next = modes[(modes.indexOf(state.gamepad.mode) + 1) % modes.length];
      state.gamepad.mode = next;
      state.gamepad.enabled = true;
      const st = await api("/api/pc/gamepad/mode", {
        method: "POST",
        body: JSON.stringify({ mode: next }),
      });
      state.gamepad.activeBackend = st.active_backend || next;
      $("gamepadModeSelect").value = next;
      updateGamepadUi();
      showFsToast(`🎮 Backbone mode: ${state.gamepad.activeBackend}`);
    });

    if ($("gamepadMapSelect")) {
      $("gamepadMapSelect").value = state.gamepad.mapProfile;
      $("gamepadMapSelect").addEventListener("change", (e) => {
        state.gamepad.mapProfile = e.target.value;
        localStorage.setItem("lg_gp_map_profile", state.gamepad.mapProfile);
        updateGamepadUi();
      });
    }

    $("gamepadCalibBtn").addEventListener("click", () => {
      const gp = state.gamepad;
      if (gp.calibrating) {
        gp.calibrating = false;
        updateCalibUi();
        return;
      }
      const pad = readActiveGamepad();
      if (!pad) {
        alert("Plug in your Backbone and press any button first so the phone detects it.");
        return;
      }
      gp.calibrating = true;
      gp.calibStep = 0;
      gp.calibDraft = {};
      gp.calibWaitRelease = false;
      gp.calibBaseAxes = Array.from(pad.axes || []);
      updateCalibUi();
    });

    $("gamepadCalibSkipBtn").addEventListener("click", () => {
      const gp = state.gamepad;
      if (!gp.calibrating) return;
      gp.calibStep++;
      if (gp.calibStep >= CALIB_STEPS.length) finishCalibration();
      else updateCalibUi();
    });

    $("gamepadCalibResetBtn").addEventListener("click", () => {
      const gp = state.gamepad;
      delete gp.customMaps[gp.name || "default"];
      localStorage.setItem("lg_gp_custom_maps", JSON.stringify(gp.customMaps));
      gp.mapProfile = "auto";
      localStorage.setItem("lg_gp_map_profile", "auto");
      if ($("gamepadMapSelect")) $("gamepadMapSelect").value = "auto";
      gp.calibrating = false;
      updateCalibUi();
    });

    updateCalibUi();
    startGamepadPollLoop();
  }

  async function refreshTelemetry() {
    try {
      const st = await api("/api/pc/status");
      $("teleCpu").textContent = `${st.cpu_percent}% (${st.cpu_cores}T)`;
      $("teleRam").textContent = `${st.ram_used_gb} / ${st.ram_total_gb} GB (${st.ram_percent}%)`;
      $("teleUptime").textContent = `${st.uptime_hours} h`;
      $("teleDisks").innerHTML = (st.disks || [])
        .map((d) => `<div>${escapeHtml(d.mount)} — ${d.used_gb} / ${d.total_gb} GB (${d.percent}%)</div>`)
        .join("");
    } catch {}
  }

  async function captureRemoteScreen() {
    const btn = $("captureScreenBtn");
    btn.textContent = "Capturing…";
    try {
      const res = await api("/api/pc/screenshot", { method: "POST" });
      if (res.ok && res.url) {
        state.screenMeta = {
          screen_width: res.screen_width,
          screen_height: res.screen_height,
          url: res.url,
          filename: res.filename,
        };
        const img = $("screenImg");
        img.src = `${res.url}?t=${Date.now()}`;
        img.classList.remove("hidden");
        $("screenPlaceholder").classList.add("hidden");
        $("askAiScreenBtn").classList.remove("hidden");
        $("screenCoordHint").textContent = `Desktop ${res.screen_width}×${res.screen_height} — tap anywhere to click.`;
      } else {
        $("screenCoordHint").textContent = res.output || "Capture failed.";
      }
    } catch (err) {
      $("screenCoordHint").textContent = err.message;
    } finally {
      btn.textContent = "📸 Capture";
    }
  }

  async function refreshWindows() {
    try {
      const wins = await api("/api/pc/windows");
      $("windowsList").innerHTML = wins.length
        ? wins
            .map(
              (w) => `
              <div class="win-row">
                <span class="win-title" title="${escapeHtml(w.title)}">${escapeHtml(w.title)}</span>
                <button class="mini-btn" data-focus-win="${escapeHtml(w.title)}">Focus</button>
              </div>`
            )
            .join("")
        : `<div class="muted small">No visible desktop windows detected.</div>`;
    } catch {}
  }

  async function refreshProcesses() {
    try {
      const procs = await api("/api/pc/processes?limit=15");
      $("procsList").innerHTML = procs
        .map(
          (p) => `
          <div class="proc-row">
            <span class="win-title"><strong>${escapeHtml(p.name)}</strong> <span class="muted">(${p.pid} · ${p.memory_mb} MB)</span></span>
            <button class="mini-btn" data-kill-pid="${p.pid}" data-kill-name="${escapeHtml(p.name)}">Kill</button>
          </div>`
        )
        .join("");
    } catch {}
  }

  // ---- Artifacts Inspector ----
  function upsertArtifact(art) {
    const idx = state.artifacts.findIndex((a) => a.id === art.id);
    if (idx >= 0) state.artifacts[idx] = art;
    else state.artifacts.unshift(art);
    renderArtifacts();
  }

  function renderArtifacts() {
    $("artifactCountBadge").textContent = String(state.artifacts.length);
    const bar = $("artifactListBar");

    if (state.artifacts.length === 0) {
      bar.innerHTML = "";
      $("artifactToolbar").classList.add("hidden");
      $("artifactApprovalBanner").classList.add("hidden");
      $("artifactPreview").classList.remove("hidden");
      $("artifactRawEditor").classList.add("hidden");
      $("artifactPreview").innerHTML =
        `<div class="inspector-empty">No artifacts yet.<br />Turn on <strong>Plan Mode</strong> or ask the agent to write a plan, analysis, or walkthrough.</div>`;
      return;
    }

    if (!state.activeArtifactId || !state.artifacts.some((a) => a.id === state.activeArtifactId)) {
      state.activeArtifactId = state.artifacts[0].id;
    }

    bar.innerHTML = state.artifacts
      .map(
        (a) => `
        <button class="artifact-chip ${a.id === state.activeArtifactId ? "active" : ""}" data-select-artifact="${a.id}">
          📄 ${escapeHtml(a.filename)}
        </button>`
      )
      .join("");

    const active = state.artifacts.find((a) => a.id === state.activeArtifactId);
    if (!active) return;

    $("artifactToolbar").classList.remove("hidden");
    $("activeArtifactName").textContent = active.filename;
    const tag = $("activeArtifactStatus");
    tag.className = `status-tag ${active.approval_status || "none"}`;
    tag.textContent = (active.approval_status || "").replace("_", " ");

    const artComments = state.artifactComments[active.id] || {};
    const commentCount = Object.values(artComments).reduce((acc, arr) => acc + arr.length, 0);
    const sendBtn = $("sendArtifactCommentsBtn");
    sendBtn.classList.toggle("hidden", commentCount === 0);
    if (commentCount > 0) sendBtn.textContent = `Send ${commentCount} Comment${commentCount > 1 ? "s" : ""}`;

    $("artifactPreview").innerHTML = renderMarkdown(active.content, {
      commentable: true,
      commentsBySection: artComments,
    });
    enhanceContainer($("artifactPreview"));
    $("artifactRawEditor").value = active.content;
    renderArtifactApprovalBanner();
  }

  function compileArtifactComments(artifactId) {
    const map = state.artifactComments[artifactId] || {};
    const lines = [];
    for (const arr of Object.values(map)) {
      for (const c of arr) {
        lines.push(`- On "${c.label}": ${c.text}`);
      }
    }
    return lines.join("\n");
  }

  function renderArtifactApprovalBanner() {
    const banner = $("artifactApprovalBanner");
    const pending = state.pendingArtifactApproval;
    if (pending && pending.artifact_id === state.activeArtifactId) banner.classList.remove("hidden");
    else banner.classList.add("hidden");
  }

  function openArtifactInInspector(artifactId) {
    state.activeArtifactId = artifactId;
    switchInspectorTab("artifacts");
    $("inspector").classList.remove("hidden");
    $("inspector").classList.add("open");
    syncMobileNav("artifacts");
    renderArtifacts();
  }

  let _lgCalcCtrl = null;
  function ensureCalcNotepad(forceReload) {
    if (!window.mountCalcNotepad || !$("lgCalcNotepadMount")) return;
    if (!_lgCalcCtrl) {
      _lgCalcCtrl = window.mountCalcNotepad("lgCalcNotepadMount", {
        onSendToChat: (msg) => {
          const inp = $("promptInput");
          if (inp) {
            inp.value = (inp.value ? inp.value + "\n" : "") + msg;
            inp.dispatchEvent(new Event("input"));
            inp.focus();
          }
          if (window.innerWidth <= 960) {
            $("inspector").classList.remove("open");
            syncMobileNav("chat");
          }
        },
      });
    } else if (forceReload && typeof _lgCalcCtrl.reload === "function") {
      _lgCalcCtrl.reload();
    }
  }

  let _lgAscentCtrl = null;
  function ensureLocalGravityAscent(forceRefresh) {
    if (!window.mountAscent3D || !$("lgAscentMount")) return;
    if (!_lgAscentCtrl) {
      _lgAscentCtrl = window.mountAscent3D("lgAscentMount", {
        apiUrl: "/api/ascent-graph?focus=all",
        defaultFocus: "all",
        title: "4-Brain Millennium & Frontier 3D Ascent",
        compact: true,
      });
    } else if (forceRefresh && typeof _lgAscentCtrl.reload === "function") {
      _lgAscentCtrl.reload();
    }
  }

  function switchInspectorTab(tab) {
    document.querySelectorAll(".ins-tab").forEach((b) => b.classList.toggle("active", b.dataset.insTab === tab));
    $("insArtifactsPane").classList.toggle("hidden", tab !== "artifacts");
    $("insRemotePane").classList.toggle("hidden", tab !== "remote");
    if ($("insCalcPane")) $("insCalcPane").classList.toggle("hidden", tab !== "calc");
    if ($("insAscentPane")) $("insAscentPane").classList.toggle("hidden", tab !== "ascent");
    if ($("insSciencePane")) $("insSciencePane").classList.toggle("hidden", tab !== "science");
    if ($("insMathbotPane")) $("insMathbotPane").classList.toggle("hidden", tab !== "mathbot");
    if ($("insBlackholesPane")) $("insBlackholesPane").classList.toggle("hidden", tab !== "blackholes");
    if ($("insClassroomPane")) $("insClassroomPane").classList.toggle("hidden", tab !== "classroom");
    $("insTasksPane").classList.toggle("hidden", tab !== "tasks");
    $("insFilePane").classList.toggle("hidden", tab !== "file");
    $("insDiffsPane").classList.toggle("hidden", tab !== "diffs");
    if (tab === "remote") loadPCRemoteData();
    if (tab === "calc") ensureCalcNotepad(false);
    if (tab === "ascent") ensureLocalGravityAscent(false);
    if (tab === "tasks") loadTasksPanel();
    if (tab === "blackholes") loadBlackHoleNews();
    if (tab === "science") {
      const frame = $("scienceBotFrame");
      if (frame && !frame.getAttribute("src")) {
        frame.setAttribute("src", frame.dataset.src || "/science-proxy/science");
      }
    }
    if (tab === "mathbot") {
      const frame = $("mathBotFrame");
      if (frame && !frame.getAttribute("src")) {
        frame.setAttribute("src", frame.dataset.src || "/mathbot-proxy/");
      }
    }
    if (tab === "classroom") {
      const frame = $("classroomFrame");
      if (frame && !frame.getAttribute("src")) {
        frame.setAttribute("src", frame.dataset.src || "/science-proxy/classroom");
      }
    }
  }

  // ---- The Horizon Dispatch (Black Hole Layman Newsroom) ----
  let _bhNewsData = null;
  let _bhActiveCat = "all";

  function renderBlackHoleNews() {
    const feed = $("bhNewsFeed");
    if (!feed || !_bhNewsData) return;
    const hw = _bhNewsData.hardware || {};
    const badge = $("bhNewsHwBadge");
    if (badge) {
      badge.textContent = hw.v100_detected ? `⚡ V100 (${hw.fp64_tflops_est} TF)` : "🛡️ CPU-Safe · V100 Ready";
    }
    const st = _bhNewsData.summary_stats || {};
    if ($("bhMastheadSub")) {
      $("bhMastheadSub").textContent =
        `${st.stories_count || 0} plain-English stories · HorizonNet Ckpt #${st.checkpoint_num || 0} · ` +
        `${st.sweeps_done || 0}/${st.sweeps_total || 0} lab sweeps verified`;
    }
    const allArts = _bhNewsData.articles || [];
    const shown = _bhActiveCat === "all" ? allArts : allArts.filter((a) => a.category === _bhActiveCat);
    if (!shown.length) {
      feed.innerHTML = `<div class="inspector-empty">No stories in this category yet. Click <strong>🧠 New Study</strong> to run a fresh experiment!</div>`;
      return;
    }
    feed.innerHTML = shown
      .map((a, idx) => {
        const leadCls = a.is_lead && _bhActiveCat === "all" && idx === 0 ? " bh-story-lead" : "";
        const paras = (a.paragraphs || []).map((p) => `<p>${escapeHtml(p)}</p>`).join("");
        return `
          <article class="bh-story-card${leadCls}">
            <div class="bh-story-top">
              <span class="bh-kicker">${escapeHtml(a.kicker || "BLACK HOLE DISPATCH")}</span>
              <span class="bh-verdict-pill tone-${escapeHtml(a.badge_tone || "blue")}">${escapeHtml(a.verdict_badge || "")}</span>
            </div>
            <h3 class="bh-headline">${escapeHtml(a.headline || "")}</h3>
            <p class="bh-deck">${escapeHtml(a.deck || "")}</p>
            <div class="bh-byline-row">
              <span>${escapeHtml(a.byline || "By HorizonBot")}</span>
              <span>${escapeHtml(a.read_time || "2 min read")} · ${escapeHtml(a.published || "")}</span>
            </div>
            ${
              a.hero_stat
                ? `<div class="bh-stat-callout"><span class="bh-stat-num">${escapeHtml(a.hero_stat)}</span><span class="bh-stat-lbl">${escapeHtml(a.hero_label || "")}</span></div>`
                : ""
            }
            <div class="bh-body">${paras}</div>
            ${
              a.what_it_means
                ? `<div class="bh-takeaway"><strong>In Plain English:</strong> ${escapeHtml(a.what_it_means)}</div>`
                : ""
            }
            ${
              a.how_we_checked
                ? `<details class="bh-verify-details"><summary>🔬 Verify the real lab data</summary><p>${escapeHtml(a.how_we_checked)}</p></details>`
                : ""
            }
            <div class="bh-story-actions">
              <button class="mini-btn bh-ask-story-btn" type="button" data-headline="${escapeHtml(a.headline || "")}">💬 Ask Navi to Explain More</button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function loadBlackHoleNews(force = false) {
    const feed = $("bhNewsFeed");
    if (!feed) return;
    if (_bhNewsData && !force) {
      renderBlackHoleNews();
      return;
    }
    feed.innerHTML = `<div class="inspector-empty">Fetching latest Black Hole stories from HorizonBot…</div>`;
    try {
      _bhNewsData = await api("/api/blackholes/news");
      renderBlackHoleNews();
    } catch (err) {
      feed.innerHTML = `<div class="inspector-empty">Could not load Black Hole stories: ${escapeHtml(err.message || err)}</div>`;
    }
  }

  // ---- Background Tasks, Automations, Subagents & MCP ----
  async function loadTasksPanel() {
    await Promise.all([loadBgTasks(), loadAutomations(), loadSubagents()]);
  }

  async function loadBgTasks() {
    try {
      const tasks = await api("/api/tasks");
      const runningCount = tasks.filter((t) => t.status === "running").length;
      $("tasksCountBadge").textContent = String(runningCount || tasks.length);
      $("bgTasksList").innerHTML = tasks.length
        ? tasks
            .map(
              (t) => `
              <div class="task-item-card">
                <div class="task-item-head">
                  <strong>${escapeHtml(t.title)}</strong>
                  <span class="tool-status ${t.status === "running" ? "running" : t.status === "done" ? "ok" : "err"}">${escapeHtml(t.status)}</span>
                </div>
                <pre class="remote-cmd-out" style="margin:0;max-height:130px;">${escapeHtml(t.tail || "(no output yet)")}</pre>
                <div style="display:flex;gap:6px;">
                  ${t.status === "running" ? `<button class="btn-danger" data-kill-task="${t.id}" style="padding:4px 9px;font-size:11.5px;">Kill</button>` : ""}
                  <button class="mini-btn" data-refresh-task="${t.id}">Refresh Log</button>
                </div>
              </div>`
            )
            .join("")
        : `<div class="muted small">No background tasks yet.</div>`;
    } catch {}
  }

  async function loadAutomations() {
    try {
      const autos = await api("/api/automations");
      $("autosList").innerHTML = autos.length
        ? autos
            .map(
              (a) => `
              <div class="task-item-card">
                <div class="task-item-head">
                  <strong>${escapeHtml(a.name)}</strong>
                  <span class="muted small">every ${a.interval_minutes}m · ${escapeHtml(a.last_status)}</span>
                </div>
                <div class="muted small">${escapeHtml(a.prompt)}</div>
                ${a.last_output ? `<pre class="remote-cmd-out" style="margin:0;max-height:100px;">${escapeHtml(a.last_output)}</pre>` : ""}
                <div style="display:flex;gap:6px;flex-wrap:wrap;">
                  <button class="mini-btn" data-run-auto="${a.id}">▶ Run Now</button>
                  <button class="mini-btn" data-toggle-auto="${a.id}" data-auto-enabled="${a.enabled ? "1" : "0"}">${a.enabled ? "Pause" : "Resume"}</button>
                  <button class="mini-btn" data-del-auto="${a.id}">Delete</button>
                </div>
              </div>`
            )
            .join("")
        : `<div class="muted small">No scheduled automations yet.</div>`;
    } catch {}
  }

  async function loadSubagents() {
    try {
      const subs = await api(`/api/subagents${state.activeConvId ? "?conversation_id=" + encodeURIComponent(state.activeConvId) : ""}`);
      $("subagentsList").innerHTML = subs.length
        ? subs
            .map(
              (s) => `
              <div class="task-item-card">
                <div class="task-item-head">
                  <strong>${escapeHtml(s.role)}</strong>
                  <span class="tool-status ${s.status === "running" ? "running" : s.status === "done" ? "ok" : "err"}">${escapeHtml(s.status)}</span>
                </div>
                <div class="muted small">${escapeHtml(s.model)} · ${s.steps_used} step(s)</div>
                ${s.result ? `<pre class="remote-cmd-out" style="margin:0;max-height:110px;">${escapeHtml(s.result)}</pre>` : ""}
              </div>`
            )
            .join("")
        : `<div class="muted small">No subagents delegated yet.</div>`;
    } catch {}
  }

  async function loadMcpServers() {
    try {
      const list = await api("/api/mcp/servers");
      $("mcpList").innerHTML = list.length
        ? list
            .map(
              (s) => `
              <div class="task-item-card">
                <div class="task-item-head">
                  <strong>${escapeHtml(s.name)}</strong>
                  <span class="tool-status ${s.connected ? "ok" : "running"}">${s.connected ? `Connected (${s.tools.length} tools)` : "Disconnected"}</span>
                </div>
                <div class="muted small" style="font-family:var(--font-mono);">${escapeHtml(s.command)} ${escapeHtml((s.args || []).join(" "))}</div>
                ${s.tools.length ? `<div class="muted small">Tools: ${escapeHtml(s.tools.join(", "))}</div>` : ""}
                <div style="display:flex;gap:6px;">
                  <button class="mini-btn" data-connect-mcp="${escapeHtml(s.name)}">Connect &amp; Discover</button>
                  <button class="mini-btn" data-del-mcp="${escapeHtml(s.name)}">Delete</button>
                </div>
              </div>`
            )
            .join("")
        : `<div class="muted small">No MCP servers configured. Add any stdio MCP server above.</div>`;
    } catch {}
  }

  function syncMobileNav(view) {
    document.querySelectorAll(".mobile-nav-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mobileView === view);
    });
    if (window._lgUpdateSplitView) window._lgUpdateSplitView(view);
  }

  // ---- Workspace Files & Git ----
  async function loadFileTree() {
    if (!state.activeConv) return;
    try {
      const data = await api(`/api/workspace/tree?workspace=${encodeURIComponent(state.activeConv.workspace_path)}&max_depth=3`);
      $("fileTree").innerHTML = renderTreeNodes(data.tree || []);
    } catch (err) {
      $("fileTree").innerHTML = `<div class="muted small">${escapeHtml(err.message)}</div>`;
    }
  }

  function renderTreeNodes(nodes) {
    if (!nodes.length) return `<div class="muted small" style="padding:8px;">(empty folder)</div>`;
    return nodes
      .map((n) => {
        if (n.type === "dir") {
          return `
            <div class="tree-node">
              <div class="tree-row tree-dir"><span>📁</span><span>${escapeHtml(n.name)}</span></div>
              <div class="tree-children">${renderTreeNodes(n.children || [])}</div>
            </div>`;
        }
        return `
          <div class="tree-node">
            <div class="tree-row tree-file" data-file-path="${escapeHtml(n.path)}"><span>📄</span><span>${escapeHtml(n.name)}</span></div>
          </div>`;
      })
      .join("");
  }

  async function openWorkspaceFile(relPath, jumpLine) {
    if (!state.activeConv) return;
    try {
      const data = await api(
        `/api/workspace/file?workspace=${encodeURIComponent(state.activeConv.workspace_path)}&path=${encodeURIComponent(relPath)}`
      );
      state.openFilePath = data.path;
      $("openFileName").textContent = data.path;
      const editor = $("fileEditor");
      editor.value = data.content;
      $("saveFileBtn").classList.remove("hidden");
      switchInspectorTab("file");
      $("inspector").classList.remove("hidden");
      $("inspector").classList.add("open");
      $("sidebar").classList.remove("open");

      const lineBadge = $("openFileLineBadge");
      const targetLine = Number(jumpLine || 0);
      if (targetLine > 0) {
        lineBadge.textContent = `L${targetLine}`;
        lineBadge.classList.remove("hidden");
        const lines = data.content.split("\n");
        let startIdx = 0;
        for (let k = 0; k < Math.min(targetLine - 1, lines.length); k++) {
          startIdx += lines[k].length + 1;
        }
        const endIdx = startIdx + (lines[targetLine - 1] ? lines[targetLine - 1].length : 0);
        editor.focus();
        editor.setSelectionRange(startIdx, endIdx);
        editor.scrollTop = Math.max(0, (targetLine - 6) * 19.5);
      } else {
        lineBadge.classList.add("hidden");
      }
    } catch (err) {
      alert(`Cannot open file: ${err.message}`);
    }
  }

  async function loadGitStatus() {
    if (!state.activeConv) return;
    try {
      const g = await api(`/api/workspace/git?workspace=${encodeURIComponent(state.activeConv.workspace_path)}`);
      $("gitOutput").textContent = !g.is_repo
        ? "Not a Git repository."
        : [g.status || "(clean working tree)", g.diff_stat].filter(Boolean).join("\n\n");
    } catch {
      $("gitOutput").textContent = "Git status unavailable.";
    }
  }

  function renderDiffs() {
    $("diffCountBadge").textContent = String(state.diffs.length);
    const list = $("diffsList");
    if (state.diffs.length === 0) {
      list.innerHTML = `<div class="inspector-empty">File edits made by the agent will appear here as unified diffs.</div>`;
      return;
    }
    list.innerHTML = state.diffs
      .slice()
      .reverse()
      .map(
        (d) => `
        <div class="diff-block">
          <div class="diff-header">${escapeHtml(d.path)}</div>
          ${renderDiffHtml(d.diff)}
        </div>`
      )
      .join("");
  }

  // ---- Settings & Tailscale Modal ----
  async function loadMemoriesList() {
    try {
      const ws = state.activeConv ? state.activeConv.workspace_path : "";
      const list = await api(`/api/memories${ws ? "?workspace=" + encodeURIComponent(ws) : ""}`);
      $("memoriesList").innerHTML = list.length
        ? list
            .map(
              (m) => `
              <div class="task-item-card">
                <div class="task-item-head">
                  <strong>${escapeHtml(m.key)}</strong>
                  <span class="muted small">${escapeHtml(m.scope)}</span>
                </div>
                <div class="muted small">${escapeHtml(m.content)}</div>
                <div><button class="mini-btn" data-del-mem="${escapeHtml(m.id)}">Delete</button></div>
              </div>`
            )
            .join("")
        : `<div class="muted small">No persistent memories saved yet. Use <code>/learn key: fact</code> in chat!</div>`;
    } catch {}
  }

  const SLASH_COMMANDS = [
    { cmd: "/plan", desc: "Toggle Plan Mode (draft implementation_plan.md before editing)" },
    { cmd: "/compact", desc: "Summarize & compact this conversation to free GPU context" },
    { cmd: "/learn ", desc: "Save a persistent rule/memory across chats (e.g. /learn gpu: RX 9060 XT)" },
    { cmd: "/memory", desc: "Open Persistent Memories & Tool Packs in Settings" },
    { cmd: "/unload", desc: "Ask agent to unload active Ollama model & free 16GB VRAM" },
  ];

  function updateSlashMenu(val) {
    const menu = $("slashMenu");
    if (!val.startsWith("/") || val.includes(" ")) {
      menu.classList.add("hidden");
      return;
    }
    const q = val.toLowerCase();
    const matches = SLASH_COMMANDS.filter((c) => c.cmd.toLowerCase().startsWith(q));
    if (!matches.length) {
      menu.classList.add("hidden");
      return;
    }
    menu.classList.remove("hidden");
    menu.innerHTML = matches
      .map(
        (c) => `
        <button type="button" class="slash-item" data-slash-pick="${escapeHtml(c.cmd)}">
          <span class="slash-cmd">${escapeHtml(c.cmd.trim())}</span>
          <span class="muted small">${escapeHtml(c.desc)}</span>
        </button>`
      )
      .join("");
  }

  async function handleSlashCommand(text) {
    const low = text.toLowerCase();
    if (low === "/plan") {
      state.planMode = !state.planMode;
      $("planModeToggle").classList.toggle("active", state.planMode);
      return true;
    }
    if (low === "/memory" || low === "/tools") {
      openSettingsModal();
      return true;
    }
    if (low === "/compact") {
      if (!state.activeConvId) return true;
      setFocus("Compacting conversation…");
      try {
        const res = await api(`/api/conversations/${state.activeConvId}/compact`, { method: "POST" });
        if (res.compacted) {
          await selectConversation(state.activeConvId);
          updateContextMeter(0, state.settings.num_ctx);
        } else {
          appendErrorBanner(res.detail || "Nothing to compact.");
        }
      } catch (err) {
        appendErrorBanner(`Compact failed: ${err.message}`);
      } finally {
        setFocus("");
      }
      return true;
    }
    if (low.startsWith("/learn ")) {
      const rest = text.slice(7).trim();
      if (!rest) return true;
      let key = "rule-" + Math.random().toString(36).slice(2, 6);
      let content = rest;
      if (rest.includes(":")) {
        const idx = rest.indexOf(":");
        key = rest.slice(0, idx).trim() || key;
        content = rest.slice(idx + 1).trim() || rest;
      }
      await api("/api/memories", {
        method: "POST",
        body: JSON.stringify({
          key,
          content,
          scope: "global",
          workspace_path: state.activeConv ? state.activeConv.workspace_path : "",
        }),
      });
      const row = document.createElement("div");
      row.className = "msg-row";
      row.innerHTML = `<div class="md-alert tip"><div class="md-alert-title">SAVED MEMORY</div><div><strong>${escapeHtml(key)}</strong>: ${escapeHtml(content)}</div></div>`;
      $("chatStream").appendChild(row);
      scrollChatToBottom();
      return true;
    }
    if (low === "/unload") {
      sendMessage("Use the ollama_gpu tool with action 'unload' to unload the currently loaded Ollama model and free VRAM.", false);
      return true;
    }
    return false;
  }

  async function openSettingsModal() {
    const s = state.settings;
    $("setProvider").value = s.provider || "ollama";
    $("setModel").value = s.model || "qwen2.5-coder:14b";
    $("setOllamaHost").value = s.ollama_host || "http://127.0.0.1:11434";
    $("setBaseUrl").value = s.base_url || "http://127.0.0.1:1234/v1";
    $("setNumCtx").value = String(s.num_ctx || 32768);
    $("setTemperature").value = String(s.temperature ?? 0.2);
    $("setApprovalMode").value = s.approval_mode || "ask_commands";
    $("setMaxSteps").value = String(s.max_steps || 20);
    $("setFullControl").checked = s.full_control_mode !== false;
    $("setAuthEnabled").checked = s.auth_enabled !== false;
    $("setCpuOnly").checked = Boolean(s.cpu_only);
    $("setThinking").checked = s.thinking_enabled !== false;
    const packs = s.tool_packs || {};
    $("packCoding").checked = packs.coding !== false;
    $("packPc").checked = packs.pc_control !== false;
    $("packWeb").checked = packs.web_subagents !== false;
    $("packMemory").checked = packs.memory_ollama !== false;
    $("connectionTestResult").textContent = "";
    syncProviderFields();
    $("settingsModal").classList.remove("hidden");
    loadMcpServers();
    loadMemoriesList();

    try {
      const ts = await api("/api/tailscale");
      state.tailscale = ts;
      $("tsUrlText").textContent = ts.tailscale_url || (ts.installed ? "Tailscale installed — sign in to connect" : "Tailscale not detected");
      $("tsDnsText").textContent = ts.magicdns_url || "—";
      $("tsServeCmd").textContent = ts.https_serve_cmd || "tailscale serve --bg 8420";
      $("currentPasscodeText").textContent = ts.passcode || "••••••";
    } catch {}
  }

  function syncProviderFields() {
    const p = $("setProvider").value;
    $("ollamaHostField").classList.toggle("hidden", p !== "ollama");
    $("baseUrlField").classList.toggle("hidden", p === "ollama");
    if (p === "lmstudio" && $("setBaseUrl").value.includes("11434")) {
      $("setBaseUrl").value = "http://127.0.0.1:1234/v1";
    }
  }

  function renderPresetsInModal() {
    $("presetsGrid").innerHTML = state.presets
      .map(
        (p) => `
        <div class="preset-card">
          <div class="preset-head">
            <span class="preset-title">${escapeHtml(p.name)}</span>
            <div style="display:flex;gap:5px;align-items:center;">
              ${p.vision ? `<span class="vision-tag">VISION</span>` : ""}
              <span class="preset-vram">~${p.vram_estimate_gb} GB</span>
            </div>
          </div>
          <div class="muted small">${escapeHtml(p.strengths)}</div>
          <div class="preset-cmd">ollama pull ${escapeHtml(p.ollama_tag)}</div>
          <div class="preset-actions">
            <button class="mini-btn" data-use-preset="${escapeHtml(p.ollama_tag)}" data-preset-ctx="${p.recommended_ctx}">Use Preset</button>
            <button class="mini-btn" data-copy-text="ollama pull ${escapeHtml(p.ollama_tag)}">Copy Pull Cmd</button>
          </div>
        </div>`
      )
      .join("");
    $("tipsList").innerHTML = state.tips.map((t) => `<li>${escapeHtml(t)}</li>`).join("");
  }

  // ---- Full-Screen Live Desktop (Trackpad Sling + 3-Finger Phone Keyboard) ----
  function showFsToast(msg) {
    const el = $("fsToast");
    el.textContent = msg;
    el.classList.remove("hidden");
    if (state.fs.toastTimer) clearTimeout(state.fs.toastTimer);
    state.fs.toastTimer = setTimeout(() => el.classList.add("hidden"), 2200);
  }

  function updateFsCursorVisual() {
    const cur = $("fsCursor");
    const fs = state.fs;
    const pctX = Math.max(0, Math.min(100, (fs.curX / Math.max(1, fs.screenW)) * 100));
    const pctY = Math.max(0, Math.min(100, (fs.curY / Math.max(1, fs.screenH)) * 100));
    cur.style.left = `${pctX}%`;
    cur.style.top = `${pctY}%`;
    cur.classList.toggle("dragging", fs.dragging);
  }

  function triggerFsRipple() {
    const rip = $("fsRipple");
    const fs = state.fs;
    rip.style.left = `${(fs.curX / Math.max(1, fs.screenW)) * 100}%`;
    rip.style.top = `${(fs.curY / Math.max(1, fs.screenH)) * 100}%`;
    rip.classList.remove("hidden");
    rip.style.animation = "none";
    void rip.offsetWidth;
    rip.style.animation = "";
  }

  function stopSlingInertia() {
    if (state.fs.flingRaf) {
      cancelAnimationFrame(state.fs.flingRaf);
      state.fs.flingRaf = null;
    }
    state.fs.vx = 0;
    state.fs.vy = 0;
  }

  function queueCursorSync() {
    state.fs.moveDirty = true;
    state.fs.lastMoveSentAt = performance.now();
    if (!state.fs.moveInFlight) flushCursorSync();
  }

  async function flushCursorSync() {
    const fs = state.fs;
    if (!fs.moveDirty || fs.moveInFlight) return;
    fs.moveDirty = false;
    fs.moveInFlight = true;
    fs.lastMoveSentAt = performance.now();
    const tx = Math.round(fs.curX);
    const ty = Math.round(fs.curY);
    try {
      await fetch("/api/pc/action", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "move", x: tx, y: ty }),
      });
    } catch {
    } finally {
      fs.moveInFlight = false;
      fs.lastMoveSentAt = performance.now();
      if (fs.moveDirty && fs.active) {
        setTimeout(flushCursorSync, 12);
      }
    }
  }

  function startSlingInertia(vx, vy) {
    stopSlingInertia();
    const fs = state.fs;
    fs.vx = vx;
    fs.vy = vy;
    const friction = 0.89;
    let lastTs = performance.now();

    function step(now) {
      if (!fs.active) {
        fs.flingRaf = null;
        return;
      }
      const dt = Math.min(32, Math.max(8, now - lastTs)) / 16.67;
      lastTs = now;

      fs.curX = Math.max(0, Math.min(fs.screenW - 1, fs.curX + fs.vx * dt));
      fs.curY = Math.max(0, Math.min(fs.screenH - 1, fs.curY + fs.vy * dt));
      fs.vx *= Math.pow(friction, dt);
      fs.vy *= Math.pow(friction, dt);

      updateFsCursorVisual();
      queueCursorSync();

      if (Math.hypot(fs.vx, fs.vy) > 0.7) {
        fs.flingRaf = requestAnimationFrame(step);
      } else {
        fs.flingRaf = null;
        fs.vx = 0;
        fs.vy = 0;
        queueCursorSync();
      }
    }
    fs.flingRaf = requestAnimationFrame(step);
  }

  async function sendFsAction(payload) {
    try {
      await fetch("/api/pc/action", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {}
  }

  function updateFullKbLabels() {
    const fs = state.fs;
    const kb = $("fsKbBar");
    kb.querySelectorAll("[data-mod]").forEach((btn) => {
      btn.classList.toggle("mod-active", Boolean(fs.mods[btn.dataset.mod]));
    });
    const capsBtn = $("kbCapsBtn");
    if (capsBtn) capsBtn.classList.toggle("mod-active", fs.caps);

    kb.querySelectorAll("[data-ch]").forEach((btn) => {
      const ch = btn.dataset.ch;
      const sh = btn.dataset.sh || ch;
      const isLetter = /^[a-z]$/.test(ch);
      const useShift = isLetter ? fs.mods.shift !== fs.caps : fs.mods.shift;
      btn.textContent = useShift ? sh : ch;
    });
  }

  function releaseAllFsMods() {
    const fs = state.fs;
    for (const m of ["ctrl", "alt", "shift", "win"]) {
      if (fs.mods[m]) {
        fs.mods[m] = false;
        sendFsAction({ action: "key_up", key: m });
      }
    }
    updateFullKbLabels();
  }

  function blurAnyNativeInput() {
    const ae = document.activeElement;
    if (ae && (ae.tagName === "INPUT" || ae.tagName === "TEXTAREA") && typeof ae.blur === "function") {
      ae.blur();
    }
  }

  function renderDrawerPreview() {
    const fs = state.fs;
    const txtEl = $("fsDrawerText");
    const box = $("fsDrawerPreview");
    txtEl.textContent = fs.drawerText;
    box.scrollLeft = box.scrollWidth;
    $("fsDrawerModeBtn").textContent = fs.drawerDraftMode ? "Draft" : "Live";
    $("fsDrawerModeBtn").classList.toggle("mod-active", fs.drawerDraftMode);
    $("fsDrawerSendBtn").classList.toggle("hidden", !fs.drawerDraftMode);
    const acBtn = $("fsAcToggleBtn");
    if (acBtn) {
      acBtn.textContent = fs.autocorrect ? "AC: On" : "AC: Off";
      acBtn.classList.toggle("mod-active", fs.autocorrect);
    }
  }

  function getTrailingWordInfo(text) {
    const m = String(text || "").match(/([A-Za-z']+)$/);
    if (!m) return null;
    return { word: m[1], start: text.length - m[1].length };
  }

  function updateLiveTypingSuggestions() {
    const fs = state.fs;
    if (!fs.autocorrect || !window.LGSwipe || !window.LGSwipe.autocorrectWord) {
      renderSwipeSuggestions([]);
      return;
    }
    const info = getTrailingWordInfo(fs.drawerText);
    if (!info) {
      renderSwipeSuggestions([]);
      return;
    }
    const res = window.LGSwipe.autocorrectWord(info.word);
    renderSwipeSuggestions(res.suggestions || [], "typing");
  }

  function renderSwipeSuggestions(words, source = "swipe", undoRaw = null) {
    const bar = $("fsSwipeSuggestions");
    const chips = [];
    if (undoRaw) {
      chips.push(
        `<button type="button" class="fs-sugg-chip" data-undo-ac="1" title="Revert autocorrect">↩ "${escapeHtml(undoRaw)}"</button>`
      );
    }
    (words || []).forEach((w, i) => {
      chips.push(
        `<button type="button" class="fs-sugg-chip ${i === 0 ? "primary" : ""}" data-sugg-word="${escapeHtml(w)}" data-sugg-src="${source}">${escapeHtml(w)}</button>`
      );
    });
    if (!chips.length) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }
    bar.classList.remove("hidden");
    bar.innerHTML = chips.join("");
  }

  async function replaceDrawerSuffix(oldLen, newText) {
    const fs = state.fs;
    fs.drawerText = fs.drawerText.slice(0, Math.max(0, fs.drawerText.length - oldLen)) + newText;
    renderDrawerPreview();
    if (!fs.drawerDraftMode) {
      for (let i = 0; i < oldLen; i++) {
        await sendFsAction({ action: "press_key", key: "backspace" });
      }
      if (newText) await sendFsAction({ action: "type_text", text: newText });
    }
  }

  async function maybeAutocorrectBeforeBoundary(boundaryChar) {
    const fs = state.fs;
    if (!fs.autocorrect || !window.LGSwipe || !window.LGSwipe.autocorrectWord) return false;
    const info = getTrailingWordInfo(fs.drawerText);
    if (!info) return false;
    const res = window.LGSwipe.autocorrectWord(info.word);
    if (!res.auto || res.auto === info.word) return false;

    const raw = info.word;
    const fixed = res.auto;
    const replacement = fixed + boundaryChar;
    fs.lastAutoUndo = { raw, fixed, suffix: boundaryChar };
    fs.lastSwipedLen = 0;
    await replaceDrawerSuffix(raw.length, replacement);
    renderSwipeSuggestions([], "undo", raw);
    return true;
  }

  function appendTypedTextToDrawerAndPC(str, isSwipeWord) {
    const fs = state.fs;
    if (!str) return;
    let out = str;
    if (isSwipeWord) {
      const needsSpace = fs.drawerText.length > 0 && !/[\s(\[{/\\]$/.test(fs.drawerText);
      if (needsSpace) out = " " + out;
      fs.lastSwipedLen = out.length;
    } else {
      fs.lastSwipedLen = 0;
    }
    fs.drawerText = (fs.drawerText + out).slice(-240);
    renderDrawerPreview();
    if (!fs.drawerDraftMode) {
      sendFsAction({ action: "type_text", text: out });
    }
  }

  function openFsKeyboard() {
    blurAnyNativeInput();
    const fs = state.fs;
    fs.kbOpen = true;
    $("fsKbBar").classList.remove("hidden");
    $("fsKbBtn").classList.add("active");
    updateFullKbLabels();
    renderDrawerPreview();
  }

  function closeFsKeyboard() {
    blurAnyNativeInput();
    const fs = state.fs;
    fs.kbOpen = false;
    releaseAllFsMods();
    $("fsKbBar").classList.add("hidden");
    $("fsKbBtn").classList.remove("active");
  }

  function toggleFsKeyboard() {
    if (state.fs.kbOpen) closeFsKeyboard();
    else openFsKeyboard();
  }

  async function openFullscreenDesktop() {
    blurAnyNativeInput();
    const fs = state.fs;
    if (fs.active) return;
    fs.active = true;
    $("desktopFullscreen").classList.remove("hidden");

    // Try native browser fullscreen (gracefully ignored if browser disallows)
    try {
      const rootEl = $("desktopFullscreen");
      if (rootEl.requestFullscreen) rootEl.requestFullscreen().catch(() => {});
      else if (rootEl.webkitRequestFullscreen) rootEl.webkitRequestFullscreen();
    } catch {}

    try {
      const c = await api("/api/pc/cursor");
      fs.screenW = c.screen_width || 1920;
      fs.screenH = c.screen_height || 1080;
      fs.curX = c.x || Math.round(fs.screenW / 2);
      fs.curY = c.y || Math.round(fs.screenH / 2);
      updateFsCursorVisual();
    } catch {}

    showFsToast("Slide: sling mouse · Tap: click · 2-tap: right click · 3-tap: keyboard");
    startFsStreamLoop();
  }

  function closeFullscreenDesktop() {
    const fs = state.fs;
    if (!fs.active) return;
    fs.active = false;
    stopSlingInertia();
    closeFsKeyboard();
    if (fs.dragging) {
      fs.dragging = false;
      $("fsDragBtn").textContent = "Drag: Off";
      $("fsDragBtn").classList.remove("active");
      sendFsAction({ action: "mouse_up" });
    }
    if (fs.cursorPollTimer) {
      clearInterval(fs.cursorPollTimer);
      fs.cursorPollTimer = null;
    }
    $("fsScreenImg").removeAttribute("src");
    $("desktopFullscreen").classList.add("hidden");
    try {
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    } catch {}
  }

  function applyFsMjpegStream() {
    const fs = state.fs;
    if (!fs.active) return;
    const qMap = {
      fast: { w: 1280, q: 62, fps: 45, label: "MJPEG · Fast" },
      hd: { w: 1920, q: 76, fps: 35, label: "MJPEG · HD" },
      ultra: { w: 0, q: 90, fps: 24, label: "MJPEG · Ultra" },
    };
    const qp = qMap[fs.qualityPreset] || qMap.hd;
    $("fsFpsLabel").textContent = qp.label;
    $("fsScreenImg").src = `/api/pc/stream.mjpg?w=${qp.w}&q=${qp.q}&fps=${qp.fps}&t=${Date.now()}`;
  }

  function startFsStreamLoop() {
    const fs = state.fs;
    applyFsMjpegStream();

    // Light background cursor/dimension sync only while idle (never blocks frame streaming!)
    if (fs.cursorPollTimer) clearInterval(fs.cursorPollTimer);
    fs.cursorPollTimer = setInterval(async () => {
      if (!fs.active || fs.touchActive || fs.moveInFlight || fs.flingRaf || fs.moveDirty) return;
      const reqStart = performance.now();
      if (reqStart < fs.lastMoveSentAt + 1200) return;
      try {
        const c = await api("/api/pc/cursor");
        if (c.screen_width > 0 && c.screen_height > 0) {
          fs.screenW = c.screen_width;
          fs.screenH = c.screen_height;
        }
        if (reqStart > fs.lastMoveSentAt + 1200 && !fs.touchActive && !fs.moveInFlight && !fs.flingRaf) {
          fs.curX = c.x;
          fs.curY = c.y;
          updateFsCursorVisual();
        }
      } catch {}
    }, 1400);
  }

  function bindFullscreenGestures() {
    const stage = $("fsStage");
    const fs = state.fs;

    let maxTouches = 0;
    let gestureStartTime = 0;
    let totalMoveDist = 0;
    let lastX = 0;
    let lastY = 0;
    let lastTouchTime = 0;
    let velX = 0;
    let velY = 0;
    let lastTapTime = 0;
    let twoFingerLastY = 0;

    stage.addEventListener(
      "touchstart",
      (e) => {
        if (!fs.active) return;
        e.preventDefault();
        fs.touchActive = true;
        fs.lastMoveSentAt = performance.now();
        blurAnyNativeInput();
        stopSlingInertia();

        const count = e.touches.length;
        if (count > maxTouches) maxTouches = count;
        if (count === 1) {
          gestureStartTime = performance.now();
          totalMoveDist = 0;
          lastX = e.touches[0].clientX;
          lastY = e.touches[0].clientY;
          lastTouchTime = gestureStartTime;
          velX = 0;
          velY = 0;
        } else if (count === 2) {
          twoFingerLastY = (e.touches[0].clientY + e.touches[1].clientY) / 2;
        }
      },
      { passive: false }
    );

    stage.addEventListener(
      "touchmove",
      (e) => {
        if (!fs.active) return;
        e.preventDefault();
        const now = performance.now();

        // 2-finger vertical scroll
        if (e.touches.length === 2) {
          const avgY = (e.touches[0].clientY + e.touches[1].clientY) / 2;
          const dy = avgY - twoFingerLastY;
          if (Math.abs(dy) >= 12) {
            twoFingerLastY = avgY;
            totalMoveDist += Math.abs(dy);
            const wheelDelta = Math.round(dy * 9);
            sendFsAction({ action: "scroll", x: Math.round(fs.curX), y: Math.round(fs.curY), dy: wheelDelta });
          }
          return;
        }

        // 1-finger slide -> Trackpad Sling movement
        if (e.touches.length === 1 && maxTouches === 1) {
          const t = e.touches[0];
          const rawDx = t.clientX - lastX;
          const rawDy = t.clientY - lastY;
          const dt = Math.max(4, now - lastTouchTime);
          lastX = t.clientX;
          lastY = t.clientY;
          lastTouchTime = now;
          totalMoveDist += Math.hypot(rawDx, rawDy);

          if (fs.mode === "direct") {
            const rect = $("fsScreenImg").getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
              fs.curX = Math.max(0, Math.min(fs.screenW - 1, ((t.clientX - rect.left) / rect.width) * fs.screenW));
              fs.curY = Math.max(0, Math.min(fs.screenH - 1, ((t.clientY - rect.top) / rect.height) * fs.screenH));
              updateFsCursorVisual();
              queueCursorSync();
            }
            return;
          }

          // Dynamic pointer acceleration: precise when slow, fast when slinging
          const speedPxPerMs = Math.hypot(rawDx, rawDy) / dt;
          const accel = 1 + Math.min(2.8, speedPxPerMs * 1.45);
          const scale = fs.sensitivity * accel;
          const moveX = rawDx * scale;
          const moveY = rawDy * scale;

          fs.curX = Math.max(0, Math.min(fs.screenW - 1, fs.curX + moveX));
          fs.curY = Math.max(0, Math.min(fs.screenH - 1, fs.curY + moveY));

          // Smoothed per-frame (16.67ms) velocity for sling inertia on release
          const instVx = (moveX / dt) * 16.67;
          const instVy = (moveY / dt) * 16.67;
          velX = velX * 0.45 + instVx * 0.55;
          velY = velY * 0.45 + instVy * 0.55;

          updateFsCursorVisual();
          queueCursorSync();
        }
      },
      { passive: false }
    );

    stage.addEventListener(
      "touchend",
      (e) => {
        if (!fs.active) return;
        e.preventDefault();

        // Wait until all fingers are lifted to evaluate gesture
        if (e.touches.length > 0) return;
        fs.touchActive = false;
        fs.lastMoveSentAt = performance.now();

        const now = performance.now();
        const dur = now - gestureStartTime;

        // 3-FINGER TAP -> Pop up / toggle Phone Keyboard!
        if (maxTouches >= 3 && totalMoveDist < 45 && dur < 500) {
          toggleFsKeyboard();
          showFsToast(fs.kbOpen ? "Keyboard opened (3-finger tap)" : "Keyboard hidden");
          maxTouches = 0;
          return;
        }

        // 2-FINGER TAP -> Right Click
        if (maxTouches === 2 && totalMoveDist < 28 && dur < 380) {
          triggerFsRipple();
          sendFsAction({ action: "right_click_here", x: Math.round(fs.curX), y: Math.round(fs.curY) });
          maxTouches = 0;
          return;
        }

        // 1-FINGER TAP -> Left Click / Double Click
        if (maxTouches === 1 && totalMoveDist < 14 && dur < 300) {
          if (fs.mode === "direct" && e.changedTouches.length) {
            const t = e.changedTouches[0];
            const rect = $("fsScreenImg").getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
              fs.curX = Math.max(0, Math.min(fs.screenW - 1, ((t.clientX - rect.left) / rect.width) * fs.screenW));
              fs.curY = Math.max(0, Math.min(fs.screenH - 1, ((t.clientY - rect.top) / rect.height) * fs.screenH));
              updateFsCursorVisual();
            }
          }
          triggerFsRipple();
          const isDouble = now - lastTapTime < 280;
          lastTapTime = now;
          sendFsAction({
            action: isDouble ? "double_click_here" : "click_here",
            x: Math.round(fs.curX),
            y: Math.round(fs.curY),
          });
          maxTouches = 0;
          return;
        }

        // 1-FINGER FAST SLIDE RELEASE -> Sling / Inertia Glide!
        if (maxTouches === 1 && fs.mode === "sling" && now - lastTouchTime < 90) {
          const speed = Math.hypot(velX, velY);
          if (speed > 6.5) {
            startSlingInertia(Math.max(-95, Math.min(95, velX)), Math.max(-95, Math.min(95, velY)));
          }
        }

        maxTouches = 0;
      },
      { passive: false }
    );

    // Desktop mouse fallback inside full-screen mode (in case testing on PC browser)
    let mouseDown = false;
    stage.addEventListener("mousedown", (e) => {
      if (!fs.active) return;
      mouseDown = true;
      const rect = $("fsScreenImg").getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        fs.curX = Math.max(0, Math.min(fs.screenW - 1, ((e.clientX - rect.left) / rect.width) * fs.screenW));
        fs.curY = Math.max(0, Math.min(fs.screenH - 1, ((e.clientY - rect.top) / rect.height) * fs.screenH));
        updateFsCursorVisual();
        triggerFsRipple();
        sendFsAction({
          action: e.button === 2 ? "right_click_here" : "click_here",
          x: Math.round(fs.curX),
          y: Math.round(fs.curY),
        });
      }
    });
    window.addEventListener("mouseup", () => (mouseDown = false));
    stage.addEventListener("mousemove", (e) => {
      if (!fs.active || !mouseDown) return;
      const rect = $("fsScreenImg").getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        fs.curX = Math.max(0, Math.min(fs.screenW - 1, ((e.clientX - rect.left) / rect.width) * fs.screenW));
        fs.curY = Math.max(0, Math.min(fs.screenH - 1, ((e.clientY - rect.top) / rect.height) * fs.screenH));
        updateFsCursorVisual();
        queueCursorSync();
      }
    });
    stage.addEventListener("contextmenu", (e) => {
      if (fs.active) e.preventDefault();
    });

    // Typing Drawer Controls & Autocorrect / Swipe Suggestion Swap
    $("fsAcToggleBtn").addEventListener("click", () => {
      fs.autocorrect = !fs.autocorrect;
      renderDrawerPreview();
      if (!fs.autocorrect) renderSwipeSuggestions([]);
      showFsToast(fs.autocorrect ? "Autocorrect enabled" : "Autocorrect off (raw typing)");
    });

    $("fsDrawerModeBtn").addEventListener("click", () => {
      fs.drawerDraftMode = !fs.drawerDraftMode;
      renderDrawerPreview();
      showFsToast(fs.drawerDraftMode ? "Draft mode: compose then tap Send" : "Live mode: keys type immediately");
    });

    $("fsDrawerClearBtn").addEventListener("click", () => {
      fs.drawerText = "";
      fs.lastSwipedLen = 0;
      fs.lastAutoUndo = null;
      renderDrawerPreview();
      renderSwipeSuggestions([]);
    });

    $("fsDrawerSendBtn").addEventListener("click", async () => {
      if (fs.drawerText) {
        await maybeAutocorrectBeforeBoundary("");
        sendFsAction({ action: "type_text", text: fs.drawerText });
        fs.drawerText = "";
        fs.lastSwipedLen = 0;
        fs.lastAutoUndo = null;
        renderDrawerPreview();
        renderSwipeSuggestions([]);
      }
      sendFsAction({ action: "press_key", key: "enter" });
    });

    $("fsSwipeSuggestions").addEventListener("click", async (e) => {
      const undoBtn = e.target.closest("[data-undo-ac]");
      if (undoBtn && fs.lastAutoUndo) {
        const { raw, fixed, suffix } = fs.lastAutoUndo;
        const expected = fixed + suffix;
        if (fs.drawerText.endsWith(expected)) {
          await replaceDrawerSuffix(expected.length, raw + suffix);
        }
        fs.lastAutoUndo = null;
        renderSwipeSuggestions([]);
        return;
      }

      const chip = e.target.closest("[data-sugg-word]");
      if (!chip) return;
      const replacement = chip.dataset.suggWord;
      const src = chip.dataset.suggSrc || "swipe";

      if (src === "typing") {
        const info = getTrailingWordInfo(fs.drawerText);
        if (info) {
          fs.lastAutoUndo = { raw: info.word, fixed: replacement, suffix: " " };
          await replaceDrawerSuffix(info.word.length, replacement + " ");
          renderSwipeSuggestions([], "undo", info.word);
          return;
        }
      }

      const oldLen = fs.lastSwipedLen || 0;
      if (oldLen > 0) {
        const hadLeadingSpace = fs.drawerText.slice(-oldLen).startsWith(" ");
        const finalWord = hadLeadingSpace ? " " + replacement : replacement;
        fs.lastSwipedLen = finalWord.length;
        await replaceDrawerSuffix(oldLen, finalWord);
      } else {
        appendTypedTextToDrawerAndPC(replacement, true);
      }
      renderSwipeSuggestions([]);
    });

    // Full Built-In On-Screen PC Keyboard + Glide/Swipe Typing Engine
    const keysWrap = $("fsKbKeysWrap");
    const swipeCanvas = $("fsSwipeCanvas");
    const swipeCtx = swipeCanvas.getContext("2d");

    async function handleSingleKeyPress(btn) {
      if (!btn || btn.id === "fsKbHideBtn") return;

      // Sticky / real key_down + key_up modifiers (Ctrl, Alt, Shift, Win)
      if (btn.dataset.mod) {
        const m = btn.dataset.mod;
        fs.mods[m] = !fs.mods[m];
        sendFsAction({ action: fs.mods[m] ? "key_down" : "key_up", key: m });
        updateFullKbLabels();
        return;
      }

      if (btn.dataset.caps) {
        fs.caps = !fs.caps;
        updateFullKbLabels();
        return;
      }

      // Special keys (Tab, Esc, F1-F12, Enter, Backspace, Space, Arrows, Del, etc.)
      if (btn.dataset.k) {
        const k = btn.dataset.k;
        fs.lastSwipedLen = 0;

        // Intercept Ctrl + Alt + Del -> release mods and open Ctrl+Alt+Del Security Menu
        if (k === "delete" && fs.mods.ctrl && fs.mods.alt) {
          releaseAllFsMods();
          $("fsCadModal").classList.remove("hidden");
          return;
        }

        if (k === "backspace") {
          fs.lastAutoUndo = null;
          if (fs.drawerText.length > 0) {
            fs.drawerText = fs.drawerText.slice(0, -1);
            renderDrawerPreview();
          }
          if (!fs.drawerDraftMode) sendFsAction({ action: "press_key", key: "backspace" });
          updateLiveTypingSuggestions();
          return;
        }
        if (k === "space" && !(fs.mods.ctrl || fs.mods.alt || fs.mods.win)) {
          const corrected = await maybeAutocorrectBeforeBoundary(" ");
          if (!corrected) {
            fs.lastAutoUndo = null;
            renderSwipeSuggestions([]);
            appendTypedTextToDrawerAndPC(" ", false);
          }
          return;
        }
        if (k === "enter") {
          await maybeAutocorrectBeforeBoundary("");
          fs.lastAutoUndo = null;
          renderSwipeSuggestions([]);
          if (fs.drawerDraftMode && fs.drawerText) {
            await sendFsAction({ action: "type_text", text: fs.drawerText });
            fs.drawerText = "";
            renderDrawerPreview();
          } else {
            fs.drawerText = "";
            renderDrawerPreview();
          }
          sendFsAction({ action: "press_key", key: "enter" });
          return;
        }

        renderSwipeSuggestions([]);
        sendFsAction({ action: "press_key", key: k });
        if (!(fs.mods.alt && k === "tab")) {
          if (fs.mods.ctrl || fs.mods.alt || fs.mods.win || fs.mods.shift) {
            releaseAllFsMods();
          }
        }
        return;
      }

      // Character keys (letters, numbers, punctuation)
      if (btn.dataset.ch) {
        const ch = btn.dataset.ch;
        const sh = btn.dataset.sh || ch;
        const hasChordMod = fs.mods.ctrl || fs.mods.alt || fs.mods.win;
        if (hasChordMod) {
          renderSwipeSuggestions([]);
          sendFsAction({ action: "press_key", key: ch });
          releaseAllFsMods();
        } else {
          const isLetter = /^[a-z]$/.test(ch);
          const useShift = isLetter ? fs.mods.shift !== fs.caps : fs.mods.shift;
          const outChar = useShift ? sh : ch;
          if (fs.mods.shift) {
            fs.mods.shift = false;
            sendFsAction({ action: "key_up", key: "shift" });
            updateFullKbLabels();
          }

          // Auto-correct preceding word on sentence punctuation (. , ! ? ; :)
          if (/^[.,!?;:]$/.test(outChar)) {
            const corrected = await maybeAutocorrectBeforeBoundary(outChar);
            if (corrected) return;
          }

          fs.lastAutoUndo = null;
          appendTypedTextToDrawerAndPC(outChar, false);
          updateLiveTypingSuggestions();
        }
      }
    }

    // Swipe / Glide gesture tracking on letter keys
    let swActive = false;
    let swIsSwipe = false;
    let swStartBtn = null;
    let swPoints = [];
    let swVisited = [];
    let swKeyCenters = {};
    let swKeyWidth = 30;
    let swWrapRect = null;
    let swLitBtn = null;
    let swHandledTouch = false;

    function clearSwipeCanvas() {
      if (!swipeCtx) return;
      swipeCtx.clearRect(0, 0, swipeCanvas.width, swipeCanvas.height);
    }

    function drawSwipeTrail() {
      if (!swipeCtx || swPoints.length < 2) return;
      clearSwipeCanvas();
      swipeCtx.lineCap = "round";
      swipeCtx.lineJoin = "round";
      for (let i = 1; i < swPoints.length; i++) {
        const frac = i / swPoints.length;
        swipeCtx.beginPath();
        swipeCtx.moveTo(swPoints[i - 1].x, swPoints[i - 1].y);
        swipeCtx.lineTo(swPoints[i].x, swPoints[i].y);
        swipeCtx.strokeStyle = `rgba(56, 189, 248, ${0.2 + frac * 0.75})`;
        swipeCtx.lineWidth = 3 + frac * 6;
        swipeCtx.stroke();
      }
    }

    function snapshotLetterCenters() {
      swWrapRect = keysWrap.getBoundingClientRect();
      swipeCanvas.width = Math.max(1, Math.round(swWrapRect.width));
      swipeCanvas.height = Math.max(1, Math.round(swWrapRect.height));
      swKeyCenters = {};
      let wSum = 0;
      let wCount = 0;
      keysWrap.querySelectorAll("button[data-ch]").forEach((b) => {
        const ch = b.dataset.ch;
        if (/^[a-z]$/.test(ch)) {
          const r = b.getBoundingClientRect();
          swKeyCenters[ch] = {
            x: r.left - swWrapRect.left + r.width / 2,
            y: r.top - swWrapRect.top + r.height / 2,
          };
          wSum += r.width;
          wCount++;
        }
      });
      swKeyWidth = wCount ? wSum / wCount : 30;
    }

    keysWrap.addEventListener(
      "touchstart",
      (e) => {
        if (e.touches.length !== 1) return;
        blurAnyNativeInput();
        const t = e.touches[0];
        const btn = document.elementFromPoint(t.clientX, t.clientY)?.closest("button");
        if (!btn) return;
        // Let the scrollable Fn row scroll natively
        if (btn.closest(".fs-kb-fn-row")) return;

        e.preventDefault();
        swHandledTouch = true;
        swStartBtn = btn;
        swActive = Boolean(btn.dataset.ch && /^[a-z]$/.test(btn.dataset.ch) && !(fs.mods.ctrl || fs.mods.alt || fs.mods.win));
        swIsSwipe = false;
        swPoints = [];
        swVisited = [];
        if (swLitBtn) swLitBtn.classList.remove("swipe-lit");
        swLitBtn = btn;
        btn.classList.add("swipe-lit");

        if (swActive) {
          snapshotLetterCenters();
          swPoints.push({ x: t.clientX - swWrapRect.left, y: t.clientY - swWrapRect.top });
          swVisited.push(btn.dataset.ch);
        }
      },
      { passive: false }
    );

    keysWrap.addEventListener(
      "touchmove",
      (e) => {
        if (!swActive || e.touches.length !== 1) return;
        e.preventDefault();
        const t = e.touches[0];
        const px = t.clientX - swWrapRect.left;
        const py = t.clientY - swWrapRect.top;
        const prev = swPoints[swPoints.length - 1];
        if (!prev || Math.hypot(px - prev.x, py - prev.y) >= 4) {
          swPoints.push({ x: px, y: py });
        }

        const hitBtn = document.elementFromPoint(t.clientX, t.clientY)?.closest("button");
        if (hitBtn && hitBtn !== swLitBtn) {
          if (swLitBtn) swLitBtn.classList.remove("swipe-lit");
          swLitBtn = hitBtn;
          hitBtn.classList.add("swipe-lit");
          if (hitBtn.dataset.ch && /^[a-z]$/.test(hitBtn.dataset.ch)) {
            if (swVisited[swVisited.length - 1] !== hitBtn.dataset.ch) {
              swVisited.push(hitBtn.dataset.ch);
            }
            if (swVisited.length >= 2) swIsSwipe = true;
          }
        }
        if (swIsSwipe) drawSwipeTrail();
      },
      { passive: false }
    );

    keysWrap.addEventListener(
      "touchend",
      (e) => {
        if (!swStartBtn) return;
        e.preventDefault();
        if (swLitBtn) {
          swLitBtn.classList.remove("swipe-lit");
          swLitBtn = null;
        }
        clearSwipeCanvas();

        if (swActive && swIsSwipe && window.LGSwipe) {
          const candidates = window.LGSwipe.decodeSwipe(swPoints, swKeyCenters, swKeyWidth, swVisited);
          if (candidates.length > 0) {
            let best = candidates[0];
            if (fs.caps) best = best.toUpperCase();
            else if (fs.mods.shift) {
              best = best[0].toUpperCase() + best.slice(1);
              fs.mods.shift = false;
              sendFsAction({ action: "key_up", key: "shift" });
              updateFullKbLabels();
            }
            const formattedCandidates = candidates.map((w) =>
              fs.caps ? w.toUpperCase() : best[0] === best[0].toUpperCase() ? w[0].toUpperCase() + w.slice(1) : w
            );
            appendTypedTextToDrawerAndPC(best, true);
            renderSwipeSuggestions(formattedCandidates);
          }
        } else {
          handleSingleKeyPress(swStartBtn);
        }

        swActive = false;
        swIsSwipe = false;
        swStartBtn = null;
        swPoints = [];
        swVisited = [];
        setTimeout(() => (swHandledTouch = false), 350);
      },
      { passive: false }
    );

    // Desktop / Fn-row click fallback
    keysWrap.addEventListener("click", (e) => {
      if (swHandledTouch) return;
      const btn = e.target.closest("button");
      if (btn) handleSingleKeyPress(btn);
    });

    // Ctrl+Alt+Del Menu handlers
    $("fsCadQuickBtn").addEventListener("click", () => {
      releaseAllFsMods();
      $("fsCadModal").classList.remove("hidden");
    });
    $("fsCadCancelBtn").addEventListener("click", () => $("fsCadModal").classList.add("hidden"));
    $("fsCadModal").addEventListener("click", async (e) => {
      if (e.target === $("fsCadModal")) {
        $("fsCadModal").classList.add("hidden");
        return;
      }
      const btn = e.target.closest("[data-cad-action]");
      if (!btn) return;
      const act = btn.dataset.cadAction;
      $("fsCadModal").classList.add("hidden");
      if (act === "taskmgr") {
        await sendFsAction({ action: "task_manager" });
        showFsToast("Opened Task Manager");
      } else if (act === "sas") {
        const res = await api("/api/pc/action", { method: "POST", body: JSON.stringify({ action: "ctrl_alt_del" }) });
        showFsToast(res.ok ? "Sent Windows SAS" : "SAS blocked by Windows — use Task Manager / Lock");
      } else if (["lock", "sleep", "signout", "restart", "shutdown"].includes(act)) {
        if ((act === "restart" || act === "shutdown" || act === "signout") && !confirm(`Confirm ${act.toUpperCase()}?`)) {
          return;
        }
        await api("/api/pc/power", { method: "POST", body: JSON.stringify({ action: act, confirm: true }) });
        showFsToast(`Sent ${act}`);
      }
    });

    // HUD & Keyboard Bar Controls
    $("openFullscreenBtn").addEventListener("click", openFullscreenDesktop);
    $("fsExitBtn").addEventListener("click", closeFullscreenDesktop);
    $("fsKbBtn").addEventListener("click", toggleFsKeyboard);
    $("fsKbHideBtn").addEventListener("click", closeFsKeyboard);
    $("fsHudCollapseBtn").addEventListener("click", () => {
      const hud = $("fsHud");
      hud.classList.toggle("collapsed");
      $("fsHudCollapseBtn").textContent = hud.classList.contains("collapsed") ? "▾" : "▴";
    });
    $("fsModeBtn").addEventListener("click", () => {
      fs.mode = fs.mode === "sling" ? "direct" : "sling";
      $("fsModeBtn").textContent = fs.mode === "sling" ? "Mode: Sling" : "Mode: Direct";
      showFsToast(fs.mode === "sling" ? "Trackpad sling mode active" : "Direct tap-to-point mode active");
    });
    $("fsDragBtn").addEventListener("click", () => {
      fs.dragging = !fs.dragging;
      $("fsDragBtn").textContent = fs.dragging ? "Drag: Hold" : "Drag: Off";
      $("fsDragBtn").classList.toggle("active", fs.dragging);
      updateFsCursorVisual();
      sendFsAction({
        action: fs.dragging ? "mouse_down" : "mouse_up",
        x: Math.round(fs.curX),
        y: Math.round(fs.curY),
      });
    });
    $("fsSensBtn").addEventListener("click", () => {
      const levels = [1.0, 1.6, 2.4];
      const next = levels[(levels.indexOf(fs.sensitivity) + 1) % levels.length];
      fs.sensitivity = next;
      $("fsSensBtn").textContent = `${next}×`;
    });
    $("fsQualBtn").addEventListener("click", () => {
      const order = ["hd", "ultra", "fast"];
      const labels = { hd: "HD", ultra: "Ultra", fast: "Fast" };
      const hints = { hd: "HD (1080p sharp text)", ultra: "Ultra (100% native monitor resolution)", fast: "Fast (720p max FPS)" };
      const next = order[(order.indexOf(fs.qualityPreset) + 1) % order.length];
      fs.qualityPreset = next;
      $("fsQualBtn").textContent = labels[next];
      applyFsMjpegStream();
      showFsToast(`Resolution: ${hints[next]}`);
    });
  }

  // ---- Event Wiring ----
  function bindEvents() {
    // Register PWA Service Worker & handle Android Chrome native Install App prompt
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
    }
    let deferredInstallPrompt = null;
    window.addEventListener("beforeinstallprompt", (e) => {
      e.preventDefault();
      deferredInstallPrompt = e;
      const btn = $("installPwaBtn");
      if (btn) btn.classList.remove("hidden");
    });
    window.addEventListener("appinstalled", () => {
      deferredInstallPrompt = null;
      const btn = $("installPwaBtn");
      if (btn) btn.classList.add("hidden");
    });
    const installBtn = $("installPwaBtn");
    if (installBtn) {
      installBtn.addEventListener("click", async () => {
        if (!deferredInstallPrompt) return;
        deferredInstallPrompt.prompt();
        try {
          await deferredInstallPrompt.userChoice;
        } catch {}
        deferredInstallPrompt = null;
        installBtn.classList.add("hidden");
      });
    }

    bindFullscreenGestures();
    bindGamepadControls();
    // Login form
    $("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({ passcode: $("passcodeInput").value }),
        });
        $("passcodeInput").value = "";
        hideAuthGate();
        await bootstrapApp();
      } catch (err) {
        $("authError").textContent = err.message || "Invalid passcode";
        $("authError").classList.remove("hidden");
      }
    });

    // Mobile bottom navigation
    $("mobileNav").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mobile-view]");
      if (!btn) return;
      const view = btn.dataset.mobileView;
      syncMobileNav(view);
      $("sidebar").classList.remove("open");

      if (view === "chat") {
        $("inspector").classList.remove("open");
      } else if (view === "remote") {
        switchInspectorTab("remote");
        $("inspector").classList.add("open");
      } else if (view === "calc") {
        switchInspectorTab("calc");
        $("inspector").classList.add("open");
      } else if (view === "ascent") {
        switchInspectorTab("ascent");
        $("inspector").classList.add("open");
      } else if (view === "science") {
        switchInspectorTab("science");
        $("inspector").classList.add("open");
      } else if (view === "mathbot") {
        switchInspectorTab("mathbot");
        $("inspector").classList.add("open");
      } else if (view === "blackholes") {
        switchInspectorTab("blackholes");
        $("inspector").classList.add("open");
      } else if (view === "classroom") {
        switchInspectorTab("classroom");
        $("inspector").classList.add("open");
      } else if (view === "tasks") {
        switchInspectorTab("tasks");
        $("inspector").classList.add("open");
      } else if (view === "artifacts") {
        switchInspectorTab("artifacts");
        $("inspector").classList.add("open");
      } else if (view === "files") {
        $("inspector").classList.remove("open");
        document.querySelector('[data-side-tab="files"]').click();
        $("sidebar").classList.add("open");
      }
    });

    // Sidebar tabs
    document.querySelectorAll("[data-side-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.sideTab;
        document.querySelectorAll("[data-side-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        $("sideChatsPane").classList.toggle("hidden", tab !== "chats");
        $("sideFilesPane").classList.toggle("hidden", tab !== "files");
        if (tab === "files") loadFileTree();
      });
    });

    // Open any http(s) website links shown by the agent directly on the Windows PC desktop browser (not the phone)
    let _pcLinkToastTimer = null;
    function showPcLinkToast(msg, isError) {
      let el = document.getElementById("pcLinkToast");
      if (!el) {
        el = document.createElement("div");
        el.id = "pcLinkToast";
        el.className = "pc-link-toast";
        document.body.appendChild(el);
      }
      el.textContent = msg;
      el.classList.toggle("is-error", Boolean(isError));
      el.classList.add("visible");
      if (_pcLinkToastTimer) clearTimeout(_pcLinkToastTimer);
      _pcLinkToastTimer = setTimeout(() => el.classList.remove("visible"), 3200);
    }

    async function handleAgentLinkClick(e) {
      const a = e.target.closest("a[href]");
      if (!a) return;
      const href = (a.getAttribute("href") || "").trim();
      if (!/^https?:\/\//i.test(href)) return;
      if (e.altKey) return; // Alt+click still opens locally if explicitly desired
      e.preventDefault();
      e.stopPropagation();
      let hostLabel = href;
      try { hostLabel = new URL(href).hostname; } catch {}
      showPcLinkToast(`🖥️ Opening on PC desktop: ${hostLabel}…`);
      try {
        await api("/api/pc/open-url", { method: "POST", body: JSON.stringify({ url: href }) });
        showPcLinkToast(`🖥️ Opened on PC desktop: ${hostLabel}`);
      } catch (err) {
        showPcLinkToast(`Failed to open on PC: ${err.message || err}`, true);
      }
    }
    $("chatStream").addEventListener("click", handleAgentLinkClick);
    $("artifactPreview").addEventListener("click", handleAgentLinkClick);

    // Inspector tabs
    document.querySelectorAll(".ins-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchInspectorTab(btn.dataset.insTab));
    });
    if ($("quickCalcBtn")) {
      $("quickCalcBtn").addEventListener("click", () => {
        switchInspectorTab("calc");
        $("inspector").classList.add("open");
        syncMobileNav("calc");
      });
    }
    if ($("reloadCalcBtn")) {
      $("reloadCalcBtn").addEventListener("click", () => ensureCalcNotepad(true));
    }
    if ($("reloadAscentBtn")) {
      $("reloadAscentBtn").addEventListener("click", () => ensureLocalGravityAscent(true));
    }

    // ---- Mobile Side-by-Side / Split-Screen Detection & Pulldown Menu ----
    const SPLIT_VIEW_LABELS = {
      chat: "💬 Chat",
      calc: "🧮 Calc/Note",
      ascent: "🌌 Ascent 3D",
      science: "🧬 Science",
      mathbot: "📐 MathBot",
      blackholes: "🕳️ BH News",
      remote: "🖥️ PC Remote",
      classroom: "🎓 Class",
      tasks: "⚡ Tasks",
      artifacts: "📄 Artifacts",
      files: "📁 Files",
    };
    let _splitModeOverride = "auto"; // "auto" | "force_off"

    function detectMobileSplitScreen() {
      if (_splitModeOverride === "force_off") return false;
      const w = window.innerWidth || 0;
      const h = window.innerHeight || 0;
      const sw = (window.screen && window.screen.width) || w;
      const sh = (window.screen && window.screen.height) || h;
      const maxS = Math.max(sw, sh, 1);
      const minS = Math.min(sw, sh, 9999);
      const isTouch = window.matchMedia("(pointer: coarse)").matches || minS <= 600;

      // 1. Landscape side-by-side split on phone (e.g. Moto Stylus 5G: ~440x380) or compact floating window
      if (w <= 600 && h <= 600) return true;
      // 2. Portrait top/bottom split on phone (viewport height shrunk to <= 68% of full phone height)
      if (isTouch && w <= 660 && h <= 640 && h < maxS * 0.68) return true;
      // 3. Landscape side-by-side on large phone / foldable (width shrunk to <= 66% of screen long edge)
      if (isTouch && w < maxS * 0.66 && h <= 560) return true;
      return false;
    }

    function syncSplitMenuMirrors() {
      const srcSel = $("quickModelSelect");
      const dstSel = $("splitModelSelect");
      if (srcSel && dstSel) {
        dstSel.innerHTML = srcSel.innerHTML;
        dstSel.value = srcSel.value;
      }
      const srcCpu = $("cpuOnlyBtn");
      const dstCpu = $("splitCpuBtn");
      if (srcCpu && dstCpu) {
        dstCpu.textContent = srcCpu.textContent;
        dstCpu.classList.toggle("active", srcCpu.classList.contains("active"));
      }
      const bellBadge = $("frontierBellBadge");
      const dot = $("splitBellDot");
      if (bellBadge && dot) {
        dot.classList.toggle("hidden", bellBadge.classList.contains("hidden"));
      }
    }

    function setSplitMenuOpen(open) {
      const menu = $("splitPulldownMenu");
      const bd = $("splitMenuBackdrop");
      const btn = $("splitMenuBtn");
      const caret = $("splitCaret");
      if (!menu || !bd || !btn) return;
      if (open) syncSplitMenuMirrors();
      menu.classList.toggle("hidden", !open);
      bd.classList.toggle("hidden", !open);
      btn.setAttribute("aria-expanded", open ? "true" : "false");
      if (caret) caret.textContent = open ? "▴" : "▾";
    }

    function updateSplitViewState(view) {
      const lbl = $("splitViewLabel");
      if (lbl && SPLIT_VIEW_LABELS[view]) lbl.textContent = SPLIT_VIEW_LABELS[view];
      document.querySelectorAll("[data-split-view]").forEach((b) => {
        b.classList.toggle("active", b.dataset.splitView === view);
      });
    }

    function updateSplitScreenMode() {
      const active = detectMobileSplitScreen();
      document.body.classList.toggle("mobile-split-mode", active);
      const bar = $("splitTopBar");
      if (bar) bar.classList.toggle("hidden", !active);
      if (!active) setSplitMenuOpen(false);
    }

    function initMobileSplitMode() {
      updateSplitScreenMode();
      window.addEventListener("resize", updateSplitScreenMode, { passive: true });
      window.addEventListener("orientationchange", () => setTimeout(updateSplitScreenMode, 180), { passive: true });
      if (window.visualViewport) {
        window.visualViewport.addEventListener("resize", updateSplitScreenMode, { passive: true });
      }
      // Keep unread dot synced with frontierBellBadge
      const bellBadge = $("frontierBellBadge");
      if (bellBadge && window.MutationObserver) {
        new MutationObserver(() => syncSplitMenuMirrors()).observe(bellBadge, {
          attributes: true,
          childList: true,
          characterData: true,
        });
      }
      if ($("splitMenuBtn")) {
        $("splitMenuBtn").addEventListener("click", () => {
          const isOpen = !$("splitPulldownMenu").classList.contains("hidden");
          setSplitMenuOpen(!isOpen);
        });
      }
      if ($("splitMenuBackdrop")) {
        $("splitMenuBackdrop").addEventListener("click", () => setSplitMenuOpen(false));
      }
      if ($("splitSidebarBtn")) {
        $("splitSidebarBtn").addEventListener("click", () => {
          setSplitMenuOpen(false);
          $("sidebar").classList.toggle("open");
        });
      }
      document.querySelectorAll("[data-split-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const view = btn.dataset.splitView;
          setSplitMenuOpen(false);
          updateSplitViewState(view);
          // Delegate to the exact same view switching used by mobile nav
          const navBtn = document.querySelector(`[data-mobile-view="${view}"]`);
          if (navBtn) {
            navBtn.click();
          } else if (view === "chat") {
            $("inspector").classList.remove("open");
            $("sidebar").classList.remove("open");
          } else {
            switchInspectorTab(view);
            $("inspector").classList.add("open");
          }
        });
      });
      if ($("splitModelSelect")) {
        $("splitModelSelect").addEventListener("change", () => {
          const srcSel = $("quickModelSelect");
          if (srcSel) {
            srcSel.value = $("splitModelSelect").value;
            srcSel.dispatchEvent(new Event("change"));
          }
          setSplitMenuOpen(false);
        });
      }
      if ($("splitCpuBtn")) {
        $("splitCpuBtn").addEventListener("click", () => {
          if ($("cpuOnlyBtn")) $("cpuOnlyBtn").click();
          setTimeout(syncSplitMenuMirrors, 150);
        });
      }
      if ($("splitAlertsBtn")) {
        $("splitAlertsBtn").addEventListener("click", () => {
          setSplitMenuOpen(false);
          if (window.LocalGravityAlerts) window.LocalGravityAlerts.openModal();
        });
      }
      if ($("splitNewChatBtn")) {
        $("splitNewChatBtn").addEventListener("click", () => {
          setSplitMenuOpen(false);
          if ($("newChatBtn")) $("newChatBtn").click();
          updateSplitViewState("chat");
        });
      }
      if ($("splitSettingsBtn")) {
        $("splitSettingsBtn").addEventListener("click", () => {
          setSplitMenuOpen(false);
          if ($("openSettingsBtn")) $("openSettingsBtn").click();
        });
      }
      if ($("splitExitModeBtn")) {
        $("splitExitModeBtn").addEventListener("click", () => {
          _splitModeOverride = "force_off";
          setSplitMenuOpen(false);
          updateSplitScreenMode();
        });
      }
    }
    window._lgUpdateSplitView = updateSplitViewState;
    initMobileSplitMode();
    if ($("reloadScienceBtn")) {
      $("reloadScienceBtn").addEventListener("click", () => {
        const frame = $("scienceBotFrame");
        if (frame) frame.setAttribute("src", `/science-proxy/science?t=${Date.now()}`);
      });
    }
    if ($("reloadMathbotBtn")) {
      $("reloadMathbotBtn").addEventListener("click", () => {
        const frame = $("mathBotFrame");
        if (frame) frame.setAttribute("src", `/mathbot-proxy/?t=${Date.now()}`);
      });
    }

    // ---- The Horizon Dispatch event listeners ----
    if ($("bhFilterBar")) {
      $("bhFilterBar").addEventListener("click", (e) => {
        const pill = e.target.closest("[data-bh-cat]");
        if (!pill) return;
        _bhActiveCat = pill.dataset.bhCat || "all";
        $("bhFilterBar").querySelectorAll(".bh-filter-pill").forEach((b) => b.classList.toggle("active", b === pill));
        renderBlackHoleNews();
      });
    }
    if ($("bhRefreshNewsBtn")) {
      $("bhRefreshNewsBtn").addEventListener("click", () => loadBlackHoleNews(true));
    }
    if ($("bhRunCycleBtn")) {
      $("bhRunCycleBtn").addEventListener("click", async () => {
        const btn = $("bhRunCycleBtn");
        btn.disabled = true;
        btn.textContent = "🧠 Running…";
        try {
          const res = await api("/api/blackholes/run-cycle", { method: "POST", body: "{}" });
          if (res && res.news) {
            _bhNewsData = res.news;
            renderBlackHoleNews();
          } else {
            await loadBlackHoleNews(true);
          }
        } catch (err) {
          alert(`Experiment cycle failed: ${err.message || err}`);
        } finally {
          btn.disabled = false;
          btn.textContent = "🧠 New Study";
        }
      });
    }
    if ($("bhNewsFeed")) {
      $("bhNewsFeed").addEventListener("click", (e) => {
        const btn = e.target.closest(".bh-ask-story-btn");
        if (!btn) return;
        const hl = btn.dataset.headline || "the latest black hole discovery";
        const inp = $("promptInput");
        if (inp) {
          inp.value = `Explain this Black Hole Lab story in super simple everyday language with analogies: "${hl}"`;
          inp.dispatchEvent(new Event("input"));
          if (window.innerWidth <= 860) {
            $("inspector").classList.remove("open");
            syncMobileNav("chat");
          }
          inp.focus();
        }
      });
    }
    let _classroomShowingTextbook = false;
    if ($("reloadClassroomBtn")) {
      $("reloadClassroomBtn").addEventListener("click", () => {
        const frame = $("classroomFrame");
        const path = _classroomShowingTextbook ? "/science-proxy/textbook" : "/science-proxy/classroom";
        if (frame) frame.setAttribute("src", `${path}?t=${Date.now()}`);
      });
    }
    if ($("toggleTextbookBtn")) {
      $("toggleTextbookBtn").addEventListener("click", () => {
        _classroomShowingTextbook = !_classroomShowingTextbook;
        const frame = $("classroomFrame");
        const path = _classroomShowingTextbook ? "/science-proxy/textbook" : "/science-proxy/classroom";
        if (frame) frame.setAttribute("src", path);
        if ($("classroomPaneTitle")) $("classroomPaneTitle").textContent = _classroomShowingTextbook ? "📖 Universe Textbook" : "🎓 Lawrence Classroom";
        if ($("toggleTextbookBtn")) $("toggleTextbookBtn").textContent = _classroomShowingTextbook ? "🎓 Classroom" : "📖 Textbook";
        if ($("classroomFullLink")) $("classroomFullLink").setAttribute("href", path);
      });
    }

    $("toggleInspectorBtn").addEventListener("click", () => {
      const ins = $("inspector");
      if (window.innerWidth <= 860) ins.classList.toggle("open");
      else ins.classList.toggle("hidden");
    });

    $("toggleSidebarBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));
    $("closeSidebarBtn").addEventListener("click", () => $("sidebar").classList.remove("open"));
    $("mobileSettingsBtn").addEventListener("click", openSettingsModal);

    $("newChatBtn").addEventListener("click", () => createNewConversation());
    $("refreshTreeBtn").addEventListener("click", loadFileTree);
    $("refreshGitBtn").addEventListener("click", loadGitStatus);
    $("stepsHeader").addEventListener("click", () => $("stepsBar").classList.toggle("collapsed"));

    // Conversation list
    $("convList").addEventListener("click", async (e) => {
      const del = e.target.closest("[data-del-conv]");
      if (del) {
        e.stopPropagation();
        const id = del.dataset.delConv;
        await api(`/api/conversations/${id}`, { method: "DELETE" });
        await loadConversations();
        if (state.activeConvId === id) {
          if (state.conversations.length) await selectConversation(state.conversations[0].id);
          else await createNewConversation(state.defaultWorkspace);
        }
        return;
      }
      const item = e.target.closest("[data-conv-id]");
      if (item) {
        await selectConversation(item.dataset.convId);
        $("sidebar").classList.remove("open");
      }
    });

    $("fileTree").addEventListener("click", (e) => {
      const fileEl = e.target.closest("[data-file-path]");
      if (fileEl) openWorkspaceFile(fileEl.dataset.filePath);
    });

    $("saveFileBtn").addEventListener("click", async () => {
      if (!state.activeConv || !state.openFilePath) return;
      await api("/api/workspace/file", {
        method: "PUT",
        body: JSON.stringify({
          workspace: state.activeConv.workspace_path,
          path: state.openFilePath,
          content: $("fileEditor").value,
        }),
      });
      $("saveFileBtn").textContent = "Saved ✓";
      setTimeout(() => ($("saveFileBtn").textContent = "Save"), 1400);
      loadGitStatus();
    });

    // Prompt input + image attachments (phone camera/gallery, paste, PC screen)
    const input = $("promptInput");
    input.addEventListener("input", () => {
      input.style.height = "auto";
      input.style.height = Math.min(input.scrollHeight, 160) + "px";
      updateSlashMenu(input.value);
    });
    $("slashMenu").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-slash-pick]");
      if (!btn) return;
      const cmd = btn.dataset.slashPick;
      $("slashMenu").classList.add("hidden");
      if (cmd.endsWith(" ")) {
        input.value = cmd;
        input.focus();
      } else {
        input.value = cmd;
        sendMessage();
      }
    });
    $("ctxMeterBtn").addEventListener("click", () => {
      if (confirm("Compact this conversation to free up context tokens?")) {
        handleSlashCommand("/compact");
      }
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    input.addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      const imgs = [];
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) imgs.push(f);
        }
      }
      if (imgs.length) {
        e.preventDefault();
        uploadAndAttachFiles(imgs);
      }
    });

    $("attachPhotoBtn").addEventListener("click", () => $("imageFileInput").click());
    $("imageFileInput").addEventListener("change", (e) => {
      uploadAndAttachFiles(e.target.files);
      e.target.value = "";
    });
    $("attachPcScreenBtn").addEventListener("click", attachLivePcScreen);
    $("attachStrip").addEventListener("click", (e) => {
      const rm = e.target.closest("[data-remove-img]");
      if (rm) {
        state.pendingImages.splice(Number(rm.dataset.removeImg), 1);
        renderPendingImages();
      }
    });

    $("askAiScreenBtn").addEventListener("click", () => {
      if (!state.screenMeta || !state.screenMeta.url) return;
      state.pendingImages.push({ url: state.screenMeta.url, filename: state.screenMeta.filename });
      renderPendingImages();
      if (window.innerWidth <= 860) {
        $("inspector").classList.remove("open");
        syncMobileNav("chat");
      }
      $("promptInput").focus();
    });

    $("sendBtn").addEventListener("click", () => sendMessage());
    $("stopBtn").addEventListener("click", async () => {
      if (state.activeConvId) await api(`/api/conversations/${state.activeConvId}/stop`, { method: "POST" });
    });

    $("planModeToggle").addEventListener("click", () => {
      state.planMode = !state.planMode;
      $("planModeToggle").classList.toggle("active", state.planMode);
    });

    document.querySelectorAll(".starter-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const forcePlan = btn.dataset.plan === "true";
        if (forcePlan && !state.planMode) {
          state.planMode = true;
          $("planModeToggle").classList.add("active");
        }
        sendMessage(btn.dataset.prompt, forcePlan);
      });
    });

    $("quickModelSelect").addEventListener("change", async (e) => {
      state.settings = await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({ model: e.target.value }),
      });
    });

    $("cpuOnlyBtn").addEventListener("click", async () => {
      const next = !Boolean(state.settings.cpu_only);
      state.settings = await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({ cpu_only: next }),
      });
      updateCpuOnlyButton();
    });

    $("approvalModeBtn").addEventListener("click", async () => {
      const order = ["ask_commands", "auto", "ask_all"];
      const next = order[(order.indexOf(state.settings.approval_mode || "ask_commands") + 1) % order.length];
      state.settings = await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({ approval_mode: next }),
      });
      updateApprovalModeButton();
    });

    // PC Remote Events
    $("refreshTelemetryBtn").addEventListener("click", refreshTelemetry);
    $("captureScreenBtn").addEventListener("click", captureRemoteScreen);
    $("autoScreenBtn").addEventListener("click", () => {
      if (state.autoScreenTimer) {
        clearInterval(state.autoScreenTimer);
        state.autoScreenTimer = null;
        $("autoScreenBtn").textContent = "Auto: Off";
        $("autoScreenBtn").classList.remove("active");
      } else {
        captureRemoteScreen();
        state.autoScreenTimer = setInterval(captureRemoteScreen, 3000);
        $("autoScreenBtn").textContent = "Auto: 3s";
        $("autoScreenBtn").classList.add("active");
      }
    });

    // Tap on live screenshot to click exact Windows desktop coordinates!
    $("screenImg").addEventListener("click", async (e) => {
      if (!state.screenMeta) return;
      const rect = e.target.getBoundingClientRect();
      const relX = (e.clientX - rect.left) / rect.width;
      const relY = (e.clientY - rect.top) / rect.height;
      const x = Math.round(relX * state.screenMeta.screen_width);
      const y = Math.round(relY * state.screenMeta.screen_height);
      const action = $("tapActionMode").value || "click";
      $("screenCoordHint").textContent = `Sending ${action} at (${x}, ${y})…`;
      await api("/api/pc/action", {
        method: "POST",
        body: JSON.stringify({ action, x, y }),
      });
      setTimeout(captureRemoteScreen, 450);
    });

    $("remoteTypeBtn").addEventListener("click", async () => {
      const txt = $("remoteTypeInput").value;
      if (!txt) return;
      await api("/api/pc/action", { method: "POST", body: JSON.stringify({ action: "type_text", text: txt }) });
      $("remoteTypeInput").value = "";
      setTimeout(captureRemoteScreen, 350);
    });

    $("remoteTypeEnterBtn").addEventListener("click", async () => {
      const txt = $("remoteTypeInput").value;
      if (txt) {
        await api("/api/pc/action", { method: "POST", body: JSON.stringify({ action: "type_text", text: txt }) });
        $("remoteTypeInput").value = "";
      }
      await api("/api/pc/action", { method: "POST", body: JSON.stringify({ action: "press_key", key: "enter" }) });
      setTimeout(captureRemoteScreen, 350);
    });

    $("insRemotePane").addEventListener("click", async (e) => {
      const keyBtn = e.target.closest("[data-key]");
      if (keyBtn) {
        await api("/api/pc/action", { method: "POST", body: JSON.stringify({ action: "press_key", key: keyBtn.dataset.key }) });
        setTimeout(captureRemoteScreen, 350);
        return;
      }

      const focusBtn = e.target.closest("[data-focus-win]");
      if (focusBtn) {
        await api("/api/pc/focus", { method: "POST", body: JSON.stringify({ title: focusBtn.dataset.focusWin }) });
        setTimeout(captureRemoteScreen, 400);
        return;
      }

      const killBtn = e.target.closest("[data-kill-pid]");
      if (killBtn) {
        const pid = Number(killBtn.dataset.killPid);
        const pname = killBtn.dataset.killName;
        if (!confirm(`Terminate ${pname} (PID ${pid})?`)) return;
        await api("/api/pc/kill", { method: "POST", body: JSON.stringify({ pid }) });
        refreshProcesses();
        return;
      }

      const pwrBtn = e.target.closest("[data-power]");
      if (pwrBtn) {
        const act = pwrBtn.dataset.power;
        if (!confirm(`Are you sure you want to ${act.toUpperCase()} this PC?`)) return;
        const res = await api("/api/pc/power", { method: "POST", body: JSON.stringify({ action: act, confirm: true }) });
        alert(res.output || "Power command sent.");
      }
    });

    $("refreshWindowsBtn").addEventListener("click", refreshWindows);
    $("refreshProcsBtn").addEventListener("click", refreshProcesses);

    $("launchTargetBtn").addEventListener("click", async () => {
      const target = $("launchTargetInput").value.trim();
      if (!target) return;
      await api("/api/pc/action", { method: "POST", body: JSON.stringify({ action: "open_app", target }) });
      $("launchTargetInput").value = "";
      setTimeout(() => {
        refreshWindows();
        captureRemoteScreen();
      }, 600);
    });

    $("runDirectCmdBtn").addEventListener("click", async () => {
      const command = $("directCmdInput").value.trim();
      if (!command) return;
      const out = $("directCmdOut");
      out.classList.remove("hidden");
      out.textContent = "Running…";
      try {
        const res = await api("/api/pc/command", {
          method: "POST",
          body: JSON.stringify({
            command,
            cwd: state.activeConv ? state.activeConv.workspace_path : undefined,
          }),
        });
        out.textContent = `[exit ${res.exit_code}]\n${res.output || "(no output)"}`;
      } catch (err) {
        out.textContent = `Error: ${err.message}`;
      }
    });

    // Chat stream delegated clicks
    $("chatStream").addEventListener("click", async (e) => {
      const openArt = e.target.closest("[data-open-artifact]");
      if (openArt) {
        openArtifactInInspector(openArt.dataset.openArtifact);
        return;
      }
      const copyBtn = e.target.closest(".copy-code-btn");
      if (copyBtn) {
        navigator.clipboard.writeText(decodeURIComponent(copyBtn.dataset.code || ""));
        copyBtn.textContent = "Copied";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
        return;
      }
      const approveBtn = e.target.closest("[data-approve]");
      if (approveBtn) {
        await resolveToolApproval(approveBtn.dataset.approve, { approved: true });
        return;
      }
      const alwaysBtn = e.target.closest("[data-approve-always]");
      if (alwaysBtn) {
        await resolveToolApproval(alwaysBtn.dataset.approveAlways, { approved: true, always_allow: true });
        state.settings.approval_mode = "auto";
        updateApprovalModeButton();
        return;
      }
      const denyBtn = e.target.closest("[data-deny]");
      if (denyBtn) {
        const reason = prompt("Optional reason for denying:", "User denied action") || "Denied by user";
        await resolveToolApproval(denyBtn.dataset.deny, { approved: false, reason });
        return;
      }

      // Interactive ask_question pill selection & submit
      const qOpt = e.target.closest(".q-opt-btn");
      if (qOpt) {
        const card = qOpt.closest(".question-card");
        const qi = qOpt.dataset.qIdx;
        const multi = qOpt.dataset.qMulti === "1";
        if (!multi && card) {
          card.querySelectorAll(`.q-opt-btn[data-q-idx="${qi}"]`).forEach((b) => {
            if (b !== qOpt) b.classList.remove("selected");
          });
        }
        qOpt.classList.toggle("selected");
        return;
      }

      const submitQ = e.target.closest("[data-submit-question]");
      if (submitQ) {
        const aid = submitQ.dataset.submitQuestion;
        const card = document.querySelector(`[data-question-card="${aid}"]`);
        const answers = [];
        if (card) {
          card.querySelectorAll("[data-q-block]").forEach((blk) => {
            const qi = blk.dataset.qBlock;
            const qText = blk.dataset.qText || "";
            const chosen = Array.from(blk.querySelectorAll(".q-opt-btn.selected")).map((b) => b.dataset.qVal);
            const other = (blk.querySelector(`[data-q-other="${qi}"]`)?.value || "").trim();
            if (other) chosen.push(other);
            answers.push({ question: qText, answer: chosen.join(", ") || "(no selection)" });
          });
          card.innerHTML = `<div class="small muted">✓ Submitted:<br />${answers
            .map((a) => `<strong>${escapeHtml(a.question)}</strong> → ${escapeHtml(a.answer)}`)
            .join("<br />")}</div>`;
        }
        await api(`/api/approvals/${aid}`, {
          method: "POST",
          body: JSON.stringify({ approved: true, answers }),
        });
        return;
      }

      const dismissQ = e.target.closest("[data-dismiss-question]");
      if (dismissQ) {
        const aid = dismissQ.dataset.dismissQuestion;
        const card = document.querySelector(`[data-question-card="${aid}"]`);
        if (card) card.innerHTML = `<div class="small muted">Skipped question.</div>`;
        await api(`/api/approvals/${aid}`, {
          method: "POST",
          body: JSON.stringify({ approved: false, reason: "User skipped question." }),
        });
      }
    });

    async function resolveToolApproval(approvalId, payload) {
      await api(`/api/approvals/${approvalId}`, { method: "POST", body: JSON.stringify(payload) });
      const card = document.querySelector(`[data-approval-card="${approvalId}"]`);
      if (card) card.innerHTML = `<div class="small muted">${payload.approved ? "✓ Approved — executing…" : "✕ Denied"}</div>`;
    }

    // Artifact selector & actions
    $("artifactListBar").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-select-artifact]");
      if (chip) {
        state.activeArtifactId = chip.dataset.selectArtifact;
        state.artifactRawMode = false;
        $("artifactPreview").classList.remove("hidden");
        $("artifactRawEditor").classList.add("hidden");
        $("saveArtifactBtn").classList.add("hidden");
        $("toggleArtifactRawBtn").textContent = "Edit Raw";
        renderArtifacts();
      }
    });

    $("toggleArtifactRawBtn").addEventListener("click", () => {
      state.artifactRawMode = !state.artifactRawMode;
      $("artifactPreview").classList.toggle("hidden", state.artifactRawMode);
      $("artifactRawEditor").classList.toggle("hidden", !state.artifactRawMode);
      $("saveArtifactBtn").classList.toggle("hidden", !state.artifactRawMode);
      $("toggleArtifactRawBtn").textContent = state.artifactRawMode ? "Preview" : "Edit Raw";
    });

    $("saveArtifactBtn").addEventListener("click", async () => {
      if (!state.activeArtifactId) return;
      const updated = await api(`/api/artifacts/${state.activeArtifactId}`, {
        method: "PUT",
        body: JSON.stringify({ content: $("artifactRawEditor").value }),
      });
      upsertArtifact(updated);
      $("saveArtifactBtn").textContent = "Saved ✓";
      setTimeout(() => ($("saveArtifactBtn").textContent = "Save"), 1200);
    });

    $("copyArtifactBtn").addEventListener("click", () => {
      const active = state.artifacts.find((a) => a.id === state.activeArtifactId);
      if (active) {
        navigator.clipboard.writeText(active.content);
        $("copyArtifactBtn").textContent = "Copied";
        setTimeout(() => ($("copyArtifactBtn").textContent = "Copy"), 1200);
      }
    });

    // Global clickable file:line jump links (in chat & artifacts)
    document.addEventListener("click", (e) => {
      const jump = e.target.closest("[data-jump-file]");
      if (jump) {
        openWorkspaceFile(jump.dataset.jumpFile, jump.dataset.jumpLine);
      }
    });

    // Artifact section-level review comments
    $("artifactPreview").addEventListener("click", (e) => {
      const addBtn = e.target.closest("[data-add-comment]");
      if (addBtn && state.activeArtifactId) {
        const sid = addBtn.dataset.addComment;
        const label = addBtn.dataset.sectionLabel || "Section";
        const note = prompt(`Comment on "${label}":`);
        if (note && note.trim()) {
          const artMap = (state.artifactComments[state.activeArtifactId] ||= {});
          (artMap[sid] ||= []).push({ label, text: note.trim() });
          renderArtifacts();
        }
        return;
      }
      const delBtn = e.target.closest("[data-del-comment]");
      if (delBtn && state.activeArtifactId) {
        const [sid, idxStr] = delBtn.dataset.delComment.split(":");
        const arr = (state.artifactComments[state.activeArtifactId] || {})[sid];
        if (arr) {
          arr.splice(Number(idxStr), 1);
          renderArtifacts();
        }
      }
    });

    $("sendArtifactCommentsBtn").addEventListener("click", async () => {
      const aid = state.activeArtifactId;
      if (!aid) return;
      const compiled = compileArtifactComments(aid);
      if (!compiled) return;
      const active = state.artifacts.find((a) => a.id === aid);
      delete state.artifactComments[aid];
      renderArtifacts();

      if (state.pendingArtifactApproval && state.pendingArtifactApproval.artifact_id === aid) {
        const p = state.pendingArtifactApproval;
        state.pendingArtifactApproval = null;
        renderArtifactApprovalBanner();
        await api(`/api/approvals/${p.approval_id}`, {
          method: "POST",
          body: JSON.stringify({ approved: false, comment: compiled }),
        });
      } else {
        sendMessage(`Review comments on ${active ? active.filename : "artifact"}:\n${compiled}`, false);
      }
    });

    // Tasks, Automations & Subagents Panel Events
    $("refreshTasksBtn").addEventListener("click", loadBgTasks);
    $("refreshAutosBtn").addEventListener("click", loadAutomations);
    $("refreshSubagentsBtn").addEventListener("click", loadSubagents);

    $("startBgTaskBtn").addEventListener("click", async () => {
      const cmd = $("bgTaskCmdInput").value.trim();
      if (!cmd) return;
      await api("/api/tasks/start", {
        method: "POST",
        body: JSON.stringify({
          command: cmd,
          cwd: state.activeConv ? state.activeConv.workspace_path : undefined,
        }),
      });
      $("bgTaskCmdInput").value = "";
      loadBgTasks();
    });

    $("createAutoBtn").addEventListener("click", async () => {
      const name = $("autoNameInput").value.trim();
      const promptTxt = $("autoPromptInput").value.trim();
      const interval = Number($("autoIntervalInput").value) || 15;
      if (!name || !promptTxt) return;
      await api("/api/automations", {
        method: "POST",
        body: JSON.stringify({
          name,
          prompt: promptTxt,
          workspace_path: state.activeConv ? state.activeConv.workspace_path : undefined,
          interval_minutes: interval,
        }),
      });
      $("autoNameInput").value = "";
      $("autoPromptInput").value = "";
      loadAutomations();
    });

    $("insTasksPane").addEventListener("click", async (e) => {
      const killT = e.target.closest("[data-kill-task]");
      if (killT) {
        await api(`/api/tasks/${killT.dataset.killTask}/kill`, { method: "POST" });
        loadBgTasks();
        return;
      }
      const refT = e.target.closest("[data-refresh-task]");
      if (refT) {
        loadBgTasks();
        return;
      }
      const runA = e.target.closest("[data-run-auto]");
      if (runA) {
        runA.textContent = "Running…";
        await api(`/api/automations/${runA.dataset.runAuto}/run`, { method: "POST" });
        loadAutomations();
        return;
      }
      const togA = e.target.closest("[data-toggle-auto]");
      if (togA) {
        const nextEnabled = togA.dataset.autoEnabled !== "1";
        await api(`/api/automations/${togA.dataset.toggleAuto}`, {
          method: "PATCH",
          body: JSON.stringify({ enabled: nextEnabled }),
        });
        loadAutomations();
        return;
      }
      const delA = e.target.closest("[data-del-auto]");
      if (delA) {
        await api(`/api/automations/${delA.dataset.delAuto}`, { method: "DELETE" });
        loadAutomations();
      }
    });

    // Persistent Memories Settings events
    $("addMemBtn").addEventListener("click", async () => {
      const key = $("memKeyInput").value.trim();
      const content = $("memContentInput").value.trim();
      if (!key || !content) return;
      await api("/api/memories", {
        method: "POST",
        body: JSON.stringify({ key, content, scope: "global" }),
      });
      $("memKeyInput").value = "";
      $("memContentInput").value = "";
      loadMemoriesList();
    });
    $("memoriesList").addEventListener("click", async (e) => {
      const del = e.target.closest("[data-del-mem]");
      if (del) {
        await api(`/api/memories/${encodeURIComponent(del.dataset.delMem)}`, { method: "DELETE" });
        loadMemoriesList();
      }
    });

    // MCP Server Events
    $("addMcpBtn").addEventListener("click", async () => {
      const name = $("mcpNameInput").value.trim();
      const command = $("mcpCmdInput").value.trim();
      const argsStr = $("mcpArgsInput").value.trim();
      if (!name || !command) return;
      const args = argsStr ? argsStr.split(/\s+/) : [];
      await api("/api/mcp/servers", {
        method: "POST",
        body: JSON.stringify({ name, command, args, enabled: true }),
      });
      $("mcpNameInput").value = "";
      $("mcpCmdInput").value = "";
      $("mcpArgsInput").value = "";
      loadMcpServers();
    });

    $("mcpList").addEventListener("click", async (e) => {
      const connBtn = e.target.closest("[data-connect-mcp]");
      if (connBtn) {
        connBtn.textContent = "Connecting…";
        const res = await api(`/api/mcp/servers/${encodeURIComponent(connBtn.dataset.connectMcp)}/connect`, { method: "POST" });
        if (!res.ok) alert(res.output || "Connection failed");
        loadMcpServers();
        return;
      }
      const delBtn = e.target.closest("[data-del-mcp]");
      if (delBtn) {
        await api(`/api/mcp/servers/${encodeURIComponent(delBtn.dataset.delMcp)}`, { method: "DELETE" });
        loadMcpServers();
      }
    });

    // Artifact Proceed / Request Changes buttons
    $("proceedPlanBtn").addEventListener("click", async () => {
      const p = state.pendingArtifactApproval;
      if (!p) return;
      const compiled = compileArtifactComments(p.artifact_id);
      const inputNote = $("artifactCommentInput").value.trim();
      const comment = [inputNote, compiled].filter(Boolean).join("\n");
      $("artifactCommentInput").value = "";
      delete state.artifactComments[p.artifact_id];
      state.pendingArtifactApproval = null;
      renderArtifacts();
      await api(`/api/approvals/${p.approval_id}`, {
        method: "POST",
        body: JSON.stringify({ approved: true, comment }),
      });
    });

    $("revisePlanBtn").addEventListener("click", async () => {
      const p = state.pendingArtifactApproval;
      if (!p) return;
      const compiled = compileArtifactComments(p.artifact_id);
      const inputNote = $("artifactCommentInput").value.trim();
      const comment = [inputNote, compiled].filter(Boolean).join("\n") || "Please revise this plan.";
      $("artifactCommentInput").value = "";
      delete state.artifactComments[p.artifact_id];
      state.pendingArtifactApproval = null;
      renderArtifacts();
      await api(`/api/approvals/${p.approval_id}`, {
        method: "POST",
        body: JSON.stringify({ approved: false, comment }),
      });
    });

    // Settings & Tailscale modal events
    $("openSettingsBtn").addEventListener("click", openSettingsModal);
    $("providerStatusChip").addEventListener("click", openSettingsModal);
    $("closeSettingsBtn").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
    $("cancelSettingsBtn").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
    $("setProvider").addEventListener("change", syncProviderFields);

    $("copyTsUrlBtn").addEventListener("click", () => {
      const url = state.tailscale && (state.tailscale.tailscale_url || state.tailscale.magicdns_url);
      if (url) {
        navigator.clipboard.writeText(url);
        $("copyTsUrlBtn").textContent = "Copied!";
        setTimeout(() => ($("copyTsUrlBtn").textContent = "Copy"), 1200);
      }
    });

    $("copyTsServeBtn").addEventListener("click", () => {
      navigator.clipboard.writeText($("tsServeCmd").textContent);
      $("copyTsServeBtn").textContent = "Copied!";
      setTimeout(() => ($("copyTsServeBtn").textContent = "Copy"), 1200);
    });

    $("updatePasscodeBtn").addEventListener("click", async () => {
      const np = $("newPasscodeInput").value.trim();
      if (np.length < 4) {
        alert("Passcode must be at least 4 characters.");
        return;
      }
      const res = await api("/api/auth/passcode", {
        method: "PUT",
        body: JSON.stringify({ new_passcode: np }),
      });
      $("currentPasscodeText").textContent = res.passcode;
      $("newPasscodeInput").value = "";
      $("updatePasscodeBtn").textContent = "Updated ✓";
      setTimeout(() => ($("updatePasscodeBtn").textContent = "Update"), 1400);
    });

    $("logoutBtn").addEventListener("click", async () => {
      await api("/api/auth/logout", { method: "POST" });
      $("settingsModal").classList.add("hidden");
      showAuthGate();
    });

    $("testConnectionBtn").addEventListener("click", async () => {
      await saveSettingsForm(false);
      $("connectionTestResult").textContent = "Checking…";
      await refreshProviderStatus();
      const st = state.providerStatus;
      $("connectionTestResult").textContent =
        st && st.reachable
          ? `✓ Connected! Found ${st.models.length} model(s).`
          : `✕ Failed: ${(st && st.error) || "Unreachable"}`;
    });

    $("saveSettingsBtn").addEventListener("click", () => saveSettingsForm(true));

    $("presetsGrid").addEventListener("click", (e) => {
      const useBtn = e.target.closest("[data-use-preset]");
      if (useBtn) {
        $("setProvider").value = "ollama";
        $("setModel").value = useBtn.dataset.usePreset;
        $("setNumCtx").value = useBtn.dataset.presetCtx;
        syncProviderFields();
        return;
      }
      const copyBtn = e.target.closest("[data-copy-text]");
      if (copyBtn) {
        navigator.clipboard.writeText(copyBtn.dataset.copyText);
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy Pull Cmd"), 1200);
      }
    });

    // Workspace Folder Explorer Modal
    let explorerParentPath = null;

    async function browseExplorer(targetPath) {
      const listEl = $("explorerFolderList");
      listEl.innerHTML = `<div class="muted small" style="padding:16px;text-align:center;">Loading folders…</div>`;
      try {
        const qs = targetPath ? `?path=${encodeURIComponent(targetPath)}` : "";
        const data = await api(`/api/fs/browse${qs}`);
        $("workspaceInput").value = data.path;
        explorerParentPath = data.parent;
        $("explorerUpBtn").disabled = !data.parent;

        const chips = [];
        for (const d of data.drives || []) {
          chips.push(`<button type="button" class="explorer-chip drive" data-exp-go="${escapeHtml(d)}">💽 ${escapeHtml(d)}</button>`);
        }
        for (const sc of data.shortcuts || []) {
          chips.push(`<button type="button" class="explorer-chip" data-exp-go="${escapeHtml(sc.path)}">${escapeHtml(sc.label)}</button>`);
        }
        $("explorerShortcuts").innerHTML = chips.join("");

        const folders = data.folders || [];
        listEl.innerHTML = folders.length
          ? folders
              .map(
                (f) => `
                <button type="button" class="explorer-item" data-exp-go="${escapeHtml(f.path)}">
                  <span class="explorer-item-left"><span>📁</span><span>${escapeHtml(f.name)}</span></span>
                  <span class="muted small">›</span>
                </button>`
              )
              .join("")
          : `<div class="muted small" style="padding:20px;text-align:center;">No subfolders here. Tap <strong>📁+ New</strong> to create one, or click <strong>Select This Folder</strong>.</div>`;

        $("explorerMetaBar").textContent = `${folders.length} folder(s) · ${data.files_count || 0} file(s) in ${data.path}`;
      } catch (err) {
        listEl.innerHTML = `<div class="md-alert caution" style="margin:8px;"><div>${escapeHtml(err.message)}</div></div>`;
      }
    }

    $("changeWorkspaceBtn").addEventListener("click", () => {
      const startPath = (state.activeConv && state.activeConv.workspace_path) || state.defaultWorkspace;
      $("explorerNewFolderRow").classList.add("hidden");
      $("explorerNewFolderInput").value = "";
      $("workspaceModal").classList.remove("hidden");
      browseExplorer(startPath);
    });
    $("closeWorkspaceModalBtn").addEventListener("click", () => $("workspaceModal").classList.add("hidden"));
    $("cancelWorkspaceBtn").addEventListener("click", () => $("workspaceModal").classList.add("hidden"));

    $("explorerUpBtn").addEventListener("click", () => {
      if (explorerParentPath) browseExplorer(explorerParentPath);
    });
    $("explorerGoBtn").addEventListener("click", () => browseExplorer($("workspaceInput").value.trim()));
    $("workspaceInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        browseExplorer($("workspaceInput").value.trim());
      }
    });

    $("explorerShortcuts").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-exp-go]");
      if (btn) browseExplorer(btn.dataset.expGo);
    });
    $("explorerFolderList").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-exp-go]");
      if (btn) browseExplorer(btn.dataset.expGo);
    });

    $("explorerNewFolderToggleBtn").addEventListener("click", () => {
      const row = $("explorerNewFolderRow");
      row.classList.toggle("hidden");
      if (!row.classList.contains("hidden")) {
        $("explorerNewFolderInput").value = "";
        $("explorerNewFolderInput").focus();
      }
    });
    $("explorerCancelNewBtn").addEventListener("click", () => $("explorerNewFolderRow").classList.add("hidden"));

    async function createNewExplorerFolder() {
      const parent = $("workspaceInput").value.trim();
      const name = $("explorerNewFolderInput").value.trim();
      if (!parent || !name) return;
      try {
        const res = await api("/api/fs/mkdir", {
          method: "POST",
          body: JSON.stringify({ parent, name }),
        });
        $("explorerNewFolderRow").classList.add("hidden");
        $("explorerNewFolderInput").value = "";
        await browseExplorer(res.path);
      } catch (err) {
        alert(err.message);
      }
    }
    $("explorerCreateFolderBtn").addEventListener("click", createNewExplorerFolder);
    $("explorerNewFolderInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        createNewExplorerFolder();
      }
    });

    $("saveWorkspaceBtn").addEventListener("click", async () => {
      const newPath = $("workspaceInput").value.trim();
      if (!newPath || !state.activeConvId) return;
      try {
        const updated = await api(`/api/conversations/${state.activeConvId}`, {
          method: "PATCH",
          body: JSON.stringify({ workspace_path: newPath }),
        });
        state.activeConv = updated;
        $("workspacePathLabel").textContent = updated.workspace_path;
        $("workspacePathLabel").title = updated.workspace_path;
        $("workspaceModal").classList.add("hidden");
        loadFileTree();
        loadGitStatus();
      } catch (err) {
        alert(err.message);
      }
    });
  }

  async function saveSettingsForm(closeModal) {
    const updates = {
      provider: $("setProvider").value,
      model: $("setModel").value.trim() || "qwen2.5-coder:14b",
      ollama_host: $("setOllamaHost").value.trim() || "http://127.0.0.1:11434",
      base_url: $("setBaseUrl").value.trim() || "http://127.0.0.1:1234/v1",
      num_ctx: Number($("setNumCtx").value) || 32768,
      temperature: Number($("setTemperature").value),
      approval_mode: $("setApprovalMode").value,
      max_steps: Number($("setMaxSteps").value) || 20,
      full_control_mode: $("setFullControl").checked,
      auth_enabled: $("setAuthEnabled").checked,
      cpu_only: $("setCpuOnly").checked,
      thinking_enabled: $("setThinking").checked,
      tool_packs: {
        coding: $("packCoding").checked,
        pc_control: $("packPc").checked,
        web_subagents: $("packWeb").checked,
        memory_ollama: $("packMemory").checked,
      },
    };
    state.settings = await api("/api/settings", {
      method: "PUT",
      body: JSON.stringify(updates),
    });
    updateApprovalModeButton();
    updateCpuOnlyButton();
    await refreshProviderStatus();
    if (closeModal) $("settingsModal").classList.add("hidden");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
