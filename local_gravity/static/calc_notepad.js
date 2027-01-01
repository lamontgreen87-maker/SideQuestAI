/* LocalGravity Seamless Calculator <-> Smart Math Notepad Integrated Workbench */
(function (global) {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function fmtNum(val) {
    if (val === null || val === undefined || typeof val !== "number" || !isFinite(val)) return "";
    if (Math.abs(val) < 1e-12) return "0";
    if (Math.abs(val) >= 1e12 || (Math.abs(val) < 1e-5 && val !== 0)) {
      return val.toPrecision(8).replace(/\.?0+e/, "e");
    }
    return Number(val.toPrecision(10)).toString();
  }

  // Safe mathematical expression evaluator (no arbitrary JS execution)
  function evalMathExpr(rawExpr, vars) {
    let expr = String(rawExpr || "").trim();
    if (!expr) return null;
    // Replace friendly math glyphs & shorthand
    expr = expr
      .replace(/×/g, "*")
      .replace(/÷/g, "/")
      .replace(/−/g, "-")
      .replace(/π/g, "pi")
      .replace(/√\s*\(/g, "sqrt(")
      .replace(/√\s*([0-9.]+)/g, "sqrt($1)")
      .replace(/(\d+(?:\.\d+)?)\s*%/g, "($1/100)")
      .replace(/\^/g, "**");

    // Strip currency symbols / commas inside numbers
    expr = expr.replace(/\$(?=\d)/g, "").replace(/(\d),(?=\d{3}\b)/g, "$1");

    const env = Object.assign(
      {
        pi: Math.PI,
        e: Math.E,
        sqrt: Math.sqrt,
        abs: Math.abs,
        sin: Math.sin,
        cos: Math.cos,
        tan: Math.tan,
        asin: Math.asin,
        acos: Math.acos,
        atan: Math.atan,
        log: Math.log10 || ((x) => Math.log(x) / Math.LN10),
        ln: Math.log,
        exp: Math.exp,
        pow: Math.pow,
        floor: Math.floor,
        ceil: Math.ceil,
        round: Math.round,
        min: Math.min,
        max: Math.max,
      },
      vars || {}
    );

    // Token whitelist check: only identifiers, numbers, math operators, parens, commas, spaces
    if (!/^[0-9a-zA-Z_+\-*/%().,\s]+$/.test(expr)) return null;
    // Disallow suspicious JS property / keyword constructs
    if (/\b(?:window|document|global|fetch|eval|Function|constructor|prototype|__proto__|return|new|this)\b/.test(expr)) {
      return null;
    }
    const keys = Object.keys(env).filter((k) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(k));
    const vals = keys.map((k) => env[k]);
    try {
      const fn = new Function(...keys, `"use strict"; return (${expr});`);
      const res = fn(...vals);
      return typeof res === "number" && isFinite(res) ? res : null;
    } catch (_) {
      return null;
    }
  }

  function evaluateNotepad(text) {
    const lines = String(text || "").split("\n");
    const vars = {};
    const results = [];
    const numericVals = [];
    let lastVal = null;
    let lastLabel = "";

    for (let i = 0; i < lines.length; i++) {
      const raw = lines[i];
      const stripped = raw.replace(/\s*(?:#|\/\/).*$/, "").trim();
      if (!stripped) {
        results.push({ line: i, raw, label: "", value: null, formatted: "" });
        continue;
      }

      const scope = Object.assign({}, vars);
      if (lastVal !== null) {
        scope.ans = lastVal;
        scope.prev = lastVal;
        scope.note_last = lastVal;
      }
      if (numericVals.length) {
        const s = numericVals.reduce((a, b) => a + b, 0);
        scope.sum = s;
        scope.total_all = s;
        scope.avg = s / numericVals.length;
      }

      let label = "";
      let exprPart = stripped;

      // Pattern 1: variable assignment `v100 = 380` or `total: v100 + psu`
      const assignM = stripped.match(/^([A-Za-z_][A-Za-z0-9_ ]{0,28}?)\s*(?:=|:)\s*(.+)$/);
      if (assignM) {
        label = assignM[1].trim();
        exprPart = assignM[2].trim();
      }

      let val = evalMathExpr(exprPart, scope);

      // Pattern 2: prose line with trailing `= <number>` or standalone number (e.g. "Moltbook check -> 47.00")
      if (val === null && !assignM) {
        const eqM = stripped.match(/=\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*$/);
        if (eqM) {
          val = Number(eqM[1].replace(/,/g, ""));
        }
      }

      if (val !== null && isFinite(val)) {
        lastVal = val;
        lastLabel = label || `Line ${i + 1}`;
        numericVals.push(val);
        if (label) {
          const varKey = label.replace(/\s+/g, "_").replace(/[^A-Za-z0-9_]/g, "");
          if (varKey && /^[A-Za-z_]/.test(varKey)) {
            vars[varKey] = val;
          }
        }
        results.push({ line: i, raw, label, value: val, formatted: fmtNum(val) });
      } else {
        results.push({ line: i, raw, label, value: null, formatted: "" });
      }
    }

    const sumVal = numericVals.length ? numericVals.reduce((a, b) => a + b, 0) : null;
    return { lines: results, vars, lastVal, lastLabel, sumVal, count: numericVals.length };
  }

  function mountCalcNotepad(containerOrId, opts) {
    const root = typeof containerOrId === "string" ? document.getElementById(containerOrId) : containerOrId;
    if (!root) return null;
    opts = opts || {};
    const onSendToChat = opts.onSendToChat || null;

    let state = {
      active_app: "split",
      notepad_text: "",
      notepad_last_result: null,
      notepad_last_label: "",
      notepad_sum: null,
      notepad_vars: {},
      calc_expr: "",
      calc_result: "0",
      calc_memory: 0,
      calc_history: [],
      pc_clipboard_last: "",
    };
    let parsedNote = evaluateNotepad("");
    let saveTimer = null;
    let calcJustEvaluated = false;

    root.innerHTML = `
      <div class="cn-shell" style="display:flex;flex-direction:column;gap:8px;height:100%;color:#e6edf7;">
        <!-- Seamless App Switcher & Shared Result Bridge Bar -->
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;padding:7px 9px;border-radius:10px;background:rgba(15,23,42,0.92);border:1px solid rgba(56,189,248,0.32);">
          <div style="display:flex;gap:4px;">
            <button type="button" class="mini-btn cn-mode-btn" data-mode="notepad">📝 Notepad</button>
            <button type="button" class="mini-btn cn-mode-btn" data-mode="calculator">🧮 Calculator</button>
            <button type="button" class="mini-btn cn-mode-btn active" data-mode="split">⧉ Split Link</button>
          </div>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            <button type="button" class="mini-btn cn-pull-clip" title="Pull number/text from Windows PC clipboard (e.g. Windows Notepad / Calculator)">📋 Pull PC</button>
            <button type="button" class="mini-btn cn-push-clip" title="Copy current result to Windows PC clipboard">📤 Copy PC</button>
            <button type="button" class="mini-btn cn-send-chat" title="Send current Notepad + Calc result to LocalGravity AI chat">💬 Ask AI</button>
          </div>
        </div>

        <!-- Live Shared Context Banner (always visible across Notepad & Calculator!) -->
        <div class="cn-shared-bar" style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;padding:6px 10px;border-radius:9px;background:linear-gradient(90deg,rgba(16,185,129,0.12),rgba(56,189,248,0.12));border:1px solid rgba(52,211,153,0.32);font-size:12px;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="color:#6ee7b7;font-weight:700;">🔗 Live Handoff:</span>
            <span class="cn-note-pill" style="color:#f8fafc;">Notepad = <strong>—</strong></span>
            <span class="cn-sum-pill" style="color:#94a3b8;">Sum = <strong>—</strong></span>
          </div>
          <button type="button" class="mini-btn cn-jump-calc" style="border-color:rgba(56,189,248,0.5);color:#7dd3fc;">🧮 Use in Calc →</button>
        </div>

        <!-- Main Workspace Body -->
        <div class="cn-body" style="display:grid;gap:9px;flex:1;min-height:0;overflow-y:auto;">
          <!-- SMART MATH NOTEPAD -->
          <div class="cn-notepad-card" style="display:flex;flex-direction:column;gap:6px;padding:9px 10px;border-radius:10px;background:rgba(15,23,42,0.84);border:1px solid rgba(148,163,184,0.24);">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
              <strong style="font-size:12.5px;color:#6ee7b7;">📝 Smart Math Notepad (Auto-Evaluates Every Line)</strong>
              <div style="display:flex;gap:5px;">
                <button type="button" class="mini-btn cn-note-insert-calc" title="Append current Calculator result as a new Notepad line">+ Pull Calc</button>
                <button type="button" class="mini-btn cn-note-clear">Clear</button>
              </div>
            </div>
            <div style="display:grid;grid-template-columns:1fr minmax(92px,auto);gap:6px;align-items:stretch;">
              <textarea class="cn-note-input" rows="8" spellcheck="false"
                placeholder="Type notes, numbers, or formulas (e.g. v100 = 380, psu = 120, total = v100 + psu)…"
                style="width:100%;min-height:175px;resize:vertical;background:#090d16;color:#f8fafc;border:1px solid #263148;border-radius:8px;padding:8px 10px;font-family:var(--font-mono,monospace);font-size:12.5px;line-height:1.55;"></textarea>
              <div class="cn-note-gutter" style="background:#070b13;border:1px solid #1e293b;border-radius:8px;padding:8px 8px;font-family:var(--font-mono,monospace);font-size:12px;line-height:1.55;overflow-y:auto;text-align:right;min-width:92px;"></div>
            </div>
            <div class="cn-note-vars" style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;font-size:11.5px;"></div>
          </div>

          <!-- SEAMLESS SCIENTIFIC CALCULATOR -->
          <div class="cn-calc-card" style="display:flex;flex-direction:column;gap:7px;padding:9px 10px;border-radius:10px;background:rgba(15,23,42,0.88);border:1px solid rgba(56,189,248,0.28);">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
              <strong style="font-size:12.5px;color:#7dd3fc;">🧮 Seamless Scientific Calculator</strong>
              <div style="display:flex;gap:5px;">
                <button type="button" class="mini-btn cn-calc-save-note" style="border-color:rgba(52,211,153,0.5);color:#6ee7b7;">→ Save to Note</button>
                <button type="button" class="mini-btn cn-calc-mem-badge" title="Click to recall memory (MR)">M: 0</button>
              </div>
            </div>

            <!-- Live Notepad Variable & Result Chips directly inside Calculator -->
            <div class="cn-calc-note-chips" style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;"></div>

            <!-- Display -->
            <div style="background:#070b13;border:1px solid #263148;border-radius:9px;padding:8px 10px;">
              <input type="text" class="cn-calc-expr" placeholder="Type expression or tap + − × ÷ to continue from Notepad result…"
                style="width:100%;background:transparent;border:none;outline:none;color:#94a3b8;font-family:var(--font-mono,monospace);font-size:12.5px;text-align:right;margin-bottom:3px;" />
              <div class="cn-calc-display" style="font-family:var(--font-mono,monospace);font-size:22px;font-weight:800;color:#f8fafc;text-align:right;word-break:break-all;">0</div>
              <div class="cn-calc-hint" style="font-size:11px;color:#64748b;text-align:right;margin-top:2px;">Auto-linked to Notepad result</div>
            </div>

            <!-- Scientific + Numeric Keypad -->
            <div class="cn-keypad" style="display:grid;grid-template-columns:repeat(5,1fr);gap:5px;">
              <button type="button" class="cn-k fn" data-act="note">NOTE</button>
              <button type="button" class="cn-k fn" data-ins="sqrt(">√</button>
              <button type="button" class="cn-k fn" data-ins="^">xʸ</button>
              <button type="button" class="cn-k fn" data-ins="(">(</button>
              <button type="button" class="cn-k fn" data-ins=")">)</button>

              <button type="button" class="cn-k fn" data-ins="sin(">sin</button>
              <button type="button" class="cn-k fn" data-ins="cos(">cos</button>
              <button type="button" class="cn-k fn" data-ins="log(">log</button>
              <button type="button" class="cn-k fn" data-ins="ln(">ln</button>
              <button type="button" class="cn-k fn" data-ins="pi">π</button>

              <button type="button" class="cn-k mem" data-act="mc">MC</button>
              <button type="button" class="cn-k mem" data-act="mr">MR</button>
              <button type="button" class="cn-k mem" data-act="mplus">M+</button>
              <button type="button" class="cn-k act" data-act="back">⌫</button>
              <button type="button" class="cn-k clr" data-act="clear">AC</button>

              <button type="button" class="cn-k num" data-ins="7">7</button>
              <button type="button" class="cn-k num" data-ins="8">8</button>
              <button type="button" class="cn-k num" data-ins="9">9</button>
              <button type="button" class="cn-k op" data-op="/">÷</button>
              <button type="button" class="cn-k op" data-op="%">%</button>

              <button type="button" class="cn-k num" data-ins="4">4</button>
              <button type="button" class="cn-k num" data-ins="5">5</button>
              <button type="button" class="cn-k num" data-ins="6">6</button>
              <button type="button" class="cn-k op" data-op="*">×</button>
              <button type="button" class="cn-k fn" data-act="ans">Ans</button>

              <button type="button" class="cn-k num" data-ins="1">1</button>
              <button type="button" class="cn-k num" data-ins="2">2</button>
              <button type="button" class="cn-k num" data-ins="3">3</button>
              <button type="button" class="cn-k op" data-op="-">−</button>
              <button type="button" class="cn-k eq" data-act="eval" style="grid-row:span 2;background:linear-gradient(135deg,#2563eb,#0ea5e9);color:#fff;font-size:18px;">=</button>

              <button type="button" class="cn-k num" data-ins="0" style="grid-column:span 2;">0</button>
              <button type="button" class="cn-k num" data-ins=".">.</button>
              <button type="button" class="cn-k op" data-op="+">+</button>
            </div>

            <!-- Calc Tape History -->
            <div class="cn-calc-history" style="max-height:92px;overflow-y:auto;font-size:11.5px;display:flex;flex-direction:column;gap:3px;"></div>
          </div>
        </div>
        <div class="cn-status-msg" style="font-size:11.5px;color:#6ee7b7;min-height:16px;"></div>
      </div>
    `;

    // Inject lightweight keypad styles once
    if (!document.getElementById("cnWorkbenchStyle")) {
      const st = document.createElement("style");
      st.id = "cnWorkbenchStyle";
      st.textContent = `
        .cn-k { border:1px solid #263148; background:#111827; color:#e6edf7; border-radius:8px; padding:9px 4px; font-size:13.5px; font-weight:700; cursor:pointer; user-select:none; touch-action:manipulation; }
        .cn-k:hover { background:#1e293b; border-color:#38bdf8; }
        .cn-k:active { transform:scale(0.97); }
        .cn-k.fn { background:#0f172a; color:#93c5fd; font-size:12px; }
        .cn-k.mem { background:#0f172a; color:#c4b5fd; font-size:11.5px; }
        .cn-k.op { background:rgba(56,189,248,0.14); color:#7dd3fc; border-color:rgba(56,189,248,0.35); font-size:15px; }
        .cn-k.clr { background:rgba(239,68,68,0.15); color:#fca5a5; border-color:rgba(239,68,68,0.4); }
        .cn-k.act { background:rgba(245,158,11,0.14); color:#fde68a; border-color:rgba(245,158,11,0.35); }
      `;
      document.head.appendChild(st);
    }

    const modeBtns = root.querySelectorAll(".cn-mode-btn");
    const noteCard = root.querySelector(".cn-notepad-card");
    const calcCard = root.querySelector(".cn-calc-card");
    const noteInput = root.querySelector(".cn-note-input");
    const noteGutter = root.querySelector(".cn-note-gutter");
    const noteVarsEl = root.querySelector(".cn-note-vars");
    const notePill = root.querySelector(".cn-note-pill");
    const sumPill = root.querySelector(".cn-sum-pill");
    const jumpCalcBtn = root.querySelector(".cn-jump-calc");
    const calcNoteChips = root.querySelector(".cn-calc-note-chips");
    const calcExprInput = root.querySelector(".cn-calc-expr");
    const calcDisplay = root.querySelector(".cn-calc-display");
    const calcHint = root.querySelector(".cn-calc-hint");
    const calcMemBadge = root.querySelector(".cn-calc-mem-badge");
    const calcHistEl = root.querySelector(".cn-calc-history");
    const statusMsg = root.querySelector(".cn-status-msg");

    function flashStatus(msg, isErr) {
      statusMsg.textContent = msg;
      statusMsg.style.color = isErr ? "#fca5a5" : "#6ee7b7";
      setTimeout(() => { if (statusMsg.textContent === msg) statusMsg.textContent = ""; }, 3500);
    }

    function buildCalcScope() {
      const sc = Object.assign({}, parsedNote.vars || {});
      if (parsedNote.lastVal !== null) {
        sc.note = parsedNote.lastVal;
        sc.note_last = parsedNote.lastVal;
      }
      if (parsedNote.sumVal !== null) {
        sc.note_sum = parsedNote.sumVal;
        sc.sum = parsedNote.sumVal;
      }
      const ansNum = Number(state.calc_result);
      if (isFinite(ansNum)) sc.ans = ansNum;
      sc.mem = Number(state.calc_memory || 0);
      return sc;
    }

    function scheduleSave() {
      if (saveTimer) clearTimeout(saveTimer);
      saveTimer = setTimeout(() => {
        fetch("/api/workbench/state", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(state),
        }).catch(() => {});
      }, 450);
    }

    function applyMode(mode) {
      state.active_app = mode;
      modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
      noteCard.classList.toggle("hidden", mode === "calculator");
      calcCard.classList.toggle("hidden", mode === "notepad");
      // When switching directly to Calculator, if calc is blank/0 and Notepad has a fresh result, show it immediately!
      if (mode === "calculator" && parsedNote.lastVal !== null && (!state.calc_expr || state.calc_expr.trim() === "")) {
        const nf = fmtNum(parsedNote.lastVal);
        calcDisplay.textContent = nf;
        calcHint.textContent = `Ready with Notepad result (${parsedNote.lastLabel} = ${nf}) — tap + − × ÷ to continue!`;
      }
      scheduleSave();
    }

    function recomputeNotepad(andSave) {
      state.notepad_text = noteInput.value;
      parsedNote = evaluateNotepad(state.notepad_text);
      state.notepad_last_result = parsedNote.lastVal;
      state.notepad_last_label = parsedNote.lastLabel;
      state.notepad_sum = parsedNote.sumVal;
      state.notepad_vars = parsedNote.vars;

      // Render line-by-line results gutter
      noteGutter.innerHTML = parsedNote.lines.map((ln) => {
        if (ln.value !== null) {
          return `<div class="cn-gut-val" data-val="${esc(ln.formatted)}" title="Click to send ${esc(ln.formatted)} to Calculator" style="color:#4ade80;cursor:pointer;white-space:nowrap;">= ${esc(ln.formatted)}</div>`;
        }
        return `<div style="color:#334155;">·</div>`;
      }).join("");
      noteGutter.querySelectorAll(".cn-gut-val").forEach((el) => {
        el.addEventListener("click", () => {
          sendValueToCalc(el.dataset.val, "Notepad line");
        });
      });

      const lastTxt = parsedNote.lastVal !== null ? `${fmtNum(parsedNote.lastVal)}${parsedNote.lastLabel ? ` (${parsedNote.lastLabel})` : ""}` : "—";
      const sumTxt = parsedNote.sumVal !== null ? fmtNum(parsedNote.sumVal) : "—";
      notePill.innerHTML = `Notepad = <strong style="color:#4ade80;">${esc(lastTxt)}</strong>`;
      sumPill.innerHTML = `Sum = <strong style="color:#7dd3fc;">${esc(sumTxt)}</strong>`;
      jumpCalcBtn.textContent = parsedNote.lastVal !== null ? `🧮 Calc with ${fmtNum(parsedNote.lastVal)} →` : "🧮 Open Calc →";

      // Update variable chips in both Notepad & Calculator
      const varEntries = Object.entries(parsedNote.vars || {});
      noteVarsEl.innerHTML = varEntries.length
        ? `<span style="color:#94a3b8;">Variables synced to Calc:</span> ` +
          varEntries.map(([k, v]) => `<span style="padding:2px 7px;border-radius:999px;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.3);color:#bae6fd;font-family:var(--font-mono,monospace);">${esc(k)}=${esc(fmtNum(v))}</span>`).join("")
        : `<span style="color:#64748b;">Tip: Write <code>price = 380</code> then <code>price * 1.08</code> — Calculator auto-knows every result!</span>`;

      renderCalcNoteChips();
      updateCalcLivePreview();
      if (andSave) scheduleSave();
    }

    function renderCalcNoteChips() {
      const chips = [];
      if (parsedNote.lastVal !== null) {
        chips.push(`<button type="button" class="mini-btn cn-chip" data-ins="${esc(fmtNum(parsedNote.lastVal))}" style="border-color:#34d399;color:#6ee7b7;font-weight:700;">📝 Note: ${esc(fmtNum(parsedNote.lastVal))}</button>`);
      }
      if (parsedNote.sumVal !== null && parsedNote.count > 1) {
        chips.push(`<button type="button" class="mini-btn cn-chip" data-ins="${esc(fmtNum(parsedNote.sumVal))}" style="border-color:#38bdf8;color:#7dd3fc;">Σ Sum: ${esc(fmtNum(parsedNote.sumVal))}</button>`);
      }
      Object.entries(parsedNote.vars || {}).slice(0, 6).forEach(([k, v]) => {
        chips.push(`<button type="button" class="mini-btn cn-chip" data-ins="${esc(k)}" title="Insert Notepad variable ${esc(k)} (${esc(fmtNum(v))})" style="border-color:rgba(192,132,252,0.45);color:#e9d5ff;">${esc(k)}=${esc(fmtNum(v))}</button>`);
      });
      calcNoteChips.innerHTML = chips.length
        ? chips.join("")
        : `<span class="small muted">No Notepad numbers yet — type a math line in Notepad and it appears here live.</span>`;
      calcNoteChips.querySelectorAll(".cn-chip").forEach((b) => {
        b.addEventListener("click", () => {
          insertIntoCalc(b.dataset.ins, false);
        });
      });
    }

    function updateCalcLivePreview() {
      const expr = calcExprInput.value.trim();
      state.calc_expr = calcExprInput.value;
      if (!expr) {
        if (parsedNote.lastVal !== null) {
          calcDisplay.textContent = fmtNum(parsedNote.lastVal);
          calcHint.textContent = `Synced from Notepad (${parsedNote.lastLabel}) — press any operator to calculate`;
        } else {
          calcDisplay.textContent = state.calc_result || "0";
          calcHint.textContent = "Ready";
        }
        return;
      }
      const val = evalMathExpr(expr, buildCalcScope());
      if (val !== null) {
        calcDisplay.textContent = fmtNum(val);
        calcHint.textContent = "Live preview (= to commit)";
      } else {
        calcHint.textContent = "Editing expression…";
      }
    }

    function insertIntoCalc(tok, isOp) {
      let cur = calcExprInput.value;
      if (isOp) {
        if (!cur.trim()) {
          // SEAMLESS HANDOFF: if calc is empty, automatically seed with live Notepad result (or last calc result)!
          const seed = parsedNote.lastVal !== null ? fmtNum(parsedNote.lastVal) : (state.calc_result || "0");
          cur = seed;
        } else if (calcJustEvaluated) {
          cur = state.calc_result || cur;
        }
        calcJustEvaluated = false;
        calcExprInput.value = cur + " " + tok + " ";
      } else {
        if (calcJustEvaluated) {
          cur = "";
          calcJustEvaluated = false;
        }
        calcExprInput.value = cur + tok;
      }
      updateCalcLivePreview();
      calcExprInput.focus();
      scheduleSave();
    }

    function sendValueToCalc(valStr, sourceLabel) {
      calcExprInput.value = String(valStr);
      state.calc_result = String(valStr);
      calcJustEvaluated = false;
      if (state.active_app === "notepad") applyMode("calculator");
      updateCalcLivePreview();
      flashStatus(`Sent ${valStr} from ${sourceLabel} → Calculator`);
      scheduleSave();
    }

    function commitCalcEval() {
      const expr = calcExprInput.value.trim();
      if (!expr) {
        if (parsedNote.lastVal !== null) {
          const nf = fmtNum(parsedNote.lastVal);
          state.calc_result = nf;
          calcDisplay.textContent = nf;
        }
        return;
      }
      const val = evalMathExpr(expr, buildCalcScope());
      if (val === null) {
        calcHint.textContent = "Could not evaluate expression";
        return;
      }
      const f = fmtNum(val);
      state.calc_result = f;
      calcDisplay.textContent = f;
      calcHint.textContent = `${expr} = ${f}`;
      calcJustEvaluated = true;
      state.calc_history = [{ expr, res: f, ts: Date.now() }, ...(state.calc_history || [])].slice(0, 12);
      renderCalcHistory();
      scheduleSave();
    }

    function renderCalcHistory() {
      const hist = state.calc_history || [];
      if (!hist.length) {
        calcHistEl.innerHTML = "";
        return;
      }
      calcHistEl.innerHTML = hist.slice(0, 6).map((h) =>
        `<div class="cn-h-row" data-res="${esc(h.res)}" style="display:flex;justify-content:space-between;gap:8px;padding:3px 7px;border-radius:6px;background:rgba(2,6,23,0.65);cursor:pointer;">
          <span style="color:#94a3b8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(h.expr)}</span>
          <strong style="color:#7dd3fc;font-family:var(--font-mono,monospace);">= ${esc(h.res)}</strong>
        </div>`
      ).join("");
      calcHistEl.querySelectorAll(".cn-h-row").forEach((el) => {
        el.addEventListener("click", () => insertIntoCalc(el.dataset.res, false));
      });
    }

    function appendCalcToNotepad() {
      const expr = calcExprInput.value.trim();
      const val = expr ? evalMathExpr(expr, buildCalcScope()) : Number(state.calc_result);
      const out = (val !== null && isFinite(val)) ? fmtNum(val) : (state.calc_result || "0");
      const n = Object.keys(parsedNote.vars || {}).filter((k) => k.startsWith("calc")).length + 1;
      const line = expr && expr !== out ? `calc_${n} = ${expr}  # = ${out}` : `calc_${n} = ${out}`;
      noteInput.value = (noteInput.value.trimEnd() ? noteInput.value.trimEnd() + "\n" : "") + line + "\n";
      recomputeNotepad(true);
      flashStatus(`Saved calc_${n} = ${out} → Notepad`);
    }

    // Event wiring
    modeBtns.forEach((b) => b.addEventListener("click", () => applyMode(b.dataset.mode)));
    noteInput.addEventListener("input", () => recomputeNotepad(true));
    calcExprInput.addEventListener("input", () => { calcJustEvaluated = false; updateCalcLivePreview(); scheduleSave(); });
    calcExprInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); commitCalcEval(); }
    });

    jumpCalcBtn.addEventListener("click", () => {
      if (parsedNote.lastVal !== null) {
        sendValueToCalc(fmtNum(parsedNote.lastVal), parsedNote.lastLabel || "Notepad");
      } else {
        applyMode("calculator");
      }
    });

    root.querySelector(".cn-calc-save-note").addEventListener("click", appendCalcToNotepad);
    root.querySelector(".cn-note-insert-calc").addEventListener("click", appendCalcToNotepad);
    root.querySelector(".cn-note-clear").addEventListener("click", () => {
      noteInput.value = "";
      recomputeNotepad(true);
    });

    root.querySelectorAll(".cn-k").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.dataset.ins) return insertIntoCalc(btn.dataset.ins, false);
        if (btn.dataset.op) return insertIntoCalc(btn.dataset.op, true);
        const act = btn.dataset.act;
        if (act === "eval") return commitCalcEval();
        if (act === "clear") {
          calcExprInput.value = "";
          state.calc_result = "0";
          calcJustEvaluated = false;
          updateCalcLivePreview();
          scheduleSave();
        } else if (act === "back") {
          calcExprInput.value = calcExprInput.value.slice(0, -1);
          updateCalcLivePreview();
          scheduleSave();
        } else if (act === "note") {
          if (parsedNote.lastVal !== null) insertIntoCalc(fmtNum(parsedNote.lastVal), false);
          else flashStatus("No Notepad result yet", true);
        } else if (act === "ans") {
          insertIntoCalc(state.calc_result || "0", false);
        } else if (act === "mplus") {
          const cur = Number(calcDisplay.textContent);
          if (isFinite(cur)) {
            state.calc_memory = Number(state.calc_memory || 0) + cur;
            calcMemBadge.textContent = "M: " + fmtNum(state.calc_memory);
            scheduleSave();
          }
        } else if (act === "mr") {
          insertIntoCalc(fmtNum(Number(state.calc_memory || 0)), false);
        } else if (act === "mc") {
          state.calc_memory = 0;
          calcMemBadge.textContent = "M: 0";
          scheduleSave();
        }
      });
    });

    calcMemBadge.addEventListener("click", () => insertIntoCalc(fmtNum(Number(state.calc_memory || 0)), false));

    // Seamless Windows PC Clipboard Sync (pulls results from Windows Notepad / Windows Calculator!)
    root.querySelector(".cn-pull-clip").addEventListener("click", async () => {
      try {
        const r = await fetch("/api/workbench/pc-clipboard", { cache: "no-store" });
        const d = await r.json();
        if (!d.ok || !d.text) {
          flashStatus("PC clipboard is empty", true);
          return;
        }
        if (d.number !== null && d.number !== undefined) {
          noteInput.value = (noteInput.value.trimEnd() ? noteInput.value.trimEnd() + "\n" : "") + `pc_clip = ${d.number}\n`;
          recomputeNotepad(true);
          sendValueToCalc(String(d.number), "Windows Clipboard");
        } else {
          noteInput.value = (noteInput.value.trimEnd() ? noteInput.value.trimEnd() + "\n" : "") + d.text + "\n";
          recomputeNotepad(true);
          flashStatus("Pulled text from Windows Clipboard → Notepad");
        }
      } catch (_) {
        flashStatus("Could not read PC clipboard", true);
      }
    });

    root.querySelector(".cn-push-clip").addEventListener("click", async () => {
      const val = calcDisplay.textContent || (parsedNote.lastVal !== null ? fmtNum(parsedNote.lastVal) : "");
      if (!val) return;
      try { if (navigator.clipboard) await navigator.clipboard.writeText(val); } catch (_) {}
      try {
        await fetch("/api/workbench/pc-clipboard", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: val }),
        });
        flashStatus(`Copied "${val}" to Phone & Windows PC Clipboard!`);
      } catch (_) {
        flashStatus(`Copied "${val}" locally`);
      }
    });

    root.querySelector(".cn-send-chat").addEventListener("click", () => {
      const val = calcDisplay.textContent || "0";
      const noteVal = parsedNote.lastVal !== null ? fmtNum(parsedNote.lastVal) : "none";
      const msg = `From Calc/Notepad workbench — Calculator result: ${val}${calcExprInput.value ? ` (expr: ${calcExprInput.value})` : ""}, latest Notepad result: ${noteVal}.`;
      if (onSendToChat) {
        onSendToChat(msg);
        flashStatus("Inserted into AI Chat box!");
      }
    });

    async function loadFromServer() {
      try {
        const r = await fetch("/api/workbench/state", { cache: "no-store" });
        if (r.ok) {
          const d = await r.json();
          Object.assign(state, d);
        }
      } catch (_) {}
      noteInput.value = state.notepad_text || "";
      calcExprInput.value = state.calc_expr || "";
      calcMemBadge.textContent = "M: " + fmtNum(Number(state.calc_memory || 0));
      recomputeNotepad(false);
      renderCalcHistory();
      applyMode(state.active_app || "split");
    }

    loadFromServer();
    return { reload: loadFromServer, setMode: applyMode };
  }

  global.mountCalcNotepad = mountCalcNotepad;
})(window);
