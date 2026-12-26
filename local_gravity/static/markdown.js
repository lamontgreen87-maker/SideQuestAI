/**
 * GitHub-Flavored Markdown, Diff, Clickable File Links, Mermaid Diagrams, LaTeX Math,
 * and Artifact Section-Review Comments renderer.
 */
(function (global) {
  let mermaidLoading = null;
  let katexLoading = null;

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderDiffHtml(diffText) {
    if (!diffText) return "";
    const lines = String(diffText).split("\n");
    const html = lines
      .map((line) => {
        const esc = escapeHtml(line);
        if (line.startsWith("+++") || line.startsWith("---")) return `<span class="diff-line muted">${esc}</span>`;
        if (line.startsWith("@@")) return `<span class="diff-line diff-hunk">${esc}</span>`;
        if (line.startsWith("+")) return `<span class="diff-line diff-add">${esc}</span>`;
        if (line.startsWith("-")) return `<span class="diff-line diff-del">${esc}</span>`;
        return `<span class="diff-line">${esc}</span>`;
      })
      .join("");
    return `<pre class="diff-lines">${html}</pre>`;
  }

  const FILE_REF_RE = /^([A-Za-z0-9_./\\-]+\.(?:py|js|ts|tsx|jsx|json|md|html|css|ps1|sh|yaml|yml|toml|txt|sql|go|rs|cpp|c|h))(?::(\d+)(?:-\d+)?)?$/i;

  function renderInline(text) {
    let s = escapeHtml(text);

    // Protect inline code + detect clickable file:line references
    const slots = [];
    s = s.replace(/`([^`]+)`/g, (_, code) => {
      const idx = slots.length;
      const m = code.trim().match(FILE_REF_RE);
      if (m) {
        const fpath = m[1];
        const fline = m[2] || "";
        slots.push(
          `<button type="button" class="file-jump-link" data-jump-file="${fpath}" data-jump-line="${fline}" title="Open ${fpath}${fline ? ":" + fline : ""}">${code}</button>`
        );
      } else {
        slots.push(`<code>${code}</code>`);
      }
      return `\u0000SLOT${idx}\u0000`;
    });

    // Protect inline LaTeX math: \( ... \) or $...$ (avoid matching $100 currency)
    s = s.replace(/\\\((.+?)\\\)/g, (_, tex) => {
      const idx = slots.length;
      slots.push(`<span class="lg-math-inline" data-tex="${encodeURIComponent(tex)}">${tex}</span>`);
      return `\u0000SLOT${idx}\u0000`;
    });
    s = s.replace(/(^|[^\\$])\$([^\s$][^$\n]*?[^\s$]|[^\s$])\$(?!\d)/g, (full, pre, tex) => {
      const idx = slots.length;
      slots.push(`${pre}<span class="lg-math-inline" data-tex="${encodeURIComponent(tex)}">${tex}</span>`);
      return `\u0000SLOT${idx}\u0000`;
    });

    // File markdown links [label](file:///path#L42) -> jump button
    s = s.replace(/\[([^\]]+)\]\(file:\/\/\/?([^\s)#]+)(?:#L(\d+)(?:-L?\d+)?)?\)/gi, (_, label, fpath, fline) => {
      return `<button type="button" class="file-jump-link" data-jump-file="${decodeURIComponent(fpath)}" data-jump-line="${fline || ""}">${label}</button>`;
    });

    // Web links [label](https://...)
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
      return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });

    // Bold, italic, strike
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");

    // Restore protected slots
    s = s.replace(/\u0000SLOT(\d+)\u0000/g, (_, idx) => slots[Number(idx)]);
    return s;
  }

  function renderMarkdown(md, opts = {}) {
    if (!md) return "";
    const commentable = Boolean(opts.commentable);
    const commentsBySection = opts.commentsBySection || {};
    const lines = String(md).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;
    let sectionIdx = 0;

    function wrapCommentable(html, labelText) {
      if (!commentable) return html;
      const sid = `sec-${sectionIdx++}`;
      const snippet = String(labelText || "").replace(/\s+/g, " ").trim().slice(0, 72);
      const existing = commentsBySection[sid] || [];
      const notesHtml = existing.length
        ? `<div class="sec-comments">${existing
            .map(
              (c, ci) =>
                `<div class="sec-comment-item"><span>💬 ${escapeHtml(c.text)}</span>` +
                `<button type="button" class="sec-comment-del" data-del-comment="${sid}:${ci}" title="Remove">✕</button></div>`
            )
            .join("")}</div>`
        : "";
      return (
        `<div class="review-block" data-section-id="${sid}">` +
        `<div class="review-block-body">${html}` +
        `<button type="button" class="review-add-btn" data-add-comment="${sid}" data-section-label="${escapeHtml(snippet)}" title="Add review comment to this section">+ Comment</button>` +
        `</div>${notesHtml}</div>`
      );
    }

    while (i < lines.length) {
      const line = lines[i];

      // Display LaTeX math block $$ ... $$ or \[ ... \]
      if (line.trim() === "$$" || line.trim() === "\\[") {
        const endTok = line.trim() === "$$" ? "$$" : "\\]";
        const buf = [];
        i++;
        while (i < lines.length && lines[i].trim() !== endTok) {
          buf.push(lines[i]);
          i++;
        }
        i++;
        const tex = buf.join("\n").trim();
        out.push(`<div class="lg-math-block" data-tex="${encodeURIComponent(tex)}">${escapeHtml(tex)}</div>`);
        continue;
      }

      // Single-line display math $$ ... $$
      const singleMath = line.trim().match(/^\$\$(.+)\$\$$/);
      if (singleMath) {
        const tex = singleMath[1].trim();
        out.push(`<div class="lg-math-block" data-tex="${encodeURIComponent(tex)}">${escapeHtml(tex)}</div>`);
        i++;
        continue;
      }

      // Fenced code block (including mermaid & diff)
      const fenceMatch = line.match(/^```([\w.+-]*)\s*$/);
      if (fenceMatch) {
        const lang = (fenceMatch[1] || "text").toLowerCase();
        const buf = [];
        i++;
        while (i < lines.length && !lines[i].startsWith("```")) {
          buf.push(lines[i]);
          i++;
        }
        i++;
        const rawCode = buf.join("\n");
        if (lang === "diff") {
          out.push(`<div class="diff-block"><div class="diff-header">diff</div>${renderDiffHtml(rawCode)}</div>`);
        } else if (lang === "mermaid") {
          out.push(
            `<div class="mermaid-card"><div class="code-head"><span>mermaid</span>` +
              `<button type="button" class="mini-btn copy-code-btn" data-code="${encodeURIComponent(rawCode)}">Copy</button></div>` +
              `<div class="lg-mermaid" data-mermaid="${encodeURIComponent(rawCode)}"><pre class="mermaid-fallback">${escapeHtml(rawCode)}</pre></div></div>`
          );
        } else {
          out.push(
            `<pre><div class="code-head"><span>${escapeHtml(lang)}</span>` +
              `<button type="button" class="mini-btn copy-code-btn" data-code="${encodeURIComponent(rawCode)}">Copy</button></div>` +
              `<code>${escapeHtml(rawCode)}</code></pre>`
          );
        }
        continue;
      }

      if (!line.trim()) {
        i++;
        continue;
      }

      if (/^([-*_])\1{2,}\s*$/.test(line.trim())) {
        out.push("<hr />");
        i++;
        continue;
      }

      // Headings
      const hMatch = line.match(/^(#{1,6})\s+(.+)$/);
      if (hMatch) {
        const level = hMatch[1].length;
        out.push(wrapCommentable(`<h${level}>${renderInline(hMatch[2])}</h${level}>`, hMatch[2]));
        i++;
        continue;
      }

      // Blockquote or GitHub Alert
      if (line.trimStart().startsWith(">")) {
        const qLines = [];
        while (i < lines.length && lines[i].trimStart().startsWith(">")) {
          qLines.push(lines[i].trimStart().replace(/^>\s?/, ""));
          i++;
        }
        const alertMatch = qLines[0].match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$/i);
        if (alertMatch) {
          const kind = alertMatch[1].toLowerCase();
          const rest = [alertMatch[2], ...qLines.slice(1)].filter(Boolean).join("<br />");
          out.push(
            `<div class="md-alert ${kind}"><div class="md-alert-title">${kind.toUpperCase()}</div>` +
              `<div>${renderInline(rest)}</div></div>`
          );
        } else {
          out.push(`<blockquote>${qLines.map((l) => renderInline(l)).join("<br />")}</blockquote>`);
        }
        continue;
      }

      // GFM Table
      if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const parseRow = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join("")}</tr></thead>`;
        const tbody = `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${renderInline(c)}</td>`).join("")}</tr>`).join("")}</tbody>`;
        out.push(`<table>${thead}${tbody}</table>`);
        continue;
      }

      // Unordered / Task list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        const rawList = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          const itemText = lines[i].replace(/^\s*[-*+]\s+/, "");
          rawList.push(itemText);
          const taskMatch = itemText.match(/^\[([ xX])\]\s+(.*)$/);
          if (taskMatch) {
            const checked = taskMatch[1].toLowerCase() === "x" ? "checked" : "";
            items.push(`<li style="list-style:none;"><input type="checkbox" disabled ${checked} /> ${renderInline(taskMatch[2])}</li>`);
          } else {
            items.push(`<li>${renderInline(itemText)}</li>`);
          }
          i++;
        }
        out.push(wrapCommentable(`<ul>${items.join("")}</ul>`, rawList[0] || "List"));
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        const rawList = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          const txt = lines[i].replace(/^\s*\d+\.\s+/, "");
          rawList.push(txt);
          items.push(`<li>${renderInline(txt)}</li>`);
          i++;
        }
        out.push(wrapCommentable(`<ol>${items.join("")}</ol>`, rawList[0] || "Steps"));
        continue;
      }

      // Paragraph
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,6}\s+|```|\$\$|\\\[|\s*[-*+]\s+|\s*\d+\.\s+|>\s?)/.test(lines[i])
      ) {
        pLines.push(lines[i]);
        i++;
      }
      const pText = pLines.join(" ");
      out.push(wrapCommentable(`<p>${renderInline(pText)}</p>`, pText));
    }

    return out.join("\n");
  }

  function loadScriptOnce(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.async = true;
      s.onload = resolve;
      s.onerror = reject;
      document.head.appendChild(s);
    });
  }

  function loadCssOnce(href) {
    if (document.querySelector(`link[href="${href}"]`)) return;
    const l = document.createElement("link");
    l.rel = "stylesheet";
    l.href = href;
    document.head.appendChild(l);
  }

  function ensureMermaid() {
    if (global.mermaid) return Promise.resolve(global.mermaid);
    if (!mermaidLoading) {
      mermaidLoading = loadScriptOnce("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js")
        .then(() => {
          global.mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "loose" });
          return global.mermaid;
        })
        .catch(() => null);
    }
    return mermaidLoading;
  }

  function ensureKatex() {
    if (global.katex) return Promise.resolve(global.katex);
    if (!katexLoading) {
      loadCssOnce("https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css");
      katexLoading = loadScriptOnce("https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js")
        .then(() => global.katex)
        .catch(() => null);
    }
    return katexLoading;
  }

  /** Progressively upgrade Mermaid & LaTeX nodes inside a rendered container (safe offline fallback). */
  function enhanceContainer(rootEl) {
    if (!rootEl) return;

    const mermaidNodes = rootEl.querySelectorAll(".lg-mermaid[data-mermaid]");
    if (mermaidNodes.length) {
      ensureMermaid().then(async (m) => {
        if (!m) return;
        for (const el of mermaidNodes) {
          if (el.dataset.rendered) continue;
          el.dataset.rendered = "1";
          const code = decodeURIComponent(el.dataset.mermaid || "");
          try {
            const uid = "mmd_" + Math.random().toString(36).slice(2, 10);
            const { svg } = await m.render(uid, code);
            el.innerHTML = svg;
          } catch {
            // Keep clean source code fallback
          }
        }
      });
    }

    const mathNodes = rootEl.querySelectorAll(".lg-math-inline[data-tex], .lg-math-block[data-tex]");
    if (mathNodes.length) {
      ensureKatex().then((k) => {
        if (!k) return;
        for (const el of mathNodes) {
          if (el.dataset.rendered) continue;
          el.dataset.rendered = "1";
          const tex = decodeURIComponent(el.dataset.tex || "");
          const displayMode = el.classList.contains("lg-math-block");
          try {
            k.render(tex, el, { displayMode, throwOnError: false });
          } catch {}
        }
      });
    }
  }

  global.LGMarkdown = {
    escapeHtml,
    renderMarkdown,
    renderDiffHtml,
    enhanceContainer,
  };
})(window);
