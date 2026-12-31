"""Export ScienceBot knowledge base into a static SideQuestAI Science Wiki."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from science_bot import ScienceBot  # noqa: E402
from subject_hubs import (  # noqa: E402
    SUBJECT_HUBS,
    classify_article_hub,
    classify_lesson_hub,
    classify_text_to_hub,
)

SITE_DIR = BASE_DIR / "site"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>SideQuestAI — Autonomous Science Dispatch</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,500&display=swap" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>
    :root {
      --bg: #0a0e16;
      --surface: #111824;
      --surface-2: #182131;
      --border: #253146;
      --text: #edf2fa;
      --muted: #93a4bd;
      --accent: #60a5fa;
      --green: #3fb950;
      --gold: #eab308;
      --teal: #2dd4bf;
      --code-bg: #0b1019;
      --serif: "Newsreader", Georgia, "Times New Roman", serif;
      --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.62;
    }
    header {
      border-bottom: 2px solid var(--border);
      background: radial-gradient(circle at top right, rgba(96, 165, 250, 0.08), transparent 45%), #0d131f;
      padding: 1.35rem 1.25rem 1.15rem;
    }
    .container {
      max-width: 1260px;
      margin: 0 auto;
    }
    .masthead-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.74rem;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--muted);
      padding-bottom: 0.65rem;
      margin-bottom: 0.85rem;
      border-bottom: 1px solid var(--border);
    }
    .header-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
    }
    h1 {
      margin: 0;
      font-family: var(--serif);
      font-size: 2.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.1;
    }
    .subtitle {
      margin: 0.3rem 0 0;
      color: var(--muted);
      font-size: 0.94rem;
    }
    .stats-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
    }
    .stat-pill {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.3rem 0.75rem;
      font-size: 0.82rem;
      color: var(--muted);
    }
    .stat-pill strong { color: var(--text); }
    .controls {
      margin-top: 1.1rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      align-items: center;
    }
    input[type="search"] {
      flex: 1 1 280px;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0.55rem 0.85rem;
      font-size: 0.95rem;
    }
    input[type="search"]:focus {
      outline: 2px solid var(--accent);
      border-color: transparent;
    }
    label.chk {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 0.42rem 0.75rem;
      border-radius: 8px;
      font-size: 0.86rem;
      cursor: pointer;
      user-select: none;
    }
    button.btn {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.45rem 0.8rem;
      border-radius: 8px;
      font-size: 0.85rem;
      cursor: pointer;
    }
    button.btn:hover { border-color: var(--accent); }
    .domain-pills {
      margin-top: 0.75rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      max-height: 5.2rem;
      overflow-y: auto;
      padding-right: 0.25rem;
    }
    .domain-pill {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      font-size: 0.8rem;
      cursor: pointer;
    }
    .domain-pill.active {
      background: rgba(88, 166, 255, 0.16);
      border-color: var(--accent);
      color: var(--text);
    }
    main {
      padding: 1.5rem 1.25rem 3rem;
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 280px;
      gap: 1.5rem;
      align-items: start;
    }
    .articles { order: 1; }
    .sidebar {
      order: 2;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
      position: sticky;
      top: 1rem;
      max-height: calc(100vh - 2rem);
      overflow-y: auto;
    }
    .sidebar-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.65rem;
    }
    .sidebar h2 {
      margin: 0;
      font-size: 0.96rem;
    }
    .layout.hide-index {
      grid-template-columns: minmax(0, 1fr);
    }
    .layout.hide-index .sidebar {
      display: none;
    }
    @media (max-width: 960px) {
      .layout { grid-template-columns: 1fr; }
      .articles { order: 1; }
      .sidebar {
        order: 2;
        position: static;
        max-height: 360px;
      }
    }
    .letter-group {
      margin-bottom: 0.75rem;
    }
    .letter-title {
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--accent);
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.15rem;
      margin-bottom: 0.35rem;
    }
    .term-chip {
      display: inline-block;
      margin: 0.15rem 0.2rem 0.15rem 0;
      padding: 0.15rem 0.45rem;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.78rem;
      color: var(--text);
      cursor: pointer;
    }
    .term-chip:hover { border-color: var(--accent); }
    .articles {
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem 1.35rem;
      transition: border-color 0.15s ease;
    }
    .card:hover { border-color: rgba(96, 165, 250, 0.55); }
    .kicker {
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 0.3rem;
    }
    .card-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 0.65rem;
    }
    .card-title {
      margin: 0;
      font-family: var(--serif);
      font-size: 1.32rem;
      font-weight: 600;
      line-height: 1.28;
      color: var(--text);
      flex: 1 1 320px;
    }
    .card-excerpt {
      margin: 0.75rem 0 0;
      color: #cbd5e6;
      font-size: 0.95rem;
      display: -webkit-box;
      -webkit-line-clamp: 3;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .card-footer {
      margin-top: 0.85rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
    }
    .card-hypothesis {
      margin: 0.65rem 0 0;
      padding: 0.55rem 0.8rem;
      border-left: 3px solid var(--accent);
      background: rgba(96, 165, 250, 0.07);
      border-radius: 0 8px 8px 0;
      font-size: 0.88rem;
      color: #d6e2f5;
    }
    .output-box {
      margin-top: 0.65rem;
      background: var(--code-bg);
      border: 1px solid rgba(63, 185, 80, 0.35);
      border-radius: 8px;
      padding: 0.6rem 0.8rem;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.8rem;
      line-height: 1.45;
      color: #c9f7d5;
      white-space: pre-wrap;
      overflow-x: auto;
    }
    .detail-section {
      margin-top: 1rem;
      padding-top: 0.85rem;
      border-top: 1px solid var(--border);
    }
    .detail-label {
      font-size: 0.74rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 0.35rem;
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-top: 0.45rem;
    }
    .badge {
      font-size: 0.75rem;
      padding: 0.16rem 0.55rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--muted);
    }
    .badge.verified {
      border-color: rgba(63, 185, 80, 0.5);
      background: rgba(63, 185, 80, 0.14);
      color: var(--green);
    }
    .badge.unique {
      border-color: rgba(210, 153, 34, 0.55);
      background: rgba(210, 153, 34, 0.15);
      color: #f0c36d;
    }
    .badge.real-data {
      border-color: rgba(45, 212, 191, 0.55);
      background: rgba(45, 212, 191, 0.14);
      color: var(--teal);
    }
    .badge.data-first {
      border-color: rgba(167, 139, 250, 0.6);
      background: rgba(167, 139, 250, 0.16);
      color: #c4b5fd;
    }
    .badge.novel-strain {
      border-color: rgba(250, 204, 21, 0.8);
      background: linear-gradient(90deg, rgba(250, 204, 21, 0.22), rgba(45, 212, 191, 0.22));
      color: #fde047;
      font-weight: 700;
    }
    .card-body {
      margin-top: 0.85rem;
      color: #d6e0ef;
      font-size: 0.94rem;
      white-space: pre-wrap;
    }
    details {
      margin-top: 0.85rem;
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.55rem 0.8rem;
    }
    summary {
      cursor: pointer;
      font-size: 0.85rem;
      color: var(--accent);
      font-weight: 600;
    }
    pre {
      margin: 0.6rem 0 0;
      overflow-x: auto;
      font-size: 0.82rem;
      line-height: 1.45;
      color: #cbd5e1;
    }
    .meta-note {
      margin-top: 0.7rem;
      font-size: 0.82rem;
      color: var(--muted);
      border-top: 1px solid var(--border);
      padding-top: 0.55rem;
    }
    .empty {
      text-align: center;
      padding: 2.5rem 1rem;
      color: var(--muted);
      background: var(--surface);
      border: 1px dashed var(--border);
      border-radius: 12px;
    }
    .splash-section {
      margin-bottom: 1.75rem;
    }
    .splash-heading {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin: 0 0 0.85rem;
    }
    .splash-heading h2 {
      margin: 0;
      font-size: 1.15rem;
      color: #f0c36d;
      letter-spacing: -0.01em;
    }
    .splash-heading span {
      font-size: 0.82rem;
      color: var(--muted);
    }
    .splash-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 1rem;
    }
    @media (max-width: 900px) {
      .splash-grid { grid-template-columns: 1fr; }
    }
    .splash-lead {
      background: linear-gradient(135deg, #162134 0%, #101725 100%);
      border: 1px solid rgba(96, 165, 250, 0.45);
      border-left: 4px solid var(--gold);
      border-radius: 12px;
      padding: 1.35rem 1.5rem;
      margin-bottom: 1rem;
      cursor: pointer;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .splash-lead:hover {
      border-color: var(--accent);
      transform: translateY(-1px);
    }
    .splash-lead h3 {
      margin: 0.25rem 0 0.5rem;
      font-family: var(--serif);
      font-size: 1.65rem;
      line-height: 1.22;
      color: var(--text);
    }
    .splash-lead .splash-excerpt {
      font-size: 0.98rem;
      -webkit-line-clamp: 3;
      margin-bottom: 0.75rem;
    }
    .splash-card {
      background: linear-gradient(160deg, #151e2f 0%, var(--surface) 100%);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.1rem;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.65rem;
      cursor: pointer;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .splash-card:hover {
      border-color: var(--accent);
      transform: translateY(-1px);
    }
    .card-title { cursor: pointer; }
    .card-title:hover { color: var(--accent); }
    .modal-box.article-modal { max-width: 860px; }
    .splash-card h3 {
      margin: 0;
      font-family: var(--serif);
      font-size: 1.12rem;
      line-height: 1.28;
      font-size: 1.02rem;
      color: var(--text);
    }
    .splash-excerpt {
      margin: 0;
      font-size: 0.88rem;
      color: #c9d5e8;
      display: -webkit-box;
      -webkit-line-clamp: 4;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .splash-link {
      align-self: flex-start;
      font-size: 0.82rem;
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
    }
    .splash-link:hover { text-decoration: underline; }
    .claim-btn {
      background: rgba(210, 153, 34, 0.14);
      border: 1px solid rgba(210, 153, 34, 0.5);
      color: #fde047;
      border-radius: 7px;
      padding: 0.35rem 0.7rem;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    .claim-btn:hover { background: rgba(210, 153, 34, 0.25); }
    .modal-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(5, 8, 15, 0.78);
      z-index: 1000;
      align-items: center;
      justify-content: center;
      padding: 1rem;
    }
    .modal-backdrop.open { display: flex; }
    .modal-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      max-width: 680px;
      width: 100%;
      max-height: 90vh;
      overflow-y: auto;
      padding: 1.25rem;
    }
    .modal-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      margin-bottom: 0.75rem;
    }
    .modal-head h3 { margin: 0; font-size: 1.05rem; }
    .modal-meta {
      font-size: 0.86rem;
      color: var(--muted);
      margin-bottom: 0.75rem;
      line-height: 1.5;
    }
    .modal-meta a { color: var(--accent); }
    .modal-textarea {
      width: 100%;
      min-height: 220px;
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      padding: 0.75rem;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.82rem;
      line-height: 1.45;
      resize: vertical;
    }
    .modal-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      margin-top: 0.85rem;
      align-items: center;
    }
    .btn-primary {
      background: var(--accent);
      color: #08101c;
      border: none;
      border-radius: 8px;
      padding: 0.5rem 0.9rem;
      font-weight: 700;
      font-size: 0.88rem;
      text-decoration: none;
      cursor: pointer;
    }
    .model-banner {
      background: linear-gradient(135deg, #131c2e 0%, #0e1522 100%);
      border: 1px solid rgba(96, 165, 250, 0.35);
      border-radius: 12px;
      padding: 1.15rem 1.3rem;
      margin-bottom: 1.4rem;
    }
    .model-banner-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
    }
    .model-banner h2 {
      margin: 0 0 0.25rem;
      font-family: var(--serif);
      font-size: 1.24rem;
      color: var(--text);
    }
    .model-specs {
      font-size: 0.86rem;
      color: #c5d2e6;
      line-height: 1.55;
      max-width: 820px;
    }
    .model-specs strong { color: var(--text); }
    .model-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      align-items: center;
    }
    .cap-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
      gap: 0.65rem;
      margin-top: 0.95rem;
      padding-top: 0.9rem;
      border-top: 1px solid var(--border);
    }
    .cap-card {
      background: rgba(11, 16, 25, 0.65);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.68rem 0.8rem;
      font-size: 0.82rem;
      color: #c8d5e8;
      line-height: 1.48;
    }
    .cap-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.45rem;
      margin-bottom: 0.28rem;
    }
    .cap-title {
      font-weight: 700;
      color: var(--text);
      font-size: 0.84rem;
    }
    .cap-score {
      font-weight: 700;
      font-size: 0.78rem;
      padding: 0.1rem 0.45rem;
      border-radius: 999px;
      background: rgba(63, 185, 80, 0.15);
      border: 1px solid rgba(63, 185, 80, 0.45);
      color: #4ade80;
      white-space: nowrap;
    }
    .cap-note {
      margin-top: 0.75rem;
      padding: 0.55rem 0.8rem;
      border-radius: 8px;
      background: rgba(234, 179, 8, 0.08);
      border: 1px solid rgba(234, 179, 8, 0.3);
      font-size: 0.81rem;
      color: #dbe6f5;
      line-height: 1.5;
    }
    @keyframes aiPulse {
      0% { box-shadow: 0 0 0 0 rgba(74, 222, 128, 0.7); }
      70% { box-shadow: 0 0 0 8px rgba(74, 222, 128, 0); }
      100% { box-shadow: 0 0 0 0 rgba(74, 222, 128, 0); }
    }
    .live-ai-strip {
      border-radius: 12px;
      padding: 0.9rem 1.15rem;
      margin-bottom: 1.15rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.85rem;
    }
    .live-ai-strip.active {
      background: linear-gradient(135deg, rgba(16, 46, 36, 0.85) 0%, rgba(13, 25, 42, 0.95) 100%);
      border: 1px solid rgba(74, 222, 128, 0.55);
    }
    .live-ai-strip.idle {
      background: var(--surface);
      border: 1px solid var(--border);
    }
    .pulse-dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #4ade80;
      margin-right: 0.45rem;
      animation: aiPulse 1.8s infinite;
    }
    .think-box {
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(167, 139, 250, 0.38);
      border-radius: 8px;
      padding: 0.6rem 0.8rem;
      margin-top: 0.65rem;
    }
    .think-box summary {
      color: #c4b5fd;
    }

    /* Front-page newest highlights showcase */
    .showcase-section {
      margin: 1.25rem auto 0.35rem;
    }
    .showcase-header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.75rem;
      flex-wrap: wrap;
      margin-bottom: 0.75rem;
    }
    .showcase-header h2 {
      font-size: 1.02rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--teal);
    }
    .showcase-sub {
      font-size: 0.8rem;
      color: var(--muted);
    }
    .showcase-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 0.85rem;
    }
    @media (max-width: 960px) {
      .showcase-grid {
        grid-template-columns: 1fr;
      }
    }
    .showcase-card {
      background: linear-gradient(155deg, rgba(24,33,49,0.94), rgba(14,20,31,0.98));
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.05rem;
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
      justify-content: space-between;
    }
    .showcase-card.card-tb { border-color: rgba(251,191,36,0.4); }
    .showcase-card.card-cr { border-color: rgba(74,222,128,0.38); }
    .showcase-card.card-eq { border-color: rgba(96,165,250,0.4); }
    .showcase-kicker {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.4rem;
      font-size: 0.72rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    .showcase-list {
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
    }
    .mini-item {
      display: block;
      text-decoration: none;
      color: inherit;
      background: rgba(10,14,22,0.58);
      border: 1px solid rgba(37,49,70,0.85);
      border-radius: 8px;
      padding: 0.52rem 0.65rem;
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .mini-item:hover {
      border-color: var(--accent);
      background: rgba(24,33,49,0.78);
    }
    .mini-item-title {
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--text);
      line-height: 1.3;
      margin-bottom: 0.25rem;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }
    .mini-item-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      font-size: 0.72rem;
      color: var(--muted);
      align-items: center;
    }
    .eq-formula {
      font-family: var(--mono);
      font-size: 0.78rem;
      color: #dbeafe;
      background: rgba(96,165,250,0.08);
      border: 1px solid rgba(96,165,250,0.22);
      border-radius: 6px;
      padding: 0.32rem 0.5rem;
      overflow-x: auto;
      white-space: nowrap;
    }
    .strat-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      padding: 0.42rem 0.58rem;
      background: rgba(10,14,22,0.58);
      border: 1px solid rgba(37,49,70,0.85);
      border-radius: 8px;
      font-size: 0.79rem;
    }
    .stage-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 0.32rem;
    }
    .stage-chip {
      font-size: 0.69rem;
      padding: 0.15rem 0.44rem;
      border-radius: 999px;
      border: 1px solid rgba(74,222,128,0.38);
      background: rgba(74,222,128,0.09);
      color: #bbf7d0;
      font-weight: 600;
    }
    .badge.fresh-new {
      border-color: rgba(45,212,191,0.72);
      color: #99f6e4;
      background: rgba(45,212,191,0.16);
      font-weight: 700;
    }
    .splash-output-preview {
      font-family: var(--mono);
      font-size: 0.76rem;
      color: #a7f3d0;
      background: rgba(10,14,22,0.68);
      border: 1px solid rgba(63,185,80,0.35);
      border-radius: 7px;
      padding: 0.42rem 0.6rem;
      margin: 0.45rem 0 0.7rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .subtopic-select {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 999px;
      padding: 0.25rem 0.7rem;
      font-size: 0.8rem;
      max-width: 260px;
    }
    .portal-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 0.8rem;
    }
    .portal-card {
      background: linear-gradient(155deg, rgba(20, 29, 44, 0.94), rgba(11, 16, 26, 0.98));
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.92rem 1rem;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.55rem;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .portal-card:hover {
      border-color: rgba(96, 165, 250, 0.65);
      transform: translateY(-1px);
    }
    .portal-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.45rem;
    }
    .portal-title {
      font-weight: 700;
      font-size: 0.95rem;
      color: var(--text);
    }
    .portal-desc {
      font-size: 0.79rem;
      color: var(--muted);
      line-height: 1.42;
      margin: 0;
    }
    .portal-counts {
      display: flex;
      flex-wrap: wrap;
      gap: 0.32rem;
    }
    .portal-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      padding-top: 0.25rem;
      border-top: 1px solid rgba(37, 49, 70, 0.75);
    }
    .portal-btn {
      font-size: 0.75rem;
      font-weight: 600;
      padding: 0.26rem 0.58rem;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      text-decoration: none;
      cursor: pointer;
    }
    .portal-btn:hover { border-color: var(--accent); }
    .portal-btn.tb { border-color: rgba(251,191,36,0.45); color: #fde68a; background: rgba(251,191,36,0.08); }
    .portal-btn.cr { border-color: rgba(74,222,128,0.45); color: #bbf7d0; background: rgba(74,222,128,0.08); }
    .sb-stats-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0.75rem;
    }
    @media (max-width: 1080px) { .sb-stats-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 620px) { .sb-stats-grid { grid-template-columns: 1fr; } }
    .sb-stat-card {
      background: linear-gradient(155deg, rgba(19, 30, 49, 0.96), rgba(10, 16, 28, 0.98));
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.9rem 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.42rem;
    }
    .sb-stat-card.mk6 { border-color: rgba(56, 189, 248, 0.48); }
    .sb-stat-card.alltime { border-color: rgba(74, 222, 128, 0.42); }
    .sb-stat-card.lawrence { border-color: rgba(251, 191, 36, 0.42); }
    .sb-stat-card.mathwhiz { border-color: rgba(192, 132, 252, 0.42); }
    .sb-stat-kicker {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.4rem;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .sb-stat-big {
      font-size: 1.55rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text);
      line-height: 1.15;
    }
    .sb-stat-sub {
      font-size: 0.79rem;
      color: var(--muted);
      line-height: 1.4;
    }
    .sb-progress-track {
      height: 7px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.16);
      overflow: hidden;
      margin: 0.15rem 0;
    }
    .sb-progress-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #38bdf8, #4ade80);
    }
    .sb-gen-strip {
      margin-top: 0.7rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      align-items: center;
    }
    .sb-gen-pill {
      font-size: 0.75rem;
      padding: 0.25rem 0.62rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.85);
      color: var(--muted);
    }
    .sb-gen-pill strong { color: var(--text); }
    .sb-gen-pill.active { border-color: rgba(56, 189, 248, 0.55); background: rgba(56, 189, 248, 0.12); color: #bae6fd; }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="masthead-bar">
        <span>SideQuestAI · Autonomous AI Science Lab</span>
        <span>AI &lt;think&gt; Reasoning + Python Sandbox Verification</span>
      </div>
      <nav class="site-nav" style="display:flex;gap:0.55rem;flex-wrap:wrap;margin-bottom:0.85rem;align-items:center;">
        <a class="btn" href="./index.html" style="text-decoration:none;border-color:var(--accent);background:rgba(96,165,250,0.14);color:#bfdbfe;font-weight:700;">🔬 Science Dispatches</a>
        <span style="display:inline-flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">
          <a class="btn" href="./textbook.html" style="text-decoration:none;border-color:rgba(251,191,36,0.55);background:rgba(251,191,36,0.12);color:#fde68a;font-weight:700;">📘 Universe Textbook ★</a>
          <a class="btn" href="./classroom.html" style="text-decoration:none;border-color:rgba(74,222,128,0.55);background:rgba(74,222,128,0.12);color:#bbf7d0;font-weight:700;">🎓 Lawrence Classroom</a>
        </span>
        <a class="btn" href="./stats.json" target="_blank" rel="noopener" style="text-decoration:none;border-color:rgba(56,189,248,0.45);color:#bae6fd;">📊 stats.json ↗</a>
        <a class="btn" href="./papers_tried.json" target="_blank" rel="noopener" style="text-decoration:none;">papers_tried.json ↗</a>
        <a class="btn" href="https://github.com/lamontgreen87-maker/SideQuestAI" target="_blank" rel="noopener" style="text-decoration:none;">GitHub ↗</a>
        <a class="btn" href="mailto:lamontgreen87@gmail.com?subject=SideQuestAI%20Science%20Inquiry" style="text-decoration:none;">Email Lamont</a>
      </nav>
      <div class="header-top">
        <div>
          <h1>SideQuestAI Science</h1>
          <p class="subtitle">Autonomous AI hypotheses, explicit <code>&lt;think&gt;</code> derivations &amp; executable Python verifications</p>
        </div>
        <div class="stats-bar" id="statsBar"></div>
      </div>
      <div class="controls">
        <input id="searchInput" type="search" placeholder="Search AI dispatches, equations, <think> traces, or arXiv IDs..." />
        <label class="chk"><input id="verifiedOnly" type="checkbox" /> Verified</label>
        <label class="chk"><input id="uniqueOnly" type="checkbox" /> ★ Empirical Lead</label>
        <label class="chk"><input id="realDataOnly" type="checkbox" /> Real Data (GWTC/EHT)</label>
        <label class="chk"><input id="dataFirstOnly" type="checkbox" /> Data-First Catalog</label>
        <button class="btn" id="clearBtn" type="button">Clear</button>
        <button class="btn" id="toggleIndexBtn" type="button">Hide Index</button>
      </div>
      <div class="domain-pills" id="domainPills" style="max-height:none;align-items:center;"></div>
    </div>
  </header>

  <main>
    <section id="scienceStatsBox" class="showcase-section container"></section>
    <section id="highlightsBox" class="showcase-section container"></section>
    <section id="subjectPortalBox" class="showcase-section container"></section>
    <section id="splashBox" class="splash-section container"></section>
    <div class="container layout" id="mainLayout">
      <section class="articles" id="articlesBox"></section>
      <aside class="sidebar">
        <div class="sidebar-head">
          <h2>A–Z Dictionary Index</h2>
          <button class="btn" type="button" onclick="toggleIndex(false)" style="padding:0.2rem 0.5rem;font-size:0.75rem;">Hide</button>
        </div>
        <div id="indexBox"></div>
      </aside>
    </div>
  </main>

  <div class="modal-backdrop" id="articleModal" onclick="if(event.target===this)closeArticleModal()">
    <div class="modal-box article-modal">
      <div class="modal-head">
        <h3 id="articleModalTitle">Article</h3>
        <button class="btn" type="button" onclick="closeArticleModal()">Close</button>
      </div>
      <div class="badges" id="articleModalBadges" style="margin-bottom:0.75rem;"></div>
      <div id="articleModalContent"></div>
      <div class="modal-actions" id="articleModalActions"></div>
    </div>
  </div>

  <div class="modal-backdrop" id="outreachModal" onclick="if(event.target===this)closeOutreachModal()">
    <div class="modal-box">
      <div class="modal-head">
        <h3>Email Paper Author &amp; Claim Verified Title</h3>
        <button class="btn" type="button" onclick="closeOutreachModal()">Close</button>
      </div>
      <div class="modal-meta" id="outreachMeta"></div>
      <textarea class="modal-textarea" id="outreachBody" readonly></textarea>
      <div class="modal-actions">
        <a class="btn-primary" id="outreachMailto" href="#">Open in Email App</a>
        <button class="btn" id="outreachCopyBtn" type="button" onclick="copyOutreachText()">Copy Email Text</button>
      </div>
    </div>
  </div>

  <div class="modal-backdrop" id="claimModal" onclick="if(event.target===this)closeClaimModal()">
    <div class="modal-box">
      <div class="modal-head">
        <h3>Claim Your Verified Title</h3>
        <button class="btn" type="button" onclick="closeClaimModal()">Close</button>
      </div>
      <div class="modal-meta" id="claimMeta"></div>
      <label style="display:block;font-size:0.85rem;color:var(--muted);margin-bottom:0.35rem;">Your Name / Affiliation (for attribution badge)</label>
      <input id="claimAuthorInput" type="text" placeholder="e.g. Dr. Jane Doe (MIT)" style="width:100%;background:var(--code-bg);border:1px solid var(--border);color:var(--text);border-radius:8px;padding:0.55rem 0.75rem;margin-bottom:0.85rem;" />
      <div class="modal-actions">
        <button class="btn-primary" type="button" onclick="submitAuthorClaim()">Confirm Claim &amp; Verify Receipt</button>
      </div>
    </div>
  </div>

  <script>
    const EMBEDDED_DATA = __EMBEDDED_DATA__;

    const state = {
      data: null,
      subjectHub: "all",
      domain: "all",
      visibleCount: 40,
    };

    function escapeHtml(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function isRealData(article) {
      const hay = [
        article.title,
        article.insight,
        article.hypothesis,
        article.mini_experiment,
        article.experiment_code,
        article.experiment_output,
        article.scout_angle,
        article.source_title,
      ].join(" ").toLowerCase();
      return (
        hay.includes("gwtc") ||
        hay.includes("eht") ||
        hay.includes("gwtc_catalog.json") ||
        hay.includes("ligo/virgo/kagra")
      );
    }

    function isUnique(article) {
      return Boolean(article.is_unique) || Number(article.uniqueness_score || 0) >= 0.7;
    }

    function isVerified(article) {
      return Boolean(article.verified);
    }

    function isDataFirst(article) {
      if (Boolean(article.data_first)) return true;
      return !article.source_url && /h5py|gwosc_strain|\.hdf5/i.test(String(article.experiment_code || ""));
    }

    function isNovelStrainLead(article) {
      return isDataFirst(article) && isUnique(article);
    }

    function renderStats() {
      const idx = state.data.index || {};
      const counts = (state.data.highlights && state.data.highlights.counts) || {};
      const articleCount = (state.data.articles || []).length;
      const gen = (state.data.generated_at || "").slice(0, 19).replace("T", " ");
      const tbLessons = counts.textbook_lessons ?? 0;
      const tbUnique = counts.unique_lessons ?? 0;
      const rosettaEq = counts.rosetta_equations ?? 0;
      document.getElementById("statsBar").innerHTML = [
        `<span class="stat-pill"><strong>${articleCount}</strong> Verified Dispatches</span>`,
        tbLessons ? `<span class="stat-pill" style="border-color:rgba(251,191,36,0.45);"><strong>${tbLessons}</strong> Textbook Chapters · <span style="color:#fde68a;">${tbUnique} ★ Unique</span></span>` : "",
        rosettaEq ? `<span class="stat-pill" style="border-color:rgba(96,165,250,0.45);"><strong>${rosettaEq}</strong> Rosetta Equations</span>` : "",
        `<span class="stat-pill"><strong>${idx.total_terms ?? 0}</strong> Dictionary Terms</span>`,
        gen ? `<span class="stat-pill">Updated <strong>${escapeHtml(gen)} UTC</strong></span>` : "",
      ].filter(Boolean).join("");
    }

    function renderDomains() {
      const articles = state.data.articles || [];
      const hubs = (state.data.subject_hubs || (state.data.highlights && state.data.highlights.subject_hubs) || []);
      const hubCounts = {};
      const subCounts = {};
      for (const a of articles) {
        const hid = a.subject_hub || "physics_foundations";
        hubCounts[hid] = (hubCounts[hid] || 0) + 1;
        if (state.subjectHub === "all" || hid === state.subjectHub) {
          const d = a.domain || "general";
          subCounts[d] = (subCounts[d] || 0) + 1;
        }
      }
      const box = document.getElementById("domainPills");
      const pills = [
        `<button class="domain-pill ${state.subjectHub === "all" ? "active" : ""}" data-hub="all">All Subjects (${articles.length})</button>`,
        ...hubs
          .filter((h) => (hubCounts[h.id] || 0) > 0)
          .map((h) => {
            const active = state.subjectHub === h.id ? "active" : "";
            return `<button class="domain-pill ${active}" data-hub="${escapeHtml(h.id)}" title="${escapeHtml(h.description || h.label)}">${escapeHtml(h.icon || "")} ${escapeHtml(h.short || h.label)} (${hubCounts[h.id] || 0})</button>`;
          }),
      ];
      const subKeys = Object.keys(subCounts).sort((a, b) => (subCounts[b] - subCounts[a]) || a.localeCompare(b));
      const subSelectHtml = subKeys.length > 1
        ? `<select id="subtopicSelect" class="subtopic-select" title="Filter by exact ScienceBot domain tag">
            <option value="all">All sub-topics (${subKeys.length})</option>
            ${subKeys.slice(0, 80).map((d) => `<option value="${escapeHtml(d)}" ${state.domain === d ? "selected" : ""}>${escapeHtml(d)} (${subCounts[d]})</option>`).join("")}
          </select>`
        : "";
      box.innerHTML = pills.join("") + subSelectHtml;

      box.querySelectorAll(".domain-pill[data-hub]").forEach((btn) => {
        btn.onclick = () => {
          state.subjectHub = btn.dataset.hub || "all";
          state.domain = "all";
          state.visibleCount = 40;
          if (state.subjectHub !== "all") {
            history.replaceState(null, "", `#hub-${encodeURIComponent(state.subjectHub)}`);
          } else if (window.location.hash.startsWith("#hub-")) {
            history.replaceState(null, "", window.location.pathname + window.location.search);
          }
          renderDomains();
          renderFrontPage();
          renderArticles();
        };
      });
      const subSel = document.getElementById("subtopicSelect");
      if (subSel) {
        subSel.onchange = () => {
          state.domain = subSel.value || "all";
          state.visibleCount = 40;
          renderFrontPage();
          renderArticles();
        };
      }
    }

    function renderIndex() {
      const byLetter = (state.data.index && state.data.index.by_letter) || {};
      const letters = Object.keys(byLetter).sort();
      const box = document.getElementById("indexBox");
      if (!letters.length) {
        box.innerHTML = `<div class="subtitle">No indexed terms yet.</div>`;
        return;
      }
      box.innerHTML = letters
        .map((letter) => {
          const terms = (byLetter[letter] || []).slice(0, 20);
          const chips = terms
            .map((item) => {
              const term = typeof item === "string" ? item : (item.term || item.name || "");
              const count = typeof item === "object" && item.count ? ` (${item.count})` : "";
              return `<span class="term-chip" data-term="${escapeHtml(term)}">${escapeHtml(term)}${escapeHtml(count)}</span>`;
            })
            .join("");
          return `<div class="letter-group"><div class="letter-title">${escapeHtml(letter)}</div>${chips}</div>`;
        })
        .join("");

      box.querySelectorAll(".term-chip").forEach((chip) => {
        chip.onclick = () => {
          document.getElementById("searchInput").value = chip.dataset.term;
          state.visibleCount = 40;
          renderFrontPage();
          renderArticles();
        };
      });
    }

    function renderArticles() {
      const q = document.getElementById("searchInput").value.trim().toLowerCase();
      const verifiedOnly = document.getElementById("verifiedOnly").checked;
      const uniqueOnly = document.getElementById("uniqueOnly").checked;
      const realDataOnly = document.getElementById("realDataOnly").checked;
      const dataFirstOnly = document.getElementById("dataFirstOnly").checked;

      const filtered = (state.data.articles || []).filter((a) => {
        if (state.subjectHub !== "all" && (a.subject_hub || "physics_foundations") !== state.subjectHub) return false;
        if (state.domain !== "all" && (a.domain || "general") !== state.domain) return false;
        if (verifiedOnly && !isVerified(a)) return false;
        if (uniqueOnly && !isUnique(a)) return false;
        if (realDataOnly && !isRealData(a)) return false;
        if (dataFirstOnly && !isDataFirst(a)) return false;
        if (q) {
          const hay = [
            a.title,
            a.domain,
            a.insight,
            a.hypothesis,
            a.mini_experiment,
            a.critic_takeaway,
            a.open_question,
            a.source_title,
            a.wiki_title,
            a.scout_angle,
          ].join(" ").toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      const box = document.getElementById("articlesBox");
      if (!filtered.length) {
        box.innerHTML = `<div class="empty">No articles match the current filters.</div>`;
        return;
      }

      const normProofUrl = (u) => {
        const s = String(u || "").trim().toLowerCase();
        const m = s.match(/(\d{4}\.\d{4,5})/);
        return m ? `arxiv:${m[1]}` : s.replace(/v\d+$/, "");
      };
      const getPerspectives = (a) => {
        const all = (state.data && state.data.articles) || [];
        const key = normProofUrl(a.source_url);
        let group = [];
        if (key) {
          group = all.filter((x) => normProofUrl(x.source_url) === key);
        } else {
          const t = String(a.title || "").trim().toLowerCase();
          if (t) group = all.filter((x) => String(x.title || "").trim().toLowerCase() === t);
        }
        if (group.length <= 1) return { index: 1, total: 1, others: [] };
        const sorted = [...group].sort((x, y) => String(x.created_at || "").localeCompare(String(y.created_at || "")));
        const idx = Math.max(0, sorted.findIndex((x) => String(x.id || "") === String(a.id || ""))) + 1;
        const others = sorted.filter((x) => String(x.id || "") !== String(a.id || ""));
        return { index: idx, total: sorted.length, others };
      };

      const visible = filtered.slice(0, state.visibleCount);
      box.innerHTML = visible
        .map((a) => {
          const persp = getPerspectives(a);
          const badges = [
            isRecentDispatch(a) ? `<span class="badge fresh-new">✦ NEW</span>` : "",
            a.domain ? `<span class="badge">${escapeHtml(a.domain)}</span>` : "",
            isVerified(a) ? `<span class="badge verified">✓ Verified</span>` : "",
            persp.total > 1 ? `<span class="badge" style="border-color:rgba(210,168,255,0.55);color:#d2a8ff;">🔍 Perspective #${persp.index} of ${persp.total}</span>` : "",
            isNovelStrainLead(a)
              ? `<span class="badge novel-strain">★ Novel Strain Lead</span>`
              : (isUnique(a) ? `<span class="badge unique">★ Empirical Lead</span>` : ""),
            isDataFirst(a) ? `<span class="badge data-first">Data-First (.hdf5)</span>` : "",
            isRealData(a) ? `<span class="badge real-data">Real Data (GWTC/EHT)</span>` : "",
            a.novelty_score != null ? `<span class="badge">${escapeHtml(String(a.novelty_score))}% score</span>` : "",
            a.think_trace ? `<span class="badge" style="border-color:rgba(167,139,250,0.55);color:#c4b5fd;">🧠 AI &lt;think&gt;</span>` : "",
            a.contributor_bot ? `<span class="badge" style="border-color:rgba(250,204,21,0.45);color:#fde047;">🏅 ${escapeHtml(a.contributor_bot)}</span>` : "",
            a.sciencebot_version ? `<span class="badge" style="border-color:rgba(88,166,255,0.45);color:#79c0ff;">🤖 ${escapeHtml(a.sciencebot_version)}</span>` : "",
            a.contributor_email ? `<span class="badge" style="border-color:rgba(163,113,247,0.45);color:#d2a8ff;">✉ ${escapeHtml(a.contributor_email)}</span>` : "",
            a.created_at ? `<span class="badge">${escapeHtml(String(a.created_at).slice(0, 10))}</span>` : "",
          ].join("");
          const thinkBlock = a.think_trace
            ? `<details class="think-box"><summary>🧠 AI &lt;think&gt; Reasoning Trace (How ScienceBot Framed &amp; Derived This)</summary><pre><code>${escapeHtml(a.think_trace)}</code></pre></details>`
            : "";
          const codeBlock = a.experiment_code
            ? `<details><summary>🐍 AI-Generated Python Verification Script${a.experiment_passed ? " · PASSED" : ""}</summary><pre><code>${escapeHtml(a.experiment_code)}</code></pre></details>`
            : "";
          const sourceLink = a.source_url
            ? `<div><strong>Source:</strong> <a href="${escapeHtml(a.source_url)}" target="_blank" rel="noopener" style="color:var(--accent)">${escapeHtml(a.source_title || a.source_url)}</a></div>`
            : "";
          const claimBtn = (isVerified(a) && a.source_url)
            ? (a.claimed_by
                ? `<a class="claim-btn" href="${escapeHtml(a.claim_url || "#")}" target="_blank" rel="noopener" style="border-color:rgba(63,185,80,0.6);color:#4ade80;text-decoration:none;">✓ Claimed by ${escapeHtml(a.claimed_by)}</a>`
                : `<button class="claim-btn" type="button" onclick="openOutreachModal('${escapeHtml(a.id || "")}')">Email Author &amp; Claim Title</button>`)
            : "";
          const insightTxt = a.insight || "";
          const hypTxt = a.hypothesis ? `<div class="card-hypothesis"><strong>Hypothesis:</strong> ${escapeHtml(a.hypothesis)}</div>` : "";
          const outLines = (a.experiment_output || "").trim().split("\n").slice(0, 6).join("\n");
          const outPreview = outLines
            ? `<div class="output-box"><div style="font-family:var(--sans);font-size:0.72rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--green);margin-bottom:0.25rem;">Measured Output${a.experiment_passed ? " · PASS" : ""}</div>${escapeHtml(outLines)}</div>`
            : "";
          const criticSnippet = a.critic_takeaway
            ? `<div class="meta-note"><strong>Referee Audit:</strong> ${escapeHtml(a.critic_takeaway.slice(0, 260))}${a.critic_takeaway.length > 260 ? "…" : ""}</div>`
            : "";
          const kicker = escapeHtml(a.subject_hub_label ? `${a.subject_hub_icon || ""} ${a.subject_hub_label} · ${a.domain || "Verified"}` : (a.domain || "Physics & Astrophysics"));
          return `
            <article class="card" id="article-${escapeHtml(a.id || "")}">
              <div class="kicker">${kicker}</div>
              <div class="card-header">
                <h3 class="card-title" onclick="openArticleModal('${escapeHtml(a.id || "")}')">${escapeHtml(a.title || "Untitled Article")}</h3>
                ${claimBtn}
              </div>
              <div class="badges">${badges}</div>
              ${insightTxt ? `<div class="card-body" style="margin-top:0.75rem;">${escapeHtml(insightTxt)}</div>` : ""}
              ${hypTxt}
              ${outPreview}
              ${thinkBlock}
              ${codeBlock}
              ${criticSnippet}
              <div class="card-footer">
                <a class="splash-link" href="#article-${escapeHtml(a.id || "")}" onclick="event.preventDefault();openArticleModal('${escapeHtml(a.id || "")}')">Read full dispatch &amp; verification code →</a>
                ${persp.others.length ? `<a href="#article-${escapeHtml(persp.others[0].id || "")}" onclick="event.preventDefault();openArticleModal('${escapeHtml(persp.others[0].id || "")}')" style="font-size:0.8rem;color:#d2a8ff;text-decoration:none;">Other perspective (${persp.others.length}) →</a>` : ""}
                ${a.source_url ? `<a href="${escapeHtml(a.source_url)}" target="_blank" rel="noopener" style="font-size:0.8rem;color:var(--muted);text-decoration:none;">arXiv Paper ↗</a>` : ""}
              </div>
            </article>
          `;
        })
        .join("") + (filtered.length > visible.length
          ? `<div style="text-align:center;margin-top:0.5rem;"><button class="btn-primary" type="button" onclick="state.visibleCount+=40;renderArticles();">Load More Articles (Showing ${visible.length} of ${filtered.length})</button></div>`
          : "");

      if (typeof renderMathInElement === "function") {
        renderMathInElement(box, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\[", right: "\\]", display: true },
            { left: "$", right: "$", display: false },
            { left: "\\(", right: "\\)", display: false },
          ],
          throwOnError: false,
        });
      }
    }

    function articleAgeHours(a) {
      const raw = a && a.created_at;
      if (!raw) return 99999;
      const ts = Date.parse(String(raw));
      if (!Number.isFinite(ts)) return 99999;
      return Math.max(0, (Date.now() - ts) / 3600000);
    }

    function isRecentDispatch(a, maxHours = 48) {
      return articleAgeHours(a) <= maxHours;
    }

    function hasActiveFilters() {
      const q = document.getElementById("searchInput").value.trim();
      return Boolean(
        q ||
        state.subjectHub !== "all" ||
        state.domain !== "all" ||
        document.getElementById("verifiedOnly").checked ||
        document.getElementById("uniqueOnly").checked ||
        document.getElementById("realDataOnly").checked ||
        document.getElementById("dataFirstOnly").checked
      );
    }

    function firstMeasuredLine(a) {
      const lines = String((a && a.experiment_output) || "")
        .split("\n")
        .map((ln) => ln.trim())
        .filter((ln) => ln && !ln.startsWith("==="));
      return lines.length ? lines[0] : "";
    }

    function applyMathRender(el) {
      if (!el || typeof renderMathInElement !== "function") return;
      renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }

    function renderHighlights() {
      const box = document.getElementById("highlightsBox");
      if (!box) return;
      if (hasActiveFilters()) {
        box.style.display = "none";
        return;
      }

      const hi = state.data.highlights || {};
      const lessons = Array.isArray(hi.newest_lessons) ? hi.newest_lessons : [];
      const equations = Array.isArray(hi.newest_equations) ? hi.newest_equations : [];
      const strategies = Array.isArray(hi.teaching_strategies) ? hi.teaching_strategies : [];
      const counts = hi.counts || {};

      if (!lessons.length && !equations.length && !strategies.length) {
        box.style.display = "none";
        return;
      }
      box.style.display = "";

      const levelLabels = {
        intro: "Stage 1–2 · Intro",
        highschool: "Stage 3 · High School",
        undergrad: "Stage 4 · Undergrad",
        phd: "Stage 5 · PhD Frontier",
      };

      const lessonItems = lessons.map((l) => {
        const badgeUnique = l.is_lawrence_unique
          ? `<span class="badge unique" style="font-size:0.66rem;padding:0.1rem 0.42rem;">★ Unique</span>`
          : "";
        const badgeGate3 = l.gate3_score != null
          ? `<span class="badge verified" style="font-size:0.66rem;padding:0.1rem 0.42rem;">Gate-3 ${escapeHtml(String(l.gate3_score))}%</span>`
          : "";
        const lvlTxt = levelLabels[l.level] || escapeHtml(l.level || "Lesson");
        const dateTxt = l.updated_at ? escapeHtml(String(l.updated_at).slice(0, 10)) : "";
        return `
          <a class="mini-item" href="./textbook.html#lesson-${escapeHtml(l.id || "")}">
            <div class="mini-item-title">${escapeHtml(l.title || "Untitled Chapter")}</div>
            <div class="mini-item-meta">
              ${badgeUnique}${badgeGate3}
              <span>${escapeHtml(lvlTxt)}</span>
              ${l.critic_score ? `<span>Critic ${escapeHtml(String(l.critic_score))}</span>` : ""}
              ${dateTxt ? `<span>${dateTxt}</span>` : ""}
            </div>
          </a>
        `;
      }).join("");

      const eqItems = equations.map((eq) => {
        const eqText = `${eq.lhs || ""} = ${eq.rhs || ""}`;
        const statusColor = eq.status === "CANON_AXIOM" || eq.status === "LEAN4_PROVED"
          ? "#fde68a"
          : "#93c5fd";
        return `
          <div class="mini-item">
            <div class="mini-item-title">${escapeHtml(eq.name || "Symbolic Identity")}</div>
            <div class="eq-formula">${escapeHtml(eqText)}</div>
            <div class="mini-item-meta" style="margin-top:0.32rem;">
              <span class="badge" style="font-size:0.66rem;padding:0.1rem 0.42rem;color:${statusColor};border-color:rgba(96,165,250,0.45);">${escapeHtml(eq.status || "VERIFIED")}</span>
              ${eq.domain ? `<span>${escapeHtml(eq.domain)}</span>` : ""}
            </div>
          </div>
        `;
      }).join("");

      const stratItems = strategies.slice(0, 3).map((s) => {
        const pct = Math.round(Number(s.effectiveness_score || 0) * 100);
        return `
          <div class="strat-row">
            <span style="color:var(--text);font-weight:600;line-height:1.25;">${escapeHtml(s.title || "")}</span>
            <span class="badge verified" style="font-size:0.66rem;padding:0.1rem 0.42rem;white-space:nowrap;">${pct}% eff.</span>
          </div>
        `;
      }).join("");

      const stagesMarkup = `
        <div class="stage-pills">
          <span class="stage-chip">1 · Intuition</span>
          <span class="stage-chip">2 · High School</span>
          <span class="stage-chip">3 · Algebra</span>
          <span class="stage-chip">4 · Undergrad</span>
          <span class="stage-chip">5 · PhD + Lean 4</span>
        </div>
      `;

      box.innerHTML = `
        <div class="showcase-header">
          <h2>✦ Newest Across SideQuestAI</h2>
          <span class="showcase-sub">Latest published Universe Textbook chapters, verified Rosetta equations &amp; adaptive Lawrence pedagogy</span>
        </div>
        <div class="showcase-grid">
          <div class="showcase-card card-tb">
            <div>
              <div class="showcase-kicker" style="color:#fde68a;margin-bottom:0.55rem;">
                <span>📘 Living Universe Textbook</span>
                <span>${counts.unique_lessons ?? 0} ★ Unique / ${counts.textbook_lessons ?? lessons.length}</span>
              </div>
              <div class="showcase-list">${lessonItems || '<div class="showcase-sub">Publishing next chapters...</div>'}</div>
            </div>
            <a class="splash-link" href="./textbook.html" style="color:#fde68a;margin-top:0.35rem;">Open full Universe Textbook (${counts.textbook_lessons ?? lessons.length} chapters) →</a>
          </div>

          <div class="showcase-card card-cr">
            <div>
              <div class="showcase-kicker" style="color:#bbf7d0;margin-bottom:0.55rem;">
                <span>🎓 Classroom &amp; Evolved Pedagogy</span>
                <span>${counts.audits_passed ?? 0} Gate-3 Audited</span>
              </div>
              <p class="showcase-sub" style="margin-bottom:0.55rem;line-height:1.45;">
                Easy-to-hard 5-stage curriculum with dedicated math breakdowns, step-by-step scratch pad &amp; variable prompt chips routed through Lawrence's Ollama schedule.
              </p>
              ${stagesMarkup}
              <div class="showcase-list" style="margin-top:0.65rem;">
                ${stratItems || '<div class="showcase-sub">Equation-First &amp; First-Principles playbooks active</div>'}
              </div>
            </div>
            <a class="splash-link" href="./classroom.html" style="color:#bbf7d0;margin-top:0.35rem;">Enter Lawrence Classroom (${counts.classroom_visuals ?? 0} interactive visuals) →</a>
          </div>

          <div class="showcase-card card-eq">
            <div>
              <div class="showcase-kicker" style="color:#bfdbfe;margin-bottom:0.55rem;">
                <span>⚛ Project Rosetta Equations</span>
                <span>${counts.rosetta_equations ?? equations.length} Tracked</span>
              </div>
              <div class="showcase-list">${eqItems || '<div class="showcase-sub">No symbolic formulas recorded yet.</div>'}</div>
            </div>
            <a class="splash-link" href="./textbook.html" style="margin-top:0.35rem;">Inspect unified derivations &amp; proofs →</a>
          </div>
        </div>
      `;
      applyMathRender(box);
    }

    function importanceScore(a) {
      let score = 0;
      if (isVerified(a)) score += 3;
      if (isNovelStrainLead(a)) score += 5.5;
      else if (isUnique(a)) score += 3;
      if (isDataFirst(a)) score += 2.2;
      if (isRealData(a)) score += 2.0;
      if (a.experiment_passed && a.experiment_output) score += 1.5;
      const ageH = articleAgeHours(a);
      if (ageH <= 6) score += 7.5;
      else if (ageH <= 24) score += 5.5;
      else if (ageH <= 72) score += 3.0;
      else if (ageH <= 168) score += 1.2;
      else score -= Math.min(2.5, (ageH - 168) / 240);
      score += Number(a.novelty_score || 0) / 100;
      return score;
    }

    function buildDispatchBadges(a) {
      return [
        isRecentDispatch(a) ? `<span class="badge fresh-new">✦ NEW</span>` : "",
        isVerified(a) ? `<span class="badge verified">✓ Verified</span>` : "",
        isNovelStrainLead(a)
          ? `<span class="badge novel-strain">★ Novel Strain Lead</span>`
          : (isUnique(a) ? `<span class="badge unique">★ Empirical Lead</span>` : ""),
        isDataFirst(a) ? `<span class="badge data-first">Data-First (.hdf5)</span>` : "",
        isRealData(a) ? `<span class="badge real-data">Real Data (GWTC/EHT)</span>` : "",
        a.novelty_score != null ? `<span class="badge">${escapeHtml(String(a.novelty_score))}% score</span>` : "",
        a.created_at ? `<span class="badge">${escapeHtml(String(a.created_at).slice(0, 10))}</span>` : "",
      ].join("");
    }

    function renderSplash() {
      const box = document.getElementById("splashBox");
      if (hasActiveFilters()) {
        box.style.display = "none";
        return;
      }
      box.style.display = "";

      const ranked = [...(state.data.articles || [])]
        .sort((a, b) => {
          const diff = importanceScore(b) - importanceScore(a);
          if (Math.abs(diff) > 1e-6) return diff;
          return String(b.created_at || "").localeCompare(String(a.created_at || ""));
        })
        .slice(0, 4);

      if (!ranked.length) {
        box.innerHTML = "";
        return;
      }

      const lead = ranked[0];
      const leadOut = firstMeasuredLine(lead);
      const subCards = ranked.slice(1)
        .map((a) => {
          const badges = buildDispatchBadges(a);
          const excerpt = a.insight || a.hypothesis || "";
          const outLine = firstMeasuredLine(a);
          return `
            <div class="splash-card" onclick="openArticleModal('${escapeHtml(a.id || "")}')">
              <div>
                <div class="kicker">${escapeHtml(a.domain || "Dispatch")}</div>
                <h3>${escapeHtml(a.title || "Untitled Article")}</h3>
                <div class="badges">${badges}</div>
              </div>
              <p class="splash-excerpt">${escapeHtml(excerpt)}</p>
              ${outLine ? `<div class="splash-output-preview">${escapeHtml(outLine)}</div>` : ""}
              <a class="splash-link" href="#article-${escapeHtml(a.id || "")}" onclick="event.preventDefault();event.stopPropagation();openArticleModal('${escapeHtml(a.id || "")}')">Read full dispatch →</a>
            </div>
          `;
        })
        .join("");

      const leadBadges = buildDispatchBadges(lead);

      box.innerHTML = `
        <div class="splash-heading">
          <h2>★ Newest Verified Lead &amp; Featured Research</h2>
          <span>Ranked by recency, sandbox verification, novelty &amp; real GWTC/EHT data</span>
        </div>
        <div class="splash-lead" onclick="openArticleModal('${escapeHtml(lead.id || "")}')">
          <div class="kicker" style="color:var(--gold);">Lead Story · ${escapeHtml(lead.domain || "Physics")}</div>
          <h3>${escapeHtml(lead.title || "Untitled Article")}</h3>
          <div class="badges" style="margin-bottom:0.65rem;">${leadBadges}</div>
          <p class="splash-excerpt">${escapeHtml(lead.insight || lead.hypothesis || "")}</p>
          ${leadOut ? `<div class="splash-output-preview">Measured: ${escapeHtml(leadOut)}</div>` : ""}
          <a class="splash-link" href="#article-${escapeHtml(lead.id || "")}" onclick="event.preventDefault();event.stopPropagation();openArticleModal('${escapeHtml(lead.id || "")}')">Read full dispatch →</a>
        </div>
        ${subCards ? `<div class="splash-grid">${subCards}</div>` : ""}
      `;

      applyMathRender(box);
    }

    function renderSubjectPortal() {
      const box = document.getElementById("subjectPortalBox");
      if (!box) return;
      if (hasActiveFilters()) {
        box.style.display = "none";
        return;
      }
      const hi = state.data.highlights || {};
      const portal = Array.isArray(hi.subject_portal) ? hi.subject_portal : [];
      if (!portal.length) {
        box.style.display = "none";
        return;
      }
      box.style.display = "";
      box.innerHTML = `
        <div class="showcase-header">
          <h2>🧭 Explore SideQuestAI by Subject</h2>
          <span class="showcase-sub">Jump into any field across Verified Dispatches, the Living Universe Textbook &amp; Interactive Classroom</span>
        </div>
        <div class="portal-grid">
          ${portal.map((p) => {
            const hid = escapeHtml(p.id || "");
            return `
              <div class="portal-card">
                <div>
                  <div class="portal-top">
                    <span class="portal-title">${escapeHtml(p.icon || "")} ${escapeHtml(p.label || "")}</span>
                  </div>
                  <p class="portal-desc" style="margin-top:0.35rem;">${escapeHtml(p.description || "")}</p>
                </div>
                <div>
                  <div class="portal-counts" style="margin-bottom:0.55rem;">
                    <span class="badge" style="font-size:0.68rem;">${Number(p.dispatches_count || 0)} Dispatches</span>
                    <span class="badge" style="font-size:0.68rem;border-color:rgba(251,191,36,0.45);color:#fde68a;">${Number(p.textbook_count || 0)} Chapters</span>
                    <span class="badge" style="font-size:0.68rem;border-color:rgba(74,222,128,0.45);color:#bbf7d0;">${Number(p.classroom_count || 0)} Classroom</span>
                    ${Number(p.equations_count || 0) ? `<span class="badge" style="font-size:0.68rem;border-color:rgba(96,165,250,0.45);color:#bfdbfe;">${Number(p.equations_count)} Eqns</span>` : ""}
                  </div>
                  <div class="portal-actions">
                    ${Number(p.dispatches_count || 0) ? `<button type="button" class="portal-btn" onclick="selectSubjectHub('${hid}')">Filter Dispatches</button>` : ""}
                    ${Number(p.textbook_count || 0) ? `<a class="portal-btn tb" href="./textbook.html#hub=${hid}">Textbook ↗</a>` : ""}
                    ${Number(p.classroom_count || 0) ? `<a class="portal-btn cr" href="./classroom.html#hub=${hid}">Classroom ↗</a>` : ""}
                  </div>
                </div>
              </div>
            `;
          }).join("")}
        </div>
      `;
    }

    window.selectSubjectHub = function(hubId) {
      state.subjectHub = hubId || "all";
      state.domain = "all";
      state.visibleCount = 40;
      if (state.subjectHub !== "all") {
        history.replaceState(null, "", `#hub-${encodeURIComponent(state.subjectHub)}`);
      }
      renderDomains();
      renderFrontPage();
      renderArticles();
      const layout = document.getElementById("mainLayout");
      if (layout) layout.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    function renderScienceBotStats() {
      const box = document.getElementById("scienceStatsBox");
      if (!box) return;
      const st = (state.data && state.data.sciencebot_stats) || null;
      if (!st || hasActiveFilters()) {
        box.style.display = "none";
        return;
      }
      box.style.display = "";
      const curMission = st.active_mission || st.mk7_mission || st.mk6_mission || {};
      const curGen = st.active_gen || "Mk7";
      const nextGen = st.next_gen || "Mk8";
      const all = st.all_time || {};
      const law = st.lawrence || {};
      const mw = st.mathwhiz || {};
      const pct = Math.min(100, Math.round((Number(curMission.verified || 0) / Math.max(1, Number(curMission.goal || 1000))) * 100));
      const updated = st.generated_at ? new Date(st.generated_at).toLocaleString() : "";
      const gens = (st.generations || []).map((g) => {
        const isAct = String(g.label || "").toLowerCase() === String(curGen).toLowerCase();
        return `<span class="sb-gen-pill ${isAct ? "active" : ""}"><strong>${escapeHtml(g.label)}</strong>: ${Number(g.verified || 0).toLocaleString()} verified (${Number(g.pass_pct || 0).toFixed(1)}% · avg ${Number(g.avg_novelty || 0).toFixed(1)} nov)</span>`;
      }).join("");
      box.innerHTML = `
        <div class="showcase-header">
          <h2>⚡ ScienceBot Live Lab Telemetry &amp; Stats</h2>
          <span class="showcase-sub">${escapeHtml(st.active_model || "sciencebot-mk7-8b")} · ${escapeHtml(st.compute_label || "Local GPU")} · ${Number(st.concurrent_cycles || 1)}x Continuous${updated ? " · Updated " + escapeHtml(updated) : ""}</span>
        </div>
        <div class="sb-stats-grid">
          <div class="sb-stat-card mk6">
            <div class="sb-stat-kicker"><span style="color:#7dd3fc;">🤖 ScienceBot ${escapeHtml(curGen)} → ${escapeHtml(nextGen)}</span><span>${pct >= 100 ? "✓ " + escapeHtml(nextGen) + " READY" : pct + "%"}</span></div>
            <div class="sb-stat-big">${Number(curMission.verified || 0).toLocaleString()} <span style="font-size:0.9rem;color:var(--muted);font-weight:500;">/ ${Number(curMission.goal || 1000).toLocaleString()}</span></div>
            <div class="sb-progress-track"><div class="sb-progress-fill" style="width:${pct}%;"></div></div>
            <div class="sb-stat-sub"><strong>${Number(curMission.pass_pct || 0).toFixed(1)}%</strong> pass (${Number(curMission.total_cycles || 0).toLocaleString()} cycles) · <strong>${Number(curMission.unique_leads || 0).toLocaleString()}</strong> unique leads · <strong>${Number(curMission.data_first || 0).toLocaleString()}</strong> real-data · <strong>+${Number(curMission.verified_24h || 0).toLocaleString()}</strong> in 24h</div>
          </div>
          <div class="sb-stat-card alltime">
            <div class="sb-stat-kicker"><span style="color:#86efac;">🧪 All-Time ScienceBot</span><span>${Number(all.pass_pct || 0).toFixed(1)}% pass</span></div>
            <div class="sb-stat-big">${Number(all.total_verified || 0).toLocaleString()} <span style="font-size:0.9rem;color:var(--muted);font-weight:500;">verified</span></div>
            <div class="sb-stat-sub"><strong>${Number(all.total_cycles || 0).toLocaleString()}</strong> total cycles · <strong>${Number(all.all_time_data_first || 0).toLocaleString()}</strong> real-data catalog runs · <strong>${Number(all.all_time_unique || 0).toLocaleString()}</strong> empirical leads · <strong>${Number(all.strict_frontier_85 || 0)}</strong> strict 85+ frontier</div>
          </div>
          <div class="sb-stat-card lawrence">
            <div class="sb-stat-kicker"><span style="color:#fde68a;">🎓 Lawrence Meta-Brain</span><span>${Number(law.confirmed_meta_hypotheses || 0)} Confirmed</span></div>
            <div class="sb-stat-big">${Number(law.principles_count || 0).toLocaleString()} <span style="font-size:0.9rem;color:var(--muted);font-weight:500;">principles</span></div>
            <div class="sb-stat-sub"><strong>${Number(law.equations_count || 0).toLocaleString()}</strong> Rosetta equations · <strong>${Number(law.classroom_lessons || 0)}</strong> Classroom lessons &amp; visuals · <strong>${Number(law.episodes_total || 0).toLocaleString()}</strong> brain decisions</div>
          </div>
          <div class="sb-stat-card mathwhiz">
            <div class="sb-stat-kicker"><span style="color:#e9d5ff;">📐 MathWhiz Arena</span><span>${escapeHtml(mw.prover_model || "goedel-prover-8b")} · 2×4W</span></div>
            <div class="sb-stat-big">${Number(mw.real_benchmark_proved || mw.open_frontier_proved || 0).toLocaleString()} <span style="font-size:0.9rem;color:var(--muted);font-weight:500;">Real Benchmark Proofs</span></div>
            <div class="sb-stat-sub"><strong>${Number(mw.minif2f_proved || 0).toLocaleString()}</strong> MiniF2F · <strong>${Number(mw.curated_pack_proved || 0).toLocaleString()}</strong> Curated Packs · <strong>${Number(mw.lean4_verified || 0).toLocaleString()}</strong> total Lean 4 · <strong>${Number(mw.theorems_proved || 0).toLocaleString()}</strong> theorems · <strong>#${Number(mw.latest_checkpoint_id || 0)}</strong> brain</div>
          </div>
        </div>
        ${(() => {
          const lp = st.lesson_progress || {};
          if (!Number(lp.total_lessons || 0) && !Number(lp.audits_total || 0)) return "";
          const lpPct = Math.min(100, Math.round(Number(lp.mastery_pct || 0)));
          const lv = lp.levels || {};
          const pCards = (lp.pillars || []).slice(0, 5).map((p) => {
            const pp = Math.min(100, Math.round(Number(p.pass_pct || 0)));
            const col = pp >= 90 ? "#4ade80" : (pp >= 60 ? "#38bdf8" : "#c084fc");
            return `<div style="padding:7px 9px;border-radius:8px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);">` +
              `<div style="display:flex;justify-content:space-between;gap:6px;font-size:0.74rem;"><strong style="color:var(--text);">${escapeHtml(p.label)}</strong><span style="color:${col};font-weight:700;">${Number(p.passed || 0)}/${Number(p.total || 0)} (${pp}%)</span></div>` +
              `<div style="height:4px;background:rgba(255,255,255,0.08);border-radius:999px;overflow:hidden;margin-top:5px;"><div style="height:100%;width:${pp}%;background:${col};"></div></div>` +
              `</div>`;
          }).join("");
          return `
            <div class="sb-stat-card" style="margin-top:12px;border-color:rgba(167,139,250,0.4);">
              <div class="sb-stat-kicker" style="flex-wrap:wrap;gap:6px;">
                <span style="color:#c084fc;">📚 Lawrence Lesson Progress</span>
                <span>${Number(lp.published_lessons || lp.total_lessons || 0)} Lessons · ${Number(lp.topics_mastered || 0)} Topics Mastered (${Number(lp.audits_passed || 0)}/${Number(lp.audits_total || 0)} exams) · <a href="./classroom.html" style="color:#7dd3fc;text-decoration:none;font-weight:700;">Open Classroom →</a></span>
              </div>
              <div class="sb-progress-track" style="margin:6px 0 8px;"><div class="sb-progress-fill" style="width:${lpPct}%;background:linear-gradient(90deg,#a855f7,#38bdf8,#4ade80);"></div></div>
              <div class="sb-stat-sub" style="margin-bottom:8px;"><strong>${Number(lv.intro || 0)}</strong> Intro · <strong>${Number(lv.undergrad || 0)}</strong> Undergrad · <strong>${Number(lv.phd || 0)}</strong> PhD · <strong>${Number(lp.visuals_count || 0)}</strong> verified visuals · <strong>${Number(lp.practice_total || 0)}</strong> practice problems · <strong>${Number(lp.adapted_level_pages || 0)}</strong> adapted level pages${lp.latest_topic ? ` · Latest mastered: <strong>${escapeHtml(lp.latest_topic)}</strong>` : ""}</div>
              ${pCards ? `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:7px;">${pCards}</div>` : ""}
            </div>
          `;
        })()}
        ${gens ? `<div class="sb-gen-strip"><span style="font-size:0.74rem;color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:0.05em;">Generations:</span>${gens}</div>` : ""}
        ${(() => {
          const hist = st.mk_history || [];
          if (!hist.length) return "";
          const hRows = hist.map((g) => {
            const isAct = String(g.label || "").toLowerCase() === String(curGen).toLowerCase();
            const statLine = Number(g.cycles || 0) > 0
              ? `<strong style="color:#4ade80;">${Number(g.pass_pct || 0).toFixed(1)}%</strong> (${Number(g.verified || 0).toLocaleString()}/${Number(g.cycles || 0).toLocaleString()}) · Real-Data <strong>${Number(g.real_data_share_pct || 0).toFixed(0)}%</strong>${Number(g.unique_leads || 0) > 0 ? ` · <strong style="color:#fde047;">${g.unique_leads} unique</strong>` : ""}`
              : `<span style="color:#c084fc;font-weight:600;">Planned · Target ≥55%</span>`;
            return `<div style="padding:7px 9px;border-radius:8px;background:${isAct ? "rgba(56,189,248,0.11)" : "rgba(255,255,255,0.03)"};border:1px solid ${isAct ? "rgba(56,189,248,0.45)" : "rgba(255,255,255,0.08)"};margin-bottom:6px;">` +
              `<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:0.76rem;">` +
              `<span><strong style="color:${isAct ? "#7dd3fc" : "var(--text)"};">${escapeHtml(g.label)} (${escapeHtml(g.size || "8B")})</strong> · <span style="color:#fde68a;">${escapeHtml(g.tier || "")}</span></span>` +
              `<span>${statLine}</span></div>` +
              `<div style="margin-top:3px;font-size:0.73rem;color:var(--muted);">${escapeHtml(g.hardness || "")}</div>` +
              `</div>`;
          }).join("");
          return `<details style="margin-top:10px;padding:9px 12px;border-radius:10px;background:rgba(15,23,42,0.55);border:1px solid rgba(56,189,248,0.3);">` +
            `<summary style="cursor:pointer;font-size:0.78rem;font-weight:700;color:#7dd3fc;">📈 Mk2 → Mk8 Evolution &amp; Escalating Difficulty History (Why the Bar Rises Every Generation)</summary>` +
            `<div style="margin-top:7px;font-size:0.73rem;color:var(--muted);margin-bottom:7px;">Each generation was handed a significantly harder scientific harness — from single synthetic scripts (Mk2–Mk4) to multi-section sharded referees (Mk5), 2/3 real-world catalogs with Holdout splits (Mk6), and 18 live catalogs + raw LIGO HDF5 waveforms &amp; Kerr black-hole physics (Mk7).</div>` +
            hRows + `</details>`;
        })()}
      `;
    }

    function renderFrontPage() {
      renderScienceBotStats();
      renderHighlights();
      renderSubjectPortal();
      renderSplash();
    }

    function applyHubFromUrl() {
      const m = window.location.hash.match(/^#hub-(.+)$/);
      const qs = new URLSearchParams(window.location.search || "");
      const raw = (m && m[1]) ? decodeURIComponent(m[1]) : (qs.get("hub") || "").trim();
      if (raw) {
        state.subjectHub = raw;
        state.domain = "all";
      }
    }

    async function init() {
      try {
        const res = await fetch("./data.json", { cache: "no-store" });
        state.data = res.ok ? await res.json() : EMBEDDED_DATA;
      } catch (_) {
        state.data = EMBEDDED_DATA;
      }

      applyHubFromUrl();
      window.__ARTICLES__ = state.data.articles || [];
      renderStats();
      renderDomains();
      renderIndex();
      renderFrontPage();
      renderArticles();

      ["searchInput", "verifiedOnly", "uniqueOnly", "realDataOnly", "dataFirstOnly"].forEach((id) => {
        document.getElementById(id).addEventListener("input", () => { state.visibleCount = 40; renderFrontPage(); renderArticles(); });
        document.getElementById(id).addEventListener("change", () => { state.visibleCount = 40; renderFrontPage(); renderArticles(); });
      });
      document.getElementById("clearBtn").onclick = () => {
        document.getElementById("searchInput").value = "";
        document.getElementById("verifiedOnly").checked = false;
        document.getElementById("uniqueOnly").checked = false;
        document.getElementById("realDataOnly").checked = false;
        document.getElementById("dataFirstOnly").checked = false;
        state.subjectHub = "all";
        state.domain = "all";
        state.visibleCount = 40;
        if (window.location.hash.startsWith("#hub-")) {
          history.replaceState(null, "", window.location.pathname + window.location.search);
        }
        renderDomains();
        renderFrontPage();
        renderArticles();
      };
      document.getElementById("toggleIndexBtn").onclick = () => toggleIndex();

      // Auto-poll ./data.json every 30s so live AI science updates appear dynamically without losing scroll/modal state
      setInterval(async () => {
        try {
          const r = await fetch(`./data.json?t=${Date.now()}`, { cache: "no-store" });
          if (!r.ok) return;
          const fresh = await r.json();
          const prevGen = (state.data && state.data.generated_at) || "";
          state.data = fresh;
          window.__ARTICLES__ = state.data.articles || [];
          renderStats();
          if (fresh.generated_at !== prevGen) {
            renderDomains();
            renderIndex();
            renderFrontPage();
            renderArticles();
          }
        } catch (_) {}
      }, 30000);
    }

    function toggleIndex(force) {
      const layout = document.getElementById("mainLayout");
      const btn = document.getElementById("toggleIndexBtn");
      const hide = typeof force === "boolean" ? !force : !layout.classList.contains("hide-index");
      layout.classList.toggle("hide-index", hide);
      if (btn) btn.textContent = hide ? "Show Index" : "Hide Index";
    }

    function openOutreachModal(articleId) {
      const articles = (state.data && state.data.articles) || [];
      const a = articles.find((x) => String(x.id || "") === String(articleId));
      if (!a) return;
      const authorName = a.author_name || "Author";
      const aff = a.author_affiliation ? ` (${a.author_affiliation})` : "";
      const email = a.author_email || "";
      const wikiLink = `https://sidequestai.org/#article-${a.id || ""}`;
      const claimLink = `https://sidequestai.org/?claim=${encodeURIComponent(a.id || "")}&token=${encodeURIComponent(a.claim_token || "")}#article-${a.id || ""}`;
      const subject = `Verified Check & Title Claim: "${a.source_title || a.title || "Your Paper"}"${a.arxiv_id ? ` (${a.arxiv_id})` : ""}`;
      const greeting = authorName && authorName !== "Author"
        ? `Dr. ${(authorName.includes(",") ? authorName.split(",")[0] : authorName.split(" ").slice(-1)[0]).trim()}`
        : "Author";
      const bodyLines = [
        `Dear ${greeting},`,
        "",
        `I'm sharing an independent numerical/analytical verification of your paper${a.source_title ? ` "${a.source_title}"` : ""}${a.source_url ? ` (${a.source_url})` : ""}.`,
        "",
        `Verified Title: ${a.title || "Automated Verification"}`,
        `Summary: ${a.insight || a.summary || ""}`,
        "",
        "Executed Verification Output:",
        (a.experiment_output || "(see full script at link below)").slice(0, 900),
        "",
        `CLICK TO CLAIM YOUR VERIFIED TITLE & CONFIRM RECEIPT:`,
        claimLink,
        "",
        `Article page: ${wikiLink}`,
        "",
        "Best regards,",
        "A SideQuestAI Science Wiki Reader"
      ].join("\n");

      const metaParts = [
        `<div><strong>Writer:</strong> ${escapeHtml(authorName)}${escapeHtml(aff)}</div>`,
        `<div><strong>Email:</strong> ${email ? escapeHtml(email) : "Not listed on INSPIRE-HEP — check paper PDF or INSPIRE link"}</div>`,
        `<div>${a.source_url ? `<a href="${escapeHtml(a.source_url)}" target="_blank" rel="noopener">arXiv Paper ↗</a>` : ""}${a.inspire_url ? ` · <a href="${escapeHtml(a.inspire_url)}" target="_blank" rel="noopener">INSPIRE-HEP ↗</a>` : ""}</div>`
      ];
      document.getElementById("outreachMeta").innerHTML = metaParts.join("");
      document.getElementById("outreachBody").value = `Subject: ${subject}\n\n${bodyLines}`;
      document.getElementById("outreachMailto").href =
        `mailto:${encodeURIComponent(email)}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(bodyLines)}`;
      document.getElementById("outreachCopyBtn").textContent = "Copy Email Text";
      document.getElementById("outreachModal").classList.add("open");
    }

    function closeOutreachModal() {
      document.getElementById("outreachModal").classList.remove("open");
    }

    async function copyOutreachText() {
      const txt = document.getElementById("outreachBody").value || "";
      try {
        await navigator.clipboard.writeText(txt);
        document.getElementById("outreachCopyBtn").textContent = "Copied!";
      } catch (_) {
        document.getElementById("outreachBody").select();
        document.execCommand("copy");
        document.getElementById("outreachCopyBtn").textContent = "Copied!";
      }
    }

    let _activeClaim = null;

    function openClaimModalFromQuery() {
      const params = new URLSearchParams(window.location.search);
      const claimId = params.get("claim");
      const token = params.get("token");
      if (!claimId || !token) return;
      const articles = (state.data && state.data.articles) || [];
      const a = articles.find((x) => String(x.id || "") === String(claimId));
      if (!a || String(a.claim_token || "") !== String(token)) return;
      _activeClaim = a;
      document.getElementById("claimMeta").innerHTML =
        `<div><strong>Verified Title:</strong> ${escapeHtml(a.title || "")}</div>` +
        `<div><strong>Paper:</strong> ${escapeHtml(a.source_title || a.source_url || "")}</div>` +
        `<div><strong>Claim Token:</strong> <code>${escapeHtml(token)}</code> (verified)</div>`;
      document.getElementById("claimAuthorInput").value = a.author_name || "";
      document.getElementById("claimModal").classList.add("open");
    }

    function closeClaimModal() {
      document.getElementById("claimModal").classList.remove("open");
    }

    function submitAuthorClaim() {
      if (!_activeClaim) return;
      const a = _activeClaim;
      const claimedBy = (document.getElementById("claimAuthorInput").value || a.author_name || "Verified Author").trim();
      const title = `Claim Title: ${a.title || a.id}`;
      const body = [
        `Article ID: ${a.id || ""}`,
        `arXiv ID: ${a.arxiv_id || "N/A"}`,
        `Claim Token: ${a.claim_token || ""}`,
        `Claimed By: ${claimedBy}`,
        `Article URL: https://sidequestai.org/#article-${a.id || ""}`,
        "",
        "I confirm receipt of this verification email and claim authorship attribution for this verified title."
      ].join("\n");
      const url = `https://github.com/lamontgreen87-maker/SideQuestAI/issues/new?title=${encodeURIComponent(title)}&body=${encodeURIComponent(body)}`;
      window.open(url, "_blank", "noopener");
      closeClaimModal();
    }

    let _activeArticleId = null;

    function openArticleModal(articleId) {
      const articles = (state.data && state.data.articles) || [];
      const a = articles.find((x) => String(x.id || "") === String(articleId));
      if (!a) return;
      _activeArticleId = String(a.id || "");
      if (window.location.hash !== `#article-${_activeArticleId}`) {
        history.replaceState(null, "", `#article-${_activeArticleId}`);
      }
      const normUrl = (u) => {
        const s = String(u || "").trim().toLowerCase();
        const m = s.match(/(\d{4}\.\d{4,5})/);
        return m ? `arxiv:${m[1]}` : s.replace(/v\d+$/, "");
      };
      const pKey = normUrl(a.source_url);
      const pGroup = pKey
        ? articles.filter((x) => normUrl(x.source_url) === pKey)
        : articles.filter((x) => String(x.title || "").trim().toLowerCase() === String(a.title || "").trim().toLowerCase());
      const pSorted = pGroup.length > 1 ? [...pGroup].sort((x, y) => String(x.created_at || "").localeCompare(String(y.created_at || ""))) : [a];
      const pIdx = Math.max(0, pSorted.findIndex((x) => String(x.id || "") === String(a.id || ""))) + 1;
      const pOthers = pSorted.filter((x) => String(x.id || "") !== String(a.id || ""));

      document.getElementById("articleModalTitle").textContent = a.title || "Untitled Article";
      document.getElementById("articleModalBadges").innerHTML = [
        a.domain ? `<span class="badge">${escapeHtml(a.domain)}</span>` : "",
        isVerified(a) ? `<span class="badge verified">✓ Verified</span>` : "",
        pSorted.length > 1 ? `<span class="badge" style="border-color:rgba(210,168,255,0.55);color:#d2a8ff;">🔍 Perspective #${pIdx} of ${pSorted.length}</span>` : "",
        isNovelStrainLead(a)
          ? `<span class="badge novel-strain">★ Novel Strain Lead</span>`
          : (isUnique(a) ? `<span class="badge unique">★ Empirical Lead</span>` : ""),
        isDataFirst(a) ? `<span class="badge data-first">Data-First (.hdf5)</span>` : "",
        isRealData(a) ? `<span class="badge real-data">Real Data (GWTC/EHT)</span>` : "",
        a.novelty_score != null ? `<span class="badge">${escapeHtml(String(a.novelty_score))}% score</span>` : "",
        a.sciencebot_version ? `<span class="badge" style="border-color:rgba(88,166,255,0.45);color:#79c0ff;">🤖 ${escapeHtml(a.sciencebot_version)}</span>` : "",
        a.contributor_email ? `<span class="badge" style="border-color:rgba(163,113,247,0.45);color:#d2a8ff;">✉ ${escapeHtml(a.contributor_email)}</span>` : "",
        a.created_at ? `<span class="badge">${escapeHtml(String(a.created_at).slice(0, 10))}</span>` : "",
      ].join("");

      const sections = [];
      if (a.insight) {
        sections.push(`<div class="detail-section" style="margin-top:0;padding-top:0;border-top:none;"><div class="detail-label">Key Finding</div><div class="card-body" style="margin-top:0;">${escapeHtml(a.insight)}</div></div>`);
      }
      if (a.hypothesis) {
        sections.push(`<div class="detail-section"><div class="detail-label">Hypothesis Tested</div><div class="card-hypothesis" style="margin-top:0;">${escapeHtml(a.hypothesis)}</div></div>`);
      }
      if (a.experiment_output) {
        sections.push(`<div class="detail-section"><div class="detail-label" style="color:var(--green);">Measured Verification Output${a.experiment_passed ? " · PASSED" : ""}</div><div class="output-box" style="margin-top:0;">${escapeHtml(a.experiment_output)}</div></div>`);
      }
      if (a.think_trace) {
        sections.push(`<div class="detail-section"><div class="detail-label" style="color:#c4b5fd;">🧠 AI &lt;think&gt; Reasoning Trace (ScienceBot Internal Derivation)</div><details class="think-box" open style="margin-top:0;"><summary>Inspect AI &lt;think&gt; Steps</summary><pre><code>${escapeHtml(a.think_trace)}</code></pre></details></div>`);
      }
      if (a.mini_experiment && a.mini_experiment !== "N/A") {
        sections.push(`<div class="detail-section"><div class="detail-label">Experimental Methodology</div><div class="card-body" style="margin-top:0;">${escapeHtml(a.mini_experiment)}</div></div>`);
      }
      if (a.critic_takeaway) {
        sections.push(`<div class="detail-section"><div class="detail-label">Independent Critic Audit${a.confidence ? ` · Confidence: ${escapeHtml(a.confidence)}` : ""}</div><div class="card-body" style="margin-top:0;">${escapeHtml(a.critic_takeaway)}</div></div>`);
      }
      if (a.scout_angle) {
        sections.push(`<div class="detail-section"><div class="detail-label">Research Angle (Scout)</div><div class="card-body" style="margin-top:0;">${escapeHtml(a.scout_angle)}</div></div>`);
      }
      if (a.open_question) {
        sections.push(`<div class="detail-section"><div class="detail-label">Suggested Next Directions &amp; Open Questions</div><div class="card-body" style="margin-top:0;">${escapeHtml(a.open_question)}</div></div>`);
      }
      if (a.wiki_extract) {
        const wLink = a.wiki_url ? ` <a href="${escapeHtml(a.wiki_url)}" target="_blank" rel="noopener" style="color:var(--accent)">Wikipedia ↗</a>` : "";
        sections.push(`<div class="detail-section"><div class="detail-label">Background Context${a.wiki_title ? ` · ${escapeHtml(a.wiki_title)}` : ""}</div><div class="card-body" style="margin-top:0;">${escapeHtml(a.wiki_extract)}${wLink}</div></div>`);
      }
      if (a.experiment_code) {
        const linesCount = String(a.experiment_code).split("\n").length;
        window.__downloadReproScript = function(aid) {
          const item = (window.__ARTICLES__ || []).find((x) => String(x.id || "") === String(aid)) || a;
          const hdr = `# SideQuestAI Reproducible Verification Script\n# Title: ${String(item.title || "").replace(/\r?\n/g, " ")}\n# Run: python reproduce_${String(aid).replace(/[^a-zA-Z0-9_-]/g, "")}.py\n\n`;
          const blob = new Blob([hdr + String(item.experiment_code || "")], { type: "text/x-python" });
          const url = URL.createObjectURL(blob);
          const link = document.createElement("a");
          link.href = url;
          link.download = `reproduce_${String(aid).replace(/[^a-zA-Z0-9_-]/g, "") || "experiment"}.py`;
          document.body.appendChild(link);
          link.click();
          link.remove();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        };
        const dlBtn = `<button type="button" onclick="event.stopPropagation();window.__downloadReproScript('${escapeHtml(String(a.id || ""))}')" style="margin-left:10px;padding:2px 8px;border-radius:6px;border:1px solid rgba(56,189,248,0.45);background:rgba(56,189,248,0.14);color:#7dd3fc;font-size:0.75rem;cursor:pointer;">⬇ Download reproduce.py</button>`;
        sections.push(`<div class="detail-section"><details><summary>Reproducible Python Verification Script (${linesCount} lines${a.experiment_passed ? " · Passed" : ""})${dlBtn}</summary><pre><code>${escapeHtml(a.experiment_code)}</code></pre></details></div>`);
      }
      if (pOthers.length) {
        const otherLinks = pOthers.map((o, i) => {
          const meta = [
            o.contributor_bot ? `🏅 ${escapeHtml(o.contributor_bot)}` : "",
            o.sciencebot_version ? `🤖 ${escapeHtml(o.sciencebot_version)}` : "",
            o.contributor_email ? `✉ ${escapeHtml(o.contributor_email)}` : "",
            o.novelty_score != null ? `${escapeHtml(String(o.novelty_score))}% score` : "",
          ].filter(Boolean).join(" · ");
          return `<div style="margin-bottom:0.5rem;"><a href="#article-${escapeHtml(o.id || "")}" onclick="event.preventDefault();openArticleModal('${escapeHtml(o.id || "")}')" style="color:#d2a8ff;font-weight:600;text-decoration:none;">Perspective #${pSorted.findIndex((x) => String(x.id || "") === String(o.id || "")) + 1}: ${escapeHtml(o.title || "Verification")} →</a>${meta ? ` <span style="font-size:0.78rem;color:var(--muted);">(${meta})</span>` : ""}${o.hypothesis ? `<div style="font-size:0.84rem;color:var(--muted);margin-top:0.15rem;">${escapeHtml(String(o.hypothesis).slice(0, 180))}${String(o.hypothesis).length > 180 ? "…" : ""}</div>` : ""}</div>`;
        }).join("");
        sections.push(`<div class="detail-section"><div class="detail-label" style="color:#d2a8ff;">Other ScienceBot Perspectives on This Proof (${pOthers.length})</div><div class="meta-note" style="margin-top:0;">${otherLinks}</div></div>`);
      }
      if (a.source_url || a.author_name || a.inspire_url || a.contributor_email || a.sciencebot_version || a.contributor_bot) {
        const refParts = [];
        if (a.source_url) refParts.push(`<div><strong>Source Paper:</strong> <a href="${escapeHtml(a.source_url)}" target="_blank" rel="noopener" style="color:var(--accent)">${escapeHtml(a.source_title || a.source_url)}</a></div>`);
        if (a.author_name) refParts.push(`<div><strong>Author:</strong> ${escapeHtml(a.author_name)}${a.author_affiliation ? ` (${escapeHtml(a.author_affiliation)})` : ""}</div>`);
        if (a.inspire_url) refParts.push(`<div><strong>INSPIRE-HEP:</strong> <a href="${escapeHtml(a.inspire_url)}" target="_blank" rel="noopener" style="color:var(--accent)">${escapeHtml(a.inspire_url)}</a></div>`);
        if (a.contributor_bot) refParts.push(`<div><strong>Credited Bot (Knowledge Base Contributor):</strong> <strong style="color:#fde047;">🏅 ${escapeHtml(a.contributor_bot)}</strong></div>`);
        if (a.sciencebot_version) refParts.push(`<div><strong>ScienceBot Version:</strong> <code>${escapeHtml(a.sciencebot_version)}</code></div>`);
        if (a.contributor_email) refParts.push(`<div><strong>Contributor Email:</strong> <a href="mailto:${encodeURIComponent(a.contributor_email)}" style="color:var(--accent)">${escapeHtml(a.contributor_email)}</a></div>`);
        sections.push(`<div class="detail-section"><div class="detail-label">Source &amp; Attribution</div><div class="meta-note" style="margin-top:0;">${refParts.join("")}</div></div>`);
      }

      const contentEl = document.getElementById("articleModalContent");
      contentEl.innerHTML = sections.join("");
      if (typeof renderMathInElement === "function") {
        renderMathInElement(contentEl, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\[", right: "\\]", display: true },
            { left: "$", right: "$", display: false },
            { left: "\\(", right: "\\)", display: false },
          ],
          throwOnError: false,
        });
      }

      const actions = [
        `<button class="btn" id="copyArticleLinkBtn" type="button" onclick="copyArticleLink()">Copy Article Link</button>`,
      ];
      if (isVerified(a) && a.source_url && !a.claimed_by) {
        actions.push(`<button class="claim-btn" type="button" onclick="closeArticleModal();openOutreachModal('${escapeHtml(_activeArticleId)}')">Email Author &amp; Claim Title</button>`);
      }
      if (a.source_url) {
        actions.push(`<a class="btn" href="${escapeHtml(a.source_url)}" target="_blank" rel="noopener" style="text-decoration:none;">Open Paper ↗</a>`);
      }
      document.getElementById("articleModalActions").innerHTML = actions.join("");
      document.getElementById("articleModal").classList.add("open");
    }

    function closeArticleModal() {
      document.getElementById("articleModal").classList.remove("open");
      if (window.location.hash.startsWith("#article-")) {
        history.replaceState(null, "", window.location.pathname + window.location.search);
      }
    }

    async function copyArticleLink() {
      if (!_activeArticleId) return;
      const url = `https://sidequestai.org/#article-${_activeArticleId}`;
      try {
        await navigator.clipboard.writeText(url);
        document.getElementById("copyArticleLinkBtn").textContent = "Copied Link!";
      } catch (_) {}
    }

    function openArticleFromHash() {
      const m = window.location.hash.match(/^#article-(.+)$/);
      if (m && m[1]) openArticleModal(decodeURIComponent(m[1]));
    }

    window.addEventListener("hashchange", openArticleFromHash);
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeArticleModal();
        closeOutreachModal();
        closeClaimModal();
      }
    });

    window.addEventListener("DOMContentLoaded", () => {
      init().then(() => {
        openArticleFromHash();
        setTimeout(openClaimModalFromQuery, 150);
      });
    });
  </script>
</body>
</html>
"""


import threading

TEXTBOOK_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>SideQuestAI — Lawrence's Living Universe Textbook</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,500&display=swap" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>
    :root {
      --bg: #080d18;
      --surface: #0f172a;
      --surface-2: #15213a;
      --border: #24324d;
      --text: #edf2fa;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #4ade80;
      --gold: #fbbf24;
      --coral: #fb7185;
      --serif: "Newsreader", Georgia, "Times New Roman", serif;
      --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --paper-bg: #0b1322;
      --paper-rule: rgba(56, 189, 248, 0.09);
      --paper-margin: rgba(244, 63, 94, 0.36);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(circle at top right, #13213e 0%, var(--bg) 52%);
      color: var(--text);
      line-height: 1.6;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: rgba(13, 19, 31, 0.94);
      padding: 1.15rem 1.25rem 1rem;
    }
    .container { max-width: 1360px; margin: 0 auto; }
    .masthead-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.74rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      padding-bottom: 0.6rem;
      margin-bottom: 0.75rem;
      border-bottom: 1px solid var(--border);
      gap: 0.5rem;
      flex-wrap: wrap;
    }
    .site-nav {
      display: flex;
      gap: 0.55rem;
      flex-wrap: wrap;
      margin-bottom: 0.85rem;
    }
    .nav-btn {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.44rem 0.85rem;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 700;
      text-decoration: none;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
    }
    .nav-btn.active {
      border-color: rgba(251, 191, 36, 0.6);
      background: rgba(251, 191, 36, 0.14);
      color: #fde68a;
    }
    .header-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
    }
    h1 {
      margin: 0;
      font-family: var(--serif);
      font-size: 2.05rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.12;
    }
    .subtitle { margin: 0.25rem 0 0; color: var(--muted); font-size: 0.92rem; }
    .stats-bar { display: flex; flex-wrap: wrap; gap: 0.55rem; }
    .stat-pill {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.3rem 0.75rem;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .stat-pill strong { color: var(--text); }
    .stat-pill.gold {
      background: linear-gradient(135deg, rgba(251, 191, 36, 0.20), rgba(244, 63, 94, 0.14));
      border-color: rgba(251, 191, 36, 0.65);
      color: #fde68a;
      font-weight: 700;
    }
    .controls {
      margin-top: 0.95rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      align-items: center;
    }
    input[type="search"], select {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0.5rem 0.8rem;
      font-size: 0.9rem;
    }
    input[type="search"] { flex: 1 1 260px; }
    label.chk {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: rgba(251, 191, 36, 0.10);
      border: 1px solid rgba(251, 191, 36, 0.42);
      color: #fde68a;
      padding: 0.45rem 0.78rem;
      border-radius: 8px;
      font-size: 0.84rem;
      font-weight: 700;
      cursor: pointer;
      user-select: none;
    }
    .shell {
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr);
      gap: 1rem;
      padding: 1rem 1.25rem 2.5rem;
      max-width: 1360px;
      margin: 0 auto;
      align-items: start;
    }
    @media (max-width: 900px) {
      .shell { grid-template-columns: minmax(0, 1fr); }
      .sidebar { position: static !important; max-height: none !important; }
    }
    .sidebar {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.8rem;
      position: sticky;
      top: 14px;
      max-height: calc(100vh - 28px);
      overflow-y: auto;
    }
    .part-heading {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
      font-weight: 700;
      margin: 0.75rem 0.25rem 0.4rem;
    }
    .chap-card {
      padding: 0.55rem 0.68rem;
      border-radius: 9px;
      border: 1px solid rgba(148, 163, 184, 0.15);
      background: rgba(15, 23, 42, 0.75);
      margin-bottom: 0.42rem;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .chap-card:hover { border-color: rgba(56, 189, 248, 0.45); background: rgba(30, 41, 59, 0.68); }
    .chap-card.active { border-color: var(--accent); background: rgba(56, 189, 248, 0.13); }
    .chap-card.lawrence-unique {
      border-left: 3px solid var(--gold);
      background: linear-gradient(135deg, rgba(251, 191, 36, 0.08), rgba(15, 23, 42, 0.78));
    }
    .badge-lawrence-unique {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.67rem;
      font-weight: 800;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      background: linear-gradient(135deg, rgba(251, 191, 36, 0.24), rgba(244, 63, 94, 0.16));
      border: 1px solid rgba(251, 191, 36, 0.68);
      color: #fde68a;
      box-shadow: 0 0 12px rgba(251, 191, 36, 0.18);
      white-space: nowrap;
    }
    .badge-lawrence-sub {
      display: inline-flex;
      align-items: center;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.65rem;
      font-weight: 700;
      background: rgba(244, 63, 94, 0.14);
      border: 1px solid rgba(251, 113, 133, 0.42);
      color: #fecdd3;
      white-space: nowrap;
    }
    .chap-title { font-size: 0.84rem; font-weight: 600; color: #f8fafc; line-height: 1.32; }
    .chap-meta { font-size: 0.72rem; color: var(--muted); margin-top: 3px; display: flex; justify-content: space-between; }
    .reader { display: flex; flex-direction: column; gap: 0.9rem; min-width: 0; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.15rem;
    }
    .hero-card {
      background: linear-gradient(145deg, rgba(17, 28, 51, 0.96), rgba(12, 20, 38, 0.96));
      border-color: rgba(56, 189, 248, 0.36);
    }
    .lawrence-watermarked {
      position: relative;
      overflow: hidden;
      border-color: rgba(251, 191, 36, 0.45);
    }
    .lawrence-watermark {
      position: absolute;
      inset: 0;
      pointer-events: none;
      user-select: none;
      z-index: 0;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .lawrence-watermark-stamp {
      transform: rotate(-16deg);
      font-size: clamp(1.1rem, 2.3vw, 1.95rem);
      font-weight: 800;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: rgba(251, 191, 36, 0.068);
      border: 2px dashed rgba(251, 191, 36, 0.10);
      padding: 10px 24px;
      border-radius: 12px;
      white-space: nowrap;
    }
    .lawrence-watermark-seal {
      position: absolute;
      right: 14px;
      bottom: 9px;
      font-size: 0.66rem;
      font-weight: 800;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: rgba(251, 191, 36, 0.30);
    }
    .wm-inner { position: relative; z-index: 1; }
    .hero-title { margin: 0.45rem 0 0.5rem; font-family: var(--serif); font-size: 1.55rem; line-height: 1.24; color: #f8fafc; }
    .pill {
      display: inline-flex;
      align-items: center;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: rgba(17, 28, 51, 0.85);
      color: #cbd5e1;
    }
    .pill.emerald { background: rgba(74, 222, 128, 0.13); border-color: rgba(74, 222, 128, 0.35); color: #86efac; }
    .pill.sky { background: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.38); color: #7dd3fc; }
    .sec-label {
      margin: 0 0 0.55rem;
      font-size: 0.82rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      flex-wrap: wrap;
    }
    .eqn-banner {
      background: #0a1220;
      border: 1px solid rgba(56, 189, 248, 0.25);
      border-radius: 10px;
      padding: 0.75rem 0.9rem;
      margin-top: 0.55rem;
      overflow-x: auto;
      text-align: center;
    }
    .eqn-sympy { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.74rem; color: var(--muted); margin-top: 4px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.8rem; }
    table.vars-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    table.vars-table th, table.vars-table td { padding: 6px 8px; border-bottom: 1px solid rgba(148, 163, 184, 0.14); text-align: left; vertical-align: top; }
    table.vars-table th { color: var(--muted); font-size: 0.74rem; }
    .callout-amber { background: rgba(251, 191, 36, 0.07); border: 1px solid rgba(251, 191, 36, 0.3); border-radius: 10px; padding: 0.75rem 0.9rem; font-size: 0.87rem; }
    .callout-emerald { background: rgba(74, 222, 128, 0.07); border: 1px solid rgba(74, 222, 128, 0.28); border-radius: 10px; padding: 0.75rem 0.9rem; font-size: 0.87rem; }
    ol.deriv-list { margin: 0; padding-left: 1.25rem; font-size: 0.92rem; }
    ol.deriv-list li { margin-bottom: 0.4rem; }
    .scratch-sheet {
      background: repeating-linear-gradient(to bottom, var(--paper-bg) 0px, var(--paper-bg) 31px, var(--paper-rule) 32px);
      border: 1px solid rgba(56, 189, 248, 0.26);
      border-radius: 10px;
      padding: 0.75rem 0.95rem 0.75rem 2.2rem;
      position: relative;
      margin-top: 0.5rem;
    }
    .scratch-sheet::before {
      content: "";
      position: absolute;
      left: 1.45rem;
      top: 0;
      bottom: 0;
      width: 2px;
      background: var(--paper-margin);
    }
    .scratch-step { margin-bottom: 0.65rem; }
    .scratch-step-note { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.2rem; }
    .py-box {
      background: #070b14;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.7rem 0.85rem;
      overflow-x: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      color: #cbd5e1;
      margin-top: 0.5rem;
    }
    .prob-card { border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 10px; padding: 0.85rem 0.95rem; margin-bottom: 0.75rem; background: rgba(11, 18, 32, 0.72); }
    .prob-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.55rem; align-items: center; }
    .prob-row input { background: var(--surface); border: 1px solid var(--border); color: var(--text); border-radius: 7px; padding: 0.42rem 0.65rem; font-size: 0.86rem; }
    button.btn { background: var(--surface-2); border: 1px solid var(--border); color: var(--text); padding: 0.42rem 0.78rem; border-radius: 7px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    button.btn:hover { border-color: var(--accent); }
    button.btn.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: rgba(56, 189, 248, 0.55); color: #fff; }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="masthead-bar">
        <span>SideQuestAI · Lawrence's Living Universe Textbook</span>
        <span>Gate-1 SymPy &amp; Python Verified · Critic ≥ 80/100</span>
      </div>
      <nav class="site-nav">
        <a class="nav-btn" href="./index.html">🔬 Science Dispatches</a>
        <a class="nav-btn active" href="./textbook.html">📘 Universe Textbook ★</a>
        <a class="nav-btn" href="./classroom.html">🎓 Lawrence Classroom</a>
      </nav>
      <div class="header-top">
        <div>
          <h1>Lawrence's Living Universe Textbook</h1>
          <p class="subtitle">From Basic Physics &amp; Math to Live Cluster Discoveries, MathBot Lean 4 Proofs &amp; Open Conjectures</p>
        </div>
        <div class="stats-bar" id="statsBar"></div>
      </div>
      <div class="controls">
        <input id="searchInput" type="search" placeholder="Search textbook chapters, equations, discoveries, or Lean 4 proofs..." />
        <select id="hubFilter"><option value="">All Subjects</option></select>
        <select id="partFilter"><option value="">All Parts</option></select>
        <label class="chk"><input id="uniqueOnlyFilter" type="checkbox" /> ★ Unique to Lawrence Only</label>
        <button class="btn" id="clearFilterBtn" type="button">Clear</button>
      </div>
    </div>
  </header>

  <main class="shell">
    <aside class="sidebar" id="syllabusBox">Loading textbook syllabus...</aside>
    <section class="reader" id="lessonReader">
      <div class="card">Select any chapter on the left to read its Gate-1 verified equations, derivations, and worked scratch-paper solution.</div>
    </section>
  </main>

  <script>
    const EMBEDDED_TEXTBOOK = __EMBEDDED_TEXTBOOK__;
    let catalogData = (EMBEDDED_TEXTBOOK && EMBEDDED_TEXTBOOK.catalog) || { chapters: [] };
    let lessonMap = Object.assign({}, (EMBEDDED_TEXTBOOK && EMBEDDED_TEXTBOOK.lessons) || {});
    let activeLessonId = null;

    function esc(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function exprToPrettyLatex(lhs, rhs) {
      const clean = x => String(x || "").replace(/\*\*/g, "^").replace(/\*/g, " \\cdot ");
      return `${clean(lhs)} = ${clean(rhs)}`;
    }

    function renderKaTeX(root) {
      if (!root) return;
      if (window.katex) {
        root.querySelectorAll(".eqn-katex[data-lhs]").forEach(el => {
          try {
            katex.render(exprToPrettyLatex(el.getAttribute("data-lhs"), el.getAttribute("data-rhs")), el, { displayMode: true, throwOnError: false });
          } catch (_) {
            el.textContent = `${el.getAttribute("data-lhs")} = ${el.getAttribute("data-rhs")}`;
          }
        });
        root.querySelectorAll(".scratch-katex[data-tex]").forEach(el => {
          try {
            katex.render(el.getAttribute("data-tex") || "", el, { displayMode: true, throwOnError: false });
          } catch (_) {
            el.textContent = el.getAttribute("data-tex") || "";
          }
        });
      }
      if (window.renderMathInElement) {
        try {
          renderMathInElement(root, {
            delimiters: [
              { left: "$$", right: "$$", display: true },
              { left: "$", right: "$", display: false },
              { left: "\\(", right: "\\)", display: false },
              { left: "\\[", right: "\\]", display: true }
            ],
            throwOnError: false
          });
        } catch (_) {}
      }
    }

    function buildWatermarkHtml(watermarkText) {
      const txt = watermarkText || "UNIQUE TO LAWRENCE · ORIGINAL";
      return `
        <div class="lawrence-watermark" aria-hidden="true">
          <div class="lawrence-watermark-stamp">★ ${esc(txt)}</div>
          <div class="lawrence-watermark-seal">★ LAWRENCE ORIGINAL · VERIFIED</div>
        </div>`;
    }

    function renderHeaderStats() {
      const cat = catalogData || {};
      const tot = Number(cat.total_lessons || (cat.chapters || []).length || 0);
      const uniq = Number(cat.unique_lessons || (cat.chapters || []).filter(c => c.is_lawrence_unique).length || 0);
      const probs = Number(cat.total_problems || 0);
      document.getElementById("statsBar").innerHTML = `
        <span class="stat-pill"><strong>${tot}</strong> Chapters</span>
        <span class="stat-pill gold" id="uniqueHeaderPill" style="cursor:pointer;">★ ${uniq} Unique to Lawrence</span>
        <span class="stat-pill"><strong>${probs}</strong> Practice Problems</span>`;
      const up = document.getElementById("uniqueHeaderPill");
      if (up) {
        up.addEventListener("click", () => {
          const cb = document.getElementById("uniqueOnlyFilter");
          cb.checked = !cb.checked;
          renderSyllabus();
        });
      }

      const sel = document.getElementById("partFilter");
      const seen = new Set();
      const opts = ['<option value="">All Parts</option>'];
      (cat.chapters || []).forEach(ch => {
        const k = `${ch.part_num}|${ch.part_title}`;
        if (!seen.has(k)) {
          seen.add(k);
          opts.push(`<option value="${esc(ch.part_num)}">${esc(ch.part_title)}</option>`);
        }
      });
      sel.innerHTML = opts.join("");

      const hubSel = document.getElementById("hubFilter");
      if (hubSel) {
        const prevHub = hubSel.value;
        const hubs = (cat.subject_hubs || []);
        const hubCounts = {};
        (cat.chapters || []).forEach(ch => (ch.lessons || []).forEach(les => {
          const hid = les.subject_hub || ch.subject_hub || "physics_foundations";
          hubCounts[hid] = (hubCounts[hid] || 0) + 1;
        }));
        const hOpts = ['<option value="">All Subjects</option>'];
        hubs.forEach(h => {
          const cnt = hubCounts[h.id] || 0;
          if (cnt > 0) hOpts.push(`<option value="${esc(h.id)}">${esc(h.icon || "")} ${esc(h.label)} (${cnt})</option>`);
        });
        hubSel.innerHTML = hOpts.join("");
        if (prevHub) hubSel.value = prevHub;
      }
    }

    function renderSyllabusCard(les, showSubgroup = false) {
      const isUniq = Boolean(les.is_lawrence_unique);
      const isAct = activeLessonId === les.id ? " active" : "";
      const dispTitle = les.display_title || les.title;
      const g3 = (les.gate3_passed || (les.knowledge_verification && les.knowledge_verification.passed))
        ? `<span class="badge-lawrence-sub" style="border-color:rgba(63,185,80,0.45);color:#bbf7d0;">Gate-3 ✓</span>`
        : "";
      const btag = les.bridge_tag ? `<span class="badge-lawrence-sub">${esc(les.bridge_tag)}</span>` : "";
      const otag = les.origin_tag ? `<span class="badge-lawrence-sub">${esc(les.origin_tag)}</span>` : "";
      const badge = (isUniq || g3)
        ? `<div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:4px;">${isUniq ? `<span class="badge-lawrence-unique">★ UNIQUE TO LAWRENCE</span>` : ""}${btag || (showSubgroup ? "" : otag)}${g3}</div>`
        : "";
      return `
        <div class="chap-card${isUniq ? " lawrence-unique" : ""}${isAct}" onclick="selectLesson('${esc(les.id)}')">
          ${badge}
          <div class="chap-title">${esc(dispTitle)}</div>
          <div class="chap-meta">
            <span style="text-transform:uppercase;">${esc(les.level || "undergrad")} · Critic ${Number(les.critic_score || 0)}/100</span>
            <span>${Number(les.problems_total || 0)} probs</span>
          </div>
        </div>`;
    }

    function renderSyllabus() {
      const q = (document.getElementById("searchInput").value || "").trim().toLowerCase();
      const hubVal = (document.getElementById("hubFilter") && document.getElementById("hubFilter").value) || "";
      const partVal = document.getElementById("partFilter").value;
      const uniqOnly = document.getElementById("uniqueOnlyFilter").checked;
      const chapters = (catalogData && catalogData.chapters) || [];
      const byPart = {};

      chapters.forEach(ch => {
        if (partVal !== "" && String(ch.part_num) !== String(partVal)) return;
        const matched = (ch.lessons || []).filter(les => {
          const hid = les.subject_hub || ch.subject_hub || "physics_foundations";
          if (hubVal && hid !== hubVal) return false;
          if (uniqOnly && !les.is_lawrence_unique) return false;
          if (!q) return true;
          const hay = `${ch.part_title} ${ch.title} ${les.title} ${les.display_title || ""} ${les.math_group || ""} ${les.subject_hub_label || ""} ${les.origin_tag || ""}`.toLowerCase();
          return hay.includes(q);
        });
        if (!matched.length) return;
        const k = `${ch.part_num}|${ch.part_title}`;
        if (!byPart[k]) byPart[k] = [];
        byPart[k].push({ ch, matched });
      });

      const rank = n => (n === 0 ? 0 : n === 14 ? 0.5 : n === 6 ? 999 : n);
      const keys = Object.keys(byPart).sort((a, b) => rank(Number(a.split("|")[0])) - rank(Number(b.split("|")[0])));
      const box = document.getElementById("syllabusBox");
      if (!keys.length) {
        box.innerHTML = `<div style="color:var(--muted);font-size:0.85rem;">No chapters match that filter.</div>`;
        return;
      }
      box.innerHTML = keys.map(k => {
        const [pNumStr, pTitle] = k.split("|");
        const pNum = Number(pNumStr);
        if (pNum === 13) {
          const groups = {};
          byPart[k].forEach(({ ch, matched }) => matched.forEach(les => {
            const g = les.math_group || "Formal Bridges & Proof Synthesis";
            if (!groups[g]) groups[g] = [];
            groups[g].push(les);
          }));
          const gKeys = Object.keys(groups).sort();
          const groupedHtml = gKeys.map((gName, idx) => {
            const list = groups[gName];
            const hasActive = list.some(l => l.id === activeLessonId);
            const openAttr = (q || hubVal || hasActive || idx === 0) ? " open" : "";
            return `<details${openAttr} style="margin:0.35rem 0 0.55rem;">
              <summary style="cursor:pointer;font-size:0.77rem;font-weight:700;color:#fde68a;padding:0.32rem 0.4rem;border-radius:7px;background:rgba(251,191,36,0.07);border:1px solid rgba(251,191,36,0.22);margin-bottom:0.35rem;">${esc(gName)} (${list.length})</summary>
              ${list.map(les => renderSyllabusCard(les, true)).join("")}
            </details>`;
          }).join("");
          return `<div class="part-heading">${esc(pTitle)}</div>${groupedHtml}`;
        }
        const cards = byPart[k].map(({ matched }) => matched.map(les => renderSyllabusCard(les, false)).join("")).join("");
        return `<div class="part-heading">${esc(pTitle)}</div>${cards}`;
      }).join("");
    }

    function renderLesson(les) {
      const reader = document.getElementById("lessonReader");
      if (!les) {
        reader.innerHTML = `<div class="card">Lesson is still loading from textbook_data.json...</div>`;
        return;
      }
      const isUniq = Boolean(les.is_lawrence_unique);
      const wmClass = isUniq ? " lawrence-watermarked" : "";
      const wmHtml = isUniq ? buildWatermarkHtml(les.watermark_text) : "";
      const uniqBadges = isUniq
        ? `<span class="badge-lawrence-unique">★ UNIQUE TO LAWRENCE</span>${les.origin_tag ? `<span class="badge-lawrence-sub">${esc(les.origin_tag)}</span>` : ""}`
        : "";
      const sec = les.sections || {};
      const refs = (les.source_refs || []).map(r => `<span class="pill sky">${esc(r)}</span>`).join(" ");
      const eqsHtml = (les.equations || []).map(eq => `
        <div class="eqn-banner">
          <div class="eqn-katex" data-lhs="${esc(eq.lhs)}" data-rhs="${esc(eq.rhs)}"></div>
          <div class="eqn-sympy">SymPy Canonical: ${esc(eq.lhs)} = ${esc(eq.rhs)}</div>
        </div>`).join("");
      const varsHtml = (sec.variables || []).map(v => `
        <tr>
          <td><code>${esc(v.symbol)}</code></td>
          <td><span class="pill sky">${esc(v.units)}</span></td>
          <td>${esc(v.meaning)}</td>
        </tr>`).join("");
      const derivHtml = (sec.derivation_steps || []).map(s => `<li>${esc(s)}</li>`).join("");
      const we = sec.worked_example || {};
      const weSteps = (we.scratch_steps || []).map(st => `
        <div class="scratch-step">
          <div class="scratch-step-note">Step ${Number(st.step || 1)}: ${esc(st.note || "")}</div>
          <div class="scratch-katex" data-tex="${esc(st.latex || "")}"></div>
        </div>`).join("");
      const probsHtml = (les.problems || []).map((pr, idx) => {
        const pSteps = (pr.scratch_steps || []).map(st => `
          <div class="scratch-step">
            <div class="scratch-step-note">Step ${Number(st.step || 1)}: ${esc(st.note || "")}</div>
            <div class="scratch-katex" data-tex="${esc(st.latex || "")}"></div>
          </div>`).join("");
        return `
          <div class="prob-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
              <strong>Practice Problem ${idx + 1} (${esc(pr.problem_type || "numeric")})</strong>
              <span class="pill">Difficulty ${Number(pr.difficulty || 1)}/3</span>
            </div>
            <p style="margin:0.45rem 0 0;font-size:0.92rem;">${esc(pr.prompt || "")}</p>
            <div class="prob-row">
              <input type="text" id="ans_${esc(pr.id)}" placeholder="${pr.problem_type === 'numeric' ? 'Numeric value (e.g. 6.17e-9)' : 'Your answer'}" style="flex:1;min-width:180px;" />
              <button type="button" class="btn primary" onclick="checkLocalProb('${esc(pr.id)}')">Check</button>
              <button type="button" class="btn" onclick="toggleBox('hint_${esc(pr.id)}')">Hint</button>
              <button type="button" class="btn" onclick="toggleBox('sol_${esc(pr.id)}')">Solution</button>
            </div>
            <div id="fb_${esc(pr.id)}" style="margin-top:0.4rem;font-size:0.84rem;"></div>
            <div id="hint_${esc(pr.id)}" class="callout-amber" style="display:none;margin-top:0.5rem;">
              <strong>Hint:</strong> ${esc(pr.hint || "")}<br>
              <span style="color:var(--coral);">Common Pitfall:</span> ${esc(pr.common_pitfall || "")}
            </div>
            <div id="sol_${esc(pr.id)}" style="display:none;margin-top:0.6rem;">
              ${pr.answer_value !== undefined && pr.answer_value !== null ? `<div style="font-size:0.84rem;">Verified Answer: <strong style="color:var(--green);">${esc(pr.answer_value)} ${esc(pr.expected_units || "")}</strong></div>` : ""}
              ${pSteps ? `<div class="scratch-sheet">${pSteps}</div>` : ""}
              ${pr.solution_python ? `<pre class="py-box">${esc(pr.solution_python)}</pre>` : ""}
            </div>
          </div>`;
      }).join("");

      reader.innerHTML = `
        <div class="card hero-card${wmClass}">
          ${wmHtml}
          <div class="wm-inner">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <span style="color:var(--muted);font-size:0.82rem;">${esc(les.part_title)} · <strong style="color:var(--accent);text-transform:uppercase;">${esc(les.level)}</strong></span>
              <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
                ${les.subject_hub_label ? `<span class="pill sky">${esc(les.subject_hub_icon || "")} ${esc(les.subject_hub_label)}</span>` : ""}
                ${uniqBadges}
                <span class="pill emerald">Gate-1 Verified ✓</span>
                <span class="pill sky">Critic ${Number(les.critic_score || 0)}/100</span>
                ${(les.knowledge_verification && les.knowledge_verification.passed) ? `<span class="pill emerald">Gate-3 Mastery ${Number(les.knowledge_verification.mastery_score || 0)}/100 ✓</span>` : ""}
                <a class="btn" href="./classroom.html#lesson-${encodeURIComponent(les.id)}" style="text-decoration:none;border-color:rgba(74,222,128,0.45);color:#bbf7d0;">🎓 Practice in Classroom ↗</a>
                ${les.subject_hub ? `<a class="btn" href="./index.html#hub-${encodeURIComponent(les.subject_hub)}" style="text-decoration:none;">🔬 Related Dispatches ↗</a>` : ""}
                <button type="button" class="btn" onclick="copyLessonLink('${esc(les.id)}')">Copy Link</button>
              </div>
            </div>
            <h2 class="hero-title">${esc(les.title)}</h2>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">${refs || `<span class="pill">Canon Grounded</span>`}</div>
            ${eqsHtml}
          </div>
        </div>

        <div class="card${wmClass}">
          ${wmHtml}
          <div class="wm-inner">
            <h3 class="sec-label">1. Core Physical Intuition</h3>
            <div style="font-size:0.94rem;">${esc(sec.intuition || "")}</div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card${wmClass}">
            ${wmHtml}
            <div class="wm-inner">
              <h3 class="sec-label">2. Variables &amp; SI Units</h3>
              <table class="vars-table">
                <thead><tr><th>Symbol</th><th>SI Unit</th><th>Meaning</th></tr></thead>
                <tbody>${varsHtml || `<tr><td colspan="3" style="color:var(--muted);">None listed</td></tr>`}</tbody>
              </table>
            </div>
          </div>
          <div class="card${wmClass}">
            ${wmHtml}
            <div class="wm-inner" style="display:flex;flex-direction:column;gap:0.75rem;">
              <div class="callout-amber">
                <strong style="color:var(--gold);">3. Regime &amp; Breakdown Limits</strong>
                <div style="margin-top:4px;">${esc(sec.regime_limits || "")}</div>
              </div>
              <div class="callout-emerald">
                <strong style="color:var(--green);">5. Real Universe &amp; Lab Anchor</strong>
                <div style="margin-top:4px;">${esc(sec.universe_anchor || "")}</div>
              </div>
            </div>
          </div>
        </div>

        <div class="card${wmClass}">
          ${wmHtml}
          <div class="wm-inner">
            <h3 class="sec-label">4. First-Principles Derivation</h3>
            <ol class="deriv-list">${derivHtml}</ol>
          </div>
        </div>

        <div class="card${wmClass}">
          ${wmHtml}
          <div class="wm-inner">
            <h3 class="sec-label">
              <span>6. Worked Example · Ruled Scratch Paper</span>
              ${we.answer_value !== undefined && we.answer_value !== null ? `<span class="pill emerald">Python Verified: ${esc(Number(we.answer_value).toExponential(4))} ${esc(we.answer_units || "")}</span>` : ""}
            </h3>
            <p style="margin:0 0 0.4rem;font-size:0.93rem;">${esc(we.prompt || "")}</p>
            ${weSteps ? `<div class="scratch-sheet">${weSteps}</div>` : ""}
            ${we.solution_python ? `<details style="margin-top:0.65rem;"><summary style="cursor:pointer;font-size:0.8rem;color:var(--accent);">View Python Verification Script</summary><pre class="py-box">${esc(we.solution_python)}</pre></details>` : ""}
          </div>
        </div>

        <div class="card${wmClass}">
          ${wmHtml}
          <div class="wm-inner">
            <h3 class="sec-label">
              <span>7. Practice Problem Lab</span>
              <span class="pill">${(les.problems || []).length} Verified Problems</span>
            </h3>
            ${probsHtml || `<div style="color:var(--muted);">No practice problems attached.</div>`}
          </div>
        </div>
      `;
      renderKaTeX(reader);
    }

    window.toggleBox = function(id) {
      const el = document.getElementById(id);
      if (el) el.style.display = el.style.display === "none" ? "block" : "none";
    };

    window.checkLocalProb = function(probId) {
      const les = lessonMap[activeLessonId];
      const pr = les && (les.problems || []).find(p => p.id === probId);
      const fb = document.getElementById(`fb_${probId}`);
      const valRaw = (document.getElementById(`ans_${probId}`).value || "").trim();
      if (!pr || !fb) return;
      if (pr.problem_type === "numeric" && pr.answer_value != null) {
        const m = valRaw.replace(/,/g, "").match(/[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?/);
        if (!m) {
          fb.innerHTML = `<span style="color:var(--coral);">Enter a numeric value (scientific notation supported).</span>`;
          return;
        }
        const guess = Number(m[0]);
        const exact = Number(pr.answer_value);
        const rel = Math.abs(guess - exact) / Math.max(1e-30, Math.abs(exact));
        if (rel <= 0.03) {
          fb.innerHTML = `<span style="color:var(--green);font-weight:700;">Correct! Within ${(rel * 100).toFixed(2)}% of verified truth (${esc(exact)} ${esc(pr.expected_units || "")}).</span>`;
        } else {
          fb.innerHTML = `<span style="color:var(--coral);">Not quite (${(rel * 100).toFixed(1)}% off). Open Hint or Solution to compare steps.</span>`;
        }
      } else {
        toggleBox(`sol_${probId}`);
      }
    };

    window.copyLessonLink = async function(lessonId) {
      const url = `https://sidequestai.org/textbook.html#lesson-${encodeURIComponent(lessonId)}`;
      try { await navigator.clipboard.writeText(url); } catch (_) {}
    };

    window.selectLesson = function(lessonId) {
      activeLessonId = lessonId;
      history.replaceState(null, "", `#lesson-${encodeURIComponent(lessonId)}`);
      renderSyllabus();
      renderLesson(lessonMap[lessonId]);
    };

    function getFilteredChapters() {
      const hubVal = (document.getElementById("hubFilter") && document.getElementById("hubFilter").value) || "";
      const chs = (catalogData && catalogData.chapters) || [];
      return hubVal
        ? chs.filter(ch => (ch.lessons || []).some(l => (l.subject_hub || ch.subject_hub || "physics_foundations") === hubVal))
        : chs;
    }

    function applyUrlHubAndPickInitial() {
      const hubSel = document.getElementById("hubFilter");
      const mHub = window.location.hash.match(/^#hub=?(?:[-:]?)([a-z0-9_]+)$/i);
      const qs = new URLSearchParams(window.location.search || "");
      const reqHub = (mHub && mHub[1]) ? mHub[1] : (qs.get("hub") || "").trim();
      if (hubSel && reqHub) hubSel.value = reqHub;

      const m = window.location.hash.match(/^#lesson-(.+)$/);
      if (m && m[1]) {
        const dec = decodeURIComponent(m[1]);
        if (lessonMap[dec]) return dec;
      }
      const chs = getFilteredChapters();
      for (const ch of chs) {
        if (ch.is_lawrence_unique && ch.lessons && ch.lessons.length) return ch.lessons[0].id;
      }
      for (const ch of chs) {
        if (ch.lessons && ch.lessons.length) return ch.lessons[0].id;
      }
      return null;
    }

    async function init() {
      renderHeaderStats();
      activeLessonId = applyUrlHubAndPickInitial();
      renderSyllabus();
      if (activeLessonId) renderLesson(lessonMap[activeLessonId]);

      try {
        const res = await fetch("./textbook_data.json");
        if (res.ok) {
          const full = await res.json();
          if (full && full.catalog) catalogData = full.catalog;
          if (full && full.lessons) lessonMap = Object.assign(lessonMap, full.lessons);
          renderHeaderStats();
          activeLessonId = applyUrlHubAndPickInitial() || activeLessonId;
          renderSyllabus();
          if (activeLessonId) renderLesson(lessonMap[activeLessonId]);
        }
      } catch (_) {}
    }

    document.getElementById("searchInput").addEventListener("input", renderSyllabus);
    if (document.getElementById("hubFilter")) {
      document.getElementById("hubFilter").addEventListener("change", () => {
        renderSyllabus();
        const chs = getFilteredChapters();
        const curStillShown = chs.some(c => (c.lessons || []).some(l => l.id === activeLessonId));
        if (!curStillShown && chs.length && chs[0].lessons && chs[0].lessons.length) {
          selectLesson(chs[0].lessons[0].id);
        }
      });
    }
    document.getElementById("partFilter").addEventListener("change", renderSyllabus);
    document.getElementById("uniqueOnlyFilter").addEventListener("change", renderSyllabus);
    document.getElementById("clearFilterBtn").addEventListener("click", () => {
      document.getElementById("searchInput").value = "";
      if (document.getElementById("hubFilter")) document.getElementById("hubFilter").value = "";
      document.getElementById("partFilter").value = "";
      document.getElementById("uniqueOnlyFilter").checked = false;
      renderSyllabus();
    });
    window.addEventListener("hashchange", () => {
      const m = window.location.hash.match(/^#lesson-(.+)$/);
      if (m && m[1]) {
        const lid = decodeURIComponent(m[1]);
        if (lessonMap[lid]) selectLesson(lid);
        return;
      }
      const next = applyUrlHubAndPickInitial();
      renderSyllabus();
      if (next && lessonMap[next]) selectLesson(next);
    });
    window.addEventListener("DOMContentLoaded", init);
  </script>
</body>
</html>
"""


_DEPLOY_LOCK = globals().get("_DEPLOY_LOCK") or threading.Lock()


CLASSROOM_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>SideQuestAI — Lawrence's Classroom (Local Ollama Scheduled)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,500&family=JetBrains+Mono:wght@400;600&display=swap" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>
    :root {
      --bg: #070c17;
      --surface: #0f172a;
      --surface-2: #16223b;
      --border: #24324d;
      --text: #eef3fb;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #4ade80;
      --gold: #fbbf24;
      --coral: #fb7185;
      --violet: #c084fc;
      --serif: "Newsreader", Georgia, "Times New Roman", serif;
      --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --mono: "JetBrains Mono", Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(circle at top right, #13213e 0%, var(--bg) 52%);
      color: var(--text);
      line-height: 1.55;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: rgba(11, 18, 32, 0.96);
      padding: 1rem 1.25rem;
    }
    .container { max-width: 1480px; margin: 0 auto; }
    .masthead-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.74rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      padding-bottom: 0.55rem;
      margin-bottom: 0.7rem;
      border-bottom: 1px solid var(--border);
      gap: 0.5rem;
      flex-wrap: wrap;
    }
    .site-nav { display: flex; gap: 0.55rem; flex-wrap: wrap; margin-bottom: 0.8rem; align-items: center; }
    .nav-btn {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      text-decoration: none;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 9px;
      padding: 0.42rem 0.82rem;
      font-size: 0.85rem;
      font-weight: 600;
    }
    .nav-btn.active { border-color: var(--green); background: rgba(74, 222, 128, 0.14); color: #bbf7d0; }
    .header-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 0.9rem; }
    h1 { margin: 0; font-family: var(--serif); font-size: 2rem; line-height: 1.1; }
    .subtitle { margin: 0.25rem 0 0; color: var(--muted); font-size: 0.9rem; }
    .bridge-bar {
      margin-top: 0.85rem;
      padding: 0.65rem 0.85rem;
      border-radius: 10px;
      border: 1px solid rgba(56, 189, 248, 0.35);
      background: rgba(15, 23, 42, 0.88);
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      align-items: center;
      justify-content: space-between;
    }
    .bridge-group { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
      border-radius: 999px;
      padding: 0.22rem 0.68rem;
      font-size: 0.78rem;
      font-weight: 700;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
    }
    .pill.sky { border-color: rgba(56, 189, 248, 0.5); color: #bae6fd; background: rgba(56, 189, 248, 0.12); }
    .pill.green { border-color: rgba(74, 222, 128, 0.5); color: #bbf7d0; background: rgba(74, 222, 128, 0.12); }
    .pill.gold { border-color: rgba(251, 191, 36, 0.55); color: #fef08a; background: rgba(251, 191, 36, 0.14); }
    .pill.violet { border-color: rgba(192, 132, 252, 0.5); color: #e9d5ff; background: rgba(192, 132, 252, 0.12); }
    .pill.coral { border-color: rgba(251, 113, 133, 0.5); color: #fecdd3; background: rgba(251, 113, 133, 0.12); }
    input[type="text"], input[type="search"], input[type="url"], select, textarea {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0.44rem 0.7rem;
      font-size: 0.85rem;
      font-family: inherit;
    }
    button.btn {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0.42rem 0.78rem;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.btn:hover { border-color: var(--accent); }
    button.btn.primary { background: rgba(56, 189, 248, 0.18); border-color: rgba(56, 189, 248, 0.6); color: #e0f2fe; }
    button.btn.emerald { background: rgba(74, 222, 128, 0.16); border-color: rgba(74, 222, 128, 0.55); color: #dcfce7; }
    button.btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .workspace {
      max-width: 1480px;
      margin: 0 auto;
      padding: 1rem 1.25rem 2.5rem;
      display: grid;
      grid-template-columns: 300px minmax(0, 1fr) 365px;
      gap: 1rem;
      align-items: start;
    }
    @media (max-width: 1180px) {
      .workspace { grid-template-columns: 1fr; }
    }
    .panel {
      background: rgba(15, 23, 42, 0.94);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 0.95rem;
    }
    .sidebar { position: sticky; top: 0.85rem; max-height: calc(100vh - 1.7rem); overflow-y: auto; }
    .tutor-panel {
      position: sticky;
      top: 0.85rem;
      height: calc(100vh - 1.7rem);
      min-height: 540px;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
      padding: 0.85rem;
    }
    @media (max-width: 1180px) {
      .sidebar, .tutor-panel { position: static; max-height: none; height: 640px; }
    }
    .lesson-item {
      padding: 0.52rem 0.62rem;
      border-radius: 9px;
      border: 1px solid transparent;
      cursor: pointer;
      margin-bottom: 0.35rem;
      background: rgba(21, 33, 58, 0.45);
    }
    .lesson-item:hover { border-color: var(--border); background: var(--surface-2); }
    .lesson-item.active { border-color: var(--accent); background: rgba(56, 189, 248, 0.14); }
    .lesson-item-title { font-size: 0.84rem; font-weight: 700; color: var(--text); }
    .lesson-item-meta { font-size: 0.72rem; color: var(--muted); display: flex; gap: 0.4rem; flex-wrap: wrap; margin-top: 0.2rem; }
    .badge-unique {
      display: inline-block;
      font-size: 0.68rem;
      font-weight: 800;
      padding: 1px 6px;
      border-radius: 999px;
      border: 1px solid rgba(251, 191, 36, 0.6);
      background: rgba(251, 191, 36, 0.16);
      color: #fde68a;
    }
    .tabs-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.55rem 0; }
    .tab-btn {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--muted);
      border-radius: 8px;
      padding: 0.32rem 0.68rem;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: rgba(56, 189, 248, 0.18); border-color: var(--accent); color: #e0f2fe; }
    .card {
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid var(--border);
      border-radius: 13px;
      padding: 1rem;
      margin-bottom: 0.9rem;
    }
    .card-hdr { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.65rem; flex-wrap: wrap; margin-bottom: 0.55rem; }
    .card h2 { margin: 0; font-size: 1.05rem; }
    .sub { font-size: 0.8rem; color: var(--muted); }
    .primer-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.55rem; margin-top: 0.55rem; }
    .primer-item {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.55rem 0.7rem;
      font-size: 0.8rem;
    }
    .eq-box {
      background: #091020;
      border: 1px solid #233353;
      border-radius: 10px;
      padding: 0.72rem 0.9rem;
      margin-bottom: 0.55rem;
    }
    .var-chip {
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      margin: 0.2rem 0.28rem 0 0;
      padding: 0.2rem 0.56rem;
      border-radius: 999px;
      border: 1px solid rgba(56, 189, 248, 0.35);
      background: rgba(56, 189, 248, 0.09);
      color: #bae6fd;
      font-size: 0.75rem;
      cursor: pointer;
      transition: all 0.14s ease;
    }
    .var-chip:hover {
      border-color: var(--green);
      background: rgba(74, 222, 128, 0.16);
      color: #fff;
    }
    canvas#visualCanvas {
      width: 100%;
      height: 310px;
      background: #060b16;
      border: 1px solid var(--border);
      border-radius: 10px;
      display: block;
    }
    .ruled-paper {
      background-color: #0b1322;
      background-image:
        linear-gradient(90deg, transparent 36px, rgba(244, 63, 94, 0.34) 36px, rgba(244, 63, 94, 0.34) 38px, transparent 38px),
        repeating-linear-gradient(180deg, transparent 0, transparent 28px, rgba(56, 189, 248, 0.09) 28px, rgba(56, 189, 248, 0.09) 29px);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.8rem 0.85rem 0.8rem 3.1rem;
    }
    .scratch-row { padding: 0.55rem 0; border-bottom: 1px dashed rgba(148, 163, 184, 0.2); }
    .scratch-row:last-child { border-bottom: none; }
    .prob-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.78rem;
      margin-bottom: 0.65rem;
    }
    .chat-hdr-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.45rem;
      padding-bottom: 0.45rem;
      border-bottom: 1px solid rgba(148, 163, 184, 0.15);
    }
    .chat-log {
      flex: 1 1 auto;
      min-height: 240px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 0.6rem;
      background: rgba(7, 12, 24, 0.62);
      border: 1px solid rgba(148, 163, 184, 0.12);
      border-radius: 12px;
      padding: 0.7rem;
    }
    .msg {
      padding: 0.55rem 0.78rem;
      border-radius: 14px;
      font-size: 0.83rem;
      line-height: 1.5;
      max-width: 88%;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .msg.user {
      align-self: flex-end;
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(37, 99, 235, 0.2));
      border: 1px solid rgba(56, 189, 248, 0.38);
      border-bottom-right-radius: 4px;
      color: #f0f9ff;
    }
    .msg.assistant {
      align-self: flex-start;
      background: rgba(17, 27, 48, 0.9);
      border: 1px solid rgba(148, 163, 184, 0.18);
      border-left: 3px solid var(--green);
      border-bottom-left-radius: 4px;
    }
    .chat-chips-row {
      display: flex;
      gap: 0.35rem;
      overflow-x: auto;
      white-space: nowrap;
      scrollbar-width: none;
    }
    .chat-chips-row::-webkit-scrollbar { display: none; }
    .chat-var-bar {
      display: flex;
      align-items: center;
      gap: 0.35rem;
      flex-wrap: wrap;
      max-height: 58px;
      overflow-y: auto;
    }
    .chat-var-btn {
      display: inline-flex;
      align-items: center;
      gap: 3px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 600;
      background: rgba(74, 222, 128, 0.11);
      border: 1px solid rgba(74, 222, 128, 0.35);
      color: #bbf7d0;
      cursor: pointer;
    }
    .chat-var-btn:hover { background: rgba(74, 222, 128, 0.24); border-color: var(--green); color: #fff; }
    .chat-var-btn.flash { background: rgba(56, 189, 248, 0.35); border-color: var(--accent); }
    .chat-input-shell {
      display: flex;
      flex-direction: column;
      background: #070d1a;
      border: 1px solid rgba(148, 163, 184, 0.28);
      border-radius: 14px;
      padding: 0.42rem 0.55rem;
    }
    .chat-input-shell:focus-within { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.14); }
    .chat-input-shell textarea {
      width: 100%;
      border: none !important;
      background: transparent !important;
      padding: 0.15rem 0.2rem;
      resize: none;
      font-size: 0.84rem;
      color: var(--text);
    }
    .chat-input-shell textarea:focus { outline: none; }
    .chat-input-actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-top: 0.3rem;
      margin-top: 0.15rem;
      border-top: 1px solid rgba(148, 163, 184, 0.1);
    }
    .queue-box {
      background: #080f1d;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.5rem 0.65rem;
      max-height: 145px;
      overflow-y: auto;
      font-size: 0.74rem;
    }
    .queue-box.hidden { display: none; }
    .queue-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.4rem;
      padding: 0.25rem 0;
      border-bottom: 1px solid rgba(36, 50, 77, 0.55);
    }
    .queue-row:last-child { border-bottom: none; }
    .toast {
      position: fixed;
      bottom: 18px;
      right: 18px;
      background: #0f172a;
      border: 1px solid var(--green);
      color: var(--text);
      padding: 0.55rem 0.9rem;
      border-radius: 10px;
      font-size: 0.82rem;
      display: none;
      z-index: 9999;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    }
    .watermark-banner {
      border: 1px dashed rgba(251, 191, 36, 0.55);
      background: rgba(251, 191, 36, 0.08);
      color: #fde68a;
      border-radius: 8px;
      padding: 0.38rem 0.7rem;
      font-size: 0.75rem;
      font-weight: 700;
      margin-bottom: 0.6rem;
      letter-spacing: 0.04em;
    }
    html, body { overflow-x: clip; }
    .mobile-bottom-nav { display: none; }
    @media (max-width: 900px) {
      body { padding-bottom: calc(68px + env(safe-area-inset-bottom, 0px)); }
      header { padding: 0.7rem 0.85rem; }
      .masthead-bar { display: none; }
      h1 { font-size: 1.35rem; }
      .subtitle { font-size: 0.82rem; }
      .site-nav { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; margin-bottom: 0.55rem; }
      .site-nav::-webkit-scrollbar { display: none; }
      .nav-btn { flex: 0 0 auto; white-space: nowrap; min-height: 38px; }
      .bridge-bar { padding: 0.55rem 0.65rem; gap: 0.45rem; }
      .bridge-bar input[type="url"] { min-width: 0 !important; width: 100%; }
      .workspace { padding: 0.7rem 0.75rem 1.25rem; gap: 0.75rem; }
      body.m-tab-lesson .sidebar,
      body.m-tab-lesson .tutor-panel { display: none; }
      body.m-tab-lessons .workspace > section,
      body.m-tab-lessons .tutor-panel { display: none; }
      body.m-tab-lessons .sidebar { display: block; height: auto; max-height: none; }
      body.m-tab-chat .sidebar,
      body.m-tab-chat .workspace > section,
      body.m-tab-chat header .subtitle,
      body.m-tab-chat header .bridge-bar { display: none; }
      body.m-tab-chat .tutor-panel {
        display: flex;
        height: calc(100dvh - 195px - env(safe-area-inset-bottom, 0px));
        min-height: 300px;
      }
      .mobile-bottom-nav {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        position: fixed;
        left: 0;
        right: 0;
        bottom: 0;
        z-index: 90;
        padding: 6px 10px calc(6px + env(safe-area-inset-bottom, 0px));
        background: rgba(10, 17, 32, 0.96);
        border-top: 1px solid var(--border);
        backdrop-filter: blur(12px);
      }
      .m-nav-btn {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 2px;
        min-height: 46px;
        border-radius: 10px;
        border: 1px solid transparent;
        background: transparent;
        color: var(--muted);
        font-size: 0.74rem;
        font-weight: 700;
        cursor: pointer;
      }
      .m-nav-btn.active {
        background: rgba(56, 189, 248, 0.18);
        border-color: rgba(56, 189, 248, 0.55);
        color: #f0f9ff;
      }
      .toast { bottom: calc(74px + env(safe-area-inset-bottom, 0px)); left: 12px; right: 12px; text-align: center; }
    }
    @media (max-width: 768px) {
      input[type="text"], input[type="search"], input[type="url"], select, textarea { font-size: 16px; min-height: 40px; }
      button.btn, .tab-btn { min-height: 38px; }
      .tabs-row { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; }
      .tabs-row::-webkit-scrollbar { display: none; }
      .tab-btn { flex: 0 0 auto; white-space: nowrap; }
    }
    @media (max-width: 640px) {
      .card, .panel { padding: 0.78rem; }
      canvas#visualCanvas { height: 235px; touch-action: pan-y; }
      .ruled-paper {
        background-image:
          linear-gradient(90deg, transparent 16px, rgba(244, 63, 94, 0.34) 16px, rgba(244, 63, 94, 0.34) 18px, transparent 18px),
          repeating-linear-gradient(180deg, transparent 0, transparent 28px, rgba(56, 189, 248, 0.09) 28px, rgba(56, 189, 248, 0.09) 29px);
        padding: 0.65rem 0.65rem 0.65rem 1.65rem;
      }
      .primer-grid { grid-template-columns: 1fr; }
      .msg { max-width: 95%; font-size: 0.9rem; }
    }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <div class="masthead-bar">
        <span>SideQuestAI · Lawrence Interactive Classroom</span>
        <span>SymPy Canon + Python Fact-Checked Visuals + Non-Interrupting Ollama Schedule</span>
      </div>
      <nav class="site-nav">
        <a class="nav-btn" href="./index.html">🔬 Science Dispatches</a>
        <a class="nav-btn" href="./textbook.html">📘 Universe Textbook ★</a>
        <a class="nav-btn active" href="./classroom.html">🎓 Lawrence Classroom</a>
      </nav>
      <div class="header-top">
        <div>
          <h1>🎓 Lawrence · The Classroom</h1>
          <p class="subtitle">Multi-level Science &amp; Math lessons, math-terms primers, ruled scratch derivations &amp; scheduled turns strictly on your Ollama of Lawrence</p>
        </div>
        <div class="bridge-group">
          <span id="ollamaLockedPill" class="pill sky">🔒 Ollama: sciencebot-mk5-8b</span>
          <span id="bridgeStatusPill" class="pill gold">⚪ Static Offline Ready</span>
        </div>
      </div>

      <div class="bridge-bar">
        <div class="bridge-group" style="flex:1 1 420px;">
          <strong style="font-size:0.8rem;">Lawrence Ollama Bridge:</strong>
          <input id="bridgeUrlInput" type="url" value="http://127.0.0.1:8000" placeholder="http://127.0.0.1:8000 or https://your-lawrence-tunnel" style="flex:1;min-width:220px;" />
          <button id="connectBridgeBtn" type="button" class="btn primary">🔌 Connect &amp; Sync Queue</button>
        </div>
        <div class="bridge-group">
          <label class="sub" style="display:flex;align-items:center;gap:6px;cursor:pointer;color:#e2e8f0;" title="Every AI request queues cleanly into Lawrence's heartbeat schedule instead of interrupting his active turn">
            <input id="scheduleModeToggle" type="checkbox" checked />
            <span>🗓️ Schedule into Lawrence's Heartbeat (No Interrupt)</span>
          </label>
          <span id="scheduleHeaderSummary" class="sub">Queue idle</span>
        </div>
      </div>
    </div>
  </header>

  <main class="workspace">
    <!-- Left Curriculum Sidebar -->
    <aside class="panel sidebar">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">
        <strong>📚 Curriculum Index</strong>
        <span id="lessonCountPill" class="pill">0 lessons</span>
      </div>
      <input id="lessonSearchInput" type="search" placeholder="Filter lessons, math, physics..." style="width:100%;margin-bottom:0.5rem;" />
      <div class="tabs-row" style="margin-top:0;">
        <button type="button" class="tab-btn active" data-subj="all">All</button>
        <button type="button" class="tab-btn" data-subj="science">🔬 Science</button>
        <button type="button" class="tab-btn" data-subj="math">📐 Math</button>
        <button type="button" class="tab-btn" data-subj="unique">★ Unique</button>
      </div>
      <select id="hubFilterSelect" style="width:100%;margin-bottom:0.45rem;font-size:0.78rem;"><option value="">All Subject Hubs</option></select>
      <div class="tabs-row" id="stageTabsRow" style="margin-top:0;">
        <button type="button" class="tab-btn active" data-stage="0">All Stages (Easy→Hard)</button>
        <button type="button" class="tab-btn" data-stage="1">🟢 S1 Easy</button>
        <button type="button" class="tab-btn" data-stage="2">🟡 S2 Bridges</button>
        <button type="button" class="tab-btn" data-stage="3">🟠 S3 Core</button>
        <button type="button" class="tab-btn" data-stage="4">🟣 S4 Adv</button>
        <button type="button" class="tab-btn" data-stage="5">🔴 S5 Frontier</button>
      </div>
      <div id="lessonListBox">Loading curriculum...</div>
    </aside>

    <!-- Center Classroom Content -->
    <section>
      <div class="card">
        <div class="card-hdr">
          <div>
            <div id="lessonWatermarkBox" class="watermark-banner" style="display:none;"></div>
            <h2 id="lessonTitle">Select a Lesson</h2>
            <div id="lessonMetaSub" class="sub">SymPy Verified</div>
          </div>
          <div style="display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;">
            <button id="prevTrackLessonBtn" type="button" class="btn">◀ Easier Lesson</button>
            <span id="trackProgressPill" class="pill sky">Stage 1 · Step 1</span>
            <button id="nextTrackLessonBtn" type="button" class="btn emerald">Next Harder ▶</button>
            <button id="prevLevelBtn" type="button" class="btn">◀ Prev Edition</button>
            <span id="levelBadgePill" class="pill violet">Page 1 · High School</span>
            <button id="nextLevelBtn" type="button" class="btn">Next Edition ▶</button>
            <a id="openTextbookChapterBtn" class="btn" href="./textbook.html" style="display:none;text-decoration:none;border-color:rgba(251,191,36,0.45);color:#fde68a;">📘 Full Chapter ↗</a>
            <button id="scheduleReEvalBtn" type="button" class="btn primary">🔁 Schedule Lawrence Re-Eval</button>
          </div>
        </div>
        <div class="tabs-row" id="levelTabsRow"></div>
        <div id="levelSummaryBox" style="margin-top:0.55rem;font-size:0.9rem;"></div>
      </div>

      <!-- Math Terms Pre-Lesson Primer -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h2>🧮 Math Terms Primer (Read Before Lesson)</h2>
            <div class="sub">Key notation, variables &amp; units decoded up front</div>
          </div>
        </div>
        <div id="primerBox" class="primer-grid"></div>
      </div>

      <!-- Governing Equations & Variable Hover -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h2>⚖️ Verified Equations &amp; Variable Tooltips</h2>
            <div class="sub">Hover any variable chip below for SI dimensions &amp; physical meaning</div>
          </div>
        </div>
        <div id="equationsBox"></div>
      </div>

      <!-- Dedicated Subject Math Walkthrough -->
      <div class="card" id="lessonMathGuideCard">
        <div class="card-hdr">
          <div>
            <h2>📐 Math for This Subject (Formula Order, Rearrangements &amp; Traps)</h2>
            <div class="sub" id="mathGuideSub">Step-by-step algebra &amp; calculator order so the math never blocks the science</div>
          </div>
          <button id="scheduleMathWalkBtn" type="button" class="btn primary">🧠 Walk Me Through the Math (Ollama)</button>
        </div>
        <div id="mathGuideSkillsBox" style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.55rem;"></div>
        <div id="mathGuideContentBox"></div>
      </div>

      <!-- Fact-Checked Visual Plot Canvas -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h2 id="visualTitle">📊 Fact-Checked Visual Aid</h2>
            <div id="visualSubtitle" class="sub">Python curves + SymPy landmark checks</div>
          </div>
          <span id="visualScorePill" class="pill green">Fact Check</span>
        </div>
        <canvas id="visualCanvas" width="760" height="310"></canvas>
        <div id="visualClaimsBox" class="sub" style="margin-top:0.55rem;"></div>
        <div style="display:flex;gap:0.5rem;margin-top:0.65rem;flex-wrap:wrap;">
          <input id="visualPromptInput" type="text" placeholder="Schedule Lawrence to generate &amp; verify a custom visual curve..." style="flex:1;min-width:220px;" />
          <button id="scheduleVisualBtn" type="button" class="btn emerald">🔬 Schedule Visual (Lawrence Ollama)</button>
        </div>
      </div>

      <!-- 7 Pedagogical Angles -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h2>🧭 7 Teaching Angles</h2>
            <div class="sub">Switch angle cleanly without losing verified math</div>
          </div>
        </div>
        <div class="tabs-row" id="angleTabsRow"></div>
        <div id="angleBodyBox" style="margin-top:0.55rem;font-size:0.9rem;"></div>
      </div>

      <!-- Ruled Scratch Paper -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h2>📝 Ruled Scratch Paper Derivation</h2>
            <div id="scratchPromptSub" class="sub">Worked numerical walkthrough</div>
          </div>
          <div style="display:flex;gap:0.4rem;">
            <button id="stepNextBtn" type="button" class="btn primary">+1 Step</button>
            <button id="stepAllBtn" type="button" class="btn">Reveal All</button>
            <button id="stepResetBtn" type="button" class="btn">Reset</button>
          </div>
        </div>
        <div id="scratchBox" class="ruled-paper"></div>
      </div>

      <!-- Interactive Practice Drills & Guided Graphing Scratch Pad -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h2>🎯 Practice Problems &amp; Guided Graphing Scratch Pad</h2>
            <div class="sub">Numbered scratch paper calculates &amp; graphs live as you type (SymPy via local bridge or built-in offline engine)</div>
          </div>
          <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
            <button id="siteScratchEvalBtn" type="button" class="btn primary" style="font-size:0.74rem;padding:4px 9px;">⚡ Calculate</button>
            <button id="siteScratchClearBtn" type="button" class="btn" style="font-size:0.74rem;padding:4px 9px;">✕ Clear Pad</button>
          </div>
        </div>
        <div id="problemsBox"></div>
        <div id="siteScratchWrap" style="margin-top:0.85rem;border:1px solid rgba(56,189,248,0.28);border-radius:10px;background:rgba(15,23,42,0.72);overflow:hidden;">
          <div id="siteScratchGuideStrip" style="padding:6px 10px;font-size:0.74rem;color:#bae6fd;background:rgba(56,189,248,0.08);border-bottom:1px solid rgba(56,189,248,0.16);display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <span>🧮 Numbered Scratch Calculator · Type variables (`m = 10`, `v = 5`), expressions (`0.5*m*v^2`), or functions (`y = x^2 - 4`)</span>
            <span id="siteScratchModeTag" style="color:#94a3b8;">Offline JS</span>
          </div>
          <div style="display:grid;grid-template-columns:34px 1fr minmax(110px,32%);min-height:132px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:0.82rem;line-height:1.55;">
            <pre id="siteScratchNums" style="margin:0;padding:8px 6px;text-align:right;color:#64748b;background:rgba(2,6,23,0.45);border-right:1px solid rgba(148,163,184,0.14);user-select:none;overflow:hidden;">1</pre>
            <textarea id="siteScratchInput" spellcheck="false" rows="6" placeholder="1) Write values or formulas, one per line&#10;m = 12&#10;a = 3.5&#10;F = m * a&#10;y = x^2 - 4" style="width:100%;height:100%;resize:vertical;border:0;outline:0;background:transparent;color:#f8fafc;padding:8px 10px;font-family:inherit;font-size:inherit;line-height:inherit;"></textarea>
            <pre id="siteScratchVals" style="margin:0;padding:8px 10px;color:#4ade80;background:rgba(2,6,23,0.32);border-left:1px solid rgba(148,163,184,0.14);overflow:hidden;white-space:pre;"></pre>
          </div>
          <div id="siteScratchBar" style="padding:7px 10px;background:rgba(15,23,42,0.92);border-top:1px solid rgba(148,163,184,0.18);cursor:pointer;display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:0.78rem;color:#cbd5e1;" title="Click to expand notes &amp; graphing calculator">
            <span id="siteScratchOneLine" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">💡 Ready — type any equation, variable, or `y = f(x)` to plot &amp; check your work.</span>
            <span id="siteScratchChev" style="color:#38bdf8;font-weight:700;flex-shrink:0;">▾ Notes &amp; Graph</span>
          </div>
          <div id="siteScratchDrawer" style="display:none;padding:10px;border-top:1px solid rgba(148,163,184,0.15);background:rgba(2,6,23,0.55);">
            <div id="siteScratchNotes" style="font-size:0.78rem;color:#cbd5e1;margin-bottom:8px;"></div>
            <canvas id="siteScratchGraph" width="640" height="220" style="display:none;width:100%;height:220px;border-radius:8px;background:#020617;border:1px solid rgba(56,189,248,0.22);"></canvas>
          </div>
        </div>
      </div>
    </section>

    <!-- Right Sticky Scheduled Lawrence Ollama Tutor -->
    <aside class="panel tutor-panel">
      <div class="chat-hdr-bar">
        <div style="display:flex;align-items:center;gap:0.45rem;min-width:0;">
          <span style="width:8px;height:8px;border-radius:999px;background:#4ade80;display:inline-block;flex-shrink:0;"></span>
          <strong style="font-size:0.92rem;white-space:nowrap;">Lawrence</strong>
          <span id="tutorModelSub" class="pill sky" style="font-size:0.68rem;padding:2px 7px;">sciencebot-mk8-8b</span>
        </div>
        <div style="display:flex;gap:0.35rem;align-items:center;flex-shrink:0;">
          <button id="toggleSiteQueueBtn" type="button" class="btn" style="padding:3px 8px;font-size:0.72rem;" title="Show/hide scheduled Lawrence queue">🗓️ Queue</button>
          <button id="clearSiteChatBtn" type="button" class="btn" style="padding:3px 8px;font-size:0.72rem;" title="Clear messages">✕ Clear</button>
        </div>
      </div>

      <div id="siteQueueDrawer" class="queue-box hidden">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
          <strong style="font-size:0.74rem;">🗓️ Scheduled Queue (Local Ollama)</strong>
          <button id="refreshQueueBtn" type="button" class="btn" style="padding:2px 7px;font-size:0.69rem;">↻ Refresh</button>
        </div>
        <div id="scheduleQueueList" class="sub">Connect bridge to view live Lawrence schedule queue.</div>
      </div>

      <div id="chatLog" class="chat-log"></div>

      <div class="chat-chips-row">
        <button type="button" class="tab-btn" style="flex-shrink:0;" onclick="scheduleQuickPrompt('Give me a crystal-clear intuition and analogy for this visual curve.')">Intuition</button>
        <button type="button" class="tab-btn" style="flex-shrink:0;" onclick="scheduleQuickPrompt('Quiz me Socratic-style with one quick question before giving the answer.')">Quiz Me</button>
        <button type="button" class="tab-btn" style="flex-shrink:0;" onclick="scheduleQuickPrompt('Walk through the scratch-paper unit cancellations step by step.')">Units</button>
        <button type="button" class="tab-btn" style="flex-shrink:0;" onclick="scheduleQuickPrompt('What misconception or Feynman trap do people make here?')">Common Trap</button>
      </div>

      <div id="chatVarBar" class="chat-var-bar" aria-label="Click a variable button to insert into chat with Lawrence"></div>

      <div class="chat-input-shell">
        <textarea id="chatInput" rows="2" placeholder="Ask Lawrence (click any + variable pill above to add it)..."></textarea>
        <div class="chat-input-actions">
          <span class="sub" style="font-size:0.7rem;">Queued cleanly · No interrupt</span>
          <button id="scheduleAskBtn" type="button" class="btn primary" style="border-radius:999px;padding:4px 13px;">Schedule ↑</button>
        </div>
      </div>
    </aside>
  </main>

  <div id="varTooltipBox" style="position:fixed;display:none;z-index:9998;max-width:300px;background:#0f172a;border:1px solid #38bdf8;border-radius:10px;padding:0.55rem 0.72rem;font-size:0.78rem;box-shadow:0 12px 28px rgba(0,0,0,0.55);pointer-events:none;"></div>
  <div id="toast" class="toast"></div>

  <script>
    const EMBEDDED_CLASSROOM = __EMBEDDED_CLASSROOM__;
    let fullData = EMBEDDED_CLASSROOM || { master_pages: [], lessons: {}, academic_levels: [], teaching_modes: [] };
    let lessonBundles = Object.assign({}, fullData.lessons || {});
    let activeLessonId = (fullData.master_pages && fullData.master_pages[0] && fullData.master_pages[0].id) || "";
    let activeLevelId = "highschool";
    let activeModeId = "analogy";
    let subjFilter = "all";
    let hubFilter = "";
    let stageFilter = 0;
    let scratchReveal = 99;
    let bridgeConnected = false;
    let bridgeOllamaModel = ((fullData.lawrence_ollama || {}).model) || "sciencebot-mk5-8b";
    let chatMessages = [];

    function esc(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    }

    function showToast(msg, warn = false) {
      const el = document.getElementById("toast");
      if (!el) return;
      el.textContent = msg;
      el.style.borderColor = warn ? "#fbbf24" : "#4ade80";
      el.style.display = "block";
      clearTimeout(el._t);
      el._t = setTimeout(() => { el.style.display = "none"; }, 3400);
    }

    function getBridgeUrl() {
      const inp = document.getElementById("bridgeUrlInput");
      return String((inp && inp.value) || localStorage.getItem("lawrence_bridge_url") || "http://127.0.0.1:8000").trim().replace(/\/+$/, "");
    }

    function isScheduleEnforced() {
      const el = document.getElementById("scheduleModeToggle");
      return !el || !!el.checked;
    }

    function renderMath(root) {
      if (!root) return;
      if (window.renderMathInElement) {
        try {
          renderMathInElement(root, {
            delimiters: [
              { left: "$$", right: "$$", display: true },
              { left: "$", right: "$", display: false },
              { left: "\\(", right: "\\)", display: false },
              { left: "\\[", right: "\\]", display: true },
            ],
            throwOnError: false,
          });
        } catch (_) {}
      }
    }

    async function probeBridge(showFeedback = false) {
      const url = getBridgeUrl();
      try { localStorage.setItem("lawrence_bridge_url", url); } catch (_) {}
      const statusPill = document.getElementById("bridgeStatusPill");
      const lockPill = document.getElementById("ollamaLockedPill");
      const subEl = document.getElementById("tutorModelSub");
      const hdrSum = document.getElementById("scheduleHeaderSummary");
      try {
        const resp = await fetch(`${url}/api/classroom/schedule?limit=12`, { mode: "cors" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const d = await resp.json();
        bridgeConnected = true;
        bridgeOllamaModel = d.ollama_model || bridgeOllamaModel;
        const act = (d.lawrence_activity && d.lawrence_activity.state) || "idle";
        const c = d.counts || {};
        if (lockPill) lockPill.textContent = `🔒 Ollama: ${bridgeOllamaModel}`;
        if (subEl) subEl.textContent = bridgeOllamaModel;
        const qtBtn = document.getElementById("toggleSiteQueueBtn");
        if (qtBtn) {
          const pend = (c.queued || 0) + (c.running || 0);
          qtBtn.textContent = pend > 0 ? `🗓️ Queue (${pend})` : (act === "heartbeat" ? "🟡 Busy" : "🗓️ Queue");
        }
        if (statusPill) {
          statusPill.className = act === "heartbeat" ? "pill gold" : "pill green";
          statusPill.textContent = act === "heartbeat"
            ? "🟡 Lawrence Heartbeat Active · Safe Queue Ready"
            : `🟢 Lawrence Ollama Connected (${act})`;
        }
        if (hdrSum) hdrSum.textContent = `${c.queued || 0} queued · ${c.running || 0} running · ${c.completed || 0} done`;
        renderQueueList(d.jobs || []);
        if (showFeedback) showToast(`Connected to Lawrence Ollama (${bridgeOllamaModel})!`);
        return d;
      } catch (err) {
        bridgeConnected = false;
        if (statusPill) {
          statusPill.className = "pill gold";
          statusPill.textContent = "⚪ Static Offline Mode (Start Lawrence Local Server to Schedule)";
        }
        if (hdrSum) hdrSum.textContent = "Bridge unreachable — static curriculum active";
        if (showFeedback) showToast(`Static mode only (${url} unreachable): ${err.message || err}`, true);
        return null;
      }
    }

    function renderQueueList(jobs) {
      const box = document.getElementById("scheduleQueueList");
      if (!box) return;
      if (!jobs || !jobs.length) {
        box.innerHTML = `<div class="sub">No Classroom tasks in Lawrence's queue yet.</div>`;
        return;
      }
      box.innerHTML = jobs.slice(0, 8).map((j) => {
        const st = j.status || "queued";
        const cls = st === "completed" ? "green" : st === "running" ? "sky" : st === "failed" ? "coral" : "gold";
        return `<div class="queue-row">
          <span><strong>${esc(j.task_type)}</strong> · <code>${esc(j.ollama_model)}</code></span>
          <span class="pill ${cls}" style="padding:1px 6px;font-size:0.68rem;">${esc(st)}</span>
        </div>`;
      }).join("");
    }

    async function scheduleClassroomJob(payload, statusCb = null) {
      const base = getBridgeUrl();
      const enq = await fetch(`${base}/api/classroom/schedule`, {
        method: "POST",
        mode: "cors",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const start = await enq.json();
      if (!enq.ok || !start.ok || !start.job || !start.job.job_id) {
        throw new Error(start.error || `Failed to schedule task (HTTP ${enq.status})`);
      }
      const jobId = start.job.job_id;
      if (statusCb) statusCb({ status: "queued", queue_position: start.queue_position, ollama_model: start.ollama_model, lawrence_activity: start.lawrence_activity });
      await probeBridge(false);

      const deadline = Date.now() + 8 * 60 * 1000;
      while (Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 1800));
        const stResp = await fetch(`${base}/api/classroom/schedule?job_id=${encodeURIComponent(jobId)}&limit=10`, { mode: "cors" });
        if (!stResp.ok) continue;
        const st = await stResp.json();
        const job = st.job;
        renderQueueList(st.jobs || []);
        if (!job) continue;
        if (statusCb) statusCb({ status: job.status, ollama_model: job.ollama_model, lawrence_activity: st.lawrence_activity, job });
        if (job.status === "completed") return job;
        if (job.status === "failed") throw new Error(job.error || "Lawrence scheduled job failed");
      }
      throw new Error("Timed out waiting on Lawrence Ollama queue");
    }

    function appendChat(role, text) {
      const box = document.getElementById("chatLog");
      const div = document.createElement("div");
      div.className = `msg ${role === "user" ? "user" : "assistant"}`;
      div.textContent = text;
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
      return div;
    }

    async function sendScheduledPrompt(override = null) {
      const inp = document.getElementById("chatInput");
      const btn = document.getElementById("scheduleAskBtn");
      const text = (override !== null ? override : inp.value).trim();
      if (!text) return;
      if (override === null) inp.value = "";
      appendChat("user", text);
      chatMessages.push({ role: "user", content: text });
      const bubble = appendChat("assistant", `🗓️ Scheduling behind Lawrence's current turn (${bridgeOllamaModel})...`);
      btn.disabled = true;
      try {
        const done = await scheduleClassroomJob(
          {
            task_type: "tutor_chat",
            prompt: text,
            messages: chatMessages.slice(-8),
            lesson_id: activeLessonId,
            level_id: activeLevelId,
            mode_id: activeModeId,
          },
          (p) => {
            const act = (p.lawrence_activity && p.lawrence_activity.state) || "idle";
            if (p.status === "queued") {
              bubble.textContent = `🗓️ Queued (#${p.queue_position || 1}) into Lawrence Ollama (${p.ollama_model}) — no interrupt (Lawrence: ${act})...`;
            } else if (p.status === "running") {
              bubble.textContent = `⚙️ Lawrence (${p.ollama_model}) is writing your explanation...`;
            }
          }
        );
        const reply = String((done.result && done.result.assistant_text) || "(Completed with empty reply)");
        bubble.textContent = reply;
        renderMath(bubble);
        chatMessages.push({ role: "assistant", content: reply });
      } catch (err) {
        bubble.textContent = `Unable to schedule with ${getBridgeUrl()}: ${err.message || err}. Ensure your local Lawrence server is running or paste your Lawrence Tunnel URL above.`;
      } finally {
        btn.disabled = false;
      }
    }
    window.scheduleQuickPrompt = (t) => sendScheduledPrompt(t);

    function renderHubFilterOptions() {
      const sel = document.getElementById("hubFilterSelect");
      if (!sel) return;
      const hubs = fullData.subject_hubs || [];
      const pages = fullData.master_pages || [];
      const counts = {};
      pages.forEach((p) => {
        const hid = p.subject_hub || "physics_foundations";
        counts[hid] = (counts[hid] || 0) + 1;
      });
      const opts = ['<option value="">All Subject Hubs (' + pages.length + ')</option>'];
      hubs.forEach((h) => {
        const c = counts[h.id] || 0;
        if (c > 0) opts.push(`<option value="${esc(h.id)}">${esc(h.icon || "")} ${esc(h.label)} (${c})</option>`);
      });
      sel.innerHTML = opts.join("");
      sel.value = hubFilter || "";
    }

    function getVisibleProgressionList(applyStage = true) {
      const pages = fullData.master_pages || [];
      return pages.filter((p) => {
        if (subjFilter === "science" && p.subject !== "science") return false;
        if (subjFilter === "math" && p.subject !== "math") return false;
        if (subjFilter === "unique") {
          const b = lessonBundles[p.id];
          const les = b && b.lesson;
          if (!(p.is_lawrence_unique || (les && les.is_lawrence_unique))) return false;
        }
        if (hubFilter && (p.subject_hub || "physics_foundations") !== hubFilter) return false;
        if (applyStage && stageFilter > 0 && Number(p.stage_num || p.difficulty_tier || 1) !== stageFilter) return false;
        return true;
      });
    }

    function renderSidebar() {
      const q = (document.getElementById("lessonSearchInput").value || "").trim().toLowerCase();
      const filtered = getVisibleProgressionList(true).filter((p) => {
        if (q) {
          const hay = `${p.title || ""} ${p.stage_label || ""} ${p.difficulty_label || ""} ${p.math_skill_focus || ""} ${p.subject || ""} ${p.subject_hub_label || ""}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      document.getElementById("lessonCountPill").textContent = `${filtered.length} lessons`;
      const box = document.getElementById("lessonListBox");
      if (!filtered.length) {
        box.innerHTML = `<div class="sub">No lessons match this filter.</div>`;
        return;
      }
      box.innerHTML = filtered.map((p) => {
        const b = lessonBundles[p.id];
        const isUniq = !!(p.is_lawrence_unique || (b && b.lesson && b.lesson.is_lawrence_unique));
        const stgBadge = p.stage_badge || `Stage ${p.stage_num || 1}`;
        const hubTag = p.subject_hub_short ? `${p.subject_hub_icon || ""} ${p.subject_hub_short}` : (p.subject_label || (p.subject === "math" ? "📐 Math" : "🔬 Science"));
        return `<div class="lesson-item ${p.id === activeLessonId ? "active" : ""}" data-lid="${esc(p.id)}">
          <div class="lesson-item-title">${esc(p.title)}</div>
          <div class="lesson-item-meta">
            <span>${esc(hubTag)}</span>
            <span>${esc(stgBadge)} · Step ${esc(p.subject_step || p.global_step || "")}</span>
            ${p.math_skill_focus ? `<span style="color:#bae6fd;">Math: ${esc(p.math_skill_focus)}</span>` : ""}
            ${isUniq ? `<span class="badge-unique">★ UNIQUE TO LAWRENCE</span>` : ""}
          </div>
        </div>`;
      }).join("");
      box.querySelectorAll(".lesson-item").forEach((el) => {
        el.onclick = () => {
          activeLessonId = el.dataset.lid;
          scratchReveal = 99;
          history.replaceState(null, "", `#lesson-${encodeURIComponent(activeLessonId)}`);
          renderAll();
        };
      });
    }

    function drawVisual(vis) {
      const canvas = document.getElementById("visualCanvas");
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#060b16";
      ctx.fillRect(0, 0, W, H);
      const rep = (vis && vis.report) || {};
      const series = rep.series || [];
      if (!series.length || !(series[0].points || []).length) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "14px Inter, sans-serif";
        ctx.fillText("Click 'Schedule Visual' below to compile a custom Python + SymPy verified plot via Lawrence Ollama.", 26, H / 2);
        return;
      }
      const allPts = series.flatMap((s) => s.points || []);
      let minX = Math.min(...allPts.map((p) => p[0])), maxX = Math.max(...allPts.map((p) => p[0]));
      let minY = Math.min(...allPts.map((p) => p[1])), maxY = Math.max(...allPts.map((p) => p[1]));
      if (maxX === minX) maxX = minX + 1;
      if (maxY === minY) maxY = minY + 1;
      const padL = 62, padR = 24, padT = 22, padB = 38;
      const pw = W - padL - padR, ph = H - padT - padB;
      const px = (x) => padL + ((x - minX) / (maxX - minX)) * pw;
      const py = (y) => padT + ph - ((y - minY) / (maxY - minY)) * ph;

      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const yv = padT + (ph * i) / 4;
        ctx.beginPath(); ctx.moveTo(padL, yv); ctx.lineTo(W - padR, yv); ctx.stroke();
      }
      const colors = ["#38bdf8", "#4ade80", "#fbbf24", "#c084fc"];
      series.forEach((s, idx) => {
        ctx.strokeStyle = colors[idx % colors.length];
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        (s.points || []).forEach((pt, j) => {
          const x = px(pt[0]), y = py(pt[1]);
          if (j === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });
      (rep.landmarks || []).forEach((lm) => {
        const x = px(lm.x), y = py(lm.y);
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#fef08a";
        ctx.font = "11px Inter, sans-serif";
        ctx.fillText(String(lm.label || ""), Math.min(W - 140, x + 7), Math.max(16, y - 7));
      });
      const spec = (vis && vis.spec) || {};
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px Inter, sans-serif";
      ctx.fillText(`${spec.x_label || "x"} (${spec.x_unit || ""})`, W / 2 - 40, H - 10);
      ctx.fillText(`${spec.y_label || "y"} (${spec.y_unit || ""})`, 10, 14);
    }

    function renderActiveLesson() {
      const bundle = lessonBundles[activeLessonId];
      if (!bundle || !bundle.lesson) return;
      const les = bundle.lesson;
      const sec = les.sections || {};
      const lvlPages = bundle.level_pages || {};
      const lp = lvlPages[activeLevelId] || lvlPages.highschool || {};
      const lvList = fullData.academic_levels || [];
      const curLvlObj = lvList.find((l) => l.id === activeLevelId) || { page_num: 1, label: "High School" };

      const wmBox = document.getElementById("lessonWatermarkBox");
      if (les.is_lawrence_unique) {
        wmBox.style.display = "block";
        wmBox.textContent = `★ UNIQUE TO LAWRENCE · ${les.watermark_text || les.origin_tag || "Original Research Synthesis"}`;
      } else {
        wmBox.style.display = "none";
      }

      const seqList = getVisibleProgressionList(false);
      const seqIdx = seqList.findIndex((p) => p.id === activeLessonId);
      const curMeta = (fullData.master_pages || []).find((p) => p.id === activeLessonId) || {};
      const prevBtn = document.getElementById("prevTrackLessonBtn");
      const nextBtn = document.getElementById("nextTrackLessonBtn");
      const progPill = document.getElementById("trackProgressPill");
      if (prevBtn) prevBtn.disabled = seqIdx <= 0;
      if (nextBtn) nextBtn.disabled = seqIdx < 0 || seqIdx >= seqList.length - 1;
      if (progPill) {
        progPill.textContent = `${curMeta.stage_badge || "Stage 1"} · Step ${seqIdx >= 0 ? (seqIdx + 1) : 1}/${seqList.length || 1}`;
      }

      document.getElementById("lessonTitle").textContent = les.title || activeLessonId;
      document.getElementById("lessonMetaSub").textContent = `${curMeta.subject_hub_label || (les.subject === "math" ? "Mathematics" : "Physics & Universe")} · ${curMeta.stage_label || "Foundations"} · Prereq: ${curMeta.prereq_note || "None"} · Critic ${les.critic_score || 95}/100`;
      const tbBtn = document.getElementById("openTextbookChapterBtn");
      if (tbBtn) {
        const tbIds = fullData.textbook_lesson_ids || [];
        if (!tbIds.length || tbIds.includes(activeLessonId)) {
          tbBtn.style.display = "inline-block";
          tbBtn.href = `./textbook.html#lesson-${encodeURIComponent(activeLessonId)}`;
        } else {
          tbBtn.style.display = "none";
        }
      }
      document.getElementById("levelBadgePill").textContent = lp.page_label || `Page ${curLvlObj.page_num} · ${curLvlObj.label}`;

      document.getElementById("levelTabsRow").innerHTML = lvList.map((lv) =>
        `<button type="button" class="tab-btn ${lv.id === activeLevelId ? "active" : ""}" data-lv="${esc(lv.id)}">${esc(lv.badge)} ${esc(lv.label)}</button>`
      ).join("");
      document.querySelectorAll("#levelTabsRow [data-lv]").forEach((b) => {
        b.onclick = () => { activeLevelId = b.dataset.lv; renderActiveLesson(); };
      });

      const kpts = (lp.key_points || []).map((k) => `<li>${esc(k)}</li>`).join("");
      document.getElementById("levelSummaryBox").innerHTML = `
        <div><strong>Edition Focus:</strong> ${esc(lp.level_focus || "")}</div>
        <div style="margin-top:0.35rem;">${esc(lp.summary || sec.intuition || "")}</div>
        ${kpts ? `<ul style="margin:0.4rem 0 0;padding-left:1.2rem;">${kpts}</ul>` : ""}
        ${lp.checkpoint_question ? `<div style="margin-top:0.45rem;color:#bae6fd;"><strong>Checkpoint:</strong> ${esc(lp.checkpoint_question)}</div>` : ""}
      `;

      const primer = bundle.math_terms_primer || [];
      document.getElementById("primerBox").innerHTML = primer.length
        ? primer.map((t) => `<div class="primer-item"><strong>${esc(t.term)}</strong> (<code>${esc(t.symbol_latex || "")}</code>)<div class="sub">${esc(t.meaning || "")}</div></div>`).join("")
        : `<div class="sub">No specialized math notation needed before this lesson.</div>`;

      const eqs = les.equations || [];
      document.getElementById("equationsBox").innerHTML = eqs.map((eq) => {
        const vm = eq.vars || {};
        const chips = Object.entries(vm).map(([k, u]) => `<button type="button" class="var-chip" data-sym="${esc(k)}" data-unit="${esc(u)}" title="Click to add ${esc(k)} to chat with Lawrence"><code>+ ${esc(k)}</code> · ${esc(u)}</button>`).join("");
        return `<div class="eq-box">
          <div style="font-size:1.05rem;">$$${esc(eq.lhs)} = ${esc(eq.rhs)}$$</div>
          ${chips ? `<div style="margin-top:0.35rem;">${chips}</div>` : ""}
        </div>`;
      }).join("") || `<div class="sub">Conceptual derivation lesson.</div>`;
      document.querySelectorAll("#equationsBox .var-chip").forEach((chip) => {
        const showTip = (ev) => {
          const tip = document.getElementById("varTooltipBox");
          const sym = chip.dataset.sym || "";
          const unit = chip.dataset.unit || "";
          const pMatch = (bundle.math_terms_primer || []).find((t) =>
            String(t.symbol_latex || "").includes(sym) || String(t.term || "").toLowerCase().includes(sym.toLowerCase())
          );
          tip.innerHTML = `<strong style="color:#bae6fd;">${esc(sym)}</strong> <span class="sub">[${esc(unit)}]</span><div style="margin-top:3px;">${esc((pMatch && pMatch.meaning) || `Verified parameter in ${les.title || "lesson"}.`)}</div><div class="sub" style="margin-top:4px;color:#4ade80;">Click button to add to conversation →</div>`;
          tip.style.display = "block";
          tip.style.left = `${Math.min(window.innerWidth - 320, (ev.clientX || 200) + 12)}px`;
          tip.style.top = `${Math.min(window.innerHeight - 110, (ev.clientY || 200) + 14)}px`;
        };
        chip.addEventListener("mouseenter", showTip);
        chip.addEventListener("mousemove", showTip);
        chip.addEventListener("mouseleave", () => { document.getElementById("varTooltipBox").style.display = "none"; });
        chip.addEventListener("click", () => { insertSiteVarIntoChat(chip.dataset.sym || "", chip.dataset.unit || "", chip); });
      });
      renderSiteChatVars(bundle);

      const mg = bundle.math_guide || {};
      const mgCard = document.getElementById("lessonMathGuideCard");
      if (mgCard) {
        document.getElementById("mathGuideSub").textContent = mg.math_skill_focus
          ? `Math Skill Focus: ${mg.math_skill_focus}`
          : "Step-by-step algebra & calculator order so the math never blocks the science";
        document.getElementById("mathGuideSkillsBox").innerHTML = (mg.skills_required || []).map((sk) =>
          `<span class="pill sky" style="font-size:0.72rem;padding:2px 8px;">✓ ${esc(sk)}</span>`
        ).join("");
        const eqGuides = mg.equation_guides || [];
        const proofSteps = mg.proof_math_steps || [];
        const checks = mg.lesson_math_checklist || [];
        let mgHtml = "";
        if (eqGuides.length) {
          mgHtml += eqGuides.map((eg) => {
            const rearr = (eg.rearrangements || []).map((rr) =>
              `<div class="primer-item" style="margin-top:0.35rem;"><span class="sub">Isolate <code>${esc(rr.target)}</code>:</span> $$${esc(rr.solved_latex || rr.solved_plain)}$$</div>`
            ).join("");
            const scales = (eg.scaling_rules || []).map((s) => `<div class="sub" style="color:#bbf7d0;">• ${esc(s)}</div>`).join("");
            const traps = (eg.watch_out || []).map((t) => `<div class="sub" style="color:#fde68a;">⚠ ${esc(t)}</div>`).join("");
            return `<div class="eq-box">
              <div>$$${esc(eg.latex || `${eg.lhs} = ${eg.rhs}`)}$$</div>
              <div style="font-size:0.83rem;"><strong>Calculator Order:</strong> ${esc(eg.operations_order || "")}</div>
              ${rearr}
              ${scales ? `<div style="margin-top:0.35rem;">${scales}</div>` : ""}
              ${eg.friendly_check ? `<div class="sub" style="color:#a7f3d0;margin-top:0.35rem;"><strong>Friendly Sanity Check:</strong> ${esc(eg.friendly_check)}</div>` : ""}
              ${traps ? `<div style="margin-top:0.35rem;">${traps}</div>` : ""}
            </div>`;
          }).join("");
        }
        if (proofSteps.length) {
          mgHtml += `<div class="eq-box"><strong>Step-by-Step Math Moves:</strong>${proofSteps.map((st) => `<div class="sub" style="margin-top:0.3rem;color:#e2e8f0;"><strong>Step ${esc(st.step)}:</strong> ${esc(st.note || "")}${st.latex ? ` $$${esc(st.latex)}$$` : ""}</div>`).join("")}</div>`;
        }
        if (checks.length) {
          mgHtml += `<ul class="sub" style="margin:0.4rem 0 0 1.2rem;padding:0;">${checks.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`;
        }
        document.getElementById("mathGuideContentBox").innerHTML = mgHtml || `<div class="sub">Math primer and worked derivation are expanded above and below.</div>`;
      }

      const vis = bundle.visual_aid || {};
      const spec = vis.spec || {};
      const rep = vis.report || {};
      document.getElementById("visualTitle").textContent = spec.title || "Fact-Checked Visual Aid";
      document.getElementById("visualSubtitle").textContent = spec.subtitle || "Python curve + SymPy equation audit";
      document.getElementById("visualScorePill").textContent = vis.fact_score ? `Fact Check: ${vis.fact_score}/100` : "Preview";
      drawVisual(vis);
      const claims = (rep.claims_verified || []).map((c) => `${c.passed ? "✅" : "⚠️"} ${c.claim}`).join(" · ");
      document.getElementById("visualClaimsBox").textContent = claims || "SymPy dimensionally checked curve.";

      const modes = fullData.teaching_modes || [];
      const playbooks = bundle.angle_playbooks || {};
      document.getElementById("angleTabsRow").innerHTML = modes.map((m) =>
        `<button type="button" class="tab-btn ${m.id === activeModeId ? "active" : ""}" data-md="${esc(m.id)}">${esc(m.badge || "")} ${esc(m.label)}</button>`
      ).join("");
      document.querySelectorAll("#angleTabsRow [data-md]").forEach((b) => {
        b.onclick = () => { activeModeId = b.dataset.md; renderActiveLesson(); };
      });
      const pb = playbooks[activeModeId] || {};
      document.getElementById("angleBodyBox").innerHTML = `
        <div><strong>${esc(pb.headline || activeModeId)}</strong></div>
        <div style="margin-top:0.35rem;">${esc(pb.explanation || sec.intuition || "")}</div>
        ${pb.example_bridge ? `<div style="margin-top:0.35rem;color:#bbf7d0;"><strong>Bridge:</strong> ${esc(pb.example_bridge)}</div>` : ""}
        ${sec.regime_limits ? `<div style="margin-top:0.4rem;" class="sub"><strong>Regime Breakdown:</strong> ${esc(sec.regime_limits)}</div>` : ""}
      `;

      const we = sec.worked_example || {};
      const steps = we.scratch_steps || [];
      document.getElementById("scratchPromptSub").textContent = we.prompt || "Step-by-step unit cancellation walkthrough";
      const shown = steps.slice(0, scratchReveal);
      document.getElementById("scratchBox").innerHTML = shown.map((st) =>
        `<div class="scratch-row">
          <div><strong>Step ${esc(st.step)}:</strong> ${esc(st.note || "")}</div>
          <div style="margin-top:0.25rem;">$$${esc(st.latex || "")}$$</div>
        </div>`
      ).join("") || `<div class="sub">Click '+1 Step' to step through the scratch derivation.</div>`;

      const probs = (les.problems && les.problems.length ? les.problems : ((bundle.dossier && bundle.dossier.practice_problems) || []));
      document.getElementById("problemsBox").innerHTML = probs.map((pr, idx) => `
        <div class="prob-box">
          <div><strong>Problem ${idx + 1}:</strong> ${esc(pr.prompt || "")}</div>
          <div style="display:flex;gap:0.45rem;margin-top:0.45rem;flex-wrap:wrap;align-items:center;">
            <input id="probAns_${esc(pr.id)}" type="text" placeholder="Enter numeric answer${pr.expected_units ? " (" + esc(pr.expected_units) + ")" : ""}..." style="flex:1;min-width:180px;" />
            <button type="button" class="btn emerald" onclick="checkPractice('${esc(pr.id)}')">Check Answer</button>
          </div>
          <div id="probFb_${esc(pr.id)}" class="sub" style="margin-top:0.35rem;"></div>
        </div>
      `).join("") || `<div class="sub">Ask Lawrence in chat for a custom quiz problem on this lesson!</div>`;

      renderMath(document.body);
      if (typeof initSiteScratchPad === "function") initSiteScratchPad();
    }

    let _siteScratchInited = false;
    let _siteScratchTimer = null;
    function _evalOfflineScratch(rawText) {
      const lines = (rawText || "").split("\n");
      const env = { pi: Math.PI, e: Math.E, g: 9.81, c: 299792458, sqrt: Math.sqrt, sin: Math.sin, cos: Math.cos, tan: Math.tan, abs: Math.abs, log: Math.log, log10: Math.log10, exp: Math.exp };
      let ans = null;
      const results = [];
      let graphSpec = null;
      const prep = (expr) => expr.replace(/\^/g, "**").replace(/(\d)([a-zA-Z(])/g, "$1*$2").replace(/\b(sin|cos|tan|sqrt|abs|log10|log|exp)\b/g, "env.$1");
      lines.forEach((raw, idx) => {
        const s = raw.trim();
        if (!s || s.startsWith("#")) { results.push({ line: idx + 1, value: "", note: "" }); return; }
        const mFn = s.match(/^(?:y|f\s*\(\s*x\s*\))\s*=\s*(.+)$/i);
        if (mFn) {
          const rhs = mFn[1].trim();
          try {
            const fn = new Function("x", "env", `with(env){ return (${prep(rhs)}); }`);
            const pts = [];
            for (let x = -10; x <= 10.001; x += 0.25) {
              const yv = Number(fn(x, env));
              if (Number.isFinite(yv) && Math.abs(yv) < 1e6) pts.push([Number(x.toFixed(3)), Number(yv.toFixed(4))]);
            }
            if (pts.length >= 2) {
              graphSpec = { label: s, points: pts };
              results.push({ line: idx + 1, value: "📈 graphed", note: `Line ${idx + 1}: Plotted ${s} (${pts.length} pts)` });
              return;
            }
          } catch (_) {}
        }
        const mAssign = s.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$/);
        let expr = mAssign ? mAssign[2].trim() : s.replace(/=\s*$/, "").trim();
        if (ans !== null && /^[+\-*/]/.test(expr)) expr = `(${ans}) ${expr}`;
        try {
          const fn = new Function("env", `with(env){ return (${prep(expr)}); }`);
          const v = Number(fn(env));
          if (Number.isFinite(v)) {
            ans = v;
            env.ans = v;
            env[`L${idx + 1}`] = v;
            if (mAssign) env[mAssign[1]] = v;
            const fmt = Math.abs(v) >= 1e6 || (Math.abs(v) > 0 && Math.abs(v) < 1e-3) ? v.toExponential(4) : Number(v.toPrecision(6)).toString();
            results.push({ line: idx + 1, value: `= ${fmt}`, note: `Line ${idx + 1}: ${mAssign ? `${mAssign[1]} = ${fmt}` : `${expr} = ${fmt}`}` });
          } else {
            results.push({ line: idx + 1, value: "⚠", note: `Line ${idx + 1}: Non-finite result` });
          }
        } catch (err) {
          results.push({ line: idx + 1, value: "", note: `Line ${idx + 1}: ${s}` });
        }
      });
      return { results, graph: graphSpec };
    }

    function _drawSiteScratchGraph(graphSpec) {
      const cvs = document.getElementById("siteScratchGraph");
      if (!cvs) return;
      if (!graphSpec || !graphSpec.points || graphSpec.points.length < 2) {
        cvs.style.display = "none";
        return;
      }
      cvs.style.display = "block";
      const ctx = cvs.getContext("2d");
      const W = cvs.width, H = cvs.height, pad = 30;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#020617";
      ctx.fillRect(0, 0, W, H);
      const pts = graphSpec.points;
      let minX = Math.min(...pts.map(p => p[0])), maxX = Math.max(...pts.map(p => p[0]));
      let minY = Math.min(...pts.map(p => p[1])), maxY = Math.max(...pts.map(p => p[1]));
      if (maxX === minX) { minX -= 1; maxX += 1; }
      if (maxY === minY) { minY -= 1; maxY += 1; }
      const sx = x => pad + ((x - minX) / (maxX - minX)) * (W - 2 * pad);
      const sy = y => H - pad - ((y - minY) / (maxY - minY)) * (H - 2 * pad);
      ctx.strokeStyle = "rgba(148,163,184,0.22)";
      ctx.lineWidth = 1;
      if (minY <= 0 && maxY >= 0) { ctx.beginPath(); ctx.moveTo(pad, sy(0)); ctx.lineTo(W - pad, sy(0)); ctx.stroke(); }
      if (minX <= 0 && maxX >= 0) { ctx.beginPath(); ctx.moveTo(sx(0), pad); ctx.lineTo(sx(0), H - pad); ctx.stroke(); }
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      pts.forEach((p, i) => { if (i === 0) ctx.moveTo(sx(p[0]), sy(p[1])); else ctx.lineTo(sx(p[0]), sy(p[1])); });
      ctx.stroke();
      ctx.fillStyle = "#bae6fd";
      ctx.font = "12px ui-monospace, monospace";
      ctx.fillText(graphSpec.label || "y = f(x)", pad + 6, 18);
    }

    async function runSiteScratchEval() {
      const inp = document.getElementById("siteScratchInput");
      const nums = document.getElementById("siteScratchNums");
      const vals = document.getElementById("siteScratchVals");
      const oneLine = document.getElementById("siteScratchOneLine");
      const notesEl = document.getElementById("siteScratchNotes");
      const modeTag = document.getElementById("siteScratchModeTag");
      if (!inp || !nums || !vals) return;
      const raw = inp.value || "";
      const nLines = Math.max(1, raw.split("\n").length);
      nums.textContent = Array.from({ length: nLines }, (_, i) => String(i + 1)).join("\n");

      let data = null;
      if (bridgeConnected) {
        try {
          const r = await fetch(`${getBridgeUrl()}/api/classroom/scratch/evaluate`, {
            method: "POST",
            mode: "cors",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ lesson_id: activeLessonId || "", scratch_text: raw }),
          });
          if (r.ok) {
            data = await r.json();
            if (modeTag) modeTag.textContent = "SymPy Live Bridge";
          }
        } catch (_) {}
      }
      if (data && Array.isArray(data.lines)) {
        vals.textContent = data.lines.map(l => l.display || l.result || "").join("\n");
        const notes = data.lines.map(l => l.note).filter(Boolean);
        if (oneLine) oneLine.textContent = data.summary_line || notes[notes.length - 1] || "💡 Scratch paper evaluated with SymPy.";
        if (notesEl) notesEl.innerHTML = notes.map(n => `<div style="padding:2px 0;">• ${esc(n)}</div>`).join("") || "No notes yet.";
        const g = (data.graphs && data.graphs[0]) || null;
        if (g && Array.isArray(g.xs) && Array.isArray(g.ys)) {
          _drawSiteScratchGraph({ label: g.label || g.expr || "y = f(x)", points: g.xs.map((x, i) => [x, g.ys[i]]) });
        } else {
          _drawSiteScratchGraph(null);
        }
        return;
      }
      if (modeTag) modeTag.textContent = "Offline JS";
      const off = _evalOfflineScratch(raw);
      vals.textContent = off.results.map(r => r.value).join("\n");
      const notes = off.results.map(r => r.note).filter(Boolean);
      if (oneLine) oneLine.textContent = notes[notes.length - 1] || "💡 Ready — type any equation, variable, or `y = f(x)` to plot & check your work.";
      if (notesEl) notesEl.innerHTML = notes.map(n => `<div style="padding:2px 0;">• ${esc(n)}</div>`).join("") || "No notes yet.";
      _drawSiteScratchGraph(off.graph);
    }

    function initSiteScratchPad() {
      if (_siteScratchInited) return;
      const inp = document.getElementById("siteScratchInput");
      const bar = document.getElementById("siteScratchBar");
      const drawer = document.getElementById("siteScratchDrawer");
      const chev = document.getElementById("siteScratchChev");
      const evalBtn = document.getElementById("siteScratchEvalBtn");
      const clrBtn = document.getElementById("siteScratchClearBtn");
      if (!inp) return;
      _siteScratchInited = true;
      inp.addEventListener("input", () => {
        clearTimeout(_siteScratchTimer);
        _siteScratchTimer = setTimeout(runSiteScratchEval, 220);
      });
      if (evalBtn) evalBtn.onclick = () => runSiteScratchEval();
      if (clrBtn) clrBtn.onclick = () => { inp.value = ""; runSiteScratchEval(); };
      if (bar && drawer) {
        bar.onclick = () => {
          const open = drawer.style.display !== "none";
          drawer.style.display = open ? "none" : "block";
          if (chev) chev.textContent = open ? "▾ Notes & Graph" : "▴ Hide";
        };
      }
    }

    window.checkPractice = async function(probId) {
      const bundle = lessonBundles[activeLessonId];
      const les = bundle && bundle.lesson;
      const probs = (les && les.problems && les.problems.length ? les.problems : ((bundle && bundle.dossier && bundle.dossier.practice_problems) || []));
      const pr = probs.find((p) => p.id === probId);
      const val = (document.getElementById(`probAns_${probId}`).value || "").trim();
      const fb = document.getElementById(`probFb_${probId}`);
      if (!pr || !fb) return;
      if (bridgeConnected) {
        try {
          const r = await fetch(`${getBridgeUrl()}/api/classroom/problem/check`, {
            method: "POST",
            mode: "cors",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ lesson_id: activeLessonId, problem_id: probId, student_answer: val, student_units: pr.expected_units || "" }),
          });
          if (r.ok) {
            const res = await r.json();
            fb.innerHTML = res.is_correct
              ? `<span style="color:#4ade80;font-weight:700;">✅ Correct! ${esc(res.feedback || "")}</span>`
              : `<span style="color:#fb7185;">⚠️ ${esc(res.feedback || "Try again")}</span>`;
            return;
          }
        } catch (_) {}
      }
      if (pr.answer_value != null) {
        const m = val.replace(/,/g, "").match(/[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?/);
        if (!m) { fb.innerHTML = `<span style="color:#fb7185;">Enter a valid number.</span>`; return; }
        const rel = Math.abs(Number(m[0]) - Number(pr.answer_value)) / Math.max(1e-30, Math.abs(Number(pr.answer_value)));
        fb.innerHTML = rel <= 0.03
          ? `<span style="color:#4ade80;font-weight:700;">✅ Verified within ${(rel * 100).toFixed(2)}% (Exact: ${esc(pr.answer_value)} ${esc(pr.expected_units || "")})</span>`
          : `<span style="color:#fb7185;">Not quite (${(rel * 100).toFixed(1)}% off).</span>`;
      } else {
        fb.textContent = pr.hint || "Check units & limiting behavior.";
      }
    };

    function insertSiteVarIntoChat(sym, units = "", sourceBtn = null) {
      const inp = document.getElementById("chatInput");
      if (!inp || !sym) return;
      const uTxt = (units && units !== "1" && units !== "dimensionless") ? ` [${units}]` : "";
      const tok = `\`${sym}\`${uTxt}`;
      const cur = inp.value || "";
      const pos = typeof inp.selectionStart === "number" ? inp.selectionStart : cur.length;
      const before = cur.slice(0, pos);
      const after = cur.slice(typeof inp.selectionEnd === "number" ? inp.selectionEnd : pos);
      const lead = before && !/\s$/.test(before) ? " " : "";
      const trail = after && !/^\s/.test(after) ? " " : (after ? "" : " ");
      const ins = lead + tok + trail;
      inp.value = before + ins + after;
      const nextPos = before.length + ins.length;
      inp.focus();
      try { inp.setSelectionRange(nextPos, nextPos); } catch (_) {}
      if (sourceBtn) {
        sourceBtn.classList.add("flash");
        setTimeout(() => sourceBtn.classList.remove("flash"), 450);
      }
      showToast(`Added ${sym}${uTxt} to chat`);
    }

    function renderSiteChatVars(bundle) {
      const bar = document.getElementById("chatVarBar");
      if (!bar) return;
      const les = (bundle && bundle.lesson) || {};
      const secVars = (les.sections && Array.isArray(les.sections.variables)) ? les.sections.variables : [];
      const list = [...secVars];
      for (const eq of (les.equations || [])) {
        for (const [sym, u] of Object.entries((eq && eq.vars) || {})) {
          if (!list.some((x) => x.symbol === sym)) list.push({ symbol: sym, units: u, meaning: "" });
        }
      }
      if (!list.length) {
        bar.innerHTML = "";
        bar.style.display = "none";
        return;
      }
      bar.style.display = "flex";
      bar.innerHTML = `<span class="sub" style="font-size:0.7rem;">Vars:</span>` + list.slice(0, 12).map((v) => {
        const uTxt = (v.units && v.units !== "1" && v.units !== "dimensionless") ? ` [${esc(v.units)}]` : "";
        return `<button type="button" class="chat-var-btn" data-chat-var="${esc(v.symbol)}" data-chat-unit="${esc(v.units || "")}" title="${esc(v.meaning || `Add ${v.symbol} to chat`)}">+ ${esc(v.symbol)}${uTxt}</button>`;
      }).join("");
      bar.querySelectorAll("[data-chat-var]").forEach((btn) => {
        btn.addEventListener("click", () => insertSiteVarIntoChat(btn.dataset.chatVar || "", btn.dataset.chatUnit || "", btn));
      });
    }

    function applySiteClassroomRoute() {
      const mHub = window.location.hash.match(/^#hub=?(?:[-:]?)([a-z0-9_]+)$/i);
      const qs = new URLSearchParams(window.location.search || "");
      const reqHub = (mHub && mHub[1]) ? mHub[1] : (qs.get("hub") || "").trim();
      if (reqHub) hubFilter = reqHub;

      const mLes = window.location.hash.match(/^#lesson-(.+)$/);
      if (mLes && mLes[1]) {
        const dec = decodeURIComponent(mLes[1]);
        if (lessonBundles[dec]) activeLessonId = dec;
      } else if (hubFilter) {
        const vis = getVisibleProgressionList(false);
        if (vis.length && !vis.some((p) => p.id === activeLessonId)) {
          activeLessonId = vis[0].id;
        }
      }
    }

    function renderAll() {
      renderHubFilterOptions();
      renderSidebar();
      renderActiveLesson();
    }

    async function init() {
      try {
        const qs = new URLSearchParams(window.location.search || "");
        const paramApi = (qs.get("api") || "").trim().replace(/\/+$/, "");
        if (paramApi) document.getElementById("bridgeUrlInput").value = paramApi;
        else if (localStorage.getItem("lawrence_bridge_url")) document.getElementById("bridgeUrlInput").value = localStorage.getItem("lawrence_bridge_url");
      } catch (_) {}

      applySiteClassroomRoute();
      renderAll();
      appendChat("assistant", `Welcome to SideQuestAI Classroom! Browse all levels & lessons offline, or connect your Lawrence Ollama bridge (${bridgeOllamaModel}) to schedule Q&A & visuals cleanly behind Lawrence's active heartbeat turns.`);

      try {
        const res = await fetch("./classroom_data.json");
        if (res.ok) {
          const d = await res.json();
          fullData = d;
          lessonBundles = Object.assign(lessonBundles, d.lessons || {});
          if (d.lawrence_ollama && d.lawrence_ollama.model) bridgeOllamaModel = d.lawrence_ollama.model;
          applySiteClassroomRoute();
          if (!activeLessonId || !lessonBundles[activeLessonId]) {
            const vis = getVisibleProgressionList(false);
            activeLessonId = (vis[0] && vis[0].id) || (d.master_pages && d.master_pages[0] && d.master_pages[0].id) || Object.keys(lessonBundles)[0] || "";
          }
          renderAll();
        }
      } catch (_) {}

      probeBridge(false);
    }

    document.getElementById("lessonSearchInput").addEventListener("input", renderSidebar);
    if (document.getElementById("hubFilterSelect")) {
      document.getElementById("hubFilterSelect").addEventListener("change", (e) => {
        hubFilter = e.target.value || "";
        const vis = getVisibleProgressionList(false);
        if (vis.length && !vis.some((p) => p.id === activeLessonId)) {
          activeLessonId = vis[0].id;
        }
        renderAll();
      });
    }
    document.querySelectorAll("[data-subj]").forEach((btn) => {
      btn.addEventListener("click", () => {
        subjFilter = btn.dataset.subj || "all";
        document.querySelectorAll("[data-subj]").forEach((x) => x.classList.toggle("active", x === btn));
        renderSidebar();
      });
    });
    document.querySelectorAll("#stageTabsRow [data-stage]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stageFilter = Number(btn.dataset.stage || 0);
        document.querySelectorAll("#stageTabsRow [data-stage]").forEach((x) => x.classList.toggle("active", x === btn));
        renderSidebar();
      });
    });
    const jumpSiteTrack = (delta) => {
      const list = getVisibleProgressionList(false);
      const idx = list.findIndex((p) => p.id === activeLessonId);
      const nxt = idx + delta;
      if (idx >= 0 && nxt >= 0 && nxt < list.length) {
        activeLessonId = list[nxt].id;
        scratchReveal = 99;
        renderAll();
      }
    };
    document.getElementById("prevTrackLessonBtn").addEventListener("click", () => jumpSiteTrack(-1));
    document.getElementById("nextTrackLessonBtn").addEventListener("click", () => jumpSiteTrack(1));
    document.getElementById("scheduleMathWalkBtn").addEventListener("click", () => {
      const b = lessonBundles[activeLessonId] || {};
      const title = (b.lesson && b.lesson.title) || activeLessonId;
      const skills = ((b.math_guide && b.math_guide.skills_required) || []).slice(0, 4).join(", ");
      sendScheduledPrompt(`Walk me slowly through the MATH of "${title}": explain what every symbol means, show step-by-step algebra rearrangements, calculator button order, and common math traps${skills ? " (" + skills + ")" : ""}.`);
    });
    document.getElementById("prevLevelBtn").addEventListener("click", () => {
      const lvIds = (fullData.academic_levels || []).map((l) => l.id);
      const i = lvIds.indexOf(activeLevelId);
      if (i > 0) { activeLevelId = lvIds[i - 1]; renderActiveLesson(); }
    });
    document.getElementById("nextLevelBtn").addEventListener("click", () => {
      const lvIds = (fullData.academic_levels || []).map((l) => l.id);
      const i = lvIds.indexOf(activeLevelId);
      if (i >= 0 && i < lvIds.length - 1) { activeLevelId = lvIds[i + 1]; renderActiveLesson(); }
    });
    document.getElementById("stepNextBtn").addEventListener("click", () => { scratchReveal += 1; renderActiveLesson(); });
    document.getElementById("stepAllBtn").addEventListener("click", () => { scratchReveal = 999; renderActiveLesson(); });
    document.getElementById("stepResetBtn").addEventListener("click", () => { scratchReveal = 1; renderActiveLesson(); });
    document.getElementById("connectBridgeBtn").addEventListener("click", () => probeBridge(true));
    document.getElementById("refreshQueueBtn").addEventListener("click", () => probeBridge(true));
    document.getElementById("toggleSiteQueueBtn").addEventListener("click", () => {
      const dr = document.getElementById("siteQueueDrawer");
      if (dr) {
        dr.classList.toggle("hidden");
        probeBridge(false);
      }
    });
    document.getElementById("clearSiteChatBtn").addEventListener("click", () => {
      chatMessages = [];
      const log = document.getElementById("chatLog");
      if (log) log.innerHTML = "";
      appendChat("assistant", "Chat cleared! Click any + variable button above to ask Lawrence.");
    });
    document.getElementById("scheduleAskBtn").addEventListener("click", () => sendScheduledPrompt());
    document.getElementById("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendScheduledPrompt(); }
    });
    document.getElementById("scheduleVisualBtn").addEventListener("click", async () => {
      const q = (document.getElementById("visualPromptInput").value || "").trim();
      if (!q) { showToast("Describe what curve/visual you want Lawrence to compute & fact-check.", true); return; }
      const btn = document.getElementById("scheduleVisualBtn");
      btn.disabled = true;
      btn.textContent = "🗓️ Queuing Visual...";
      try {
        const done = await scheduleClassroomJob(
          { task_type: "visual_generate", question: q, lesson_id: activeLessonId, level_id: activeLevelId, mode_id: activeModeId },
          (p) => { btn.textContent = p.status === "running" ? "⚙️ Compiling Visual..." : `🗓️ Queued (${p.ollama_model})...`; }
        );
        const vis = done.result || {};
        if (vis.published && vis.spec && vis.report) {
          lessonBundles[activeLessonId].visual_aid = vis;
          renderActiveLesson();
          showToast(`Verified visual (${vis.fact_score}/100) compiled cleanly by Lawrence!`);
        } else {
          showToast("Visual failed SymPy verification", true);
        }
      } catch (err) {
        showToast(`Schedule visual error: ${err.message || err}`, true);
      } finally {
        btn.disabled = false;
        btn.textContent = "🔬 Schedule Visual (Lawrence Ollama)";
      }
    });
    document.getElementById("scheduleReEvalBtn").addEventListener("click", async () => {
      const btn = document.getElementById("scheduleReEvalBtn");
      btn.disabled = true;
      btn.textContent = "🗓️ Scheduling...";
      try {
        const done = await scheduleClassroomJob(
          { task_type: "level_re_evaluate", lesson_id: activeLessonId, level_id: activeLevelId, mode_id: activeModeId },
          (p) => { btn.textContent = p.status === "running" ? "⚙️ Lawrence Evaluating..." : "🗓️ Queued..."; }
        );
        const lp = done.result && done.result.level_page;
        if (lp && lessonBundles[activeLessonId]) {
          lessonBundles[activeLessonId].level_pages[activeLevelId] = lp;
          renderActiveLesson();
          showToast(`Lawrence scheduled re-evaluation done for ${activeLevelId}!`);
        }
      } catch (err) {
        showToast(`Schedule re-eval error: ${err.message || err}`, true);
      } finally {
        btn.disabled = false;
        btn.textContent = "🔁 Schedule Lawrence Re-Eval";
      }
    });
    window.addEventListener("DOMContentLoaded", () => {
      init();
      const setMTab = (tab) => {
        document.body.classList.remove("m-tab-lessons", "m-tab-lesson", "m-tab-chat");
        document.body.classList.add("m-tab-" + tab);
        document.querySelectorAll(".m-nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.mtab === tab));
        if (tab === "chat") {
          const log = document.getElementById("chatLog");
          if (log) setTimeout(() => { log.scrollTop = log.scrollHeight; }, 40);
        }
      };
      document.querySelectorAll(".m-nav-btn").forEach((b) => {
        b.addEventListener("click", () => setMTab(b.dataset.mtab));
      });
      const lessonList = document.getElementById("lessonList");
      if (lessonList) {
        lessonList.addEventListener("click", (e) => {
          if (window.innerWidth <= 900 && e.target.closest(".lesson-item")) {
            setMTab("lesson");
            window.scrollTo({ top: 0, behavior: "smooth" });
          }
        });
      }
      setMTab("lesson");
    });
  </script>
  <nav class="mobile-bottom-nav" aria-label="Classroom mobile tabs">
    <button type="button" class="m-nav-btn" data-mtab="lessons"><span>📚</span><span>Lessons</span></button>
    <button type="button" class="m-nav-btn active" data-mtab="lesson"><span>📖</span><span>Lesson</span></button>
    <button type="button" class="m-nav-btn" data-mtab="chat"><span>💬</span><span>Lawrence</span></button>
  </nav>
</body>
</html>
"""


def _export_classroom_static(
    output_dir: Path,
    generated_at: str,
    textbook: Any = None,
    classroom: Any = None,
    max_uncached_visuals: Optional[int] = None,
) -> Dict[str, Any]:
    """Export interactive Lawrence Classroom to `classroom.html` + `classroom_data.json`."""
    from lawrence_classroom import (
        ACADEMIC_LEVELS,
        CURRICULUM_STAGES,
        TEACHING_MODES,
        LawrenceClassroom,
        _build_level_page_baseline,
        _mode_playbook_for_lesson,
        build_lesson_math_guide,
        extract_lesson_math_terms,
        resolve_lawrence_ollama_model,
        resolve_lawrence_ollama_url,
    )
    from lawrence_textbook import LawrenceTextbook, _open_lawrence_db

    tb = textbook or LawrenceTextbook()
    cr = classroom or LawrenceClassroom(db_path=tb.db_path, science_db=tb.science_db, textbook=tb)
    st = cr.get_classroom_state()
    master_pages = list(st.get("master_pages") or [])
    raw_tb_cat = tb.get_catalog()
    tb_lesson_ids = sorted({
        str(ls.get("id"))
        for ch in (raw_tb_cat.get("chapters") or [])
        for ls in (ch.get("lessons") or [])
        if ls.get("id")
    })

    cached_visuals: Dict[str, Dict[str, Any]] = {}
    cached_levels: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with _open_lawrence_db(cr.db_path) as conn:
        for vr in conn.execute("SELECT * FROM classroom_visuals ORDER BY updated_at ASC").fetchall():
            try:
                cached_visuals[str(vr["lesson_id"])] = {
                    "visual_id": str(vr["visual_id"]),
                    "lesson_id": str(vr["lesson_id"]),
                    "fact_score": int(vr["fact_score"] or 0),
                    "attempts": int(vr["attempts"] or 1),
                    "spec": json.loads(vr["spec_json"]),
                    "report": json.loads(vr["fact_report_json"]),
                }
            except Exception:
                continue
        for lr in conn.execute("SELECT lesson_id, level_id, page_json FROM classroom_lesson_levels").fetchall():
            try:
                cached_levels[(str(lr["lesson_id"]), str(lr["level_id"]))] = json.loads(lr["page_json"])
            except Exception:
                continue

    lessons_bundles: Dict[str, Any] = {}
    uncached_built = 0
    eff_max_uncached = int(max_uncached_visuals) if max_uncached_visuals is not None else (3 if os.getenv("PYTEST_CURRENT_TEST") else 25)
    for mp in master_pages:
        lid = str(mp.get("id") or "")
        if not lid:
            continue
        les = cr._get_lesson_any(lid)
        if not les:
            continue
        mp["is_lawrence_unique"] = bool(les.get("is_lawrence_unique"))

        vis = cached_visuals.get(lid)
        if not vis and uncached_built < eff_max_uncached:
            try:
                vis = cr.ensure_visual_for_lesson(les)
                uncached_built += 1
            except Exception:
                vis = None

        lvl_pages: Dict[str, Any] = {}
        for lv in ACADEMIC_LEVELS:
            lv_id = lv["id"]
            base_lp = _build_level_page_baseline(les, lv_id, "analogy")
            if (lid, lv_id) in cached_levels:
                merged = dict(base_lp)
                merged.update(cached_levels[(lid, lv_id)])
                lvl_pages[lv_id] = merged
            else:
                lvl_pages[lv_id] = base_lp

        playbooks = {mid: _mode_playbook_for_lesson(les, mid) for mid in TEACHING_MODES}
        primer = extract_lesson_math_terms(les, level_page=lvl_pages.get("highschool"), level_id="highschool")
        math_guide = build_lesson_math_guide(les, level_page=lvl_pages.get("highschool"), level_id="highschool")
        lessons_bundles[lid] = {
            "lesson": les,
            "level_pages": lvl_pages,
            "math_terms_primer": primer,
            "math_guide": math_guide,
            "visual_aid": vis or {},
            "angle_playbooks": playbooks,
        }

    lawrence_ollama = {
        "model": resolve_lawrence_ollama_model(),
        "url": resolve_lawrence_ollama_url(),
        "filtered": True,
        "schedule_default": True,
    }
    full_payload: Dict[str, Any] = {
        "generated_at": generated_at,
        "academic_levels": list(ACADEMIC_LEVELS),
        "stages": list(CURRICULUM_STAGES),
        "subject_hubs": list(SUBJECT_HUBS),
        "teaching_modes": list(TEACHING_MODES.values()),
        "master_pages": master_pages,
        "textbook_lesson_ids": tb_lesson_ids,
        "lawrence_ollama": lawrence_ollama,
        "lessons": lessons_bundles,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    cr_data_path = output_dir / "classroom_data.json"
    cr_html_path = output_dir / "classroom.html"
    cr_data_path.write_text(json.dumps(full_payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    starter_ids = [str(mp["id"]) for mp in master_pages[:4] if mp.get("id") in lessons_bundles]
    embedded_cr = {
        "generated_at": generated_at,
        "academic_levels": full_payload["academic_levels"],
        "stages": full_payload["stages"],
        "subject_hubs": full_payload["subject_hubs"],
        "teaching_modes": full_payload["teaching_modes"],
        "master_pages": master_pages,
        "textbook_lesson_ids": tb_lesson_ids,
        "lawrence_ollama": lawrence_ollama,
        "lessons": {lid: lessons_bundles[lid] for lid in starter_ids},
    }
    embedded_json = json.dumps(embedded_cr, ensure_ascii=False).replace("</", "<\\/")
    cr_html_path.write_text(
        CLASSROOM_HTML_TEMPLATE.replace("__EMBEDDED_CLASSROOM__", embedded_json),
        encoding="utf-8",
    )
    cr_hub_counts: Dict[str, int] = {}
    for mp in master_pages:
        hid = str(mp.get("subject_hub") or classify_lesson_hub(mp)["id"])
        cr_hub_counts[hid] = cr_hub_counts.get(hid, 0) + 1
    return {
        "classroom_lessons": len(lessons_bundles),
        "classroom_visuals": sum(1 for v in lessons_bundles.values() if v.get("visual_aid")),
        "classroom_hub_counts": cr_hub_counts,
        "classroom_ollama_model": lawrence_ollama["model"],
        "classroom_data_path": str(cr_data_path),
        "classroom_html_path": str(cr_html_path),
    }


def _export_textbook_static(output_dir: Path, generated_at: str, textbook: Any = None) -> Dict[str, Any]:
    """Export Lawrence's Living Universe Textbook to `textbook.html` + `textbook_data.json`."""
    if textbook is None:
        from lawrence_textbook import LawrenceTextbook

        textbook = LawrenceTextbook()

    catalog = textbook.get_catalog()
    lessons_by_id: Dict[str, Any] = {}
    for ch in catalog.get("chapters") or []:
        for ls in ch.get("lessons") or []:
            lid = str(ls.get("id") or "")
            if not lid:
                continue
            detail = textbook.get_lesson(lid, include_solutions=True)
            if detail:
                lessons_by_id[lid] = detail

    full_payload = {
        "generated_at": generated_at,
        "catalog": catalog,
        "lessons": lessons_by_id,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_data_path = output_dir / "textbook_data.json"
    tb_html_path = output_dir / "textbook.html"
    tb_data_path.write_text(json.dumps(full_payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    # Embed catalog + up to 4 starter lessons (prioritizing Lawrence-unique + foundation) for instant initial paint.
    starter_ids: list[str] = []
    for ch in catalog.get("chapters") or []:
        for ls in ch.get("lessons") or []:
            if ls.get("is_lawrence_unique") and ls.get("id") in lessons_by_id:
                starter_ids.append(str(ls["id"]))
                break
        if len(starter_ids) >= 2:
            break
    for ch in catalog.get("chapters") or []:
        for ls in ch.get("lessons") or []:
            lid = str(ls.get("id") or "")
            if lid in lessons_by_id and lid not in starter_ids:
                starter_ids.append(lid)
            if len(starter_ids) >= 4:
                break
        if len(starter_ids) >= 4:
            break

    embedded_tb = {
        "generated_at": generated_at,
        "catalog": catalog,
        "lessons": {lid: lessons_by_id[lid] for lid in starter_ids},
    }
    embedded_tb_json = json.dumps(embedded_tb, ensure_ascii=False).replace("</", "<\\/")
    tb_html_path.write_text(
        TEXTBOOK_HTML_TEMPLATE.replace("__EMBEDDED_TEXTBOOK__", embedded_tb_json),
        encoding="utf-8",
    )
    return {
        "textbook_lessons": len(lessons_by_id),
        "textbook_unique_lessons": int(catalog.get("unique_lessons") or 0),
        "textbook_data_path": str(tb_data_path),
        "textbook_html_path": str(tb_html_path),
    }


def _is_clean_rosetta_equation(lhs: str, rhs: str) -> bool:
    """Return True when lhs = rhs is a readable symbolic formula rather than a numeric/log stub."""
    lhs_s = (lhs or "").strip()
    rhs_s = (rhs or "").strip()
    if not lhs_s or not rhs_s or lhs_s == rhs_s:
        return False
    if len(lhs_s) > 48 or len(rhs_s) > 110:
        return False
    upper_lhs = lhs_s.upper()
    if upper_lhs.startswith(("SEC", "VERDICT", "_", "AUX")) or rhs_s.upper() in {
        "HONEST_NULL",
        "MSE",
        "TRUE",
        "FALSE",
        "NONE",
    }:
        return False
    if any(tok in rhs_s for tok in ("int(", "float(", "len(", "np.", "math.")):
        return False
    if not any(ch.isalpha() for ch in rhs_s):
        return False
    return True


def _build_frontpage_highlights(
    textbook: Any = None,
    articles: Optional[List[Dict[str, Any]]] = None,
    classroom_hub_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Assemble newest published Textbook chapters, Rosetta equations, Pedagogy & Subject Portal stats."""
    import sqlite3

    if textbook is None:
        from lawrence_textbook import LawrenceTextbook
        textbook = LawrenceTextbook()

    try:
        catalog = textbook.get_catalog() or {}
    except Exception:
        catalog = {}

    published_lessons: list[Dict[str, Any]] = []
    tb_hub_counts: Dict[str, int] = {}
    for ch in catalog.get("chapters") or []:
        part_title = str(ch.get("part_title") or ch.get("title") or "")
        for les in ch.get("lessons") or []:
            if str(les.get("status") or "").upper() != "PUBLISHED":
                continue
            hid = str(les.get("subject_hub") or ch.get("subject_hub") or "physics_foundations")
            tb_hub_counts[hid] = tb_hub_counts.get(hid, 0) + 1
            published_lessons.append(
                {
                    "id": str(les.get("id") or ""),
                    "title": str(les.get("display_title") or les.get("title") or ""),
                    "level": str(les.get("level") or "undergrad"),
                    "part_title": part_title,
                    "subject_hub": hid,
                    "critic_score": int(les.get("critic_score") or 0),
                    "is_lawrence_unique": bool(les.get("is_lawrence_unique")),
                    "badge_text": str(les.get("badge_text") or ""),
                    "problems_total": int(les.get("problems_total") or 0),
                    "updated_at": str(les.get("updated_at") or ""),
                }
            )
    published_lessons.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    newest_lessons = published_lessons[:4]

    newest_equations: list[Dict[str, Any]] = []
    teaching_strategies: list[Dict[str, Any]] = []
    rosetta_count = 0
    eq_hub_counts: Dict[str, int] = {}
    strategies_count = 0
    audits_passed = 0
    classroom_visuals_count = 0
    audit_scores: Dict[str, int] = {}

    db_path = getattr(textbook, "db_path", None)
    if db_path and Path(db_path).exists():
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "subject_knowledge_audits" in tables:
                audits_passed = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM subject_knowledge_audits WHERE passed = 1"
                    ).fetchone()[0]
                    or 0
                )
                for row in conn.execute(
                    "SELECT lesson_id, MAX(mastery_score) AS best_score "
                    "FROM subject_knowledge_audits WHERE passed = 1 GROUP BY lesson_id"
                ).fetchall():
                    if row["lesson_id"]:
                        audit_scores[str(row["lesson_id"])] = int(row["best_score"] or 0)

            if "equations" in tables:
                all_eq_rows = conn.execute(
                    "SELECT id, name, domain, lhs_expr, rhs_expr, status, COALESCE(updated_at, created_at) AS ts "
                    "FROM equations "
                    "WHERE status IN ('DISCOVERY_CANDIDATE','LEAN4_PROVED','DATA_TESTED','CANON_AXIOM') "
                    "ORDER BY COALESCE(updated_at, created_at) DESC"
                ).fetchall()
                rosetta_count = len(all_eq_rows)
                for row in all_eq_rows:
                    eq_hid = classify_text_to_hub(f"{row['domain'] or ''} {row['name'] or ''}", default_hub="physics_foundations")
                    eq_hub_counts[eq_hid] = eq_hub_counts.get(eq_hid, 0) + 1
                    lhs = str(row["lhs_expr"] or "").strip()
                    rhs = str(row["rhs_expr"] or "").strip()
                    if len(newest_equations) < 4 and _is_clean_rosetta_equation(lhs, rhs):
                        newest_equations.append(
                            {
                                "id": str(row["id"] or ""),
                                "name": str(row["name"] or ""),
                                "domain": str(row["domain"] or ""),
                                "lhs": lhs,
                                "rhs": rhs,
                                "status": str(row["status"] or ""),
                                "updated_at": str(row["ts"] or ""),
                            }
                        )

            if "teaching_strategies" in tables:
                strategies_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM teaching_strategies WHERE COALESCE(active, 1) = 1"
                    ).fetchone()[0]
                    or 0
                )
                strat_rows = conn.execute(
                    "SELECT strategy_id, title, mode_tag, effectiveness_score, understood_wins, confused_losses "
                    "FROM teaching_strategies WHERE COALESCE(active, 1) = 1 "
                    "ORDER BY effectiveness_score DESC, COALESCE(updated_at, created_at) DESC LIMIT 4"
                ).fetchall()
                for row in strat_rows:
                    teaching_strategies.append(
                        {
                            "strategy_id": str(row["strategy_id"] or ""),
                            "title": str(row["title"] or ""),
                            "mode_tag": str(row["mode_tag"] or ""),
                            "effectiveness_score": round(float(row["effectiveness_score"] or 0.0), 3),
                            "understood_wins": int(row["understood_wins"] or 0),
                            "confused_losses": int(row["confused_losses"] or 0),
                        }
                    )

            if "classroom_visuals" in tables:
                classroom_visuals_count = int(
                    conn.execute("SELECT COUNT(*) FROM classroom_visuals").fetchone()[0] or 0
                )
            conn.close()
        except Exception:
            pass

    for les in newest_lessons:
        lid = les["id"]
        if lid in audit_scores:
            les["gate3_score"] = audit_scores[lid]
        else:
            try:
                full = textbook.get_lesson(lid) or {}
                kv = full.get("knowledge_verification") or {}
                if kv.get("passed"):
                    les["gate3_score"] = int(kv.get("mastery_score") or 0)
            except Exception:
                pass

    disp_hub_counts: Dict[str, int] = {}
    for a in (articles or []):
        hid = str(a.get("subject_hub") or classify_article_hub(a)["id"])
        disp_hub_counts[hid] = disp_hub_counts.get(hid, 0) + 1
    cr_hubs = classroom_hub_counts or {}

    subject_portal: List[Dict[str, Any]] = []
    for h in SUBJECT_HUBS:
        hid = h["id"]
        dc = disp_hub_counts.get(hid, 0)
        tc = tb_hub_counts.get(hid, 0)
        cc = cr_hubs.get(hid, 0)
        ec = eq_hub_counts.get(hid, 0)
        if dc or tc or cc or ec:
            subject_portal.append({
                **h,
                "dispatches_count": dc,
                "textbook_count": tc,
                "classroom_count": cc,
                "equations_count": ec,
            })

    return {
        "newest_lessons": newest_lessons,
        "newest_equations": newest_equations,
        "teaching_strategies": teaching_strategies,
        "subject_hubs": list(SUBJECT_HUBS),
        "subject_portal": subject_portal,
        "counts": {
            "textbook_lessons": int(catalog.get("total_lessons") or len(published_lessons)),
            "unique_lessons": int(
                catalog.get("unique_lessons")
                or sum(1 for item in published_lessons if item.get("is_lawrence_unique"))
            ),
            "rosetta_equations": rosetta_count,
            "teaching_strategies": strategies_count,
            "audits_passed": audits_passed,
            "classroom_visuals": classroom_visuals_count,
        },
    }


def _build_sciencebot_stats_snapshot(
    bot: Any,
    generated_at: str,
    *,
    classroom_lessons: int = 0,
    classroom_visuals: int = 0,
    textbook_lessons: int = 0,
) -> Dict[str, Any]:
    """Build a compact public telemetry snapshot for sidequestai.org and stats.json."""
    import sqlite3 as _sq
    from datetime import timedelta

    db_path = Path(getattr(bot, "DB_FILE", BASE_DIR / "memory" / "science.db"))
    cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
    active_model = str(os.getenv("SCIENCEBOT_VERSION_NAME") or os.getenv("HEAVY_MODEL") or "sciencebot-mk7-8b").strip()
    conc = max(1, min(6, int(os.getenv("SCIENCE_CONCURRENT_CYCLES", "1") or "1")))

    def _empty_mission() -> Dict[str, Any]:
        return {
            "goal": 1000, "total_cycles": 0, "verified": 0, "pass_pct": 0.0,
            "avg_novelty": 0.0, "unique_leads": 0, "strict_frontier_85": 0,
            "data_first": 0, "strong_70": 0, "cycles_24h": 0, "verified_24h": 0,
        }

    mk6_mission: Dict[str, Any] = _empty_mission()
    mk7_mission: Dict[str, Any] = _empty_mission()
    mk8_mission: Dict[str, Any] = _empty_mission()
    all_time: Dict[str, Any] = {
        "total_cycles": 0, "total_verified": 0, "pass_pct": 0.0,
        "all_time_unique": 0, "all_time_data_first": 0, "strict_frontier_85": 0,
    }
    generations: List[Dict[str, Any]] = []
    mk_history: List[Dict[str, Any]] = []

    if db_path.is_file():
        try:
            with contextlib.closing(_sq.connect(db_path, timeout=10.0)) as conn:
                r_all = conn.execute(
                    """
                    SELECT COUNT(*),
                           COALESCE(SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN verified=1 AND is_unique=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN verified=1 AND data_first=1 THEN 1 ELSE 0 END), 0),
                           COALESCE(SUM(CASE WHEN verified=1 AND novelty_score>=85 THEN 1 ELSE 0 END), 0)
                    FROM articles
                    """
                ).fetchone()
                if r_all:
                    tot_a, ver_a = int(r_all[0] or 0), int(r_all[1] or 0)
                    all_time = {
                        "total_cycles": tot_a,
                        "total_verified": ver_a,
                        "pass_pct": round(100.0 * ver_a / tot_a, 1) if tot_a else 0.0,
                        "all_time_unique": int(r_all[2] or 0),
                        "all_time_data_first": int(r_all[3] or 0),
                        "strict_frontier_85": int(r_all[4] or 0),
                    }
                def _query_mission(like_pat: str) -> Dict[str, Any]:
                    row = conn.execute(
                        """
                        SELECT COUNT(*),
                               COALESCE(SUM(CASE WHEN verified=1 AND experiment_passed=1 THEN 1 ELSE 0 END), 0),
                               COALESCE(ROUND(AVG(CASE WHEN verified=1 THEN novelty_score END), 1), 0.0),
                               COALESCE(SUM(CASE WHEN verified=1 AND is_unique=1 THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN verified=1 AND novelty_score>=85 THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN verified=1 AND data_first=1 THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN verified=1 AND novelty_score>=70 AND novelty_score<85 THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN created_at>=? THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN verified=1 AND created_at>=? THEN 1 ELSE 0 END), 0),
                               MAX(CASE WHEN verified=1 THEN created_at END)
                        FROM articles
                        WHERE sciencebot_version LIKE ?
                        """,
                        (cutoff_24h, cutoff_24h, like_pat),
                    ).fetchone()
                    if not row:
                        return _empty_mission()
                    tot_m, ver_m = int(row[0] or 0), int(row[1] or 0)
                    return {
                        "goal": 1000,
                        "total_cycles": tot_m,
                        "verified": ver_m,
                        "pass_pct": round(100.0 * ver_m / tot_m, 1) if tot_m else 0.0,
                        "avg_novelty": float(row[2] or 0.0),
                        "unique_leads": int(row[3] or 0),
                        "strict_frontier_85": int(row[4] or 0),
                        "data_first": int(row[5] or 0),
                        "strong_70": int(row[6] or 0),
                        "cycles_24h": int(row[7] or 0),
                        "verified_24h": int(row[8] or 0),
                        "latest_verified_at": str(row[9] or ""),
                    }

                mk6_mission = _query_mission("sciencebot-mk6%")
                mk7_mission = _query_mission("sciencebot-mk7%")
                mk8_mission = _query_mission("sciencebot-mk8%")
                mk_history_meta = (
                    ("Mk2", "sciencebot-mk2%", "4B", "Tier 1 · Single-Script Sandbox", "Early synthetic physics & basic GWTC/Exoplanet single-script checks."),
                    ("Mk3", "sciencebot-mk3%", "4B", "Tier 2 · 6-Step Method + Null Discipline", "Added <think> DPO auditing, strict VERDICT=HONEST_NULL bounds, and format gates."),
                    ("Mk4", "sciencebot-mk4%", "8B", "Tier 2.5 · 4B -> 8B Parameter Jump", "First Qwen3-8B model on Tier 2 workload — pass rate surged from 31.5% to 63.3%."),
                    ("Mk5", "sciencebot-mk5%", "8B", "Tier 3 · Multi-Section Sharded Referee", "2–6 independent verified sections/paper + MathWhiz Foundation Gate + AST anti-mock firewall."),
                    ("Mk6", "sciencebot-mk6%", "8B", "Tier 4 · 2/3 Real-World Catalogs + Holdout Splits", "Doubled real-data share (33% -> 66.5%) with zero-spoiler Discovery/Holdout splits + >=200 permutation nulls."),
                    ("Mk7", "sciencebot-mk7%", "8B", "Tier 5 · 18 Real Catalogs + Black Holes & LIGO HDF5", "Expanded to 18 real catalogs (41,941 rows: BlackCAT, SMBH, CERN, SuperCon, IAEA, PDB, NOAA) + 9 LIGO HDF5 events + Kerr GPU Lab."),
                    ("Mk8", "sciencebot-mk8%", "8B", "Tier 5+ · Lateral Mastery & Repair Specialist", "Lean 3.3k AST-clean real-catalog corpus + margin-capped DPO + real-catalog RLVR (83.3% Capability Gate, 100% AST clean)."),
                )
                mk_history: List[Dict[str, Any]] = []
                for label, pat, sz, tier, hardness in mk_history_meta:
                    rg = conn.execute(
                        """
                        SELECT COUNT(*),
                               COALESCE(SUM(CASE WHEN verified=1 THEN 1 ELSE 0 END), 0),
                               COALESCE(ROUND(AVG(CASE WHEN verified=1 THEN novelty_score END), 1), 0.0),
                               COALESCE(SUM(CASE WHEN verified=1 AND data_first=1 THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN data_first=1 THEN 1 ELSE 0 END), 0),
                               COALESCE(SUM(CASE WHEN verified=1 AND is_unique=1 THEN 1 ELSE 0 END), 0)
                        FROM articles WHERE sciencebot_version LIKE ?
                        """,
                        (pat,),
                    ).fetchone()
                    gt = int(rg[0] or 0) if rg else 0
                    gv = int(rg[1] or 0) if rg else 0
                    df_tot = int(rg[4] or 0) if rg else 0
                    if gt > 0:
                        generations.append({
                            "label": label,
                            "cycles": gt,
                            "verified": gv,
                            "pass_pct": round(100.0 * gv / gt, 1) if gt else 0.0,
                            "avg_novelty": float(rg[2] or 0.0),
                            "data_first": int(rg[3] or 0),
                        })
                    mk_history.append({
                        "label": label,
                        "size": sz,
                        "tier": tier,
                        "hardness": hardness,
                        "cycles": gt,
                        "verified": gv,
                        "pass_pct": round(100.0 * gv / gt, 1) if gt else 0.0,
                        "real_data_share_pct": round(100.0 * df_tot / gt, 1) if gt else 0.0,
                        "avg_novelty": float(rg[2] or 0.0) if rg else 0.0,
                        "data_first": int(rg[3] or 0) if rg else 0,
                        "unique_leads": int(rg[5] or 0) if rg else 0,
                    })
        except Exception:
            pass

    lawrence_stats: Dict[str, Any] = {
        "principles_count": 0, "equations_count": 0, "episodes_total": 0,
        "confirmed_meta_hypotheses": 0, "classroom_lessons": int(classroom_lessons),
        "classroom_visuals": int(classroom_visuals), "textbook_lessons": int(textbook_lessons),
    }
    lesson_progress: Dict[str, Any] = {
        "total_lessons": int(textbook_lessons),
        "published_lessons": int(textbook_lessons),
        "levels": {"intro": 0, "undergrad": 0, "phd": 0},
        "visuals_count": int(classroom_visuals),
        "adapted_level_pages": 0,
        "adapted_lessons_count": 0,
        "practice_total": 0,
        "practice_solved": 0,
        "audits_total": 0,
        "audits_passed": 0,
        "topics_mastered": 0,
        "mastery_pct": 0.0,
        "pillars": [],
        "latest_topic": "",
        "latest_pillar": "",
        "latest_score": 0,
        "student_level": "",
        "recommended_lesson_id": "",
        "student_xp": 0,
        "badges_unlocked": 0,
    }
    law_db = BASE_DIR / "memory" / "lawrence.db"
    if law_db.is_file():
        try:
            with contextlib.closing(_sq.connect(law_db, timeout=8.0)) as lconn:
                tbls = {r[0] for r in lconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "principles" in tbls:
                    lawrence_stats["principles_count"] = int(lconn.execute("SELECT COUNT(*) FROM principles").fetchone()[0] or 0)
                if "equations" in tbls:
                    lawrence_stats["equations_count"] = int(lconn.execute("SELECT COUNT(*) FROM equations").fetchone()[0] or 0)
                if "episodes" in tbls:
                    lawrence_stats["episodes_total"] = int(lconn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] or 0)
                if "meta_hypotheses" in tbls:
                    lawrence_stats["confirmed_meta_hypotheses"] = int(
                        lconn.execute("SELECT COUNT(*) FROM meta_hypotheses WHERE status='CONFIRMED'").fetchone()[0] or 0
                    )
                if "textbook_lessons" in tbls:
                    lesson_progress["total_lessons"] = int(lconn.execute("SELECT COUNT(*) FROM textbook_lessons").fetchone()[0] or 0)
                    lesson_progress["published_lessons"] = int(
                        lconn.execute("SELECT COUNT(*) FROM textbook_lessons WHERE UPPER(COALESCE(status,''))='PUBLISHED'").fetchone()[0] or 0
                    )
                    for lvl, cnt in lconn.execute("SELECT LOWER(COALESCE(level,'')), COUNT(*) FROM textbook_lessons GROUP BY LOWER(COALESCE(level,''))").fetchall():
                        if lvl in lesson_progress["levels"]:
                            lesson_progress["levels"][lvl] = int(cnt or 0)
                if "classroom_visuals" in tbls:
                    lesson_progress["visuals_count"] = int(lconn.execute("SELECT COUNT(*) FROM classroom_visuals").fetchone()[0] or 0)
                if "classroom_lesson_levels" in tbls:
                    rlv = lconn.execute("SELECT COUNT(DISTINCT lesson_id), COUNT(*) FROM classroom_lesson_levels").fetchone()
                    if rlv:
                        lesson_progress["adapted_lessons_count"] = int(rlv[0] or 0)
                        lesson_progress["adapted_level_pages"] = int(rlv[1] or 0)
                if "practice_problems" in tbls:
                    lesson_progress["practice_total"] = int(lconn.execute("SELECT COUNT(*) FROM practice_problems").fetchone()[0] or 0)
                if "student_attempts" in tbls:
                    lesson_progress["practice_solved"] = int(
                        lconn.execute("SELECT COUNT(DISTINCT problem_id) FROM student_attempts WHERE is_correct=1").fetchone()[0] or 0
                    )
                if "subject_knowledge_audits" in tbls:
                    ra = lconn.execute(
                        "SELECT COUNT(*), COALESCE(SUM(CASE WHEN passed=1 THEN 1 ELSE 0 END), 0), "
                        "COUNT(DISTINCT CASE WHEN passed=1 THEN topic END) FROM subject_knowledge_audits"
                    ).fetchone()
                    if ra:
                        lesson_progress["audits_total"] = int(ra[0] or 0)
                        lesson_progress["audits_passed"] = int(ra[1] or 0)
                        lesson_progress["topics_mastered"] = int(ra[2] or 0)
                    plabels = {
                        "frontier_a": "Frontier A · Spacetime",
                        "frontier_b": "Frontier B · Cosmology",
                        "frontier_c": "Frontier C · Quantum",
                        "math": "Math Curriculum",
                        "discovery_lab": "Discovery Lab",
                    }
                    p_rows = []
                    for pil, tot, pas, avg_sc in lconn.execute(
                        "SELECT COALESCE(pillar,'general'), COUNT(*), "
                        "COALESCE(SUM(CASE WHEN passed=1 THEN 1 ELSE 0 END), 0), "
                        "COALESCE(ROUND(AVG(mastery_score), 1), 0.0) "
                        "FROM subject_knowledge_audits GROUP BY COALESCE(pillar,'general') ORDER BY COUNT(*) DESC"
                    ).fetchall():
                        t_i, p_i = int(tot or 0), int(pas or 0)
                        p_rows.append({
                            "key": str(pil),
                            "label": plabels.get(str(pil), str(pil).replace("_", " ").title()),
                            "passed": p_i,
                            "total": t_i,
                            "pass_pct": round(100.0 * p_i / t_i, 1) if t_i else 0.0,
                            "avg_score": float(avg_sc or 0.0),
                        })
                    lesson_progress["pillars"] = p_rows
                    rl = lconn.execute(
                        "SELECT topic, pillar, mastery_score FROM subject_knowledge_audits "
                        "WHERE passed=1 ORDER BY created_at DESC LIMIT 1"
                    ).fetchone()
                    if rl:
                        lesson_progress["latest_topic"] = str(rl[0] or "")[:110]
                        lesson_progress["latest_pillar"] = str(rl[1] or "")
                        lesson_progress["latest_score"] = int(round(float(rl[2] or 0)))
                if "student_profile" in tbls:
                    sp = lconn.execute("SELECT recommended_level, recommended_lesson_id FROM student_profile LIMIT 1").fetchone()
                    if sp:
                        lesson_progress["student_level"] = str(sp[0] or "")
                        lesson_progress["recommended_lesson_id"] = str(sp[1] or "")
                if "student_achievements" in tbls:
                    sa = lconn.execute("SELECT COUNT(*), COALESCE(SUM(xp), 0) FROM student_achievements").fetchone()
                    if sa:
                        lesson_progress["badges_unlocked"] = int(sa[0] or 0)
                        lesson_progress["student_xp"] = int(sa[1] or 0)
                denom = max(1, lesson_progress["total_lessons"])
                lesson_progress["mastery_pct"] = min(100.0, round(100.0 * lesson_progress["topics_mastered"] / denom, 1)) if lesson_progress["total_lessons"] else 0.0
        except Exception:
            pass

    mathwhiz_stats: Dict[str, Any] = {
        "verified_equations": 0, "theorems_proved": 0, "lean4_verified": 0,
        "frontier_proved": 0, "open_frontier_proved": 0, "latest_checkpoint_id": 0,
        "lean4_last_24h": 0, "theorems_last_24h": 0,
        "real_benchmark_proved": 0, "minif2f_proved": 0, "curated_pack_proved": 0,
        "putnam_proved": 0, "compfiles_proved": 0, "prover_model": "goedel-prover-8b",
    }
    mw_db = BASE_DIR.parent / "mathwhiz" / "data" / "math_whiz.db"
    mw_src = BASE_DIR.parent / "mathwhiz" / "src"
    if mw_db.is_file():
        try:
            if mw_src.is_dir() and str(mw_src) not in sys.path:
                sys.path.insert(0, str(mw_src))
            from math_whiz.memory import ExperienceStore  # type: ignore

            mw_s = ExperienceStore(mw_db).get_stats() or {}
            ck = mw_s.get("active_checkpoint") or {}
            # Read active prover model from mathwhiz/.env if present
            prover_model = "goedel-prover-8b"
            mw_env = BASE_DIR.parent / "mathwhiz" / ".env"
            if mw_env.is_file():
                for _ln in mw_env.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if _ln.startswith("MATH_WHIZ_PROVER_MODEL="):
                        prover_model = _ln.split("=", 1)[1].strip() or prover_model
                        break
            # Exact real-benchmark breakdown from stage8_queue
            real_b = {"minif2f": 0, "packs": 0, "putnam": 0, "compfiles": 0}
            try:
                import sqlite3 as _sq_mw
                with _sq_mw.connect(mw_db) as mconn:
                    row_b = mconn.execute(
                        "SELECT "
                        "COALESCE(SUM(CASE WHEN source LIKE 'comp9:minif2f%' THEN 1 ELSE 0 END), 0), "
                        "COALESCE(SUM(CASE WHEN source LIKE 'pack:%' THEN 1 ELSE 0 END), 0), "
                        "COALESCE(SUM(CASE WHEN source LIKE 'comp9:putnam%' THEN 1 ELSE 0 END), 0), "
                        "COALESCE(SUM(CASE WHEN source LIKE 'comp9:compfiles%' THEN 1 ELSE 0 END), 0) "
                        "FROM stage8_queue WHERE status='PROVED'"
                    ).fetchone()
                    if row_b:
                        real_b = {"minif2f": int(row_b[0]), "packs": int(row_b[1]), "putnam": int(row_b[2]), "compfiles": int(row_b[3])}
            except Exception:
                pass
            real_total = real_b["minif2f"] + real_b["packs"] + real_b["putnam"] + real_b["compfiles"]
            mathwhiz_stats = {
                "verified_equations": int(mw_s.get("completed_equations") or 0),
                "theorems_proved": int(mw_s.get("theorems_proved") or 0),
                "lean4_verified": int(mw_s.get("lean4_verified") or 0),
                "frontier_proved": int(mw_s.get("frontier_proved") or 0),
                "open_frontier_proved": int(mw_s.get("open_frontier_proved") or 0),
                "latest_checkpoint_id": int(ck.get("id") or 0),
                "lean4_last_24h": int(mw_s.get("lean4_last_24h") or 0),
                "theorems_last_24h": int(mw_s.get("theorems_last_24h") or 0),
                "real_benchmark_proved": real_total,
                "minif2f_proved": real_b["minif2f"],
                "curated_pack_proved": real_b["packs"],
                "putnam_proved": real_b["putnam"],
                "compfiles_proved": real_b["compfiles"],
                "prover_model": prover_model,
            }
        except Exception:
            pass

    is_mk8 = "mk8" in active_model.lower()
    is_mk7 = "mk7" in active_model.lower() and not is_mk8
    active_gen = "Mk8" if is_mk8 else ("Mk7" if is_mk7 else "Mk6")
    next_gen = "Mk9" if is_mk8 else ("Mk8" if is_mk7 else "Mk7")
    active_mission = mk8_mission if is_mk8 else (mk7_mission if is_mk7 else mk6_mission)

    return {
        "generated_at": generated_at,
        "active_model": active_model,
        "active_gen": active_gen,
        "next_gen": next_gen,
        "concurrent_cycles": conc,
        "compute_label": "AMD Radeon RX 9060 XT (16 GB ROCm Local GPU)",
        "active_mission": active_mission,
        "mk8_mission": mk8_mission,
        "mk7_mission": mk7_mission,
        "mk6_mission": mk6_mission,
        "all_time": all_time,
        "generations": generations,
        "mk_history": mk_history,
        "lawrence": lawrence_stats,
        "lesson_progress": lesson_progress,
        "mathwhiz": mathwhiz_stats,
    }


def export_site(
    output_dir: Path = SITE_DIR,
    bot: Any = None,
    textbook: Any = None,
    classroom: Any = None,
) -> Dict[str, Any]:
    """Export ScienceBot articles, dictionary index, and status into static site files."""
    if bot is None:
        bot = ScienceBot()
    if textbook is None:
        from lawrence_textbook import LawrenceTextbook
        textbook = LawrenceTextbook()
    from author_outreach import enrich_articles_with_authors
    generated_at = datetime.now(timezone.utc).isoformat()
    all_published = [
        a for a in bot._load_articles_from_db(limit=5000)
        if len(str(a.get("think_trace") or "").strip()) >= 15
        and "during host reboot" not in str(a.get("critic_takeaway") or "")
    ]
    enriched_articles = enrich_articles_with_authors(list(all_published), max_lookups=25)
    for a in enriched_articles:
        h = classify_article_hub(a)
        a["subject_hub"] = h["id"]
        a["subject_hub_label"] = h["label"]
        a["subject_hub_icon"] = h["icon"]

    tb_summary = _export_textbook_static(output_dir=output_dir, generated_at=generated_at, textbook=textbook)
    cr_summary = _export_classroom_static(output_dir=output_dir, generated_at=generated_at, textbook=textbook, classroom=classroom)
    sb_stats = _build_sciencebot_stats_snapshot(
        bot=bot,
        generated_at=generated_at,
        classroom_lessons=int(cr_summary.get("classroom_lessons") or 0),
        classroom_visuals=int(cr_summary.get("classroom_visuals") or 0),
        textbook_lessons=int(tb_summary.get("textbook_lessons") or 0),
    )

    payload: Dict[str, Any] = {
        "generated_at": generated_at,
        "sciencebot_stats": sb_stats,
        "index": bot.build_dictionary_index(),
        "subject_hubs": list(SUBJECT_HUBS),
        "articles": enriched_articles,
        "highlights": _build_frontpage_highlights(
            textbook=textbook,
            articles=enriched_articles,
            classroom_hub_counts=cr_summary.get("classroom_hub_counts"),
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "data.json"
    html_path = output_dir / "index.html"
    stats_path = output_dir / "stats.json"

    # Keep data.json comfortably below Cloudflare Pages' 25 MiB per-file limit:
    # preserve full `think_trace` on the 200 most recent articles and omit archived raw CoT traces.
    compact_articles = [
        (art if idx < 200 or not art.get("think_trace") else {**art, "think_trace": ""})
        for idx, art in enumerate(enriched_articles)
    ]
    compact_payload = {**payload, "articles": compact_articles}
    json_text = json.dumps(compact_payload, separators=(",", ":"), ensure_ascii=False)
    data_path.write_text(json_text, encoding="utf-8")
    stats_path.write_text(json.dumps(sb_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export full public database of all papers tried (verified + unsolved) for external bots to retry
    papers_path = output_dir / "papers_tried.json"
    try:
        import re as _re
        import sqlite3 as _sq
        db_path = getattr(bot, "DB_FILE", BASE_DIR / "memory" / "science.db")
        agg: Dict[str, Dict[str, Any]] = {}
        with contextlib.closing(_sq.connect(db_path)) as conn, conn:
            for url, title, domain, ver, pub, ts in conn.execute(
                "SELECT source_url, source_title, domain, verified, published, created_at FROM articles WHERE length(trim(coalesce(source_url, ''))) > 0 ORDER BY created_at DESC"
            ).fetchall():
                u = str(url or "").strip()
                m = _re.search(r"(\d{4}\.\d{4,5})", u)
                key = f"arxiv:{m.group(1)}" if m else u.lower().rstrip("/")
                rec = agg.setdefault(key, {
                    "paper_key": key,
                    "arxiv_id": m.group(1) if m else "",
                    "source_url": u,
                    "source_title": str(title or "").strip(),
                    "domain": str(domain or "").strip(),
                    "attempts": 0,
                    "verified_count": 0,
                    "rejected_count": 0,
                    "last_tried_at": str(ts or ""),
                })
                rec["attempts"] += 1
                if ver and pub:
                    rec["verified_count"] += 1
                else:
                    rec["rejected_count"] += 1
        papers_list = []
        for rec in agg.values():
            rec["status"] = "verified" if rec["verified_count"] > 0 else "needs_retry"
            papers_list.append(rec)
        papers_list.sort(key=lambda x: x["last_tried_at"], reverse=True)
        papers_path.write_text(
            json.dumps({"generated_at": payload["generated_at"], "total_papers": len(papers_list), "papers": papers_list}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass

    # Keep inline fallback compact so index.html loads fast while data.json serves all articles.
    embedded_payload = {**payload, "articles": enriched_articles[:100]}
    embedded_json = json.dumps(embedded_payload, ensure_ascii=False).replace("</", "<\\/")
    html_text = HTML_TEMPLATE.replace("__EMBEDDED_DATA__", embedded_json)
    html_path.write_text(html_text, encoding="utf-8")

    return {
        "data_path": str(data_path),
        "html_path": str(html_path),
        "stats_path": str(stats_path),
        "article_count": len(payload["articles"]),
        "total_terms": payload["index"].get("total_terms", 0),
        **tb_summary,
        **cr_summary,
    }


def _merge_remote_feed(bot: Any) -> int:
    """Pull origin/main feed and merge any unseen valid article IDs into local ScienceBot DB."""
    repo_root = BASE_DIR.parent
    git_bin = shutil.which("git")
    if not git_bin:
        return 0
    try:
        from sharded_science import detect_empirical_integrity_issue
        import science_bot as _sb_mod
        _degenerate_output_reason = _sb_mod._degenerate_output_reason
        _looks_like_prompt_leak_title = _sb_mod._looks_like_prompt_leak_title
    except Exception:
        _sb_mod = None
        detect_empirical_integrity_issue = None
        _degenerate_output_reason = None
        _looks_like_prompt_leak_title = None
    try:
        subprocess.run(
            [git_bin, "-C", str(repo_root), "fetch", "origin", "main"],
            capture_output=True,
            text=True,
            timeout=25,
        )
        show = subprocess.run(
            [git_bin, "-C", str(repo_root), "show", "origin/main:hive_mind/memory/science_feed.json"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if show.returncode != 0 or not show.stdout.strip():
            return 0
        remote_data = json.loads(show.stdout)
        remote_feed = remote_data.get("feed", []) if isinstance(remote_data, dict) else []
        purged_ids: set[str] = set()
        purge_file = BASE_DIR / "memory" / "training" / "purged_frankenstein_mk3_rows.jsonl"
        if purge_file.exists():
            for ln in purge_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.strip():
                    try:
                        pid = json.loads(ln).get("id")
                        if pid:
                            purged_ids.add(str(pid))
                    except Exception:
                        pass
        local_ids = {str(a.get("id")) for a in (getattr(bot, "feed", None) or []) if a.get("id")}
        # Include ALL local DB IDs (including demoted verified=0 rows) so re-audited junk never re-imports
        try:
            import sqlite3 as _sq_merge
            db_p = Path(
                (_sb_mod.DB_FILE if (_sb_mod is not None and getattr(_sb_mod, "DB_FILE", None)) else None)
                or getattr(bot, "DB_FILE", BASE_DIR / "memory" / "science.db")
            )
            if db_p.exists():
                with contextlib.closing(_sq_merge.connect(db_p)) as conn:
                    for (db_id,) in conn.execute("SELECT id FROM articles").fetchall():
                        if db_id:
                            local_ids.add(str(db_id))
        except Exception:
            pass
        added = 0
        for item in remote_feed:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            iid = str(item["id"])
            if iid in local_ids or iid in purged_ids:
                continue
            title_s = str(item.get("title") or "")
            if "jupititor" in title_s.lower():
                continue
            if "during host reboot" in str(item.get("critic_takeaway") or "") or len(str(item.get("think_trace") or "").strip()) < 15:
                continue
            if _looks_like_prompt_leak_title is not None and _looks_like_prompt_leak_title(title_s):
                continue
            code_s = str(item.get("experiment_code") or "")
            out_s = str(item.get("experiment_output") or "")
            if _degenerate_output_reason is not None and _degenerate_output_reason(out_s):
                continue
            if detect_empirical_integrity_issue is not None and detect_empirical_integrity_issue(code_s, out_s):
                continue
            bot._upsert_article_db(item)
            added += 1
        if added:
            bot.feed = bot._load_articles_from_db()
            bot._save_state()
        return added
    except Exception:
        return 0


def _push_git_sync() -> bool:
    """Commit and push merged science_feed.json + site/ to origin/main (best-effort)."""
    repo_root = BASE_DIR.parent
    git_bin = shutil.which("git")
    if not git_bin:
        return False
    try:
        subprocess.run(
            [git_bin, "-C", str(repo_root), "add", "hive_mind/memory/science_feed.json", "hive_mind/site/"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        diff = subprocess.run(
            [git_bin, "-C", str(repo_root), "diff", "--cached", "--quiet"],
            timeout=10,
        )
        if diff.returncode != 0:
            subprocess.run(
                [git_bin, "-C", str(repo_root), "commit", "-m", "Auto-sync ScienceBot articles"],
                capture_output=True,
                text=True,
                timeout=20,
            )
        subprocess.run(
            [git_bin, "-C", str(repo_root), "pull", "--no-rebase", "-X", "ours", "origin", "main"],
            capture_output=True,
            text=True,
            timeout=25,
        )
        push = subprocess.run(
            [git_bin, "-C", str(repo_root), "push", "origin", "main"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return push.returncode == 0
    except Exception:
        return False


def deploy_site(
    output_dir: Path = SITE_DIR,
    bot: Any = None,
    project_name: str = "sidequestai",
    branch: str = "main",
) -> Dict[str, Any]:
    """Merge remote GitHub feed, export static site, push Git sync, and deploy to Cloudflare Pages."""
    with _DEPLOY_LOCK:
        if bot is None:
            bot = ScienceBot()
        merged = _merge_remote_feed(bot)
        bot._save_state()
        summary = export_site(output_dir=output_dir, bot=bot)
        git_synced = _push_git_sync()

        wrangler_bin = shutil.which("wrangler")
        npx_bin = shutil.which("npx")
        if wrangler_bin:
            base_cmd = [wrangler_bin]
        elif npx_bin:
            base_cmd = [npx_bin, "--yes", "wrangler"]
        else:
            return {**summary, "merged_from_remote": merged, "git_synced": git_synced, "deployed": False, "error": "wrangler/npx not found on PATH"}
        cmd = base_cmd + [
            "pages",
            "deploy",
            str(output_dir),
            f"--project-name={project_name}",
            f"--branch={branch}",
            "--commit-dirty=true",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(BASE_DIR.parent),
            capture_output=True,
            text=True,
            timeout=120,
        )
        return {
            **summary,
            "merged_from_remote": merged,
            "git_synced": git_synced,
            "deployed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-600:] if proc.stdout else "",
            "stderr": proc.stderr[-600:] if proc.stderr else "",
        }


if __name__ == "__main__":
    summary = export_site()
    print(json.dumps(summary, indent=2))

