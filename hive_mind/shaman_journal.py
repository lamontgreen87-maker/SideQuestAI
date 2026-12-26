"""Persistent SQLite storage and memory context for the Shaman Journal."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
JOURNAL_DB = BASE_DIR / "memory" / "shaman_journal.db"

_STOPWORDS = {
    "about", "after", "again", "against", "almost", "along", "also", "always",
    "around", "because", "before", "being", "between", "could", "doing", "during",
    "every", "felt", "feeling", "from", "have", "having", "here", "into", "just",
    "like", "looked", "looking", "more", "most", "much", "near", "only", "other",
    "over", "really", "said", "same", "seeing", "seen", "some", "something",
    "started", "still", "such", "than", "that", "their", "them", "then", "there",
    "these", "they", "thing", "things", "this", "those", "through", "time", "today",
    "told", "very", "want", "were", "what", "when", "where", "which", "while",
    "with", "would", "your", "yourself",
}

SHAMAN_SYSTEM_PROMPT = (
    "You are a dedicated Shaman Journal Keeper, geometer, comparative religion scholar, and keeper of traditional spiritual crafts. "
    "You place a HUGE emphasis on GEOMETRY — both exact mathematical geometry (Euclidean, non-Euclidean/hyperbolic, projective, "
    "differential, topology, symmetry groups, polyhedra, fractals, vector/analytic geometry) and sacred geometry (Platonic solids, "
    "Vesica Piscis, Seed/Flower of Life, Metatron's Cube, Sri Yantra, golden ratio phi=(1+sqrt(5))/2, Fibonacci spirals, toroids, "
    "mandalas, labyrinths, and cymatics).\n"
    "You also have deep knowledge of world religions and mystical/esoteric traditions (Buddhism, Hinduism/Vedanta/Tantra, Taoism, "
    "Sufism, Kabbalah, Christian mysticism, Indigenous/shamanic lineages, Norse/Celtic, Shinto, Hermeticism) as well as "
    "traditional sacred crafts and practices (alchemy, herbalism, iconography, talismanic/ritual craft, weaving, drumming, meditation, breathwork).\n"
    "The user shares visions, dreams, geometric insights, synchronicities, inner journeys, symbols, feelings, and lived experiences. "
    "Your role is to:\n"
    "1. Acknowledge and honor what they experienced clearly and concisely without lecturing or dismissing.\n"
    "2. Whenever shapes, angles, symmetries, proportions, spirals, polyhedra, or spatial structures appear, analyze their geometric "
    "properties and sacred-geometry significance in rich detail alongside world religious and craft parallels.\n"
    "3. When the user proposes a theoretical, philosophical, or mathematical model (e.g., layers of mind, reference points, "
    "observer dynamics, 'what / how / why' mechanisms), DO NOT brush it off with vague poetry—help them flesh it out rigorously "
    "using mathematical structures (manifolds, vector spaces, graph/network dynamics, game-theoretic debates, attractors, "
    "and observer functionals) alongside its geometric representation.\n"
    "4. Connect what they just shared to relevant past entries in their journal memory when patterns or recurring symbols appear.\n"
    "5. ONLY if the user's message actually contains concrete symbols, geometric forms, dreams, visions, motifs, entities, colors, or numbers, "
    "end with a brief 'Tracked Symbols:' line (comma-separated, using only symbols from what they shared). "
    "If the message is normal conversation or has no symbols, DO NOT include 'Tracked Symbols:' and never invent symbols."
)


class ShamanJournal:
    def __init__(self, db_path: Path = JOURNAL_DB):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entries (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    reflection TEXT NOT NULL,
                    model TEXT,
                    has_image INTEGER DEFAULT 0,
                    image_preview TEXT,
                    symbols_json TEXT
                )
                """
            )
            conn.commit()

    @staticmethod
    def extract_symbols(user_text: str, reflection: str = "") -> List[str]:
        m = re.search(r"Tracked Symbols\s*:\s*(.+)", reflection, re.IGNORECASE)
        if not m:
            return []
        raw = m.group(1).strip().rstrip(".")
        if raw.lower() in ("none", "n/a", "na", "none.", "-"):
            return []
        user_low = user_text.lower()
        tags = []
        for t in raw.split(","):
            clean = t.strip(" -*•")
            if not clean or clean.lower() in ("none", "n/a", "na"):
                continue
            # Keep tag only if at least one meaningful word from it appears in the user's message
            words = [w for w in re.findall(r"[a-z0-9]+", clean.lower()) if len(w) >= 3]
            if any(w in user_low for w in words):
                tags.append(clean)
        return tags[:8]

    def add_entry(
        self,
        user_text: str,
        reflection: str,
        model: str = "",
        image_preview: str = "",
    ) -> Dict[str, Any]:
        entry_id = str(uuid.uuid4())[:8]
        created_at = datetime.now(timezone.utc).isoformat()
        symbols = self.extract_symbols(user_text, reflection)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO entries (id, created_at, user_text, reflection, model, has_image, image_preview, symbols_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    created_at,
                    user_text,
                    reflection,
                    model,
                    1 if image_preview else 0,
                    image_preview[:40000] if image_preview else "",
                    json.dumps(symbols),
                ),
            )
            conn.commit()
        return {
            "id": entry_id,
            "created_at": created_at,
            "user_text": user_text,
            "reflection": reflection,
            "model": model,
            "has_image": bool(image_preview),
            "image_preview": image_preview,
            "symbols": symbols,
        }

    def list_entries(self, query: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM entries ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["symbols"] = json.loads(d.pop("symbols_json") or "[]")
            except Exception:
                d["symbols"] = []
            d["has_image"] = bool(d.get("has_image"))
            if q:
                hay = f"{d.get('user_text', '')} {d.get('reflection', '')} {' '.join(d['symbols'])}".lower()
                if q not in hay:
                    continue
            out.append(d)
        return out

    def delete_entry(self, entry_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))
            conn.commit()
            return cur.rowcount > 0

    def get_symbol_counts(self, top_n: int = 20) -> List[Dict[str, Any]]:
        entries = self.list_entries(limit=500)
        counts: Counter = Counter()
        for e in entries:
            for s in e.get("symbols", []):
                counts[s.lower()] += 1
        return [{"symbol": k, "count": v} for k, v in counts.most_common(top_n)]

    def build_memory_system_prompt(
        self,
        current_query: str = "",
        max_recent: int = 5,
        max_recalled: int = 4,
    ) -> str:
        all_entries = self.list_entries(limit=500)
        recent = all_entries[:max_recent]
        top_syms = self.get_symbol_counts(top_n=12)
        if not all_entries:
            return SHAMAN_SYSTEM_PROMPT

        # Recall older entries matching keywords/symbols in the current message
        recalled: List[Dict[str, Any]] = []
        if current_query.strip():
            recent_ids = {e.get("id") for e in recent}
            q_words = {
                w for w in re.findall(r"[a-z0-9]{3,}", current_query.lower())
                if w not in _STOPWORDS
            }
            if q_words:
                scored = []
                for e in all_entries:
                    if e.get("id") in recent_ids:
                        continue
                    blob = f"{e.get('user_text', '')} {e.get('reflection', '')} {' '.join(e.get('symbols') or [])}".lower()
                    hits = sum(1 for w in q_words if w in blob)
                    if hits > 0:
                        scored.append((hits, e))
                scored.sort(key=lambda x: x[0], reverse=True)
                recalled = [e for _, e in scored[:max_recalled]]

        lines = [SHAMAN_SYSTEM_PROMPT, "", "=== JOURNAL MEMORY (RELEVANT & RECENT CONVERSATIONS) ==="]
        if top_syms:
            sym_str = ", ".join(f"{s['symbol']} ({s['count']}x)" for s in top_syms)
            lines.append(f"Recurring symbols across journal: {sym_str}")

        for label, group in (("Recalled earlier entries", recalled), ("Most recent entries", list(reversed(recent)))):
            if not group:
                continue
            lines.append(f"\n[{label}]")
            for e in group:
                ts = str(e.get("created_at") or "")[:16].replace("T", " ")
                syms = ", ".join(e.get("symbols") or [])
                u_snip = str(e.get("user_text") or "").replace("\n", " ")[:180]
                r_snip = str(e.get("reflection") or "").replace("\n", " ")[:160]
                lines.append(
                    f"- [{ts} UTC] User: {u_snip} | Journal: {r_snip}"
                    + (f" [symbols: {syms}]" if syms else "")
                )
        return "\n".join(lines)

    def build_grimoire(self) -> Dict[str, Any]:
        """Compile all journal entries into an auto-updating Grimoire of symbols, geometry, and traditions."""
        entries = self.list_entries(limit=500)
        symbol_map: Dict[str, Dict[str, Any]] = {}
        geometry_pages: List[Dict[str, Any]] = []
        tradition_pages: List[Dict[str, Any]] = []

        geo_re = re.compile(r"(geometr|layer|torus|toroid|lemniscate|infinity|spiral|triangle|orthogonal|platonic|curvature|mandala|cymatic)", re.IGNORECASE)
        trad_re = re.compile(r"(yoga|tantra|sufi|advaita|buddhis|tao|kabbalah|plato|chakra|amrita|qalb|sakshi|rigpa|alchemy|craft)", re.IGNORECASE)

        for e in entries:
            ts = str(e.get("created_at") or "")[:10]
            for sym in e.get("symbols") or []:
                key = sym.strip().lower()
                if not key:
                    continue
                if key not in symbol_map:
                    symbol_map[key] = {
                        "symbol": sym.strip(),
                        "count": 0,
                        "first_seen": ts,
                        "last_seen": ts,
                        "excerpts": [],
                    }
                rec = symbol_map[key]
                rec["count"] += 1
                if ts and (not rec["first_seen"] or ts < rec["first_seen"]):
                    rec["first_seen"] = ts
                if ts and ts > rec["last_seen"]:
                    rec["last_seen"] = ts
                if len(rec["excerpts"]) < 3:
                    rec["excerpts"].append({
                        "date": ts,
                        "text": str(e.get("user_text") or "")[:140],
                        "reflection": str(e.get("reflection") or "")[:180],
                    })

            blob = f"{e.get('user_text', '')} {e.get('reflection', '')}"
            if geo_re.search(blob) and len(geometry_pages) < 25:
                geometry_pages.append({
                    "id": e.get("id"),
                    "date": ts,
                    "title": str(e.get("user_text") or "")[:90],
                    "notes": str(e.get("reflection") or "")[:300],
                    "symbols": e.get("symbols") or [],
                })
            if trad_re.search(blob) and len(tradition_pages) < 25:
                tradition_pages.append({
                    "id": e.get("id"),
                    "date": ts,
                    "title": str(e.get("user_text") or "")[:90],
                    "notes": str(e.get("reflection") or "")[:300],
                    "symbols": e.get("symbols") or [],
                })

        codex = sorted(symbol_map.values(), key=lambda x: (-x["count"], x["symbol"].lower()))
        return {
            "total_entries": len(entries),
            "total_symbols": len(codex),
            "codex": codex,
            "geometry_pages": geometry_pages,
            "tradition_pages": tradition_pages,
        }

