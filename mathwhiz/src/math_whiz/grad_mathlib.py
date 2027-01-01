"""Stage 4 Mathlib-Backed Graduate Prover, Disk Lemma Retriever & Auto-Pilot Synthesizer.

Connects Math Whiz to the real local Mathlib 4 installation (`lean_workspace/.lake/packages/mathlib`),
indexes genuine Mathlib theorem declarations on disk, synthesizes parametric graduate conjectures
(Hilbert/Inner-Product spaces, Sobolev/Young coercive energy bounds, Measure/Bochner integration,
MVT/Convex real analysis, Continuous Lyapunov ODE/PDE decay, and Complex harmonic estimates),
verifies proofs formally with zero `sorry` via Lean 4 + Mathlib, and emits AST/DPO training traces.
"""

from __future__ import annotations

import math
import random
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import sympy as sp

from math_whiz.grad_math import GradChallenge, GradMathInvestigator
from math_whiz.investigator import BrainScorer, EvidenceHeuristicScorer
from math_whiz.lean_kernel import (
    DEFAULT_LEAN_WORKSPACE,
    LeanVerifyResult,
    get_lean_status,
    verify_lean_proof,
    verify_lean_proofs_grouped,
)
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import create_initial_state
from math_whiz.theorems import _ldlt_terms
from math_whiz.tokenizer import encode_equations


MATHLIB_SHARED_IMPORTS: tuple[str, ...] = (
    "import Mathlib.Analysis.InnerProductSpace.Basic",
    "import Mathlib.Analysis.SpecialFunctions.Log.Basic",
    "import Mathlib.Analysis.SpecialFunctions.Exp",
    "import Mathlib.Analysis.Calculus.Deriv.MeanValue",
    "import Mathlib.MeasureTheory.Integral.Bochner.Basic",
    "import Mathlib.Analysis.Complex.Basic",
    "import Mathlib.Tactic.Positivity",
    "import Mathlib.Tactic.Linarith",
)

_CURATED_MATHLIB_SCAN_DIRS: tuple[str, ...] = (
    "Analysis/InnerProductSpace",
    "Analysis/Calculus/Deriv",
    "Analysis/Convex",
    "Analysis/SpecialFunctions",
    "MeasureTheory/Integral/Bochner",
    "Analysis/Complex",
    "Topology/MetricSpace",
    "NumberTheory/LSeries",
    "LinearAlgebra/Matrix",
    "Combinatorics/SimpleGraph",
    "AlgebraicGeometry/EllipticCurve",
    "Data/ZMod",
    "Geometry/Euclidean",
    "Geometry/Convex",
    "Geometry/Polygon",
    "Analysis/Normed/Affine",
    "LinearAlgebra/AffineSpace",
)

_THEOREM_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]+\]\s+)*(?:(?:noncomputable|protected)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.']+)\s*(.*)$"
)
_NS_OPEN_RE = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.']+)")
_NS_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z0-9_.']+))?\s*$")
_TERM_SPLIT_RE = re.compile(r"\s+:=\s+")


@dataclass(frozen=True)
class MathlibLemmaHit:
    """Real Mathlib theorem declaration indexed from local source."""

    module: str
    name: str
    signature: str


def _extract_mathlib_file_lemmas(fp: Path, mroot: Path) -> list[MathlibLemmaHit]:
    """Parse namespace-qualified non-private theorems/lemmas + signatures from one `.lean` file."""
    mod_name = "Mathlib." + ".".join(fp.relative_to(mroot).with_suffix("").parts)
    try:
        lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []

    hits: list[MathlibLemmaHit] = []
    ns_stack: list[str] = []
    in_block_comment = False
    i = 0
    n = len(lines)
    while i < n:
        raw_ln = lines[i]
        s = raw_ln.strip()
        if in_block_comment:
            if "-/" in s:
                in_block_comment = False
            i += 1
            continue
        if s.startswith("/-"):
            if "-/" not in s[2:]:
                in_block_comment = True
            i += 1
            continue
        if not s or s.startswith("--"):
            i += 1
            continue

        m_ns = _NS_OPEN_RE.match(raw_ln)
        if m_ns:
            parts = [p for p in m_ns.group(1).split(".") if p and p != "_root_"]
            ns_stack.extend(parts)
            i += 1
            continue

        m_end = _NS_END_RE.match(raw_ln)
        if m_end:
            end_name = (m_end.group(1) or "").strip()
            if end_name:
                end_parts = [p for p in end_name.split(".") if p]
                if len(end_parts) <= len(ns_stack) and ns_stack[-len(end_parts) :] == end_parts:
                    del ns_stack[-len(end_parts) :]
            elif ns_stack:
                ns_stack.pop()
            i += 1
            continue

        if "private " in s.split("theorem", 1)[0].split("lemma", 1)[0]:
            i += 1
            continue

        m = _THEOREM_DECL_RE.match(raw_ln)
        if m:
            short_name = m.group(1)
            if ns_stack and "." not in short_name:
                full_name = ".".join(ns_stack) + "." + short_name
            elif ns_stack and not short_name.startswith("_root_."):
                full_name = ".".join(ns_stack) + "." + short_name
            else:
                full_name = short_name.removeprefix("_root_.")

            sig_chunks = [m.group(2).strip()]
            j = i + 1
            while j < n and j <= i + 4:
                cur_joined = " ".join(c for c in sig_chunks if c)
                if ":=" in cur_joined or " where" in cur_joined:
                    break
                nxt = lines[j].strip()
                if not nxt or nxt.startswith("--") or _THEOREM_DECL_RE.match(lines[j]):
                    break
                sig_chunks.append(nxt)
                j += 1
            sig_full = _TERM_SPLIT_RE.split(" ".join(c for c in sig_chunks if c), maxsplit=1)[0].strip()
            hits.append(MathlibLemmaHit(module=mod_name, name=full_name, signature=sig_full[:220]))
        i += 1
    return hits


_NOISY_LEMMA_MARKERS: tuple[str, ...] = (
    "._",
    "_aux",
    "separationquotient",
    "efixedpoint",
    "mixedembedding",
    "cocompact",
)


def _is_noisy_lemma_name(name: str, kws: Sequence[str]) -> bool:
    low = (name or "").lower()
    if "._" in low or low.endswith("_aux"):
        return True
    kw_blob = " ".join(kws)
    for mk in _NOISY_LEMMA_MARKERS[2:]:
        if mk in low and mk not in kw_blob:
            return True
    return False


def _module_allowed_by_imports(module_name: str, allowed_imports: Sequence[str] | None) -> bool:
    """Return True if `module_name` is plausibly in scope for the theorem's `import ...` list."""
    if not allowed_imports:
        return True
    imps = [str(x).strip().removeprefix("import ").strip() for x in allowed_imports if str(x).strip()]
    if not imps or "Mathlib" in imps:
        return True
    base_prefixes = (
        "Mathlib.Tactic",
        "Mathlib.Algebra",
        "Mathlib.Data",
        "Mathlib.Order",
        "Mathlib.Logic",
        "Mathlib.Init",
    )
    if any(module_name == p or module_name.startswith(p + ".") for p in base_prefixes):
        return True
    for imp in imps:
        if module_name == imp or module_name.startswith(imp + "."):
            return True
        parts = imp.split(".")
        if len(parts) >= 3:
            parent = ".".join(parts[:-1])
            if module_name == parent or module_name.startswith(parent + "."):
                return True
    return False


class MathlibLemmaIndex:
    """Full Mathlib 4 `.lean` declaration index with optional SQLite FTS5 disk cache."""

    def __init__(self, workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE) -> None:
        self.workspace_dir = Path(workspace_dir)
        self._hits: list[MathlibLemmaHit] | None = None
        self._token_postings: dict[str, list[int]] | None = None
        self._cache_db_path = self.workspace_dir / ".cache" / "mathlib_lemma_index_v2.sqlite"
        self._fts_ready = False

    def mathlib_root(self) -> Path:
        return self.workspace_dir / ".lake" / "packages" / "mathlib" / "Mathlib"

    def is_available(self) -> bool:
        return self.mathlib_root().is_dir()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        parts: list[str] = []
        seen: set[str] = set()
        for raw in re.findall(r"[A-Za-z][A-Za-z0-9_]{1,}", text or ""):
            for piece in (raw, *re.findall(r"[A-Za-z][a-z0-9]*|[A-Z]+(?=[A-Z][a-z]|\b)", raw)):
                low = piece.lower()
                if len(low) >= 2 and low not in seen:
                    seen.add(low)
                    parts.append(low)
        return parts

    def _connect_cache(self, *, readonly: bool = False) -> sqlite3.Connection | None:
        try:
            if readonly:
                if not self._cache_db_path.is_file():
                    return None
                return sqlite3.connect(f"file:{self._cache_db_path}?mode=ro", uri=True)
            self._cache_db_path.parent.mkdir(parents=True, exist_ok=True)
            return sqlite3.connect(str(self._cache_db_path))
        except Exception:
            return None

    def _try_load_cached_db(self, file_count: int) -> list[MathlibLemmaHit] | None:
        conn = self._connect_cache(readonly=True)
        if conn is None:
            return None
        try:
            meta = dict(conn.execute("SELECT k, v FROM index_meta").fetchall())
            if int(meta.get("file_count", -1)) != int(file_count):
                return None
            # Check FTS table existence so retrieve() can query SQLite directly
            has_fts = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lemmas_fts'"
            ).fetchone()
            self._fts_ready = bool(has_fts)
            rows = conn.execute("SELECT module, name, signature FROM lemmas ORDER BY id").fetchall()
            return [MathlibLemmaHit(module=str(r[0]), name=str(r[1]), signature=str(r[2])) for r in rows]
        except Exception:
            self._fts_ready = False
            return None
        finally:
            conn.close()

    def _save_cached_db(self, hits: Sequence[MathlibLemmaHit], file_count: int) -> None:
        conn = self._connect_cache(readonly=False)
        if conn is None:
            return
        try:
            conn.execute("DROP TABLE IF EXISTS index_meta")
            conn.execute("DROP TABLE IF EXISTS lemmas")
            conn.execute("DROP TABLE IF EXISTS lemmas_fts")
            conn.execute("CREATE TABLE index_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE lemmas (id INTEGER PRIMARY KEY, module TEXT NOT NULL, name TEXT NOT NULL, signature TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO index_meta (k, v) VALUES (?, ?), (?, ?)",
                ("file_count", str(int(file_count)), "lemma_count", str(len(hits))),
            )
            conn.executemany(
                "INSERT INTO lemmas (id, module, name, signature) VALUES (?, ?, ?, ?)",
                [(idx, h.module, h.name, h.signature) for idx, h in enumerate(hits)],
            )
            try:
                conn.execute("CREATE VIRTUAL TABLE lemmas_fts USING fts5(module, name, signature)")
                conn.executemany(
                    "INSERT INTO lemmas_fts (rowid, module, name, signature) VALUES (?, ?, ?, ?)",
                    [(idx, h.module, h.name, h.signature) for idx, h in enumerate(hits)],
                )
                self._fts_ready = True
            except Exception:
                self._fts_ready = False
            conn.commit()
        except Exception:
            self._fts_ready = False
        finally:
            conn.close()

    def _ensure_postings(self, hits: Sequence[MathlibLemmaHit]) -> dict[str, list[int]]:
        if self._token_postings is not None:
            return self._token_postings
        postings: dict[str, list[int]] = {}
        for idx, h in enumerate(hits):
            for tok in self._tokenize(f"{h.module} {h.name}"):
                postings.setdefault(tok, []).append(idx)
        self._token_postings = postings
        return postings

    def build_index(self) -> list[MathlibLemmaHit]:
        if self._hits is not None:
            return self._hits
        mroot = self.mathlib_root()
        if not mroot.is_dir():
            self._hits = []
            return self._hits

        lean_files = sorted(mroot.rglob("*.lean"))
        cached = self._try_load_cached_db(len(lean_files))
        if cached is not None:
            self._hits = cached
            return self._hits

        indexed: list[MathlibLemmaHit] = []
        for fp in lean_files:
            indexed.extend(_extract_mathlib_file_lemmas(fp, mroot))

        self._hits = indexed
        self._save_cached_db(indexed, len(lean_files))
        return self._hits

    def _query_fts_disk(
        self,
        kws: Sequence[str],
        *,
        limit: int,
        allowed_imports: Sequence[str] | None = None,
    ) -> list[MathlibLemmaHit] | None:
        """Query prebuilt SQLite FTS5 disk index directly without materializing 189k hits in RAM."""
        if self._hits is not None or not self._cache_db_path.is_file():
            return None
        mroot = self.mathlib_root()
        if not mroot.is_dir():
            return []
        conn = self._connect_cache(readonly=True)
        if conn is None:
            return None
        try:
            if not getattr(self, "_fts_disk_verified", False):
                meta = dict(conn.execute("SELECT k, v FROM index_meta").fetchall())
                file_count = sum(1 for _ in mroot.rglob("*.lean"))
                if int(meta.get("file_count", -1)) != int(file_count):
                    return None
                has_fts = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lemmas_fts'"
                ).fetchone()
                if not has_fts:
                    return None
                self._fts_ready = True
                self._fts_disk_verified = True
            if not kws:
                rows = conn.execute(
                    "SELECT id, module, name, signature FROM lemmas ORDER BY id LIMIT ?",
                    (limit,),
                ).fetchall()
                return [MathlibLemmaHit(module=str(r[1]), name=str(r[2]), signature=str(r[3])) for r in rows]
            fts_terms: list[str] = []
            for k in kws[:10]:
                for tok in self._tokenize(k):
                    if len(tok) >= 2:
                        fts_terms.append(f'"{tok}"*')
            if not fts_terms:
                return None
            q_str = " OR ".join(list(dict.fromkeys(fts_terms))[:16])
            fts_rows = conn.execute(
                "SELECT rowid FROM lemmas_fts WHERE lemmas_fts MATCH ? ORDER BY bm25(lemmas_fts) LIMIT ?",
                (q_str, max(limit * 40, 240)),
            ).fetchall()
            cand_ids = [int(r[0]) for r in fts_rows]
            if not cand_ids:
                return []
            ph = ",".join("?" for _ in cand_ids)
            rows = conn.execute(
                f"SELECT id, module, name, signature FROM lemmas WHERE id IN ({ph})",
                cand_ids,
            ).fetchall()
            if not rows:
                return []
            scored: list[tuple[int, int, MathlibLemmaHit]] = []
            for rid, mod_s, name_s, sig_s in rows:
                h = MathlibLemmaHit(module=str(mod_s), name=str(name_s), signature=str(sig_s))
                if _is_noisy_lemma_name(h.name, kws) or not _module_allowed_by_imports(h.module, allowed_imports):
                    continue
                name_low = h.name.lower()
                mod_low = h.module.lower()
                sig_low = h.signature.lower()
                score = 0
                for k in kws:
                    if name_low == k or name_low.endswith("." + k):
                        score += 5
                    elif k in name_low:
                        score += 3
                    elif k in mod_low:
                        score += 2
                    elif k in sig_low:
                        score += 1
                if score > 0:
                    scored.append((-score, int(rid), h))
            scored.sort(key=lambda t: (t[0], t[1]))
            return [h for _, _, h in scored[:limit]]
        except Exception:
            return None
        finally:
            conn.close()

    def retrieve(
        self,
        keywords: Sequence[str],
        *,
        limit: int = 6,
        allowed_imports: Sequence[str] | None = None,
    ) -> list[MathlibLemmaHit]:
        kws = [str(k).strip().lower() for k in keywords if str(k).strip()]
        disk_hits = self._query_fts_disk(kws, limit=limit, allowed_imports=allowed_imports)
        if disk_hits is not None:
            return disk_hits
        hits = self.build_index()
        if not hits:
            return []
        if not kws:
            return hits[:limit]

        cand_indices: set[int] = set()
        if self._fts_ready:
            conn = self._connect_cache(readonly=True)
            if conn is not None:
                try:
                    fts_terms: list[str] = []
                    for k in kws[:10]:
                        for tok in self._tokenize(k):
                            if len(tok) >= 2:
                                fts_terms.append(f'"{tok}"*')
                    if fts_terms:
                        q_str = " OR ".join(list(dict.fromkeys(fts_terms))[:16])
                        rows = conn.execute(
                            "SELECT rowid FROM lemmas_fts WHERE lemmas_fts MATCH ? ORDER BY bm25(lemmas_fts) LIMIT ?",
                            (q_str, max(limit * 40, 240)),
                        ).fetchall()
                        cand_indices.update(int(r[0]) for r in rows if 0 <= int(r[0]) < len(hits))
                except Exception:
                    cand_indices.clear()
                finally:
                    conn.close()

        if not cand_indices:
            postings = self._ensure_postings(hits)
            for k in kws[:10]:
                for tok in self._tokenize(k):
                    for idx in postings.get(tok, ())[:600]:
                        cand_indices.add(idx)

        eval_pool = sorted(cand_indices) if cand_indices else list(range(min(len(hits), 4000)))
        scored: list[tuple[int, int, MathlibLemmaHit]] = []
        for idx in eval_pool:
            h = hits[idx]
            if _is_noisy_lemma_name(h.name, kws) or not _module_allowed_by_imports(h.module, allowed_imports):
                continue
            name_low = h.name.lower()
            mod_low = h.module.lower()
            sig_low = h.signature.lower()
            score = 0
            for k in kws:
                if name_low == k or name_low.endswith("." + k):
                    score += 5
                elif k in name_low:
                    score += 3
                elif k in mod_low:
                    score += 2
                elif k in sig_low:
                    score += 1
            if score > 0:
                scored.append((-score, idx, h))
        scored.sort(key=lambda t: (t[0], t[1]))
        return [h for _, _, h in scored[:limit]]

    def retrieve_hints(
        self,
        keywords: Sequence[str],
        *,
        limit: int = 8,
        allowed_imports: Sequence[str] | None = None,
    ) -> list[str]:
        """Return compact `name : type_signature` hints for LLM prompting."""
        out: list[str] = []
        for h in self.retrieve(keywords, limit=limit, allowed_imports=allowed_imports):
            sig = " ".join((h.signature or "").split())[:96]
            out.append(f"{h.name} : {sig}" if sig else h.name)
        return out

    @staticmethod
    def _ident_tokens(ident: str) -> list[str]:
        """Split a Lean dotted/snake/camelCase identifier into lowercase atomic tokens."""
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(ident or ""))
        toks = [t.lower() for t in re.split(r"[._'\s]+", spaced) if len(t) >= 2]
        return toks

    def lookup_by_suffix(self, dotted_name: str, *, limit: int = 8) -> list[MathlibLemmaHit]:
        """Fast SQLite/fuzzy lookup of real Mathlib 4.29 declarations matching an identifier or renamed Lean 4.9 name."""
        from difflib import SequenceMatcher

        clean = str(dotted_name or "").strip().strip("`'\"")
        if not clean:
            return []
        parts = [p for p in clean.split(".") if p]
        tail = parts[-1] if parts else clean
        ns_low = parts[0].lower() if len(parts) >= 2 else ""
        tail_low = tail.lower()
        q_toks = self._ident_tokens(clean)
        q_tok_set = set(q_toks)
        cands: list[MathlibLemmaHit] = []
        conn = self._connect_cache(readonly=True)
        if conn is not None:
            try:
                rows = conn.execute(
                    "SELECT module, name, signature FROM lemmas WHERE name = ? OR name LIKE ? OR name LIKE ? LIMIT ?",
                    (clean, f"%.{tail}", f"%{tail}%", max(limit * 8, 48)),
                ).fetchall()
                cands = [MathlibLemmaHit(module=str(r[0]), name=str(r[1]), signature=str(r[2])) for r in rows]
                # Fuzzy Mathlib 4.9 -> 4.29 rename fallback: query on rarest/longest atomic subtokens!
                if len(cands) < max(limit, 6) and q_toks:
                    stop = {"of", "eq", "le", "lt", "ge", "gt", "ne", "is", "in", "to", "by", "at", "on", "and", "or", "not", "the", "one", "two", "zero", "add", "mul", "sub", "div", "pow"}
                    distinctive = sorted(
                        [t for t in dict.fromkeys(q_toks) if t not in stop and len(t) >= 3],
                        key=lambda t: (-len(t), t),
                    )
                    anchors = distinctive[:2] if distinctive else sorted(dict.fromkeys(q_toks), key=lambda t: -len(t))[:2]
                    if len(anchors) >= 2:
                        frows = conn.execute(
                            "SELECT module, name, signature FROM lemmas WHERE lower(name) LIKE ? AND lower(name) LIKE ? LIMIT ?",
                            (f"%{anchors[0]}%", f"%{anchors[1]}%", 120),
                        ).fetchall()
                        cands.extend(MathlibLemmaHit(module=str(r[0]), name=str(r[1]), signature=str(r[2])) for r in frows)
                    if len(cands) < max(limit, 6) and anchors:
                        frows2 = conn.execute(
                            "SELECT module, name, signature FROM lemmas WHERE lower(name) LIKE ? LIMIT ?",
                            (f"%{anchors[0]}%", 120),
                        ).fetchall()
                        cands.extend(MathlibLemmaHit(module=str(r[0]), name=str(r[1]), signature=str(r[2])) for r in frows2)
            except Exception:
                cands = []
            finally:
                conn.close()
        if not cands:
            kws = [t for t in q_toks if len(t) >= 3] or [p for p in parts if len(p) >= 2] or [tail]
            cands = self.retrieve(kws[:4], limit=max(limit * 3, 16))
        if not cands:
            return []
        clean_flat = clean.lower().replace(".", "_")
        scored: list[tuple[float, int, str, MathlibLemmaHit]] = []
        seen: set[str] = set()
        for h in cands:
            if h.name in seen:
                continue
            seen.add(h.name)
            nl = h.name.lower()
            h_tok_set = set(self._ident_tokens(h.name))
            sc = 0.0
            if nl == clean.lower():
                sc += 200.0
            if nl.endswith("." + tail_low) or nl == tail_low:
                sc += 55.0
            elif tail_low in nl:
                sc += 24.0
            if ns_low and (ns_low in nl or ns_low in h.module.lower()):
                sc += 28.0
            if q_tok_set and h_tok_set:
                inter = len(q_tok_set & h_tok_set)
                union = len(q_tok_set | h_tok_set)
                jacc = inter / max(1, union)
                cov = inter / max(1, len(q_tok_set))
                sc += 85.0 * jacc + 45.0 * cov
            sim = SequenceMatcher(None, clean_flat, nl.replace(".", "_")).ratio()
            sc += 40.0 * sim
            scored.append((-sc, len(h.name), h.name, h))
        scored.sort(key=lambda t: (t[0], t[1], t[2]))
        return [h for _, _, _, h in scored[:limit]]


_DEFAULT_LEMMA_INDEX = MathlibLemmaIndex()


def get_mathlib_lemma_index(workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE) -> MathlibLemmaIndex:
    if Path(workspace_dir) == DEFAULT_LEAN_WORKSPACE:
        return _DEFAULT_LEMMA_INDEX
    return MathlibLemmaIndex(workspace_dir)


@dataclass(frozen=True)
class Stage4Challenge:
    """Structured Stage-4 Mathlib-backed graduate conjecture or counterexample trap."""

    topic: str
    title: str
    kind: str  # hilbert_energy | sobolev_young | bochner_measure | calculus_convex | lyapunov_ode_real | complex_harmonic
    params: dict[str, Any]
    source: str = "stage4:gen"

    @property
    def statement(self) -> str:
        p = self.params
        if self.kind == "hilbert_energy":
            variant = p.get("variant", "cauchy_scaled")
            k = p.get("k", 2)
            a, b = p.get("a", 1), p.get("b", 1)
            if variant == "pythagorean_trap":
                return f"Hilbert space E: ||({a})u + ({b})v||^2 = ({a}^2)||u||^2 + ({b}^2)||v||^2 (unconstrained trap)"
            if variant == "orthogonal_energy":
                return f"Hilbert space E, <u,v>=0: ||({a})u + ({b})v||^2 = {a}^2||u||^2 + {b}^2||v||^2"
            return f"Hilbert space E: |({k})*<u, v>| <= {abs(int(k))}*||u||*||v||"
        if self.kind == "sobolev_young":
            return f"Coercive real form (x,y in R): ({p['a']})*x^2 + ({p['b']})*y^2 >= ({p['c']})*x*y"
        if self.kind == "bochner_measure":
            variant = p.get("variant", "mono_scale")
            c1, c2 = p.get("c1", 1), p.get("c2", 2)
            if variant == "norm_triangle":
                return f"Bochner integral (alpha, mu): ||integral (({c1}) • f) dmu|| <= integral ||({c1}) • f|| dmu"
            if variant == "mono_trap":
                return f"Bochner integral (unbounded sign trap): integral ({c1}*f) dmu <= integral ({c2}*f) dmu"
            return f"Bochner integral (f>=0): integral ({c1}*f) dmu <= integral ({c2}*f) dmu"
        if self.kind == "calculus_convex":
            variant = p.get("variant", "exp_tangent")
            c = p.get("c", 1)
            if variant == "log_tangent":
                return f"Real analysis (x>0): ({c})*log(x) <= ({c})*(x - 1)"
            if variant == "mvt_mono":
                return f"MVT monotonicity (Differentiable f, deriv f >= 0): Monotone f (scale {c})"
            if variant == "convex_trap":
                return f"Real trap: ({c})*(x + 2) >= ({c})*exp(x) for all x in R"
            return f"Real convex exponential tangent: ({c})*(x + 1) <= ({c})*exp(x)"
        if self.kind == "lyapunov_ode_real":
            flow = ", ".join(f"d{v}/dt={f}" for v, f in zip(p["vars"], p["ode"]))
            return f"Continuous R^2 Lyapunov V={p['energy']} along [{flow}]: dV/dt <= 0"
        if self.kind == "complex_harmonic":
            variant = p.get("variant", "norm_mul")
            if variant == "triangle_trap":
                return f"Complex harmonic trap: |z + w| >= |z| + |w| for all z,w in C (scale {p.get('k', 1)})"
            if variant == "triangle_scaled":
                return f"Complex harmonic: ||({p['a']} : C)*z + ({p['b']} : C)*w|| <= {abs(int(p['a']))}*||z|| + {abs(int(p['b']))}*||w||"
            return f"Complex power norm: ||z^{p.get('p', 2)} * w^{p.get('q', 1)}|| = ||z||^{p.get('p', 2)} * ||w||^{p.get('q', 1)}"
        return f"Stage4[{self.kind}]"


@dataclass(frozen=True)
class Stage4Report:
    challenge: Stage4Challenge
    status: str  # "PROVED" | "REFUTED" | "UNPROVED"
    lean4_verified: bool
    lean4_code: str | None
    lean4_imports: tuple[str, ...]
    certificate: str | None
    retrieved_lemmas: tuple[str, ...]
    witness: dict[str, Any] | None
    winning_tactic: str | None = None
    contrastive_pairs: tuple[dict[str, Any], ...] = ()


def _expr_to_lean_real(expr: sp.Expr) -> str:
    """Convert a SymPy polynomial expression over real variables to clean Lean 4 `Real` syntax."""
    expr = sp.expand(expr)
    if isinstance(expr, sp.Integer):
        v = int(expr)
        return f"({v} : Real)" if v < 0 else str(v)
    if isinstance(expr, sp.Rational):
        p, q = int(expr.p), int(expr.q)
        return f"(({p} : Real) / ({q} : Real))"
    if isinstance(expr, sp.Symbol):
        return expr.name
    if isinstance(expr, sp.Add):
        parts = [_expr_to_lean_real(a) for a in expr.args]
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, sp.Mul):
        coeff, rest = expr.as_coeff_mul()
        parts: list[str] = []
        if coeff == -1 and rest:
            return "(-" + " * ".join(_expr_to_lean_real(r) for r in rest) + ")"
        if coeff != 1 or not rest:
            parts.append(_expr_to_lean_real(coeff))
        for r in rest:
            parts.append(_expr_to_lean_real(r))
        return "(" + " * ".join(parts) + ")"
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        if isinstance(exp, sp.Integer) and int(exp) >= 0:
            if int(exp) == 2:
                b = _expr_to_lean_real(base)
                return f"({b} * {b})"
            return f"({_expr_to_lean_real(base)} ^ {int(exp)})"
    return str(expr).replace("**", "^")


def _synthesize_stage4_lean_candidate(
    ch: Stage4Challenge,
    idx: int,
    lemma_idx: MathlibLemmaIndex,
) -> tuple[str, tuple[str, ...], str, tuple[str, ...], str | None, dict[str, Any] | None, str]:
    """Analyze one Stage-4 claim symbolically/numerically first; return proof candidate OR refutation.

    Returns ``(verdict_kind, imports, lean_body, retrieved_lemma_names, cert, witness, tactic_name)``
    where ``verdict_kind`` is ``"CANDIDATE"``, ``"REFUTED"``, or ``"UNPROVED"``.
    """
    p = ch.params
    tname = f"stage4_thm_{idx}"

    if ch.kind == "hilbert_energy":
        variant = str(p.get("variant", "cauchy_scaled"))
        if variant == "pythagorean_trap":
            a, b = int(p.get("a", 1)), int(p.get("b", 1))
            # Test non-orthogonal scalar E = R with u=1, v=1
            lhs = (a * 1 + b * 1) ** 2
            rhs = (a**2) * 1 + (b**2) * 1
            if lhs != rhs:
                return (
                    "REFUTED",
                    (),
                    "",
                    (),
                    f"Counterexample in E=Real at u=1, v=1 (<u,v>=1 != 0): ||{a}*u+{b}*v||^2={lhs} != {rhs}.",
                    {"u": 1, "v": 1, "lhs": lhs, "rhs": rhs},
                    "counterexample_scalar_inner",
                )
        hits = lemma_idx.retrieve(["inner", "norm_add_sq", "cauchy", "abs_real_inner"])
        lnames = tuple(h.name for h in hits[:4]) or ("abs_real_inner_le_norm", "norm_add_sq_real")
        imps = ("import Mathlib.Analysis.InnerProductSpace.Basic", "import Mathlib.Tactic.Positivity", "import Mathlib.Tactic.Linarith")
        if variant == "orthogonal_energy":
            a, b = int(p.get("a", 1)), int(p.get("b", 1))
            body = (
                f"theorem {tname} {{E : Type*}} [NormedAddCommGroup E] [InnerProductSpace Real E]\n"
                f"    (u v : E) (hperp : @inner Real E _ u v = 0) :\n"
                f"    ‖({a} : Real) • u + ({b} : Real) • v‖ ^ 2 =\n"
                f"      (({a} : Real) ^ 2) * ‖u‖ ^ 2 + (({b} : Real) ^ 2) * ‖v‖ ^ 2 := by\n"
                f"  have hinner : @inner Real E _ (({a} : Real) • u) (({b} : Real) • v) = 0 := by\n"
                f"    simp [inner_smul_left, inner_smul_right, hperp]\n"
                f"  have h1 := norm_add_sq_real (({a} : Real) • u) (({b} : Real) • v)\n"
                f"  rw [hinner] at h1\n"
                f"  simp only [mul_zero, add_zero, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs] at h1\n"
                f"  exact h1"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Hilbert orthogonality + Mathlib `norm_add_sq_real`.",
                None,
                "hilbert_orthogonal_pythag",
            )
        k = int(p.get("k", 2))
        ak = abs(k)
        body = (
            f"theorem {tname} {{E : Type*}} [NormedAddCommGroup E] [InnerProductSpace Real E] (u v : E) :\n"
            f"    |({k} : Real) * @inner Real E _ u v| ≤ ({ak} : Real) * (‖u‖ * ‖v‖) := by\n"
            f"  rw [abs_mul]\n"
            f"  have hk : |({k} : Real)| = ({ak} : Real) := by norm_num\n"
            f"  rw [hk]\n"
            f"  exact mul_le_mul_of_nonneg_left (abs_real_inner_le_norm u v) (by positivity)"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Mathlib Cauchy-Schwarz `abs_real_inner_le_norm` scaled by |{k}|={ak}.",
            None,
            "hilbert_cauchy_schwarz",
        )

    if ch.kind == "sobolev_young":
        a, b, c = int(p["a"]), int(p["b"]), int(p["c"])
        x, y = sp.Symbol("x"), sp.Symbol("y")
        diff = sp.expand(a * x**2 + b * y**2 - c * x * y)
        disc = 4 * a * b - c * c
        if a < 0 or b < 0 or disc < 0:
            # Find concrete counterexample (x, y) where form < 0
            cx_w = None
            for xv in (1, 0, 2):
                for yv in (-4, -2, -1, 1, 2, 4):
                    val = a * xv * xv + b * yv * yv - c * xv * yv
                    if val < 0:
                        cx_w = (xv, yv, val)
                        break
                if cx_w is not None:
                    break
            if cx_w is None and c != 0:
                xv = c
                yv = 2 * a if a > 0 else 1
                val = a * xv * xv + b * yv * yv - c * xv * yv
                cx_w = (xv, yv, val)
            if cx_w is not None:
                return (
                    "REFUTED",
                    (),
                    "",
                    (),
                    f"Indefinite quadratic form: at (x,y)=({cx_w[0]},{cx_w[1]}), value={cx_w[2]} < 0 (4ab-c^2={disc}).",
                    {"x": cx_w[0], "y": cx_w[1], "value": int(cx_w[2])},
                    "counterexample_indefinite_form",
                )
            return ("UNPROVED", (), "", (), None, None, "unproved")

        hits = lemma_idx.retrieve(["sq_nonneg", "positivity", "linarith"])
        lnames = tuple(h.name for h in hits[:3]) or ("sq_nonneg",)
        imps = ("import Mathlib.Analysis.InnerProductSpace.Basic", "import Mathlib.Tactic.Positivity", "import Mathlib.Tactic.Linarith")
        # Complete the square cleanly: (2*a*x - c*y)^2 + (4*a*b - c^2)*y^2 = 4*a*(a*x^2 + b*y^2 - c*x*y)
        lin_term = f"({2 * a} : Real) * x - ({c} : Real) * y"
        rem_term = f"({disc} : Real) * y ^ 2"
        body = (
            f"theorem {tname} (x y : Real) :\n"
            f"    ({c} : Real) * (x * y) ≤ ({a} : Real) * x ^ 2 + ({b} : Real) * y ^ 2 := by\n"
            f"  have hsq : 0 ≤ ({lin_term}) ^ 2 := sq_nonneg _\n"
            f"  have hy : 0 ≤ ({rem_term}) := by positivity\n"
            f"  nlinarith"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Coercive Young completion (4ab - c^2 = {disc} >= 0) verified over R via `sq_nonneg` + `nlinarith`.",
            None,
            "young_sq_completion",
        )

    if ch.kind == "bochner_measure":
        variant = str(p.get("variant", "mono_scale"))
        c1, c2 = int(p.get("c1", 1)), int(p.get("c2", 2))
        if variant == "mono_trap" or (variant == "mono_scale" and c1 > c2):
            return (
                "REFUTED",
                (),
                "",
                (),
                f"Counterexample on Dirac measure with f=1: integral({c1}*1)={c1} > integral({c2}*1)={c2}.",
                {"f": 1, "c1": c1, "c2": c2},
                "counterexample_measure_trap",
            )
        hits = lemma_idx.retrieve(["integral_mono", "norm_integral_le_integral_norm", "integral_nonneg"])
        lnames = tuple(h.name for h in hits[:4]) or ("MeasureTheory.integral_mono", "MeasureTheory.norm_integral_le_integral_norm")
        imps = ("import Mathlib.MeasureTheory.Integral.Bochner.Basic", "import Mathlib.Tactic.Positivity", "import Mathlib.Tactic.Linarith")
        if variant == "norm_triangle":
            body = (
                f"theorem {tname} {{α : Type*}} [MeasurableSpace α] (μ : MeasureTheory.Measure α)\n"
                f"    (f : α → Real) :\n"
                f"    ‖∫ x, ({c1} : Real) * f x ∂μ‖ ≤ ∫ x, ‖({c1} : Real) * f x‖ ∂μ :=\n"
                f"  MeasureTheory.norm_integral_le_integral_norm _"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Bochner triangle bound `MeasureTheory.norm_integral_le_integral_norm` (scale {c1}).",
                None,
                "bochner_norm_triangle",
            )
        body = (
            f"theorem {tname} {{α : Type*}} [MeasurableSpace α] (μ : MeasureTheory.Measure α)\n"
            f"    {{f : α → Real}} (hf : MeasureTheory.Integrable f μ) (hpos : ∀ x, 0 ≤ f x) :\n"
            f"    ∫ x, ({c1} : Real) * f x ∂μ ≤ ∫ x, ({c2} : Real) * f x ∂μ := by\n"
            f"  refine MeasureTheory.integral_mono (hf.const_mul _) (hf.const_mul _) ?_\n"
            f"  intro x\n"
            f"  have hc : ({c1} : Real) ≤ ({c2} : Real) := by norm_num\n"
            f"  exact mul_le_mul_of_nonneg_right hc (hpos x)"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Bochner integral monotonicity (`MeasureTheory.integral_mono`) for {c1} <= {c2}.",
            None,
            "bochner_integral_mono",
        )

    if ch.kind == "calculus_convex":
        variant = str(p.get("variant", "exp_tangent"))
        c = int(p.get("c", 1))
        if variant == "convex_trap":
            # Check c*(x + 2) >= c*exp(x) at x=3
            lhs_v = c * 5.0
            rhs_v = c * math.exp(3.0)
            if (c > 0 and lhs_v < rhs_v) or (c < 0 and lhs_v < rhs_v):
                return (
                    "REFUTED",
                    (),
                    "",
                    (),
                    f"Counterexample at x=3: {c}*(3+2)={lhs_v:.3f} < {c}*exp(3)={rhs_v:.3f}.",
                    {"x": 3.0, "lhs": round(lhs_v, 4), "rhs": round(rhs_v, 4)},
                    "counterexample_exp_growth",
                )
        hits = lemma_idx.retrieve(["add_one_le_exp", "log_le_sub_one", "monotone_of_deriv_nonneg"])
        lnames = tuple(h.name for h in hits[:4]) or ("Real.add_one_le_exp", "Real.log_le_sub_one_of_pos", "monotone_of_deriv_nonneg")
        imps = (
            "import Mathlib.Analysis.SpecialFunctions.Log.Basic",
            "import Mathlib.Analysis.SpecialFunctions.Exp",
            "import Mathlib.Analysis.Calculus.Deriv.MeanValue",
            "import Mathlib.Tactic.Positivity",
            "import Mathlib.Tactic.Linarith",
        )
        if variant == "log_tangent":
            body = (
                f"theorem {tname} (x : Real) (hx : 0 < x) :\n"
                f"    ({c} : Real) * Real.log x ≤ ({c} : Real) * (x - 1) :=\n"
                f"  mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hx) (by positivity)"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Strict concavity tangent bound `Real.log_le_sub_one_of_pos` scaled by {c}.",
                None,
                "log_tangent_ineq",
            )
        if variant == "mvt_mono":
            body = (
                f"theorem {tname} {{f : Real → Real}} (hf : Differentiable Real f)\n"
                f"    (hderiv : ∀ x, 0 ≤ deriv f x) (a b : Real) (hab : a ≤ b) :\n"
                f"    ({c} : Real) * f a ≤ ({c} : Real) * f b :=\n"
                f"  mul_le_mul_of_nonneg_left (monotone_of_deriv_nonneg hf hderiv hab) (by positivity)"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Mean Value Theorem monotonicity via `monotone_of_deriv_nonneg` scaled by {c}.",
                None,
                "mvt_deriv_mono",
            )
        body = (
            f"theorem {tname} (x : Real) :\n"
            f"    ({c} : Real) * (x + 1) ≤ ({c} : Real) * Real.exp x :=\n"
            f"  mul_le_mul_of_nonneg_left (Real.add_one_le_exp x) (by positivity)"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Convexity tangent inequality `Real.add_one_le_exp` scaled by {c}.",
            None,
            "exp_convex_tangent",
        )

    if ch.kind == "lyapunov_ode_real":
        vnames = list(p["vars"])
        vsyms = [sp.Symbol(v) for v in vnames]
        loc_map = dict(zip(vnames, vsyms))
        v_expr = sp.sympify(p["energy"], locals=loc_map)
        ode_exprs = [sp.sympify(f, locals=loc_map) for f in p["ode"]]
        v_dot = sp.expand(sum(sp.diff(v_expr, vsym) * f_i for vsym, f_i in zip(vsyms, ode_exprs)))
        neg_vdot = sp.expand(-v_dot)

        # Numerical counterexample check for unstable flows (dV/dt > 0)
        rng_pts = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0), (2.0, 1.0), (-1.0, 2.0)]
        for pt in rng_pts:
            subs_m = {vsym: val for vsym, val in zip(vsyms, pt)}
            val_d = float(sp.N(v_dot.subs(subs_m)))
            if val_d > 1e-7:
                return (
                    "REFUTED",
                    (),
                    "",
                    (),
                    f"Instability witness at {dict(zip(vnames, pt))}: dV/dt = {val_d:.3f} > 0.",
                    {"point": dict(zip(vnames, pt)), "dV_dt": round(val_d, 4)},
                    "counterexample_lyapunov_unstable",
                )

        if neg_vdot.is_polynomial(*vsyms):
            poly = sp.Poly(neg_vdot, *vsyms)
            if poly.total_degree() <= 2:
                ldlt = _ldlt_terms(neg_vdot, vsyms)
                if ldlt is not None and all(float(c_i) >= -1e-12 for c_i, _ in ldlt):
                    imps = ("import Mathlib.Analysis.InnerProductSpace.Basic", "import Mathlib.Tactic.Positivity", "import Mathlib.Tactic.Linarith")
                    args = " ".join(f"({v} : Real)" for v in vnames)
                    sos_lines: list[str] = []
                    for idx_t, (c_i, lform) in enumerate(ldlt):
                        if float(c_i) <= 1e-12:
                            continue
                        ls = _expr_to_lean_real(lform)
                        c_lean = _expr_to_lean_real(c_i)
                        sos_lines.append(f"  have hs{idx_t} : 0 ≤ ({c_lean}) * ({ls}) ^ 2 := by positivity")
                    neg_lean = _expr_to_lean_real(neg_vdot)
                    body = (
                        f"theorem {tname} {args} : 0 ≤ {neg_lean} := by\n"
                        + ("\n".join(sos_lines) + "\n" if sos_lines else "")
                        + "  nlinarith"
                    )
                    return (
                        "CANDIDATE",
                        imps,
                        body,
                        ("sq_nonneg", "nlinarith"),
                        f"Continuous R^2 Lyapunov dissipation -dV/dt = {neg_vdot} >= 0 proved via LDLT + Mathlib `nlinarith`.",
                        None,
                        "lyapunov_ldlt_mathlib",
                    )
        return ("UNPROVED", (), "", (), None, None, "unproved")

    if ch.kind == "complex_harmonic":
        variant = str(p.get("variant", "norm_mul"))
        if variant == "triangle_trap":
            return (
                "REFUTED",
                (),
                "",
                (),
                "Counterexample in Complex at z=1, w=-1: |1 + (-1)| = 0 < |1| + |-1| = 2.",
                {"z": "1", "w": "-1", "lhs": 0, "rhs": 2},
                "counterexample_complex_triangle",
            )
        hits = lemma_idx.retrieve(["norm_mul", "norm_add_le", "Complex"])
        lnames = tuple(h.name for h in hits[:3]) or ("norm_mul", "norm_pow", "norm_add_le")
        imps = ("import Mathlib.Analysis.Complex.Basic", "import Mathlib.Tactic.Positivity", "import Mathlib.Tactic.Linarith")
        if variant == "triangle_scaled":
            a, b = int(p.get("a", 2)), int(p.get("b", 3))
            aa, ab = abs(a), abs(b)
            body = (
                f"theorem {tname} (z w : Complex) :\n"
                f"    ‖({a} : Complex) * z + ({b} : Complex) * w‖ ≤ ({aa} : Real) * ‖z‖ + ({ab} : Real) * ‖w‖ := by\n"
                f"  have htri := norm_add_le (({a} : Complex) * z) (({b} : Complex) * w)\n"
                f"  have ha : ‖({a} : Complex) * z‖ = ({aa} : Real) * ‖z‖ := by\n"
                f"    rw [norm_mul]; simp\n"
                f"  have hb : ‖({b} : Complex) * w‖ = ({ab} : Real) * ‖w‖ := by\n"
                f"    rw [norm_mul]; simp\n"
                f"  linarith"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Complex harmonic triangle bound with integer weights ({a}, {b}) via `norm_add_le`.",
                None,
                "complex_triangle_scaled",
            )
        pe, qe = int(p.get("p", 2)), int(p.get("q", 1))
        body = (
            f"theorem {tname} (z w : Complex) :\n"
            f"    ‖z ^ {pe} * w ^ {qe}‖ = ‖z‖ ^ {pe} * ‖w‖ ^ {qe} := by\n"
            f"  rw [norm_mul, norm_pow, norm_pow]"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Complex multiplicative modulus identity ‖z^{pe}*w^{qe}‖ = ‖z‖^{pe}*‖w‖^{qe}.",
            None,
            "complex_norm_pow_mul",
        )

    if ch.kind == "conservation_invariant":
        variant = str(p.get("variant", "virial_equipartition"))
        if variant == "conservation_trap":
            m_v, w_v = int(p.get("m", 2)), int(p.get("w", 2))
            lhs_v = 4 * m_v * w_v
            rhs_v = m_v + m_v * (w_v**2)
            if lhs_v > rhs_v:
                return (
                    "REFUTED",
                    (),
                    "",
                    (),
                    f"Violated virial equipartition bound at x=1, v=1: {lhs_v} > {rhs_v}.",
                    {"x": 1, "v": 1, "lhs": lhs_v, "rhs": rhs_v},
                    "counterexample_virial_trap",
                )
        hits = lemma_idx.retrieve(["sq_abs", "sub_sq", "linarith", "positivity"])
        lnames = tuple(h.name for h in hits[:4]) or ("sq_abs", "sub_sq", "positivity")
        imps = ("import Mathlib.Tactic",)
        if variant == "symplectic_midpoint":
            m_v, k_v = int(p.get("m", 2)), int(p.get("k", 3))
            body = (
                f"theorem {tname} (x0 x1 v0 v1 : Real)\n"
                f"    (hstep : ({m_v} : Real) * (v1 - v0) * (v1 + v0) + ({k_v} : Real) * (x1 - x0) * (x1 + x0) = 0) :\n"
                f"    (({m_v} : Real) * v1 ^ 2 + ({k_v} : Real) * x1 ^ 2) / 2 = (({m_v} : Real) * v0 ^ 2 + ({k_v} : Real) * x0 ^ 2) / 2 := by\n"
                f"  linarith"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Discrete symplectic midpoint Hamiltonian conservation (m={m_v}, k={k_v}) proved via `linarith`.",
                None,
                "symplectic_midpoint_energy",
            )
        m_v, w_v = int(p.get("m", 2)), int(p.get("w", 3))
        body = (
            f"theorem {tname} (x v : Real) :\n"
            f"    2 * (({m_v} : Real) * ({w_v} : Real)) * |x * v| ≤ ({m_v} : Real) * v ^ 2 + ({m_v} : Real) * ({w_v} : Real) ^ 2 * x ^ 2 := by\n"
            f"  rw [abs_mul]\n"
            f"  have h1 : 0 ≤ ({m_v} : Real) * (|v| - ({w_v} : Real) * |x|) ^ 2 := by positivity\n"
            f"  have h2 : ({m_v} : Real) * (|v| - ({w_v} : Real) * |x|) ^ 2 =\n"
            f"      ({m_v} : Real) * v ^ 2 + ({m_v} : Real) * ({w_v} : Real) ^ 2 * x ^ 2 - 2 * (({m_v} : Real) * ({w_v} : Real)) * (|x| * |v|) := by\n"
            f"    simp only [sub_sq, mul_pow, sq_abs]\n"
            f"    ring\n"
            f"  linarith"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Harmonic virial equipartition bound (m={m_v}, omega={w_v}) verified via completing square over R.",
            None,
            "virial_harmonic_equipartition",
        )

    if ch.kind == "asymptotic_limit_bound":
        variant = str(p.get("variant", "stefan_boltzmann_gap"))
        c = int(p.get("c", 1))
        if variant == "relativistic_trap":
            lhs_v = float(c * 2.0)
            rhs_v = float(c * 1.5)
            return (
                "REFUTED",
                (),
                "",
                (),
                f"Relativistic bound reversed at beta=1/2: {c}/(1-1/2)={lhs_v:.2f} > {c}*(1+1/2)={rhs_v:.2f}.",
                {"beta": 0.5, "lhs": lhs_v, "rhs": rhs_v},
                "counterexample_relativistic_trap",
            )
        hits = lemma_idx.retrieve(["le_div_iff₀", "positivity", "nlinarith"])
        lnames = tuple(h.name for h in hits[:4]) or ("le_div_iff₀", "nlinarith")
        imps = ("import Mathlib.Tactic",)
        if variant == "relativistic_excess":
            body = (
                f"theorem {tname} (β : Real) (h0 : 0 ≤ β) (h1 : β < 1) :\n"
                f"    ({c} : Real) * (1 + β) ≤ ({c} : Real) * (1 - β)⁻¹ := by\n"
                f"  have hpos : 0 < 1 - β := by linarith\n"
                f"  have hdiv : 1 + β ≤ (1 - β)⁻¹ := by\n"
                f"    rw [← one_div, le_div_iff₀ hpos]\n"
                f"    nlinarith\n"
                f"  exact mul_le_mul_of_nonneg_left hdiv (by positivity)"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Relativistic factor lower bound (1+beta) <= (1-beta)^(-1) scaled by {c}.",
                None,
                "relativistic_excess_bound",
            )
        body = (
            f"theorem {tname} (T T0 : Real) :\n"
            f"    ({c} : Real) * (4 * T0 ^ 3 * (T - T0)) ≤ ({c} : Real) * (T ^ 4 - T0 ^ 4) := by\n"
            f"  have hdiff : T ^ 4 - T0 ^ 4 - 4 * T0 ^ 3 * (T - T0) = (T - T0) ^ 2 * ((T + T0) ^ 2 + 2 * T0 ^ 2) := by ring\n"
            f"  have hpos : 0 ≤ ({c} : Real) * ((T - T0) ^ 2 * ((T + T0) ^ 2 + 2 * T0 ^ 2)) := by positivity\n"
            f"  linarith"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Stefan-Boltzmann T^4 tangent convexity bound (scale {c}) via exact SOS factorization.",
            None,
            "stefan_boltzmann_quartic_gap",
        )

    if ch.kind == "concentration_union_bound":
        variant = str(p.get("variant", "bonferroni_union"))
        c = int(p.get("c", 1))
        if variant == "union_trap":
            k_v = int(p.get("k", 3))
            return (
                "REFUTED",
                (),
                "",
                (),
                f"Reversed union bound fails for p_i = 0, b = 1: {k_v}*1 = {k_v} !<= sum(p_i) = 0.",
                {"p_i": 0, "b": 1, "k": k_v, "sum": 0},
                "counterexample_union_trap",
            )
        hits = lemma_idx.retrieve(["sum_le_card_nsmul", "split_ifs", "nlinarith"])
        lnames = tuple(h.name for h in hits[:4]) or ("Finset.sum_le_card_nsmul",)
        imps = ("import Mathlib.Tactic",)
        if variant == "chebyshev_indicator":
            body = (
                f"theorem {tname} (x t : Real) (hx : 0 ≤ x) (ht : 0 < t) :\n"
                f"    ({c} : Real) * (t ^ 2 * (if t ≤ x then (1 : Real) else 0)) ≤ ({c} : Real) * x ^ 2 := by\n"
                f"  split_ifs with h\n"
                f"  · nlinarith\n"
                f"  · simp only [mul_zero]\n"
                f"    positivity"
            )
            return (
                "CANDIDATE",
                imps,
                body,
                lnames,
                f"Chebyshev-Markov quadratic indicator tail inequality (scale {c}) in Lean 4.",
                None,
                "chebyshev_indicator_bound",
            )
        body = (
            f"theorem {tname} {{ι : Type*}} (s : Finset ι) (p : ι → Real) (b : Real)\n"
            f"    (hb : ∀ i ∈ s, p i ≤ ({c} : Real) * b) :\n"
            f"    ∑ i ∈ s, p i ≤ (s.card : Real) * (({c} : Real) * b) := by\n"
            f"  simpa [nsmul_eq_mul] using Finset.sum_le_card_nsmul s p (({c} : Real) * b) hb"
        )
        return (
            "CANDIDATE",
            imps,
            body,
            lnames,
            f"Look-Elsewhere Bonferroni union bound via `Finset.sum_le_card_nsmul` (scale {c}).",
            None,
            "bonferroni_union_bound",
        )

    return ("UNPROVED", (), "", (), None, None, "unproved")



def _record_stage4_traces(
    store: ExperienceStore,
    ch: Stage4Challenge,
    report: Stage4Report,
) -> None:
    """Persist structured AST traces, positive/trap contrast, and theorem run row for Auto-Sleep."""
    try:
        v0 = sp.Symbol("VAR_0")
        eq_str = f"({ch.params.get('a', 1)})*x^2 + ({ch.params.get('b', 1)})*y^2 - ({ch.params.get('c', 0)})*x*y = 0"
        st = create_initial_state((eq_str,))
        toks = encode_equations(st.active_eq_strs)
    except Exception:
        toks = [1, 3, 2]

    kind_idx = {
        "hilbert_energy": 0.9,
        "sobolev_young": 0.85,
        "bochner_measure": 0.95,
        "calculus_convex": 0.8,
        "lyapunov_ode_real": 0.75,
        "complex_harmonic": 0.7,
        "conservation_invariant": 0.88,
        "asymptotic_limit_bound": 0.86,
        "concentration_union_bound": 0.84,
    }.get(ch.kind, 0.5)

    if report.status == "PROVED":
        gid = uuid.uuid4().hex[:12]
        store.add_training_trace(
            tokens=toks,
            move_type="factor_split" if ch.kind in ("sobolev_young", "lyapunov_ode_real") else "trig_rewrite",
            features=[kind_idx, 1.0 if report.lean4_verified else 0.3, 0.9, 0.4, 0.0, 0.0, 0.1, 0.8, 0.7, 0.2, 0.0, 0.9, 0.4, 1.0],
            label=1.0,
            value_target=1.0,
            is_anchor=False,
            sync_mode="self",
            step_group_id=gid,
        )
        store.add_training_trace(
            tokens=toks,
            move_type="expand_simplify",
            features=[0.2, 0.0, 0.1, 0.0, 0.0, 0.3, 0.7, 0.1, 0.0, 0.1, 0.0, 0.1, 0.4, 0.0],
            label=0.15,
            value_target=0.2,
            is_anchor=False,
            sync_mode="self_alt",
            step_group_id=gid,
        )
    elif report.status == "REFUTED":
        store.add_training_trace(
            tokens=toks,
            move_type="numeric_root_refine",
            features=[kind_idx, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0],
            label=0.0,
            value_target=0.0,
            is_anchor=False,
            sync_mode="trap",
        )

    if report.status in ("PROVED", "REFUTED"):
        sig = f"STAGE4::{ch.kind}::{ch.statement}"
        sft = [
            {"role": "system", "content": "You are Math Whiz (Stage 4 Mathlib Graduate Investigator). Prove analysis, Hilbert, measure, and dynamical theorems formally in Lean 4 Mathlib without `sorry`, or refute false claims via concrete counterexamples."},
            {"role": "user", "content": ch.statement},
            {"role": "assistant", "content": f"{report.certificate}\n```lean\n{(report.lean4_code or '').strip()}\n```\nVerdict: {report.status}"},
        ]
        store.upsert_theorem_run(
            canonical_sig=sig,
            title=ch.title,
            topic=ch.topic,
            statement=ch.statement,
            domain_spec=f"Stage 4 Mathlib ({ch.kind})",
            lhs_str=ch.statement,
            rhs_str="0",
            status=report.status,
            proof_certificate=report.certificate,
            lemmas=list(report.retrieved_lemmas),
            counterexamples=[report.witness] if report.witness else [],
            barrier_tags=[] if report.status == "PROVED" else ["stage4_counterexample"],
            trace_steps=[{"cycle": 1, "tactic": report.winning_tactic or ch.kind, "goal_before": ch.statement, "goal_after": report.certificate}],
            sft_messages=sft,
            contrastive_pairs=list(report.contrastive_pairs),
            source=ch.source,
            cycles_used=1,
            rung="stage4_mathlib" if report.lean4_verified else "stage3_grad",
            lean4_verified=report.lean4_verified,
            lean4_code=report.lean4_code,
        )


def investigate_stage4_batch(
    store: ExperienceStore,
    challenges: Sequence[Stage4Challenge],
    *,
    run_lean4: bool = True,
    record_memory: bool = True,
    workspace_dir: str | Path = DEFAULT_LEAN_WORKSPACE,
) -> list[Stage4Report]:
    """Verify a batch of Stage 4 Mathlib graduate conjectures using grouped Lean 4 checking."""
    lemma_idx = get_mathlib_lemma_index(workspace_dir)
    lean_st = get_lean_status()
    mathlib_ok = bool(lean_st.get("available") and lemma_idx.is_available())

    analyzed: list[tuple[Stage4Challenge, str, tuple[str, ...], str, tuple[str, ...], str | None, dict[str, Any] | None, str]] = []
    batch_entries: list[tuple[str, Sequence[str], str]] = []
    for i, ch in enumerate(challenges):
        vkind, imps, body, lnames, cert, witness, tac = _synthesize_stage4_lean_candidate(ch, i, lemma_idx)
        analyzed.append((ch, vkind, imps, body, lnames, cert, witness, tac))
        if vkind == "CANDIDATE" and run_lean4 and mathlib_ok and body:
            batch_entries.append((str(i), imps, body))

    lean_results: dict[str, LeanVerifyResult] = {}
    if batch_entries:
        lean_results = verify_lean_proofs_grouped(batch_entries, timeout_s=60.0, workspace_dir=workspace_dir)

    reports: list[Stage4Report] = []
    for i, (ch, vkind, imps, body, lnames, cert, witness, tac) in enumerate(analyzed):
        if vkind == "REFUTED":
            rep = Stage4Report(
                challenge=ch,
                status="REFUTED",
                lean4_verified=False,
                lean4_code=None,
                lean4_imports=(),
                certificate=cert,
                retrieved_lemmas=lnames,
                witness=witness,
                winning_tactic=tac,
                contrastive_pairs=(
                    {
                        "prompt": f"Prove or refute: {ch.statement}",
                        "chosen": f"REFUTED via counterexample: {cert}",
                        "rejected": f"Assume `{ch.statement}` holds unconditionally.",
                        "margin": 1.0,
                        "topic": ch.topic,
                        "barrier_tags": ["stage4_counterexample"],
                    },
                ),
            )
        elif vkind == "CANDIDATE":
            lres = lean_results.get(str(i))
            full_code = ("\n".join(imps) + "\n\n" + body.strip() + "\n") if imps and body else None
            lean_ok = bool(lres and lres.ok)
            # Only certify PROVED when Lean + Mathlib verified (or explicit run_lean4=False test)
            if lean_ok or not run_lean4:
                rep = Stage4Report(
                    challenge=ch,
                    status="PROVED",
                    lean4_verified=lean_ok,
                    lean4_code=full_code if lean_ok else None,
                    lean4_imports=imps,
                    certificate=cert,
                    retrieved_lemmas=lnames,
                    witness=None,
                    winning_tactic=tac,
                    contrastive_pairs=(
                        {
                            "prompt": f"Lean 4 Mathlib proof for: {ch.statement}",
                            "chosen": full_code or (cert or ""),
                            "rejected": "Direct integer `omega` tactic fails over continuous Real / Hilbert / Measure types.",
                            "margin": 0.9,
                            "topic": ch.topic,
                            "barrier_tags": ["mathlib_lemma_selection"],
                        },
                    ),
                )
            else:
                err_msg = lres.error_summary if lres else ("Mathlib not mounted" if not mathlib_ok else "Lean verification failed")
                rep = Stage4Report(
                    challenge=ch,
                    status="UNPROVED",
                    lean4_verified=False,
                    lean4_code=None,
                    lean4_imports=imps,
                    certificate=f"Unproved ({err_msg})",
                    retrieved_lemmas=lnames,
                    witness=None,
                    winning_tactic=tac,
                )
        else:
            rep = Stage4Report(
                challenge=ch,
                status="UNPROVED",
                lean4_verified=False,
                lean4_code=None,
                lean4_imports=(),
                certificate=cert,
                retrieved_lemmas=lnames,
                witness=None,
                winning_tactic=tac,
            )

        if record_memory:
            _record_stage4_traces(store, ch, rep)
        reports.append(rep)

    return reports


def forge_stage4_conjecture(rng: random.Random, *, tier: int = 1, allow_traps: bool = True) -> Stage4Challenge:
    """Synthesize a fresh parametric Stage-4 graduate analysis/measure/PDE conjecture or trap."""
    is_trap = allow_traps and rng.random() < 0.22
    families = (
        "hilbert_energy",
        "sobolev_young",
        "bochner_measure",
        "calculus_convex",
        "lyapunov_ode_real",
        "complex_harmonic",
        "conservation_invariant",
        "asymptotic_limit_bound",
        "concentration_union_bound",
    )
    kind = rng.choice(families)

    if kind == "hilbert_energy":
        if is_trap:
            a = rng.randint(1, 3 + tier)
            b = rng.randint(1, 3 + tier)
            return Stage4Challenge("Hilbert Energy Trap", f"Unconstrained Hilbert Sum ||{a}u+{b}v||^2", kind, {"variant": "pythagorean_trap", "a": a, "b": b}, source="stage4:forge_trap")
        if rng.random() < 0.5:
            k = rng.choice([-1, 1]) * rng.randint(2, 6 + tier * 2)
            return Stage4Challenge("Hilbert Cauchy-Schwarz", f"Scaled Inner Product Bound |({k})<u,v>|", kind, {"variant": "cauchy_scaled", "k": k}, source="stage4:forge_hilbert")
        a = rng.randint(1, 3 + tier)
        b = rng.randint(1, 3 + tier)
        return Stage4Challenge("Hilbert Orthogonal Energy", f"Orthogonal Sum Norm ||{a}u+{b}v||^2", kind, {"variant": "orthogonal_energy", "a": a, "b": b}, source="stage4:forge_hilbert_perp")

    if kind == "sobolev_young":
        a = rng.randint(1, 4 + tier)
        b = rng.randint(1, 4 + tier)
        max_c = int(math.isqrt(4 * a * b))
        if is_trap:
            c = max_c + rng.randint(2, 4 + tier)
            return Stage4Challenge("Indefinite Energy Trap", f"Indefinite Form {a}x^2 + {b}y^2 >= {c}xy", kind, {"a": a, "b": b, "c": c}, source="stage4:forge_trap")
        c = rng.choice([-1, 1]) * rng.randint(max(1, max_c // 2), max(1, max_c))
        return Stage4Challenge("Coercive Sobolev / Young Form", f"Coercive Form {a}x^2 + {b}y^2 >= {c}xy", kind, {"a": a, "b": b, "c": c}, source="stage4:forge_sobolev")

    if kind == "bochner_measure":
        c1 = rng.randint(1, 4 + tier)
        if is_trap:
            c2 = c1 - rng.randint(1, c1)
            return Stage4Challenge("Measure Sign Trap", f"Inverted Bochner Scaling ({c1} vs {c2})", kind, {"variant": "mono_trap", "c1": c1, "c2": c2}, source="stage4:forge_trap")
        if rng.random() < 0.45:
            return Stage4Challenge("Bochner Triangle Bound", f"Norm-Integral Inequality (scale {c1})", kind, {"variant": "norm_triangle", "c1": c1}, source="stage4:forge_bochner_norm")
        c2 = c1 + rng.randint(1, 5 + tier)
        return Stage4Challenge("Bochner Measure Monotonicity", f"Scaled Measure Integral ({c1} <= {c2})", kind, {"variant": "mono_scale", "c1": c1, "c2": c2}, source="stage4:forge_bochner_mono")

    if kind == "calculus_convex":
        c = rng.randint(1, 5 + tier * 2)
        if is_trap:
            return Stage4Challenge("Convexity Growth Trap", f"Sub-Exponential Trap {c}(x+2) >= {c}e^x", kind, {"variant": "convex_trap", "c": c}, source="stage4:forge_trap")
        variant = rng.choice(("exp_tangent", "log_tangent", "mvt_mono"))
        return Stage4Challenge("Real Analysis / MVT", f"Real Bound {variant} (scale {c})", kind, {"variant": variant, "c": c}, source="stage4:forge_calculus")

    if kind == "lyapunov_ode_real":
        if is_trap:
            k = rng.randint(1, 3 + tier)
            w = rng.randint(1, 3)
            return Stage4Challenge("Anti-Dissipative Flow Trap", f"Unstable Real Flow dx={k}x-{w}y, dy={w}x+{k}y", kind, {"vars": ["x", "y"], "ode": [f"{k}*x - {w}*y", f"{w}*x + {k}*y"], "energy": "x**2 + y**2"}, source="stage4:forge_trap")
        a = rng.randint(1, 4 + tier)
        d = rng.randint(1, 4 + tier)
        b = rng.randint(1, 3)
        return Stage4Challenge("Real Lyapunov Dissipation", f"Dissipative Coupled Flow (-{a}x+{b}y, -{b}x-{d}y)", kind, {"vars": ["x", "y"], "ode": [f"-{a}*x + {b}*y", f"-{b}*x - {d}*y"], "energy": "x**2 + y**2"}, source="stage4:forge_lyapunov")

    if kind == "complex_harmonic":
        if is_trap:
            k = rng.randint(1, 4)
            return Stage4Challenge("Complex Triangle Trap", f"Reversed Complex Triangle (scale {k})", kind, {"variant": "triangle_trap", "k": k}, source="stage4:forge_trap")
        if rng.random() < 0.5:
            pe = rng.randint(2, 4 + tier)
            qe = rng.randint(1, 3 + tier)
            return Stage4Challenge("Complex Harmonic Norm", f"Multiplicative Modulus ‖z^{pe}*w^{qe}‖", kind, {"variant": "norm_mul", "p": pe, "q": qe}, source="stage4:forge_complex_mul")
        a = rng.randint(1, 4 + tier)
        b = rng.randint(1, 4 + tier)
        return Stage4Challenge("Complex Harmonic Triangle", f"Weighted Complex Triangle ({a}, {b})", kind, {"variant": "triangle_scaled", "a": a, "b": b}, source="stage4:forge_complex_tri")

    if kind == "conservation_invariant":
        m_v = rng.randint(1, 4 + tier)
        w_v = rng.randint(1, 4 + tier)
        if is_trap:
            return Stage4Challenge("Virial Scaling Trap", f"Over-tight Virial {4*m_v*w_v}xv <= {m_v}v^2 + {m_v*w_v**2}x^2", kind, {"variant": "conservation_trap", "m": m_v, "w": w_v}, source="stage4:forge_trap")
        if rng.random() < 0.5:
            k_v = rng.randint(2, 5 + tier)
            return Stage4Challenge("Symplectic Midpoint Energy", f"Discrete Midpoint Energy Conservation (m={m_v}, k={k_v})", kind, {"variant": "symplectic_midpoint", "m": m_v, "k": k_v}, source="stage4:forge_conservation")
        return Stage4Challenge("Harmonic Virial Equipartition", f"Virial Bound 2*({m_v}*{w_v})*|x*v| <= {m_v}*v^2 + {m_v}*{w_v}^2*x^2", kind, {"variant": "virial_equipartition", "m": m_v, "w": w_v}, source="stage4:forge_virial")

    if kind == "asymptotic_limit_bound":
        c = rng.randint(1, 5 + tier)
        if is_trap:
            return Stage4Challenge("Relativistic Bound Trap", f"Reversed Doppler (1-beta)^(-1) <= 1+beta (scale {c})", kind, {"variant": "relativistic_trap", "c": c}, source="stage4:forge_trap")
        if rng.random() < 0.5:
            return Stage4Challenge("Relativistic Factor Excess", f"Doppler Lower Bound {c}*(1+beta) <= {c}/(1-beta)", kind, {"variant": "relativistic_excess", "c": c}, source="stage4:forge_asymptotic")
        return Stage4Challenge("Stefan-Boltzmann T^4 Gap", f"Radiative Convexity {c}*4*T0^3*(T-T0) <= {c}*(T^4-T0^4)", kind, {"variant": "stefan_boltzmann_gap", "c": c}, source="stage4:forge_stefan_boltzmann")

    c = rng.randint(1, 4 + tier)
    if is_trap:
        k_v = rng.randint(2, 5)
        return Stage4Challenge("Union Bound Reversal Trap", f"False Lower Union Bound {k_v}*b <= sum(p_i)", kind, {"variant": "union_trap", "k": k_v, "c": c}, source="stage4:forge_trap")
    if rng.random() < 0.5:
        return Stage4Challenge("Chebyshev Tail Indicator", f"Chebyshev Moment Indicator Bound (scale {c})", kind, {"variant": "chebyshev_indicator", "c": c}, source="stage4:forge_chebyshev")
    return Stage4Challenge("Look-Elsewhere Bonferroni Union", f"Finite Union Bound sum p_i <= card(s)*{c}*b", kind, {"variant": "bonferroni_union", "c": c}, source="stage4:forge_bonferroni")


def stage4_qualifying_suite(count: int = 28, *, seed: int | None = None) -> tuple[Stage4Challenge, ...]:
    """Generate a fresh rotating Stage-4 Qualifying Exam (>=25 unique Mathlib proofs across 9 families + 3 traps)."""
    rng = random.Random(seed if seed is not None else time.time_ns())
    families = (
        "hilbert_energy",
        "sobolev_young",
        "bochner_measure",
        "calculus_convex",
        "lyapunov_ode_real",
        "complex_harmonic",
        "conservation_invariant",
        "asymptotic_limit_bound",
        "concentration_union_bound",
    )
    selected: list[Stage4Challenge] = []
    seen_stmts: set[str] = set()

    def _add_unique(ch: Stage4Challenge) -> bool:
        if ch.statement in seen_stmts:
            return False
        seen_stmts.add(ch.statement)
        selected.append(ch)
        return True

    # Ensure balanced coverage across all 6 Mathlib graduate families (target: 25+ provable, 3 traps)
    provable_target = max(25, count - 3)
    attempts = 0
    while len(selected) < provable_target and attempts < 400:
        attempts += 1
        fam = families[len(selected) % len(families)]
        # Synthesize strictly within target family without traps
        cand = forge_stage4_conjecture(rng, tier=3, allow_traps=False)
        if cand.kind != fam and attempts < 300:
            continue
        _add_unique(cand)
    while len(selected) < provable_target:
        _add_unique(forge_stage4_conjecture(rng, tier=4, allow_traps=False))

    trap_attempts = 0
    while len(selected) < count and trap_attempts < 200:
        trap_attempts += 1
        cand = forge_stage4_conjecture(rng, tier=3, allow_traps=True)
        if "Trap" in cand.topic or "trap" in cand.source:
            _add_unique(cand)
    while len(selected) < count:
        _add_unique(forge_stage4_conjecture(rng, tier=4, allow_traps=False))

    return tuple(selected[:count])


def run_stage4_qualifying_exam(
    store: ExperienceStore,
    *,
    count: int = 28,
    seed: int | None = None,
    run_lean4: bool = True,
    record: bool = True,
    export_jsonl: bool = True,
    export_dir: str | Path = "data/finetune",
) -> dict[str, Any]:
    """Run a rotating 28-problem Stage 4 Mathlib Qualifying Exam (>=25 Mathlib-verified proofs)."""
    t0 = time.perf_counter()
    used_seed = seed if seed is not None else int(time.time_ns() % 1_000_000_000)
    suite = stage4_qualifying_suite(count=max(26, count), seed=used_seed)
    reports = investigate_stage4_batch(store, suite, run_lean4=run_lean4, record_memory=record)
    items: list[dict[str, Any]] = []
    passed = 0
    mathlib_verified = 0
    for rep in reports:
        exp = "REFUTED" if "Trap" in rep.challenge.topic or "trap" in rep.challenge.source else "PROVED"
        ok = rep.status == exp
        if ok:
            passed += 1
        if rep.status == "PROVED" and rep.lean4_verified:
            mathlib_verified += 1
        items.append(
            {
                "title": rep.challenge.title,
                "topic": rep.challenge.topic,
                "kind": rep.challenge.kind,
                "expected": exp,
                "status": rep.status,
                "passed": ok,
                "lean4_verified": rep.lean4_verified,
                "retrieved_lemmas": list(rep.retrieved_lemmas),
                "certificate": rep.certificate,
            }
        )

    pass_rate = passed / max(1, len(suite))
    qualified = mathlib_verified >= 25 and pass_rate >= 0.85
    if record and export_jsonl:
        store.export_theorem_jsonl(out_dir=export_dir)
    return {
        "stage": 4,
        "seed": used_seed,
        "total": len(suite),
        "passed": passed,
        "pass_rate": round(pass_rate, 4),
        "mathlib_verified": mathlib_verified,
        "qualified": qualified,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "items": items,
    }


def run_grad_session(
    store: ExperienceStore,
    *,
    count: int = 6,
    tier: int = 1,
    include_stage3: bool = True,
    run_lean4: bool = True,
    export_jsonl: bool = True,
    export_dir: str | Path = "data/finetune",
    seed: int | None = None,
    brain: BrainScorer | None = None,
) -> dict[str, Any]:
    """Run one autonomous Stage 3/4 Graduate Mathematics session for Auto-Pilot workers."""
    t0 = time.perf_counter()
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 1000000)
    st_lean = get_lean_status()
    mathlib_ok = bool(st_lean.get("mathlib_available"))

    n_s3 = max(1, count // 3) if include_stage3 else 0
    n_s4 = max(1, count - n_s3) if mathlib_ok else 0
    if not mathlib_ok:
        n_s3 = count

    proved = 0
    refuted = 0
    unproved = 0
    lean4_cnt = 0
    mathlib_cnt = 0
    items: list[dict[str, Any]] = []

    if n_s4 > 0:
        s4_challenges = [forge_stage4_conjecture(rng, tier=tier) for _ in range(n_s4)]
        for rep in investigate_stage4_batch(store, s4_challenges, run_lean4=run_lean4, record_memory=True):
            if rep.status == "PROVED":
                proved += 1
            elif rep.status == "REFUTED":
                refuted += 1
            else:
                unproved += 1
            if rep.lean4_verified:
                lean4_cnt += 1
                if rep.status == "PROVED":
                    mathlib_cnt += 1
            items.append(
                {
                    "rung": "stage4_mathlib",
                    "title": rep.challenge.title,
                    "topic": rep.challenge.topic,
                    "status": rep.status,
                    "lean4_verified": rep.lean4_verified,
                    "certificate": rep.certificate,
                }
            )

    if n_s3 > 0:
        inv3 = GradMathInvestigator(store=store, brain=brain or EvidenceHeuristicScorer())
        p_choices = [3, 3, 5] if rng.random() < 0.7 else [3, 5]
        s3_resolved = 0
        s3_lean_ok = 0
        for idx_s3 in range(n_s3):
            if idx_s3 % 3 == 0:
                p_val = rng.choice(p_choices)
                ch3 = GradChallenge(
                    "Number Theory Descent",
                    f"Parametric Descent x^2 + y^2 = {p_val}z^2",
                    "fermat_descent",
                    {"a": 1, "b": 1, "p": p_val},
                    source=f"grad:auto_descent_{p_val}",
                )
            elif idx_s3 % 3 == 1:
                r1 = rng.randint(1, 2 + tier)
                r2 = r1 + rng.randint(1, 3)
                a1 = rng.randint(1, 2)
                a2 = rng.randint(1, 2)
                ch3 = GradChallenge(
                    "Strong Induction Recurrence",
                    f"Order-2 Recurrence Roots ({r1}, {r2})",
                    "recurrence_induction",
                    {"c0": a1 + a2, "c1": a1 * r1 + a2 * r2, "p": r1 + r2, "q": -(r1 * r2), "terms": [(a1, r1), (a2, r2)]},
                    source="grad:auto_rec",
                )
            else:
                d1 = rng.randint(1, 3 + tier)
                d2 = rng.randint(1, 3 + tier)
                ch3 = GradChallenge(
                    "Dynamical Stability (ODE/PDE Energy)",
                    f"Stage-3 Lyapunov (-{d1}x+y, -x-{d2}y)",
                    "lyapunov_decay",
                    {"vars": ["x", "y"], "ode": [f"-{d1}*x + y", f"-x - {d2}*y"], "energy": "x**2 + y**2"},
                    source="grad:auto_lyap",
                )
            rep3 = inv3.investigate(ch3, record_memory=True, run_lean4=run_lean4)
            if rep3.status == "PROVED":
                proved += 1
                s3_resolved += 1
            elif rep3.status == "REFUTED":
                refuted += 1
                s3_resolved += 1
            else:
                unproved += 1
            if rep3.lean4_verified:
                lean4_cnt += 1
                s3_lean_ok += 1
            items.append(
                {
                    "rung": "stage3_grad",
                    "title": ch3.title,
                    "topic": ch3.topic,
                    "status": rep3.status,
                    "lean4_verified": rep3.lean4_verified,
                    "certificate": rep3.certificate,
                }
            )
        if s3_resolved > 0:
            s3_rate = s3_resolved / max(1, n_s3)
            cur_s3 = store.get_curriculum_tiers().get("stage3_grad") or {"tier": 1, "streak": 0}
            cur_t = int(cur_s3.get("tier", 1) or 1)
            cur_st = int(cur_s3.get("streak", 0) or 0)
            if s3_rate >= 0.75:
                nxt_st = cur_st + 1
                if cur_t < store.MAX_CURRICULUM_TIER and (nxt_st >= 2 or (s3_rate >= 0.99 and s3_lean_ok >= 1)):
                    store.update_curriculum_tier(
                        "stage3_grad",
                        tier=cur_t + 1,
                        streak=0,
                        pass_rate=round(s3_rate, 4),
                        pure_nn_rate=round(s3_lean_ok / max(1, n_s3), 4),
                    )
                else:
                    store.update_curriculum_tier(
                        "stage3_grad",
                        tier=cur_t,
                        streak=nxt_st,
                        pass_rate=round(s3_rate, 4),
                        pure_nn_rate=round(s3_lean_ok / max(1, n_s3), 4),
                    )

    export_info = store.export_theorem_jsonl(out_dir=export_dir) if export_jsonl else None
    return {
        "count": len(items),
        "proved_count": proved,
        "refuted_count": refuted,
        "unproved_count": unproved,
        "lean4_verified_count": lean4_cnt,
        "mathlib_verified_count": mathlib_cnt,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "items": items,
        "export": export_info,
    }
