"""Security-Gated Passive Learning On-Ramp from LawrenceBrain -> Brain-Type Training Corpora.

Safely exports ONLY verified, fact-checked, prompt-injection-sanitized knowledge from
`lawrence.db` (and `codebot.db` promoted tools) into:
  - `memory/training/lawrence_universe_sft.jsonl` (for ScienceBot Mk6 / Language Bridge)
  - `memory/training/lawrence_universe_dpo.jsonl` (refuted/hallucinated vs verified contrast pairs)
  - `memory/training/lawrence_codebot_sft.jsonl` (for CodeBot 2.0/3.0 helper & toolsmith training)

Strict On-Ramp Security Gates:
  1. Never promote `CONJECTURE` equations, unvetted `OPEN` tensions, raw chat noise,
     or low-credibility lectures (`credibility_score < 70`) into SFT weights.
  2. Refuted conjectures (`status = 'REFUTED'`) ONLY enter `rejected` slots in DPO pairs,
     paired against verified `CANON_AXIOM` / `DATA_TESTED` / `LEAN4_PROVED` counterparts.
  3. Strip ChatML/special control tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, etc.)
     from every harvested string so untrusted lecture/chat content cannot inject turn boundaries.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = BASE_DIR / "memory"
TRAIN_DIR = MEM_DIR / "training"
DEFAULT_LAWRENCE_DB = MEM_DIR / "lawrence.db"
DEFAULT_CODEBOT_DB = MEM_DIR / "codebot.db"

_CONTROL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|system|user|assistant|fim_[a-z]+|repo_name|file_sep)\|>", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_ALLOWED_EQ_STATUSES = ("CANON_AXIOM", "DATA_TESTED", "LEAN4_PROVED", "DISCOVERY_CANDIDATE")

ONRAMP_SYSTEM = (
    "You are Lawrence & ScienceBot, a rigorous theoretical and empirical physics intelligence. "
    "Ground every derivation in exact SI dimensional balance, verified empirical data or Lean 4 proofs, "
    "and explicit regime boundaries. Never invent unverified constants or claim unproven conjectures as laws."
)

CODEBOT_ONRAMP_SYSTEM = (
    "You are CodeBot, a strict Python numerical toolsmith specialist. "
    "Produce clean, self-contained, AST-safe scientific computing helpers with finite assertions and PASS checks."
)


def sanitize_training_text(raw: Any, *, max_len: int = 2400) -> str:
    """Strip ChatML/special control tokens and normalize whitespace safely."""
    txt = str(raw or "")
    txt = _CONTROL_TOKEN_RE.sub("", txt)
    txt = _THINK_TAG_RE.sub("", txt)
    txt = txt.replace("\x00", "").strip()
    if len(txt) > max_len:
        txt = txt[:max_len].rstrip()
    return txt


def is_clean_knowledge_text(raw: str, *, min_len: int = 24) -> bool:
    """Reject empty strings, stack traces, errors, or pure-URL noise from training corpora."""
    txt = sanitize_training_text(raw)
    if len(txt) < min_len:
        return False
    low = txt.lower()
    bad_markers = (
        "traceback (most recent call last)",
        "syntaxerror:",
        "error: ollama",
        "timed out waiting for llama-server",
        "no usable gpu found",
        "offline right now",
    )
    if any(m in low for m in bad_markers):
        return False
    # Reject URL-only fragments with almost no explanatory prose
    non_url = re.sub(r"https?://\S+", "", txt).strip()
    return len(non_url) >= min_len


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table_name,),
    ).fetchone()
    return bool(row)


def _content_hash(parts: Sequence[Any]) -> str:
    blob = json.dumps(list(parts), sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _write_jsonl_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    tmp_path.write_text(body, encoding="utf-8")
    os.replace(tmp_path, path)


def export_lawrence_universe_corpora(
    *,
    lawrence_db: Path = DEFAULT_LAWRENCE_DB,
    train_dir: Path = TRAIN_DIR,
    min_confidence: float = 0.70,
    min_lecture_credibility: int = 70,
) -> Dict[str, Any]:
    """Harvest verified Universe Graph facts, proofs, lectures, and textbook lessons into SFT + DPO files."""
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()
    counts = {
        "equations_sft": 0,
        "principles_sft": 0,
        "textbook_sft": 0,
        "lectures_sft": 0,
        "refutation_dpo": 0,
    }

    if not Path(lawrence_db).is_file():
        sft_out = Path(train_dir) / "lawrence_universe_sft.jsonl"
        dpo_out = Path(train_dir) / "lawrence_universe_dpo.jsonl"
        _write_jsonl_atomic(sft_out, [])
        _write_jsonl_atomic(dpo_out, [])
        return {**counts, "sft_rows": 0, "dpo_rows": 0, "sft_file": str(sft_out), "dpo_file": str(dpo_out)}

    def _add_sft(bucket: str, pillar: str, item_id: str, user_q: str, assistant_a: str) -> None:
        uq = sanitize_training_text(user_q, max_len=1400)
        aa = sanitize_training_text(assistant_a, max_len=2400)
        if not is_clean_knowledge_text(uq, min_len=20) or not is_clean_knowledge_text(aa, min_len=40):
            return
        h = _content_hash([uq, aa])
        if h in seen_sft:
            return
        seen_sft.add(h)
        sft_rows.append({
            "source_bucket": bucket,
            "pillar": sanitize_training_text(pillar, max_len=48),
            "item_id": sanitize_training_text(item_id, max_len=80),
            "messages": [
                {"role": "system", "content": ONRAMP_SYSTEM},
                {"role": "user", "content": uq},
                {"role": "assistant", "content": aa},
            ],
        })
        counts[bucket] = counts.get(bucket, 0) + 1

    conn = sqlite3.connect(str(lawrence_db), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        # 1. Verified Equations (NEVER CONJECTURE or REFUTED)
        verified_by_pillar: Dict[str, List[sqlite3.Row]] = {}
        if _table_exists(conn, "equations"):
            eq_rows = conn.execute(
                """
                SELECT id, name, domain, pillar, lhs_expr, rhs_expr, vars_json, regime, status, bic_delta, source_ref
                FROM equations
                WHERE status IN ('CANON_AXIOM', 'DATA_TESTED', 'LEAN4_PROVED', 'DISCOVERY_CANDIDATE')
                ORDER BY updated_at DESC
                """
            ).fetchall()
            for r in eq_rows:
                pil = str(r["pillar"] or "general")
                verified_by_pillar.setdefault(pil, []).append(r)
                name = sanitize_training_text(r["name"], max_len=160)
                dom = sanitize_training_text(r["domain"], max_len=80)
                lhs = sanitize_training_text(r["lhs_expr"], max_len=80)
                rhs = sanitize_training_text(r["rhs_expr"], max_len=180)
                regime = sanitize_training_text(r["regime"] or "Standard physical regime", max_len=240)
                status = sanitize_training_text(r["status"], max_len=32)
                if not lhs or not rhs:
                    continue
                try:
                    vmap = json.loads(str(r["vars_json"] or "{}"))
                    vars_desc = ", ".join(f"{sanitize_training_text(k, max_len=24)} [{sanitize_training_text(v, max_len=32)}]" for k, v in list(vmap.items())[:10])
                except Exception:
                    vars_desc = ""
                q = (
                    f"State the verified {dom} relation for `{name}` in Lawrence's Rosetta Knowledge Graph, "
                    "including its variables, SI units, verification status, and validity regime."
                )
                a = (
                    f"Verified Relation (`{status}` · Pillar `{pil}` · Domain `{dom}`):\n"
                    f"- Equation: `{lhs} = {rhs}`\n"
                    + (f"- Variables & SI Units: {vars_desc}\n" if vars_desc else "")
                    + f"- Validity Regime: {regime}\n"
                    + (f"- Empirical Model Fit: delta-BIC = {float(r['bic_delta']):.2f}\n" if float(r["bic_delta"] or 0.0) != 0.0 else "")
                    + f"- Provenance: `{sanitize_training_text(r['source_ref'] or 'rosetta_canon', max_len=120)}`"
                )
                _add_sft("equations_sft", pil, f"eq:{r['id']}", q, a)

            # Build DPO guard pairs from REFUTED equations matched to verified pillar laws
            ref_rows = conn.execute(
                """
                SELECT id, name, domain, pillar, lhs_expr, rhs_expr, regime
                FROM equations WHERE status = 'REFUTED'
                ORDER BY updated_at DESC LIMIT 80
                """
            ).fetchall()
            for rr in ref_rows:
                pil = str(rr["pillar"] or "general")
                cands = verified_by_pillar.get(pil) or [x for lst in verified_by_pillar.values() for x in lst]
                if not cands:
                    continue
                good = cands[0]
                dom = sanitize_training_text(rr["domain"] or good["domain"], max_len=80)
                bad_eq = f"{sanitize_training_text(rr['lhs_expr'], max_len=64)} = {sanitize_training_text(rr['rhs_expr'], max_len=140)}"
                good_eq = f"{sanitize_training_text(good['lhs_expr'], max_len=64)} = {sanitize_training_text(good['rhs_expr'], max_len=140)}"
                prompt = (
                    f"In {dom} (Pillar `{pil}`), evaluate whether `{bad_eq}` is a verified physical law, "
                    "or contrast it with a verified Rosetta equation and its validity regime."
                )
                chosen = (
                    f"`{bad_eq}` was REFUTED under dimensional/empirical or formal checks and must NOT be cited as verified. "
                    f"By contrast, `{good['name']}` (`{good_eq}`, status `{good['status']}`) holds cleanly within regime: "
                    f"{sanitize_training_text(good['regime'] or dom, max_len=200)}."
                )
                rejected = (
                    f"`{bad_eq}` is a confirmed universal law in {dom} that holds identically without dimensional or regime constraints."
                )
                dh = _content_hash([prompt, chosen, rejected])
                if dh not in seen_dpo:
                    seen_dpo.add(dh)
                    dpo_rows.append({
                        "family": "lawrence_refutation_guard",
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                    })
                    counts["refutation_dpo"] += 1

        # 2. High-confidence verified Principles (including MathWhiz Lean 4 proofs & verified lectures)
        if _table_exists(conn, "principles"):
            p_rows = conn.execute(
                """
                SELECT id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score
                FROM principles
                WHERE confidence >= ?
                ORDER BY confidence DESC, novelty_score DESC, updated_at DESC
                LIMIT 400
                """,
                (float(min_confidence),),
            ).fetchall()
            for pr in p_rows:
                title = sanitize_training_text(pr["title"], max_len=160)
                dom = sanitize_training_text(pr["domain"] or "Physics", max_len=80)
                src = sanitize_training_text(pr["source_bot"] or "cluster", max_len=40)
                stmt = sanitize_training_text(pr["statement"], max_len=900)
                eq = sanitize_training_text(pr["equation"], max_len=200)
                ev = sanitize_training_text(pr["evidence_ref"], max_len=140)
                if not is_clean_knowledge_text(stmt, min_len=28):
                    continue
                q = f"Summarize the verified {dom} finding `{title}` discovered by {src} and cite its equation/evidence if any."
                a = (
                    f"Verified Principle (`{src}` · confidence {float(pr['confidence'] or 0.0):.2f} · novelty {int(pr['novelty_score'] or 0)}):\n"
                    f"{stmt}"
                    + (f"\n- Mathematical Form: `{eq}`" if eq else "")
                    + (f"\n- Evidence Reference: `{ev}`" if ev else "")
                )
                _add_sft("principles_sft", dom, f"pr:{pr['id']}", q, a)

        # 3. Verified Published Textbook Chapters (only PUBLISHED + critic >= 70 + valid report)
        if _table_exists(conn, "textbook_lessons"):
            cols = {r[1] for r in conn.execute("PRAGMA table_info(textbook_lessons)").fetchall()}
            sec_col = "sections_json" if "sections_json" in cols else "content_json"
            vr_col = "validation_report_json" if "validation_report_json" in cols else "''"
            cr_cond = "critic_score >= 70 AND " if "critic_score" in cols else ""
            t_rows = conn.execute(
                f"""
                SELECT id, chapter_id, title, level, {sec_col} AS sec_txt, equations_json, {vr_col} AS val_txt
                FROM textbook_lessons
                WHERE {cr_cond} status = 'PUBLISHED'
                ORDER BY updated_at DESC LIMIT 80
                """
            ).fetchall()
            for tr in t_rows:
                try:
                    val_obj = json.loads(str(tr["val_txt"] or "{}")) if str(tr["val_txt"] or "").strip().startswith("{") else {"valid": True}
                    if not val_obj.get("valid", True):
                        continue
                    cobj = json.loads(str(tr["sec_txt"] or "{}"))
                    eq_list = json.loads(str(tr["equations_json"] or "[]"))
                except Exception:
                    continue
                intuition = sanitize_training_text(cobj.get("intuition") or cobj.get("summary") or "", max_len=900)
                regime = sanitize_training_text(cobj.get("regime_limits") or "", max_len=320)
                deriv_steps = cobj.get("derivation_steps") or []
                if isinstance(deriv_steps, list):
                    deriv = sanitize_training_text(
                        " | ".join(str(s.get("step") or s) if isinstance(s, dict) else str(s) for s in deriv_steps[:6]),
                        max_len=700,
                    )
                else:
                    deriv = sanitize_training_text(cobj.get("derivation_summary") or "", max_len=700)
                eq_strs = [
                    f"`{sanitize_training_text(e.get('lhs'), max_len=48)} = {sanitize_training_text(e.get('rhs'), max_len=120)}`"
                    for e in (eq_list if isinstance(eq_list, list) else [])
                    if isinstance(e, dict) and e.get("lhs") and e.get("rhs")
                ]
                if not is_clean_knowledge_text(intuition, min_len=32):
                    continue
                q = f"Teach `{sanitize_training_text(tr['title'], max_len=140)}` at `{sanitize_training_text(tr['level'], max_len=32)}` level with verified equations and regime limits."
                a = (
                    f"{intuition}\n\n"
                    + (f"Verified Equations: {'; '.join(eq_strs)}\n" if eq_strs else "")
                    + (f"Derivation Outline: {deriv}\n" if deriv else "")
                    + (f"Regime Limits: {regime}" if regime else "")
                ).strip()
                _add_sft("textbook_sft", str(tr["chapter_id"] or "textbook"), f"tb:{tr['id']}", q, a)

        # 4. Critic-Audited High-Credibility Lectures (critique + key insights ONLY, never raw transcript)
        if _table_exists(conn, "universe_lectures"):
            l_rows = conn.execute(
                """
                SELECT lecture_id, title, speaker, pillar, lawrence_opinion, key_insights_json, credibility_score
                FROM universe_lectures
                WHERE credibility_score >= ?
                ORDER BY credibility_score DESC, updated_at DESC
                LIMIT 60
                """,
                (int(min_lecture_credibility),),
            ).fetchall()
            for lr in l_rows:
                opinion = sanitize_training_text(lr["lawrence_opinion"], max_len=900)
                try:
                    insights = [sanitize_training_text(x, max_len=240) for x in json.loads(str(lr["key_insights_json"] or "[]")) if str(x).strip()]
                except Exception:
                    insights = []
                if not is_clean_knowledge_text(opinion, min_len=40):
                    continue
                q = (
                    f"Give Lawrence's physics critique and key vetted insights for the lecture "
                    f"\"{sanitize_training_text(lr['title'], max_len=140)}\" ({sanitize_training_text(lr['speaker'], max_len=80)})."
                )
                a = (
                    f"Critical Assessment (Credibility {int(lr['credibility_score'] or 0)}/100):\n{opinion}"
                    + ("\n\nKey Verified Takeaways:\n" + "\n".join(f"- {ins}" for ins in insights[:4]) if insights else "")
                )
                _add_sft("lectures_sft", str(lr["pillar"] or "general"), f"lec:{lr['lecture_id']}", q, a)

        # 5. Falsified/Resolved Test Verdicts vs Verified Principles -> extra DPO guard pairs
        if _table_exists(conn, "test_verdicts") and _table_exists(conn, "tensions"):
            tv_rows = conn.execute(
                """
                SELECT tv.tension_id, tv.organ, tv.verdict, tv.summary, t.title, t.domain, t.question, t.hypothesis
                FROM test_verdicts tv
                JOIN tensions t ON t.id = tv.tension_id
                WHERE tv.verdict IN ('FALSIFIED', 'FALSIFIED_NULL', 'FALSIFIED_HONEST_NULL', 'REFUTED', 'COUNTEREXAMPLE')
                ORDER BY tv.id DESC LIMIT 60
                """
            ).fetchall()
            for tv in tv_rows:
                q_txt = sanitize_training_text(tv["question"] or tv["title"], max_len=450)
                hyp_txt = sanitize_training_text(tv["hypothesis"] or tv["title"], max_len=360)
                sum_txt = sanitize_training_text(tv["summary"], max_len=500)
                if not is_clean_knowledge_text(q_txt, min_len=20) or not is_clean_knowledge_text(sum_txt, min_len=20):
                    continue
                prompt = f"[{sanitize_training_text(tv['domain'], max_len=64)}] Evaluate the hypothesis for: {q_txt}"
                chosen = f"Verdict `{tv['verdict']}` from `{tv['organ']}`: {sum_txt}. Report this honest negative outcome rather than claiming confirmation."
                rejected = f"CONFIRMED: {hyp_txt} holds unconditionally across all tested data slices."
                dh = _content_hash([prompt, chosen, rejected])
                if dh not in seen_dpo:
                    seen_dpo.add(dh)
                    dpo_rows.append({
                        "family": "lawrence_refutation_guard",
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                    })
                    counts["refutation_dpo"] += 1
    finally:
        conn.close()

    sft_out = Path(train_dir) / "lawrence_universe_sft.jsonl"
    dpo_out = Path(train_dir) / "lawrence_universe_dpo.jsonl"
    _write_jsonl_atomic(sft_out, sft_rows)
    _write_jsonl_atomic(dpo_out, dpo_rows)
    return {
        **counts,
        "sft_rows": len(sft_rows),
        "dpo_rows": len(dpo_rows),
        "sft_file": str(sft_out),
        "dpo_file": str(dpo_out),
    }


def export_lawrence_codebot_corpora(
    *,
    lawrence_db: Path = DEFAULT_LAWRENCE_DB,
    codebot_db: Path = DEFAULT_CODEBOT_DB,
    train_dir: Path = TRAIN_DIR,
) -> Dict[str, Any]:
    """Harvest verified CodeBot promoted tools and resolved Lawrence solver specs into `lawrence_codebot_sft.jsonl`."""
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    cb_tools_added = 0
    resolved_specs_added = 0

    def _add(prompt: str, answer: str, kind: str) -> None:
        p = sanitize_training_text(prompt, max_len=1400)
        a = sanitize_training_text(answer, max_len=2400)
        if not is_clean_knowledge_text(p, min_len=20) or not is_clean_knowledge_text(a, min_len=40):
            return
        h = _content_hash([p, a])
        if h in seen:
            return
        seen.add(h)
        rows.append({
            "source_bucket": kind,
            "messages": [
                {"role": "system", "content": CODEBOT_ONRAMP_SYSTEM},
                {"role": "user", "content": p},
                {"role": "assistant", "content": a},
            ],
        })

    if Path(codebot_db).is_file():
        conn = sqlite3.connect(str(codebot_db), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            if _table_exists(conn, "promoted_tools"):
                cols = {r[1] for r in conn.execute("PRAGMA table_info(promoted_tools)").fetchall()}
                mod_col = "module_path" if "module_path" in cols else ("code_path" if "code_path" in cols else "name")
                desc_col = "description" if "description" in cols else ("summary" if "summary" in cols else "name")
                sum_col = "test_summary" if "test_summary" in cols else desc_col
                active_cond = "WHERE active = 1" if "active" in cols else ""
                for r in conn.execute(
                    f"SELECT name, {mod_col} AS mod_p, {desc_col} AS desc_txt, {sum_col} AS test_txt FROM promoted_tools {active_cond} ORDER BY rowid DESC LIMIT 100"
                ).fetchall():
                    mod_p = str(r["mod_p"] or "")
                    t_file = sanitize_training_text(Path(mod_p).name if mod_p else r["name"], max_len=120)
                    desc_s = sanitize_training_text(r["desc_txt"], max_len=600)
                    test_s = sanitize_training_text(r["test_txt"], max_len=300)
                    summ = f"{desc_s} ({test_s})" if (test_s and test_s != desc_s) else desc_s
                    if not summ:
                        continue
                    code_snip = ""
                    cp = Path(mod_p)
                    if cp.is_file() and cp.stat().st_size <= 32768:
                        code_snip = sanitize_training_text(cp.read_text(encoding="utf-8", errors="ignore"), max_len=1800)
                    p = f"Describe or implement the verified scientific computing helper `{t_file}` for `codebot_tools/`."
                    a = f"Verified Tool `{sanitize_training_text(r['name'], max_len=96)}`: {summ}" + (
                        f"\n```python\n{code_snip}\n```" if code_snip else ""
                    )
                    before = len(rows)
                    _add(p, a, "promoted_tool")
                    if len(rows) > before:
                        cb_tools_added += 1
        finally:
            conn.close()

    if Path(lawrence_db).is_file():
        conn = sqlite3.connect(str(lawrence_db), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            if _table_exists(conn, "tensions") and _table_exists(conn, "test_verdicts"):
                sql_rows = conn.execute(
                    """
                    SELECT t.title, t.domain, t.question, tv.summary, tv.verdict
                    FROM tensions t
                    JOIN test_verdicts tv ON tv.tension_id = t.id
                    WHERE t.target_bot = 'codebot' AND t.status = 'RESOLVED'
                    ORDER BY tv.id DESC LIMIT 60
                    """
                ).fetchall()
                for tr in sql_rows:
                    p = f"Resolve CodeBot solver bottleneck in `{sanitize_training_text(tr['domain'], max_len=80)}`: {sanitize_training_text(tr['question'] or tr['title'], max_len=500)}"
                    a = f"Verified Resolution (`{tr['verdict']}`): {sanitize_training_text(tr['summary'], max_len=900)}"
                    before = len(rows)
                    _add(p, a, "lawrence_codebot_resolved")
                    if len(rows) > before:
                        resolved_specs_added += 1
        finally:
            conn.close()

    out_file = Path(train_dir) / "lawrence_codebot_sft.jsonl"
    _write_jsonl_atomic(out_file, rows)
    return {
        "promoted_tools_sft": cb_tools_added,
        "resolved_specs_sft": resolved_specs_added,
        "sft_rows": len(rows),
        "sft_file": str(out_file),
    }
