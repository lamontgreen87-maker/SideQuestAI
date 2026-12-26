"""Balanced Competition Math Benchmark Importer (MiniF2F + PutnamBench + Compfiles).

Extracts standalone Lean 4 competition problems from cached or downloaded archives of:
  - ``yangky11/miniF2F-lean4`` (AMC, AIME, MATHD, IMO)
  - ``trishullab/PutnamBench`` (pure-proof Putnam problems without incomplete ``_solution`` stubs)
  - ``dwrensha/compfiles`` (pure ``problem`` files with ``ProblemExtraction`` & ``snip`` spoilers stripped)

Batch-validates headers against the local Mathlib v4.36.0 workspace via
``verify_lean_proofs_grouped(..., allow_sorry=True)`` so only compiling Lean 4.36
statements enter ``stage8_queue`` and feed RAG ``proof_memory`` / SFT / DPO data.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Sequence

from math_whiz.lean_kernel import get_lean_status, verify_lean_proofs_grouped
from math_whiz.memory import ExperienceStore

DEFAULT_COMPETITIONS_CACHE = Path(__file__).resolve().parents[2] / "data" / "competitions_cache"
DEFAULT_COMPETITION_MIX_PACK = Path(__file__).resolve().parents[2] / "benchmarks" / "stage9_competition_mix.json"
DEFAULT_EXTENDED_MIX_PACK = Path(__file__).resolve().parents[2] / "benchmarks" / "stage9_extended_mix.json"

COMPETITION_REPOS: dict[str, str] = {
    "minif2f": "https://github.com/yangky11/miniF2F-lean4/archive/refs/heads/main.zip",
    "putnambench": "https://github.com/trishullab/PutnamBench/archive/refs/heads/main.zip",
    "compfiles": "https://github.com/dwrensha/compfiles/archive/refs/heads/main.zip",
    "proofnet": "https://github.com/rahul3613/ProofNet-lean4/archive/refs/heads/main.zip",
    "formal_conjectures": "https://github.com/google-deepmind/formal-conjectures/archive/refs/heads/main.zip",
}

_FORBIDDEN_COMP_RE = re.compile(r"\b(?:admit|axiom|opaque|Lean\.ofReduceBool)\b")


def _strip_docstrings_and_line_comments(text: str) -> str:
    """Remove block `/- ... -/` comments cleanly for statement summarization."""
    cleaned = re.sub(r"/-[-!]?.*?-/", " ", text, flags=re.DOTALL)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    return " ".join(lines)


def _split_top_level_assign(decl_tail: str) -> str:
    """Truncate a single theorem/problem body at its top-level `:=` and append `:= by sorry`."""
    in_line_comment = False
    block_depth = 0
    in_str = False
    paren_depth = 0
    i = 0
    n = len(decl_tail)
    while i < n:
        ch = decl_tail[i]
        nxt = decl_tail[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth += 1
            i += 2
            continue
        if block_depth > 0:
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            i += 1
            continue
        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in "([{":
            paren_depth += 1
        elif ch in ")]}":
            paren_depth = max(0, paren_depth - 1)
        elif ch == ":" and nxt == "=" and paren_depth == 0:
            return decl_tail[:i].rstrip() + " := by sorry"
        i += 1
    return decl_tail.rstrip() + " := by sorry"


def _normalize_standard_competition_file(raw: str, stem: str) -> tuple[str, str] | None:
    """Normalize a standard `miniF2F-lean4` or pure `PutnamBench` `.lean` file to `:= by sorry`."""
    if not raw or "_solution" in raw or _FORBIDDEN_COMP_RE.search(raw):
        return None
    if len(re.findall(r"\bsorry\b", raw)) != 1:
        return None
    matches = list(re.finditer(r"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+)?theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b", raw))
    if not matches:
        return None
    last_m = matches[-1]
    thm_name = last_m.group(1) or stem
    prefix = raw[: last_m.start()].rstrip()
    tail = _split_top_level_assign(raw[last_m.start() :])
    normalized = (prefix + "\n\n" + tail).strip() if prefix else tail
    if len(re.findall(r"\bsorry\b", normalized)) != 1:
        return None
    return thm_name, normalized


def _normalize_formal_conjecture_file(raw: str, stem: str) -> tuple[str, str] | None:
    """Normalize a `google-deepmind/formal-conjectures` `.lean` file to Mathlib `:= by sorry`."""
    if not raw or _FORBIDDEN_COMP_RE.search(raw):
        return None
    cleaned = re.sub(r"@\[category[^\]]*\]\s*", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"(?m)^\s*set_option\s+linter\.style\.[^\n]+\bin\s*\n", "", cleaned)
    out_lines: list[str] = []
    ns_names: list[str] = []
    saw_import = False
    for ln in cleaned.splitlines():
        s = ln.strip()
        if s in ("module", "@[expose] public section", "public section"):
            continue
        if s.startswith(("public import ", "import ")):
            imp_target = s.removeprefix("public ").strip()
            if "FormalConjectures" in imp_target:
                if not saw_import:
                    out_lines.append("import Mathlib")
                    saw_import = True
                continue
            out_lines.append(imp_target)
            saw_import = True
            continue
        m_ns = re.match(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$", ln)
        if m_ns and not ns_names:
            ns_names.append(m_ns.group(1))
            continue
        m_end = re.match(r"^\s*end\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$", ln)
        if m_end and ns_names and m_end.group(1) == ns_names[0]:
            continue
        out_lines.append(ln)
    body = "\n".join(out_lines)
    if not saw_import:
        body = "import Mathlib\n\n" + body
    m_thm = re.search(
        r"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+|noncomputable\s+)*theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b",
        body,
    )
    if m_thm is None:
        return None
    thm_name = m_thm.group(1) or stem
    prefix = body[: m_thm.start()].rstrip()
    next_thm = re.search(
        r"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+|noncomputable\s+|abbrev\s+|lemma\s+|def\s+|theorem\s+)",
        body[m_thm.end() :],
    )
    thm_chunk = body[m_thm.start() : m_thm.end() + next_thm.start()] if next_thm else body[m_thm.start() :]
    if "sorry" not in thm_chunk:
        return None
    tail = _split_top_level_assign(thm_chunk)
    normalized = (prefix + "\n\n" + tail).strip() if prefix else tail
    if len(re.findall(r"\bsorry\b", normalized)) != 1:
        return None
    return thm_name, normalized


def _normalize_proofnet_entry(entry: dict[str, Any]) -> tuple[str, str, str] | None:
    """Normalize a single ProofNet-lean4 JSONL theorem record to `:= by sorry`."""
    thm_name = str(entry.get("name") or "").strip()
    header = str(entry.get("header") or "import Mathlib").strip()
    formal_stmt = str(entry.get("formal_statement") or "").strip()
    if not thm_name or not formal_stmt or not re.search(r"\btheorem\b", formal_stmt):
        return None
    if _FORBIDDEN_COMP_RE.search(formal_stmt):
        return None
    tail = _split_top_level_assign(formal_stmt)
    if len(re.findall(r"\bsorry\b", tail)) != 1:
        return None
    normalized = f"{header}\n\n{tail}".strip()
    informal = str(entry.get("informal_stmt") or entry.get("source") or "").strip()
    return thm_name, normalized, informal


def _strip_problem_file_blocks(text: str) -> str:
    """Remove single- or multi-line `problem_file { ... }` metadata directives cleanly."""
    out: list[str] = []
    i = 0
    n = len(text)
    for m in re.finditer(r"(?m)^\s*problem_file\b", text):
        if m.start() < i:
            continue
        out.append(text[i : m.start()])
        j = m.end()
        while j < n and text[j] in " \t":
            j += 1
        if j < n and text[j] == "{":
            depth = 0
            while j < n:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
        while j < n and text[j] in " \t\r\n":
            if text[j] == "\n":
                j += 1
                break
            j += 1
        i = j
    out.append(text[i:])
    return "".join(out)


def _normalize_compfile(raw: str, stem: str) -> tuple[str, str] | None:
    """Extract a spoiler-free `theorem ... := by sorry` from a `dwrensha/compfiles` file."""
    if not raw or "determine " in raw or _FORBIDDEN_COMP_RE.search(raw):
        return None
    cleaned = re.sub(r"(?m)^\s*snip\s+begin\b.*?^\s*snip\s+end\b[^\n]*", "", raw, flags=re.DOTALL)
    if re.search(r"(?m)^\s*snip\s+begin\b", cleaned):
        return None
    cleaned = _strip_problem_file_blocks(cleaned)

    out_lines: list[str] = []
    ns_names: list[str] = []
    for ln in cleaned.splitlines():
        s = ln.strip()
        if (
            s == "module"
            or s.startswith("problem_file")
            or s == "@[expose] public section"
            or s == "public section"
            or "ProblemExtraction" in s
        ):
            continue
        if s.startswith("public import "):
            ln = "import " + s[len("public import ") :]
        m_ns = re.match(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$", ln)
        if m_ns and not ns_names:
            ns_names.append(m_ns.group(1))
            continue
        m_end = re.match(r"^\s*end\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$", ln)
        if m_end and ns_names and m_end.group(1) == ns_names[0]:
            continue
        out_lines.append(ln)
    body = "\n".join(out_lines)
    m_prob = re.search(r"(?m)^(?:\s*noncomputable\s+)?problem\s+([A-Za-z_][A-Za-z0-9_.']*)\b", body)
    if m_prob is None:
        return None
    thm_name = m_prob.group(1) or stem
    prefix = body[: m_prob.start()].rstrip()
    prob_decl = re.sub(r"^(\s*(?:noncomputable\s+)?)problem\b", r"\1theorem", body[m_prob.start() :], count=1)
    tail = _split_top_level_assign(prob_decl)
    normalized = (prefix + "\n\n" + tail).strip() if prefix else tail
    if len(re.findall(r"\bsorry\b", normalized)) != 1:
        return None
    return thm_name, normalized


def _normalize_formal_conjecture_file(raw: str, stem: str) -> tuple[str, str] | None:
    """Normalize a `google-deepmind/formal-conjectures` `.lean` file to Mathlib `:= by sorry`."""
    if not raw or _FORBIDDEN_COMP_RE.search(raw):
        return None
    cleaned = re.sub(r"@\[category[^\]]*\]\s*", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"(?m)^\s*set_option\s+linter\.style\.[^\n]+\bin\s*\n", "", cleaned)
    out_lines: list[str] = []
    ns_names: list[str] = []
    saw_import = False
    for ln in cleaned.splitlines():
        s = ln.strip()
        if s in ("module", "@[expose] public section", "public section"):
            continue
        if s.startswith(("public import ", "import ")):
            imp_target = s.removeprefix("public ").strip()
            if "FormalConjectures" in imp_target:
                if not saw_import:
                    out_lines.append("import Mathlib")
                    saw_import = True
                continue
            out_lines.append(imp_target)
            saw_import = True
            continue
        m_ns = re.match(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$", ln)
        if m_ns and not ns_names:
            ns_names.append(m_ns.group(1))
            continue
        m_end = re.match(r"^\s*end\s+([A-Za-z_][A-Za-z0-9_.']*)\s*$", ln)
        if m_end and ns_names and m_end.group(1) == ns_names[0]:
            continue
        out_lines.append(ln)
    body = "\n".join(out_lines)
    if not saw_import:
        body = "import Mathlib\n\n" + body
    m_thm = re.search(
        r"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+|noncomputable\s+)*theorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b",
        body,
    )
    if m_thm is None:
        return None
    thm_name = m_thm.group(1) or stem
    prefix = body[: m_thm.start()].rstrip()
    next_thm = re.search(
        r"(?m)^(?:@\[[^\]]+\]\s*)*(?:private\s+|noncomputable\s+|abbrev\s+|lemma\s+|def\s+|theorem\s+)",
        body[m_thm.end() :],
    )
    thm_chunk = body[m_thm.start() : m_thm.end() + next_thm.start()] if next_thm else body[m_thm.start() :]
    if "sorry" not in thm_chunk:
        return None
    tail = _split_top_level_assign(thm_chunk)
    normalized = (prefix + "\n\n" + tail).strip() if prefix else tail
    if len(re.findall(r"\bsorry\b", normalized)) != 1:
        return None
    return thm_name, normalized


def _normalize_proofnet_entry(entry: dict[str, Any]) -> tuple[str, str, str] | None:
    """Normalize a single ProofNet-lean4 JSONL theorem record to `:= by sorry`."""
    thm_name = str(entry.get("name") or "").strip()
    header = str(entry.get("header") or "import Mathlib").strip()
    formal_stmt = str(entry.get("formal_statement") or "").strip()
    if not thm_name or not formal_stmt or not re.search(r"\btheorem\b", formal_stmt):
        return None
    if _FORBIDDEN_COMP_RE.search(formal_stmt):
        return None
    tail = _split_top_level_assign(formal_stmt)
    if len(re.findall(r"\bsorry\b", tail)) != 1:
        return None
    normalized = f"{header}\n\n{tail}".strip()
    informal = str(entry.get("informal_stmt") or entry.get("source") or "").strip()
    return thm_name, normalized, informal


def _infer_competition_metadata(repo: str, fname: str, lean_src: str) -> dict[str, Any]:
    """Infer difficulty (3-5), curriculum track, domain, and readable title."""
    stem = Path(fname).stem
    raw_low = re.sub(r"^(?:valid|test)_", "", stem.lower())
    if repo == "putnambench" or raw_low.startswith("putnam"):
        diff = 5
    elif raw_low.startswith(("imo_", "imo", "usamo", "usajmo")):
        diff = 5
    elif raw_low.startswith(("mathd_", "amc8", "amc10", "amc12")):
        diff = 3
    elif raw_low.startswith(("aime", "induction_")):
        diff = 4
    elif repo == "compfiles":
        diff = 5 if any(k in raw_low for k in ("imo", "usa", "putnam", "bulgaria")) else 4
    elif repo == "formal_conjectures":
        diff = 5
    elif repo == "proofnet":
        diff = 4
    else:
        diff = 4

    geom_kws = ("Euclidean", "∠", "Collinear", "convexHull", "Sphere", "Triangle", "midpoint", "perpBisector", "Sbtw", "IsDiameter")
    if any(tok in lean_src for tok in geom_kws):
        track = "euclidean_geometry" if diff <= 4 else "open_conjecture_queue"
        domain = "euclidean_geometry"
    elif any(tok in lean_src for tok in ("Nat.Prime", "Nat.gcd", "Nat.Coprime", "ZMod", " % ", " ∣ ", "∣", "Nat.digits", "Nat.ofDigits")):
        track = "number_theory" if diff <= 4 else "open_conjecture_queue"
        domain = "bsd" if "ZMod" in lean_src or " % " in lean_src else "number_theory"
    elif any(tok in lean_src for tok in ("Filter.Tendsto", "Real.sin", "Real.cos", "Real.exp", "Real.log", "HasDerivAt", "Continuous", "Measure", "convexHull")):
        track = "analytic_calculus" if diff <= 4 else "open_conjecture_queue"
        domain = "riemann_hypothesis" if any(t in lean_src for t in ("Real.sin", "Real.cos", "Real.log")) else "analytic_limits"
    elif any(tok in lean_src for tok in ("Finset", "Fintype", "SimpleGraph")):
        track = "open_conjecture_queue" if diff >= 5 else "number_theory"
        domain = "combinatorics"
    else:
        track = "putnam_algebra" if diff <= 4 else "open_conjecture_queue"
        domain = "algebra_ineq"

    tag_prefix = {
        "minif2f": "MiniF2F",
        "putnambench": "PutnamBench",
        "compfiles": "Compfiles",
        "proofnet": "ProofNet",
        "formal_conjectures": "FormalConjectures",
    }.get(repo, repo)
    title = f"{tag_prefix} {stem}"
    return {"difficulty": diff, "track": track, "domain": domain, "title": title}


def ensure_competition_archives(
    cache_dir: str | Path = DEFAULT_COMPETITIONS_CACHE,
    *,
    force_download: bool = False,
    repos: Sequence[str] | None = None,
) -> Path:
    """Download and extract competition Lean 4 archives into ``cache_dir`` when missing."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    selected = tuple(repos) if repos is not None else ("minif2f", "putnambench", "compfiles")
    for key in selected:
        url = COMPETITION_REPOS.get(key)
        if not url:
            continue
        extract_dir = root / key
        if not force_download and extract_dir.is_dir() and any(extract_dir.iterdir()):
            continue
        zip_path = root / f"{key}.zip"
        if force_download or not zip_path.is_file():
            req = urllib.request.Request(url, headers={"User-Agent": "math-whiz/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                zip_path.write_bytes(resp.read())
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return root


def _split_imports_from_source(src: str) -> tuple[list[str], str]:
    imports: list[str] = []
    body: list[str] = []
    for ln in src.splitlines():
        st = ln.strip()
        if st.startswith("import "):
            if st not in imports:
                imports.append(st)
        else:
            body.append(ln)
    if not imports:
        imports.append("import Mathlib.Tactic")
    return imports, "\n".join(body).strip()


def extract_competition_candidates(
    cache_dir: str | Path = DEFAULT_COMPETITIONS_CACHE,
    *,
    repos: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse local cached MiniF2F, PutnamBench, Compfiles, ProofNet, and FormalConjectures dirs."""
    root = Path(cache_dir)
    selected = set(repos) if repos is not None else set(COMPETITION_REPOS.keys())
    candidates: list[dict[str, Any]] = []

    def _find_subdir(repo_key: str, parts: Sequence[str]) -> Path | None:
        base = root / repo_key
        if not base.is_dir():
            return None
        direct = base.joinpath(*parts)
        if direct.is_dir():
            return direct
        for child in base.iterdir():
            if child.is_dir():
                cand = child.joinpath(*parts)
                if cand.is_dir():
                    return cand
        return None

    def _find_file(repo_key: str, filename: str) -> Path | None:
        base = root / repo_key
        if not base.is_dir():
            return None
        direct = base / filename
        if direct.is_file():
            return direct
        for child in base.iterdir():
            if child.is_dir():
                cand = child / filename
                if cand.is_file():
                    return cand
        return None

    m_dir = _find_subdir("minif2f", ("MiniF2F",)) if "minif2f" in selected else None
    if m_dir is not None:
        for sub in ("Valid", "Test"):
            sd = m_dir / sub
            if not sd.is_dir():
                continue
            for fp in sorted(sd.glob("*.lean")):
                parsed = _normalize_standard_competition_file(fp.read_text(encoding="utf-8", errors="ignore"), fp.stem)
                if parsed is None:
                    continue
                thm_name, lean_src = parsed
                meta = _infer_competition_metadata("minif2f", f"{sub}_{fp.name}", lean_src)
                meta["title"] = f"MiniF2F ({sub}) {fp.stem}"
                candidates.append({"repo": "minif2f", "split": sub.lower(), "thm_name": thm_name, "lean_target": lean_src, **meta})

    p_dir = _find_subdir("putnambench", ("lean4", "src")) if "putnambench" in selected else None
    if p_dir is not None:
        for fp in sorted(p_dir.glob("*.lean")):
            parsed = _normalize_standard_competition_file(fp.read_text(encoding="utf-8", errors="ignore"), fp.stem)
            if parsed is None:
                continue
            thm_name, lean_src = parsed
            meta = _infer_competition_metadata("putnambench", fp.name, lean_src)
            candidates.append({"repo": "putnambench", "split": "putnam", "thm_name": thm_name, "lean_target": lean_src, **meta})

    c_dir = _find_subdir("compfiles", ("Compfiles",)) if "compfiles" in selected else None
    if c_dir is not None:
        for fp in sorted(c_dir.glob("*.lean")):
            parsed = _normalize_compfile(fp.read_text(encoding="utf-8", errors="ignore"), fp.stem)
            if parsed is None:
                continue
            thm_name, lean_src = parsed
            meta = _infer_competition_metadata("compfiles", fp.name, lean_src)
            candidates.append({"repo": "compfiles", "split": "olympiad", "thm_name": thm_name, "lean_target": lean_src, **meta})

    if "proofnet" in selected:
        pn_jsonl = _find_file("proofnet", "proofnet_lean4.jsonl")
        if pn_jsonl is not None:
            for ln in pn_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    entry = json.loads(ln)
                except Exception:
                    continue
                parsed_pn = _normalize_proofnet_entry(entry)
                if parsed_pn is None:
                    continue
                thm_name, lean_src, informal = parsed_pn
                meta = _infer_competition_metadata("proofnet", f"{thm_name}.lean", lean_src)
                if informal:
                    meta["statement"] = informal[:240]
                candidates.append({"repo": "proofnet", "split": "undergrad_grad", "thm_name": thm_name, "lean_target": lean_src, **meta})

    fc_dir = _find_subdir("formal_conjectures", ("FormalConjectures",)) if "formal_conjectures" in selected else None
    if fc_dir is not None:
        for fp in sorted(fc_dir.rglob("*.lean")):
            parsed_fc = _normalize_formal_conjecture_file(fp.read_text(encoding="utf-8", errors="ignore"), fp.stem)
            if parsed_fc is None:
                continue
            thm_name, lean_src = parsed_fc
            meta = _infer_competition_metadata("formal_conjectures", f"{fp.parent.name}_{fp.name}", lean_src)
            candidates.append({"repo": "formal_conjectures", "split": fp.parent.name.lower(), "thm_name": thm_name, "lean_target": lean_src, **meta})

    return candidates


def _interleave_balanced_mix(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order D3 -> D4 -> D5 smoothly while interleaving competition & research repos."""
    by_diff_repo: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for it in items:
        key = (int(it.get("difficulty", 4)), str(it.get("repo", "minif2f")))
        by_diff_repo.setdefault(key, []).append(it)

    ordered: list[dict[str, Any]] = []
    repo_order = ("minif2f", "proofnet", "compfiles", "putnambench", "formal_conjectures")
    for diff in (3, 4, 5):
        buckets = [by_diff_repo.get((diff, rp), []) for rp in repo_order]
        idx = 0
        while any(idx < len(b) for b in buckets):
            for b in buckets:
                if idx < len(b):
                    ordered.append(b[idx])
            idx += 1
    return ordered


def build_verified_competition_mix(
    *,
    cache_dir: str | Path = DEFAULT_COMPETITIONS_CACHE,
    output_path: str | Path = DEFAULT_COMPETITION_MIX_PACK,
    fetch_missing: bool = True,
    validate_lean: bool = True,
    chunk_size: int = 36,
    timeout_s: float = 90.0,
    repos: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Extract, typecheck against local Lean 4.36 Mathlib, and write ``stage9_competition_mix.json``."""
    t0 = time.perf_counter()
    if fetch_missing:
        ensure_competition_archives(cache_dir, repos=repos)
    raw_cands = extract_competition_candidates(cache_dir, repos=repos)
    if not raw_cands:
        return {"built": False, "extracted": 0, "verified": 0, "output_path": str(output_path)}

    kept: list[dict[str, Any]] = []
    rejected_count = 0
    if validate_lean and get_lean_status().get("mathlib_available"):
        by_imp: dict[tuple[str, ...], list[tuple[int, dict[str, Any], str]]] = {}
        for idx, cand in enumerate(raw_cands):
            imps, body = _split_imports_from_source(cand["lean_target"])
            # Unify diverse Mathlib.* submodule headers to `import Mathlib` so Lean LSP reuses one warm snapshot
            norm_imps = ("import Mathlib.Tactic",) if imps == ["import Mathlib.Tactic"] else ("import Mathlib",)
            cand["lean_target"] = "\n".join(norm_imps) + "\n\n" + body
            by_imp.setdefault(norm_imps, []).append((idx, cand, body))

        eff_chunk = max(4, min(16, int(chunk_size)))
        for imps_key, grp in by_imp.items():
            for start in range(0, len(grp), eff_chunk):
                chunk = grp[start : start + eff_chunk]
                entries = [(str(idx), list(imps_key), body) for idx, _, body in chunk]
                vres_map = verify_lean_proofs_grouped(entries, timeout_s=timeout_s, allow_sorry=True)
                for idx, cand, _body in chunk:
                    vr = vres_map.get(str(idx))
                    if vr is not None and vr.ok:
                        kept.append(cand)
                    else:
                        rejected_count += 1
    else:
        kept = list(raw_cands)

    ordered = _interleave_balanced_mix(kept)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    by_repo: dict[str, int] = {}
    for item in ordered:
        rp = str(item["repo"])
        by_repo[rp] = by_repo.get(rp, 0) + 1
        if not item.get("statement"):
            item["statement"] = _strip_docstrings_and_line_comments(item["lean_target"])[:240]

    payload = {
        "generated_at": time.time(),
        "lean_toolchain": get_lean_status().get("version"),
        "extracted_count": len(raw_cands),
        "verified_count": len(ordered),
        "rejected_incompatible_count": rejected_count,
        "by_repo": by_repo,
        "items": ordered,
    }
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "built": True,
        "extracted": len(raw_cands),
        "verified": len(ordered),
        "rejected_incompatible": rejected_count,
        "by_repo": by_repo,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "output_path": str(out_p),
    }


def load_competition_mix(
    store: ExperienceStore,
    *,
    mix_path: str | Path | None = None,
    retry_deferred: bool = True,
    limit: int | None = None,
    include_extended: bool = True,
) -> dict[str, Any]:
    """Load pre-verified MiniF2F + PutnamBench + Compfiles (+ optional extended ProofNet/FormalConjectures)."""
    target_path = Path(mix_path) if mix_path is not None else DEFAULT_COMPETITION_MIX_PACK
    if not target_path.is_file():
        return {
            "loaded": False,
            "error": f"Competition mix pack not found at {target_path}",
            "parsed_count": 0,
            "newly_inserted": 0,
            "queue_stats": store.get_stage8_queue_stats(),
        }

    data = json.loads(target_path.read_text(encoding="utf-8"))
    items = list(data.get("items") or [])
    by_repo_avail = dict(data.get("by_repo") or {})
    if mix_path is None and include_extended and limit is None and DEFAULT_EXTENDED_MIX_PACK.is_file():
        ext_data = json.loads(DEFAULT_EXTENDED_MIX_PACK.read_text(encoding="utf-8"))
        items.extend(list(ext_data.get("items") or []))
        for k_rp, v_cnt in (ext_data.get("by_repo") or {}).items():
            by_repo_avail[k_rp] = by_repo_avail.get(k_rp, 0) + int(v_cnt or 0)
    if limit is not None and limit > 0:
        items = items[: int(limit)]

    existing_rows = store.fetch_stage8_queue(status="ALL", limit=12000)
    existing_sigs = {r["signature"] for r in existing_rows}
    queued_ids: list[int] = []
    by_repo_inserted: dict[str, int] = {}

    for item in items:
        repo = str(item.get("repo") or "minif2f")
        thm_name = str(item.get("thm_name") or "comp")
        lean_target = str(item.get("lean_target") or "").strip()
        if not lean_target:
            continue
        sig = f"COMP9::{repo}::{thm_name}::{hashlib.md5(lean_target.encode('utf-8')).hexdigest()[:10]}"
        row_id = store.enqueue_stage8_target(
            signature=sig,
            title=str(item.get("title") or thm_name)[:80],
            track=str(item.get("track") or "open_conjecture_queue"),
            domain=str(item.get("domain") or "open_research"),
            difficulty=int(item.get("difficulty") or 4),
            statement=str(item.get("statement") or lean_target)[:240],
            lean_target=lean_target,
            is_external_open=True,
            source=f"comp9:{repo}",
        )
        if sig not in existing_sigs:
            queued_ids.append(row_id)
            existing_sigs.add(sig)
            by_repo_inserted[repo] = by_repo_inserted.get(repo, 0) + 1

    requeued = store.requeue_deferred_stage8_targets(only_external=True) if retry_deferred else 0
    return {
        "loaded": True,
        "pack_path": str(target_path),
        "parsed_count": len(items),
        "newly_inserted": len(queued_ids),
        "requeued_deferred": requeued,
        "by_repo_available": by_repo_avail,
        "by_repo_inserted": by_repo_inserted,
        "queue_stats": store.get_stage8_queue_stats(),
    }
