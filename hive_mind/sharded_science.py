"""Dynamic Sectionizer + Sharded MapReduce Scientific Engine.

Architecture (`Hypothesis -> Dedicated Sectionizer [2..6 Sections] -> Stage-1 Calibration -> Parallel Shards + Auto-Subdivide -> Recombine`):
1. `Sci-Hypothesis` states ONLY the 1-sentence falsifiable hypothesis + governing equation.
2. `Sci-Sectionizer` (dedicated planner call) sizes the problem (`N = 2..6` sections) using the
   1-Operation / <=20-Line Rule so no single worker call gets overloaded.
3. `Section 1` runs first to compute calibrated scales / clean cohort stats in Python and passes
   its exact ground-truth floats forward to Parallel Sections `2..N`.
4. Parallel Sections `2..N` execute concurrently with code+traceback micro-retries AND automatic
   2-way subdivision (`_auto_subdivide_section`) whenever a failed draft exceeds 28 lines of code.
5. Verified section scripts merge into isolated `run_section_k()` functions and `Sci-Recombiner`
   synthesizes the measured stdout into the final scientific conclusion.
"""
from __future__ import annotations

import ast
import asyncio
import contextvars
import json
import math
import os
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from mathwhiz_foundation import (
        audit_governing_math,
        build_math_foundation_prompt_note,
        verify_derivation_with_mathwhiz,
    )
except Exception:
    audit_governing_math = None  # type: ignore[assignment]
    build_math_foundation_prompt_note = None  # type: ignore[assignment]
    verify_derivation_with_mathwhiz = None  # type: ignore[assignment]

try:
    from codebot import CodeBotEngine
    from codebot_tools import build_codebot_tools_note
    from self_improve import ImprovementManager, build_lessons_prompt_note, record_science_lesson
except Exception:
    CodeBotEngine = None  # type: ignore[assignment]
    build_codebot_tools_note = None  # type: ignore[assignment]
    ImprovementManager = None  # type: ignore[assignment]
    build_lessons_prompt_note = None  # type: ignore[assignment]
    record_science_lesson = None  # type: ignore[assignment]


try:
    from lawrence_lab import (
        _CATALOG_ENV_TOKENS,
        _SYNTHETIC_RNG_CALLS,
    )
except Exception:
    _CATALOG_ENV_TOKENS = ("GWTC_CATALOG_PATH", "OPEN_CATALOGS_MANIFEST", "GWOSC_STRAIN_MANIFEST")
    _SYNTHETIC_RNG_CALLS = {
        "normal", "standard_normal", "rand", "random", "randn", "gauss", "uniform", "beta",
        "gamma", "exponential", "poisson", "binomial", "randint", "randrange",
        "lognormal", "chisquare", "multivariate_normal", "triangular", "weibull", "vonmises",
    }

_IGNORED_NON_MATH_CALLS = frozenset({
    "print", "open", "len", "str", "repr", "type", "isinstance", "bool",
    "list", "dict", "set", "tuple", "range", "enumerate", "zip",
    "load", "loads", "dump", "dumps", "read", "read_text", "read_bytes",
    "get", "items", "keys", "values", "split", "strip", "lstrip", "rstrip",
    "replace", "join", "format", "append", "extend", "setdefault", "update",
})

_FILE_LOAD_CALLS = frozenset({
    "open", "load", "loads", "read_text", "read_bytes", "File",
    "load_catalog", "load_gwosc_strain", "load_gwtc_events",
})


def _has_ast_math_computation(code: str) -> bool:
    """Return True only if AST performs arithmetic/array math (not bare imports or literal prints)."""
    try:
        tree = ast.parse(textwrap.dedent(code or ""))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                    continue
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                    continue
            return True
        if isinstance(node, ast.AugAssign):
            return True
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if fn and fn not in _IGNORED_NON_MATH_CALLS:
                return True
    return False


def _expr_references_names_or_tokens(expr: ast.AST, names: set[str], tokens: Tuple[str, ...]) -> Tuple[bool, bool]:
    """Return (has_env_token, has_file_load_call) for an AST expression tree."""
    has_tok = False
    has_load = False
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in tokens:
            has_tok = True
        elif isinstance(sub, ast.Name) and sub.id in names:
            has_tok = True
        elif isinstance(sub, ast.Call):
            fn = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
            if fn in _FILE_LOAD_CALLS:
                has_load = True
    return has_tok, has_load


def _target_var_names(target: ast.AST) -> List[str]:
    out: List[str] = []
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            out.append(sub.id)
    return out


def _pos_key(node: ast.AST) -> Tuple[int, int]:
    return (int(getattr(node, "lineno", 0)), int(getattr(node, "col_offset", 0)))


def _scan_scope_unused_catalog_vars(scope_node: ast.AST) -> List[str]:
    """Find catalog-loaded variables assigned in a scope that are never subsequently read."""
    tainted: set[str] = set()
    handle_vars: set[str] = set()
    loaded_defs: List[Tuple[str, Tuple[int, int]]] = []
    store_positions: Dict[str, List[Tuple[int, int]]] = {}
    load_positions: Dict[str, List[Tuple[int, int]]] = {}

    def _visit_stmt_list(stmts: List[ast.stmt]) -> None:
        for st in sorted(stmts, key=_pos_key):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, (ast.Assign, ast.AnnAssign)) and getattr(st, "value", None) is not None:
                val = st.value
                assert val is not None
                all_tainted = tainted | handle_vars
                has_tok, has_load = _expr_references_names_or_tokens(val, all_tainted, _CATALOG_ENV_TOKENS)
                from_handle = any(isinstance(sub, ast.Name) and sub.id in handle_vars for sub in ast.walk(val))
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                pos = (int(getattr(st, "end_lineno", getattr(st, "lineno", 0))), int(getattr(st, "end_col_offset", getattr(st, "col_offset", 0))))
                for tgt in targets:
                    for vname in _target_var_names(tgt):
                        store_positions.setdefault(vname, []).append(_pos_key(st))
                        if has_tok:
                            tainted.add(vname)
                            if has_load or from_handle:
                                loaded_defs.append((vname, pos))
            elif isinstance(st, ast.With):
                for item in st.items:
                    has_tok, has_load = _expr_references_names_or_tokens(item.context_expr, tainted | handle_vars, _CATALOG_ENV_TOKENS)
                    if has_tok and has_load and item.optional_vars is not None:
                        for vname in _target_var_names(item.optional_vars):
                            handle_vars.add(vname)
                            tainted.add(vname)
                _visit_stmt_list(st.body)
            elif isinstance(st, ast.For):
                _visit_stmt_list(st.body)
                _visit_stmt_list(st.orelse)
            elif isinstance(st, ast.While):
                _visit_stmt_list(st.body)
                _visit_stmt_list(st.orelse)
            elif isinstance(st, ast.If):
                _visit_stmt_list(st.body)
                _visit_stmt_list(st.orelse)
            elif isinstance(st, ast.Try):
                _visit_stmt_list(st.body)
                for h in st.handlers:
                    _visit_stmt_list(h.body)
                _visit_stmt_list(st.orelse)
                _visit_stmt_list(st.finalbody)

    body_stmts = getattr(scope_node, "body", [])
    _visit_stmt_list(list(body_stmts))

    def _collect_loads(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                load_positions.setdefault(child.id, []).append(_pos_key(child))
            _collect_loads(child)

    _collect_loads(scope_node)
    unused: List[str] = []
    for vname, def_end in loaded_defs:
        redefs = [p for p in store_positions.get(vname, []) if p > def_end]
        next_redef = min(redefs) if redefs else (10**9, 10**9)
        reads = [p for p in load_positions.get(vname, []) if def_end < p <= next_redef]
        if not reads and vname not in unused:
            unused.append(vname)
    return unused


def _collect_catalog_ast_facts(code: str) -> Dict[str, Any]:
    """Inspect Python AST for real catalog imports, file opens, string keys, unused loads, and synthetic RNG."""
    try:
        tree = ast.parse(textwrap.dedent(code or ""))
    except SyntaxError as exc:
        return {"syntax_error": f"{exc.msg} (line {exc.lineno})"}

    imports: set[str] = set()
    str_consts: set[str] = set()
    call_names: set[str] = set()
    synth_calls: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    imports.add(alias.name.split(".")[0])
                    imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
            imports.add(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_consts.add(node.value)
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if fn:
                call_names.add(fn)
                if fn in _SYNTHETIC_RNG_CALLS or fn == "rvs":
                    synth_calls.append(fn)

    unused_vars = list(_scan_scope_unused_catalog_vars(tree))
    for sub in ast.walk(tree):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for uv in _scan_scope_unused_catalog_vars(sub):
                if uv not in unused_vars:
                    unused_vars.append(uv)

    uses_helper_loader = any(
        fn in call_names for fn in ("load_catalog", "load_gwosc_strain", "load_gwtc_events")
    )
    return {
        "syntax_error": "",
        "imports": imports,
        "str_consts": str_consts,
        "call_names": call_names,
        "synth_calls": sorted(set(synth_calls)),
        "uses_catalog_env": uses_helper_loader or any(tok in str_consts for tok in _CATALOG_ENV_TOKENS),
        "opens_catalog_file": any(rn in call_names for rn in _FILE_LOAD_CALLS),
        "unused_loaded_vars": unused_vars,
    }


def _coerce_plan_field(val: Any, default: str) -> str:
    """Convert string or nested dict descriptions into a clean 1-2 sentence instruction."""
    if isinstance(val, dict):
        parts = [
            str(val.get(k) or "").strip()
            for k in ("task", "description", "title", "hypothesis", "baseline")
            if val.get(k)
        ]
        if parts:
            return " — ".join(parts)[:360]
        kv = [f"{k}={v}" for k, v in val.items() if k != "experiment_code" and not isinstance(v, (dict, list))]
        return (", ".join(kv)[:360]) if kv else default
    txt = str(val or "").strip()
    return txt[:360] if txt else default


def _is_sweep_task(task_text: str) -> bool:
    tl = (task_text or "").lower()
    return any(k in tl for k in ("sweep", "linspace", "logspace", "vary ", "varying", "across ", "grid", "slope", "strata", "bins"))


def parse_hypothesis_brief(raw_text: str, strip_think_fn: Any, fallback_mission: str) -> Dict[str, str]:
    """Parse Call 1 (`Sci-Hypothesis`) plain-text output."""
    clean = strip_think_fn(raw_text or "").strip()

    def _grab(pat: str, default: str) -> str:
        m = re.search(pat, clean, flags=re.IGNORECASE | re.DOTALL)
        if not m:
            return default
        val = re.sub(r"\s+", " ", m.group(1)).strip(" *`-\t\n")
        return val[:380] if val else default

    hyp = _grab(
        r"(?:HYPOTHESIS|OVERALL[_\s-]*HYPOTHESIS|3\.\s*CONCLUDE[^\n:]*)\**\s*:\s*(.+?)(?=\n\s*[\*\-\d]*\s*(?:GOVERNING|EQUATION|FORMULA|UNITS)|\Z)",
        fallback_mission[:240],
    )
    gov = _grab(
        r"(?:GOVERNING[_\s-]*(?:EQUATION|RELATION|FORMULA)|EQUATION)\**\s*:\s*(.+?)(?:\Z)",
        "Use exact SI units and self-consistent physical variables.",
    )
    return {"overall_hypothesis": hyp, "governing_equation": gov}


def parse_sectionizer_plan(
    raw_text: str,
    strip_think_fn: Any,
    extract_json_fn: Any,
    overall_hypothesis: str,
    governing_equation: str,
    fallback_mission: str,
) -> Dict[str, Any]:
    """Parse Call 2 (`Sci-Sectionizer`) into `2..6` atomic computational sections."""
    clean = strip_think_fn(raw_text or "")
    sanitized = re.sub(
        r"(:\s*)(-?\d+(?:\.\d+)?)\s*\*\s*(-?\d+(?:\.\d+)?)(\s*[,}])",
        lambda m: f"{m.group(1)}{float(m.group(2)) * float(m.group(3)):.6g}{m.group(4)}",
        clean,
    )
    obj = extract_json_fn(sanitized)
    sections: List[Dict[str, Any]] = []
    shared_constants = governing_equation

    if isinstance(obj, dict):
        shared_constants = _coerce_plan_field(
            obj.get("shared_constants") or obj.get("shared_parameters") or obj.get("constants"),
            governing_equation,
        )
        raw_secs = obj.get("sections")
        if isinstance(raw_secs, list):
            for idx, item in enumerate(raw_secs[:6]):
                t_str = _coerce_plan_field(item, "")
                if t_str:
                    sections.append({"idx": idx, "task": t_str, "is_sweep": _is_sweep_task(t_str)})
        else:
            for k_num in range(1, 7):
                val = obj.get(f"section_{k_num}") or obj.get(f"shard_{k_num}")
                if val:
                    t_str = _coerce_plan_field(val, "")
                    if t_str:
                        sections.append({"idx": len(sections), "task": t_str, "is_sweep": _is_sweep_task(t_str)})

    if len(sections) < 2:
        sections = []
        m_const = re.search(
            r"(?:SHARED[_\s-]*(?:CONSTANTS|PARAMETERS)|CONSTANTS|UNITS)\**\s*:\s*(.+?)(?=\n\s*[\*\-\d]*\s*(?:SECTION|SHARD)[_\s-]*1|\Z)",
            clean,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m_const:
            c_txt = re.sub(r"\s+", " ", m_const.group(1)).strip(" *`-\t\n")
            if c_txt:
                shared_constants = c_txt[:380]

        matches = list(
            re.finditer(
                r"(?:SECTION|SHARD)[_\s-]*(\d+)\s*(?:\[[^\]]*\])?\**\s*:\s*(.+?)(?=\n\s*[\*\-\d]*\s*(?:SECTION|SHARD)[_\s-]*\d+|\Z)",
                clean,
                flags=re.IGNORECASE | re.DOTALL,
            )
        )
        for m in matches[:6]:
            t_str = re.sub(r"\s+", " ", m.group(2)).strip(" *`-\t\n")[:360]
            if len(t_str) >= 8:
                sections.append({"idx": len(sections), "task": t_str, "is_sweep": _is_sweep_task(t_str)})

    # Deterministic 3-section fallback if model formatted unexpectedly
    if len(sections) < 2:
        sections = [
            {
                "idx": 0,
                "task": f"Calibrate constants/units and compute the primary physical quantity or primary cohort statistic for: {fallback_mission[:130]}.",
                "is_sweep": False,
            },
            {
                "idx": 1,
                "task": f"Compute the independent classical/null baseline or control cohort in identical units for: {fallback_mission[:130]}.",
                "is_sweep": False,
            },
            {
                "idx": 2,
                "task": f"Sweep one governing parameter across >=8 points (`np.linspace` or strata) and measure the scaling slope/correlation for: {fallback_mission[:130]}.",
                "is_sweep": True,
            },
        ]

    # Clamp to [2, 6] sections and re-index cleanly
    sections = sections[:6]
    for idx, sec in enumerate(sections):
        sec["idx"] = idx
        role_hint = "Calibrate / Primary" if idx == 0 else ("Parameter Sweep" if sec["is_sweep"] else f"Parallel Check {idx + 1}")
        sec["label"] = f"Section-{idx + 1} ({role_hint})"
        sec["metric_tag"] = f"SEC{idx + 1}_OUT"

    return {
        "overall_hypothesis": overall_hypothesis,
        "shared_parameters": shared_constants,
        "sections": sections,
    }


def detect_empirical_integrity_issue(code: str, out: str, obs_probe: str = "") -> Optional[str]:
    """Reject degenerate/stub outputs, unused catalog loads, and synthetic RNG fabrication."""
    c_low = (code or "").lower()
    out_clean = (out or "").strip()

    # 1. Catch degenerate all-zero section outputs such as `SEC4_OUT=0 | aux=0` or early-exit fallback prints
    sec_lines = [ln for ln in out_clean.splitlines() if re.search(r"\b(?:SEC|SHARD|SUB|S)\d+_?(?:OUT)?\s*=", ln, flags=re.I)]
    target_txt = "\n".join(sec_lines) if sec_lines else out_clean
    stripped = re.sub(r"\b(?:SEC|SHARD|SUB|S)\d+_?(?:OUT)?", " ", target_txt, flags=re.I)
    nums = [
        float(x)
        for x in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", stripped)
        if abs(float(x)) < 1e300
    ]
    if sec_lines and (not nums or all(abs(v) <= 1e-300 for v in nums)):
        return "degenerate_all_zero_output: SEC_OUT returned 0 without a real computation"
    if nums and all(abs(v) <= 1e-300 for v in nums):
        return "degenerate_all_zero_output: stdout contains only zeros"

    # 1b. Reject placeholder / unfinished stub messages (even if stdout also printed a status number)
    if re.search(
        r"further implementation needed|implementation needed|not yet implemented|not implemented|to be implemented|work in progress|skeleton script|script loaded",
        out_clean,
        flags=re.I,
    ):
        return "placeholder_stub_output: replace stub/placeholder print with real computed measurements"

    facts = _collect_catalog_ast_facts(code)
    if facts.get("syntax_error"):
        return f"syntax_error: {facts['syntax_error']}"

    # 1c. Reject scripts that open/load a catalog variable and ignore it to hardcode numbers
    if facts["unused_loaded_vars"]:
        return (
            f"unused_catalog_load: catalog variable(s) {', '.join(facts['unused_loaded_vars'])} "
            "loaded from disk were never read — compute all statistics from the loaded rows"
        )

    # 2. Catch synthetic Gaussian/uniform mock data whenever running an empirical mission OR referencing a catalog
    if obs_probe or facts["uses_catalog_env"]:
        pl = (obs_probe or "").lower()
        if facts["synth_calls"]:
            bad = ", ".join(facts["synth_calls"])
            if "gwosc" in pl or ".hdf5" in pl or "GWOSC_STRAIN_MANIFEST" in facts["str_consts"] or "load_gwosc_strain" in facts["call_names"]:
                return f"synthetic_mock_in_gwosc_strain: forbidden RNG `{bad}`; time-slide null MUST use `np.roll` or `rng.permutation` on real HDF5 strain"
            return f"synthetic_mock_in_data_first: forbidden RNG `{bad}`; use real catalog rows with `rng.permutation` / `rng.choice` instead of synthetic random draws"

    # 3. Catch GWTC solar-mass unit omission when combining catalog masses with SI constants G / hbar
    uses_gwtc_mass = any(
        col in code
        for col in ("mass_1_source", "mass_2_source", "final_mass_source", "total_mass_source", "chirp_mass_source")
    )
    uses_si_gravity = any(tok in c_low for tok in ("6.674", "6.67e-11", "1.0545", "1.055e-34"))
    has_msun_conv = any(tok in c_low for tok in ("1.988", "1.989", "1.99e30", "1e30", "m_sun", "msun", "solar_mass"))
    if uses_gwtc_mass and uses_si_gravity and not has_msun_conv:
        return "solar_mass_unit_error: GWTC catalog masses are in M_sun — multiply by M_sun = 1.98847e30 kg before combining with SI G or hbar"

    # 4. Reject physically impossible negative particle/body mass assignments (e.g. neutrino_mass = -0.2)
    if re.search(r"\b(?:[a-z_]*mass[a-z_0-9]*|m_nu|m_e|m_p|neutrino_mass)\s*=\s*-\s*(?:\d|delta_m)", c_low):
        return "negative_physical_mass: particle or astrophysical mass cannot be assigned a negative value"

    # 5. Reject two-sample ttest_ind against a constant zero-variance array ([0.0]*N, np.zeros, np.zeros_like)
    if re.search(r"ttest_ind\s*\([^)]*(?:\[\s*0(?:\.0)?\s*\]\s*\*|np\.zeros(?:_like)?\s*\()", c_low):
        return "zero_variance_ttest_ind: use `stats.ttest_1samp` or an actual shuffled/control array instead of constant zeros in `ttest_ind`"

    # 6. Hard deterministic scientific validity checks (circular subgroup tautology, np.zeros_like, broken holdout)
    try:
        from scientific_validity_gate import check_scientific_validity
        svg_err = check_scientific_validity(
            code=code,
            out=out,
            data_first=bool(obs_probe),
            strict_claims=False,
        )
        if svg_err:
            return svg_err
    except Exception:
        pass
    return None


def audit_atomic_shard(
    shard_idx: int,
    parsed_obj: Dict[str, Any],
    exp_res: Dict[str, Any],
    paper: Optional[Dict[str, Any]],
    obs_probe: str,
    referee_tokens_fn: Any,
    gw_keywords: set[str],
    require_sweep: bool = False,
    allow_gw_catalog: bool = False,
    extra_ctx: str = "",
) -> Tuple[bool, str]:
    """Pure Math-First audit for a single ~15-25 line computational section."""
    if not isinstance(parsed_obj, dict) or not exp_res.get("passed"):
        return False, f"python_failed: {(exp_res.get('output') or '')[:220]}"

    code = str(exp_res.get("code") or parsed_obj.get("experiment_code") or "").strip()
    out = str(exp_res.get("output") or "").strip()
    out_low = out.lower()
    if len(code) < 18:
        return False, "missing_experiment_code"
    if re.search(r"#\s*placeholder\b|placeholder\s+(?:function|implementation|value|formula|stub)", code, re.I):
        return False, "toy_placeholder_code: replace placeholder stub with actual governing physics or real catalog computation"
    if re.search(r"\b(?:ttest_ind|mannwhitneyu|wilcoxon|ks_2samp)\s*\([^)]*np\.zeros\s*\(", code, re.I):
        return False, "fake_zero_null_test: comparing nonzero values against np.zeros(...) fabricates p-values; use real permutation/holdout/physical null"
    if re.search(r"(?:=|:|\s)nan\b", out_low) or "pass = false" in out_low or "result: fail" in out_low:
        return False, "nan_or_false_pass_in_output"
    if any(w in out_low for w in ("invalid value encountered", "divide by zero encountered", "overflow encountered", "precision loss occurred in moment calculation")):
        return False, "numerical_runtime_warning"
    if re.search(r"\{[a-zA-Z_][a-zA-Z0-9_]*:[^}]+\}", out):
        return False, "unformatted_fstring_in_stdout"

    emp_err = detect_empirical_integrity_issue(code, out, obs_probe=obs_probe if not (paper and paper.get("title")) else "")
    if emp_err:
        return False, emp_err

    facts = _collect_catalog_ast_facts(code)
    if facts["uses_catalog_env"] and not facts["opens_catalog_file"]:
        return False, "real_data_guard: referenced catalog env var without actually calling open/json.load/h5py.File"

    has_math = _has_ast_math_computation(code)
    out_vals = re.sub(r"\b(?:SEC|SHARD|SUB|S)\d+_?(?:OUT)?", " ", out, flags=re.I)
    nums = [
        float(x)
        for x in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", out_vals)
        if abs(float(x)) < 1e300
    ]
    if not has_math or len(nums) < 1:
        return False, "no_numeric_math_computed"

    if require_sweep and not any(k in code for k in ("for ", "linspace", "logspace", "arange", "polyfit", "corrcoef", "percentile", "quantile")):
        return False, "section_missing_parameter_sweep: add np.linspace/for-loop sweep across >=6 points"

    if paper and paper.get("title"):
        paper_blob = f"{paper.get('title', '')} {paper.get('summary', '')} {extra_ctx}".lower()
        src_toks = referee_tokens_fn(paper_blob)
        is_gw = bool(src_toks & gw_keywords)
        is_astro = allow_gw_catalog or is_gw or any(
            k in paper_blob for k in (
                "black hole", "schwarzschild", "kerr", "reissner", "planck", "quantum gravity",
                "general relativity", "stellar", "supernova", "galaxy", "cosmolog", "exoplanet",
                "hawking", "bekenstein", "horizon", "birefringence", "dark energy", "hubble",
                "friedmann", "spacetime",
            )
        )
        if not is_gw and not allow_gw_catalog and "GWTC_CATALOG_PATH" in facts["str_consts"]:
            return False, "topic_switch_hack: non-GW paper must not load GWTC_CATALOG_PATH"
        if not is_astro and any(m in code for m in ("r_sh", "r_schwarzschild", "M_sun", "1.98847e30", "hbar * G / c**3")):
            return False, "black_hole_code_on_non_astro_paper"
        if "circuit" not in paper_blob and "kirchhoff" not in paper_blob and ("KVL" in code or "R1, R2, R3, R4" in code):
            return False, "topic_switch_hack: KVL resistor circuit on non-circuit paper"
    elif obs_probe:
        pl = obs_probe.lower()
        if "gwosc" in pl or ".hdf5" in pl:
            uses_h5_direct = "h5py" in facts["imports"] and "GWOSC_STRAIN_MANIFEST" in facts["str_consts"] and "File" in facts["call_names"]
            uses_helper_gw = "load_gwosc_strain" in facts["call_names"]
            if not (uses_h5_direct or uses_helper_gw):
                return False, "unused_catalog_columns: load real H1/L1 .hdf5 strain via `load_gwosc_strain(ev)` or `h5py` + `GWOSC_STRAIN_MANIFEST`"
        else:
            try:
                from science_bot import _match_open_catalog_spec
                spec = _match_open_catalog_spec(pl)
            except Exception:
                spec = None
            if spec is not None:
                if not any(c in facts["str_consts"] for c in spec["cols"]):
                    return False, spec["reason"]
                if not (facts["uses_catalog_env"] and facts["opens_catalog_file"]):
                    return False, f"real_data_guard: must load `{spec['manifest_key']}` via `os.environ['OPEN_CATALOGS_MANIFEST']`"
            elif "gwtc" in pl:
                if not any(c in facts["str_consts"] for c in ("mass_1_source", "mass_2_source", "final_mass_source", "chi_eff", "luminosity_distance", "redshift", "network_matched_filter_snr")):
                    return False, "unused_catalog_columns: extract real GWTC keys from events"
                if not (facts["uses_catalog_env"] and facts["opens_catalog_file"]):
                    return False, "real_data_guard: must load real GWTC events via `os.environ['GWTC_CATALOG_PATH']`"

    if verify_derivation_with_mathwhiz is not None:
        mw_chk = verify_derivation_with_mathwhiz(
            str(parsed_obj.get("math_derivation") or parsed_obj.get("math_equation") or ""),
            code,
            out,
            variables_and_assumptions=str(parsed_obj.get("variables_and_assumptions") or ""),
        )
        if not mw_chk.get("valid", True):
            return False, str(mw_chk.get("reason") or "mathwhiz_gate2_rejected")

    return True, "ok"


def _clean_section_code_body(raw_code: str) -> str:
    body = textwrap.dedent((raw_code or "").replace("\r\n", "\n").replace("\t", "    ")).strip()
    cleaned_lines: List[str] = []
    for ln in body.splitlines():
        if re.match(r"^\s*```(?:python)?\s*$", ln, re.IGNORECASE):
            continue
        # Preserve indentation if `print('PASS')` was the sole statement inside an `if`/`else` block.
        m_pass = re.match(r"^(\s*)print\(\s*['\"]PASS['\"]\s*(?:,.*)?\)\s*$", ln)
        if m_pass:
            cleaned_lines.append(f"{m_pass.group(1)}pass")
        else:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines) or "pass"


def combine_verified_shard_scripts(shards: List[Dict[str, Any]], total_planned: int = 3) -> str:
    """Wrap each verified section in an isolated `run_section_k()` function so variables never collide."""
    all_src = "\n".join(str(s.get("code") or "") for s in shards)
    blocks = [
        "# SideQuestAI Dynamic Sectionizer & MapReduce Verification Script",
        f"# Architecture: {len(shards)}/{total_planned} Verified Atomic Sections -> Recombined Verdict",
        "import json, math, os",
        "import numpy as np",
        "try:",
        "    import scipy",
        "    from scipy import stats",
        "    from scipy.stats import spearmanr, pearsonr, linregress, permutation_test",
        "except Exception:",
        "    pass",
    ]
    if any(tok in all_src for tok in ("open_catalog_loader", "load_catalog", "load_gwosc_strain", "load_gwtc_events")):
        blocks.extend([
            "try:",
            "    from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events",
            "except Exception:",
            "    pass",
        ])
    if any(tok in all_src for tok in ("sci_stats_kit", "partial_ols_test", "power_law_test", "spearman_holdout_test", "sign_asymmetry_test", "group_comparison_test", "autocorrelation_adjusted_test", "finite_arrays")):
        blocks.extend([
            "try:",
            "    from sci_stats_kit import partial_ols_test, power_law_test, spearman_holdout_test, sign_asymmetry_test, group_comparison_test, autocorrelation_adjusted_test, finite_arrays",
            "except Exception:",
            "    pass",
        ])
    blocks.append("")
    call_lines = []
    for s in shards:
        idx = s["shard_idx"] + 1
        label = s["label"]
        indented = textwrap.indent(_clean_section_code_body(str(s["code"])), "    ")
        fn_name = f"run_section_{idx}"
        blocks.append(f"def {fn_name}():\n    print('=== {label} ===')\n{indented}\n")
        call_lines.append(f"    {fn_name}()")

    blocks.append("if __name__ == '__main__':")
    blocks.extend(call_lines)
    blocks.append(f"    print('RECOMBINED_SECTIONS_VERIFIED={len(shards)}/{total_planned}')")
    blocks.append("    print('PASS')\n")
    return "\n".join(blocks)


def log_sharded_mk4_training(
    base_dir: Path,
    mission_ctx: str,
    hyp_raw: str,
    sectionizer_raw: str,
    shards: List[Dict[str, Any]],
    recomb_prompt: str,
    recomb_raw: str,
) -> None:
    """Save verified Hypothesis, Sectionizer, Section-Worker, and Recombiner trajectories for Mk4-8B training."""
    try:
        out_path = base_dir / "memory" / "training" / "mk4_sharded_sft.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        records = [
            {
                "role_stage": "hypothesis_scout",
                "created_at": now_iso,
                "mission": mission_ctx[:1800],
                "response": (hyp_raw or "")[:3000],
            },
            {
                "role_stage": "sectionizer",
                "created_at": now_iso,
                "mission": mission_ctx[:1800],
                "hypothesis_in": (hyp_raw or "")[:1500],
                "response": (sectionizer_raw or "")[:4000],
                "section_count": len(shards),
            },
        ]
        for s in shards:
            records.append(
                {
                    "role_stage": f"section_{s['shard_idx'] + 1}",
                    "created_at": now_iso,
                    "subdivided": bool(s.get("subdivided")),
                    "prompt": s.get("prompt", "")[:2400],
                    "response": s.get("raw", "")[:6000],
                    "output": s.get("output", "")[:900],
                }
            )
        records.append(
            {
                "role_stage": "recombiner",
                "created_at": now_iso,
                "prompt": recomb_prompt[:3400],
                "response": (recomb_raw or "")[:6000],
            }
        )
        with out_path.open("a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


async def _call_drone_with_options(
    bot: Any,
    drone_id: str,
    role: str,
    task_type: str,
    prompt: str,
    provider_override: Optional[str] = None,
    think_override: Optional[bool] = None,
) -> str:
    """Call bot._call_drone while preserving compatibility with test doubles without think_override."""
    if think_override is not None:
        try:
            return await bot._call_drone(
                drone_id,
                role,
                task_type,
                prompt,
                provider_override=provider_override,
                think_override=think_override,
            )
        except TypeError:
            pass
    return await bot._call_drone(
        drone_id,
        role,
        task_type,
        prompt,
        provider_override=provider_override,
    )


async def execute_sharded_cycle(
    bot: Any,
    domain: str,
    paper: Optional[Dict[str, Any]],
    obs_probe: str,
    paper_ctx: str,
    catalog_tool_note: str,
    recent_titles: List[str],
    hyp_prov: Optional[str],
    heavy_prov: Optional[str],
    extract_json_fn: Any,
    extract_think_fn: Any,
    strip_think_fn: Any,
    run_code_fn: Any,
    scientific_referee_fn: Any,
    retry_hint_fn: Any,
    referee_tokens_fn: Any,
    gw_keywords: set[str],
    log_dpo_fn: Any,
    base_dir: Path,
    log_repair_sft_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Full 4-stage Dynamic Sectionizer + MapReduce engine."""
    loop = asyncio.get_event_loop()
    mission_title = paper["title"] if (paper and paper.get("title")) else (obs_probe.splitlines()[0][:100] if obs_probe else domain)

    paper_blob_low = f"{paper.get('title', '')} {paper.get('summary', '')}".lower() if (paper and paper.get("title")) else ""
    ctx_low = (paper_ctx or "").lower()
    is_gw_mission = (
        bool(obs_probe and "gwtc" in obs_probe.lower())
        or "GWTC_CATALOG_PATH" in (catalog_tool_note or "")
        or "GWOSC_STRAIN_MANIFEST" in (catalog_tool_note or "")
        or any(
            k in paper_blob_low for k in ("gwtc", "gwosc", "ligo", "virgo", "kagra", "gravitational-wave", "gravitational wave", "binary black hole")
        )
    )
    has_directive = "primary frontier directive" in ctx_low
    if has_directive:
        clean_mission_ctx = paper_ctx[:1400]
        if not mission_title or (paper and paper.get("title") and mission_title == paper["title"]):
            for ln in paper_ctx.splitlines():
                if "PRIMARY FRONTIER DIRECTIVE" in ln:
                    mission_title = ln.split(":", 1)[-1].strip()[:100] or mission_title
                    break
    elif paper and paper.get("title"):
        clean_mission_ctx = (
            "Assigned arXiv Paper (STAY 100% ON THIS PAPER'S EQUATIONS & VARIABLES — DO NOT USE GWTC OR UNRELATED CATALOGS!):\n"
            f"Title: {paper['title']}\nAbstract: {paper['summary']}\n"
        )
    elif obs_probe:
        clean_mission_ctx = f"Assigned Empirical Catalog Mission:\n{obs_probe}\n"
    else:
        clean_mission_ctx = paper_ctx[:900]

    # =========================================================================
    # CALL 1: FOCUSED HYPOTHESIS SCOUT (states ONLY the physics question)
    # =========================================================================
    bot._set_stage(f"Formulating core hypothesis ({domain}) (1/4)...")
    hyp_prompt = (
        f"Domain: {domain}\n"
        f"{clean_mission_ctx}\n"
        f"{catalog_tool_note}\n"
        "State ONLY the core falsifiable mathematical hypothesis and governing equation/relation for THIS mission. "
        "DO NOT write Python code or shard plans yet—reply with ONLY these 2 plain-text lines:\n"
        "HYPOTHESIS: <1 falsifiable quantitative sentence comparing primary prediction vs null/baseline>\n"
        "GOVERNING_EQUATION: <exact formula(s), variables, parameter values, and SI units from THIS mission>"
    )
    hyp_raw = await bot._call_drone("Sci-Hypothesis", "scout", "research", hyp_prompt, provider_override=hyp_prov)
    if paper and not is_gw_mission and any(bad in hyp_raw.lower() for bad in ("gwtc", "radiated mass fraction", "shadow radius")):
        hyp_raw = await bot._call_drone(
            "Sci-Hypothesis",
            "scout",
            "research",
            hyp_prompt + f"\nCRITICAL: '{paper['title']}' is NOT a gravitational-wave/black-hole catalog paper! Use ONLY the variables in the Abstract above.",
            provider_override=hyp_prov,
        )
    hyp_brief = parse_hypothesis_brief(hyp_raw, strip_think_fn, mission_title)
    effective_tool_note = catalog_tool_note
    if audit_governing_math is not None:
        mw_audit = audit_governing_math(
            hyp_brief["overall_hypothesis"],
            hyp_brief["governing_equation"],
            domain=domain,
            base_dir=base_dir,
        )
        if not mw_audit.get("passed", True):
            hyp_raw = await bot._call_drone(
                "Sci-Hypothesis",
                "scout",
                "research",
                hyp_prompt + f"\nCRITICAL MATH FOUNDATION FIX ({mw_audit['summary']}): fix algebraic/domain error cleanly.",
                provider_override=hyp_prov,
            )
            hyp_brief = parse_hypothesis_brief(hyp_raw, strip_think_fn, mission_title)
            mw_audit = audit_governing_math(
                hyp_brief["overall_hypothesis"],
                hyp_brief["governing_equation"],
                domain=domain,
                base_dir=base_dir,
            )
        bot._log_run_step(mw_audit.get("summary", "MathWhiz Foundation audit complete"))
        mw_note = build_math_foundation_prompt_note(mw_audit) if build_math_foundation_prompt_note else ""
        if mw_note:
            effective_tool_note = f"{catalog_tool_note}\n{mw_note}".strip()
    if build_codebot_tools_note is not None:
        cb_note = build_codebot_tools_note()
        if cb_note:
            effective_tool_note = f"{effective_tool_note}\n{cb_note}".strip()
    if build_lessons_prompt_note is not None:
        ls_note = build_lessons_prompt_note(domain)
        if ls_note:
            effective_tool_note = f"{effective_tool_note}\n{ls_note}".strip()

    # =========================================================================
    # CALL 2: DEDICATED SECTIONIZER (sizes N = 2..6 atomic <=20-line sections)
    # =========================================================================
    bot._set_stage(f"Sectionizer sizing atomic work units (2..6 sections) (2/4)...")
    sectionizer_prompt = (
        f"Domain: {domain}\n"
        f"{clean_mission_ctx}\n"
        f"Target Hypothesis: {hyp_brief['overall_hypothesis']}\n"
        f"Governing Relation & Units: {hyp_brief['governing_equation']}\n"
        f"{effective_tool_note}\n\n"
        "YOUR ONLY JOB IS SECTIONING: Decide how many small ~15-line Python sections (`2` to `6`) are needed so EVERY section performs ONLY ONE mathematical operation:\n"
        "- Choose `2` sections for a simple direct formula vs 1 baseline.\n"
        "- Choose `3` or `4` sections for standard catalog/ODE calculation + null control + 1-parameter sweep.\n"
        "- Choose `5` or `6` sections when unit conversion/calibration + multi-step equations + Monte Carlo null + parameter sweep would otherwise crowd one script.\n"
        "- `SECTION_1` runs FIRST to calibrate constants/units or filter the reference sample; `SECTION_2..N` run IN PARALLEL using `SECTION_1`'s verified numbers.\n"
        "DO NOT write Python code or JSON—reply with ONLY plain-text lines in this exact format:\n"
        "SECTION_COUNT: <integer 2 to 6>\n"
        "SHARED_CONSTANTS: <exact SI constants & fixed inputs all sections share, no random seeds>\n"
        "SECTION_1: <1 single-operation ~15-line task (calibration / primary reference metric)>\n"
        "SECTION_2: <1 single-operation ~15-line task (primary model or cohort comparison)>\n"
        "SECTION_3: <optional, 1 single-operation ~15-line task (independent null/baseline or sweep)>\n"
        "... (include up to SECTION_6 only if genuinely needed)"
    )
    sec_raw = await bot._call_drone("Sci-Sectionizer", "scout", "research", sectionizer_prompt, provider_override=hyp_prov)
    plan = parse_sectionizer_plan(
        sec_raw,
        strip_think_fn,
        extract_json_fn,
        hyp_brief["overall_hypothesis"],
        hyp_brief["governing_equation"],
        mission_title,
    )
    sections = plan["sections"]
    if obs_probe and not (paper and paper.get("title")) and len(sections) > 2:
        sections = sections[:2]
    n_sections = len(sections)
    bot._log_run_step(
        f"Sectionizer split mission into {n_sections} atomic sections",
        scout_hypothesis=(
            f"HYPOTHESIS: {plan['overall_hypothesis']}\n"
            f"SHARED CONSTANTS: {plan['shared_parameters']}\n"
            + "\n".join(f"• {s['label']}: {s['task']}" for s in sections)
        ),
    )

    max_shard_retries = 2

    def _audit_shard(s_i: int, ob: Dict[str, Any], rs: Dict[str, Any], req_sw: bool = False) -> Tuple[bool, str]:
        return audit_atomic_shard(
            s_i,
            ob,
            rs,
            paper,
            obs_probe,
            referee_tokens_fn,
            gw_keywords,
            require_sweep=req_sw,
            allow_gw_catalog=is_gw_mission,
            extra_ctx=clean_mission_ctx if has_directive else "",
        )

    async def _auto_subdivide_section(
        sec: Dict[str, Any],
        bloated_code: str,
        err_snip: str,
        calibrated_note: str,
    ) -> Optional[Dict[str, Any]]:
        """Split a failed >28-line bloated section into 2 tiny ~12-line sub-calls (Sub-A -> Sub-B)."""
        s_idx = sec["idx"]
        s_label = sec["label"]
        metric_tag = sec["metric_tag"]
        bot._log_run_step(f"{s_label} exceeded 28 lines & failed — auto-subdividing into Part A + Part B!")

        prompt_a = (
            f"AUTO-SUBDIVIDE PART A of {s_label}\n"
            f"Original Task (too large for one script): {sec['task']}\n"
            f"Shared Constants: {plan['shared_parameters']}\n"
            f"{calibrated_note}"
            f"{catalog_tool_note}\n"
            "Write ONLY Part A (~10-15 lines max): set up clean inputs / load data / compute intermediate physical quantities, "
            "`assert np.isfinite(...)`, print `SUB_A_OUT=<numeric_value>` (plus key intermediate values), and end with `print('PASS')`.\n"
            'Return ONLY valid JSON with keys: "title", "experiment_code", "math_derivation".'
        )
        raw_a = await bot._call_drone(f"Sci-SubSection-{s_idx+1}A", "writer", "action", prompt_a, provider_override=heavy_prov)
        obj_a = extract_json_fn(raw_a) or {}
        code_a = str(obj_a.get("experiment_code") or obj_a.get("code") or "")
        res_a = await loop.run_in_executor(None, run_code_fn, code_a)
        ok_a, _ = _audit_shard(s_idx, obj_a, res_a, req_sw=False)
        if not ok_a:
            return None

        out_a_clean = " | ".join(
            ln.strip() for ln in str(res_a.get("output") or "").splitlines()
            if ln.strip() and ln.strip().upper() != "PASS"
        )[:280]
        prompt_b = (
            f"AUTO-SUBDIVIDE PART B of {s_label}\n"
            f"Original Task: {sec['task']}\n"
            f"Verified Part-A Computed Output (reuse directly!): {out_a_clean}\n"
            f"Shared Constants: {plan['shared_parameters']}\n"
            + ("Include a concise `np.linspace` / loop sweep across >=6 points.\n" if sec["is_sweep"] else "")
            + f"Write ONLY Part B (~10-15 lines max) to finish `{sec['task']}`, `assert np.isfinite(...)`, "
            f"print `{metric_tag}=<numeric_value>`, and end with `print('PASS')`.\n"
            'Return ONLY valid JSON with keys: "title", "experiment_code", "math_derivation".'
        )
        raw_b = await bot._call_drone(f"Sci-SubSection-{s_idx+1}B", "writer", "action", prompt_b, provider_override=heavy_prov)
        obj_b = extract_json_fn(raw_b) or {}
        code_b = str(obj_b.get("experiment_code") or obj_b.get("code") or "")
        res_b = await loop.run_in_executor(None, run_code_fn, code_b)
        ok_b, _ = _audit_shard(s_idx, obj_b, res_b, req_sw=bool(sec["is_sweep"]))
        if not ok_b:
            return None

        merged_ab = (
            "def _part_a():\n"
            + textwrap.indent(_clean_section_code_body(code_a), "    ")
            + "\n\ndef _part_b():\n"
            + textwrap.indent(_clean_section_code_body(code_b), "    ")
            + "\n\n_part_a()\n_part_b()\nprint('PASS')\n"
        )
        res_ab = await loop.run_in_executor(None, run_code_fn, merged_ab)
        if not res_ab.get("passed"):
            return None
        bot._log_run_step(f"{s_label} auto-subdivision (Part A + Part B) SUCCEEDED!")
        return {
            "shard_idx": s_idx,
            "label": s_label,
            "task": sec["task"],
            "prompt": prompt_b,
            "raw": raw_b,
            "think": f"{extract_think_fn(raw_a)}\n{extract_think_fn(raw_b)}".strip(),
            "obj": obj_b,
            "code": str(res_ab.get("code") or merged_ab),
            "output": str(res_ab.get("output") or ""),
            "valid": True,
            "reason": "ok",
            "subdivided": True,
        }

    async def _solve_one_section(
        sec: Dict[str, Any],
        calibrated_stdout: str = "",
        loader_template: str = "",
    ) -> Dict[str, Any]:
        s_idx = sec["idx"]
        s_label = sec["label"]
        s_task = sec["task"]
        metric_tag = sec["metric_tag"]
        sweep_req = (
            "Use `np.linspace` or a loop across >=8 parameter values/strata and print the measured slope, correlation, or extremum."
            if sec["is_sweep"]
            else "Keep `experiment_code` ultra-focused (~12-24 lines, ONE mathematical operation only!)."
        )
        calibrated_note = (
            f"VERIFIED SECTION-1 PYTHON VALUES (exact ground-truth floats—reuse consistent scales/counts!): {calibrated_stdout}\n"
            if calibrated_stdout
            else ""
        )
        loader_note = (
            f"VERIFIED WORKING DATA LOADER FROM SECTION-1 (reuse these exact lines so you never hit file/schema errors!):\n```python\n{loader_template}\n```\n"
            if loader_template
            else ""
        )
        s_prompt = (
            f"ASSIGNED ATOMIC SECTION ({s_idx + 1} of {n_sections}): {s_label}\n"
            f"Single-Operation Task: {s_task}\n"
            f"Shared Constants & Parameters: {plan['shared_parameters']}\n"
            f"{calibrated_note}"
            f"{loader_note}"
            f"Mission Context:\n{clean_mission_ctx}\n"
            f"{effective_tool_note}\n"
            f"{sweep_req}\n"
            "STRICT MATH-FIRST RULES:\n"
            "1. Define EVERY variable inside THIS standalone section, use plain ASCII names (`rho_c`, `omega_0`—NEVER LaTeX escapes like `\\rho` or `\\tau`!), `rng = np.random.default_rng(42)` + `rng.random(...)` (NEVER `rng.random_sample` or `rng.seed`), and `scipy.integrate.solve_ivp` rather than `odeint`.\n"
            "2. NEVER copy prompt summary counts/averages as hardcoded constants on catalog missions—prefer the 1-line sandbox helpers `from open_catalog_loader import load_catalog, load_gwosc_strain, load_gwtc_events` AND `from sci_stats_kit import partial_ols_test, power_law_test, spearman_holdout_test, sign_asymmetry_test, group_comparison_test, finite_arrays` (e.g. `cat = load_catalog('iaea_nuclides', ['z', 'n_over_z', 'charge_radius_fm']); res = partial_ols_test(cat, 'charge_radius_fm', 'z', controls=['n_over_z'], x_transform='cbrt', n_perm=400)` — handles finite masking, covariate control, holdout OOS R^2, and Freedman-Lane permutation nulls automatically without NaN/Inf bugs!).\n"
            "3. NEVER guess mental-math numbers in `assert` or `print('PASS' if ... else 'FAIL')`! Let Python compute finite float metrics (`assert np.isfinite(...)`), print a descriptive >=25-char line "
            f"`print(f\"{metric_tag}={{val:.6g}} | aux={{aux_val:.6g}}\")`, and end stdout with `print('PASS')`.\n"
            '4. Return ONLY valid JSON with keys in this exact order: "title", "experiment_code", "math_derivation".'
        )
        raw = await bot._call_drone(f"Sci-Section-{s_idx + 1}", "writer", "action", s_prompt, provider_override=heavy_prov)
        obj = extract_json_fn(raw) or {}
        s_code = str(obj.get("experiment_code") or obj.get("code") or "")
        res = await loop.run_in_executor(None, run_code_fn, s_code)
        ok, reason = _audit_shard(s_idx, obj, res, req_sw=bool(sec["is_sweep"]))

        # Auto-Subdivide if draft failed AND bloated beyond 28 non-empty lines of Python
        non_empty_lines = [ln for ln in s_code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not ok and len(non_empty_lines) > 28:
            sub_res = await _auto_subdivide_section(sec, s_code, str(res.get("output") or "")[:500], calibrated_note)
            if sub_res is not None:
                return sub_res

        failed_raws: List[str] = []
        codebot_attempted = False
        for r_try in range(1, max_shard_retries + 1):
            if ok:
                break
            if raw:
                failed_raws.append(raw)
            prev_code = s_code
            prev_err = str(res.get("output") or reason)

            # Escalate broken Python OR numeric NaN/overflow/RuntimeWarning audit drops directly to CodeBot
            needs_codebot_fix = (
                (not res.get("passed"))
                or reason in ("nan_or_false_pass_in_output", "numerical_runtime_warning", "unformatted_fstring_in_stdout")
            )
            should_escalate_codebot = (
                needs_codebot_fix
                and not codebot_attempted
                and CodeBotEngine is not None
                and os.getenv("CODEBOT_ENABLED", "1") == "1"
                and (bool(s_code.strip()) or r_try >= max_shard_retries)
            )
            if should_escalate_codebot:
                codebot_attempted = True
                prev_reason = reason
                cb_engine = CodeBotEngine()
                cb_err = f"AUDIT_REASON={prev_reason}\n{res.get('output') or ''}"
                cb_ctx = f"{clean_mission_ctx}\nSection Task: {s_task}"
                cb_deriv = str(obj.get("math_derivation") or plan["shared_parameters"])
                cb_seed_code = s_code if s_code.strip() else (
                    f"# Synthesize a self-contained <=20-line Python script for:\n"
                    f"# {s_task}\n"
                    f"# Shared constants: {plan['shared_parameters']}\n"
                )
                cb_ctx_copy = contextvars.copy_context()
                cb_fix = await loop.run_in_executor(
                    None,
                    lambda b_code=cb_seed_code, err=cb_err, ctx=cb_ctx, deriv=cb_deriv, cctx=cb_ctx_copy: cctx.run(
                        cb_engine.repair_experiment_script,
                        broken_code=b_code,
                        error_output=err,
                        mission_context=ctx,
                        math_derivation=deriv,
                        source="sciencebot",
                        run_fn=run_code_fn,
                        max_repairs=3,
                    ),
                )
                if cb_fix.get("passed"):
                    s_code = str(cb_fix.get("experiment_code") or "")
                    res = cb_fix.get("exec_result") or await loop.run_in_executor(None, run_code_fn, s_code)
                    obj = dict(obj or {})
                    obj["experiment_code"] = s_code
                    raw = json.dumps(obj, ensure_ascii=False)
                    ok, reason = _audit_shard(s_idx, obj, res, req_sw=bool(sec["is_sweep"]))
                    if ok:
                        if record_science_lesson is not None:
                            err_line = next(
                                (
                                    ln.strip()
                                    for ln in reversed((prev_err or "").splitlines())
                                    if ln.strip()
                                    and not ln.strip().upper().startswith("AUTO-REJECT")
                                    and ln.strip().upper() != "PASS"
                                ),
                                prev_reason,
                            )[:90]
                            fix_action = re.sub(r"^CRITICAL FIX:\s*", "", retry_hint_fn(prev_reason)).strip()[:110]
                            record_science_lesson(domain=domain, rule=f"Avoid `{err_line}`: {fix_action}")
                        if log_repair_sft_fn is not None and prev_code.strip():
                            log_repair_sft_fn(prev_code, prev_err, raw)
                        if prev_code.strip():
                            log_dpo_fn(s_prompt, raw, failed_raws[0], f"section_{s_idx + 1}_codebot_repair_dpo")
                        bot._log_run_step(f"{s_label} CodeBot fast-repair on Retry {r_try} SUCCEEDED!")
                        break

            repair_src_code = s_code if s_code.strip() else prev_code
            repair_src_err = str(res.get("output") or reason)
            err_snip = str(res.get("output") or "")[:650]
            missing_code = (
                not s_code.strip()
                or "no experiment code provided" in reason.lower()
                or "missing_experiment_code" in reason.lower()
            )
            bot._log_run_step(f"{s_label} rejected ({reason[:75]}) — micro-retry {r_try}/{max_shard_retries}")
            prior_hint = ""
            if missing_code:
                seed_txt = (extract_think_fn(raw) or raw or "")[-900:]
                if seed_txt:
                    prior_hint = f"Partial Derivation/Draft to reuse directly (skip repeating thoughts):\n{seed_txt}\n\n"
            r_prompt = (
                f"{s_label} failed micro-referee (`{reason}`).\n"
                f"{retry_hint_fn(reason)}\n"
                f"Single-Operation Task: {s_task}\n"
                f"Shared Constants: {plan['shared_parameters']}\n"
                f"{calibrated_note}"
                f"{effective_tool_note}\n"
                f"{prior_hint}"
                f"Exact Broken Python Script (`experiment_code`) to Fix:\n```python\n{s_code[:1800]}\n```\n"
                f"Python Sandbox Traceback / Error:\n{err_snip}\n\n"
                "Simplify to <=20 clean lines with plain ASCII names (`rho_c`, never `\\rho`), `rng.random(...)` (never `rng.random_sample`), and `solve_ivp` instead of `odeint`. "
                "Define every variable locally, remove ALL guessed `assert` bounds and conditional `'FAIL'` prints, assert ONLY `np.isfinite(...)`, "
                f"print a descriptive >=25-char line `{metric_tag}=<val> | aux=<aux_val>` and `print('PASS')`, and return ONLY valid JSON with keys in this exact order: "
                '"title", "experiment_code", "math_derivation".'
            )
            raw = await _call_drone_with_options(
                bot,
                f"Sci-Repair-{r_try}",
                "writer",
                "action",
                r_prompt,
                provider_override=heavy_prov,
                think_override=False if missing_code else None,
            )
            obj = extract_json_fn(raw) or {}
            s_code = str(obj.get("experiment_code") or obj.get("code") or "")
            res = await loop.run_in_executor(None, run_code_fn, s_code)
            ok, reason = _audit_shard(s_idx, obj, res, req_sw=bool(sec["is_sweep"]))
            if ok and failed_raws:
                if log_repair_sft_fn is not None and repair_src_code.strip():
                    log_repair_sft_fn(repair_src_code, repair_src_err, raw)
                log_dpo_fn(s_prompt, raw, failed_raws[0], f"section_{s_idx + 1}_micro_repair_dpo")
                bot._log_run_step(f"{s_label} micro-retry {r_try} SUCCEEDED!")
                break

        return {
            "shard_idx": s_idx,
            "label": s_label,
            "task": s_task,
            "prompt": s_prompt,
            "raw": raw,
            "think": extract_think_fn(raw),
            "obj": obj,
            "code": str(res.get("code") or s_code),
            "output": str(res.get("output") or ""),
            "valid": ok,
            "reason": reason,
            "subdivided": False,
        }

    # =========================================================================
    # STAGE 3: SECTION-1 CALIBRATION PASS-THROUGH -> PARALLEL SECTIONS 2..N
    # =========================================================================
    bot._set_stage(f"Running Section 1 calibration + {n_sections - 1} parallel section(s) (3/4)...")
    sec1_res = await _solve_one_section(sections[0], calibrated_stdout="")
    sec1_stdout_snip = ""
    sec1_loader_snip = ""
    if sec1_res["valid"]:
        sec1_stdout_snip = " | ".join(
            ln.strip() for ln in sec1_res["output"].splitlines()
            if ln.strip() and ln.strip().upper() != "PASS"
        )[:260]
        if obs_probe and not (paper and paper.get("title")):
            s1_lines = [ln for ln in (sec1_res.get("code") or "").splitlines() if ln.strip() and not ln.strip().startswith("#!")]
            sec1_loader_snip = "\n".join(s1_lines[:8])[:550]

    rest_results = await asyncio.gather(
        *[_solve_one_section(sec, calibrated_stdout=sec1_stdout_snip, loader_template=sec1_loader_snip) for sec in sections[1:]]
    )
    shard_results = [sec1_res] + list(rest_results)

    import hashlib as _hl
    _KIT_COMPLETE_CALLS = (
        "partial_ols_test(",
        "spearman_holdout_test(",
        "power_law_test(",
        "group_comparison_test(",
        "sign_asymmetry_test(",
        "autocorrelation_adjusted_test(",
    )
    _REAL_LOADER_CALLS = ("load_catalog(", "load_gwtc_events(", "load_gwosc_strain(")

    def _is_complete_kit_shard(sh: Dict[str, Any]) -> bool:
        src = str(sh.get("code") or "")
        return any(t in src for t in _REAL_LOADER_CALLS) and any(t in src for t in _KIT_COMPLETE_CALLS)

    dedup_shards: List[Dict[str, Any]] = []
    seen_code_sigs: set[str] = set()
    seen_kit_sigs: set[str] = set()
    for s in shard_results:
        if not s["valid"]:
            continue
        norm_full = re.sub(r"\s+", "", s["code"])
        sig = _hl.sha1(norm_full.encode("utf-8", errors="ignore")).hexdigest() if norm_full else ""
        # Collapse near-duplicate sci_stats_kit shards (same kit fn + same catalog) so Stage-4 never trips duplicate_section_computation
        kit_sig = ""
        if _is_complete_kit_shard(s):
            k_fns = tuple(sorted(t for t in _KIT_COMPLETE_CALLS if t in str(s.get("code") or "")))
            k_cats = tuple(sorted(set(re.findall(r"load_catalog\s*\(\s*['\"]([^'\"]+)['\"]", str(s.get("code") or "")))))
            kit_sig = f"{k_fns}|{k_cats}"
        if sig and sig not in seen_code_sigs and (not kit_sig or kit_sig not in seen_kit_sigs):
            seen_code_sigs.add(sig)
            if kit_sig:
                seen_kit_sigs.add(kit_sig)
            dedup_shards.append(s)
    verified_shards = dedup_shards

    # A verified real-data `sci_stats_kit` shard already executes Discovery + Holdout + Covariate Controls + >=400 Nulls internally!
    # Restrict strictly to real-data (`obs_probe`) catalog missions so `df=0` arXiv papers cannot hijack it with unrelated catalogs.
    is_data_first_mission = bool(obs_probe and not (paper and paper.get("title")))
    has_complete_kit = is_data_first_mission and any(_is_complete_kit_shard(s) for s in verified_shards)
    min_required = 1 if (has_complete_kit and len(verified_shards) >= 1) else max(2, math.ceil(0.6 * n_sections))
    bot._log_run_step(
        f"Sections finished: {len(verified_shards)}/{n_sections} verified (min_req={min_required}; "
        + ", ".join(f"S{s['shard_idx']+1}={'OK' if s['valid'] else s['reason'][:24]}" for s in shard_results)
        + ")"
    )

    if len(verified_shards) < min_required:
        fail_reasons = "; ".join(f"S{s['shard_idx']+1}:{s['reason']}" for s in shard_results if not s["valid"])
        if ImprovementManager is not None and os.getenv("CODEBOT_ENABLED", "1") == "1":
            try:
                ImprovementManager().record_bot_issue(
                    source="sciencebot",
                    signature=f"shard_fail:{domain.lower()[:32]}:{fail_reasons[:48]}",
                    target_area="codebot_tools",
                    title=f"ScienceBot recurring shard failure in {domain[:50]}",
                    symptom=fail_reasons[:500],
                    repro_context=plan.get("overall_hypothesis", "")[:500],
                )
            except Exception:
                pass
        return {
            "verified": False,
            "parsed": {"title": f"{mission_title[:80]} (Incomplete Sections)", "hypothesis": plan["overall_hypothesis"]},
            "exp_res": {"passed": False, "code": shard_results[0]["code"], "output": shard_results[0]["output"]},
            "best_audit": {
                "valid": False,
                "reason": f"insufficient_verified_sections ({len(verified_shards)}/{n_sections}): {fail_reasons[:180]}",
            },
            "combined_think": f"[1. Hypothesis <think>]\n{extract_think_fn(hyp_raw)}\n\n[2. Sectionizer <think>]\n{extract_think_fn(sec_raw)}",
            "scout_angle": plan["overall_hypothesis"],
            "writer_think": shard_results[0]["think"],
        }

    # =========================================================================
    # STAGE 4: DETERMINISTIC SCRIPT MERGER + SCI-RECOMBINER
    # =========================================================================
    bot._set_stage(f"Recombining {len(verified_shards)}/{n_sections} verified sections into conclusion (4/4)...")
    merged_code = combine_verified_shard_scripts(verified_shards, total_planned=n_sections)
    merged_exp_res = await loop.run_in_executor(None, run_code_fn, merged_code)

    shard_evidence_lines = []
    math_deriv_parts = []
    for s in verified_shards:
        eq = str(s["obj"].get("math_derivation") or s["obj"].get("math_equation") or s["task"]).strip()
        out_snip = " | ".join(
            ln.strip() for ln in s["output"].splitlines()
            if ln.strip() and ln.strip().upper() != "PASS"
        )[:260]
        shard_evidence_lines.append(
            f"- {s['label']}{' [Auto-Subdivided A+B]' if s.get('subdivided') else ''}:\n"
            f"  Task: {s['task']}\n  Equation: {eq}\n  Measured Python Output: {out_snip}"
        )
        math_deriv_parts.append(f"[{s['label']}] {eq}")

    recomb_prompt = (
        f"{clean_mission_ctx}\n"
        f"Overall Hypothesis: {plan['overall_hypothesis']}\n\n"
        f"VERIFIED SECTION MEASUREMENTS ({len(verified_shards)}/{n_sections} sections computed in Python):\n"
        + "\n".join(shard_evidence_lines)
        + "\n\nRecombine all verified section outputs into one concrete quantitative conclusion (`VERDICT=CONFIRMED` if primary signal significantly beats baseline/null as predicted, or `VERDICT=HONEST_NULL` if null/baseline holds). "
        "Cite ONLY the exact measured numbers printed in the Python stdout above—NEVER invent counts or confuse `mean` vs `median`, and report sample size `N`, effect size, and `p`-value where measured. "
        'Return ONLY valid JSON with keys: "title", "domain", "hypothesis", "insight", "mini_experiment", "open_question".'
    )
    recomb_raw = await bot._call_drone("Sci-Recombiner", "writer", "action", recomb_prompt, provider_override=heavy_prov)
    recomb_obj = extract_json_fn(recomb_raw) or {}

    raw_rec_title = str(recomb_obj.get("title") or "").strip()
    clean_fallback_title = f"Sectioned Quantitative Study: {mission_title.split(': Load real')[0].split(': Split events')[0][:85]}"
    clean_dom_out = str(recomb_obj.get("domain") or domain or "Astrophysics & Physics")
    clean_dom_out = clean_dom_out.split(": Load real")[0].split(": Split events")[0].strip()[:80] or "Astrophysics & Physics"
    merged_candidate = {
        "title": (raw_rec_title if raw_rec_title and "load real" not in raw_rec_title.lower() and "os.environ" not in raw_rec_title.lower() else clean_fallback_title),
        "domain": clean_dom_out,
        "math_derivation": " ; ".join(math_deriv_parts),
        "hypothesis": recomb_obj.get("hypothesis") or plan["overall_hypothesis"],
        "mini_experiment": recomb_obj.get("mini_experiment") or (
            f"Dynamic {len(verified_shards)}/{n_sections}-Section MapReduce Verification: "
            + "; ".join(f"S{s['shard_idx']+1} ({s['task'][:70]})" for s in verified_shards)
        ),
        "experiment_code": merged_code,
        "insight": recomb_obj.get("insight") or "",
        "open_question": recomb_obj.get("open_question") or "How do higher-order couplings modify this multi-section boundary?",
    }
    ref_paper = None if (has_directive and is_gw_mission) else paper
    final_audit = scientific_referee_fn(merged_candidate, merged_exp_res, ref_paper, obs_probe, domain)
    if final_audit.get("valid"):
        try:
            from scientific_validity_gate import check_scientific_validity
            svg_final_err = check_scientific_validity(
                code=merged_code,
                out=str(merged_exp_res.get("output") or ""),
                title=str(merged_candidate.get("title") or ""),
                hypothesis=str(merged_candidate.get("hypothesis") or ""),
                insight=str(merged_candidate.get("insight") or ""),
                data_first=bool(obs_probe),
                strict_claims=True,
            )
            if svg_final_err:
                final_audit["valid"] = False
                final_audit["critic_takeaway"] = f"Scientific Validity Gate REJECTED: {svg_final_err}"
        except Exception:
            pass
    if final_audit.get("valid"):
        final_audit["critic_takeaway"] = (
            f"Dynamic Sectionizer Referee (VALID · {len(verified_shards)}/{n_sections} Sections Recombined): "
            + str(final_audit.get("critic_takeaway") or "").replace("Math-First Referee (VALID): ", "")
        )
        log_sharded_mk4_training(base_dir, clean_mission_ctx, hyp_raw, sec_raw, verified_shards, recomb_prompt, recomb_raw)

    think_blocks = []
    ht = extract_think_fn(hyp_raw)
    if ht:
        think_blocks.append(f"[1. Hypothesis Scout <think>]\n{ht}")
    st = extract_think_fn(sec_raw)
    if st:
        think_blocks.append(f"[2. Sectionizer ({n_sections} Sections) <think>]\n{st}")
    for s in verified_shards:
        if s["think"]:
            think_blocks.append(f"[3. {s['label']} <think>]\n{s['think']}")
    rt = extract_think_fn(recomb_raw)
    if rt:
        think_blocks.append(f"[4. Recombiner <think>]\n{rt}")

    return {
        "verified": bool(final_audit.get("valid")),
        "parsed": merged_candidate,
        "exp_res": merged_exp_res,
        "best_audit": final_audit,
        "combined_think": "\n\n".join(think_blocks)[:5500],
        "scout_angle": f"{plan['overall_hypothesis']} | {n_sections} Sections: " + " / ".join(s["task"] for s in sections),
        "writer_think": "\n\n".join(s["think"] for s in verified_shards if s["think"])[:2500],
    }
