"""Deterministic Scientific Validity Gate for Lawrence / ScienceBot / Moltbook.

Catches real statistical and experimental integrity flaws directly from the
executed Python AST, stdout, and claimed hypothesis BEFORE a run is marked
verified, saved to `publishable_drafts`, or posted to Moltbook:

  1. Zero-null / constant-null fabrication (`np.zeros`, `np.zeros_like`, `np.full(..., 0)`)
  2. Circular subgroup tautology (e.g., slicing `mask = mh < -1.0` then running
     `ks_2samp(mh[~mask], mh[mask])` on the exact same thresholded variable)
  3. Synthetic fake data masquerading as observational catalog analysis
     (`np.random.uniform`/`normal` without loading any real catalog/file)
  4. Uncomputed claimed controls or permutation nulls (claiming "controlling for X" /
     "partialing out X" / "200 permutation nulls" when the code never loads X,
     never computes residuals, or never runs a permutation/shuffle loop)
  5. Physical sanity & broken holdout checks (e.g., Hubble constant `H0 = 5.16e6`,
     or `~np.isfinite(x)` misused as a holdout split with 0 rows)
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_OBS_CLAIM_RE = re.compile(
    r"\b(?:gaia|dr3|exoplanets?|kepler|tess|ligo|gwosc|gwtc|pantheon|supernov(?:a|ae)|noaa|ndbc|buoys?|"
    r"supercon|uci\s+supercon|cern|lhc|nasa|chime|frbs?|iaea|rcsb|pdb|blackcat|sdss|eht|sgr\s*a\*|m87\*)\b",
    re.I,
)
_REAL_LOADER_TOKENS = (
    "load_catalog",
    "load_gwosc_strain",
    "load_gwtc_events",
    "open_catalog_loader",
    "OPEN_CATALOGS_MANIFEST",
    "GWOSC_STRAIN_MANIFEST",
    "read_csv",
    "loadtxt",
    "h5py.File",
    "bh_v100_platform",
)
_SYNTH_DATA_RE = re.compile(
    r"\b(?:np\.random|random|rng)\.(?:uniform|normal|randn|rand|randint|exponential|lognormal|poisson)\s*\(",
    re.I,
)
_TWO_SAMPLE_TESTS = {"ks_2samp", "ttest_ind", "mannwhitneyu", "wilcoxon", "ranksums", "brunnermunzel"}
_ZERO_NULL_RE = re.compile(
    r"\b(?:ttest_ind|mannwhitneyu|wilcoxon|ks_2samp)\s*\([^)]*(?:np\.zeros_like\s*\(|np\.zeros\s*\(|np\.full\s*\([^,]+,\s*0(?:\.0)?\s*\)|\[\s*0(?:\.0)?\s*\]\s*\*)",
    re.I,
)
_CONTROL_CLAIM_RE = re.compile(
    r"(?:controlling\s+for|partialing\s+out|after\s+controlling\s+for|partial\s+residual|partial\s+correlation)\s+([a-zA-Z_][a-zA-Z0-9_\s-]{1,36})",
    re.I,
)
_PERM_CLAIM_RE = re.compile(
    r"\b(?:\d+\s+permutation\s+null|permutation\s+null|permuting\s+one\s+variable|monte\s+carlo\s+null|time[- ]slide\s+null)\b",
    re.I,
)
_RESIDUAL_CODE_TOKENS = (
    "lstsq",
    "linregress",
    "polyfit",
    "ols",
    "resid",
    "partial",
    "linalg.solve",
    "linalg.pinv",
    "qr(",
    "regression",
    "stratified",
    "strata",
)
_PERM_CODE_TOKENS = (
    "permutation",
    "shuffle",
    "np.roll",
    "resample",
    "bootstrap",
    "rng.choice",
    "random.choice",
)


def _extract_names(node: ast.AST) -> Set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_zero_array_expr(node: ast.AST) -> Optional[str]:
    """Return tag if AST expression constructs an all-zero constant array."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            sub_fn = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
            if sub_fn in {"zeros", "zeros_like"}:
                return f"{sub_fn}(...)"
            if sub_fn == "full" and len(sub.args) >= 2 and isinstance(sub.args[1], ast.Constant) and sub.args[1].value in (0, 0.0):
                return "full(..., 0)"
        elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            for side in (sub.left, sub.right):
                if isinstance(side, ast.List) and len(side.elts) == 1 and isinstance(side.elts[0], ast.Constant) and side.elts[0].value in (0, 0.0):
                    return "[0]*N"
    return None


def _detect_zero_null_ast(tree: ast.AST) -> Optional[str]:
    """Detect two-sample tests comparing against zeros/zeros_like/full(..., 0)/[0]*N directly OR via assigned variable."""
    zero_vars: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tag = _is_zero_array_expr(node.value)
            if tag:
                zero_vars[node.targets[0].id] = tag

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if fn_name not in _TWO_SAMPLE_TESTS:
            continue
        for arg in node.args[:2]:
            direct_tag = _is_zero_array_expr(arg)
            if direct_tag:
                return (
                    f"fake_zero_null_test: `{fn_name}` compares against `{direct_tag}` which fabricates p-values; "
                    "use real permutation, holdout, or physical null controls"
                )
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Name) and sub.id in zero_vars:
                    return (
                        f"fake_zero_null_test: `{fn_name}` compares against `{sub.id}` (assigned to `{zero_vars[sub.id]}`) "
                        "which fabricates p-values; use real permutation, holdout, or physical null controls"
                    )
    return None


_NON_COLUMN_SNAKE_TOKENS = {
    "p_val", "p_value", "p_lee", "t_stat", "t_statistic", "r_xy", "r_s", "z_score", "z_bin",
    "m_sun", "m_c", "m_bh", "m_nu", "m_e", "m_p", "h_0", "t_c", "t_eff", "eta_rad",
    "delta_r", "delta_m", "alpha_13", "r_g", "c_s", "v_s", "e_k", "l_bol",
    "data_first", "open_question", "sec1_out", "sec2_out", "sec3_out", "sec4_out",
    "even_odd", "non_zero", "high_z", "low_z", "mid_z",
}


def _detect_missing_claimed_columns(title_hyp: str, non_import_low: str) -> Optional[str]:
    """Ensure every explicit snake_case catalog column named in title/hypothesis is actually used in code."""
    claimed = []
    for m in re.finditer(r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\b", title_hyp, re.I):
        tok = m.group(1).lower()
        if len(tok) < 5 or tok in _NON_COLUMN_SNAKE_TOKENS:
            continue
        if re.match(r"^[a-z]_\d+$", tok) or re.match(r"^(?:sec|shard|sub)\d+", tok):
            continue
        if tok not in claimed:
            claimed.append(tok)

    missing = [col for col in claimed if col not in non_import_low]
    if missing:
        return (
            f"claimed_columns_missing_from_code: title/hypothesis claims column(s) {', '.join(missing)}, "
            "but experiment_code never loads or computes them"
        )
    return None


def _detect_circular_subgroup_test(tree: ast.AST) -> Optional[str]:
    """Detect slicing a mask via comparisons on variable V, then running a 2-sample test on V[mask] vs V[~mask]."""
    mask_vars: Dict[str, Set[str]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
            val = node.value
            # Direct comparison / boolean mask: mask = (mh < -1.0) & (teff < 5000)
            has_cmp = any(isinstance(sub, ast.Compare) for sub in ast.walk(val))
            if has_cmp:
                src_names = _extract_names(val)
                if src_names:
                    mask_vars[tgt] = src_names
            # Negated mask: baseline = ~metal_poor_cool
            elif isinstance(val, ast.UnaryOp) and isinstance(val.op, (ast.Invert, ast.Not)) and isinstance(val.operand, ast.Name):
                ref = val.operand.id
                if ref in mask_vars:
                    mask_vars[tgt] = set(mask_vars[ref])

    if not mask_vars:
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name not in _TWO_SAMPLE_TESTS or len(node.args) < 2:
            continue

        tested_bases: List[Tuple[str, Set[str]]] = []
        for arg in node.args[:2]:
            if isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name):
                base = arg.value.id
                idx_names = _extract_names(arg.slice)
                # Resolve any mask names in the subscript index
                cut_vars: Set[str] = set()
                for nm in idx_names:
                    if nm in mask_vars:
                        cut_vars |= mask_vars[nm]
                # Also catch inline comparisons inside the subscript: mh[mh < -1.0]
                if any(isinstance(sub, ast.Compare) for sub in ast.walk(arg.slice)):
                    cut_vars |= idx_names
                tested_bases.append((base, cut_vars))

        if len(tested_bases) == 2 and tested_bases[0][0] == tested_bases[1][0]:
            base_var = tested_bases[0][0]
            all_cut_vars = tested_bases[0][1] | tested_bases[1][1]
            if base_var in all_cut_vars:
                return (
                    f"circular_subgroup_test: `{fn_name}` compares `{base_var}` across subgroups defined by "
                    f"thresholding `{base_var}` itself — test an independent outcome variable instead"
                )
    return None


def _detect_broken_holdout_split(code: str, out: str) -> Optional[str]:
    """Catch mistaking `~np.isfinite(x)` for a holdout split (which yields 0 holdout rows)."""
    if re.search(r"even_mask\s*=\s*np\.isfinite\(", code) and re.search(r"~\s*even_mask", code):
        return "broken_holdout_split: `~np.isfinite(...)` selects NaN/Inf rows (0 rows), not a holdout split — use `cat['holdout']`"
    return None


def _detect_hardcoded_aux_literal(code: str) -> Optional[str]:
    """Catch printing a hardcoded numeric literal in `aux=` (e.g., `| aux=-0.874`) instead of a computed variable."""
    # Matches `aux=-0.874` or `aux=0.5` literally inside a string/f-string (NOT `aux={var}` and NOT `aux=PASS`)
    m = re.search(r"\|\s*aux\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?:[\"'\\]|$)", code)
    if m:
        val = m.group(1)
        return (
            f"hardcoded_aux_literal: script hardcodes numeric literal `aux={val}` in print output "
            "instead of computing and formatting a real variable (`aux={val:.6g}`)"
        )
    return None


def _detect_broken_corrcoef_ast(tree: ast.AST) -> Optional[str]:
    """Catch `np.corrcoef([x, y], rowvar=False)` which treats 2 rows as observations (forcing trivial r=1.0)."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if fn != "corrcoef" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, (ast.List, ast.Tuple)) and len(first.elts) == 2:
            for kw in node.keywords:
                if kw.arg == "rowvar" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    return (
                        "broken_corrcoef_rowvar_false: `np.corrcoef([x, y], rowvar=False)` treats 2 variables as observations "
                        "(forcing trivial r=1.0); use default `rowvar=True` or `scipy.stats.pearsonr(x, y)`"
                    )
    return None


def _detect_duplicate_sections_ast(tree: ast.AST) -> Optional[str]:
    """Detect copy-pasted `run_section_1` / `run_section_2` performing the exact same computation twice."""
    sec_bodies: List[Tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and re.match(r"^run_section_\d+$", node.name):
            # Keep only non-print, non-pass statements to compare actual computational AST
            comp_stmts = []
            for st in node.body:
                if isinstance(st, ast.Pass):
                    continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = st.value.func
                    if isinstance(fn, ast.Name) and fn.id == "print":
                        continue
                # Normalize local variable names only slightly? Exact AST dump catches copy-paste;
                # also normalize common `xd`/`x` and `SEC1`/`SEC2` print wrappers already stripped.
                comp_stmts.append(ast.dump(st, include_attributes=False))
            if comp_stmts:
                # Normalize simple single-letter var renames like xd->x, yd->y in AST dump
                sig = ";".join(comp_stmts)
                sig_norm = re.sub(r"id='[a-zA-Z_][a-zA-Z0-9_]*'", "id='VAR'", sig)
                sec_bodies.append((node.name, sig_norm))

    if len(sec_bodies) >= 2:
        seen: Dict[str, str] = {}
        for name, sig in sec_bodies:
            if sig in seen:
                return (
                    f"duplicate_section_computation: `{name}` executes the exact same computation as `{seen[sig]}` "
                    "instead of an independent holdout, control, or model comparison check"
                )
            seen[sig] = name
    return None


def _detect_unphysical_hubble(title_hyp: str, out: str) -> Optional[str]:
    """Catch wildly unphysical Hubble constant fits (e.g., H0 = 5.16e6 km/s/Mpc)."""
    if not re.search(r"\b(?:hubble\s+(?:constant|flow)|h[0₀]\s*[≈=])\b", title_hyp, re.I):
        return None
    for m in re.finditer(r"(?:SEC1_OUT|H0|H_0)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if abs(val) > 500.0 or val <= 0.0:
            return (
                f"unphysical_hubble_constant: measured H0/SEC1_OUT={val:.4g} is outside physical bounds "
                "(expected ~50-100 km/s/Mpc)"
            )
    return None


def check_scientific_validity(
    *,
    code: str,
    out: str = "",
    title: str = "",
    hypothesis: str = "",
    insight: str = "",
    data_first: bool = False,
    strict_claims: bool = True,
) -> Optional[str]:
    """Return a concrete rejection reason string if any validity flaw is detected, else None."""
    code_s = (code or "").strip()
    out_s = (out or "").strip()
    claim_blob = f"{title or ''}\n{hypothesis or ''}\n{insight or ''}"
    c_low = code_s.lower()

    if not code_s:
        return None

    # 1. Zero-null / constant-null statistical fabrication (incl. np.zeros_like!)
    if _ZERO_NULL_RE.search(code_s):
        return (
            "fake_zero_null_test: comparing nonzero values against np.zeros/np.zeros_like/constant-zero array "
            "fabricates p-values; use real permutation, holdout, or physical null controls"
        )

    # 2. Broken holdout split (`~np.isfinite`) & hardcoded `aux=` numeric literals / broken corrcoef
    bh_err = _detect_broken_holdout_split(code_s, out_s)
    if bh_err:
        return bh_err
    aux_err = _detect_hardcoded_aux_literal(code_s)
    if aux_err:
        return aux_err

    # 3. Parse AST for zero-null fabrication, circular subgroup tautology, and duplicate sections
    try:
        tree = ast.parse(code_s)
    except SyntaxError:
        tree = None
    if tree is not None:
        zn_err = _detect_zero_null_ast(tree)
        if zn_err:
            return zn_err
        cc_err = _detect_broken_corrcoef_ast(tree)
        if cc_err:
            return cc_err
        circ_err = _detect_circular_subgroup_test(tree)
        if circ_err:
            return circ_err
        dup_err = _detect_duplicate_sections_ast(tree)
        if dup_err:
            return dup_err

    # 4. Synthetic fake data masquerading as observational catalog analysis
    uses_real_loader = any(tok in code_s for tok in _REAL_LOADER_TOKENS)
    has_synth_rng = bool(_SYNTH_DATA_RE.search(code_s))
    claims_obs = bool(data_first or _OBS_CLAIM_RE.search(f"{title or ''} {hypothesis or ''}"))
    if claims_obs and has_synth_rng and not uses_real_loader:
        return (
            "synthetic_mock_for_observational_claim: script generates fake random data (`np.random.*`) "
            "without loading any real observational catalog (`open_catalog_loader`)"
        )

    # 5. Claimed control variable / partial residual / permutation null must actually exist in non-import code
    if strict_claims:
        hyp_title = f"{title or ''} {hypothesis or ''}"
        non_import_low = "\n".join(
            ln for ln in code_s.splitlines()
            if not re.match(r"^\s*(?:import\s+|from\s+\S+\s+import\s+|#)", ln)
        ).lower()
        ctrl_m = _CONTROL_CLAIM_RE.search(hyp_title)
        if ctrl_m:
            has_resid_math = any(tok in non_import_low for tok in _RESIDUAL_CODE_TOKENS)
            # Extract snake_case identifier if hypothesis named a specific control column (e.g., number_of_elements, teff_gspphot)
            raw_ctrl = ctrl_m.group(1).strip().split(",")[0].split(".")[0].strip()
            ctrl_col_m = re.match(r"^([a-z][a-z0-9_]*_[a-z0-9_]+)\b", raw_ctrl, re.I)
            if ctrl_col_m:
                ctrl_col = ctrl_col_m.group(1).lower()
                if ctrl_col not in non_import_low:
                    return (
                        f"uncomputed_claimed_control: hypothesis claims controlling for `{ctrl_col}`, "
                        f"but `{ctrl_col}` is never loaded or referenced in experiment_code"
                    )
            if not has_resid_math:
                return (
                    f"uncomputed_claimed_control: hypothesis claims partialing/controlling for `{raw_ctrl[:40]}`, "
                    "but code performs no regression residualization or stratification"
                )

        if _PERM_CLAIM_RE.search(hyp_title):
            if not any(tok in non_import_low for tok in _PERM_CODE_TOKENS):
                return (
                    "uncomputed_claimed_permutation_null: hypothesis claims a permutation/Monte Carlo/time-slide null, "
                    "but code contains no permutation, shuffle, or `np.roll` resampling"
                )

        col_err = _detect_missing_claimed_columns(hyp_title, non_import_low)
        if col_err:
            return col_err

    # 6. Physical parameter sanity checks (e.g., Hubble constant fit)
    h0_err = _detect_unphysical_hubble(f"{title or ''} {hypothesis or ''}", out_s)
    if h0_err:
        return h0_err

    return None
