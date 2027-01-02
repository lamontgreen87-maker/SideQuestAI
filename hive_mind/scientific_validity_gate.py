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
    r"(?:controlling\s+for|partialing\s+out|after\s+controlling\s+for|accounting\s+for|adjusted\s+(?:by|for)|holding\s+fixed|holding\s+constant|partial\s+residual|partial\s+correlation)\s+([a-zA-Z_][a-zA-Z0-9_\s-]{1,36})",
    re.I,
)
_PERM_CLAIM_RE = re.compile(
    r"\b(?:\d+\s+permutation\s+nulls?|permutation[- ]nulls?|permuted\s+residuals?|null\s+distribution\s+of\s+permuted|permuting\s+one\s+variable|monte\s+carlo\s+nulls?|time[- ]slide\s+nulls?)\b",
    re.I,
)
_RESIDUAL_CODE_TOKENS = (
    "lstsq",
    "linregress",
    "polyfit",
    "ols",
    "resid",
    "partial",
    "partial_ols_test",
    "power_law_test",
    "spearman_holdout_test",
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
    "partial_ols_test",
    "power_law_test",
    "spearman_holdout_test",
    "sign_asymmetry_test",
    "group_comparison_test",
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
    # Catch host-star scaling claims (`R_star`, `M_star`, `host star`) that accidentally load only planet columns (`pl_*`)
    if re.search(r"\b(?:host[- ]star|r_star|m_star|stellar\s+mass[- ]radius)\b", title_hyp, re.I):
        if "load_catalog('exoplanets'" in non_import_low or 'load_catalog("exoplanets"' in non_import_low:
            has_planet_cols = bool(re.search(r"\bpl_(?:rade|bmasse|orbper|eqt|insol)\b", non_import_low))
            has_star_cols = bool(re.search(r"\bst_(?:rad|mass|teff|lum|met|logg)\b", non_import_low))
            if has_planet_cols and not has_star_cols:
                return (
                    "star_vs_planet_column_mismatch: title/hypothesis claims host-star scaling (R_star/M_star), "
                    "but code loaded planet columns (`pl_*`) without loading any stellar columns (`st_*`)"
                )

    claimed = []
    # Backticked explicit column names (e.g. `delta_r`) are ALWAYS checked even if short/common
    for m in re.finditer(r"`([a-z][a-z0-9]*_[a-z0-9_]+)`", title_hyp, re.I):
        tok = m.group(1).lower()
        if tok not in ("data_first", "open_question") and tok not in claimed:
            claimed.append(tok)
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
    """Catch printing a hardcoded numeric literal in `aux=` (e.g., `| aux=-0.874` or `| aux=-2.598e+03 | VERDICT=...`)."""
    m = re.search(r"\|\s*aux\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?:[\"'\\|\n]|$)", code)
    if m:
        val = m.group(1)
        return (
            f"hardcoded_aux_literal: script hardcodes numeric literal `aux={val}` in print output "
            "instead of computing and formatting a real variable (`aux={val:.6g}`)"
        )
    return None


def _detect_silent_dict_get_fallback(code: str, out: str) -> Optional[str]:
    """Catch `res.get('rho_disc', 0.5)` silently printing its hardcoded fallback constant when stats failed (`ok=False`)."""
    if not code or not out:
        return None
    for lbl in ("SEC1_OUT", "SEC2_OUT", "aux"):
        m_code = re.search(
            rf"{lbl}\s*=\s*\{{[^}}]*\.get\s*\(\s*['\"][^'\"]+['\"]\s*,\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\)",
            code,
        )
        if not m_code:
            continue
        fb_str = m_code.group(1)
        try:
            fb_val = float(fb_str)
        except ValueError:
            continue
        if fb_val == 0.0:
            continue
        m_out = re.search(rf"\b{lbl}\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out)
        if not m_out:
            continue
        try:
            obs_val = float(m_out.group(1))
        except ValueError:
            continue
        if abs(obs_val - fb_val) <= 1e-9:
            return (
                f"silent_dict_get_fallback: `{lbl}={obs_val}` equals hardcoded `.get(..., {fb_str})` fallback "
                "(stats call likely returned `ok=False`); assert `res['ok']` and read keys directly without numeric defaults"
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


_LOADER_FUNC_NAMES = {"load_catalog", "load_gwtc_events", "load_gwosc_strain"}


def _detect_unused_catalog_load_ast(tree: ast.AST) -> Optional[str]:
    """Detect loading a real catalog (`g = load_gwtc_events(...)`) and never actually reading it."""
    scopes: List[List[ast.stmt]] = []
    if isinstance(tree, ast.Module):
        scopes.append(list(tree.body))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(list(node.body))

    for stmts in scopes:
        loaded_vars: Dict[str, str] = {}
        read_vars: Set[str] = set()
        for st in stmts:
            # Skip nested function defs when inspecting outer scope
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for sub in ast.walk(st):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    if isinstance(sub.value, ast.Call):
                        fn = sub.value.func.id if isinstance(sub.value.func, ast.Name) else (sub.value.func.attr if isinstance(sub.value.func, ast.Attribute) else "")
                        if fn in _LOADER_FUNC_NAMES:
                            loaded_vars[sub.targets[0].id] = fn
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    read_vars.add(sub.id)
        for vname, fn in loaded_vars.items():
            if vname not in read_vars:
                return (
                    f"unused_catalog_load: `{vname} = {fn}(...)` loads real data but never uses `{vname}` "
                    "in any computation — compute directly on the loaded catalog arrays"
                )
    return None


_DEFINITIONAL_TAUTOLOGY_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("dm_fitb", "dm_exc_ne2001", "CHIME/FRB `dm_exc_ne2001` is definitionally `dm_fitb - dm_gal_ne2001`"),
    ("dm_fitb", "dm_exc_ymw16", "CHIME/FRB `dm_exc_ymw16` is definitionally `dm_fitb - dm_gal_ymw16`"),
    ("dm_exc_ne2001", "dm_exc_ymw16", "CHIME/FRB `dm_exc_ne2001` and `dm_exc_ymw16` are two Galactic subtractions of the same `dm_fitb`"),
    ("zhd", "zhel", "Pantheon+ `zhd` and `zhel` are Hubble-diagram vs heliocentric redshifts of the exact same supernova"),
    ("energy_1e10j", "impact_e_kt", "NASA CNEOS Fireball `impact_e_kt` is definitionally computed from `energy_1e10j` via Brown et al.'s power-law formula"),
    ("mass_1_source", "final_mass_source", "GWTC `final_mass_source` is definitionally `mass_1_source + mass_2_source - E_rad` (mass conservation)"),
    ("mass_2_source", "final_mass_source", "GWTC `final_mass_source` is definitionally `mass_1_source + mass_2_source - E_rad` (mass conservation)"),
    ("chirp_mass_source", "final_mass_source", "GWTC `final_mass_source` and `chirp_mass_source` are algebraic functions of the same binary masses `m1, m2`"),
    ("total_mass_source", "final_mass_source", "GWTC `final_mass_source` is definitionally `total_mass_source - E_rad` (~95% of total mass)"),
)


def _detect_sign_contradiction(title_hyp: str, code: str, out: str) -> Optional[str]:
    """Catch directional correlation claims (`increases with` / `positively correlates`) contradicted by opposite-sign SEC_OUT."""
    c_low = code.lower()
    if not any(tok in c_low for tok in ("spearmanr", "pearsonr", "corrcoef")):
        return None
    claims_pos = bool(re.search(r"\b(?:increases\s+(?:linearly\s+)?with|positively\s+correlates?|positive\s+(?:spearman|pearson|rank)?\s*correlation)\b", title_hyp, re.I))
    claims_neg = bool(re.search(r"\b(?:decreases\s+(?:linearly\s+)?with|negatively\s+correlates?|negative\s+(?:spearman|pearson|rank)?\s*correlation)\b", title_hyp, re.I))
    if claims_pos == claims_neg:
        return None
    sec_vals: List[float] = []
    for m in re.finditer(r"SEC\d+_OUT\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out):
        try:
            v = float(m.group(1))
            if -1.0 <= v <= 1.0:
                sec_vals.append(v)
        except ValueError:
            continue
    if not sec_vals:
        return None
    if claims_pos and all(v < -0.05 for v in sec_vals):
        return (
            f"sign_contradiction_with_claim: title/hypothesis claims positive/increasing correlation, "
            f"but measured correlation output is negative ({sec_vals[0]:.4g})"
        )
    if claims_neg and all(v > 0.05 for v in sec_vals):
        return (
            f"sign_contradiction_with_claim: title/hypothesis claims negative/decreasing correlation, "
            f"but measured correlation output is positive ({sec_vals[0]:.4g})"
        )
    return None


def _detect_unprinted_holdout_claim(title_hyp: str, code: str, out: str) -> Optional[str]:
    """Catch claims of 'Holdout Replication' where `holdout` is never used or both sections print identical discovery values."""
    if not re.search(r"\bholdout\b", title_hyp, re.I):
        return None
    c_low = code.lower()
    if "cat['discovery']" not in c_low and 'cat["discovery"]' not in c_low:
        return None
    if "holdout" not in c_low:
        return "uncomputed_claimed_holdout: title/hypothesis claims holdout replication, but code never loads `cat['holdout']`"
    # Check if SEC_OUT/SEC1_OUT and SEC2_OUT printed the exact same non-trivial float (e.g. both printed discovery!)
    m1 = re.search(r"SEC1?_OUT\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out)
    m2 = re.search(r"SEC2_OUT\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out)
    if m1 and m2 and m1.group(1) == m2.group(1):
        try:
            v = float(m1.group(1))
        except ValueError:
            v = 0.0
        if abs(v) > 1e-9 and abs(v - 1.0) > 1e-9:
            return (
                f"duplicate_discovery_instead_of_holdout: title/hypothesis claims holdout replication, "
                f"but Section 1 and Section 2 printed identical value `{m1.group(1)}` (discovery evaluated twice)"
            )
    return None


def _detect_null_pvalue_contradiction(title_hyp: str, code: str, out: str) -> Optional[str]:
    """Catch claims of statistical significance (`p < 0.01`, `significantly different`, `deviates significantly`, `VERDICT=CONFIRMED`) contradicted by p > 0.05."""
    claims_sig = bool(
        re.search(
            r"\b(?:p\s*<\s*0?\.\d+|statistically\s+significant|significantly\s+(?:different|higher|lower|greater|stronger|correlates?)|(?:correlates?|deviates?|differs?|exceeds?)\s+significantly|at\s+9[59]%\s+confidence|exceed(?:s|ing)?\s+the\s+null\s+baseline)\b",
            title_hyp,
            re.I,
        )
        or "VERDICT=CONFIRMED" in out
    )
    if not claims_sig:
        return None
    pvals: List[float] = []
    # Explicit `(p=6.4799e-01)` or `p_val=0.708` or `p-value=0.65` in stdout
    for m in re.finditer(r"(?:\bp(?:_?val(?:ue)?|-?value)?\s*=\s*)([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out, re.I):
        try:
            pv = float(m.group(1))
            if 0.0 <= pv <= 1.0:
                pvals.append(pv)
        except ValueError:
            continue
    # Only treat `aux=<num>` as a p-value when the script explicitly formatted a p-value variable into `aux={p...}`
    if re.search(r"aux\s*=\s*\{[^}]*\bp(?:_?val|val|value|erm)?\w*", code, re.I):
        for m in re.finditer(r"\|\s*aux\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out):
            try:
                pv = float(m.group(1))
                if 0.0 <= pv <= 1.0:
                    pvals.append(pv)
            except ValueError:
                continue
    if pvals and all(pv > 0.05 for pv in pvals):
        return (
            f"null_pvalue_contradicts_significance_claim: claim/verdict asserts statistical significance, "
            f"but all measured p-values are non-significant ({', '.join(f'{p:.4g}' for p in pvals[:3])} > 0.05)"
        )
    return None


def _is_pure_random_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
    return fn in {"rand", "randn", "normal", "uniform", "randint", "random"}


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_literal(node.operand)
    return False


def _is_hardcoded_small_num_list(node: ast.AST, max_len: int = 10) -> bool:
    """True if AST node is a small hardcoded list/tuple of numeric literals (or list of such lists)."""
    if isinstance(node, ast.Call):
        fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
        if fn in {"array", "asarray"} and node.args:
            return _is_hardcoded_small_num_list(node.args[0], max_len=max_len)
        return False
    if isinstance(node, (ast.List, ast.Tuple)) and 1 <= len(node.elts) <= max_len:
        if all(_is_numeric_literal(e) for e in node.elts):
            return True
        if all(isinstance(e, (ast.List, ast.Tuple)) and 1 <= len(e.elts) <= max_len and all(_is_numeric_literal(sub) for sub in e.elts) for e in node.elts):
            return True
    return False


_ALL_STAT_TESTS = _TWO_SAMPLE_TESTS | {"ttest_1samp", "spearmanr", "pearsonr"}


def _detect_hardcoded_toy_stat_test_ast(tree: ast.AST) -> Optional[str]:
    """Catch statistical tests (`ttest_1samp`, `ttest_ind`, etc.) run on small hardcoded toy number lists (e.g. `[0.8, 0.75, 0.9]`)."""
    toy_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_hardcoded_small_num_list(node.value):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    toy_vars.add(tgt.id)

    def _is_toy_arg(arg: ast.AST) -> bool:
        if _is_hardcoded_small_num_list(arg):
            return True
        if isinstance(arg, ast.Name) and arg.id in toy_vars:
            return True
        if isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name) and arg.value.id in toy_vars:
            return True
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if fn not in _ALL_STAT_TESTS or not node.args:
            continue
        if any(_is_toy_arg(a) for a in node.args[:2]):
            return (
                f"hardcoded_toy_stat_test: `{fn}` is called on a small hardcoded literal list of numbers "
                "instead of real observational or simulated arrays"
            )
    return None


def _detect_random_vs_random_test_ast(tree: ast.AST, uses_real_loader: bool) -> Optional[str]:
    """Catch fake `ttest_ind(np.random.rand(10), np.random.rand(10))` comparing two pure RNG draws with no data/model."""
    if uses_real_loader:
        return None
    rng_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_pure_random_call(node.value):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    rng_vars.add(tgt.id)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if fn not in _TWO_SAMPLE_TESTS or len(node.args) < 2:
            continue
        a0, a1 = node.args[0], node.args[1]
        is_rng0 = _is_pure_random_call(a0) or (isinstance(a0, ast.Name) and a0.id in rng_vars)
        is_rng1 = _is_pure_random_call(a1) or (isinstance(a1, ast.Name) and a1.id in rng_vars)
        if is_rng0 and is_rng1:
            return (
                f"fake_random_vs_random_test: `{fn}` compares two raw `np.random.*` noise draws "
                "with no real catalog or physical model"
            )
    return None


def _detect_definitional_tautology(code: str, claim_blob: str) -> Optional[str]:
    """Catch trivial correlations between two columns that are algebraically the same quantity (X vs X - small_model)."""
    c_low = code.lower()
    if not any(tok in c_low for tok in ("spearmanr", "pearsonr", "corrcoef", "linregress")):
        return None
    for col_a, col_b, why in _DEFINITIONAL_TAUTOLOGY_PAIRS:
        if col_a in c_low and col_b in c_low:
            # Allow if the script explicitly tests the DIFFERENCE (e.g., Galactic model discrepancy) against an independent 3rd variable
            has_diff_analysis = bool(
                re.search(rf"{col_a}\s*-\s*{col_b}|{col_b}\s*-\s*{col_a}", c_low)
                and any(indep in c_low for indep in ("width_fitb", "flux", "fluence", "snr", "scat_time", "sp_idx", "b_gal", "gb", "gl", "mu_sh0es", "m_b_corr"))
            )
            if not has_diff_analysis:
                return f"definitional_catalog_tautology: {why} — correlating them yields trivial r~1 without physical novelty"
    return None


def _detect_duplicate_sections_ast(tree: ast.AST) -> Optional[str]:
    """Detect copy-pasted `run_section_1` / `run_section_2` performing the exact same computation twice."""
    sec_bodies: List[Tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and re.match(r"^run_section_\d+$", node.name):
            # Keep only non-print, non-pass, non-import statements to compare actual computational AST
            comp_stmts = []
            for st in node.body:
                if isinstance(st, (ast.Pass, ast.Import, ast.ImportFrom, ast.Assert)):
                    continue
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    fn = st.value.func
                    if isinstance(fn, ast.Name) and fn.id == "print":
                        continue
                comp_stmts.append(ast.dump(st, include_attributes=False))
            if comp_stmts:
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


def _detect_unused_loaded_control_ast(tree: ast.AST, hyp_title: str) -> Optional[str]:
    """Catch claims of controlling/adjusting for a 3rd column when `load_catalog` loads 3+ columns but code only accesses <=2."""
    if not _CONTROL_CLAIM_RE.search(hyp_title or ""):
        return None
    loaded_cols: List[str] = []
    load_nodes: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if fn == "load_catalog" and len(node.args) >= 2 and isinstance(node.args[1], (ast.List, ast.Tuple)):
                load_nodes.add(id(node))
                for elt in node.args[1].elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value not in loaded_cols:
                        loaded_cols.append(elt.value)
    if len(loaded_cols) < 3:
        return None
    # Collect string constants used OUTSIDE load_catalog(...) calls
    outside_strs: Set[str] = set()
    def _walk_outside(n: ast.AST) -> None:
        if id(n) in load_nodes:
            return
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            outside_strs.add(n.value)
        for ch in ast.iter_child_nodes(n):
            _walk_outside(ch)
    _walk_outside(tree)
    used_cols = [c for c in loaded_cols if c in outside_strs]
    if len(used_cols) < 3:
        unused = [c for c in loaded_cols if c not in outside_strs]
        return (
            f"unused_control_variable: hypothesis claims controlling/adjusting for a covariate and loaded "
            f"{loaded_cols}, but never accessed `{unused[0]}` outside `load_catalog(...)` (only used {used_cols})"
        )
    return None


def _detect_self_subtraction_ast(tree: ast.AST) -> Optional[str]:
    """Catch trivial self-subtraction tautologies `expr - expr` on non-trivial expressions."""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            if isinstance(node.left, (ast.BinOp, ast.Call)) and ast.dump(node.left, include_attributes=False) == ast.dump(node.right, include_attributes=False):
                return (
                    "self_subtraction_tautology: script subtracts an expression from itself (`X - X == 0`), "
                    "producing a guaranteed zero residual instead of comparing two distinct quantities"
                )
    return None


def _detect_1d_order_permutation_control_ast(tree: ast.AST) -> Optional[str]:
    """Catch broken 1D order-permutation controls where `perm = rng.permutation(x)` is only
    threshold-counted or reduced via order-invariant aggregates (`mean`, `sum`, `std`, `median`,
    `var`, `min`, `max`) — including through elementwise scalar formulas `f(perm)`.
    """
    perm_vars: Set[str] = set()
    scalar_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
            val = node.value
            if isinstance(val, ast.Constant) and isinstance(val.value, (int, float)):
                scalar_vars.add(tgt)
            elif isinstance(val, ast.UnaryOp) and isinstance(val.operand, ast.Constant) and isinstance(val.operand.value, (int, float)):
                scalar_vars.add(tgt)
            elif isinstance(val, ast.Call):
                fn = val.func.attr if isinstance(val.func, ast.Attribute) else (val.func.id if isinstance(val.func, ast.Name) else "")
                if fn == "permutation" and len(val.args) == 1:
                    perm_vars.add(tgt)
    if not perm_vars:
        return None

    _ORDER_INVARIANT_FUNCS = frozenset({"mean", "sum", "std", "var", "median", "min", "max", "amin", "amax", "nanmean", "nansum", "nanstd", "nanmedian"})
    _SAFE_MOD_NAMES = frozenset({"np", "numpy", "math", "abs", "float", "int"})

    for pv in perm_vars:
        # Propagate variables computed strictly as elementwise scalar functions of `pv`
        chain_vars: Set[str] = {pv}
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    tgt = node.targets[0].id
                    if tgt in chain_vars:
                        continue
                    rhs_names = _extract_names(node.value)
                    if not (rhs_names & chain_vars):
                        continue
                    # Do not propagate if RHS reduces via order-invariant agg or combines with non-scalar arrays
                    is_agg_call = (
                        isinstance(node.value, ast.Call)
                        and (
                            (isinstance(node.value.func, ast.Attribute) and node.value.func.attr in _ORDER_INVARIANT_FUNCS)
                            or (isinstance(node.value.func, ast.Name) and node.value.func.id in _ORDER_INVARIANT_FUNCS)
                        )
                    )
                    if is_agg_call:
                        continue
                    other_names = rhs_names - chain_vars - scalar_vars - _SAFE_MOD_NAMES
                    if not other_names:
                        chain_vars.add(tgt)
                        changed = True

        has_threshold_count = False
        has_order_invariant_agg = False
        has_paired_or_slice_use = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and (chain_vars & _extract_names(node)):
                if any(isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for op in node.ops):
                    has_threshold_count = True
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in chain_vars:
                has_paired_or_slice_use = True
            if isinstance(node, ast.Call):
                fn_name = (
                    node.func.attr if isinstance(node.func, ast.Attribute)
                    else (node.func.id if isinstance(node.func, ast.Name) else "")
                )
                # Method form `arr.mean()` or function form `np.mean(arr)`
                if fn_name in _ORDER_INVARIANT_FUNCS:
                    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in chain_vars:
                        has_order_invariant_agg = True
                    elif len(node.args) == 1 and (chain_vars & _extract_names(node.args[0])):
                        has_order_invariant_agg = True
                if len(node.args) >= 2:
                    arg_names = [_extract_names(a) for a in node.args[:2]]
                    a0_in = bool(chain_vars & arg_names[0])
                    a1_in = bool(chain_vars & arg_names[1])
                    if (a0_in and not a1_in) or (a1_in and not a0_in):
                        has_paired_or_slice_use = True
        if (has_threshold_count or has_order_invariant_agg) and not has_paired_or_slice_use:
            return (
                f"broken_1d_order_permutation_control: `{pv} = permutation(...)` only reorders a 1D array, "
                "which leaves threshold counts and order-invariant aggregates (`mean`/`sum`/`std`/`median` of elementwise functions) "
                "100% invariant; permute one variable against a second paired observable or use sign-flipping / `sci_stats_kit`"
            )
    return None


def _detect_invalid_pvalue_out_of_bounds(claim_blob: str, out: str) -> Optional[str]:
    """Catch impossible reported p-values outside [0, 1] (e.g., `p_val=2.8e+07` from printing std dev as p_val)."""
    blob = f"{claim_blob or ''}\n{out or ''}"
    for m in re.finditer(
        r"\b(?:p_val(?:ue)?|p-value|pval)\s*(?:=|:)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        blob,
        re.I,
    ):
        try:
            pv = float(m.group(1))
        except ValueError:
            continue
        if pv < 0.0 or pv > 1.0001:
            return (
                f"invalid_pvalue_out_of_bounds: reported `{m.group(0)}` is outside valid probability bounds [0, 1] "
                "(likely printed a non-p-value quantity such as std dev or test statistic as p_val)"
            )
    return None


def _detect_confirmed_with_nonsignificant_p(code: str, insight: str, out: str) -> Optional[str]:
    """Catch false `VERDICT=CONFIRMED` or 'significantly different' claims when printed p-value is non-significant (>= 0.05)."""
    verdict_blob = f"{insight or ''}\n{out or ''}"
    claims_confirmed = bool(re.search(r"\bVERDICT\s*=\s*CONFIRMED\b", verdict_blob, re.I))
    claims_sig_prose = bool(
        re.search(
            r"\b(?:statistically\s+significant(?:ly)?|significantly\s+(?:different|higher|lower|greater|beats|outperforms|correlated|exceeds))\b",
            insight or "",
            re.I,
        )
        and not re.search(r"\b(?:not|no|never|fails?\s+to\s+be|insignificant)\s+(?:statistically\s+)?significant", insight or "", re.I)
    )
    if not (claims_confirmed or claims_sig_prose):
        return None
    if re.search(r"\bVERDICT\s*=\s*(?:HONEST_NULL|REFUTED)\b", verdict_blob, re.I):
        return None
    # 1. Explicit printed p / p_val / p_disc / p_hold >= 0.05
    for m in re.finditer(
        r"(?<![a-z_])(?:p_val(?:ue)?|p-value|pval|p_disc|p_hold|p)\s*(?:=|:)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        verdict_blob,
        re.I,
    ):
        try:
            pv = float(m.group(1))
        except ValueError:
            continue
        if 0.05 <= pv <= 1.0:
            return (
                f"confirmed_with_nonsignificant_p: claimed VERDICT=CONFIRMED despite non-significant "
                f"`{m.group(0)}` (>= 0.05); should be VERDICT=HONEST_NULL"
            )
    # 2. Code explicitly prints a p_val variable as SEC1_OUT / SEC2_OUT / aux (replays f97f933c & c5d1209d)
    for sec_lbl in ("SEC1_OUT", "SEC2_OUT", "aux"):
        if re.search(rf"{sec_lbl}\s*=\s*\{{[^}}]*(?:p_?val|pval|p_disc|p_hold|p_perm|p_circ)", code or "", re.I):
            m_sec = re.search(rf"\b{sec_lbl}\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", verdict_blob)
            if m_sec:
                try:
                    pv = float(m_sec.group(1))
                except ValueError:
                    continue
                if 0.05 <= pv <= 1.0:
                    return (
                        f"confirmed_with_nonsignificant_p: claimed VERDICT=CONFIRMED while {sec_lbl}={pv:.4g} "
                        "(printed from p_val) is >= 0.05; should be VERDICT=HONEST_NULL"
                    )
    return None


def _detect_unphysical_hubble(title_hyp: str, out: str) -> Optional[str]:
    """Catch wildly unphysical Hubble constant fits (e.g., H0 = 0.0596 or H0 = 5.16e6 km/s/Mpc)."""
    if not re.search(r"\b(?:hubble\s+(?:constant|flow)|standard\s+siren|h[0₀]\s*[≈=~]|h_0\s*[≈=~])\b", title_hyp, re.I):
        return None
    for m in re.finditer(r"(?:SEC\d+_OUT|H0|H_0)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", out):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if val < 20.0 or val > 200.0:
            return (
                f"unphysical_hubble_constant: measured H0/SEC_OUT={val:.4g} is outside physical bounds "
                "(expected ~50-100 km/s/Mpc; check km/s vs m/s units!)"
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

    # 0. Placeholder / boilerplate comments ("replace with actual paper equations", "# placeholder", "# dummy data")
    if re.search(
        r"#[^\n]*(?:replace\s+with\s+actual|placeholder\s+(?:code|data|calc|equation)|dummy\s+data|fake\s+data|mock\s+data)",
        code_s,
        re.I,
    ):
        return (
            "placeholder_boilerplate_code: script contains unimplemented placeholder comment "
            "(e.g. `replace with actual ...` / `placeholder`) instead of a real calculation"
        )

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
    fb_err = _detect_silent_dict_get_fallback(code_s, out_s)
    if fb_err:
        return fb_err

    # 3. Parse AST for zero-null fabrication, circular subgroup tautology, and duplicate sections
    try:
        tree = ast.parse(code_s)
    except SyntaxError:
        tree = None
    non_import_exec = "\n".join(
        ln for ln in code_s.splitlines()
        if not re.match(r"^\s*(?:import\s+|from\s+\S+\s+import\s+|#)", ln)
    )
    uses_real_loader = any(
        tok in non_import_exec
        for tok in (
            "load_catalog(",
            "load_gwosc_strain(",
            "load_gwtc_events(",
            "OPEN_CATALOGS_MANIFEST",
            "GWOSC_STRAIN_MANIFEST",
            "read_csv(",
            "loadtxt(",
            "h5py.File(",
            "bh_v100_platform",
        )
    )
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
        unused_err = _detect_unused_catalog_load_ast(tree)
        if unused_err:
            return unused_err
        dup_err = _detect_duplicate_sections_ast(tree)
        if dup_err:
            return dup_err
        rvr_err = _detect_random_vs_random_test_ast(tree, uses_real_loader)
        if rvr_err:
            return rvr_err
        toy_err = _detect_hardcoded_toy_stat_test_ast(tree)
        if toy_err:
            return toy_err
        self_sub_err = _detect_self_subtraction_ast(tree)
        if self_sub_err:
            return self_sub_err
        perm1d_err = _detect_1d_order_permutation_control_ast(tree)
        if perm1d_err:
            return perm1d_err
        if strict_claims:
            unused_ctrl_err = _detect_unused_loaded_control_ast(tree, f"{title or ''} {hypothesis or ''}")
            if unused_ctrl_err:
                return unused_ctrl_err

    # 3b. Definitional catalog tautology pairs (e.g., CHIME dm_fitb vs dm_exc_ne2001)
    taut_err = _detect_definitional_tautology(code_s, claim_blob)
    if taut_err:
        return taut_err

    # 4. Synthetic fake data masquerading as observational catalog analysis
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
            # If every `load_catalog(..., [col1, col2])` call only loads <=2 columns, a 3rd control variable was never loaded!
            lc_lists = re.findall(r"load_catalog\s*\([^,]+,\s*\[([^\]]+)\]", code_s)
            if lc_lists and all(len([c for c in lst.split(",") if c.strip()]) <= 2 for lst in lc_lists):
                return (
                    f"uncomputed_claimed_control: hypothesis claims controlling/accounting for `{raw_ctrl[:40]}`, "
                    "but `load_catalog` only loads 2 columns with no 3rd control variable"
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

        sign_err = _detect_sign_contradiction(hyp_title, code_s, out_s)
        if sign_err:
            return sign_err

        hold_err = _detect_unprinted_holdout_claim(hyp_title, code_s, out_s)
        if hold_err:
            return hold_err

        null_p_err = _detect_null_pvalue_contradiction(hyp_title, code_s, out_s)
        if null_p_err:
            return null_p_err

    # 6. Physical & statistical sanity checks (impossible p-value > 1, false CONFIRMED on p >= 0.05, unphysical H0)
    pv_err = _detect_invalid_pvalue_out_of_bounds(claim_blob, out_s)
    if pv_err:
        return pv_err
    ns_err = _detect_confirmed_with_nonsignificant_p(code_s, insight, out_s)
    if ns_err:
        return ns_err
    h0_err = _detect_unphysical_hubble(f"{title or ''} {hypothesis or ''}", out_s)
    if h0_err:
        return h0_err

    return None
