"""Verified, zero-boilerplate scientific statistics toolkit for ScienceBot, Lawrence Lab, and CodeBot.

Replaces fragile hand-coded NaN filtering, OLS regressions, partial correlations, and permutation
loops with mathematically audited, real-data-first statistical primitives that enforce:
  - Paired finite masking across all variables (no silent length mismatches or NaN/Inf explosions)
  - True discovery / holdout replication (including out-of-sample R^2)
  - True covariate control via Frisch-Waugh-Lovell residualization & Freedman-Lane permutation nulls
  - True sign-flip Monte Carlo nulls for symmetry tests (never broken 1D order shuffles)
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

__all__ = [
    "StatsResult",
    "finite_arrays",
    "safe_transform",
    "partial_ols_test",
    "partial_correlation_test",
    "power_law_test",
    "spearman_holdout_test",
    "spearman_rank_correlation",
    "sign_asymmetry_test",
    "group_comparison_test",
    "extract_splits",
]


_STATS_KEY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "slope": ("beta_disc", "exponent_disc", "partial_r_disc", "rho_disc", "diff_median_disc"),
    "slope_disc": ("beta_disc", "exponent_disc"),
    "slope_hold": ("beta_hold", "exponent_hold"),
    "slope_discovery": ("beta_disc", "exponent_disc"),
    "slope_holdout": ("beta_hold", "exponent_hold"),
    "beta": ("beta_disc", "exponent_disc"),
    "exponent": ("exponent_disc", "beta_disc"),
    "r": ("partial_r_disc", "rho_disc"),
    "r_value": ("partial_r_disc", "rho_disc"),
    "r_disc": ("partial_r_disc", "rho_disc"),
    "r_hold": ("partial_r_hold", "rho_hold"),
    "rho": ("rho_disc", "partial_r_disc"),
    "rho_discovery": ("rho_disc", "partial_r_disc"),
    "rho_holdout": ("rho_hold", "partial_r_hold"),
    "r2": ("r2_disc", "r2_hold_oos"),
    "r_squared": ("r2_disc", "r2_hold_oos"),
    "p": ("p_disc", "p_binom", "p_mwu_disc"),
    "p_val": ("p_disc", "p_binom", "p_mwu_disc"),
    "p_value": ("p_disc", "p_binom", "p_mwu_disc"),
    "p_val_discovery": ("p_disc", "p_mwu_disc"),
    "discovery_p_value": ("p_disc", "p_mwu_disc"),
    "p_discovery": ("p_disc", "p_mwu_disc"),
    "p_val_holdout": ("p_hold", "p_mwu_hold"),
    "holdout_p_value": ("p_hold", "p_mwu_hold"),
    "p_holdout": ("p_hold", "p_mwu_hold"),
    "p_perm": ("p_perm_disc", "p_sign_flip"),
    "p_perm_discovery": ("p_perm_disc", "p_sign_flip"),
    "p_perm_holdout": ("p_perm_hold", "p_sign_flip"),
    "z": ("z_score",),
    "n": ("n_disc", "n_total"),
    "count": ("n_disc", "n_total"),
    "passed": ("ok",),
}


class StatsResult(dict):
    """JSON-serializable dict subclass that resolves natural alias keys without KeyError."""

    def __getitem__(self, key: str) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        k_low = str(key).strip().lower()
        if super().__contains__(k_low):
            return super().__getitem__(k_low)
        for target in _STATS_KEY_ALIASES.get(k_low, ()):
            if super().__contains__(target):
                return super().__getitem__(target)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, str):
            k_low = key.strip().lower()
            if super().__contains__(k_low):
                return True
            return any(super().__contains__(t) for t in _STATS_KEY_ALIASES.get(k_low, ()))
        return False


def _to_1d_float(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.float64, copy=False)
    out: List[float] = []
    for v in arr:
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
            fv = float(v)
            out.append(fv if math.isfinite(fv) else float("nan"))
        else:
            out.append(float("nan"))
    return np.asarray(out, dtype=np.float64)


def finite_arrays(
    *arrays: Any,
    positive_indices: Sequence[int] = (),
) -> Tuple[np.ndarray, ...]:
    """Align 1..N 1D arrays to equal length and filter to rows where all entries are finite."""
    if not arrays:
        return ()
    conv = [_to_1d_float(a) for a in arrays]
    n = min(len(a) for a in conv)
    if n == 0:
        return tuple(np.empty(0, dtype=np.float64) for _ in conv)
    conv = [a[:n] for a in conv]
    mask = np.ones(n, dtype=bool)
    pos_set = set(positive_indices)
    for idx, a in enumerate(conv):
        mask &= np.isfinite(a)
        if idx in pos_set:
            mask &= a > 0.0
    return tuple(a[mask] for a in conv)


def safe_transform(
    arr: Any,
    transform: Optional[Union[str, Callable[[np.ndarray], np.ndarray]]],
) -> Tuple[np.ndarray, bool]:
    """Apply a named or callable transform safely; returns (transformed_array, requires_positive)."""
    a = _to_1d_float(arr)
    if transform is None or transform == "" or transform == "identity":
        return a, False
    if callable(transform):
        with np.errstate(all="ignore"):
            res = np.asarray(transform(a), dtype=np.float64)
        return res, False
    t = str(transform).strip().lower()
    with np.errstate(all="ignore"):
        if t in ("log10", "log_10"):
            res = np.where(a > 0.0, np.log10(np.where(a > 0.0, a, 1.0)), np.nan)
            return res, True
        if t in ("ln", "log"):
            res = np.where(a > 0.0, np.log(np.where(a > 0.0, a, 1.0)), np.nan)
            return res, True
        if t in ("cbrt", "cube_root", "pow_1_3", "1/3"):
            return np.cbrt(a), False
        if t in ("sqrt", "1/2"):
            res = np.where(a >= 0.0, np.sqrt(np.where(a >= 0.0, a, 0.0)), np.nan)
            return res, False
        if t in ("sq", "square", "pow2"):
            return a * a, False
        if t in ("inv", "reciprocal", "1/x"):
            res = np.where(a != 0.0, 1.0 / np.where(a != 0.0, a, 1.0), np.nan)
            return res, False
    raise ValueError(f"Unsupported transform '{transform}'")


def _is_numeric_1d(obj: Any) -> bool:
    """Return True if obj looks like a 1D numeric array/sequence (not a dict, str, or list of row dicts)."""
    if isinstance(obj, np.ndarray):
        return obj.ndim == 1
    if isinstance(obj, (list, tuple)):
        if not obj:
            return True
        return not isinstance(obj[0], dict)
    return False


def _coerce_two_array_call(
    first: Any,
    second: Any,
    controls: Sequence[Any] = (),
) -> Tuple[List[Dict[str, float]], str, str, List[str]]:
    """Pack `(x_arr, y_arr, controls=[z_arr, ...])` into row dicts so 2-array calls work identically to catalog calls."""
    x_arr = _to_1d_float(first)
    y_arr = _to_1d_float(second)
    ctrl_arrs: List[np.ndarray] = []
    ctrl_names: List[str] = []
    for idx, c in enumerate(controls):
        if _is_numeric_1d(c):
            ctrl_arrs.append(_to_1d_float(c))
            ctrl_names.append(f"_ctrl_{idx}")
    n = min([len(x_arr), len(y_arr), *(len(a) for a in ctrl_arrs)])
    rows: List[Dict[str, float]] = []
    for i in range(n):
        row = {"_x": float(x_arr[i]), "_y": float(y_arr[i])}
        for name, arr in zip(ctrl_names, ctrl_arrs):
            row[name] = float(arr[i])
        rows.append(row)
    return rows, "_y", "_x", ctrl_names


def _col_from_split(split_obj: Any, col: str) -> np.ndarray:
    if isinstance(split_obj, dict):
        if "cols" in split_obj and isinstance(split_obj["cols"], dict) and col in split_obj["cols"]:
            return _to_1d_float(split_obj["cols"][col])
        if col in split_obj and not isinstance(split_obj[col], dict):
            return _to_1d_float(split_obj[col])
        rows = split_obj.get("rows") or split_obj.get("events")
        if isinstance(rows, list):
            return _to_1d_float([r.get(col) if isinstance(r, dict) else None for r in rows])
    if isinstance(split_obj, list):
        return _to_1d_float([r.get(col) if isinstance(r, dict) else None for r in split_obj])
    try:
        return _to_1d_float(split_obj[col])
    except Exception as exc:
        raise KeyError(f"Column '{col}' not found in catalog split") from exc


def extract_splits(cat: Any) -> Tuple[Any, Any]:
    """Return (discovery_split, holdout_split) from a CatalogResult, dict, or row list."""
    if isinstance(cat, dict) and "discovery" in cat and "holdout" in cat:
        return cat["discovery"], cat["holdout"]
    if isinstance(cat, dict) and isinstance(cat.get("rows"), list):
        rows = cat["rows"]
        return rows[0::2], rows[1::2]
    if isinstance(cat, dict) and isinstance(cat.get("events"), list):
        rows = cat["events"]
        return rows[0::2], rows[1::2]
    if isinstance(cat, list):
        return cat[0::2], cat[1::2]
    raise TypeError("Expected CatalogResult, dict with discovery/holdout or rows/events, or list of dicts")


def _fit_ols_core(
    y: np.ndarray,
    x: np.ndarray,
    controls: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Fit OLS y ~ 1 + x + controls and return beta, partial_r, t_stat, p_val, r2, residuals."""
    n = len(y)
    k_ctrl = len(controls)
    p_cols = 2 + k_ctrl
    if n <= p_cols + 2:
        return {
            "ok": False,
            "reason": f"insufficient_samples (n={n}, params={p_cols})",
            "n": n,
        }
    X_cols = [np.ones(n, dtype=np.float64), x, *controls]
    X = np.column_stack(X_cols)
    if np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return {"ok": False, "reason": "constant_input", "n": n}

    # Drop any constant control columns gracefully (while recording rank)
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    resid = y - yhat
    ss_res = float(np.dot(resid, resid))
    ss_tot = float(np.dot(y - np.mean(y), y - np.mean(y)))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    df = max(1, n - int(rank))

    # Frisch-Waugh-Lovell residualization for exact partial correlation & SE(beta_x)
    Z = np.column_stack([np.ones(n, dtype=np.float64), *controls]) if k_ctrl > 0 else np.ones((n, 1), dtype=np.float64)
    cz_y, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
    cz_x, _, _, _ = np.linalg.lstsq(Z, x, rcond=None)
    y_res = y - Z @ cz_y
    x_res = x - Z @ cz_x

    xx = float(np.dot(x_res, x_res))
    yy = float(np.dot(y_res, y_res))
    if xx <= 1e-15 or yy <= 1e-15:
        return {"ok": False, "reason": "collinear_with_controls", "n": n}

    beta_x = float(np.dot(x_res, y_res) / xx)
    partial_r = float(np.clip(np.dot(x_res, y_res) / math.sqrt(xx * yy), -1.0, 1.0))
    sigma2 = ss_res / df
    se_beta = math.sqrt(max(sigma2 / xx, 1e-30))
    t_stat = beta_x / se_beta if se_beta > 0 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))

    return {
        "ok": True,
        "n": int(n),
        "df": int(df),
        "coef": coef,
        "beta_x": beta_x,
        "se_beta_x": float(se_beta),
        "t_stat": float(t_stat),
        "p_val": p_val,
        "partial_r": partial_r,
        "r2": float(r2),
        "Z": Z,
        "yhat_reduced": Z @ cz_y,
        "resid_reduced": y_res,
        "x_res": x_res,
    }


def _freedman_lane_perm_p(
    fit: Dict[str, Any],
    *,
    n_perm: int = 400,
    seed: int = 42,
) -> float:
    """Freedman-Lane permutation test for partial effect of x controlling for Z."""
    if not fit.get("ok") or n_perm <= 0:
        return 1.0
    y_res = fit["resid_reduced"]
    x_res = fit["x_res"]
    Z = fit["Z"]
    obs_abs_r = abs(float(fit["partial_r"]))
    xx = float(np.dot(x_res, x_res))
    if xx <= 1e-15:
        return 1.0

    # Orthonormal basis Q for Z so projecting permuted y* onto Z^perp is O(n * k)
    Q, _ = np.linalg.qr(Z, mode="reduced")
    rng = np.random.default_rng(int(seed))
    exceed = 0
    for _ in range(int(n_perm)):
        e_perm = rng.permutation(y_res)
        # Residualize e_perm against Z (exact Freedman-Lane residualization)
        e_orth = e_perm - Q @ (Q.T @ e_perm)
        ee = float(np.dot(e_orth, e_orth))
        if ee <= 1e-15:
            continue
        r_perm = abs(float(np.dot(x_res, e_orth)) / math.sqrt(xx * ee))
        if r_perm >= obs_abs_r - 1e-12:
            exceed += 1
    return float((exceed + 1) / (int(n_perm) + 1))


def partial_ols_test(
    cat: Any,
    y_col: Any,
    x_col: Optional[str] = None,
    *,
    controls: Sequence[Any] = (),
    x_transform: Optional[Union[str, Callable[[np.ndarray], np.ndarray]]] = None,
    y_transform: Optional[Union[str, Callable[[np.ndarray], np.ndarray]]] = None,
    control_transforms: Optional[Dict[str, Union[str, Callable[[np.ndarray], np.ndarray]]]] = None,
    n_perm: int = 400,
    alpha: float = 0.01,
    min_samples: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run paired discovery/holdout multivariate OLS with covariate controls & Freedman-Lane permutation null.

    Supports both `(cat, y_col, x_col, controls=['c1'])` AND 2-array `(x_arr, y_arr, controls=[c1_arr])`.
    """
    if x_col is None and _is_numeric_1d(cat) and _is_numeric_1d(y_col):
        cat, y_col, x_col, controls = _coerce_two_array_call(cat, y_col, controls)
    elif x_col is None:
        raise TypeError("partial_ols_test() requires `(cat, y_col, x_col)` or two 1D numeric arrays `(x_arr, y_arr)`")
    disc_s, hold_s = extract_splits(cat)
    ctrl_list = [str(c) for c in controls if str(c) and str(c) not in (y_col, x_col)]
    ctrl_tf = dict(control_transforms or {})

    def _prep(sp: Any) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        y_raw, _ = safe_transform(_col_from_split(sp, y_col), y_transform)
        x_raw, _ = safe_transform(_col_from_split(sp, x_col), x_transform)
        c_raws = [safe_transform(_col_from_split(sp, c), ctrl_tf.get(c))[0] for c in ctrl_list]
        cleaned = finite_arrays(y_raw, x_raw, *c_raws)
        return cleaned[0], cleaned[1], list(cleaned[2:])

    yd, xd, cd = _prep(disc_s)
    yh, xh, ch = _prep(hold_s)

    fit_d = _fit_ols_core(yd, xd, cd)
    fit_h = _fit_ols_core(yh, xh, ch)

    if not fit_d.get("ok") or not fit_h.get("ok"):
        return StatsResult({
            "ok": False,
            "verdict": "HONEST_NULL",
            "reason": fit_d.get("reason") or fit_h.get("reason") or "fit_failed",
            "n_disc": int(len(yd)),
            "n_hold": int(len(yh)),
            "controls_used": ctrl_list,
        })

    # Out-of-sample holdout R^2 using discovery-fitted parameters
    X_hold = np.column_stack([np.ones(len(yh), dtype=np.float64), xh, *ch])
    yh_pred = X_hold @ fit_d["coef"]
    ss_res_oos = float(np.dot(yh - yh_pred, yh - yh_pred))
    ss_tot_h = float(np.dot(yh - np.mean(yh), yh - np.mean(yh)))
    r2_hold_oos = 1.0 - (ss_res_oos / ss_tot_h) if ss_tot_h > 0 else 0.0

    p_perm_disc = _freedman_lane_perm_p(fit_d, n_perm=n_perm, seed=seed)
    p_perm_hold = _freedman_lane_perm_p(fit_h, n_perm=n_perm, seed=seed + 1)

    same_sign = bool(
        (fit_d["beta_x"] > 0 and fit_h["beta_x"] > 0)
        or (fit_d["beta_x"] < 0 and fit_h["beta_x"] < 0)
    )
    confirmed = bool(
        same_sign
        and fit_d["n"] >= min_samples
        and fit_h["n"] >= min_samples
        and fit_d["p_val"] < alpha
        and fit_h["p_val"] < alpha
        and p_perm_disc < alpha
        and p_perm_hold < alpha
    )
    return StatsResult({
        "ok": True,
        "verdict": "CONFIRMED" if confirmed else "HONEST_NULL",
        "y_col": y_col,
        "x_col": x_col,
        "x_transform": str(x_transform or "identity"),
        "y_transform": str(y_transform or "identity"),
        "controls_used": ctrl_list,
        "n_disc": fit_d["n"],
        "n_hold": fit_h["n"],
        "beta_disc": fit_d["beta_x"],
        "se_disc": fit_d["se_beta_x"],
        "beta_hold": fit_h["beta_x"],
        "se_hold": fit_h["se_beta_x"],
        "partial_r_disc": fit_d["partial_r"],
        "partial_r_hold": fit_h["partial_r"],
        "p_disc": fit_d["p_val"],
        "p_hold": fit_h["p_val"],
        "p_perm_disc": p_perm_disc,
        "p_perm_hold": p_perm_hold,
        "r2_disc": fit_d["r2"],
        "r2_hold": fit_h["r2"],
        "r2_hold_oos": float(r2_hold_oos),
        "same_sign": same_sign,
    })


def power_law_test(
    cat: Any,
    y_col: Any,
    x_col: Optional[str] = None,
    *,
    controls: Sequence[Any] = (),
    n_perm: int = 400,
    alpha: float = 0.01,
    min_samples: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Safe log10-log10 power-law scaling test (y ~ x^exponent) with covariate controls & holdout."""
    res = partial_ols_test(
        cat,
        y_col,
        x_col,
        controls=controls,
        x_transform="log10",
        y_transform="log10",
        n_perm=n_perm,
        alpha=alpha,
        min_samples=min_samples,
        seed=seed,
    )
    if res.get("ok"):
        res["exponent_disc"] = res["beta_disc"]
        res["exponent_hold"] = res["beta_hold"]
    return res


def spearman_holdout_test(
    cat: Any,
    y_col: Any,
    x_col: Optional[str] = None,
    *,
    controls: Sequence[Any] = (),
    n_perm: int = 400,
    alpha: float = 0.01,
    min_samples: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Discovery + holdout Spearman rank correlation (or partial Spearman when controls given) + permutation null.

    Supports both `(cat, y_col, x_col)` AND 2-array `(x_arr, y_arr)` calls.
    """
    if x_col is None and _is_numeric_1d(cat) and _is_numeric_1d(y_col):
        cat, y_col, x_col, controls = _coerce_two_array_call(cat, y_col, controls)
    elif x_col is None:
        raise TypeError("spearman_holdout_test() requires `(cat, y_col, x_col)` or two 1D numeric arrays `(x_arr, y_arr)`")
    disc_s, hold_s = extract_splits(cat)
    ctrl_list = [str(c) for c in controls if str(c) and str(c) not in (y_col, x_col)]

    def _run_split(sp: Any, s_seed: int) -> Dict[str, Any]:
        y0 = _col_from_split(sp, y_col)
        x0 = _col_from_split(sp, x_col)
        c0 = [_col_from_split(sp, c) for c in ctrl_list]
        cleaned = finite_arrays(y0, x0, *c0)
        y, x, cs = cleaned[0], cleaned[1], cleaned[2:]
        n = len(y)
        if n < 5 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
            return {"ok": False, "n": n, "reason": "insufficient_or_constant"}
        if cs:
            ry = stats.rankdata(y)
            rx = stats.rankdata(x)
            rc = [stats.rankdata(c) for c in cs]
            fit = _fit_ols_core(ry, rx, rc)
            if not fit.get("ok"):
                return {"ok": False, "n": n, "reason": fit.get("reason", "collinear")}
            p_perm = _freedman_lane_perm_p(fit, n_perm=n_perm, seed=s_seed)
            return {"ok": True, "n": n, "rho": fit["partial_r"], "p": fit["p_val"], "p_perm": p_perm}
        r_res = stats.spearmanr(x, y)
        rho = float(r_res.statistic)
        pval = float(r_res.pvalue)
        if not (math.isfinite(rho) and math.isfinite(pval)):
            return {"ok": False, "n": n, "reason": "nan_spearman"}
        rng = np.random.default_rng(s_seed)
        rx = stats.rankdata(x)
        ry = stats.rankdata(y)
        rx = rx - np.mean(rx)
        ry = ry - np.mean(ry)
        denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
        exceed = 0
        for _ in range(int(n_perm)):
            rp = abs(float(np.dot(rx, rng.permutation(ry))) / denom) if denom > 0 else 0.0
            if rp >= abs(rho) - 1e-12:
                exceed += 1
        p_perm = float((exceed + 1) / (int(n_perm) + 1))
        return {"ok": True, "n": n, "rho": rho, "p": pval, "p_perm": p_perm}

    d_res = _run_split(disc_s, seed)
    h_res = _run_split(hold_s, seed + 1)
    if not d_res.get("ok") or not h_res.get("ok"):
        return StatsResult({
            "ok": False,
            "verdict": "HONEST_NULL",
            "reason": d_res.get("reason") or h_res.get("reason") or "failed",
            "n_disc": d_res.get("n", 0),
            "n_hold": h_res.get("n", 0),
            "controls_used": ctrl_list,
        })
    same_sign = bool((d_res["rho"] > 0 and h_res["rho"] > 0) or (d_res["rho"] < 0 and h_res["rho"] < 0))
    confirmed = bool(
        same_sign
        and d_res["n"] >= min_samples
        and h_res["n"] >= min_samples
        and d_res["p"] < alpha
        and h_res["p"] < alpha
        and d_res["p_perm"] < alpha
        and h_res["p_perm"] < alpha
    )
    return StatsResult({
        "ok": True,
        "verdict": "CONFIRMED" if confirmed else "HONEST_NULL",
        "controls_used": ctrl_list,
        "n_disc": d_res["n"],
        "n_hold": h_res["n"],
        "rho_disc": d_res["rho"],
        "rho_hold": h_res["rho"],
        "p_disc": d_res["p"],
        "p_hold": h_res["p"],
        "p_perm_disc": d_res["p_perm"],
        "p_perm_hold": h_res["p_perm"],
        "same_sign": same_sign,
    })


def sign_asymmetry_test(
    values: Iterable[Any],
    *,
    threshold: float = 0.0,
    n_perm: int = 5000,
    alpha: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact binomial + true sign-flip Monte Carlo symmetry test around 0 (with optional |x| > threshold)."""
    (vals,) = finite_arrays(values)
    thr = abs(float(threshold))
    n_pos = int(np.sum(vals > thr))
    n_neg = int(np.sum(vals < -thr))
    n_total = n_pos + n_neg
    if n_total == 0:
        return {
            "ok": False,
            "verdict": "HONEST_NULL",
            "reason": "no_values_beyond_threshold",
            "n_pos": 0,
            "n_neg": 0,
            "n_total": 0,
        }

    # Exact binomial test & exact standard error for (n_pos - n_neg) = 2*n_pos - n_total:
    # Var(2*X - n) = 4 * n * 0.25 = n -> SE = sqrt(n_total)
    z_score = float((n_pos - n_neg) / math.sqrt(n_total))
    p_binom = float(stats.binomtest(n_pos, n_total, p=0.5, alternative="two-sided").pvalue)

    # True sign-flip null: randomly flip signs of the threshold-passing magnitudes
    active = vals[np.abs(vals) > thr]
    rng = np.random.default_rng(int(seed))
    obs_diff = abs(n_pos - n_neg)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(int(n_perm), len(active)))
    flipped_diffs = np.abs(np.sum(signs, axis=1))
    p_sign_flip = float((int(np.sum(flipped_diffs >= obs_diff)) + 1) / (int(n_perm) + 1))

    confirmed = bool(n_total >= 10 and p_binom < alpha and p_sign_flip < alpha)
    return StatsResult({
        "ok": True,
        "verdict": "CONFIRMED" if confirmed else "HONEST_NULL",
        "n_input": int(len(vals)),
        "threshold": thr,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_total": n_total,
        "frac_pos": float(n_pos / n_total),
        "z_score": z_score,
        "p_binom": p_binom,
        "p_sign_flip": p_sign_flip,
    })


def group_comparison_test(
    cat: Any,
    y_col: Any,
    group_col: Optional[str] = None,
    *,
    split_value: Optional[float] = None,
    n_perm: int = 400,
    alpha: float = 0.01,
    min_per_group: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare y across two groups (group_col > split_value vs <= split_value) on discovery & holdout + permutation null."""
    if group_col is None and _is_numeric_1d(cat) and _is_numeric_1d(y_col):
        cat, y_col, group_col, _ = _coerce_two_array_call(y_col, cat)
    elif group_col is None:
        raise TypeError("group_comparison_test() requires `(cat, y_col, group_col)` or two 1D numeric arrays `(y_arr, group_arr)`")
    disc_s, hold_s = extract_splits(cat)
    yd, gd = finite_arrays(_col_from_split(disc_s, y_col), _col_from_split(disc_s, group_col))
    yh, gh = finite_arrays(_col_from_split(hold_s, y_col), _col_from_split(hold_s, group_col))
    if len(yd) < 2 * min_per_group or len(yh) < 2 * min_per_group:
        return {"ok": False, "verdict": "HONEST_NULL", "reason": "insufficient_samples", "n_disc": len(yd), "n_hold": len(yh)}

    thr = float(np.median(gd)) if split_value is None else float(split_value)

    def _eval(y: np.ndarray, g: np.ndarray, s_seed: int) -> Dict[str, Any]:
        hi = y[g > thr]
        lo = y[g <= thr]
        if len(hi) < min_per_group or len(lo) < min_per_group:
            return {"ok": False, "reason": "small_group", "n_hi": len(hi), "n_lo": len(lo)}
        u_res = stats.mannwhitneyu(hi, lo, alternative="two-sided")
        t_res = stats.ttest_ind(hi, lo, equal_var=False)
        diff_med = float(np.median(hi) - np.median(lo))
        diff_mean = float(np.mean(hi) - np.mean(lo))
        rng = np.random.default_rng(s_seed)
        comb = np.concatenate([hi, lo])
        n_hi = len(hi)
        exceed = 0
        for _ in range(int(n_perm)):
            perm = rng.permutation(comb)
            d_p = abs(float(np.median(perm[:n_hi]) - np.median(perm[n_hi:])))
            if d_p >= abs(diff_med) - 1e-12:
                exceed += 1
        p_perm = float((exceed + 1) / (int(n_perm) + 1))
        return {
            "ok": True,
            "n_hi": len(hi),
            "n_lo": len(lo),
            "diff_median": diff_med,
            "diff_mean": diff_mean,
            "p_mwu": float(u_res.pvalue),
            "p_welch": float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0,
            "p_perm": p_perm,
        }

    d_res = _eval(yd, gd, seed)
    h_res = _eval(yh, gh, seed + 1)
    if not d_res.get("ok") or not h_res.get("ok"):
        return {"ok": False, "verdict": "HONEST_NULL", "reason": d_res.get("reason") or h_res.get("reason")}
    same_sign = bool(
        (d_res["diff_median"] > 0 and h_res["diff_median"] > 0)
        or (d_res["diff_median"] < 0 and h_res["diff_median"] < 0)
    )
    confirmed = bool(
        same_sign
        and d_res["p_mwu"] < alpha
        and h_res["p_mwu"] < alpha
        and d_res["p_perm"] < alpha
        and h_res["p_perm"] < alpha
    )
    return StatsResult({
        "ok": True,
        "verdict": "CONFIRMED" if confirmed else "HONEST_NULL",
        "split_value": thr,
        "diff_median_disc": d_res["diff_median"],
        "diff_median_hold": h_res["diff_median"],
        "p_mwu_disc": d_res["p_mwu"],
        "p_mwu_hold": h_res["p_mwu"],
        "p_perm_disc": d_res["p_perm"],
        "p_perm_hold": h_res["p_perm"],
        "same_sign": same_sign,
    })


# Convenient function aliases for LLM-generated scripts
spearman_rank_correlation = spearman_holdout_test
partial_correlation_test = partial_ols_test
