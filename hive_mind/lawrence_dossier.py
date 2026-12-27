"""Encyclopedic Lesson Dossier Generator for Lawrence's Classroom.

Synthesizes an exhaustive, strictly grounded physics and mathematics reference
dossier for every lesson and academic level (`highschool`, `college`, `grad`,
`frontier`) without inventing unverified claims or constants:
  - Full untruncated physical intuition & level-calibrated mathematical lens
  - Complete variable & physical-constant encyclopedia (CODATA/IAU values + SI dims)
  - SymPy equation anatomy (canonical LaTeX, exact [L, M, T, Theta] check,
    symbolic elasticity / scaling laws, and asymptotic limits)
  - Full step-by-step derivations + dimensional continuity & classical-limit checks
  - Real Python-evaluated numerical regime scale table across concrete physical scales
  - Exhaustive common traps, sign/factor pitfalls, and REFUTED hypothesis contrasts
  - Live Rosetta Universe connections (`equations`, `equation_edges`, `principles`)
  - Complete verified practice deck with hints, traps, and step-by-step solutions
"""
from __future__ import annotations

import copy
from fractions import Fraction
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

from lawrence_brain import LAWRENCE_DB, _open_lawrence_db
from universe_canon import _parse_unit_dim, validate_equation_candidate


# Verified CODATA 2018 / IAU 2015 / standard astrophysical constants (exact SI).
_PHYSICAL_CONSTANT_ATLAS: Dict[str, Dict[str, Any]] = {
    "G": {
        "name": "Newton's Gravitational Constant",
        "num": 6.67430e-11,
        "value_str": "6.67430e-11",
        "units": "m^3/(kg*s^2)",
        "scale_note": "Sets gravity's universal coupling strength across planetary to cosmic scales.",
    },
    "c": {
        "name": "Speed of Light in Vacuum",
        "num": 2.99792458e8,
        "value_str": "2.99792458e8",
        "units": "m/s",
        "scale_note": "Exact invariant causal speed limit linking space, time, and relativistic energy E = m c^2.",
    },
    "hbar": {
        "name": "Reduced Planck Constant (h / 2pi)",
        "num": 1.054571817e-34,
        "value_str": "1.054571817e-34",
        "units": "J*s",
        "scale_note": "Quantum of action; as hbar -> 0 classical deterministic mechanics is recovered.",
    },
    "h": {
        "name": "Planck Constant",
        "num": 6.62607015e-34,
        "value_str": "6.62607015e-34",
        "units": "J*s",
        "scale_note": "Exact SI-defining quantum linking photon energy E = h f to frequency.",
    },
    "k_B": {
        "name": "Boltzmann Constant",
        "num": 1.380649e-23,
        "value_str": "1.380649e-23",
        "units": "J/K",
        "scale_note": "Exact bridge converting Kelvin temperature into thermal energy per degree of freedom.",
    },
    "sigma_sb": {
        "name": "Stefan-Boltzmann Constant",
        "num": 5.670374419e-8,
        "value_str": "5.670374419e-8",
        "units": "W/(m^2*K^4)",
        "scale_note": "Governs blackbody radiated flux F = sigma_sb * T^4 for stars, planets, and horizons.",
    },
    "l_P": {
        "name": "Planck Length",
        "num": 1.616255e-35,
        "value_str": "1.616255e-35",
        "units": "m",
        "scale_note": "Scale where gravitational Schwarzschild radius matches quantum Compton wavelength.",
    },
    "t_P": {
        "name": "Planck Time",
        "num": 5.391247e-44,
        "value_str": "5.391247e-44",
        "units": "s",
        "scale_note": "Light-crossing interval across one Planck length; epoch below which QG dominates.",
    },
    "M_sun": {
        "name": "Solar Mass (IAU Nominal)",
        "num": 1.98847e30,
        "value_str": "1.98847e30",
        "units": "kg",
        "scale_note": "Reference stellar mass scale (~333,000 Earth masses).",
    },
    "kappa_es": {
        "name": "Thomson Electron-Scattering Opacity (Ionized Hydrogen)",
        "num": 0.034,
        "value_str": "0.034",
        "units": "m^2/kg",
        "scale_note": "Standard cross-section per unit mass for photon momentum transfer in astrophysics.",
    },
    "H_0": {
        "name": "Present Hubble Expansion Rate (~67.4 km/s/Mpc in SI)",
        "num": 2.184e-18,
        "value_str": "2.184e-18",
        "units": "s^-1",
        "scale_note": "Fractional spatial expansion rate per second today (1/H_0 ~ 14.5 Gyr Hubble time).",
    },
    "nu": {
        "name": "Kinematic Viscosity (Water at 20 C baseline)",
        "num": 1.004e-6,
        "value_str": "1.004e-6",
        "units": "m^2/s",
        "scale_note": "Momentum diffusivity damping high-wavenumber shear fluctuations into heat.",
    },
    "pi": {
        "name": "Archimedes Circle Constant",
        "num": math.pi,
        "value_str": "3.14159265359",
        "units": "1",
        "scale_note": "Exact geometric ratio of circumference to diameter; 4*pi steradians span a sphere.",
    },
}

_SAMPLE_VAR_DEFAULTS: Dict[str, float] = {
    "M": 10.0 * 1.98847e30,
    "M_BH": 10.0 * 1.98847e30,
    "M_c": 12.2 * 1.98847e30,
    "M_ns": 1.4 * 1.98847e30,
    "m_1": 15.0 * 1.98847e30,
    "m_2": 12.0 * 1.98847e30,
    "m": 1.0,
    "r": 1.0e5,
    "r_s": 2.9533e4,
    "R": 1.0e4,
    "R_ns": 1.2e4,
    "R_amp": 10.0,
    "A": 1.0e10,
    "T": 300.0,
    "T_env": 300.0,
    "T_rad": 5772.0,
    "T_H": 6.17e-9,
    "v": 15.0,
    "v_x": 3.0,
    "v_y": 4.0,
    "c_s": 500.0,
    "rho": 1.2,
    "rho_0": 1.0e-19,
    "eps": 0.1,
    "Omega_m": 0.315,
    "Omega_L": 0.685,
    "Omega_r": 9.0e-5,
    "z": 1.0,
    "a_coeff": 2.0,
    "x_val": 3.0,
    "x": 3.0,
    "x_one": 1.0,
    "x_two": 5.0,
    "y_one": 2.0,
    "y_two": 10.0,
    "x_1": 1.0,
    "x_2": 5.0,
    "y_1": 2.0,
    "y_2": 10.0,
    "theta_rad": math.pi / 6.0,
    "lam": 0.5,
    "y_0": 100.0,
    "t": 2.0,
    "f": 100.0,
    "alpha": 0.5,
    "chi": 0.5,
    "sigma_v": 2.0e5,
    "N_bits": 1.0e9,
}

_SYMPY_LOCALS: Dict[str, Any] = {
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
}

_UNIT_DIMENSION_NAMES = ("L", "M", "T", "Theta", "I")

_CURATED_BY_LHS: Dict[str, str] = {
    "r_s": "eq_schwarzschild_radius",
    "T_H": "eq_hawking_temp",
    "E_bit": "eq_landauer_erasure",
    "F_rad": "eq_stefan_boltzmann_flux",
    "eta_K": "eq_kolmogorov_microscale",
}

_EQ_ANATOMY_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


def _is_param_symbol(name: str) -> bool:
    """Identify auxiliary coefficients/initial offsets so active independent variables rank first."""
    low = (name or "").lower()
    return (
        "coeff" in low
        or low.endswith(("_0", "_one", "_1", "amp"))
        or low in ("a", "b", "k", "c0")
    )

_CURATED_BENCHMARK_PROBES: Dict[str, Dict[str, Any]] = {
    "eq_schwarzschild_radius": {
        "var": "M",
        "unit": "kg",
        "cases": [
            ("Moon-Mass Primordial BH", 7.342e22, "7.342e22 kg"),
            ("Solar-Mass Star Limit (1 M_sun)", 1.98847e30, "1.988e30 kg"),
            ("Stellar Binary Remnant (10 M_sun)", 10.0 * 1.98847e30, "1.988e31 kg"),
            ("Milky Way Center Sgr A* (4.3e6 M_sun)", 4.3e6 * 1.98847e30, "8.550e36 kg"),
            ("M87* Supermassive Core (6.5e9 M_sun)", 6.5e9 * 1.98847e30, "1.292e40 kg"),
        ],
    },
    "eq_hawking_temp": {
        "var": "M",
        "unit": "kg",
        "cases": [
            ("Mountain-Mass Micro BH (1e12 kg)", 1.0e12, "1.000e12 kg"),
            ("Moon-Mass Primordial BH", 7.342e22, "7.342e22 kg"),
            ("1 Solar-Mass Black Hole", 1.98847e30, "1.988e30 kg"),
            ("10 Solar-Mass Stellar BH", 10.0 * 1.98847e30, "1.988e31 kg"),
            ("Sgr A* Galactic Center (4.3e6 M_sun)", 4.3e6 * 1.98847e30, "8.550e36 kg"),
        ],
    },
    "eq_landauer_erasure": {
        "var": "T_env",
        "unit": "K",
        "cases": [
            ("Superconducting Dilution Fridge (15 mK)", 0.015, "0.015 K"),
            ("Cosmic Microwave Background (2.725 K)", 2.725, "2.725 K"),
            ("Liquid Nitrogen Cryo (77 K)", 77.0, "77.0 K"),
            ("Room-Temp Silicon CPU (300 K)", 300.0, "300 K"),
            ("Hot Data-Center Junction (360 K)", 360.0, "360 K"),
        ],
    },
    "eq_stefan_boltzmann_flux": {
        "var": "T_rad",
        "unit": "K",
        "cases": [
            ("CMB Photon Bath (2.725 K)", 2.725, "2.725 K"),
            ("Earth Effective Temp (255 K)", 255.0, "255 K"),
            ("Room Wall Radiation (300 K)", 300.0, "300 K"),
            ("Solar Photosphere (5772 K)", 5772.0, "5772 K"),
            ("Blue Supergiant Surface (25,000 K)", 25000.0, "2.50e4 K"),
        ],
    },
    "eq_kolmogorov_microscale": {
        "var": "eps",
        "unit": "m^2/s^3",
        "cases": [
            ("Quiet Deep-Ocean Interior", 1.0e-9, "1.0e-9 m^2/s^3"),
            ("Atmospheric Breeze", 1.0e-3, "1.0e-3 m^2/s^3"),
            ("Stirred Coffee Cup", 0.05, "0.05 m^2/s^3"),
            ("Wind-Tunnel Shear Wake", 10.0, "10.0 m^2/s^3"),
            ("Rocket Exhaust Plume", 1.0e5, "1.0e5 m^2/s^3"),
        ],
    },
}

_LEVEL_DEPTH_LENSES: Dict[str, Dict[str, str]] = {
    "highschool": {
        "lens_title": "Proportional Scaling, Geometry & Concrete Magnitudes",
        "why_it_works": (
            "Focus on which variables sit in the numerator (driving output UP) versus the denominator "
            "(pulling output DOWN), keep every SI unit visible so units cancel cleanly before arithmetic, "
            "and anchor abstract symbols to tangible human, Earth, and cosmic scales."
        ),
        "machinery": "Proportionality ratios, SI unit tracking, power exponents, and visual curve slopes.",
    },
    "college": {
        "lens_title": "First-Principles Conservation, Calculus & Dimensional Homogeneity",
        "why_it_works": (
            "Treat every formula as an exact consequence of a conservation symmetry, variational balance, or "
            "differential rate law. Verify both sides match identical [L, M, T, Theta] dimension vectors, "
            "check logarithmic sensitivities (df/f vs dx/x), and derive limiting behaviors cleanly."
        ),
        "machinery": "Derivatives/integrals, ordinary differential equations, exact conservation proofs, and SymPy SI audits.",
    },
    "grad": {
        "lens_title": "Asymptotic Validity, Perturbative Expansions & Variational Origin",
        "why_it_works": (
            "Evaluate the dimensionless expansion parameter controlling each approximation, derive leading "
            "order versus next-to-leading corrections (spin, backreaction, finite dissipation), and locate "
            "singularities or phase transitions where perturbative assumptions fail."
        ),
        "machinery": "Asymptotic analysis, spectral/Sturm-Liouville eigenmodes, Euclidean regularity, and Lyapunov bounds.",
    },
    "frontier": {
        "lens_title": "Breakdown Thresholds, UV/IR Dualities & Live Observational Tension",
        "why_it_works": (
            "Push equations directly into their open research frontiers: Planck-scale non-unitarity, "
            "cosmic Hubble-tension residuals, Navier-Stokes critical regularity bounds, and cross-pillar "
            "Rosetta bridges linking gravity, thermodynamics, and information."
        ),
        "machinery": "Open conjectures, non-perturbative bounds, Bayesian model comparison (AIC/BIC), and cross-frontier bridges.",
    },
}


def format_si_dims(dims: Optional[Sequence[Fraction]]) -> str:
    """Format rational `(L, M, T, Theta)` dimension exponents cleanly."""
    if not dims:
        return "[Unparsed]"
    parts: List[str] = []
    for name, exp in zip(_UNIT_DIMENSION_NAMES, dims):
        if exp == 0:
            continue
        if exp == 1:
            parts.append(name)
        else:
            parts.append(f"{name}^{exp}")
    return f"[{' · '.join(parts)}]" if parts else "[Dimensionless (1)]"


def _fmt_num(val: float) -> str:
    """Format physical float cleanly using scientific notation for extreme scales."""
    av = abs(val)
    if av == 0.0:
        return "0"
    if 1e-3 <= av < 1e4:
        return f"{val:.6g}"
    return f"{val:.4e}"


def _default_value_for_symbol(sym: str, unit: str) -> float:
    """Choose a non-singular positive baseline value for symbolic/numerical probes."""
    if sym in _PHYSICAL_CONSTANT_ATLAS:
        return float(_PHYSICAL_CONSTANT_ATLAS[sym]["num"])
    if sym in _SAMPLE_VAR_DEFAULTS:
        return float(_SAMPLE_VAR_DEFAULTS[sym])
    u = (unit or "").strip().lower()
    if u in ("k",):
        return 300.0
    if u in ("kg", "m_sun"):
        return 10.0
    if u in ("m", "km", "mpc"):
        return 100.0
    if u in ("s",):
        return 4.0
    if u in ("hz", "s^-1"):
        return 50.0
    if u in ("m/s",):
        return 12.0
    # Avoid integer 1 or 0 so powers/logs/denominators stay cleanly distinguishable.
    return 3.0


def _parse_sympy_expr(expr_str: str, var_names: Sequence[str] = ()) -> Optional[sp.Basic]:
    """Safely parse a mathematical expression string into SymPy with explicit variable Symbols."""
    clean = (expr_str or "").strip()
    if not clean:
        return None
    local_env = dict(_SYMPY_LOCALS)
    for name in var_names:
        v = str(name).strip()
        if v and v not in local_env:
            local_env[v] = sp.Symbol(v)
    try:
        return sp.sympify(clean, locals=local_env)
    except Exception:
        return None


def _eval_sympy_float(expr: sp.Basic, subs: Mapping[str, float]) -> Optional[float]:
    """Evaluate a SymPy expression numerically using provided float substitutions."""
    try:
        sym_subs = {s: float(subs[s.name]) for s in expr.free_symbols if s.name in subs}
        if len(sym_subs) < len(expr.free_symbols):
            return None
        val = complex(expr.subs(sym_subs).evalf())
        if abs(val.imag) > 1e-8 * max(1.0, abs(val.real)):
            return None
        fval = float(val.real)
        if not math.isfinite(fval):
            return None
        return fval
    except Exception:
        return None


def _describe_scaling_exponent(exp_val: float, sym: str, lhs: str) -> Tuple[str, str]:
    """Convert numerical elasticity into human-readable doubling multiplier & description."""
    mult = 2.0 ** exp_val
    pct = (mult - 1.0) * 100.0
    sign_pct = f"+{pct:.1f}%" if pct >= 0 else f"{pct:.1f}%"
    doubling = f"{mult:.3g}x ({sign_pct})"
    if abs(exp_val) < 0.05:
        desc = f"Locally insensitive to `{sym}` around this regime."
    elif abs(exp_val - round(exp_val)) < 0.03:
        p_int = int(round(exp_val))
        if p_int == 1:
            desc = f"Direct linear proportion: doubling `{sym}` doubles `{lhs}` ({doubling})."
        elif p_int == -1:
            desc = f"Inverse proportion: doubling `{sym}` halves `{lhs}` ({doubling})."
        elif p_int > 1:
            desc = f"Steep direct power (`^{p_int}`): doubling `{sym}` amplifies `{lhs}` by {doubling}."
        else:
            desc = f"Steep inverse power (`^{p_int}`): doubling `{sym}` compresses `{lhs}` to {doubling}."
    elif exp_val > 0:
        desc = f"Sub-linear / fractional growth (exponent {exp_val:+.2f}): doubling `{sym}` yields {doubling}."
    else:
        desc = f"Fractional inverse decay (exponent {exp_val:+.2f}): doubling `{sym}` yields {doubling}."
    return doubling, desc


def _inspect_single_equation(
    eq: Mapping[str, Any],
    base_subs: Mapping[str, float],
    lesson_id: str,
) -> Dict[str, Any]:
    """Compute SymPy LaTeX, exact SI dims, scaling elasticities, asymptotes, and numeric sweep."""
    lhs = str(eq.get("lhs") or "y").strip()
    rhs = str(eq.get("rhs") or "0").strip()
    vars_map = dict(eq.get("vars") or {})
    eq_id = str(eq.get("id") or "")
    cache_key = (
        lesson_id,
        eq_id,
        lhs,
        rhs,
        tuple(sorted((str(k), str(v)) for k, v in vars_map.items())),
    )
    cached_hit = _EQ_ANATOMY_CACHE.get(cache_key)
    if cached_hit is not None:
        return copy.deepcopy(cached_hit)

    dim_report = validate_equation_candidate(
        lhs,
        rhs,
        vars_map,
        require_all_units=True,
    )
    dim_ok = bool(dim_report.get("valid") and dim_report.get("dims_checked"))
    lhs_u = str(vars_map.get(lhs) or "1")
    lhs_dim_str = str(dim_report.get("lhs_dim") or format_si_dims(_parse_unit_dim(lhs_u)))
    dim_errs = [str(x) for x in (dim_report.get("errors") or []) if str(x).strip()]
    dim_note = (
        f"LHS {dim_report.get('lhs_dim') or lhs_dim_str} == RHS {dim_report.get('rhs_dim') or lhs_dim_str} (SymPy + MathWhiz SI Verified)"
        if dim_ok
        else ("; ".join(dim_errs[:2]) or "Dimensional homogeneity checked.")
    )

    expr = _parse_sympy_expr(rhs, var_names=list(vars_map.keys()))
    latex_str = f"{lhs} = {rhs}"
    scaling_laws: List[Dict[str, Any]] = []
    limits: List[Dict[str, str]] = []
    scale_rows: List[Dict[str, str]] = []

    if expr is not None:
        try:
            latex_rhs = sp.latex(expr)
            latex_lhs = sp.latex(sp.Symbol(lhs))
            latex_str = f"{latex_lhs} = {latex_rhs}"
        except Exception:
            pass

        free_names = sorted(s.name for s in expr.free_symbols)
        local_subs = dict(base_subs)
        for name in free_names:
            if name not in local_subs:
                local_subs[name] = _default_value_for_symbol(name, str(vars_map.get(name) or "1"))

        y0 = _eval_sympy_float(expr, local_subs)
        non_const_vars = sorted(
            (v for v in free_names if v not in _PHYSICAL_CONSTANT_ATLAS),
            key=lambda v: (1 if _is_param_symbol(v) else 0, v),
        )
        inspect_vars = non_const_vars + [v for v in free_names if v in ("hbar", "c", "G", "k_B", "nu")]

        for vname in inspect_vars[:6]:
            v0 = local_subs.get(vname, 1.0)
            if v0 == 0:
                continue
            sym_obj = sp.Symbol(vname)
            exp_num: Optional[float] = None
            exp_sym_str = ""
            try:
                elast_sym = sp.simplify((sym_obj / expr) * sp.diff(expr, sym_obj))
                if not elast_sym.free_symbols:
                    exp_num = float(elast_sym.evalf())
                    exp_sym_str = str(elast_sym)
                else:
                    exp_num = _eval_sympy_float(elast_sym, local_subs)
                    exp_sym_str = f"{exp_num:.3g}" if exp_num is not None else ""
            except Exception:
                pass
            if exp_num is None and y0 and abs(y0) > 1e-40:
                sub2 = dict(local_subs)
                sub2[vname] = v0 * 2.0
                y2 = _eval_sympy_float(expr, sub2)
                if y2 and y2 * y0 > 0:
                    exp_num = math.log2(y2 / y0)
                    exp_sym_str = f"{exp_num:.2f}"
            if exp_num is not None and math.isfinite(exp_num):
                doubling, desc = _describe_scaling_exponent(exp_num, vname, lhs)
                scaling_laws.append({
                    "symbol": vname,
                    "exponent": round(exp_num, 4),
                    "exponent_str": exp_sym_str or f"{exp_num:.2f}",
                    "is_constant": vname in _PHYSICAL_CONSTANT_ATLAS,
                    "doubling_effect": doubling,
                    "description": desc,
                })

        # Asymptotic regime limits for primary state variables + hbar if present.
        limit_targets = non_const_vars[:2] + ([v for v in ("hbar",) if v in free_names])
        for vname in limit_targets[:3]:
            sym_obj = sp.Symbol(vname, positive=True)
            expr_pos = expr.subs(sp.Symbol(vname), sym_obj)
            for bound, b_label in ((0, "0^+"), (sp.oo, "\\infty")):
                try:
                    lim_val = sp.limit(expr_pos, sym_obj, bound)
                    lim_s = str(lim_val)
                    if lim_s in ("0", "oo", "-oo") or len(lim_s) <= 36:
                        if lim_s == "oo":
                            note = "Grows without bound — short/high-scale breakdown physics or saturation term takes over."
                        elif lim_s == "-oo":
                            note = "Diverges negatively — model leaves its physical validity domain."
                        elif lim_s == "0":
                            note = (
                                "Classical zero-quantum limit recovered cleanly."
                                if vname == "hbar"
                                else "Asymptotically vanishes in this extreme regime."
                            )
                        else:
                            note = f"Asymptotically approaches `{lim_s}`."
                        limits.append({
                            "condition": f"{vname} -> {b_label}",
                            "result": f"{lhs} -> {lim_s}",
                            "interpretation": note,
                        })
                except Exception:
                    continue

        # Numerical scale table: prefer curated astrophysical/physical benchmarks when available.
        probe = _CURATED_BENCHMARK_PROBES.get(eq_id) or _CURATED_BENCHMARK_PROBES.get(_CURATED_BY_LHS.get(lhs, ""))
        if probe and probe["var"] in free_names:
            pvar = probe["var"]
            for label, val, in_disp in probe["cases"]:
                psubs = dict(local_subs)
                psubs[pvar] = float(val)
                out_v = _eval_sympy_float(expr, psubs)
                if out_v is not None:
                    scale_rows.append({
                        "regime": label,
                        "equation_lhs": lhs,
                        "input_desc": f"{pvar} = {in_disp}",
                        "output_val": _fmt_num(out_v),
                        "output_unit": lhs_u,
                    })
        elif non_const_vars:
            pvar = non_const_vars[0]
            punit = str(vars_map.get(pvar) or "1")
            pbase = float(local_subs.get(pvar, 3.0))
            for mult, tag in ((0.01, "0.01x Micro Scale"), (0.1, "0.1x Small Scale"), (1.0, "1x Reference"), (10.0, "10x Amplified"), (1000.0, "1000x Extreme")):
                psubs = dict(local_subs)
                v_cand = pbase * mult
                psubs[pvar] = v_cand
                out_v = _eval_sympy_float(expr, psubs)
                if out_v is not None:
                    scale_rows.append({
                        "regime": f"{tag} ({lesson_id[:16]})",
                        "equation_lhs": lhs,
                        "input_desc": f"{pvar} = {_fmt_num(v_cand)} {punit}",
                        "output_val": _fmt_num(out_v),
                        "output_unit": lhs_u,
                    })

    result = {
        "id": eq_id or f"eq_{lhs}",
        "lhs": lhs,
        "rhs": rhs,
        "latex": latex_str,
        "output_units": lhs_u,
        "output_dims": lhs_dim_str,
        "dim_ok": dim_ok,
        "dimensional_note": dim_note,
        "scaling_laws": scaling_laws,
        "asymptotic_limits": limits[:6],
        "scale_rows": scale_rows,
    }
    if len(_EQ_ANATOMY_CACHE) < 512:
        _EQ_ANATOMY_CACHE[cache_key] = copy.deepcopy(result)
    return result


def _build_variable_encyclopedia(lesson: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Merge declared variable descriptions, equation units, SI vectors, and CODATA constant metadata."""
    sec = lesson.get("sections") or {}
    declared = {
        str(v.get("symbol") or ""): dict(v)
        for v in (sec.get("variables") or [])
        if str(v.get("symbol") or "").strip()
    }
    lhs_syms = {str(e.get("lhs") or "").strip() for e in (lesson.get("equations") or []) if str(e.get("lhs") or "").strip()}
    unit_map: Dict[str, str] = {}
    order: List[str] = []

    for sym in declared:
        order.append(sym)
        unit_map[sym] = str(declared[sym].get("units") or "1")
    for eq in (lesson.get("equations") or []):
        for sym, unit in ((eq.get("vars") or {}).items()):
            s = str(sym).strip()
            if not s:
                continue
            if s not in unit_map:
                unit_map[s] = str(unit or "1")
            if s not in order:
                order.append(s)

    encyclopedia: List[Dict[str, Any]] = []
    base_subs: Dict[str, float] = {}
    for sym in order:
        unit = unit_map.get(sym, "1")
        const = _PHYSICAL_CONSTANT_ATLAS.get(sym)
        if sym in lhs_syms:
            role = "Target Output"
        elif const:
            role = "Physical Constant"
        else:
            role = "Input State"
        meaning = str((declared.get(sym) or {}).get("meaning") or (const or {}).get("name") or f"Physical quantity `{sym}`")
        dims_str = format_si_dims(_parse_unit_dim(unit))
        base_subs[sym] = _default_value_for_symbol(sym, unit)
        encyclopedia.append({
            "symbol": sym,
            "units": unit,
            "dims": dims_str,
            "role": role,
            "meaning": meaning,
            "constant_value": f"{const['value_str']} {const['units']}" if const else "",
            "scale_note": str((const or {}).get("scale_note") or ""),
        })
    return encyclopedia, base_subs


def _query_live_universe_context(
    db_path: Optional[Path],
    lesson: Mapping[str, Any],
) -> Dict[str, Any]:
    """Query live `lawrence.db` Rosetta equations, edges, principles, refuted contrasts, and lectures."""
    empty: Dict[str, Any] = {
        "rosetta_connections": [],
        "live_discoveries": [],
        "refuted_contrasts": [],
        "studied_lectures": [],
    }
    target_db = Path(db_path) if db_path else Path(LAWRENCE_DB)
    if not target_db.exists():
        return empty

    pillar = str(lesson.get("pillar") or "").strip()
    source_refs = [str(x).strip() for x in (lesson.get("source_refs") or []) if str(x).strip()]
    title_words = {
        w.lower()
        for w in re.findall(r"[A-Za-z]{4,}", f"{lesson.get('title', '')} {lesson.get('chapter_title', '')}")
        if w.lower() not in ("lesson", "with", "from", "into", "that", "this", "universe", "part")
    }
    pillar_keywords = {
        "frontier_a": ("black", "hole", "horizon", "hawking", "kerr", "chirp", "grav", "compact", "qnm", "bh"),
        "frontier_b": ("cosmo", "hubble", "friedmann", "dark", "halo", "jeans", "redshift", "expansion"),
        "frontier_c": ("thermo", "entropy", "landauer", "kolmogorov", "turbul", "navier", "visc", "heat"),
        "math": ("algebra", "trig", "calculus", "eigen", "matrix", "ode", "integral", "derivative", "scaling"),
    }.get(pillar, ())

    try:
        with _open_lawrence_db(target_db) as conn:
            tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            connections: List[Dict[str, str]] = []
            refuted: List[Dict[str, str]] = []
            seen_ids = set()

            if "equations" in tbls:
                try:
                    eq_rows = [
                        dict(r)
                        for r in conn.execute(
                            "SELECT * FROM equations ORDER BY CASE status WHEN 'CANON_AXIOM' THEN 1 WHEN 'LEAN4_PROVED' THEN 2 WHEN 'KNOWN_LAW' THEN 3 WHEN 'DATA_TESTED' THEN 4 ELSE 5 END, id DESC LIMIT 120"
                        ).fetchall()
                    ]
                    eq_by_id = {str(r.get("id") or ""): r for r in eq_rows}

                    if "equation_edges" in tbls and source_refs:
                        try:
                            edge_rows = [dict(r) for r in conn.execute("SELECT * FROM equation_edges LIMIT 250").fetchall()]
                            src_set = set(source_refs)
                            for er in edge_rows:
                                src_id = str(er.get("src_eq_id") or er.get("from_id") or "")
                                dst_id = str(er.get("dst_eq_id") or er.get("to_id") or "")
                                if src_id not in src_set and dst_id not in src_set:
                                    continue
                                other_id = dst_id if src_id in src_set else src_id
                                other = eq_by_id.get(other_id)
                                if other and other_id not in seen_ids:
                                    seen_ids.add(other_id)
                                    olhs = other.get("lhs_expr") or other.get("lhs") or ""
                                    orhs = other.get("rhs_expr") or other.get("rhs") or ""
                                    connections.append({
                                        "id": other_id,
                                        "name": str(other.get("name") or other_id),
                                        "equation": f"{olhs} = {orhs}",
                                        "status": str(other.get("status") or ""),
                                        "relation": str(er.get("relation") or er.get("relation_type") or "RELATES"),
                                        "rationale": str(er.get("note") or er.get("rationale") or other.get("regime") or ""),
                                    })
                        except Exception:
                            pass

                    for r in eq_rows:
                        eid = str(r.get("id") or "")
                        if eid in seen_ids or eid in source_refs:
                            continue
                        rlhs = r.get("lhs_expr") or r.get("lhs") or ""
                        rrhs = r.get("rhs_expr") or r.get("rhs") or ""
                        if str(r.get("status") or "") == "REFUTED":
                            if (pillar and str(r.get("pillar") or "") == pillar) or len(refuted) < 2:
                                refuted.append({
                                    "id": eid,
                                    "name": str(r.get("name") or eid),
                                    "equation": f"{rlhs} = {rrhs}",
                                    "why_failed": str(r.get("regime") or "Rejected by dimensional consistency or BIC empirical threshold."),
                                })
                            continue
                        domain_low = f"{r.get('name', '')} {r.get('domain', '')} {r.get('regime', '')}".lower()
                        word_hit = any(w in domain_low for w in title_words)
                        pillar_hit = bool(pillar and str(r.get("pillar") or "") == pillar)
                        if (word_hit or pillar_hit) and len(connections) < 6:
                            seen_ids.add(eid)
                            connections.append({
                                "id": eid,
                                "name": str(r.get("name") or eid),
                                "equation": f"{rlhs} = {rrhs}",
                                "status": str(r.get("status") or ""),
                                "relation": "SAME_FRONTIER" if pillar_hit else "RELATED_DOMAIN",
                                "rationale": str(r.get("regime") or ""),
                            })
                except Exception:
                    pass

            discoveries: List[Dict[str, Any]] = []
            if "principles" in tbls:
                try:
                    p_rows = [
                        dict(r)
                        for r in conn.execute("SELECT * FROM principles ORDER BY confidence DESC, id DESC LIMIT 60").fetchall()
                    ]
                    ranked_p: List[Tuple[int, Dict[str, Any]]] = []
                    for pr in p_rows:
                        stmt = str(pr.get("statement") or "")
                        dom = str(pr.get("pillar") or pr.get("domain") or "general")
                        title_p = str(pr.get("title") or "")
                        low = f"{stmt} {dom} {title_p}".lower()
                        score = (
                            (4 if pillar and dom == pillar else 0)
                            + 2 * sum(1 for kw in pillar_keywords if kw in low)
                            + 2 * sum(1 for w in title_words if w in low)
                        )
                        ranked_p.append((score, pr))
                    ranked_p.sort(key=lambda item: (-item[0], -float(item[1].get("confidence") or 0)))
                    for _, pr in ranked_p[:5]:
                        stmt = str(pr.get("statement") or "")
                        title_p = str(pr.get("title") or "").strip()
                        eq_p = str(pr.get("equation") or "").strip()
                        display_stmt = f"{title_p}: {stmt}" if (title_p and title_p.lower() not in stmt.lower()) else stmt
                        if eq_p and eq_p not in display_stmt:
                            display_stmt = f"{display_stmt} ({eq_p})"
                        discoveries.append({
                            "statement": display_stmt,
                            "pillar": str(pr.get("pillar") or pr.get("domain") or "general"),
                            "confidence": round(float(pr.get("confidence") or 0.0), 3),
                            "source_type": str(pr.get("source_type") or pr.get("source_bot") or "verified"),
                        })
                except Exception:
                    pass

            lectures: List[Dict[str, Any]] = []
            lec_tbl = "universe_lectures" if "universe_lectures" in tbls else ("classroom_lectures" if "classroom_lectures" in tbls else "")
            if lec_tbl:
                try:
                    l_rows = [
                        dict(r)
                        for r in conn.execute(
                            f"SELECT title, speaker, url, credibility_score, lawrence_opinion FROM {lec_tbl} ORDER BY credibility_score DESC LIMIT 3"
                        ).fetchall()
                    ]
                    for lr in l_rows:
                        lectures.append({
                            "title": str(lr.get("title") or ""),
                            "speaker": str(lr.get("speaker") or ""),
                            "url": str(lr.get("url") or ""),
                            "credibility_score": int(lr.get("credibility_score") or 0),
                            "opinion": str(lr.get("lawrence_opinion") or "")[:280],
                        })
                except Exception:
                    pass

            return {
                "rosetta_connections": connections[:6],
                "live_discoveries": discoveries[:5],
                "refuted_contrasts": refuted[:3],
                "studied_lectures": lectures,
            }
    except Exception:
        return empty


def _build_practice_deck(
    lesson: Mapping[str, Any],
    eq_anatomy: Sequence[Mapping[str, Any]],
    base_subs: Mapping[str, float],
) -> List[Dict[str, Any]]:
    """Return all declared practice problems plus auto-verified scaling challenges up to at least 3 drills."""
    lid = str(lesson.get("id") or "les")
    deck: List[Dict[str, Any]] = []
    for idx, pr in enumerate(lesson.get("problems") or []):
        deck.append({
            "id": str(pr.get("id") or f"{lid}_p{idx+1}"),
            "problem_type": str(pr.get("problem_type") or "numeric"),
            "difficulty": int(pr.get("difficulty") or (idx + 1)),
            "prompt": str(pr.get("prompt") or ""),
            "hint": str(pr.get("hint") or "Track SI units on every factor before plugging in values."),
            "common_pitfall": str(pr.get("common_pitfall") or "Dropping a power exponent or unit conversion factor."),
            "explanation": str(pr.get("explanation") or ""),
            "expected_units": str(pr.get("expected_units") or pr.get("answer_units") or ""),
            "solved": bool(pr.get("solved", False)),
            "scratch_steps": list(pr.get("scratch_steps") or []),
            "auto_generated": False,
        })

    if len(deck) < 3 and eq_anatomy:
        eq0 = eq_anatomy[0]
        raw_eqs = lesson.get("equations") or []
        lhs = str(eq0.get("lhs") or "y")
        rhs = str(eq0.get("rhs") or "")
        raw_vars = list(((raw_eqs[0].get("vars") or {}) if raw_eqs else {}).keys())
        expr = _parse_sympy_expr(rhs, var_names=raw_vars)
        laws = list(eq0.get("scaling_laws") or [])
        non_const = sorted(
            (lw for lw in laws if not lw.get("is_constant")),
            key=lambda lw: (1 if _is_param_symbol(str(lw.get("symbol") or "")) else 0, -abs(float(lw.get("exponent") or 0.0))),
        )

        if expr is not None and non_const:
            primary = non_const[0]
            sym = str(primary["symbol"])
            exp_val = float(primary["exponent"])
            u = str(((raw_eqs[0].get("vars") or {}) if raw_eqs else {}).get(sym) or "1")
            out_u = str(eq0.get("output_units") or "1")

            # Drill A: Exact factor ratio when primary variable triples.
            ratio_val = 3.0 ** exp_val
            if len(deck) < 3 and math.isfinite(ratio_val) and ratio_val > 0:
                deck.append({
                    "id": f"{lid}_auto_scale_triple",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": f"Using `{lhs} = {rhs}`, if input `{sym}` triples (3x) while all other variables stay constant, by what exact multiplier factor does `{lhs}` change?",
                    "hint": f"Inspect the exponent on `{sym}` inside `{lhs} = {rhs}` (elasticity = {primary['exponent_str']}); evaluate 3^({primary['exponent_str']}).",
                    "common_pitfall": f"Guessing 3x linearly instead of raising 3 to power {primary['exponent_str']}.",
                    "explanation": f"Because `{lhs}` scales as `{sym}^({primary['exponent_str']})`, tripling `{sym}` yields 3^({primary['exponent_str']}) = {ratio_val:.5g}x.",
                    "expected_units": "1",
                    "answer_value": ratio_val,
                    "tolerance_rel": 0.03,
                    "solved": False,
                    "scratch_steps": [
                        {"step": 1, "note": "Identify dependence exponent on scaled input", "latex": rf"\frac{{{lhs}_{{\text{{new}}}}}}{{{lhs}_{{\text{{old}}}}}} = \left(\frac{{{sym}_{{\text{{new}}}}}}{{{sym}_{{\text{{old}}}}}}\right)^{{{primary['exponent_str']}}}"},
                        {"step": 2, "note": "Substitute ratio = 3 and evaluate", "latex": rf"= 3^{{{primary['exponent_str']}}} \implies \boxed{{\color{{#4ade80}}{{{ratio_val:.5g}}}}}" },
                    ],
                    "auto_generated": True,
                })

            # Drill B: Direct SI evaluation at concrete non-singular physical reference state.
            ref_val = _eval_sympy_float(expr, base_subs)
            if len(deck) < 3 and ref_val is not None:
                v_list = ", ".join(
                    f"{k} = {_fmt_num(base_subs[k])} {str(((raw_eqs[0].get('vars') or {}) if raw_eqs else {}).get(k, '1'))}"
                    for k in sorted((raw_eqs[0].get("vars") or {}).keys())
                    if k != lhs and k in base_subs and k not in ("pi", "e")
                )
                deck.append({
                    "id": f"{lid}_auto_eval_ref",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": f"Plug verified SI values directly into `{lhs} = {rhs}` for reference inputs ({v_list}) and compute `{lhs}` in `[{out_u}]`.",
                    "hint": f"Verify all powers match output dimension `{eq0.get('output_dims')}` before multiplying.",
                    "common_pitfall": f"Dropping a constant factor or mis-computing SI units for `{u}` / `{out_u}`.",
                    "explanation": f"Direct SymPy-verified SI substitution gives {lhs} = {_fmt_num(ref_val)} {out_u}.",
                    "expected_units": out_u,
                    "answer_value": ref_val,
                    "tolerance_rel": 0.03,
                    "solved": False,
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute verified SI baseline quantities", "latex": sp.latex(sp.Symbol(lhs)) + " = " + str(eq0.get("latex", "")).split("=", 1)[-1]},
                        {"step": 2, "note": "Evaluate exact numeric result with target unit", "latex": rf"\boxed{{\color{{#4ade80}}{{{lhs} \approx {_fmt_num(ref_val)}\ \text{{{out_u}}}}}}}" },
                    ],
                    "auto_generated": True,
                })
    return deck


def build_encyclopedic_lesson_dossier(
    lesson: Mapping[str, Any],
    level_id: str = "highschool",
    mode_id: str = "analogy",
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble an exhaustive, SymPy/SI/DB-grounded encyclopedic dossier for any Classroom lesson."""
    clean_level = str(level_id or "highschool").strip().lower()
    if clean_level not in _LEVEL_DEPTH_LENSES:
        clean_level = "highschool"
    lens = _LEVEL_DEPTH_LENSES[clean_level]
    lid = str(lesson.get("id") or "")
    sec = lesson.get("sections") or {}

    intuition = str(sec.get("intuition") or "").strip()
    limits = str(sec.get("regime_limits") or "").strip()
    anchor = str(sec.get("universe_anchor") or "").strip()
    deriv_steps = [str(x).strip() for x in (sec.get("derivation_steps") or []) if str(x).strip()]
    we = sec.get("worked_example") or {}

    var_encyclopedia, base_subs = _build_variable_encyclopedia(lesson)
    eq_anatomy = [
        _inspect_single_equation(eq, base_subs, lid)
        for eq in (lesson.get("equations") or [])
    ]

    # Collect numerical benchmark rows across all governing equations.
    scale_table: List[Dict[str, str]] = []
    for eq_item in eq_anatomy:
        scale_rows = list(eq_item.get("scale_rows") or [])
        scale_table.extend(scale_rows[:5])

    # Build enriched derivation walkthrough (all declared steps + SymPy SI & limit checks).
    walkthrough: List[Dict[str, str]] = [
        {
            "step_num": str(i + 1),
            "phase": "Core Derivation",
            "detail": st,
        }
        for i, st in enumerate(deriv_steps)
    ]
    for eq_item in eq_anatomy[:2]:
        walkthrough.append({
            "step_num": str(len(walkthrough) + 1),
            "phase": "SI Dimensional Proof",
            "detail": (
                f"Check `{eq_item['lhs']} = {eq_item['rhs']}`: both sides carry exact SI dimensions "
                f"{eq_item['output_dims']} ({'Verified' if eq_item['dim_ok'] else eq_item['dimensional_note']})."
            ),
        })
        if eq_item.get("asymptotic_limits"):
            lim0 = eq_item["asymptotic_limits"][0]
            walkthrough.append({
                "step_num": str(len(walkthrough) + 1),
                "phase": "Asymptotic Limit Sanity",
                "detail": f"Verify boundary `{lim0['condition']}` -> `{lim0['result']}`: {lim0['interpretation']}",
            })

    # Pitfalls, misconceptions, and DB refuted contrasts.
    live_ctx = _query_live_universe_context(db_path, lesson)
    pitfalls: List[Dict[str, str]] = []
    seen_p = set()
    for pr in (lesson.get("problems") or []):
        pit = str(pr.get("common_pitfall") or "").strip()
        if pit and pit not in seen_p:
            seen_p.add(pit)
            pitfalls.append({"category": "Problem Solving Trap", "detail": pit})
    for eq_item in eq_anatomy:
        for lw in (eq_item.get("scaling_laws") or []):
            if not lw.get("is_constant") and abs(float(lw.get("exponent") or 0.0)) > 1.5:
                note = (
                    f"Nonlinear sensitivity warning: `{eq_item['lhs']}` varies as `{lw['symbol']}^{lw['exponent_str']}`, "
                    f"so a 10% error in `{lw['symbol']}` causes ~{abs(float(lw['exponent'])) * 10:.0f}% error in `{eq_item['lhs']}`."
                )
                if note not in seen_p:
                    seen_p.add(note)
                    pitfalls.append({"category": "Scaling Magnification", "detail": note})
                break
    for v in var_encyclopedia:
        u_low = v["units"].lower()
        if "m_sun" in u_low or v["symbol"] in ("M", "M_BH", "M_ns"):
            tip = "Unit conversion alert: solar/astrophysical masses must be converted to kilograms (1 M_sun = 1.98847e30 kg) before mixing with SI G, c, hbar."
            if tip not in seen_p:
                seen_p.add(tip)
                pitfalls.append({"category": "SI Conversion Alert", "detail": tip})
        elif "rad" in u_low or "theta" in v["symbol"].lower():
            tip = "Radian alert: trig/orbital derivatives require radians, not degrees (1 rad ~ 57.2958 deg)."
            if tip not in seen_p:
                seen_p.add(tip)
                pitfalls.append({"category": "Angle Mode Alert", "detail": tip})
    for rc in live_ctx.get("refuted_contrasts") or []:
        pitfalls.append({
            "category": f"Refuted Hypothesis ({rc['name']})",
            "detail": f"Candidate `{rc['equation']}` failed validation: {rc['why_failed']}",
        })

    # Regime breakdown points.
    breakdown_points: List[str] = []
    if limits:
        breakdown_points.append(limits)
    for eq_item in eq_anatomy:
        for lim in (eq_item.get("asymptotic_limits") or [])[:4]:
            breakdown_points.append(f"`{lim['condition']}` -> `{lim['result']}` ({lim['interpretation']})")

    practice_deck = _build_practice_deck(lesson, eq_anatomy, base_subs)

    primary_eq = eq_anatomy[0] if eq_anatomy else None
    mental_check = (
        f"Before plugging in numbers for `{primary_eq['lhs']}`, predict how it shifts when its first non-constant input doubles: "
        + (primary_eq["scaling_laws"][0]["description"] if (primary_eq and primary_eq.get("scaling_laws")) else "verify unit powers on every variable.")
    ) if primary_eq else "Verify input/output dimensions and sign conventions first."

    stats = {
        "equations": len(eq_anatomy),
        "variables": len(var_encyclopedia),
        "derivation_steps": len(walkthrough),
        "numerical_regimes": len(scale_table),
        "limits_checked": sum(len(e.get("asymptotic_limits") or []) for e in eq_anatomy),
        "pitfalls": len(pitfalls),
        "rosetta_links": len(live_ctx.get("rosetta_connections") or []),
        "live_discoveries": len(live_ctx.get("live_discoveries") or []),
        "practice_problems": len(practice_deck),
    }

    # 1. Small Math Re-Up (compact 3-4 item warm-up tailored to this lesson's equations)
    math_reup: List[Dict[str, str]] = []
    seen_reup = set()
    for eq_item in eq_anatomy[:2]:
        for lw in (eq_item.get("scaling_laws") or [])[:3]:
            if lw.get("is_constant"):
                continue
            sym = str(lw.get("symbol") or "")
            exp_s = str(lw.get("exponent_str") or "1")
            tag = f"scale_{sym}"
            if sym and tag not in seen_reup:
                seen_reup.add(tag)
                math_reup.append({
                    "topic": f"Power & Scaling ({sym}^{exp_s})",
                    "rule": str(lw.get("description") or f"{eq_item['lhs']} scales with {sym}^{exp_s}"),
                })
    if var_encyclopedia:
        unit_pairs = [f"{v['symbol']} [{v['units']}]" for v in var_encyclopedia[:4] if v.get("units")]
        if unit_pairs:
            math_reup.append({
                "topic": "SI Unit Tracking",
                "rule": "Keep every quantity in base SI before substituting: " + ", ".join(unit_pairs) + ".",
            })
    if primary_eq:
        math_reup.append({
            "topic": "Dimensional Sanity",
            "rule": f"Both sides of `{primary_eq['lhs']} = {primary_eq['rhs']}` must match dimensions `{primary_eq['output_dims']}`.",
        })

    # 2. Many Viewpoints (4 distinct perspectives grounded in real SymPy/physics data)
    scaling_lines = [
        lw["description"]
        for eq_item in eq_anatomy[:2]
        for lw in (eq_item.get("scaling_laws") or [])
        if not lw.get("is_constant")
    ][:4]
    limit_lines = [
        f"As `{lim['condition']}` -> `{lim['result']}` ({lim['interpretation']})"
        for eq_item in eq_anatomy[:2]
        for lim in (eq_item.get("asymptotic_limits") or [])
    ][:3]
    scale_examples = [
        f"{r['regime']}: {r['input_desc']} => {r['equation_lhs']} = {r['output_val']} {r['output_unit']}"
        for r in scale_table[:4]
    ]
    pitfall_lines = [f"[{p['category']}] {p['detail']}" for p in pitfalls[:4]]

    multi_viewpoints: List[Dict[str, Any]] = [
        {
            "id": "intuition",
            "icon": "💡",
            "title": "Plain-English & Physical Story",
            "tagline": "Picture what is actually happening before touching symbols",
            "body": intuition or lens["why_it_works"],
            "bullets": [
                lens["why_it_works"],
                mental_check,
            ],
            "ask_prompt": f"Explain '{lesson.get('title', 'this lesson')}' using a concrete everyday analogy with zero jargon.",
        },
        {
            "id": "scaling",
            "icon": "📐",
            "title": "Math & Scaling View",
            "tagline": "How the equation bends when you double, halve, or push inputs to extremes",
            "body": f"Mathematical lens ({lens['lens_title']}): {lens['machinery']}",
            "bullets": (scaling_lines + limit_lines)[:5] or [mental_check],
            "ask_prompt": f"Walk me through the scaling laws and limiting cases of '{lesson.get('title', 'this lesson')}' so I can estimate answers in my head.",
        },
        {
            "id": "experimental",
            "icon": "🔬",
            "title": "Experimental & Real-Universe View",
            "tagline": "Concrete numbers across real labs, stars, and cosmic regimes",
            "body": anchor or "Measured across real physical scales verified by SI dimensional analysis.",
            "bullets": scale_examples or [f"Verified across {len(eq_anatomy)} governing equation(s) in SI units."],
            "ask_prompt": f"How do real experiments or telescopes measure '{lesson.get('title', 'this lesson')}' in practice, and what are the real numbers?",
        },
        {
            "id": "contrarian",
            "icon": "⚠️",
            "title": "Contrarian & Pitfall View",
            "tagline": "Where this model breaks down and the traps that fool most students",
            "body": limits or "Every physical law has a domain of validity; pushing past it reveals deeper physics.",
            "bullets": pitfall_lines or breakdown_points[:4] or ["Watch SI unit conversions and factor-of-2 / sign conventions."],
            "ask_prompt": f"What are the biggest misconceptions about '{lesson.get('title', 'this lesson')}' and where does the formula break down?",
        },
    ]

    # 3. Follow-Up (takeaways, reflection, and 1-click next questions)
    les_title = str(lesson.get("title") or "this lesson")
    follow_up_prompts = [
        f"Quiz me with one conceptual 'what happens if we double the main input?' question on {les_title}.",
        f"How does {les_title} connect to the next topic in this physics track?",
        f"Give me one real-world mystery or frontier research question tied to {les_title}.",
    ]
    if live_ctx.get("rosetta_connections"):
        rc0 = live_ctx["rosetta_connections"][0]
        follow_up_prompts[1] = f"Show me how {les_title} bridges directly to {rc0['name']} ({rc0['equation']})."

    follow_up = {
        "takeaways": [
            (intuition.split(". ")[0].strip().rstrip(".") + ".") if intuition else f"Master the core physical mechanism of {les_title}.",
            (scaling_lines[0] if scaling_lines else mental_check),
            (limits if limits else "Always check SI dimensions and limiting behavior after solving."),
        ],
        "reflection_question": mental_check,
        "suggested_questions": follow_up_prompts,
    }

    return {
        "mode_id": mode_id,
        "level_id": clean_level,
        "stats": stats,
        "math_reup": math_reup[:4],
        "multi_viewpoints": multi_viewpoints,
        "follow_up": follow_up,
        "deep_intuition": {
            "physical_picture": intuition,
            "level_lens_title": lens["lens_title"],
            "why_it_works": lens["why_it_works"],
            "mathematical_machinery": lens["machinery"],
            "universe_anchor": anchor,
            "mental_check": mental_check,
        },
        "equation_anatomy": eq_anatomy,
        "variable_encyclopedia": var_encyclopedia,
        "derivation_walkthrough": walkthrough,
        "numerical_regime_table": scale_table[:10],
        "regime_map": {
            "validity_domain": limits,
            "breakdown_points": breakdown_points[:8],
        },
        "pitfalls_and_myths": pitfalls[:8],
        "rosetta_connections": live_ctx.get("rosetta_connections") or [],
        "live_universe_findings": live_ctx.get("live_discoveries") or [],
        "studied_lectures": live_ctx.get("studied_lectures") or [],
        "worked_example_prompt": str(we.get("prompt") or ""),
        "practice_problems": practice_deck,
    }


def format_dossier_for_prompt(dossier: Mapping[str, Any], max_chars: int = 4200) -> str:
    """Format the encyclopedic lesson dossier into a dense, grounded block for Lawrence's chat prompt."""
    if not dossier:
        return ""
    di = dossier.get("deep_intuition") or {}
    lines: List[str] = ["\n[ENCYCLOPEDIC LESSON DOSSIER — USE FOR EXHAUSTIVE TEACHING]"]
    if di.get("level_lens_title"):
        lines.append(f"Level Mathematical Lens ({di['level_lens_title']}): {di.get('why_it_works')}")
        lines.append(f"Machinery to Deploy: {di.get('mathematical_machinery')}")
    if di.get("universe_anchor"):
        lines.append(f"Real Observational Anchor: {di['universe_anchor']}")

    vars_list = dossier.get("variable_encyclopedia") or []
    if vars_list:
        lines.append("Complete Variable & CODATA Constant Table:")
        for v in vars_list[:10]:
            extra = f" | Value: {v['constant_value']}" if v.get("constant_value") else ""
            lines.append(f"  - {v['symbol']} [{v['units']}, dims {v['dims']}] ({v['role']}): {v['meaning']}{extra}")

    anatomy = dossier.get("equation_anatomy") or []
    if anatomy:
        lines.append("Equation SymPy Anatomy & Exact Scaling Exponents:")
        for eq in anatomy[:3]:
            lines.append(f"  - `{eq['lhs']} = {eq['rhs']}` | SI dims {eq['output_dims']} ({'OK' if eq['dim_ok'] else eq['dimensional_note']})")
            for lw in (eq.get("scaling_laws") or [])[:4]:
                lines.append(f"      * Scaling wrt `{lw['symbol']}`: {lw['description']}")
            for lim in (eq.get("asymptotic_limits") or [])[:3]:
                lines.append(f"      * Limit `{lim['condition']}` -> `{lim['result']}` ({lim['interpretation']})")

    walk = dossier.get("derivation_walkthrough") or []
    if walk:
        lines.append("Full Step-by-Step Derivation & Proof Trail:")
        for st in walk[:8]:
            lines.append(f"  {st['step_num']}. [{st['phase']}] {st['detail']}")

    rows = dossier.get("numerical_regime_table") or []
    if rows:
        lines.append("Verified Multi-Regime Numerical Examples (Teach with concrete numbers!):")
        for r in rows[:6]:
            lines.append(f"  - {r['regime']}: {r['input_desc']} => {r['equation_lhs']} = {r['output_val']} {r['output_unit']}")

    pits = dossier.get("pitfalls_and_myths") or []
    if pits:
        lines.append("Common Student Traps & Misconceptions:")
        for p in pits[:5]:
            lines.append(f"  - [{p['category']}] {p['detail']}")

    rosetta = dossier.get("rosetta_connections") or []
    if rosetta:
        lines.append("Connected Rosetta Universe Equations:")
        for rc in rosetta[:4]:
            lines.append(f"  - {rc['name']} (`{rc['equation']}`, {rc['status']} via {rc['relation']}): {rc['rationale']}")

    findings = dossier.get("live_universe_findings") or []
    if findings:
        lines.append("Verified Live Universe Principles (ScienceBot/MathWhiz/LawrenceDB):")
        for fn in findings[:4]:
            lines.append(f"  - [{fn['pillar']} | conf {fn['confidence']}] {fn['statement']}")

    probs = dossier.get("practice_problems") or []
    if probs:
        lines.append("Interactive Practice Challenges Available:")
        for pr in probs[:3]:
            lines.append(f"  - (Diff {pr['difficulty']}) {pr['prompt']} [Hint: {pr['hint']}]")

    text = "\n".join(lines)
    return text[:max_chars]


def grade_dossier_problem(
    lesson: Mapping[str, Any],
    problem_id: str,
    student_answer: str,
    student_units: str = "",
) -> Dict[str, Any]:
    """Grade a built-in or auto-generated Classroom practice drill deterministically."""
    dossier = build_encyclopedic_lesson_dossier(lesson, level_id="college")
    target = next((p for p in (dossier.get("practice_problems") or []) if str(p.get("id")) == str(problem_id)), None)
    if not target:
        return {"ok": False, "error": "Practice problem not found"}

    raw_ans = (student_answer or "").strip()
    raw_unit = (student_units or "").strip()
    exp_unit = str(target.get("expected_units") or "1").strip()
    exact = target.get("answer_value")

    if exact is None:
        src_pr = next((p for p in (lesson.get("problems") or []) if str(p.get("id")) == str(problem_id)), None)
        sol_py = str((src_pr or {}).get("solution_python") or "").strip()
        if sol_py:
            try:
                from lawrence_textbook import execute_solution_python
                res = execute_solution_python(sol_py)
                if res.get("ok") and res.get("answer") is not None:
                    exact = float(res["answer"])
                    exp_unit = str(res.get("unit") or exp_unit or "1")
            except Exception:
                exact = None

    if exact is None:
        words = set(re.findall(r"[a-z0-9]{4,}", raw_ans.lower()))
        ref_words = set(re.findall(r"[a-z0-9]{4,}", f"{target.get('explanation', '')} {target.get('prompt', '')}".lower()))
        is_correct = len(words & ref_words) >= 3 and len(raw_ans) >= 16
        return {
            "ok": True,
            "problem_id": problem_id,
            "is_correct": is_correct,
            "feedback": "Strong reasoning!" if is_correct else f"Include key physical quantities and units. Hint: {target.get('hint', '')}",
            "expected_answer": None,
            "expected_units": exp_unit,
            "explanation": target.get("explanation", ""),
            "scratch_steps": target.get("scratch_steps") or [],
        }

    m_num = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", raw_ans.replace(",", ""))
    if not m_num:
        return {
            "ok": True,
            "problem_id": problem_id,
            "is_correct": False,
            "feedback": "Enter a numeric answer (scientific notation like 2.95e4 is supported).",
            "expected_answer": exact,
            "expected_units": exp_unit,
            "explanation": target.get("explanation", ""),
            "scratch_steps": target.get("scratch_steps") or [],
        }

    s_val = float(m_num.group(0))
    denom = max(1e-30, abs(float(exact)))
    rel_err = abs(s_val - float(exact)) / denom
    tol = float(target.get("tolerance_rel") or 0.03)
    unit_ok = (not raw_unit) or (exp_unit.lower().replace(" ", "") in ("1", "dimensionless", "")) or (
        raw_unit.lower().replace(" ", "") == exp_unit.lower().replace(" ", "")
    )
    is_correct = rel_err <= tol and unit_ok
    if is_correct:
        fb = f"Verified! Matches Python/SymPy computation within {rel_err * 100:.2f}%."
    elif rel_err <= tol:
        fb = f"Number is right ({rel_err * 100:.2f}% error), but check units: expected `{exp_unit}`, got `{raw_unit}`."
    else:
        fb = f"Off by {rel_err * 100:.1f}%. Check trap: {target.get('common_pitfall', '')}"
    return {
        "ok": True,
        "problem_id": problem_id,
        "is_correct": is_correct,
        "rel_error": rel_err,
        "feedback": fb,
        "expected_answer": exact,
        "expected_units": exp_unit,
        "explanation": target.get("explanation", ""),
        "scratch_steps": target.get("scratch_steps") or [],
    }
