"""Symbolic SI Dimensional Analysis & Buckingham-Pi Nondimensional Group Checker.

Uses exact rational exponent vectors over [L, M, T, I, Theta] via SymPy to:
1. Parse SI, astrophysics, and thermodynamics unit expressions (e.g. `km/s/Mpc`, `m^3/(kg*s^2)`).
2. Extract explicit `[unit]` / `= <num> <unit>` annotations from derivations & hypotheses.
3. Verify dimensional homogeneity of equations, inequalities, additions, powers, and transcendental functions.
4. Derive canonical dimensionless Buckingham-Pi monomial groups from a variable-dimension map.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any, Mapping, Sequence

import sympy as sp

_DIM_NAMES: tuple[str, ...] = ("L", "M", "T", "I", "Theta")


@dataclass(frozen=True)
class DimVector:
    """Exact rational exponent vector over SI basis [Length, Mass, Time, Current, Temperature]."""

    L: Fraction = Fraction(0)
    M: Fraction = Fraction(0)
    T: Fraction = Fraction(0)
    I: Fraction = Fraction(0)
    Theta: Fraction = Fraction(0)

    def as_tuple(self) -> tuple[Fraction, ...]:
        return (self.L, self.M, self.T, self.I, self.Theta)

    @property
    def is_dimensionless(self) -> bool:
        return all(x == 0 for x in self.as_tuple())

    def __mul__(self, other: DimVector) -> DimVector:
        return DimVector(*(a + b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def __truediv__(self, other: DimVector) -> DimVector:
        return DimVector(*(a - b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def __pow__(self, exponent: int | Fraction) -> DimVector:
        f = Fraction(exponent)
        return DimVector(*(a * f for a in self.as_tuple()))

    def format(self) -> str:
        if self.is_dimensionless:
            return "[dimensionless]"
        parts: list[str] = []
        for name, exp in zip(_DIM_NAMES, self.as_tuple()):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(name)
            elif exp.denominator == 1:
                parts.append(f"{name}^{exp.numerator}")
            else:
                parts.append(f"{name}^({exp.numerator}/{exp.denominator})")
        return "[" + " * ".join(parts) + "]"


DIMENSIONLESS = DimVector()
LEN = DimVector(L=Fraction(1))
MASS = DimVector(M=Fraction(1))
TIME = DimVector(T=Fraction(1))
CURR = DimVector(I=Fraction(1))
TEMP = DimVector(Theta=Fraction(1))

_CHARGE = CURR * TIME
_VEL = LEN / TIME
_ACC = _VEL / TIME
_FORCE = MASS * _ACC
_ENERGY = _FORCE * LEN
_POWER = _ENERGY / TIME
_PRESSURE = _FORCE / (LEN**2)
_VOLT = _POWER / CURR
_OHM = _VOLT / CURR
_SIEMENS = CURR / _VOLT
_FARAD = _CHARGE / _VOLT
_HENRY = (_VOLT * TIME) / CURR
_WEBER = _VOLT * TIME
_TESLA = _WEBER / (LEN**2)

_UNIT_TABLE: dict[str, tuple[DimVector, float]] = {
    # Dimensionless / angles / ratios
    "1": (DIMENSIONLESS, 1.0),
    "dimensionless": (DIMENSIONLESS, 1.0),
    "unitless": (DIMENSIONLESS, 1.0),
    "rad": (DIMENSIONLESS, 1.0),
    "sr": (DIMENSIONLESS, 1.0),
    "deg": (DIMENSIONLESS, math.pi / 180.0),
    "arcmin": (DIMENSIONLESS, math.pi / 10800.0),
    "arcsec": (DIMENSIONLESS, math.pi / 648000.0),
    "dex": (DIMENSIONLESS, 1.0),
    "mag": (DIMENSIONLESS, 1.0),
    "percent": (DIMENSIONLESS, 0.01),
    # Length
    "m": (LEN, 1.0),
    "cm": (LEN, 1e-2),
    "mm": (LEN, 1e-3),
    "um": (LEN, 1e-6),
    "nm": (LEN, 1e-9),
    "pm": (LEN, 1e-12),
    "fm": (LEN, 1e-15),
    "km": (LEN, 1e3),
    "angstrom": (LEN, 1e-10),
    "au": (LEN, 1.495978707e11),
    "AU": (LEN, 1.495978707e11),
    "ly": (LEN, 9.4607304725808e15),
    "pc": (LEN, 3.0856775814913673e16),
    "kpc": (LEN, 3.0856775814913673e19),
    "Mpc": (LEN, 3.0856775814913673e22),
    "Gpc": (LEN, 3.0856775814913673e25),
    "R_sun": (LEN, 6.957e8),
    "Rsun": (LEN, 6.957e8),
    "R_earth": (LEN, 6.371e6),
    # Mass
    "kg": (MASS, 1.0),
    "g": (MASS, 1e-3),
    "mg": (MASS, 1e-6),
    "ug": (MASS, 1e-9),
    "tonne": (MASS, 1e3),
    "M_sun": (MASS, 1.98847e30),
    "Msun": (MASS, 1.98847e30),
    "M_earth": (MASS, 5.9722e24),
    "Mearth": (MASS, 5.9722e24),
    "M_jup": (MASS, 1.89813e27),
    "Mjup": (MASS, 1.89813e27),
    "amu": (MASS, 1.6605390666e-27),
    "Da": (MASS, 1.6605390666e-27),
    # Time & frequency
    "s": (TIME, 1.0),
    "sec": (TIME, 1.0),
    "ms": (TIME, 1e-3),
    "us": (TIME, 1e-6),
    "ns": (TIME, 1e-9),
    "min": (TIME, 60.0),
    "hr": (TIME, 3600.0),
    "day": (TIME, 86400.0),
    "yr": (TIME, 31557600.0),
    "kyr": (TIME, 31557600.0e3),
    "Myr": (TIME, 31557600.0e6),
    "Gyr": (TIME, 31557600.0e9),
    "Hz": (DIMENSIONLESS / TIME, 1.0),
    "kHz": (DIMENSIONLESS / TIME, 1e3),
    "MHz": (DIMENSIONLESS / TIME, 1e6),
    "GHz": (DIMENSIONLESS / TIME, 1e9),
    # Temperature
    "K": (TEMP, 1.0),
    "degK": (TEMP, 1.0),
    # Electromagnetism
    "A": (CURR, 1.0),
    "mA": (CURR, 1e-3),
    "uA": (CURR, 1e-6),
    "C": (_CHARGE, 1.0),
    "V": (_VOLT, 1.0),
    "mV": (_VOLT, 1e-3),
    "kV": (_VOLT, 1e3),
    "Ohm": (_OHM, 1.0),
    "ohm": (_OHM, 1.0),
    "S": (_SIEMENS, 1.0),
    "F": (_FARAD, 1.0),
    "H": (_HENRY, 1.0),
    "Wb": (_WEBER, 1.0),
    "T": (_TESLA, 1.0),
    # Mechanics, energy, power, pressure, flux
    "N": (_FORCE, 1.0),
    "dyn": (_FORCE, 1e-5),
    "J": (_ENERGY, 1.0),
    "kJ": (_ENERGY, 1e3),
    "MJ": (_ENERGY, 1e6),
    "erg": (_ENERGY, 1e-7),
    "eV": (_ENERGY, 1.602176634e-19),
    "keV": (_ENERGY, 1.602176634e-16),
    "MeV": (_ENERGY, 1.602176634e-13),
    "GeV": (_ENERGY, 1.602176634e-10),
    "TeV": (_ENERGY, 1.602176634e-7),
    "cal": (_ENERGY, 4.184),
    "kcal": (_ENERGY, 4184.0),
    "W": (_POWER, 1.0),
    "kW": (_POWER, 1e3),
    "MW": (_POWER, 1e6),
    "L_sun": (_POWER, 3.828e26),
    "Lsun": (_POWER, 3.828e26),
    "Pa": (_PRESSURE, 1.0),
    "kPa": (_PRESSURE, 1e3),
    "MPa": (_PRESSURE, 1e6),
    "GPa": (_PRESSURE, 1e9),
    "bar": (_PRESSURE, 1e5),
    "atm": (_PRESSURE, 101325.0),
    "Jy": (MASS / (TIME**2), 1e-26),
}

_KNOWN_TRANSCENDENTAL_FUNCS: frozenset[str] = frozenset(
    {"exp", "log", "ln", "log10", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "erf", "erfc"}
)
_SYMPY_CLASH_REV: dict[str, str] = {
    "lam_var": "lambda",
    "beta_var": "beta",
    "gamma_var": "gamma",
    "zeta_var": "zeta",
    "E_var": "E",
    "I_var": "I",
    "N_var": "N",
    "O_var": "O",
    "Q_var": "Q",
    "S_var": "S",
    "C_var": "C",
}
_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "in", "on", "at", "by", "of", "to", "for", "from", "with", "the", "and", "or",
        "is", "are", "was", "be", "if", "then", "else", "where", "when", "than", "as",
        "value", "unit", "units", "output", "result", "error", "pass", "fail",
    }
)


def _eval_unit_ast(node: ast.AST) -> tuple[DimVector, float]:
    if isinstance(node, ast.Expression):
        return _eval_unit_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        val = float(node.value)
        if not math.isfinite(val) or val <= 0:
            raise ValueError("Unit scale constant must be positive finite")
        return (DIMENSIONLESS, val)
    if isinstance(node, ast.Name):
        if node.id not in _UNIT_TABLE:
            raise ValueError(f"Unknown unit token: {node.id}")
        return _UNIT_TABLE[node.id]
    if isinstance(node, ast.BinOp):
        ldim, lscale = _eval_unit_ast(node.left)
        if isinstance(node.op, ast.Mult):
            rdim, rscale = _eval_unit_ast(node.right)
            return (ldim * rdim, lscale * rscale)
        if isinstance(node.op, ast.Div):
            rdim, rscale = _eval_unit_ast(node.right)
            return (ldim / rdim, lscale / rscale)
        if isinstance(node.op, ast.Pow):
            exp_val = _eval_unit_scalar(node.right)
            frac = Fraction(exp_val).limit_denominator(12)
            return (ldim**frac, lscale ** float(frac))
    raise ValueError(f"Unsupported unit AST node: {type(node).__name__}")


def _eval_unit_scalar(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_unit_scalar(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_unit_scalar(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _eval_unit_scalar(node.left) / _eval_unit_scalar(node.right)
    raise ValueError("Exponent in unit expression must be rational numeric literal")


def parse_unit_expr(unit_str: str) -> tuple[DimVector, float] | None:
    """Parse compound unit string such as `km/s/Mpc` or `m^3/(kg*s^2)` into `(DimVector, si_scale)`."""
    raw = str(unit_str or "").strip()
    if not raw or len(raw) > 80:
        return None
    s = (
        raw.replace("Ω", "Ohm")
        .replace("µ", "u")
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("×", "*")
        .replace("−", "-")
        .replace("–", "-")
        .replace("^", "**")
    )
    if s in _UNIT_TABLE:
        return _UNIT_TABLE[s]
    # Convert whitespace between adjacent unit tokens into explicit multiplication, e.g. `km s**-1 Mpc**-1`
    s = re.sub(r"(?<=[A-Za-z0-9_)])\s+(?=[A-Za-z0-9_(])", "*", s)
    if re.search(r"[^A-Za-z0-9_*/().+\-\s]", s):
        return None
    try:
        tree = ast.parse(s, mode="eval")
        dim, scale = _eval_unit_ast(tree)
        if not math.isfinite(scale) or scale <= 0:
            return None
        return dim, float(scale)
    except Exception:
        return None


def extract_unit_annotations(text: str) -> dict[str, DimVector]:
    """Conservatively extract `symbol -> DimVector` annotations from `[unit]`, `(unit)`, or `sym = val unit`."""
    out: dict[str, DimVector] = {}
    if not text:
        return out

    def _register(sym: str, unit_cand: str, allow_bare_one: bool = True) -> None:
        sym_clean = sym.strip()
        uc = unit_cand.strip()
        if not allow_bare_one and uc == "1":
            return
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]{0,28}$", sym_clean):
            return
        if sym_clean.lower() in _ENGLISH_STOPWORDS:
            return
        parsed = parse_unit_expr(uc)
        if parsed is not None:
            dim, _ = parsed
            out[sym_clean] = dim

    # 1a. Explicit bracketed declarations: e.g. `H0 [km/s/Mpc]`, `R[km]`
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{0,28})\s*\[\s*([A-Za-z0-9_*/^().+\-\s·×⋅µΩ]{1,64})\s*\]", text):
        _register(m.group(1), m.group(2), allow_bare_one=True)

    # 1b. Space-separated parenthesized declarations: e.g. `R (km)`, `T (K)` (skips function calls `sin(s)` & `planet(s)`)
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{0,28})\s+\(\s*([A-Za-z0-9_*/^().+\-\s·×⋅µΩ]{1,64})\s*\)", text):
        _register(m.group(1), m.group(2), allow_bare_one=False)

    # 2. Numeric quantity declarations: e.g. `M = 2.05 M_sun`, `R = 11.2e3 m`, `H0 = 70 km/s/Mpc`
    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]{0,28})\s*=\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*(?:\*\s*)?([A-Za-zµΩ][A-Za-z0-9_*/^().+\-·×⋅µΩ]{0,48})(?=$|[,;\n)\]])",
        text,
    ):
        _register(m.group(1), m.group(2), allow_bare_one=False)

    return out


@dataclass(frozen=True)
class DimEvalResult:
    """Result of inferring dimensions across a SymPy expression."""

    dim: DimVector | None
    is_literal: bool = False
    is_temp_offset: bool = False
    errors: tuple[str, ...] = ()


def _lookup_symbol_dim(name: str, unit_map: Mapping[str, DimVector]) -> DimVector | None:
    if name in unit_map:
        return unit_map[name]
    rev = _SYMPY_CLASH_REV.get(name)
    if rev and rev in unit_map:
        return unit_map[rev]
    return None


def _infer_expr_dim(expr: sp.Basic, unit_map: Mapping[str, DimVector]) -> DimEvalResult:
    if isinstance(expr, (sp.Integer, sp.Rational, sp.Float)) or expr in (sp.pi, sp.E, sp.I, sp.S.Zero, sp.S.One, sp.S.NegativeOne, sp.S.Half):
        try:
            fval = float(sp.N(expr))
        except Exception:
            fval = None
        if fval is not None and fval == 0.0:
            return DimEvalResult(dim=None, is_literal=True)
        is_temp_off = fval is not None and abs(abs(fval) - 273.15) < 0.02
        return DimEvalResult(dim=DIMENSIONLESS, is_literal=True, is_temp_offset=is_temp_off)

    if isinstance(expr, sp.Symbol):
        return DimEvalResult(dim=_lookup_symbol_dim(expr.name, unit_map))

    if isinstance(expr, sp.Mul):
        errs: list[str] = []
        acc = DIMENSIONLESS
        all_known = True
        for arg in expr.args:
            sub = _infer_expr_dim(arg, unit_map)
            errs.extend(sub.errors)
            if sub.dim is None:
                all_known = False
            else:
                acc = acc * sub.dim
        return DimEvalResult(dim=acc if all_known else None, errors=tuple(errs))

    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        b_res = _infer_expr_dim(base, unit_map)
        e_res = _infer_expr_dim(exp, unit_map)
        errs = list(b_res.errors) + list(e_res.errors)
        if e_res.dim is not None and not e_res.dim.is_dimensionless:
            errs.append(f"Exponent `{exp}` in `{expr}` has non-dimensionless unit {e_res.dim.format()}.")
            return DimEvalResult(dim=None, errors=tuple(errs))
        if b_res.dim is None:
            return DimEvalResult(dim=None, errors=tuple(errs))
        if b_res.dim.is_dimensionless:
            return DimEvalResult(dim=DIMENSIONLESS, errors=tuple(errs))
        if not getattr(exp, "free_symbols", set()):
            try:
                if isinstance(exp, (sp.Integer, sp.Rational)):
                    frac = Fraction(int(exp.p), int(exp.q))
                else:
                    frac = Fraction(float(sp.N(exp))).limit_denominator(24)
                return DimEvalResult(dim=b_res.dim**frac, errors=tuple(errs))
            except Exception:
                pass
        errs.append(f"Cannot raise dimensioned quantity `{base}` {b_res.dim.format()} to non-numeric exponent `{exp}`.")
        return DimEvalResult(dim=None, errors=tuple(errs))

    if isinstance(expr, sp.Add):
        errs: list[str] = []
        known_dims: list[tuple[sp.Basic, DimVector, bool]] = []
        has_unknown = False
        for arg in expr.args:
            sub = _infer_expr_dim(arg, unit_map)
            errs.extend(sub.errors)
            if sub.dim is None:
                if not sub.is_literal:
                    has_unknown = True
            else:
                known_dims.append((arg, sub.dim, sub.is_literal and sub.is_temp_offset))
        non_lit_dims = [(a, d) for a, d, _ in known_dims if not (d.is_dimensionless and _infer_expr_dim(a, unit_map).is_literal)]
        lit_non_temp = [(a, d) for a, d, toff in known_dims if (d.is_dimensionless and _infer_expr_dim(a, unit_map).is_literal and not toff)]
        ref_dim: DimVector | None = None
        if non_lit_dims:
            ref_dim = non_lit_dims[0][1]
            for a, d in non_lit_dims[1:]:
                if d != ref_dim:
                    errs.append(f"Incompatible addition in `{expr}`: {ref_dim.format()} vs {d.format()} (`{a}`).")
            if not ref_dim.is_dimensionless and lit_non_temp:
                # e.g., `1 - v**2` missing `/ c**2`
                lit_expr = lit_non_temp[0][0]
                errs.append(f"Incompatible addition in `{expr}`: dimensionless constant `{lit_expr}` added to {ref_dim.format()}.")
        elif lit_non_temp:
            ref_dim = DIMENSIONLESS
        return DimEvalResult(dim=ref_dim if not has_unknown else None, errors=tuple(errs))

    fn_name = str(getattr(expr, "func", None).__name__ if getattr(expr, "func", None) else "").lower()
    if fn_name in _KNOWN_TRANSCENDENTAL_FUNCS and expr.args:
        arg0 = _infer_expr_dim(expr.args[0], unit_map)
        errs = list(arg0.errors)
        if arg0.dim is not None and not arg0.dim.is_dimensionless:
            errs.append(f"Transcendental function `{fn_name}({expr.args[0]})` requires dimensionless argument, got {arg0.dim.format()}.")
        return DimEvalResult(dim=DIMENSIONLESS, errors=tuple(errs))

    if isinstance(expr, sp.Abs) and expr.args:
        return _infer_expr_dim(expr.args[0], unit_map)

    if fn_name == "sqrt" and expr.args:
        sub = _infer_expr_dim(expr.args[0], unit_map)
        return DimEvalResult(dim=(sub.dim ** Fraction(1, 2)) if sub.dim is not None else None, errors=sub.errors)

    # Fallback: recurse args so inner violations still surface
    errs_all: list[str] = []
    for arg in getattr(expr, "args", ()):
        sub = _infer_expr_dim(arg, unit_map)
        errs_all.extend(sub.errors)
    return DimEvalResult(dim=None, errors=tuple(errs_all))


def check_equation_dimensions(eq_str: str, unit_map: Mapping[str, DimVector]) -> dict[str, Any]:
    """Check one `lhs = rhs` (or inequality) string against an explicit `unit_map`."""
    s = str(eq_str or "").strip()
    if not s:
        return {"consistent": True, "checked": False, "errors": [], "lhs_dim": None, "rhs_dim": None}
    op = "="
    for cand_op in ("<=", ">=", "==", "<", ">", "="):
        if cand_op in s:
            op = cand_op
            break
    if op not in s:
        return {"consistent": True, "checked": False, "errors": [], "lhs_dim": None, "rhs_dim": None}
    s_clean = re.sub(r"\s*\[[A-Za-z0-9_*/^().+\-\s·×⋅µΩ]{1,48}\]", "", s)
    lhs_s, rhs_s = s_clean.split(op, 1)
    try:
        lhs_e = sp.parse_expr(lhs_s.replace("^", "**"), evaluate=False)
        rhs_e = sp.parse_expr(rhs_s.replace("^", "**"), evaluate=False)
    except Exception:
        return {"consistent": True, "checked": False, "errors": [], "lhs_dim": None, "rhs_dim": None}

    l_res = _infer_expr_dim(lhs_e, unit_map)
    r_res = _infer_expr_dim(rhs_e, unit_map)
    errs = list(dict.fromkeys(list(l_res.errors) + list(r_res.errors)))
    if l_res.dim is not None and r_res.dim is not None and l_res.dim != r_res.dim:
        errs.append(f"Dimensional mismatch across `{op}` in `{s}`: LHS {l_res.dim.format()} != RHS {r_res.dim.format()}.")

    checked = bool(errs or l_res.dim is not None or r_res.dim is not None)
    return {
        "consistent": len(errs) == 0,
        "checked": checked,
        "errors": errs,
        "lhs_dim": l_res.dim.format() if l_res.dim is not None else None,
        "rhs_dim": r_res.dim.format() if r_res.dim is not None else None,
    }


def compute_pi_groups(var_dims: Mapping[str, DimVector]) -> list[str]:
    """Compute canonical dimensionless Buckingham-Pi monomial strings from a symbol->DimVector map."""
    vars_list = [(k, v) for k, v in var_dims.items() if not v.is_dimensionless]
    if not vars_list:
        return []
    cols = [list(v.as_tuple()) for _, v in vars_list]
    mat = sp.Matrix([[sp.Rational(c[r].numerator, c[r].denominator) for c in cols] for r in range(5)])
    null_basis = mat.nullspace()
    groups: list[str] = []
    for vec in null_basis:
        rats = [sp.Rational(vec[i, 0]) for i in range(len(vars_list))]
        lcm_den = 1
        for r in rats:
            lcm_den = int(sp.ilcm(lcm_den, int(r.q)))
        ints = [int(r * lcm_den) for r in rats]
        gcd_val = 0
        for val in ints:
            gcd_val = math.gcd(gcd_val, abs(val))
        if gcd_val > 1:
            ints = [v // gcd_val for v in ints]
        # Canonicalize sign so first non-zero exponent is positive
        first_nz = next((v for v in ints if v != 0), 0)
        if first_nz < 0:
            ints = [-v for v in ints]
        num_terms: list[str] = []
        den_terms: list[str] = []
        for (name, _), pw in zip(vars_list, ints):
            if pw > 0:
                num_terms.append(name if pw == 1 else f"{name}^{pw}")
            elif pw < 0:
                apw = -pw
                den_terms.append(name if apw == 1 else f"{name}^{apw}")
        if not num_terms and not den_terms:
            continue
        num_s = "*".join(num_terms) if num_terms else "1"
        if den_terms:
            den_s = "*".join(den_terms)
            if len(den_terms) > 1 or "^" in den_s:
                groups.append(f"{num_s}/({den_s})")
            else:
                groups.append(f"{num_s}/{den_s}")
        else:
            groups.append(num_s)
    return groups


def audit_equations_dimensions(eq_strs: Sequence[str], context_text: str) -> dict[str, Any]:
    """Extract explicit unit annotations from `context_text` and validate all candidate equations."""
    unit_map = extract_unit_annotations(context_text)
    if not unit_map or not eq_strs:
        return {
            "passed": True,
            "checked_equations": 0,
            "unit_map": {k: v.format() for k, v in unit_map.items()},
            "pi_groups": compute_pi_groups(unit_map) if unit_map else [],
            "errors": [],
        }
    all_errors: list[str] = []
    checked = 0
    for eq in eq_strs:
        res = check_equation_dimensions(eq, unit_map)
        if res["checked"]:
            checked += 1
        all_errors.extend(res["errors"])
    dedup_errs = list(dict.fromkeys(all_errors))
    return {
        "passed": len(dedup_errs) == 0,
        "checked_equations": checked,
        "unit_map": {k: v.format() for k, v in unit_map.items()},
        "pi_groups": compute_pi_groups(unit_map),
        "errors": dedup_errs,
    }
