"""Canonical AST prefix math tokenizer and structural signature extractor.

Maps arbitrary variable names to canonical slots (VAR_0, VAR_1, ...) so that
isomorphic equations (e.g., a^2 - b^2 = 0 and u^2 - v^2 = 0) share identical
token sequences and structural features without any English vocabulary bloat.
"""

from __future__ import annotations

import math
from typing import Sequence

import sympy as sp

SPECIAL_TOKENS = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<SEP>",
    "<UNK>",
    "<EQ>",
)

OP_TOKENS = (
    "ADD",
    "MUL",
    "POW",
    "NEG",
    "DIV",
    "SQRT",
    "SIN",
    "COS",
    "TAN",
    "LOG",
    "EXP",
    "ABS",
    "RATIONAL",
    "CONST_HALF",
    "CONST_PI",
    "CONST_E",
    "CONST_I",
    "INT_NEG_LARGE",
    "INT_POS_LARGE",
    "FLOAT_CONST",
    "SYM_FUNC",
)

MAX_CANON_VARS = 32
SMALL_INT_MIN = -10
SMALL_INT_MAX = 20

VAR_TOKENS = tuple(f"VAR_{i}" for i in range(MAX_CANON_VARS))
SMALL_INT_TOKENS = tuple(f"INT_{n}" for n in range(SMALL_INT_MIN, SMALL_INT_MAX + 1))

VOCAB: tuple[str, ...] = SPECIAL_TOKENS + OP_TOKENS + VAR_TOKENS + SMALL_INT_TOKENS
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
PAD_ID = TOKEN_TO_ID["<PAD>"]
BOS_ID = TOKEN_TO_ID["<BOS>"]
EOS_ID = TOKEN_TO_ID["<EOS>"]
SEP_ID = TOKEN_TO_ID["<SEP>"]
UNK_ID = TOKEN_TO_ID["<UNK>"]
EQ_ID = TOKEN_TO_ID["<EQ>"]
VOCAB_SIZE = len(VOCAB)

SIGNATURE_DIM = 16


def _symbol_sort_key(sym: sp.Symbol) -> tuple[int, str]:
    name = sym.name
    # Put user-introduced u_k auxiliary variables after original variables
    is_aux = 1 if name.startswith("u_") else 0
    return (is_aux, name)


def build_var_map(exprs: Sequence[sp.Basic]) -> dict[sp.Symbol, str]:
    """Deterministically assign canonical VAR_k slots by appearance order."""
    seen: dict[sp.Symbol, str] = {}

    def walk(node: sp.Basic) -> None:
        if isinstance(node, sp.Symbol):
            if node not in seen:
                slot = len(seen)
                seen[node] = f"VAR_{slot}" if slot < MAX_CANON_VARS else "<UNK>"
            return
        for arg in node.args:
            walk(arg)

    for expr in exprs:
        walk(expr)
    return seen


def _atom_to_token(node: sp.Basic, var_map: dict[sp.Symbol, str]) -> str:
    if isinstance(node, sp.Symbol):
        return var_map.get(node, "<UNK>")
    if node == sp.pi:
        return "CONST_PI"
    if node == sp.E:
        return "CONST_E"
    if node == sp.I:
        return "CONST_I"
    if node == sp.Rational(1, 2):
        return "CONST_HALF"
    if isinstance(node, sp.Integer):
        val = int(node)
        if SMALL_INT_MIN <= val <= SMALL_INT_MAX:
            return f"INT_{val}"
        return "INT_POS_LARGE" if val > 0 else "INT_NEG_LARGE"
    if isinstance(node, sp.Rational):
        return "RATIONAL"
    if isinstance(node, sp.Float):
        return "FLOAT_CONST"
    return "<UNK>"


def _emit_prefix(node: sp.Basic, var_map: dict[sp.Symbol, str], out: list[str]) -> None:
    if node.is_Atom or node in (sp.pi, sp.E, sp.I):
        out.append(_atom_to_token(node, var_map))
        return
    if isinstance(node, sp.Equality):
        out.append("<EQ>")
        _emit_prefix(node.lhs, var_map, out)
        _emit_prefix(node.rhs, var_map, out)
        return
    if isinstance(node, sp.Add):
        out.append("ADD")
        for arg in node.args:
            _emit_prefix(arg, var_map, out)
        return
    if isinstance(node, sp.Mul):
        if len(node.args) == 2 and node.args[0] == -1:
            out.append("NEG")
            _emit_prefix(node.args[1], var_map, out)
            return
        out.append("MUL")
        for arg in node.args:
            _emit_prefix(arg, var_map, out)
        return
    if isinstance(node, sp.Pow):
        base, exp = node.args
        if exp == sp.Rational(1, 2):
            out.append("SQRT")
            _emit_prefix(base, var_map, out)
            return
        if exp == -1:
            out.append("DIV")
            out.append("INT_1")
            _emit_prefix(base, var_map, out)
            return
        out.append("POW")
        _emit_prefix(base, var_map, out)
        _emit_prefix(exp, var_map, out)
        return

    func_map = {
        sp.sin: "SIN",
        sp.cos: "COS",
        sp.tan: "TAN",
        sp.log: "LOG",
        sp.exp: "EXP",
        sp.Abs: "ABS",
    }
    tok = func_map.get(node.func, "SYM_FUNC")
    out.append(tok)
    for arg in node.args:
        _emit_prefix(arg, var_map, out)


def canonical_token_strings(eqs: Sequence[sp.Basic], max_len: int = 512) -> list[str]:
    """Convert equations or expressions into a canonical prefix token list."""
    var_map = build_var_map(eqs)
    tokens: list[str] = ["<BOS>"]
    for idx, eq in enumerate(eqs):
        if idx > 0:
            tokens.append("<SEP>")
        _emit_prefix(eq, var_map, tokens)
        if len(tokens) >= max_len - 1:
            break
    tokens = tokens[: max_len - 1]
    tokens.append("<EOS>")
    return tokens


def encode_equations(eqs: Sequence[sp.Basic], max_len: int = 512) -> list[int]:
    """Encode equations into integer token IDs ready for the Transformer brain."""
    tok_strs = canonical_token_strings(eqs, max_len=max_len)
    return [TOKEN_TO_ID.get(tok, UNK_ID) for tok in tok_strs]


def canonical_signature_text(eqs: Sequence[sp.Basic]) -> str:
    """Produce an order-normalized symbolic fingerprint string for deduplication."""
    var_map = build_var_map(eqs)
    renames = {sym: sp.Symbol(name) for sym, name in var_map.items()}
    norm_strs = sorted(str(eq.xreplace(renames)) for eq in eqs)
    return " ; ".join(norm_strs)


def normalize_add_pattern(terms: Sequence[sp.Basic]) -> sp.Basic | None:
    """Normalize a 2+ term sum by factoring out positive rational GCD of term coefficients."""
    if len(terms) < 2:
        return None
    ordered = sorted(terms, key=sp.default_sort_key)
    coeffs: list[sp.Basic] = []
    for t in ordered:
        c, _ = t.as_coeff_Mul()
        if c == 0 or not c.is_Rational:
            return sp.Add(*ordered)
        coeffs.append(c)

    nums = [int(abs(c.p)) for c in coeffs]
    dens = [int(abs(c.q)) for c in coeffs]
    g_num = nums[0]
    g_den = dens[0]
    for n in nums[1:]:
        g_num = math.gcd(g_num, n)
    for d in dens[1:]:
        g_den = math.lcm(g_den, d)
    if g_num <= 0 or g_den <= 0:
        return sp.Add(*ordered)

    scale = sp.Rational(g_num, g_den)
    if coeffs[0] < 0:
        scale = -scale
    if scale == 1:
        return sp.Add(*ordered)
    return sp.expand(sp.Add(*ordered) / scale)


def extract_structural_signature(eqs: Sequence[sp.Basic]) -> list[float]:
    """Extract a 16-D normalized structural vector for similarity lookup and NN input."""
    counts = {
        "nodes": 0,
        "add": 0,
        "mul": 0,
        "pow": 0,
        "sqrt": 0,
        "div": 0,
        "log": 0,
        "exp": 0,
        "trig": 0,
    }
    max_depth = 0
    max_rad_depth = 0
    max_exp = 0.0
    subtree_strs: dict[str, int] = {}
    norm_add_counts: dict[str, int] = {}
    symbols: set[sp.Symbol] = set()
    pos_bases: set[sp.Basic] = set()
    neg_bases: set[sp.Basic] = set()
    var_map = build_var_map(eqs)
    canon_vars = {sym: sp.Symbol(name) for sym, name in var_map.items()}

    def walk(node: sp.Basic, depth: int, rad_depth: int) -> None:
        nonlocal max_depth, max_rad_depth, max_exp
        max_depth = max(max_depth, depth)
        max_rad_depth = max(max_rad_depth, rad_depth)
        counts["nodes"] += 1
        if isinstance(node, sp.Symbol):
            symbols.add(node)
            pos_bases.add(node)
            return
        if not node.is_Atom:
            s = str(node.xreplace(canon_vars))
            subtree_strs[s] = subtree_strs.get(s, 0) + 1
        next_rad_depth = rad_depth
        if isinstance(node, sp.Add):
            counts["add"] += 1
            var_terms = [a for a in node.args if a.free_symbols]
            if 2 <= len(var_terms) <= 6:
                norm_full = normalize_add_pattern(var_terms)
                if norm_full is not None:
                    key = str(norm_full.xreplace(canon_vars))
                    norm_add_counts[key] = norm_add_counts.get(key, 0) + 1
        elif isinstance(node, sp.Mul):
            counts["mul"] += 1
        elif isinstance(node, sp.Pow):
            counts["pow"] += 1
            base, exp = node.args
            if base.free_symbols and exp.is_number and exp.is_real:
                ef = float(exp)
                if ef < 0:
                    neg_bases.add(base)
                    pos_bases.add(base if abs(ef) != 1 else base)
                elif ef > 0:
                    pos_bases.add(base)
            if isinstance(exp, sp.Rational) and exp.q % 2 == 0:
                if exp == sp.Rational(1, 2):
                    counts["sqrt"] += 1
                next_rad_depth = rad_depth + 1
                max_rad_depth = max(max_rad_depth, next_rad_depth)
                if base.free_symbols and exp < 0:
                    neg_bases.add(sp.Pow(base, sp.Rational(1, exp.q)))
                elif base.free_symbols and exp > 0:
                    pos_bases.add(sp.Pow(base, sp.Rational(1, exp.q)))
            elif exp.is_number and exp.is_real and float(exp) < 0:
                counts["div"] += 1
            if exp.is_number and exp.is_real:
                try:
                    max_exp = max(max_exp, abs(float(exp)))
                except (TypeError, ValueError):
                    pass
        elif node.func == sp.log:
            counts["log"] += 1
        elif node.func == sp.exp:
            counts["exp"] += 1
        elif node.func in (sp.sin, sp.cos, sp.tan):
            counts["trig"] += 1
        for arg in node.args:
            walk(arg, depth + 1, next_rad_depth)

    for eq in eqs:
        walk(eq, 1, 0)

    n = max(1, counts["nodes"])
    lit_dups = {s for s, c in subtree_strs.items() if c >= 2}
    repeated_norm_adds = sum(1 for k, c in norm_add_counts.items() if c >= 2 and k not in lit_dups)
    repeated_subtrees = len(lit_dups) + repeated_norm_adds
    eq_count = len(eqs)

    # Check even/odd symmetry, reciprocal pairings (u + c/u), or nested radical depth
    sym_score = 0.0
    if len(symbols) == 1 and eq_count == 1:
        x = next(iter(symbols))
        diff = eqs[0].lhs - eqs[0].rhs if isinstance(eqs[0], sp.Equality) else eqs[0]
        try:
            if sp.simplify(diff.subs(x, -x) - diff) == 0 or sp.simplify(diff.subs(x, -x) + diff) == 0:
                sym_score = 1.0
        except Exception:
            pass
    if sym_score == 0.0:
        if pos_bases & neg_bases:
            sym_score = 0.85
        elif max_rad_depth >= 2:
            sym_score = 0.60

    vec = [
        min(1.0, math.log1p(n) / 6.0),
        min(1.0, len(symbols) / 8.0),
        min(1.0, eq_count / 6.0),
        min(1.0, max_depth / 12.0),
        min(1.0, max_exp / 8.0),
        counts["add"] / n,
        counts["mul"] / n,
        counts["pow"] / n,
        counts["sqrt"] / n,
        counts["div"] / n,
        counts["log"] / n,
        counts["exp"] / n,
        counts["trig"] / n,
        min(1.0, repeated_subtrees / 6.0),
        sym_score,
        1.0 if len(symbols) > 1 else 0.0,
    ]
    assert len(vec) == SIGNATURE_DIM
    return vec


def _emit_binary_prefix(node: sp.Basic, var_map: dict[sp.Symbol, str], out: list[str]) -> None:
    """Emit strict 1-ary/2-ary prefix tokens for exact round-trip subexpression decoding."""
    if node.is_Atom or node in (sp.pi, sp.E, sp.I):
        out.append(_atom_to_token(node, var_map))
        return
    if isinstance(node, sp.Add):
        args = list(node.args)
        for i in range(len(args) - 1):
            out.append("ADD")
            _emit_binary_prefix(args[i], var_map, out)
        _emit_binary_prefix(args[-1], var_map, out)
        return
    if isinstance(node, sp.Mul):
        args = list(node.args)
        if len(args) == 2 and args[0] == -1:
            out.append("NEG")
            _emit_binary_prefix(args[1], var_map, out)
            return
        for i in range(len(args) - 1):
            out.append("MUL")
            _emit_binary_prefix(args[i], var_map, out)
        _emit_binary_prefix(args[-1], var_map, out)
        return
    if isinstance(node, sp.Pow):
        base, exp = node.args
        if exp == sp.Rational(1, 2):
            out.append("SQRT")
            _emit_binary_prefix(base, var_map, out)
            return
        if exp == -1:
            out.append("DIV")
            out.append("INT_1")
            _emit_binary_prefix(base, var_map, out)
            return
        out.append("POW")
        _emit_binary_prefix(base, var_map, out)
        _emit_binary_prefix(exp, var_map, out)
        return
    func_map = {
        sp.sin: "SIN",
        sp.cos: "COS",
        sp.tan: "TAN",
        sp.log: "LOG",
        sp.exp: "EXP",
        sp.Abs: "ABS",
    }
    tok = func_map.get(node.func)
    if tok is None or len(node.args) != 1:
        out.append("<UNK>")
        return
    out.append(tok)
    _emit_binary_prefix(node.args[0], var_map, out)


def encode_subexpr_tokens(
    expr: sp.Basic,
    eqs_context: Sequence[sp.Basic],
    *,
    max_len: int = 20,
) -> list[int]:
    """Encode a target substitution/subgoal expression aligned to parent equation VAR_k slots."""
    var_map = build_var_map(eqs_context)
    toks = ["<BOS>"]
    _emit_binary_prefix(expr, var_map, toks)
    toks = toks[: max_len - 1]
    toks.append("<EOS>")
    return [TOKEN_TO_ID.get(t, UNK_ID) for t in toks]


def decode_subexpr_tokens(
    token_ids: Sequence[int],
    eqs_context: Sequence[sp.Basic],
) -> sp.Basic | None:
    """Decode binary/unary AST prefix tokens back into a SymPy expression, or None if invalid."""
    var_map = build_var_map(eqs_context)
    inv_vars: dict[str, sp.Symbol] = {vname: sym for sym, vname in var_map.items()}

    toks: list[str] = []
    for tid in token_ids:
        if not (0 <= int(tid) < VOCAB_SIZE):
            return None
        t = VOCAB[int(tid)]
        if t == "<BOS>":
            continue
        if t in ("<EOS>", "<PAD>"):
            break
        if t in ("<SEP>", "<UNK>", "<EQ>", "INT_NEG_LARGE", "INT_POS_LARGE", "FLOAT_CONST", "RATIONAL", "SYM_FUNC"):
            return None
        toks.append(t)

    if not toks:
        return None

    unary = {
        "NEG": lambda a: -a,
        "SQRT": sp.sqrt,
        "SIN": sp.sin,
        "COS": sp.cos,
        "TAN": sp.tan,
        "LOG": sp.log,
        "EXP": sp.exp,
        "ABS": sp.Abs,
    }
    pos = [0]

    def parse() -> sp.Basic | None:
        if pos[0] >= len(toks):
            return None
        tk = toks[pos[0]]
        pos[0] += 1
        if tk in inv_vars:
            return inv_vars[tk]
        if tk == "CONST_HALF":
            return sp.Rational(1, 2)
        if tk == "CONST_PI":
            return sp.pi
        if tk == "CONST_E":
            return sp.E
        if tk == "CONST_I":
            return sp.I
        if tk.startswith("INT_"):
            try:
                return sp.Integer(int(tk[4:]))
            except ValueError:
                return None
        if tk in unary:
            arg = parse()
            return unary[tk](arg) if arg is not None else None
        if tk in ("ADD", "MUL", "DIV", "POW"):
            lhs = parse()
            rhs = parse()
            if lhs is None or rhs is None:
                return None
            if tk == "ADD":
                return lhs + rhs
            if tk == "MUL":
                return lhs * rhs
            if tk == "DIV":
                if rhs == 0:
                    return None
                return lhs / rhs
            if isinstance(rhs, sp.Number) and abs(float(rhs)) > 6.0:
                return None
            return lhs ** rhs
        return None

    try:
        res = parse()
    except Exception:
        return None
    if res is None or pos[0] != len(toks):
        return None
    if isinstance(res, sp.Number) or not res.free_symbols:
        return None
    return res
