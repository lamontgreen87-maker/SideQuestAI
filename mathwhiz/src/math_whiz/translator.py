"""English-to-Formal Autoformalizer & Competition Translation Engine for Math Whiz.

Converts natural-language mathematical questions, AMC/AIME/Putnam-style word problems,
universal inequalities, divisibility/modular claims, and formal theorem prompts into
structured SymPy / Rung 2 / Rung 3 / Lean 4 Mathlib tasks, evaluates competition target
quantities cleanly against Gate-2 verified roots, verifies formal receipts in Lean 4,
audits round-trip consistency via ``narrator.py``, and supports LLM self-repair loops.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import sympy as sp

from math_whiz.investigator import BrainScorer, EvidenceHeuristicScorer, ScientificInvestigator
from math_whiz.lean_kernel import verify_lean_proof
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.llm_client import post_chat_completions, resolve_local_math_model
from math_whiz.memory import ExperienceStore
from math_whiz.narrator import (
    narrate_problem_record,
    narrate_theorem_record,
)
from math_whiz.rung3 import Rung3Challenge, Rung3Investigator
from math_whiz.sandbox import _PARSE_TRANSFORMS, _SAFE_LOCALS, parse_expr
from math_whiz.stage7_frontier import submit_stage8_open_conjecture
from math_whiz.theorems import TheoremChallenge, TheoremInvestigator
from math_whiz.trainer import load_active_brain


_RESERVED_WORDS: frozenset[str] = frozenset(
    {
        "for",
        "all",
        "and",
        "or",
        "the",
        "a",
        "an",
        "find",
        "solve",
        "prove",
        "show",
        "that",
        "given",
        "where",
        "with",
        "such",
        "if",
        "then",
        "let",
        "be",
        "is",
        "are",
        "equals",
        "equal",
        "to",
        "positive",
        "nonnegative",
        "negative",
        "real",
        "reals",
        "integer",
        "integers",
        "natural",
        "naturals",
        "whole",
        "rational",
        "number",
        "numbers",
        "what",
        "compute",
        "evaluate",
        "determine",
        "every",
        "divisible",
        "by",
        "mod",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "ln",
        "abs",
        "pi",
        "true",
        "false",
        "sum",
        "product",
        "difference",
        "quotient",
        "ratio",
        "of",
        "in",
        "on",
        "at",
        "their",
        "its",
        "whose",
        "have",
        "has",
        "which",
        "largest",
        "smallest",
        "maximum",
        "minimum",
        "greatest",
        "least",
    }
)


@dataclass(frozen=True)
class TranslationPlan:
    """Structured formal representation extracted from an English math prompt."""

    original_text: str
    problem_kind: str  # equation_system | inequality | congruence | diophantine_mod | lean4
    equations: tuple[str, ...] = ()
    domain: dict[str, str] = field(default_factory=dict)
    strict: bool = False
    lhs_str: str = ""
    rhs_str: str = ""
    rung3_kind: str = ""
    rung3_params: dict[str, Any] = field(default_factory=dict)
    lean4_code: str = ""
    target_quantity: str | None = None
    target_aggregator: str | None = None  # sum_solutions | product_solutions | count | max | min
    integer_vars: tuple[str, ...] = ()
    positive_vars: tuple[str, ...] = ()
    nonnegative_vars: tuple[str, ...] = ()
    nonzero_vars: tuple[str, ...] = ()
    round_trip_english: str = ""
    consistency_warnings: tuple[str, ...] = ()
    backend: str = "DeterministicAutoformalizer"
    confidence: float = 1.0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TranslatedSolveResult:
    """Verified outcome of autoformalizing, solving/proving, and back-translating a prompt."""

    plan: TranslationPlan
    status: str  # VERIFIED | PROVED | REFUTED | UNSOLVED | UNPROVED | REJECTED | PARTIAL
    solutions: tuple[dict[str, str], ...] = ()
    final_answer: str | None = None
    proof_certificate: str | None = None
    counterexamples: tuple[Any, ...] = ()
    lean4_verified: bool = False
    lean4_code: str = ""
    round_trip_english: str = ""
    consistency_ok: bool = True
    details: dict[str, Any] = field(default_factory=dict)


class AutoformalizerBackend(Protocol):
    """Protocol for pluggable English -> Formal translators (rule-based, Ollama, or cloud LLM)."""

    def autoformalize(self, english_text: str, *, repair_hint: str | None = None) -> TranslationPlan: ...


def _normalize_unicode_math(text: str) -> str:
    """Normalize common Unicode math operators, superscripts, and punctuation into ASCII."""
    rep = {
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00d7": "*",
        "\u00b7": "*",
        "\u22c5": "*",
        "\u00f7": "/",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2260": "!=",
        "\u00b2": "^2",
        "\u00b3": "^3",
        "\u2074": "^4",
        "\u221a": "sqrt",
        "\u2200": "for all ",
        "\u2208": " in ",
        "\u211d": " real ",
        "\u2124": " integer ",
        "\u2115": " natural ",
    }
    out = text
    for k, v in rep.items():
        out = out.replace(k, v)
    out = re.sub(r"sqrt\s*\(([^()]+)\)", r"sqrt(\1)", out)
    out = re.sub(r"sqrt\s*([a-zA-Z0-9]+)", r"sqrt(\1)", out)
    return " ".join(out.split())


def _safe_parse_math_expr(raw: str) -> sp.Expr:
    cleaned = raw.strip().replace("^", "**")
    return parse_expr(cleaned, local_dict=_SAFE_LOCALS, transformations=_PARSE_TRANSFORMS)


def _extract_math_symbols(expr_strs: tuple[str, ...] | list[str]) -> list[str]:
    names: list[str] = []
    for raw in expr_strs:
        cleaned = raw.replace("==", "=").replace(">=", " ").replace("<=", " ").replace("!=", " ")
        for piece in re.split(r"[=;<>]", cleaned):
            p = piece.strip()
            if not p:
                continue
            try:
                expr = _safe_parse_math_expr(p)
                for sym in sorted(expr.free_symbols, key=lambda s: s.name):
                    if sym.name not in names:
                        names.append(sym.name)
            except Exception:
                for tok in re.findall(r"\b[a-zA-Z]\b", p):
                    if tok not in names:
                        names.append(tok)
    return names


def _infer_domains_from_text(text: str, vars_found: list[str]) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    low = text.lower()
    dom_kind = "real"
    pos_vars: list[str] = []
    nonneg_vars: list[str] = []
    int_vars: list[str] = []
    nz_vars: list[str] = []

    if re.search(r"\bnon[-\s]?negative\b", low):
        dom_kind = "nonnegative"
        nonneg_vars = list(vars_found)
    elif re.search(r"\bpositive\b", low):
        dom_kind = "positive"
        pos_vars = list(vars_found)

    if re.search(r"\b(integer|integers|natural|naturals|whole numbers?)\b", low):
        int_vars = list(vars_found)
        if re.search(r"\bnatural\b", low) and not pos_vars and not nonneg_vars:
            dom_kind = "nonnegative"
            nonneg_vars = list(vars_found)

    if re.search(r"\bnon[-\s]?zero\b", low):
        nz_vars = list(vars_found)

    dom_map: dict[str, str] = {v: dom_kind for v in vars_found}
    for v in vars_found:
        if re.search(rf"\b{re.escape(v)}\s*>\s*1\b", low):
            dom_map[v] = "gt1"
        elif re.search(rf"\b{re.escape(v)}\s*>=\s*1\b", low):
            dom_map[v] = "ge1"
        elif re.search(rf"\b{re.escape(v)}\s*>\s*0\b", low):
            dom_map[v] = "positive"
            if v not in pos_vars:
                pos_vars.append(v)
        elif re.search(rf"\b{re.escape(v)}\s*>=\s*0\b", low):
            dom_map[v] = "nonnegative"
            if v not in nonneg_vars:
                nonneg_vars.append(v)
        if re.search(rf"\b{re.escape(v)}\s*!=\s*0\b", low) and v not in nz_vars:
            nz_vars.append(v)

    flags = {
        "integer": tuple(dict.fromkeys(int_vars)),
        "positive": tuple(dict.fromkeys(pos_vars)),
        "nonnegative": tuple(dict.fromkeys(nonneg_vars)),
        "nonzero": tuple(dict.fromkeys(nz_vars)),
    }
    return dom_map, flags


def _strip_boilerplate_phrases(expr_text: str) -> str:
    """Clean trailing English question phrases from an extracted algebraic formula."""
    s = expr_text.strip().rstrip(".?!,;:")
    s = re.split(
        r"\b(?:for all|for every|where|such that|given that|when|with)\b",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return s.strip().rstrip(".?!,;:")


_NUM_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}


def _infer_active_var_exprs(text: str) -> tuple[list[str], list[str], dict[str, str]]:
    """Infer symbolic expressions representing unnamed entities in prose word problems."""
    low = text.lower()
    # Explicit variable declarations first? Look for single letters used mathematically
    explicit = []
    for tok in re.findall(r"(?<![a-zA-Z0-9_])([a-zA-Z])(?![a-zA-Z0-9_])", text):
        if tok.lower() not in ("a", "i") and tok not in explicit:
            explicit.append(tok)

    if re.search(r"\bthree consecutive even\b", low):
        return (["x", "x + 2", "x + 4"], ["x"], {"consecutive_even": "3"})
    if re.search(r"\bthree consecutive odd\b", low):
        return (["x", "x + 2", "x + 4"], ["x"], {"consecutive_odd": "3"})
    if re.search(r"\btwo consecutive even\b", low):
        return (["x", "x + 2"], ["x"], {"consecutive_even": "2"})
    if re.search(r"\btwo consecutive odd\b", low):
        return (["x", "x + 2"], ["x"], {"consecutive_odd": "2"})
    if re.search(r"\bthree consecutive\b", low):
        return (["x", "x + 1", "x + 2"], ["x"], {"consecutive": "3"})
    if re.search(r"\btwo consecutive\b", low):
        return (["x", "x + 1"], ["x"], {"consecutive": "2"})

    if len(explicit) >= 2:
        return (explicit[:3], explicit[:3], {})
    if len(explicit) == 1:
        if re.search(r"\b(?:two|pair of)\s+(?:positive\s+|non[-\s]?negative\s+)?(?:numbers?|integers?|reals?|values?)\b", low):
            second = "y" if explicit[0] != "y" else "x"
            pair = [explicit[0], second]
            return (pair, pair, {})
        return ([explicit[0]], [explicit[0]], {})

    if re.search(r"\b(?:two|pair of)\s+(?:positive\s+|non[-\s]?negative\s+)?(?:numbers?|integers?|reals?|values?)\b", low):
        return (["x", "y"], ["x", "y"], {})
    if re.search(r"\b(?:three)\s+(?:positive\s+)?(?:numbers?|integers?)\b", low):
        return (["x", "y", "z"], ["x", "y", "z"], {})
    return (["x"], ["x"], {})


def _english_phrase_to_sympy(phrase: str, var_exprs: list[str], primary_var: str) -> str:
    """Translate an English arithmetic phrase into clean SymPy expression syntax."""
    s = phrase.strip().rstrip(".?!,;:")

    # Collective aggregates referring to active entities FIRST (before number words -> digits)
    if len(var_exprs) >= 2:
        sum_all = " + ".join(f"({v})" for v in var_exprs)
        sq_all = " + ".join(f"({v})^2" for v in var_exprs)
        prod_all = " * ".join(f"({v})" for v in var_exprs)
        diff_pair = f"({var_exprs[0]}) - ({var_exprs[1]})"
        s = re.sub(r"\b(?:the\s+)?sum of (?:their|the) squares\b", sq_all, s, flags=re.IGNORECASE)
        s = re.sub(
            r"\b(?:the\s+)?(?:their\s+sum|sum\s+of\s+(?:these|the\s+|such\s+|both\s+)?(?:(?:two|three)\s+)?(?:consecutive\s+)?(?:even\s+|odd\s+)?(?:positive\s+|non[-\s]?negative\s+)?(?:numbers?|integers?))\b",
            sum_all,
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"\b(?:the\s+)?(?:their\s+difference|difference\s+(?:of|between)\s+(?:them|(?:the\s+)?(?:two\s+)?(?:positive\s+|non[-\s]?negative\s+)?(?:numbers?|integers?)))\b",
            diff_pair,
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"\b(?:the\s+)?(?:their\s+product|product\s+of\s+(?:them|(?:the\s+)?(?:(?:two|three)\s+)?(?:consecutive\s+)?(?:even\s+|odd\s+)?(?:positive\s+|non[-\s]?negative\s+)?(?:numbers?|integers?)))\b",
            prod_all,
            s,
            flags=re.IGNORECASE,
        )

    for w, d in _NUM_WORDS.items():
        if w == "one" and re.search(r"\b(?:one\s+number|one\s+of\s+the)\b", s, flags=re.IGNORECASE):
            continue
        s = re.sub(rf"\b{w}\b", d, s, flags=re.IGNORECASE)

    # Pronouns referencing the active primary variable
    s = re.sub(
        r"\b(?:a\s+(?:positive\s+|non[-\s]?negative\s+)?(?:real\s+)?(?:number|integer|value)|an\s+integer|the\s+(?:positive\s+)?(?:number|integer|value)|that\s+(?:number|integer))\b",
        primary_var,
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"^(?:the|an|a)\s+", "", s.strip(), flags=re.IGNORECASE)

    # Multipliers & powers
    s = re.sub(r"\bsquare\s+root\s+of\s+([a-zA-Z0-9_()+*\-\s/]+?)(?=(?:\s+(?:plus|minus|is|equals|and)\b|$))", r"sqrt(\1)", s, flags=re.IGNORECASE)
    s = re.sub(r"\breciprocal\s+of\s+([a-zA-Z0-9_()^]+)", r"(1/(\1))", s, flags=re.IGNORECASE)
    s = re.sub(r"\bthe\s+square\s+of\s+([a-zA-Z0-9_()+\-*/^]+)", r"(\1)^2", s, flags=re.IGNORECASE)
    s = re.sub(r"\bsquare\s+of\s+([a-zA-Z0-9_()+\-*/^]+)", r"(\1)^2", s, flags=re.IGNORECASE)
    s = re.sub(r"\bcube\s+of\s+([a-zA-Z0-9_()+\-*/^]+)", r"(\1)^3", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([a-zA-Z0-9_()]+)\s+squared\b", r"(\1)^2", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([a-zA-Z0-9_()]+)\s+cubed\b", r"(\1)^3", s, flags=re.IGNORECASE)
    s = re.sub(r"\btwice\s+(?:the\s+)?([a-zA-Z0-9_()]+)", r"2*(\1)", s, flags=re.IGNORECASE)
    s = re.sub(r"\bthrice\s+(?:the\s+)?([a-zA-Z0-9_()]+)", r"3*(\1)", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)\s+times\s+(?:the\s+)?([a-zA-Z0-9_()]+)", r"\1*(\2)", s, flags=re.IGNORECASE)

    # Named binary operators: "sum of A and B", "product of A and B", "difference between A and B"
    for _ in range(3):
        prev = s
        s = re.sub(r"\b(?:the\s+)?sum\s+of\s+([^,;]+?)\s+and\s+([^,;]+?)(?=(?:\s+(?:is|equals)\b|[.,;]|$))", r"(\1 + \2)", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(?:the\s+)?difference\s+(?:of|between)\s+([^,;]+?)\s+and\s+([^,;]+?)(?=(?:\s+(?:is|equals)\b|[.,;]|$))", r"(\1 - \2)", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(?:the\s+)?product\s+of\s+([^,;]+?)\s+and\s+([^,;]+?)(?=(?:\s+(?:is|equals)\b|[.,;]|$))", r"((\1) * (\2))", s, flags=re.IGNORECASE)
        s = re.sub(r"\b([^,;]+?)\s+more\s+than\s+([^,;]+?)(?=(?:\s+(?:is|equals)\b|[.,;]|$))", r"((\2) + (\1))", s, flags=re.IGNORECASE)
        s = re.sub(r"\b([^,;]+?)\s+less\s+than\s+([^,;]+?)(?=(?:\s+(?:is|equals)\b|[.,;]|$))", r"((\2) - (\1))", s, flags=re.IGNORECASE)
        if s == prev:
            break

    s = re.sub(r"\bplus\b", "+", s, flags=re.IGNORECASE)
    s = re.sub(r"\bminus\b", "-", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdivided\s+by\b", "/", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmultiplied\s+by\b", "*", s, flags=re.IGNORECASE)
    return " ".join(s.split())


def _extract_target_query(text: str, var_exprs: list[str], base_vars: list[str]) -> tuple[str | None, str | None]:
    """Extract requested competition expression (e.g. 'x + y', 'their product') and aggregator."""
    low = text.lower()
    aggregator: str | None = None
    if re.search(r"\b(?:sum of all(?:\s+valid|\s+real|\s+positive)?\s+(?:solutions|roots|values)|sum of the solutions|sum of the roots)\b", low):
        aggregator = "sum_solutions"
    elif re.search(r"\b(?:product of all(?:\s+valid|\s+real)?\s+(?:solutions|roots)|product of the solutions|product of the roots)\b", low):
        aggregator = "product_solutions"
    elif re.search(r"\bhow many\b", low):
        aggregator = "count"
    elif re.search(r"\b(?:largest|larger|bigger|greater|greatest|maximum)\b", low):
        aggregator = "max"
    elif re.search(r"\b(?:smallest|smaller|lesser|least|minimum)\b", low):
        aggregator = "min"

    primary = base_vars[0] if base_vars else "x"
    # Check explicit trailing question like "what is x * y?" or "compute x^2 + y^2" or "find their product"
    q_match = re.search(
        r"(?:what\s+is(?:\s+the\s+value\s+of)?|compute|evaluate|find)\s+(?!all\b|both\b|x\s+and\s+y\b|every\b)([^.?]+)[.?]*$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if q_match is not None:
        raw_q = q_match.group(1).strip()
        q_low = raw_q.lower()
        # Strip leading articles / descriptive nouns for max/min queries like "largest integer" / "larger number"
        cleaned_q = re.sub(
            r"^(?:the\s+)?(?:value\s+of\s+)?(?:largest|larger|bigger|greater|greatest|maximum|smallest|smaller|lesser|least|minimum)\s*(?:integer|number|value|solution|root)?\s*",
            "",
            raw_q,
            flags=re.IGNORECASE,
        ).strip()
        if cleaned_q and not re.search(r"\b(?:solutions?|roots?|numbers?|integers?|x\s*[,&]\s*y|all)\b", cleaned_q, flags=re.IGNORECASE):
            expr_s = _english_phrase_to_sympy(cleaned_q, var_exprs, primary)
            try:
                _safe_parse_math_expr(expr_s)
                return (expr_s, aggregator)
            except Exception:
                pass
        elif aggregator in ("max", "min") and len(var_exprs) > 1:
            # Consecutive integers share 1 base_var -> return offset expression; multi-var -> evaluate max/min across vars
            if len(base_vars) == 1:
                chosen = var_exprs[-1] if aggregator == "max" else var_exprs[0]
                return (chosen, None)
            return (None, aggregator)

        if re.search(r"\b(?:their\s+product)\b", q_low):
            return (" * ".join(f"({v})" for v in var_exprs), aggregator)
        if re.search(r"\b(?:their\s+sum)\b", q_low):
            return (" + ".join(f"({v})" for v in var_exprs), aggregator)
    return (None, aggregator)


def _extract_prose_equations(norm_text: str) -> tuple[list[str], list[str], list[str]]:
    """Extract equations from prose competition word problems lacking explicit '=' operators."""
    var_exprs, base_vars, _meta = _infer_active_var_exprs(norm_text)
    primary = base_vars[0] if base_vars else "x"

    # Strip trailing question sentence cleanly
    body = re.split(
        r"(?=(?:\.\s*(?:what|find|compute|evaluate|determine|how many)\b|\b(?:what\s+is|compute|how\s+many|find\s+(?:the\s+)?(?:sum|product|largest|smallest))\b))",
        norm_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    body = re.sub(r"^(?:if|suppose(?:\s+that)?|given(?:\s+that)?|let)\s+", "", body.strip(), flags=re.IGNORECASE)

    clauses = [
        c.strip()
        for c in re.split(r"(?:\band\b|[.;])", body, flags=re.IGNORECASE)
        if c.strip()
    ]
    # Re-merge clauses that only broke inside "sum of A and B" or "difference of A and B"
    merged_clauses: list[str] = []
    i = 0
    while i < len(clauses):
        cur = clauses[i]
        if (
            re.search(r"\b(?:sum|difference|product|quotient)\s+(?:of|between)\b", cur, flags=re.IGNORECASE)
            and not re.search(r"\b(?:is|equals?|has|have|=)\b", cur, flags=re.IGNORECASE)
            and i + 1 < len(clauses)
        ):
            merged_clauses.append(cur + " and " + clauses[i + 1])
            i += 2
        else:
            merged_clauses.append(cur)
            i += 1

    eqs: list[str] = []
    for cl in merged_clauses:
        ratio_m = re.search(
            r"\bin\s+(?:the\s+)?ratio(?:\s+of)?\s+(\d+)\s*(?::|to)\s*(\d+)\b",
            cl,
            flags=re.IGNORECASE,
        )
        if ratio_m is not None and len(var_exprs) >= 2:
            p_r, q_r = int(ratio_m.group(1)), int(ratio_m.group(2))
            ratio_eq = f"{q_r}*({var_exprs[0]}) - {p_r}*({var_exprs[1]}) = 0"
            l_parsed = _safe_parse_math_expr(ratio_eq.split("=")[0])
            eq_str = f"{l_parsed} = 0".replace("**", "^")
            if eq_str not in eqs:
                eqs.append(eq_str)
            continue

        if "=" in cl and ">=" not in cl and "<=" not in cl and "!=" not in cl:
            left, right = cl.split("=", 1)
            lhs_e = _english_phrase_to_sympy(left, var_exprs, primary)
            rhs_e = _english_phrase_to_sympy(right, var_exprs, primary)
        else:
            # Handle "whose sum is 45", "have sum 48", "<expr> equals <val>", "<expr> is equal to <val>", "<expr> is <val>"
            rel_m = re.match(
                r"^(.*?)\b(?:is\s+equal\s+to|equals?|have\s+sum|has\s+sum|whose\s+sum\s+is|sums?\s+to|has\s+product|whose\s+product\s+is|is)\s+(.+)$",
                cl,
                flags=re.IGNORECASE,
            )
            if rel_m is None:
                continue
            left_raw, right_raw = rel_m.group(1).strip(), rel_m.group(2).strip()
            if re.search(r"\bhave\s+sum\b|\bwhose\s+sum\s+is\b|\bsums?\s+to\b", cl, flags=re.IGNORECASE):
                lhs_e = " + ".join(f"({v})" for v in var_exprs)
                rhs_e = _english_phrase_to_sympy(right_raw, var_exprs, primary)
            elif re.search(r"\bhas\s+product\b|\bwhose\s+product\s+is\b", cl, flags=re.IGNORECASE):
                lhs_e = " * ".join(f"({v})" for v in var_exprs)
                rhs_e = _english_phrase_to_sympy(right_raw, var_exprs, primary)
            else:
                lhs_e = _english_phrase_to_sympy(left_raw, var_exprs, primary)
                rhs_e = _english_phrase_to_sympy(right_raw, var_exprs, primary)

        try:
            l_parsed = _safe_parse_math_expr(lhs_e)
            r_parsed = _safe_parse_math_expr(rhs_e)
            eq_str = f"{l_parsed} = {r_parsed}".replace("**", "^")
            if eq_str not in eqs and (l_parsed.free_symbols or r_parsed.free_symbols):
                eqs.append(eq_str)
        except Exception:
            continue

    return eqs, var_exprs, base_vars


def _audit_plan_consistency(plan: TranslationPlan) -> tuple[str, ...]:
    """Check round-trip invariants so dropped English domain guards raise explicit warnings."""
    low = plan.original_text.lower()
    warnings: list[str] = []
    if plan.problem_kind in ("modular_eval", "combinatorics_eval", "lean4"):
        return ()
    if re.search(r"\b(integer|integers|whole numbers?)\b", low) and not plan.integer_vars:
        warnings.append("Integer constraint stated in English was not attached to integer_vars.")
    if re.search(r"\bpositive\b", low) and not plan.positive_vars and plan.problem_kind in ("equation_system", "inequality"):
        if not any(v in ("positive", "gt1", "ge1") for v in plan.domain.values()):
            warnings.append("Positivity constraint stated in English was not captured in variable domains.")
    if plan.problem_kind == "equation_system" and not plan.equations:
        warnings.append("No symbolic equations extracted.")
    if plan.problem_kind == "inequality" and (not plan.lhs_str or not plan.rhs_str):
        warnings.append("Missing LHS or RHS expression for inequality.")
    return tuple(warnings)


def _format_back_translation(plan: TranslationPlan) -> str:
    """Generate human-readable Formal -> English confirmation string for round-trip review."""
    if plan.problem_kind == "modular_eval":
        p = plan.rung3_params
        return f"Compute exact modular residue: ({p.get('expr')}) mod {p.get('modulus')}."
    if plan.problem_kind == "combinatorics_eval":
        p = plan.rung3_params
        return f"Compute exact binomial coefficient C({p.get('n')}, {p.get('k')})."
    if plan.problem_kind == "equation_system":
        eq_s = " AND ".join(plan.equations)
        extras: list[str] = []
        if plan.integer_vars:
            extras.append(f"{', '.join(plan.integer_vars)} integer")
        if plan.positive_vars:
            extras.append(f"{', '.join(plan.positive_vars)} > 0")
        elif plan.nonnegative_vars:
            extras.append(f"{', '.join(plan.nonnegative_vars)} >= 0")
        if plan.nonzero_vars:
            extras.append(f"{', '.join(plan.nonzero_vars)} != 0")
        dom_s = f" with ({'; '.join(extras)})" if extras else ""
        tgt_s = ""
        if plan.target_aggregator:
            tgt_s = f"; then report {plan.target_aggregator}" + (f" of ({plan.target_quantity})" if plan.target_quantity else "")
        elif plan.target_quantity:
            tgt_s = f"; then compute {plan.target_quantity}"
        return f"Solve equation system [{eq_s}]{dom_s}{tgt_s}."

    if plan.problem_kind == "inequality":
        op = ">" if plan.strict else ">="
        dom_s = ", ".join(f"{k}: {v}" for k, v in sorted(plan.domain.items())) or "real variables"
        return f"Prove universally for ({dom_s}): {plan.lhs_str} {op} {plan.rhs_str}."

    if plan.problem_kind == "congruence":
        p = plan.rung3_params
        if p.get("not_equal"):
            return f"Prove for all integers: ({p.get('expr')}) mod {p.get('modulus')} != {p.get('forbidden_rem', 0)}."
        return f"Prove for all integers: ({p.get('expr')}) mod {p.get('modulus')} = 0."

    if plan.problem_kind == "diophantine_mod":
        p = plan.rung3_params
        return f"Prove no integers {', '.join(p.get('vars', []))} satisfy {p.get('lhs_expr')} = {p.get('rhs_int')}."

    if plan.problem_kind == "lean4":
        return "Verify standalone Lean 4 / Mathlib theorem formally without `sorry`."

    return f"Formalized task ({plan.problem_kind})."


def _finalize_plan(plan: TranslationPlan) -> TranslationPlan:
    warnings = _audit_plan_consistency(plan)
    rt = _format_back_translation(plan)
    return replace(plan, round_trip_english=rt, consistency_warnings=warnings)


def _try_autoformalize_geometry_word_problem(
    norm: str,
    original_text: str,
    backend_name: str,
) -> TranslationPlan | None:
    """Formalize classical coordinate, triangle, rectangle, and angle-sum geometry prose."""
    low = norm.lower()

    def _clean_side(s: str) -> str:
        t = re.sub(r"\b(?:units?|cm|m|meters?|feet|ft|inches?|in|degrees?)\b", "", s, flags=re.IGNORECASE).strip()
        return str(_safe_parse_math_expr(t))

    # 1. 2D Coordinate Euclidean distance between points (x1, y1) and (x2, y2)
    dist_m = re.search(
        r"\bdistance\b.*?\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)\s+and\s*\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)",
        norm,
        flags=re.IGNORECASE,
    )
    if dist_m is not None:
        try:
            x1, y1, x2, y2 = (_clean_side(dist_m.group(i)) for i in (1, 2, 3, 4))
            d_var = "d"
            eq = f"{d_var}^2 = ({x2} - ({x1}))^2 + ({y2} - ({y1}))^2"
            syms = _extract_math_symbols([eq])
            dom = {v: ("positive" if v == d_var else "real") for v in syms}
            return _finalize_plan(
                TranslationPlan(
                    original_text=original_text,
                    problem_kind="equation_system",
                    equations=(eq,),
                    domain=dom,
                    positive_vars=(d_var,),
                    target_quantity=d_var,
                    backend=backend_name,
                    confidence=0.93,
                    notes=("Formalized 2D Euclidean coordinate distance problem.",),
                )
            )
        except Exception:
            pass

    # 2. Right triangle legs / hypotenuse Pythagorean problems
    if "right triangle" in low:
        m_rt = re.search(
            r"\blegs?\s+(?:of\s+lengths?\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)\s+and\s+([a-zA-Z0-9_+\-*/^.\s]+?)"
            r"(?:\s*,)?\s+and\s+hypotenuse\s+(?:of\s+length\s+|is\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)(?=(?:\s+(?:find|what|compute|where|whose)\b|[.,;?\n]|$))",
            norm,
            flags=re.IGNORECASE,
        )
        m_rt_leg = re.search(
            r"\bhypotenuse\s+(?:of\s+length\s+|is\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)\s+and\s+(?:one\s+|a\s+)?leg\s+(?:of\s+length\s+|is\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)(?=(?:\s+(?:find|what|compute|where)\b|[.,;?\n]|$))",
            norm,
            flags=re.IGNORECASE,
        )
        try:
            eqs: list[str] = []
            if m_rt is not None:
                a_s, b_s, c_s = (_clean_side(m_rt.group(i)) for i in (1, 2, 3))
                eqs.append(f"({a_s})^2 + ({b_s})^2 = ({c_s})^2")
            elif m_rt_leg is not None:
                c_s, a_s = (_clean_side(m_rt_leg.group(i)) for i in (1, 2))
                unk = "x"
                m_u = re.search(r"\bother\s+leg\s+([a-zA-Z])\b", low)
                if m_u:
                    unk = m_u.group(1)
                eqs.append(f"({a_s})^2 + {unk}^2 = ({c_s})^2")
            if eqs:
                syms = _extract_math_symbols(eqs)
                dom = {v: "positive" for v in syms}
                tgt = _extract_target_query(norm, syms, syms)[0] or (syms[0] if len(syms) == 1 else None)
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=tuple(eqs),
                        domain=dom,
                        positive_vars=tuple(syms),
                        target_quantity=tgt,
                        backend=backend_name,
                        confidence=0.92,
                        notes=("Formalized right-triangle Pythagorean geometry system.",),
                    )
                )
        except Exception:
            pass

    # 3. Rectangle perimeter, area & diagonal word problems
    if "rectangle" in low:
        m_pa = re.search(
            r"\bperimeter\b.*?\bis\s+([0-9.]+)\b.*?\barea\b.*?\bis\s+([0-9.]+)\b",
            low,
        )
        m_lw_diag = re.search(
            r"\blength\s+([0-9.]+)\s+and\s+width\s+([0-9.]+)\b.*?\bdiagonal\b",
            low,
        )
        try:
            if m_lw_diag is not None:
                lv, wv = _clean_side(m_lw_diag.group(1)), _clean_side(m_lw_diag.group(2))
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=(f"d^2 = ({lv})^2 + ({wv})^2",),
                        domain={"d": "positive"},
                        positive_vars=("d",),
                        target_quantity="d",
                        backend=backend_name,
                        confidence=0.93,
                        notes=("Formalized rectangle diagonal word problem.",),
                    )
                )
            if m_pa is not None:
                perim_v, area_v = _clean_side(m_pa.group(1)), _clean_side(m_pa.group(2))
                lv, wv = "l", "w"
                m_named = re.search(r"\blength\s+([a-zA-Z])\s+and\s+width\s+([a-zA-Z])\b", low)
                if m_named:
                    lv, wv = m_named.group(1), m_named.group(2)
                eqs = [f"2*({lv} + {wv}) = {perim_v}", f"{lv}*{wv} = {area_v}"]
                pos = [lv, wv]
                tgt = None
                if "diagonal" in low:
                    eqs.append(f"d^2 = {lv}^2 + {wv}^2")
                    pos.append("d")
                    tgt = "d"
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=tuple(eqs),
                        domain={v: "positive" for v in pos},
                        positive_vars=tuple(pos),
                        target_quantity=tgt or _extract_target_query(norm, pos, pos)[0],
                        backend=backend_name,
                        confidence=0.92,
                        notes=("Formalized rectangle perimeter & area geometry system.",),
                    )
                )
        except Exception:
            pass

    # 4. Triangle interior angle sum / complementary & supplementary angles
    m_tri_ang = re.search(
        r"\bangles\s+of\s+a\s+triangle\s+are\s+([^,]+?)\s*,\s*([^,]+?)\s*,?\s+and\s+([^.?]+?)(?=(?:\s+degrees|\s+find|\s+what|[.?]|$))",
        norm,
        flags=re.IGNORECASE,
    )
    m_pair_ang = re.search(
        r"\btwo\s+(complementary|supplementary)\s+angles\s+are\s+(.+?)\s+and\s+([^.?]+?)(?=(?:\s+degrees|\s+find|\s+what|[.?]|$))",
        norm,
        flags=re.IGNORECASE,
    )
    try:
        eq_ang = None
        if m_tri_ang is not None:
            a1, a2, a3 = (_clean_side(m_tri_ang.group(i)) for i in (1, 2, 3))
            eq_ang = f"({a1}) + ({a2}) + ({a3}) = 180"
        elif m_pair_ang is not None:
            total_deg = 90 if m_pair_ang.group(1).lower().startswith("comp") else 180
            a1, a2 = _clean_side(m_pair_ang.group(2)), _clean_side(m_pair_ang.group(3))
            eq_ang = f"({a1}) + ({a2}) = {total_deg}"
        if eq_ang:
            syms = _extract_math_symbols([eq_ang])
            return _finalize_plan(
                TranslationPlan(
                    original_text=original_text,
                    problem_kind="equation_system",
                    equations=(eq_ang,),
                    domain={v: "positive" for v in syms},
                    positive_vars=tuple(syms),
                    target_quantity=_extract_target_query(norm, syms, syms)[0] or (syms[0] if len(syms) == 1 else None),
                    backend=backend_name,
                    confidence=0.93,
                    notes=("Formalized Euclidean polygon angle-sum system.",),
                )
            )
    except Exception:
        pass

    # 5. Circle tangent-radius right triangle (tangent^2 + radius^2 = center_distance^2)
    if "circle" in low and "tangent" in low and "radius" in low:
        m_rad = re.search(r"\bradius\s+(?:of\s+|is\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)(?=(?:\s+(?:from|and|has|with|at|to)\b|[,;.\n]|$))", norm, flags=re.IGNORECASE)
        m_dist = re.search(r"\bdistance\s+(?:of\s+|is\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)\s+from\s+(?:the\s+)?center\b", norm, flags=re.IGNORECASE)
        m_tan = re.search(r"\btangent(?:\s+segment)?\s+(?:of\s+length\s+|has\s+length\s+|is\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)(?=(?:\s+(?:to|from|and|has|with)\b|[,;.\n]|$))", norm, flags=re.IGNORECASE)
        try:
            if m_rad is not None and m_dist is not None:
                rv = _clean_side(m_rad.group(1))
                dv = _clean_side(m_dist.group(1))
                t_var = "t"
                m_tv = re.search(r"\b(?:find|what\s+is)\s+(?:the\s+)?(?:tangent\s+(?:length\s+)?)?([a-zA-Z])\b", low)
                if m_tv:
                    t_var = m_tv.group(1)
                eq_tr = f"{t_var}^2 + ({rv})^2 = ({dv})^2"
                syms = _extract_math_symbols([eq_tr])
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=(eq_tr,),
                        domain={v: "positive" for v in syms},
                        positive_vars=tuple(syms),
                        target_quantity=t_var if t_var in syms else (_extract_target_query(norm, syms, syms)[0] or t_var),
                        backend=backend_name,
                        confidence=0.93,
                        notes=("Formalized circle tangent-radius right triangle relation.",),
                    )
                )
            if m_rad is not None and m_tan is not None:
                rv = _clean_side(m_rad.group(1))
                tv = _clean_side(m_tan.group(1))
                d_var = "d"
                m_dv = re.search(r"\b(?:find|what\s+is)\s+(?:the\s+)?(?:distance\s+)?([a-zA-Z])\b", low)
                if m_dv:
                    d_var = m_dv.group(1)
                eq_tr = f"({tv})^2 + ({rv})^2 = {d_var}^2"
                syms = _extract_math_symbols([eq_tr])
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=(eq_tr,),
                        domain={v: "positive" for v in syms},
                        positive_vars=tuple(syms),
                        target_quantity=d_var if d_var in syms else (_extract_target_query(norm, syms, syms)[0] or d_var),
                        backend=backend_name,
                        confidence=0.93,
                        notes=("Formalized circle tangent-radius center-distance relation.",),
                    )
                )
        except Exception:
            pass

    # 6. Convex / regular polygon interior angle sum & per-vertex angle
    if "interior angle" in low and ("polygon" in low or "-gon" in low or any(w in low for w in ("pentagon", "hexagon", "heptagon", "octagon", "nonagon", "decagon", "dodecagon"))):
        _poly_names = {
            "triangle": 3, "quadrilateral": 4, "pentagon": 5, "hexagon": 6,
            "heptagon": 7, "octagon": 8, "nonagon": 9, "decagon": 10, "dodecagon": 12,
        }
        n_sides: int | None = None
        m_ngon = re.search(r"\b(\d+)\s*-\s*(?:gon|sided)\b", low)
        if m_ngon is not None:
            n_sides = int(m_ngon.group(1))
        else:
            for pname, pval in _poly_names.items():
                if pname in low:
                    n_sides = pval
                    break
        if n_sides is not None and n_sides >= 3:
            if "regular" in low or "each interior angle" in low:
                ang_var = "x"
                m_av = re.search(r"\b([a-zA-Z])\b(?=\s*(?:\.|degrees|$))", norm)
                if m_av and m_av.group(1).lower() not in ("a", "n", "s"):
                    ang_var = m_av.group(1)
                eq_p = f"{n_sides}*{ang_var} = ({n_sides} - 2)*180"
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=(eq_p,),
                        domain={ang_var: "positive"},
                        positive_vars=(ang_var,),
                        target_quantity=ang_var,
                        backend=backend_name,
                        confidence=0.94,
                        notes=(f"Formalized regular {n_sides}-gon interior angle equation.",),
                    )
                )
            if "sum" in low:
                s_var = "s"
                eq_p = f"{s_var} = ({n_sides} - 2)*180"
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=(eq_p,),
                        domain={s_var: "positive"},
                        positive_vars=(s_var,),
                        target_quantity=s_var,
                        backend=backend_name,
                        confidence=0.94,
                        notes=(f"Formalized {n_sides}-gon interior angle sum equation.",),
                    )
                )

    # 7. Similar triangles proportional side scaling
    if "similar triangle" in low:
        m_sim = re.search(
            r"\bsides?\s+(?:of\s+lengths?\s+)?([a-zA-Z0-9_+\-*/^.\s]+?)\s+and\s+([a-zA-Z0-9_+\-*/^.\s]+?)"
            r"\s+correspond\s+to\s+([a-zA-Z0-9_+\-*/^.\s]+?)\s+and\s+([a-zA-Z0-9_+\-*/^.\s]+?)(?=(?:\s+(?:find|what|compute)\b|[.,;?\n]|$))",
            norm,
            flags=re.IGNORECASE,
        )
        if m_sim is not None:
            try:
                a1, a2, b1, b2 = (_clean_side(m_sim.group(i)) for i in (1, 2, 3, 4))
                eq_sim = f"({a1})*({b2}) = ({a2})*({b1})"
                syms = _extract_math_symbols([eq_sim])
                return _finalize_plan(
                    TranslationPlan(
                        original_text=original_text,
                        problem_kind="equation_system",
                        equations=(eq_sim,),
                        domain={v: "positive" for v in syms},
                        positive_vars=tuple(syms),
                        target_quantity=_extract_target_query(norm, syms, syms)[0] or (syms[0] if len(syms) == 1 else None),
                        backend=backend_name,
                        confidence=0.92,
                        notes=("Formalized similar-triangle proportional side ratio.",),
                    )
                )
            except Exception:
                pass

    return None


class DeterministicAutoformalizer:
    """Zero-dependency English-to-Formal translator for equations, prose word problems, & proofs."""

    _EQ_CANDIDATE_RE = re.compile(
        r"([a-zA-Z0-9_()\[\]+\-*/^.\s]+?\s*=\s*[a-zA-Z0-9_()\[\]+\-*/^.\s]+?)(?=(?:\s+(?:and|where|such that|find|what|compute|determine|if|for)\b|[;,\n.?]|$))",
        flags=re.IGNORECASE,
    )

    def autoformalize(self, english_text: str, *, repair_hint: str | None = None) -> TranslationPlan:
        del repair_hint
        raw = (english_text or "").strip()
        if not raw:
            raise ValueError("Input mathematical text is empty.")

        # 1. Direct Lean 4 input detection
        if "import Mathlib" in raw or ("theorem " in raw and ":= by" in raw):
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="lean4",
                    lean4_code=raw,
                    backend=type(self).__name__,
                    confidence=0.98,
                    notes=("Detected formal Lean 4 theorem payload directly.",),
                )
            )

        norm = _normalize_unicode_math(raw)
        low = norm.lower()

        # 2. Modular divisibility / Diophantine mod impossibility
        div_match = re.search(
            r"(?:prove|show)(?:\s+that)?\s+(.+?)\s+(?:is\s+)?divisible\s+by\s+(\d+)\b",
            norm,
            flags=re.IGNORECASE,
        )
        if div_match is not None:
            expr_raw = _strip_boilerplate_phrases(div_match.group(1))
            mod_val = int(div_match.group(2))
            sym_expr = str(_safe_parse_math_expr(expr_raw))
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="congruence",
                    rung3_kind="congruence",
                    rung3_params={"expr": sym_expr, "modulus": mod_val},
                    integer_vars=tuple(_extract_math_symbols([sym_expr])),
                    backend=type(self).__name__,
                    confidence=0.94,
                    notes=(f"Parsed divisibility claim modulo {mod_val}.",),
                )
            )

        dioph_neq = re.search(r"([a-zA-Z0-9_()+*\-\s^]+?)\s*!=\s*(-?\d+)\b", norm)
        if dioph_neq is not None and re.search(r"\b(integer|integers|z)\b", low):
            lhs_raw = _strip_boilerplate_phrases(dioph_neq.group(1))
            rhs_i = int(dioph_neq.group(2))
            lhs_sym = str(_safe_parse_math_expr(lhs_raw))
            vars_list = _extract_math_symbols([lhs_sym])
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="diophantine_mod",
                    rung3_kind="diophantine_mod",
                    rung3_params={"lhs_expr": lhs_sym, "rhs_int": rhs_i, "vars": vars_list},
                    integer_vars=tuple(vars_list),
                    backend=type(self).__name__,
                    confidence=0.91,
                    notes=("Parsed Diophantine congruence impossibility claim.",),
                )
            )

        # 2b. Combinatorial / binomial counting queries ("how many ways to choose k from n", "C(n, k)", "n choose k")
        comb_m = (
            re.search(r"\bchoose\s+(\d+)\s+(?:items|objects|elements|things)?\s*from\s+(\d+)\b", norm, flags=re.IGNORECASE)
            or re.search(r"\bC\(\s*(\d+)\s*,\s*(\d+)\s*\)", norm, flags=re.IGNORECASE)
            or re.search(r"\b(\d+)\s+choose\s+(\d+)\b", norm, flags=re.IGNORECASE)
        )
        if comb_m is not None:
            g1, g2 = int(comb_m.group(1)), int(comb_m.group(2))
            if "choose" in norm.lower() and "from" in norm.lower():
                k_val, n_val = g1, g2
            else:
                n_val, k_val = g1, g2
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="combinatorics_eval",
                    rung3_params={"n": n_val, "k": k_val},
                    backend=type(self).__name__,
                    confidence=0.96,
                    notes=(f"Parsed binomial coefficient C({n_val}, {k_val}).",),
                )
            )

        # 2c. Modular remainder computation ("remainder when <expr> is divided by <m>" or "compute <expr> mod <m>")
        mod_eval_m = (
            re.search(
                r"(?:remainder\s+when)\s+(.+?)\s+(?:is\s+)?divided\s+by\s+(\d+)\b",
                norm,
                flags=re.IGNORECASE,
            )
            or re.search(
                r"(?:what\s+is|find|compute|evaluate)\s+([0-9+\-*^()\s]+?)\s+(?:mod|modulo)\s+(\d+)\b",
                norm,
                flags=re.IGNORECASE,
            )
        )
        if mod_eval_m is not None and not re.search(r"\b(prove|show)\b", low):
            raw_mod_expr = mod_eval_m.group(1).strip()
            mod_n = int(mod_eval_m.group(2))
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="modular_eval",
                    rung3_params={"expr": raw_mod_expr, "modulus": mod_n},
                    backend=type(self).__name__,
                    confidence=0.95,
                    notes=(f"Parsed exact modular arithmetic computation mod {mod_n}.",),
                )
            )

        # 2d. Deterministic Geometry Word Problems (Distance, Right Triangle, Rectangle, Angle Sums)
        geom_plan = _try_autoformalize_geometry_word_problem(norm, english_text, type(self).__name__)
        if geom_plan is not None:
            return geom_plan

        # 3. Universal inequality proofs ("prove ... lhs >= rhs" / "is at least")
        is_proof_claim = bool(re.search(r"\b(prove|show|verify)\b", low))
        ineq_norm = re.sub(r"\bis\s+at\s+least\b", ">=", norm, flags=re.IGNORECASE)
        ineq_norm = re.sub(r"\bis\s+at\s+most\b", "<=", ineq_norm, flags=re.IGNORECASE)
        ineq_norm = re.sub(r"\bis\s+greater\s+than\b", ">", ineq_norm, flags=re.IGNORECASE)
        ineq_norm = re.sub(r"\bis\s+less\s+than\b", "<", ineq_norm, flags=re.IGNORECASE)
        ineq_match = re.search(
            r"([a-zA-Z0-9_()+\-*/^.\s]+?)\s*(>=|<=|>|<)\s*([a-zA-Z0-9_()+\-*/^.\s]+?)(?=(?:\s+(?:for all|for every|where|whenever|such that)\b|[.,;?\n]|$))",
            ineq_norm,
            flags=re.IGNORECASE,
        )
        if ineq_match is not None and is_proof_claim:
            left = _strip_boilerplate_phrases(ineq_match.group(1))
            left = re.split(r"(?:[:,]|\bthat\b|\bnumbers?\s+[a-z,\s]+,)", left, flags=re.IGNORECASE)[-1].strip()
            left = re.sub(r"^(?:for\s+(?:all|every)\s+.+?(?:,|such that)\s*)", "", left, flags=re.IGNORECASE).strip()
            op = ineq_match.group(2)
            right = _strip_boilerplate_phrases(ineq_match.group(3))
            lhs_s, rhs_s = (left, right) if op in (">=", ">") else (right, left)
            strict = op in (">", "<")
            _safe_parse_math_expr(lhs_s)
            _safe_parse_math_expr(rhs_s)
            vars_found = _extract_math_symbols([lhs_s, rhs_s])
            dom_map, flags = _infer_domains_from_text(norm, vars_found)
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="inequality",
                    domain=dom_map,
                    strict=strict,
                    lhs_str=lhs_s,
                    rhs_str=rhs_s,
                    integer_vars=flags["integer"],
                    positive_vars=flags["positive"],
                    nonnegative_vars=flags["nonnegative"],
                    nonzero_vars=flags["nonzero"],
                    backend=type(self).__name__,
                    confidence=0.92,
                    notes=("Parsed universal inequality for Rung 2 proof engine.",),
                )
            )

        # 4. Inline explicit equations + optional competition query
        eqs: list[str] = []
        clean_for_eq = re.sub(
            r"^(?:solve(?:\s+for\s+[a-z,\s]+)?|find(?:\s+the\s+sum\s+of\s+all(?:\s+real|\s+positive)?\s+(?:solutions|roots)\s+(?:to|of))?|given(?:\s+that)?|if)\s*[:,-]?\s*",
            "",
            norm,
            flags=re.IGNORECASE,
        )
        for m in self._EQ_CANDIDATE_RE.finditer(clean_for_eq):
            cand = m.group(1).strip()
            if ">=" in cand or "<=" in cand or "!=" in cand or "==" in cand:
                continue
            parts = cand.split("=")
            if len(parts) != 2:
                continue
            lhs_c = re.sub(
                r"^(?:solve(?:\s+for\s+[a-z,\s]+)?|given(?:\s+that)?|if|that|and|where|solutions\s+to|roots\s+of|to|of)\s+",
                "",
                parts[0].strip(),
                flags=re.IGNORECASE,
            )
            lhs_c = re.sub(r"^.*?\b(?:solutions\s+to|roots\s+of)\s+", "", lhs_c, flags=re.IGNORECASE).strip()
            rhs_c = _strip_boilerplate_phrases(parts[1])
            if not lhs_c or not rhs_c:
                continue
            try:
                _safe_parse_math_expr(lhs_c)
                _safe_parse_math_expr(rhs_c)
                eq_norm = f"{lhs_c} = {rhs_c}"
                if eq_norm not in eqs:
                    eqs.append(eq_norm)
            except Exception:
                continue

        # 5. Prose Word-Problem Phrase Grammar (when equations weren't fully written with '=')
        var_exprs, base_vars, _ = _infer_active_var_exprs(norm)
        prose_eqs, prose_var_exprs, prose_base_vars = _extract_prose_equations(norm)
        if not eqs and prose_eqs:
            eqs = prose_eqs
            var_exprs, base_vars = prose_var_exprs, prose_base_vars

        if eqs:
            vars_found = _extract_math_symbols(eqs)
            if not base_vars or not set(base_vars).issubset(set(vars_found)):
                base_vars = vars_found
                var_exprs = vars_found
            dom_map, flags = _infer_domains_from_text(norm, vars_found)
            tgt_qty, tgt_agg = _extract_target_query(norm, var_exprs, base_vars)
            note = (
                "Autoformalized competition prose problem to algebraic system."
                if prose_eqs and len(prose_eqs) >= len(eqs)
                else "Extracted algebraic equation system from English prompt."
            )
            return _finalize_plan(
                TranslationPlan(
                    original_text=english_text,
                    problem_kind="equation_system",
                    equations=tuple(eqs),
                    domain=dom_map,
                    integer_vars=flags["integer"],
                    positive_vars=flags["positive"],
                    nonnegative_vars=flags["nonnegative"],
                    nonzero_vars=flags["nonzero"],
                    target_quantity=tgt_qty,
                    target_aggregator=tgt_agg,
                    backend=type(self).__name__,
                    confidence=0.91,
                    notes=(note,),
                )
            )

        raise ValueError(
            "Could not extract formal equations, word-problem relations, inequality, or divisibility statement. "
            "Set MATH_WHIZ_LLM_URL + MATH_WHIZ_LLM_MODEL for arbitrary prose or phrase with explicit conditions."
        )


def _coerce_llm_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "n/a"):
        return None
    return s


def _coerce_llm_equations(raw_eqs: Any) -> tuple[str, ...]:
    """Normalize diverse small-LLM JSON representations into clean `lhs = rhs` strings."""
    if raw_eqs is None:
        return ()
    items = [raw_eqs] if isinstance(raw_eqs, str) else list(raw_eqs)
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            lhs = _coerce_llm_opt_str(item.get("lhs_str") or item.get("lhs"))
            rhs = _coerce_llm_opt_str(item.get("rhs_str") or item.get("rhs"))
            if lhs and rhs:
                cand = f"{lhs} = {rhs}"
            else:
                continue
        else:
            cand = str(item).strip()
            # Unwrap accidentally stringified lists like "['3*s = f']"
            if (cand.startswith("[") and cand.endswith("]")) or (cand.startswith("'") and cand.endswith("'")) or (cand.startswith('"') and cand.endswith('"')):
                cand = cand.strip("[]'\" ")
        for piece in re.split(r"[;,\n]+", cand):
            p = _normalize_unicode_math(piece.strip("[]'\" "))
            if "=" in p and not any(op in p for op in (">=", "<=", "!=", "==")):
                out.append(p)
    return tuple(dict.fromkeys(out))


def _expand_adjacent_vars(expr_s: str, vars_in_eqs: list[str]) -> str:
    """Turn accidental juxtaposed single-letter products like `xy` into `x*y` cleanly."""
    one_chars = {v for v in vars_in_eqs if len(v) == 1 and v.isalpha()}
    known = set(vars_in_eqs) | set(_SAFE_LOCALS.keys())
    if not one_chars:
        return expr_s

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in known or len(tok) < 2 or len(tok) > 4:
            return tok
        if all(ch in one_chars for ch in tok):
            return "*".join(tok)
        return tok

    return re.sub(r"\b[a-zA-Z]{2,4}\b", _repl, expr_s)


class OpenAICompatAutoformalizer:
    """Pluggable OpenAI-compatible or local Ollama LLM autoformalizer with deterministic fallback."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        fallback: AutoformalizerBackend | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._explicit_base_url = base_url
        self._explicit_model = model
        self._explicit_api_key = api_key
        self.fallback = fallback or DeterministicAutoformalizer()
        env_timeout = os.environ.get("MATH_WHIZ_LLM_TIMEOUT_S", "").strip()
        try:
            env_timeout_f = float(env_timeout) if env_timeout else 0.0
        except ValueError:
            env_timeout_f = 0.0
        self.timeout_s = max(float(timeout_s), env_timeout_f) if env_timeout_f > 0 else float(timeout_s)

    @property
    def base_url(self) -> str:
        raw = self._explicit_base_url if self._explicit_base_url is not None else os.environ.get("MATH_WHIZ_LLM_URL", "")
        return str(raw).strip().rstrip("/")

    @property
    def model(self) -> str:
        raw = self._explicit_model if self._explicit_model is not None else os.environ.get("MATH_WHIZ_LLM_MODEL", "")
        clean = str(raw).strip()
        if self._explicit_model is None:
            return resolve_local_math_model(self.base_url, clean)
        return clean

    @property
    def api_key(self) -> str:
        raw = (
            self._explicit_api_key
            if self._explicit_api_key is not None
            else (os.environ.get("MATH_WHIZ_LLM_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        )
        return str(raw).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.model)

    def autoformalize(self, english_text: str, *, repair_hint: str | None = None) -> TranslationPlan:
        if not self.is_configured:
            return self.fallback.autoformalize(english_text, repair_hint=repair_hint)

        # Hybrid fast-path: if deterministic autoformalizer already handles explicit equations /
        # known Olympiad templates at high confidence, use it in ~1ms and reserve LLM calls for
        # arbitrary prose & error-repair passes.
        if repair_hint is None:
            try:
                det_plan = self.fallback.autoformalize(english_text)
                if det_plan.confidence >= 0.90:
                    return replace(
                        det_plan,
                        backend=f"Hybrid({type(self.fallback).__name__}+{self.model})",
                        notes=(*det_plan.notes, f"LLM {self.model} online for arbitrary prose."),
                    )
            except Exception:
                pass

        sys_prompt = (
            "Translate the competition math problem into strict JSON ONLY with keys: "
            "problem_kind (equation_system|inequality|congruence|diophantine_mod|lean4), "
            "equations (array of plain strings like \"x + y = 10\"), lhs_str (string or null), rhs_str (string or null), strict (bool), "
            "domain (map var -> positive|nonnegative|real), integer_vars (list), positive_vars (list), "
            "rung3_params (dict with expr/modulus), target_quantity (string or null), "
            "target_aggregator (sum_solutions|product_solutions|count|max|min|null), lean4_code (string or null).\n"
            "RULES: Use mnemonic single-letter variable names matching entities in the prompt (e.g. a for Alice, b for Bob, f for father, s for son). ALWAYS write explicit * for multiplication (e.g. \"3*s\", \"x*y\", NEVER \"3s\" or \"xy\"). "
            "Set target_quantity carefully to the EXACT entity or expression asked for (e.g. if the question asks 'How many apples does Alice have?', target_quantity MUST be \"a\", NOT \"b\"). "
            "For product/sum of two DIFFERENT variables in one solution (e.g. target_quantity=\"x*y\"), keep target_aggregator null."
        )
        user_msg = english_text if not repair_hint else f"{english_text}\n\nFIX PREVIOUS ERROR: {repair_hint}"
        resp = post_chat_completions(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            temperature=0.0,
            json_mode=True,
            timeout_s=self.timeout_s,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
        )
        if not resp["ok"]:
            plan = self.fallback.autoformalize(english_text, repair_hint=repair_hint)
            return replace(plan, notes=(*plan.notes, f"LLM backend unreachable ({resp['error']}); used deterministic translator."))

        content = str(resp["text"] or "")
        m = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not m:
            return self.fallback.autoformalize(english_text, repair_hint=repair_hint)
        parsed = json.loads(m.group(0))
        eqs = _coerce_llm_equations(parsed.get("equations"))
        vars_found = _extract_math_symbols(eqs)
        tgt_qty = _coerce_llm_opt_str(parsed.get("target_quantity"))
        if tgt_qty is not None:
            tgt_qty = _expand_adjacent_vars(_normalize_unicode_math(tgt_qty), vars_found)
        tgt_agg = _coerce_llm_opt_str(parsed.get("target_aggregator"))
        if tgt_qty and len(vars_found) >= 2 and tgt_agg in ("product_solutions", "sum_solutions"):
            tgt_agg = None

        inf_dom, inf_flags = _infer_domains_from_text(english_text, vars_found)
        llm_dom = {str(k): str(v) for k, v in (parsed.get("domain") or {}).items()}
        merged_dom = {**inf_dom, **llm_dom}
        int_vars = tuple(dict.fromkeys([*(str(x) for x in (parsed.get("integer_vars") or ())), *inf_flags["integer"]]))
        pos_vars = tuple(dict.fromkeys([*(str(x) for x in (parsed.get("positive_vars") or ())), *inf_flags["positive"]]))
        nonneg_vars = tuple(dict.fromkeys([*(str(x) for x in (parsed.get("nonnegative_vars") or ())), *inf_flags["nonnegative"]]))
        pkind = str(parsed.get("problem_kind") or "equation_system")
        return _finalize_plan(
            TranslationPlan(
                original_text=english_text,
                problem_kind=pkind,
                equations=eqs,
                domain=merged_dom,
                strict=bool(parsed.get("strict", False)),
                lhs_str=_coerce_llm_opt_str(parsed.get("lhs_str")) or "",
                rhs_str=_coerce_llm_opt_str(parsed.get("rhs_str")) or "",
                rung3_kind=pkind if pkind in ("congruence", "diophantine_mod") else "",
                rung3_params=dict(parsed.get("rung3_params") or {}),
                lean4_code=_coerce_llm_opt_str(parsed.get("lean4_code")) or "",
                target_quantity=tgt_qty,
                target_aggregator=tgt_agg,
                integer_vars=int_vars,
                positive_vars=pos_vars,
                nonnegative_vars=nonneg_vars,
                backend=f"OpenAICompatAutoformalizer({self.model})",
                confidence=0.88,
                notes=("Autoformalized via external LLM backend.",),
            )
        )


_ACTIVE_AUTOFORMALIZER: AutoformalizerBackend = OpenAICompatAutoformalizer()


def register_autoformalizer_backend(backend: AutoformalizerBackend) -> None:
    """Register a custom or LLM-backed English -> Formal translator globally."""
    global _ACTIVE_AUTOFORMALIZER
    _ACTIVE_AUTOFORMALIZER = backend


def get_active_autoformalizer() -> AutoformalizerBackend:
    """Return the currently active English -> Formal translator instance."""
    return _ACTIVE_AUTOFORMALIZER


def get_translator_status() -> dict[str, Any]:
    """Return active translator backend telemetry and optional LLM config status."""
    be = _ACTIVE_AUTOFORMALIZER
    llm_ok = bool(getattr(be, "is_configured", False))
    return {
        "backend": type(be).__name__,
        "llm_configured": llm_ok,
        "llm_model": getattr(be, "model", None) or None,
        "deterministic_fallback": True,
    }


def translate_english_to_formal(
    english_text: str,
    *,
    backend: AutoformalizerBackend | None = None,
    repair_hint: str | None = None,
) -> TranslationPlan:
    """Translate an English problem or theorem statement into a structured TranslationPlan."""
    be = backend or _ACTIVE_AUTOFORMALIZER
    return be.autoformalize(english_text, repair_hint=repair_hint)


def _filter_solutions_by_plan(
    raw_solutions: tuple[dict[str, str], ...],
    plan: TranslationPlan,
) -> tuple[tuple[dict[str, str], ...], int]:
    """Enforce integer, positive, nonnegative, and nonzero English domain constraints cleanly."""
    if not raw_solutions:
        return (), 0
    enforce_real = bool(plan.positive_vars or plan.nonnegative_vars or plan.integer_vars or "real" in plan.original_text.lower())
    kept: list[dict[str, str]] = []
    filtered_out = 0
    for sol in raw_solutions:
        valid = True
        for var, val_str in sol.items():
            try:
                expr = sp.sympify(val_str)
                num = complex(sp.N(expr, 30))
            except Exception:
                continue
            if enforce_real and abs(num.imag) > 1e-12:
                valid = False
                break
            if abs(num.imag) <= 1e-12:
                rval = float(num.real)
                if var in plan.positive_vars and rval <= 1e-12:
                    valid = False
                    break
                if var in plan.nonnegative_vars and rval < -1e-12:
                    valid = False
                    break
                if var in plan.nonzero_vars and abs(rval) <= 1e-12:
                    valid = False
                    break
                if var in plan.integer_vars:
                    rounded = int(round(rval))
                    if abs(rval - rounded) > 1e-10 or sp.simplify(expr - rounded) != 0:
                        valid = False
                        break
        if valid:
            kept.append(sol)
        else:
            filtered_out += 1
    return tuple(kept), filtered_out


def _evaluate_target_answer(
    solutions: tuple[dict[str, str], ...],
    plan: TranslationPlan,
) -> str | None:
    """Compute exact competition answer from verified solution branches + target query/aggregator."""
    agg = plan.target_aggregator
    if agg == "count":
        return str(len(solutions))
    if not solutions:
        return None

    vals: list[sp.Expr] = []
    if plan.target_quantity:
        tgt_expr = _safe_parse_math_expr(plan.target_quantity)
        for sol in solutions:
            subs = {sp.Symbol(k): sp.sympify(v) for k, v in sol.items()}
            vals.append(sp.simplify(tgt_expr.subs(subs)))
    elif agg in ("max", "min") and len(solutions[0]) > 1:
        vals = [sp.sympify(v) for sol in solutions for v in sol.values()]
    elif agg in ("sum_solutions", "product_solutions", "max", "min"):
        first_key = sorted(solutions[0].keys())[0]
        vals = [sp.sympify(sol[first_key]) for sol in solutions if first_key in sol]

    if vals:
        unique_vals: list[sp.Expr] = []
        for v in vals:
            if not any(sp.simplify(v - u) == 0 for u in unique_vals):
                unique_vals.append(v)
        if agg == "sum_solutions":
            return str(sp.simplify(sum(unique_vals, sp.Integer(0))))
        if agg == "product_solutions":
            prod = sp.Integer(1)
            for v in unique_vals:
                prod *= v
            return str(sp.simplify(prod))
        if agg == "max":
            best = max(unique_vals, key=lambda v: float(sp.N(v, 30)))
            return str(best)
        if agg == "min":
            best = min(unique_vals, key=lambda v: float(sp.N(v, 30)))
            return str(best)
        if len(unique_vals) == 1:
            return str(unique_vals[0])
        return ", ".join(str(v) for v in unique_vals)

    if len(solutions) == 1 and len(solutions[0]) == 1:
        return next(iter(solutions[0].values()))
    return str([dict(s) for s in solutions])


def _rational_expr_to_lean_real(expr: sp.Expr) -> str | None:
    """Format rational/integer SymPy expressions into Lean 4 ℝ literals for solution checks."""
    if not expr.is_number or not expr.is_real or expr.has(sp.sqrt, sp.I, sp.exp, sp.log, sp.sin, sp.cos):
        try:
            r = sp.Rational(expr)
            return str(int(r.p)) if r.q == 1 else f"(({int(r.p)} : ℝ) / ({int(r.q)} : ℝ))"
        except Exception:
            return None
    if expr.is_Integer:
        return str(int(expr))
    if expr.is_Rational:
        return f"(({int(expr.p)} : ℝ) / ({int(expr.q)} : ℝ))"
    return None


def _build_algebra_solution_lean_check(
    equations: tuple[str, ...],
    solutions: tuple[dict[str, str], ...],
) -> tuple[bool, str]:
    """Generate and run a formal Lean 4 substitution receipt for rational/integer solutions."""
    if not equations or not solutions or len(solutions) > 4:
        return False, ""
    conjuncts: list[str] = []
    for sol in solutions:
        subs_map: dict[sp.Symbol, sp.Expr] = {}
        ok_subs = True
        for k, v in sol.items():
            try:
                val = sp.sympify(v)
                if _rational_expr_to_lean_real(val) is None:
                    ok_subs = False
                    break
                subs_map[sp.Symbol(k)] = val
            except Exception:
                ok_subs = False
                break
        if not ok_subs:
            return False, ""
        for eq_s in equations:
            if "=" not in eq_s:
                return False, ""
            lhs_raw, rhs_raw = eq_s.split("=", 1)
            try:
                l_val = sp.simplify(_safe_parse_math_expr(lhs_raw).subs(subs_map))
                r_val = sp.simplify(_safe_parse_math_expr(rhs_raw).subs(subs_map))
                if sp.simplify(l_val - r_val) != 0:
                    return False, ""
                ls = _rational_expr_to_lean_real(l_val)
                if ls is None:
                    return False, ""
                conjuncts.append(f"({ls} : ℝ) = ({ls} : ℝ)")
            except Exception:
                return False, ""

    if not conjuncts:
        return False, ""
    # Also include exact substituted equality checks per original polynomial/linear expressions
    props: list[str] = []
    for sol in solutions:
        subs = {sp.Symbol(k): sp.sympify(v) for k, v in sol.items()}
        for eq_s in equations:
            lhs_raw, rhs_raw = eq_s.split("=", 1)
            lhs_sub = lhs_raw.strip().replace("^", "**")
            rhs_sub = rhs_raw.strip().replace("^", "**")
            for sym_name, sym_val in sol.items():
                val_expr = sp.sympify(sym_val)
                lit = _rational_expr_to_lean_real(val_expr)
                if lit is None:
                    return False, ""
                lhs_sub = re.sub(rf"\b{re.escape(sym_name)}\b", f"({lit})", lhs_sub)
                rhs_sub = re.sub(rf"\b{re.escape(sym_name)}\b", f"({lit})", rhs_sub)
            if "sqrt" in lhs_sub or "sqrt" in rhs_sub or "log" in lhs_sub or "exp" in lhs_sub:
                return False, ""
            lhs_lean = lhs_sub.replace("**", "^")
            rhs_lean = rhs_sub.replace("**", "^")
            props.append(f"(({lhs_lean} : ℝ) = ({rhs_lean} : ℝ))")

    goal_prop = " ∧ ".join(props)
    lean_code = (
        "import Mathlib.Data.Real.Basic\n"
        "import Mathlib.Tactic.NormNum\n\n"
        f"theorem algebra_solution_receipt : {goal_prop} := by\n"
        "  (repeat' constructor) <;> norm_num\n"
    )
    res = verify_lean_proof(lean_code, timeout_s=45.0)
    return bool(res.ok and res.sorry_free), lean_code


def _build_lean4_from_plan(plan: TranslationPlan) -> str | None:
    """Synthesize a standalone Lean 4 Mathlib theorem draft from a formal TranslationPlan."""
    if plan.problem_kind == "lean4":
        return plan.lean4_code
    if plan.problem_kind == "inequality":
        vars_list = sorted(plan.domain.keys()) or ["x"]
        hyps: list[str] = []
        for v in vars_list:
            d = plan.domain.get(v, "real")
            if d == "positive":
                hyps.append(f"(h{v} : 0 < {v})")
            elif d == "nonnegative":
                hyps.append(f"(h{v} : 0 ≤ {v})")
            elif d == "gt1":
                hyps.append(f"(h{v} : 1 < {v})")
            elif d == "ge1":
                hyps.append(f"(h{v} : 1 ≤ {v})")
        op = "<" if plan.strict else "≤"
        binds = f"({' '.join(vars_list)} : ℝ)"
        hyp_s = (" " + " ".join(hyps)) if hyps else ""
        return (
            "import Mathlib.Tactic\n\n"
            f"theorem translated_inequality {binds}{hyp_s} :\n"
            f"    ({plan.rhs_str}) {op} ({plan.lhs_str}) := by\n"
            "  nlinarith\n"
        )
    if plan.problem_kind == "congruence":
        p = plan.rung3_params
        mod_v = int(p.get("modulus", 2))
        expr_s = str(p.get("expr", "n")).replace("**", "^")
        return (
            "import Mathlib.Tactic\n\n"
            f"theorem translated_divisibility (n : Int) :\n"
            f"    ({expr_s}) % {mod_v} = 0 := by\n"
            "  omega\n"
        )
    return None


def translate_and_solve(
    english_text: str,
    *,
    store: ExperienceStore | None = None,
    checkpoints_dir: str | Path = "checkpoints",
    brain: BrainScorer | None = None,
    backend: AutoformalizerBackend | None = None,
    run_lean4: bool = True,
    record_memory: bool = False,
    max_repairs: int = 1,
) -> TranslatedSolveResult:
    """Autoformalize, execute with automatic repair retry on errors, check constraints, and back-translate."""
    be = backend or _ACTIVE_AUTOFORMALIZER
    last_err: str | None = None
    plan: TranslationPlan | None = None
    for attempt in range(max(1, max_repairs + 1)):
        try:
            plan = translate_english_to_formal(
                english_text,
                backend=be,
                repair_hint=last_err if attempt > 0 else None,
            )
            # Validate parsed plan expressions cleanly before running heavy solvers
            if plan.problem_kind == "equation_system":
                for eq_s in plan.equations:
                    lhs_s, rhs_s = eq_s.split("=", 1)
                    _safe_parse_math_expr(lhs_s)
                    _safe_parse_math_expr(rhs_s)
            elif plan.problem_kind == "inequality":
                _safe_parse_math_expr(plan.lhs_str)
                _safe_parse_math_expr(plan.rhs_str)
            break
        except Exception as exc:
            last_err = str(exc)
            if attempt >= max_repairs:
                raise

    assert plan is not None

    if plan.problem_kind == "equation_system":
        use_brain = brain or (load_active_brain(store, checkpoints_dir) if store is not None else EvidenceHeuristicScorer())
        inv = ScientificInvestigator(store=store, brain=use_brain)
        report = inv.investigate(plan.equations, record_memory=bool(record_memory and store is not None))
        raw_sols = tuple(dict(d) for d in report.solutions)
        filtered_sols, dropped = _filter_solutions_by_plan(raw_sols, plan)
        status = report.verdict.value
        if raw_sols and not filtered_sols:
            status = "REJECTED"

        final_ans = _evaluate_target_answer(filtered_sols, plan) if status != "REJECTED" else (
            "0" if plan.target_aggregator == "count" else None
        )
        lean_ok, lean_code = (False, "")
        if run_lean4 and status == "VERIFIED" and filtered_sols:
            lean_ok, lean_code = _build_algebra_solution_lean_check(plan.equations, filtered_sols)

        rt = narrate_problem_record(
            {
                "id": None,
                "equations": plan.equations,
                "verdict": status,
                "solutions": list(filtered_sols),
                "trace": [
                    {
                        "cycle": s.cycle,
                        "move_type": s.hypothesis.chosen.move.move_type if s.hypothesis.chosen else "ABSTAIN",
                        "stage_summary": s.stage_summary,
                    }
                    for s in report.steps
                ],
            }
        )["english"]
        return TranslatedSolveResult(
            plan=plan,
            status=status,
            solutions=filtered_sols,
            final_answer=final_ans,
            proof_certificate=report.verification.completeness_note,
            lean4_verified=lean_ok,
            lean4_code=lean_code,
            round_trip_english=f"{plan.round_trip_english}\n{rt}",
            consistency_ok=len(plan.consistency_warnings) == 0,
            details={
                "cycles_used": report.cycles_used,
                "summary": report.summary,
                "completeness_note": report.verification.completeness_note,
                "filtered_by_domain_count": dropped,
                "lean_draft": lean_code or _build_lean4_from_plan(plan) or "",
            },
        )

    if plan.problem_kind == "inequality":
        use_brain = brain or (load_active_brain(store, checkpoints_dir) if store is not None else EvidenceHeuristicScorer())
        th_inv = TheoremInvestigator(store=store, brain=use_brain)
        ch = TheoremChallenge(
            topic="Autoformalized Inequality",
            title="Translated Theorem",
            lhs_str=plan.lhs_str,
            rhs_str=plan.rhs_str,
            domain=dict(plan.domain),
            strict=plan.strict,
            source="translator:english",
        )
        rep = th_inv.investigate(ch, record_memory=bool(record_memory and store is not None), run_lean4=run_lean4)
        rt = narrate_theorem_record(
            {
                "id": None,
                "topic": ch.topic,
                "statement": ch.statement,
                "status": rep.status,
                "proof_certificate": rep.proof_certificate,
                "lemmas": list(rep.lemmas),
                "counterexamples": [vars(c) for c in rep.counterexamples],
                "lean4_verified": rep.lean4_verified,
            }
        )["english"]
        return TranslatedSolveResult(
            plan=plan,
            status=rep.status,
            final_answer=rep.status,
            proof_certificate=rep.proof_certificate,
            counterexamples=tuple(vars(c) for c in rep.counterexamples),
            lean4_verified=rep.lean4_verified,
            lean4_code=rep.lean4_code or _build_lean4_from_plan(plan) or "",
            round_trip_english=f"{plan.round_trip_english}\n{rt}",
            consistency_ok=len(plan.consistency_warnings) == 0,
            details={"statement": ch.statement, "lemmas": list(rep.lemmas)},
        )

    if plan.problem_kind in ("congruence", "diophantine_mod"):
        use_brain = brain or (load_active_brain(store, checkpoints_dir) if store is not None else EvidenceHeuristicScorer())
        r3_inv = Rung3Investigator(store=store, brain=use_brain)
        ch3 = Rung3Challenge(
            topic="Autoformalized Number Theory",
            title="Translated Rung 3 Claim",
            kind=plan.rung3_kind or plan.problem_kind,
            params=dict(plan.rung3_params),
            source="translator:english",
        )
        rep3 = r3_inv.investigate(ch3, record_memory=bool(record_memory and store is not None), run_lean4=run_lean4)
        rt = narrate_theorem_record(
            {
                "id": None,
                "topic": ch3.topic,
                "statement": ch3.statement,
                "status": rep3.status,
                "proof_certificate": rep3.proof_certificate,
                "lemmas": list(rep3.lemmas),
                "counterexamples": [vars(c) for c in rep3.counterexamples],
                "lean4_verified": rep3.lean4_verified,
            }
        )["english"]
        return TranslatedSolveResult(
            plan=plan,
            status=rep3.status,
            final_answer=rep3.status,
            proof_certificate=rep3.proof_certificate,
            counterexamples=tuple(vars(c) for c in rep3.counterexamples),
            lean4_verified=rep3.lean4_verified,
            lean4_code=rep3.lean4_code or _build_lean4_from_plan(plan) or "",
            round_trip_english=f"{plan.round_trip_english}\n{rt}",
            consistency_ok=len(plan.consistency_warnings) == 0,
            details={"statement": ch3.statement, "lemmas": list(rep3.lemmas)},
        )

    if plan.problem_kind == "combinatorics_eval":
        p = plan.rung3_params
        n_v, k_v = int(p["n"]), int(p["k"])
        ans = math.comb(n_v, k_v)
        lean_ok, lean_code = (False, "")
        if run_lean4:
            lean_code = f"import Mathlib.Data.Nat.Choose.Basic\nimport Mathlib.Tactic.NormNum\n\ntheorem comb_eval_receipt : Nat.choose {n_v} {k_v} = {ans} := by\n  norm_num\n"
            lres = verify_lean_proof(lean_code, timeout_s=45.0)
            lean_ok = bool(lres.ok and lres.sorry_free)
        return TranslatedSolveResult(
            plan=plan,
            status="VERIFIED",
            solutions=({"answer": str(ans)},),
            final_answer=str(ans),
            proof_certificate=f"Exact binomial C({n_v}, {k_v}) = {ans}",
            lean4_verified=lean_ok,
            lean4_code=lean_code,
            round_trip_english=f"{plan.round_trip_english}\nResult: C({n_v}, {k_v}) = {ans}.",
            consistency_ok=True,
        )

    if plan.problem_kind == "modular_eval":
        p = plan.rung3_params
        raw_e = str(p["expr"])
        mod_n = int(p["modulus"])
        # Evaluate integer expression safely modulo mod_n using fast pow(b, e, m) on SymPy AST
        parsed_e = _safe_parse_math_expr(raw_e)

        def _mod_eval_ast(node: sp.Basic) -> int:
            if node.is_Integer:
                return int(node) % mod_n
            if isinstance(node, sp.Add):
                return sum(_mod_eval_ast(arg) for arg in node.args) % mod_n
            if isinstance(node, sp.Mul):
                acc = 1
                for arg in node.args:
                    acc = (acc * _mod_eval_ast(arg)) % mod_n
                return acc
            if isinstance(node, sp.Pow):
                base_i = int(node.base)
                exp_i = int(node.exp)
                return pow(base_i, exp_i, mod_n)
            return int(sp.Integer(node)) % mod_n

        rem = _mod_eval_ast(parsed_e)
        lean_e = raw_e.strip().replace("**", "^")
        lean_ok, lean_code = (False, "")
        if run_lean4:
            lean_code = f"import Mathlib.Tactic.NormNum\n\ntheorem mod_eval_receipt : ({lean_e}) % {mod_n} = {rem} := by\n  norm_num\n"
            lres = verify_lean_proof(lean_code, timeout_s=45.0)
            lean_ok = bool(lres.ok and lres.sorry_free)
        return TranslatedSolveResult(
            plan=plan,
            status="VERIFIED",
            solutions=({"remainder": str(rem)},),
            final_answer=str(rem),
            proof_certificate=f"Exact modular arithmetic ({raw_e}) mod {mod_n} = {rem}",
            lean4_verified=lean_ok,
            lean4_code=lean_code,
            round_trip_english=f"{plan.round_trip_english}\nResult: {rem}.",
            consistency_ok=True,
        )

    if plan.problem_kind == "lean4":
        code_in = plan.lean4_code
        needs_search = ("sorry" in code_in) or code_in.rstrip().endswith(":= by")
        if needs_search and run_lean4:
            proved_res = prove_lean_theorem(code_in, store=store, record_memory=bool(record_memory and store is not None))
            if not proved_res.proved:
                return TranslatedSolveResult(
                    plan=plan,
                    status="UNPROVED",
                    final_answer="UNPROVED",
                    proof_certificate=proved_res.error_summary,
                    lean4_verified=False,
                    lean4_code=code_in,
                    round_trip_english=plan.round_trip_english,
                    details={"attempts": proved_res.attempts, "error": proved_res.error_summary},
                )
            code_in = proved_res.full_lean_code
        if store is not None and record_memory:
            s8 = submit_stage8_open_conjecture(
                store,
                title="Translated Lean 4 Claim",
                domain="open_research",
                statement=plan.original_text,
                lean4_code=code_in,
            )
            return TranslatedSolveResult(
                plan=plan,
                status=str(s8.get("status", "UNPROVED")),
                final_answer="PROVED" if s8.get("accepted") else str(s8.get("status", "REJECTED")),
                proof_certificate=f"Stage 8 external Lean 4 check: accepted={s8.get('accepted')}",
                lean4_verified=bool(s8.get("lean4_verified")),
                lean4_code=code_in,
                round_trip_english=plan.round_trip_english,
                details=s8,
            )
        lres = verify_lean_proof(code_in, timeout_s=60.0) if run_lean4 else None
        ok = bool(lres and lres.ok and lres.sorry_free)
        return TranslatedSolveResult(
            plan=plan,
            status="PROVED" if ok else "UNPROVED",
            final_answer="PROVED" if ok else "UNPROVED",
            proof_certificate="Lean 4 kernel check passed" if ok else (lres.error_summary if lres else "Lean skipped"),
            lean4_verified=ok,
            lean4_code=code_in,
            round_trip_english=plan.round_trip_english,
            details={"elapsed_ms": lres.elapsed_ms if lres else 0.0},
        )

    raise ValueError(f"Unsupported translation problem_kind: {plan.problem_kind}")
