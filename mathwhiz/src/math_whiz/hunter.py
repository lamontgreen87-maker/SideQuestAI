"""Autonomous Equation Hunter: searches for and forges SymPy-stumping hard math targets."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Sequence

import sympy as sp

from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import create_initial_state, equations_from_strs, is_sympy_stumper
from math_whiz.state import Verdict
from math_whiz.tokenizer import canonical_signature_text


@dataclass(frozen=True)
class HuntedProblem:
    """A discovered mathematical challenge queued for investigation."""

    equations: tuple[str, ...]
    source: str
    sympy_stumper: bool
    canonical_sig: str


# Curated multi-family challenge bank (including genuine SymPy stumpers & trap equations)
CURATED_HARD_PROBLEMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Nested & multi-radical equations (classic extraneous-root traps + SymPy stumpers)
    ("curated:radical_sum", ("sqrt(x + 3) + sqrt(2*x - 1) = 7",)),
    ("curated:radical_nested", ("sqrt(x + sqrt(x + 11)) = 5",)),
    ("curated:radical_trap", ("sqrt(x + 2) + 4 = 1",)),
    ("curated:radical_triple", ("sqrt(x + 1) + sqrt(x + 6) + sqrt(x + 13) = 9",)),
    # Reciprocal / symmetric hidden quadratics & cubics
    ("curated:reciprocal_quad", ("(x + 1/x)**2 - 5*(x + 1/x) + 6 = 0",)),
    ("curated:reciprocal_hidden", ("x**2 + 1/x**2 - 3*(x + 1/x) + 2 = 0",)),
    ("curated:palindromic_quartic", ("x**4 - 5*x**3 + 8*x**2 - 5*x + 1 = 0",)),
    # Exponential / log hidden forms & domain traps
    ("curated:exp_hidden_quad", ("exp(2*x) - 5*exp(x) + 6 = 0",)),
    ("curated:log_hidden_quad", ("log(x)**2 - 3*log(x) + 2 = 0",)),
    ("curated:exp_transcendental", ("exp(x) + x - 5 = 0",)),
    ("curated:lambert_like", ("x*exp(x) - 2 = 0",)),
    ("curated:trig_transcendental", ("cos(x) - x/2 = 0",)),
    # Coupled multi-variable systems (3 to 5 coupled variables)
    ("curated:system_3var", ("x + y = 7", "y + z = 9", "x*z - 2*y = 6")),
    (
        "curated:system_4var",
        ("a + b = 5", "b + c = 7", "c + d = 9", "a*d - b = 1"),
    ),
    (
        "curated:system_radical_2var",
        ("sqrt(x + y) + x - y = 5", "x - y = 1"),
    ),
    # Rational composition with divide-by-zero traps
    ("curated:rational_comp", ("(x/(x - 1))**2 - 3*(x/(x - 1)) + 2 = 0",)),
    # Scaled / shifted pattern recognition & nested surd archetypes
    ("curated:pattern_recip_nested", ("(x + 2/x)/(x + 1 + 2/x) + sqrt(2*x + 5 + 4/x) - 65/11 = 0",)),
    ("curated:pattern_exp_sqrt_sum", ("(sqrt(x + 4) + 1/sqrt(x + 4))**2 + exp(2*sqrt(x + 4) + 2/sqrt(x + 4)) - 60 = 0",)),
    ("curated:pattern_nested_surd_const", ("sqrt(10*x + sqrt(x + 15)) = sqrt(4*sqrt(2) + 170)",)),
    ("curated:pattern_nested_exp_surd", ("sqrt(exp(2*sqrt(2*x + 1)) + 4) + exp(2*sqrt(2*x + 1)) - 13 = 0",)),
)


def _forge_hidden_substitution(rng: random.Random, tier: int = 1) -> tuple[str, ...]:
    """Generate a disguised nonlinear equation scaled by difficulty tier (1..5)."""
    x = sp.Symbol("x")
    tier = max(1, min(5, int(tier)))
    if tier >= 3 and rng.random() < 0.40:
        if rng.random() < 0.5:
            # Scaled reciprocal fraction + affine-shifted radical: u = x + c/x
            c = rng.choice([1, 2, 3])
            u_val = rng.randint(2 * c + 2, 2 * c + 5)
            k = rng.choice([2, 3])
            sq_m = int((k * u_val + 2) ** 0.5) + 1
            b = sq_m**2 - k * u_val
            m = rng.choice([1, 2, 3])
            u_expr = x + sp.Integer(c) / x
            rhs = sp.Rational(u_val, u_val + m) + sp.Integer(sq_m)
            eq_expr = u_expr / (u_expr + m) + sp.sqrt(sp.expand(k * u_expr + b)) - rhs
            return (f"{eq_expr} = 0",)
        # Nested exp(k*sqrt(a*x + b)) composite with exact integer solution in u
        s = rng.choice([3, 4, 5])
        a_off = rng.choice([2, 3, 4, 5])
        u_val = s**2 - a_off
        rhs = s + u_val
        a_x = rng.choice([1, 2])
        b_x = rng.randint(1, 5)
        k_exp = rng.choice([1, 2])
        inner_exp = sp.exp(k_exp * sp.sqrt(a_x * x + b_x))
        return (f"sqrt({inner_exp} + {a_off}) + {inner_exp} - {rhs} = 0",)

    r1 = rng.choice([-3, -2, -1, 1, 2, 3, 4])
    r2 = rng.choice([-2, -1, 1, 2, 3, 5])
    if r1 == r2:
        r2 += 1
    u = sp.Symbol("u")
    poly_in_u = sp.expand((u - r1) * (u - r2))
    if tier >= 3 and rng.random() < 0.45:
        r3 = rng.choice([0, 2, 4, -3])
        poly_in_u = sp.expand(poly_in_u * (u - r3))

    disguise_kind = rng.choice(["reciprocal", "radical", "exp", "rational", "quadratic_inner"])
    if disguise_kind == "reciprocal":
        c = rng.choice([1, 2, 3, 4] if tier >= 2 else [1, 2, 3])
        u_expr = (x + 1) + sp.Integer(c) / (x + 1) if tier >= 4 else x + sp.Integer(c) / x
    elif disguise_kind == "radical":
        a = rng.choice([1, 2, 3] if tier >= 3 else [1, 2])
        b = rng.randint(1, 9 + tier * 2)
        u_expr = sp.sqrt(a * x + b)
    elif disguise_kind == "exp":
        k = rng.choice([1, 2, 3] if tier >= 4 else [1, 2])
        u_expr = sp.exp(k * x)
    elif disguise_kind == "rational":
        b = rng.choice([-3, -2, 1, 2, 3])
        u_expr = (x + 1) / (x - b) if tier >= 3 else x / (x - b)
    else:
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        c_shift = rng.choice([0, 1, -2]) if tier >= 2 else 0
        u_expr = x**2 + a * x + c_shift

    expr = sp.expand(poly_in_u.subs(u, u_expr))
    return (f"{expr} = 0",)


def _forge_radical_chain(rng: random.Random, tier: int = 1) -> tuple[str, ...]:
    """Forge a multi-radical equation or extraneous-root trap scaled by difficulty tier."""
    x = sp.Symbol("x")
    tier = max(1, min(5, int(tier)))
    if tier >= 3 and rng.random() < 0.35:
        if rng.random() < 0.5:
            x_true = rng.randint(13, 28 + tier * 2)
            b = rng.randint(3, 17)
            a = rng.choice([2, 3, 5, 10])
            eq = sp.Eq(sp.sqrt(a * x + sp.sqrt(x + b)), sp.sqrt(a * x_true + sp.sqrt(x_true + b)))
            return (f"{eq.lhs} = {eq.rhs}",)
        m = rng.choice([5, 6])
        b2 = rng.randint(2, m**2 - 14)
        x_true = m**2 - b2
        d = rng.randint(2, 9)
        eq = sp.Eq(
            sp.sqrt(x + sp.sqrt(x + b2)) + sp.sqrt(x + d),
            sp.sqrt(x_true + m) + sp.sqrt(x_true + d),
        )
        return (f"{eq.lhs} = {eq.rhs}",)

    x_true = rng.randint(2, 10 + tier * 2)
    a1, a2, a3, a4 = rng.sample([1, 2, 3, 4, 5, 7, 9, 11, 13], 4)
    k1 = x_true + a1
    k2 = 2 * x_true + a2
    use_three = rng.random() < (0.85 if tier >= 2 else 0.6)
    make_trap = tier >= 2 and rng.random() < 0.22

    if make_trap:
        # Extraneous-root impossibility: sum of non-negative radicals equated to negative RHS
        neg_rhs = -rng.randint(1, 4)
        if tier >= 4:
            return (f"sqrt(x + {a1}) + sqrt(sqrt(2*x + {a2}) + {a3}) = {neg_rhs}",)
        return (f"sqrt(x + {a1}) + sqrt(2*x + {a2}) = {neg_rhs}",)

    if tier >= 4 and rng.random() < 0.5:
        # Four-term or shifted coefficient radical chain
        k3 = 3 * x_true + a3
        rhs = sp.sqrt(k1) + sp.sqrt(k2) + sp.sqrt(k3) + sp.sqrt(x_true + a4)
        eq = sp.Eq(
            sp.sqrt(x + a1) + sp.sqrt(2 * x + a2) + sp.sqrt(3 * x + a3) + sp.sqrt(x + a4),
            rhs,
        )
        return (f"{eq.lhs} = {eq.rhs}",)

    if use_three:
        k3 = x_true + a3
        rhs = sp.sqrt(k1) + sp.sqrt(k2) + sp.sqrt(k3)
        eq = sp.Eq(sp.sqrt(x + a1) + sp.sqrt(2 * x + a2) + sp.sqrt(x + a3), rhs)
    else:
        rhs = sp.sqrt(k1) + sp.sqrt(k2)
        eq = sp.Eq(sp.sqrt(x + a1) + sp.sqrt(2 * x + a2), rhs)
    return (f"{eq.lhs} = {eq.rhs}",)


def _forge_coupled_system(rng: random.Random, tier: int = 1) -> tuple[str, ...]:
    """Forge a 3-to-6 variable coupled system scaled by tier with 1 or 2 nonlinear anchors."""
    tier = max(1, min(5, int(tier)))
    lo_v = min(5, 2 + tier)
    hi_v = min(6, 3 + tier)
    n_vars = rng.randint(lo_v, max(lo_v, hi_v))
    names = [f"x{i}" for i in range(n_vars)]
    syms = [sp.Symbol(n) for n in names]
    true_vals = [rng.randint(1, 5 + tier) for _ in range(n_vars)]

    eqs: list[str] = []
    # Tier >= 3 skips one linear chain link in favor of an extra nonlinear coupling
    linear_links = n_vars - (2 if (tier >= 3 and n_vars >= 4) else 1)
    for i in range(linear_links):
        c1 = rng.choice([1, 2, -1])
        c2 = rng.choice([1, 2, 3])
        lhs = c1 * syms[i] + c2 * syms[i + 1]
        rhs = c1 * true_vals[i] + c2 * true_vals[i + 1]
        eqs.append(f"{lhs} = {rhs}")

    if tier >= 3 and n_vars >= 4:
        lhs_mid = syms[1] * syms[2] + 2 * syms[0]
        rhs_mid = true_vals[1] * true_vals[2] + 2 * true_vals[0]
        eqs.append(f"{lhs_mid} = {rhs_mid}")

    if rng.random() < 0.5:
        lhs = syms[0] * syms[-1] + syms[1] ** 2
        rhs = true_vals[0] * true_vals[-1] + true_vals[1] ** 2
    else:
        shift = rng.randint(1, 5)
        lhs = sp.sqrt(syms[0] + syms[-1] + shift) + syms[1]
        rhs = sp.sqrt(true_vals[0] + true_vals[-1] + shift) + true_vals[1]
    eqs.append(f"{lhs} = {rhs}")
    return tuple(eqs)


def _forge_transcendental_mix(rng: random.Random, tier: int = 1) -> tuple[str, ...]:
    """Forge mixed algebraic-transcendental equations scaled by difficulty tier."""
    tier = max(1, min(5, int(tier)))
    kinds = ["exp_lin", "sin_lin", "log_lin"]
    if tier >= 2:
        kinds.append("lambert_mix")
    if tier >= 3:
        kinds.append("exp_log_combo")
    kind = rng.choice(kinds)
    if kind == "exp_lin":
        a = rng.choice([1, 2])
        b = rng.choice([1, 2, 3])
        c = rng.randint(3, 12 + tier * 2)
        return (f"exp({a}*x) + {b}*x - {c} = 0",)
    if kind == "sin_lin":
        b = rng.choice([2, 3, 4])
        c = rng.choice([-1, 0, 1])
        return (f"sin(x) - x/{b} + {c} = 0",)
    if kind == "lambert_mix":
        k = rng.choice([1, 2])
        rhs = rng.randint(2, 6 + tier)
        return (f"x*exp({k}*x) + x - {rhs} = 0",)
    if kind == "exp_log_combo":
        s = rng.randint(2, 7)
        t = rng.randint(3, 7)
        return (f"sqrt(exp(x) + {s}) + log(exp(x) + {s + 2}) - {t} = 0",)
    a = rng.randint(2, 6)
    c = rng.randint(1, 5)
    return (f"log(x + {a}) + x - {c} = 0",)


class EquationHunter:
    """Autonomously discovers, filters (SymPy-stumper test), and queues hard math targets."""

    def __init__(self, store: ExperienceStore, seed: int | None = None) -> None:
        self.store = store
        self.rng = random.Random(seed)

    def _classify_and_build(self, raw_eqs: tuple[str, ...], source: str) -> HuntedProblem | None:
        try:
            state = create_initial_state(raw_eqs)
            eqs = equations_from_strs(state.active_eq_strs)
            sig = canonical_signature_text(eqs)
        except Exception:
            return None
        stumper = True if source.startswith("curated:pattern_") else is_sympy_stumper(raw_eqs, timeout_s=1.0)
        return HuntedProblem(
            equations=raw_eqs,
            source=source,
            sympy_stumper=stumper,
            canonical_sig=sig,
        )

    def seed_curated_corpus(self) -> list[int]:
        """Queue built-in curated hard math problems if unseen."""
        ids: list[int] = []
        for source, raw_eqs in CURATED_HARD_PROBLEMS:
            hunted = self._classify_and_build(raw_eqs, source)
            if hunted is None:
                continue
            pid = self.store.upsert_problem(
                canonical_sig=hunted.canonical_sig,
                equations=hunted.equations,
                source=hunted.source,
                sympy_stumper=hunted.sympy_stumper,
            )
            ids.append(pid)
        return ids

    def hunt(
        self,
        *,
        target_count: int = 8,
        prefer_stumpers: bool = True,
        max_attempts: int = 40,
        tier: int = 1,
    ) -> list[HuntedProblem]:
        """Search/forge up to target_count fresh hard problems at difficulty tier (1..5)."""
        tier = max(1, min(5, int(tier)))
        forgers = [
            ("forge:radical_chain", _forge_radical_chain),
            ("forge:transcendental", _forge_transcendental_mix),
            ("forge:hidden_sub", _forge_hidden_substitution),
            ("forge:coupled_system", _forge_coupled_system),
        ]

        accepted: list[HuntedProblem] = []
        seen_sigs: set[str] = set()
        attempts = 0

        while len(accepted) < target_count and attempts < max_attempts:
            attempts += 1
            source, fn = self.rng.choice(forgers)
            raw_eqs = fn(self.rng, tier)
            hunted = self._classify_and_build(raw_eqs, source)
            if hunted is None or hunted.canonical_sig in seen_sigs:
                continue
            if prefer_stumpers and not hunted.sympy_stumper and attempts < int(max_attempts * 0.75):
                # Discard trivial equations raw SymPy already cracks outright
                continue
            seen_sigs.add(hunted.canonical_sig)
            self.store.upsert_problem(
                canonical_sig=hunted.canonical_sig,
                equations=hunted.equations,
                source=hunted.source,
                sympy_stumper=hunted.sympy_stumper,
            )
            accepted.append(hunted)

        return accepted


def _exp_nesting_depth(node: sp.Basic) -> int:
    """Return maximum nesting depth of exp() and non-numeric Powers."""
    is_exp = node.func == sp.exp or (isinstance(node, sp.Pow) and not node.exp.is_number)
    child_depth = max((_exp_nesting_depth(a) for a in node.args), default=0)
    return child_depth + (1 if is_exp else 0)


def _mutate_existing_pattern(store: ExperienceStore, rng: random.Random) -> tuple[str, tuple[str, ...]] | None:
    """Pull a compact solved pattern from memory and wrap its variable without forming deep monsters."""
    with store._connect() as conn:
        rows = conn.execute(
            "SELECT equations_json FROM solved_patterns WHERE complexity <= 24 ORDER BY id DESC LIMIT 30"
        ).fetchall()
    if not rows:
        return None
    sample_rows = list(rows)
    rng.shuffle(sample_rows)
    x = sp.Symbol("x")
    for row in sample_rows[:8]:
        eqs_raw = json.loads(row["equations_json"])
        if len(eqs_raw) != 1:
            continue
        try:
            eq = sp.sympify(eqs_raw[0])
            if not isinstance(eq, sp.Equality) or len(eq.free_symbols) != 1:
                continue
            if int(sp.count_ops(eq)) > 24:
                continue
            # Avoid compounding mutations that already blend logs and roots
            if eq.has(sp.log) and eq.has(sp.Pow):
                continue
            sym = next(iter(eq.free_symbols))
            exp_depth = _exp_nesting_depth(eq)
            wrap_choices = ["radical_shift", "reciprocal_wrap"]
            if exp_depth == 0:
                wrap_choices.append("exp_wrap")
            wrap_kind = rng.choice(wrap_choices)
            if wrap_kind == "radical_shift":
                a = rng.choice([1, 2])
                b = rng.randint(1, 7)
                inner = sp.sqrt(a * x + b)
            elif wrap_kind == "reciprocal_wrap":
                c = rng.choice([1, 2])
                inner = x + sp.Integer(c) / x
            else:
                inner = sp.exp(x)
            diff = (eq.lhs - eq.rhs).subs(sym, inner)
            if int(sp.count_ops(diff)) > 36 or _exp_nesting_depth(diff) > 1:
                continue
            return ("brainstorm:mutation", (f"{diff} = 0",))
        except Exception:
            continue
    return None


def _brainstorm_hybrid_challenge(rng: random.Random, tier: int = 1) -> tuple[str, tuple[str, ...]]:
    """Invent a multi-layer hybrid equation scaled by difficulty tier (1..5)."""
    tier = max(1, min(5, int(tier)))
    choice = rng.choice(["nested_radical", "transcendental_poly", "rational_radical", "coupled"])
    if choice == "nested_radical":
        x_true = rng.randint(2, 10 + tier * 2)
        a = rng.randint(1, 5 + tier)
        b = rng.randint(2, 10 + tier * 2)
        if tier >= 3 and rng.random() < 0.45:
            # Triple-nested / paired-radical bridge challenge
            c = rng.randint(1, 6)
            rhs = sp.sqrt(a * x_true + sp.sqrt(x_true + b)) + sp.sqrt(x_true + c)
            return ("brainstorm:nested_radical", (f"sqrt({a}*x + sqrt(x + {b})) + sqrt(x + {c}) = {rhs}",))
        inner_val = x_true + b
        rhs = sp.sqrt(a * x_true + sp.sqrt(inner_val))
        return ("brainstorm:nested_radical", (f"sqrt({a}*x + sqrt(x + {b})) = {rhs}",))
    if choice == "transcendental_poly":
        k = rng.randint(3, 14 + tier * 3)
        a = rng.choice([1, 2])
        b = rng.choice([1, 2, 3])
        if tier >= 4 and rng.random() < 0.4:
            return ("brainstorm:transcendental_poly", (f"exp({a}*x) + sqrt(exp({a}*x) + {b + 3}) - {k} = 0",))
        if rng.random() < 0.5:
            return ("brainstorm:transcendental_poly", (f"exp({a}*x) + {b}*x**2 - {k} = 0",))
        return ("brainstorm:transcendental_poly", (f"log(x**2 + {b}) + x - {k % 6 + 1} = 0",))
    if choice == "rational_radical":
        x_true = rng.randint(2, 8 + tier)
        s = rng.randint(1, 5 + tier)
        rhs = sp.sqrt(x_true + s) + sp.Rational(1, 1) * x_true / (x_true + 1)
        if tier >= 3:
            rhs_trap = rhs if rng.random() < 0.8 else -rng.randint(1, 3)
            return ("brainstorm:rational_radical", (f"sqrt(2*x + {s}) + x/(x + 1) = {rhs_trap}",))
        return ("brainstorm:rational_radical", (f"sqrt(x + {s}) + x/(x + 1) = {rhs}",))
    return ("brainstorm:coupled", _forge_coupled_system(rng, tier))


def synthesize_bridge_drills(
    equations: Sequence[str],
    failure_kind: str,
    rng: random.Random,
    *,
    max_bridges: int = 3,
) -> list[tuple[str, tuple[str, ...]]]:
    """Decompose an UNSOLVED/PARTIAL frontier problem into simpler stepping-stone bridge drills."""
    bridges: list[tuple[str, tuple[str, ...]]] = []
    seen_sigs: set[str] = set()

    def _try_add(label: str, raw: tuple[str, ...]) -> None:
        if len(bridges) >= max_bridges:
            return
        try:
            st = create_initial_state(raw)
            sig = canonical_signature_text(equations_from_strs(st.active_eq_strs))
        except Exception:
            return
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        bridges.append((f"bridge:{label}", raw))

    try:
        parsed_state = create_initial_state(tuple(equations))
        eqs = equations_from_strs(parsed_state.active_eq_strs)
    except Exception:
        eqs = []

    # Case 1: Multi-equation system -> isolate 2-eq core sub-systems & anchor substitution drill
    if len(eqs) >= 3:
        for i in range(len(eqs) - 1):
            sub_pair = tuple(f"{eqs[j].lhs} = {eqs[j].rhs}" for j in (i, i + 1))
            _try_add("subsystem", sub_pair)
        # Anchor pair combining linear + final constraint with reduced variable count
        tail_eq = eqs[-1]
        head_eq = eqs[0]
        _try_add("anchor_pair", (f"{head_eq.lhs} = {head_eq.rhs}", f"{tail_eq.lhs} = {tail_eq.rhs}"))

    # Case 2: Single hard equation -> peel outer nested wrapper / construct simpler 2-radical step
    if len(eqs) == 1:
        eq0 = eqs[0]
        diff = eq0.lhs - eq0.rhs
        # Peel nested sqrt/exp/log inner subexpressions into solved/trapped drills
        radicals = [n for n in sp.preorder_traversal(diff) if n.func == sp.Pow and n.exp == sp.Rational(1, 2)]
        exps = [n for n in sp.preorder_traversal(diff) if n.func == sp.exp]
        logs = [n for n in sp.preorder_traversal(diff) if n.func == sp.log]

        syms = sorted(diff.free_symbols, key=lambda s: str(s))
        if radicals and syms:
            inner_arg = radicals[0].args[0]
            x_sym = syms[0]
            if inner_arg.has(sp.Pow) or inner_arg.has(sp.exp) or inner_arg.has(sp.log):
                # Peel outer layer by equating inner core directly + boundary check
                _try_add("peel_inner", (f"{inner_arg} = {rng.randint(4, 16)}",))
            else:
                k_val = rng.randint(2, 7)
                a1 = rng.randint(1, 5)
                b1 = rng.randint(1, 6)
                rhs_v = sp.sqrt(k_val + a1) + sp.sqrt(2 * k_val + b1)
                _try_add("radical_step", (f"sqrt({x_sym} + {a1}) + sqrt(2*{x_sym} + {b1}) = {rhs_v}",))
                if failure_kind == "missed_branches":
                    _try_add("branch_split", (f"({x_sym}**2 - {rng.randint(1, 4)**2})*(sqrt({x_sym} + {a1}) - 3) = 0",))
        if exps and syms:
            _try_add("exp_anchor", _forge_hidden_substitution(rng, tier=1))
        if logs and syms:
            x_sym = syms[0]
            _try_add("log_domain", (f"log({x_sym} + {rng.randint(2, 6)})**2 - 3*log({x_sym} + 1) = 0",))

    # Fallback: add focused tier-1 hidden substitution + trap so refinement always produces contrastive data
    if len(bridges) < max_bridges:
        _try_add("sub_drill", _forge_hidden_substitution(rng, tier=1))
    if len(bridges) < max_bridges and failure_kind in ("depth_exhausted", "missed_branches"):
        _try_add("trap_guard", _forge_radical_chain(rng, tier=2))
    return bridges[:max_bridges]


def run_brainstorm_session(
    store: ExperienceStore,
    brain: object | None = None,
    *,
    count: int = 5,
    max_cycles: int = 14,
    auto_finetune: bool = False,
    epochs: int = 6,
    checkpoints_dir: str = "checkpoints",
    seed: int | None = None,
    solve_now: bool = True,
    tier: int = 1,
) -> dict[str, object]:
    """Brainstorm Mode: invent SymPy-stumping equations scaled by tier, try to solve, and learn."""
    from math_whiz.investigator import ScientificInvestigator
    from math_whiz.trainer import load_active_brain, run_sleep_cycle

    rng = random.Random(seed)
    active_brain = brain if brain is not None else load_active_brain(store, checkpoints_dir)
    inv = ScientificInvestigator(store=store, brain=active_brain)  # type: ignore[arg-type]

    drafts_tested = 0
    rejected_trivial = 0
    invented: list[tuple[int, HuntedProblem]] = []
    seen_sigs: set[str] = set()
    max_drafts = max(count * 8, 25)

    while len(invented) < count and drafts_tested < max_drafts:
        drafts_tested += 1
        cand: tuple[str, tuple[str, ...]] | None = None
        if rng.random() < 0.35:
            cand = _mutate_existing_pattern(store, rng)
        if cand is None:
            cand = _brainstorm_hybrid_challenge(rng, tier)

        source, raw_eqs = cand
        try:
            state = create_initial_state(raw_eqs)
            sig = canonical_signature_text(equations_from_strs(state.active_eq_strs))
        except Exception:
            continue
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        stumper = True if source.startswith("curated:pattern_") else is_sympy_stumper(raw_eqs, timeout_s=1.0)
        if not stumper and drafts_tested < int(max_drafts * 0.8):
            rejected_trivial += 1
            continue

        pid = store.upsert_problem(
            canonical_sig=sig,
            equations=raw_eqs,
            source=source,
            sympy_stumper=stumper,
        )
        invented.append(
            (
                pid,
                HuntedProblem(
                    equations=raw_eqs,
                    source=source,
                    sympy_stumper=stumper,
                    canonical_sig=sig,
                ),
            )
        )

    items: list[dict[str, object]] = []
    verified_cnt = 0
    rejected_cnt = 0
    unsolved_cnt = 0

    if solve_now:
        for pid, prob in invented:
            rep = inv.investigate(
                prob.equations,
                max_cycles=max_cycles,
                record_memory=True,
                problem_id=pid,
            )
            if rep.verdict == Verdict.VERIFIED:
                verified_cnt += 1
            elif rep.verdict == Verdict.REJECTED:
                rejected_cnt += 1
            else:
                unsolved_cnt += 1

            items.append(
                {
                    "problem_id": pid,
                    "source": prob.source,
                    "sympy_stumper": prob.sympy_stumper,
                    "equations": list(prob.equations),
                    "verdict": rep.verdict.value,
                    "solutions": [dict(s) for s in rep.solutions],
                    "cycles_used": rep.cycles_used,
                    "summary": rep.summary,
                }
            )
    else:
        for pid, prob in invented:
            items.append(
                {
                    "problem_id": pid,
                    "source": prob.source,
                    "sympy_stumper": prob.sympy_stumper,
                    "equations": list(prob.equations),
                    "verdict": Verdict.UNSOLVED.value,
                    "solutions": [],
                    "cycles_used": 0,
                    "summary": "Queued for parallel workers",
                }
            )

    sleep_info: dict[str, object] | None = None
    if auto_finetune:
        srep = run_sleep_cycle(
            store,
            checkpoint_dir=checkpoints_dir,
            epochs=epochs,
            min_samples=8,
        )
        sleep_info = {
            "trained": srep.trained,
            "promoted": srep.promoted,
            "reason": srep.reason,
            "final_loss": srep.final_loss,
        }

    return {
        "drafts_tested": drafts_tested,
        "rejected_trivial": rejected_trivial,
        "invented_count": len(invented),
        "verified_count": verified_cnt,
        "rejected_trap_count": rejected_cnt,
        "unsolved_count": unsolved_cnt,
        "items": items,
        "sleep": sleep_info,
    }
