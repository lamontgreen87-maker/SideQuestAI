"""SymPy math execution sandbox, move catalog, probing, and Windows-safe timeout worker."""

from __future__ import annotations

import atexit
import cmath
import ctypes
import math
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

import mpmath
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)

from math_whiz.state import (
    CandidateMove,
    ChalkboardState,
    DomainConstraint,
    ProbeReport,
    SubstitutionRecord,
)
from math_whiz.tokenizer import normalize_add_pattern

MOVE_TYPES: tuple[str, ...] = (
    "substitute_subtree",
    "isolate_and_square",
    "clear_denominators",
    "factor_split",
    "expand_simplify",
    "eliminate_variable",
    "log_or_exp_transform",
    "trig_rewrite",
    "sympy_solve_direct",
    "numeric_root_refine",
)
MOVE_TYPE_TO_ID: dict[str, int] = {m: i for i, m in enumerate(MOVE_TYPES)}
NUM_MOVE_TYPES = len(MOVE_TYPES)

_PARSE_TRANSFORMS = standard_transformations + (
    implicit_multiplication,
    convert_xor,
)

_SAFE_LOCALS: dict[str, Any] = {
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
}


def _is_pid_alive(pid: int | None) -> bool:
    """Return True when `pid` is still running so child workers never orphan on parent crash."""
    if not pid or pid <= 0:
        return True
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            handle = k32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong(0)
                if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return int(code.value) == 259  # STILL_ACTIVE
                return False
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return True


def _solve_worker_loop(req_q: mp.Queue, res_q: mp.Queue, parent_pid: int | None = None) -> None:
    """Persistent child worker for bounded SymPy operations with automatic parent-death exit."""
    res_q.put((0, True, "ready"))
    while True:
        try:
            item = req_q.get(timeout=5.0)
        except queue.Empty:
            if parent_pid is not None and not _is_pid_alive(parent_pid):
                break
            continue
        if item is None:
            break
        task_id, op, payload = item
        try:
            if op == "solve":
                eq_strs, var_strs = payload
                eqs = [sp.sympify(s) for s in eq_strs]
                syms = [sp.Symbol(v, real=True) for v in var_strs]
                eq_real = [_to_real_symbols(e) for e in eqs]
                raw = sp.solve(eq_real, syms, dict=True)
                if not raw:
                    # Retry without real assumption in case algebraic intermediate needs general solve
                    syms_gen = [sp.Symbol(v) for v in var_strs]
                    raw = sp.solve(eqs, syms_gen, dict=True)
                out: list[dict[str, str]] = []
                if isinstance(raw, list):
                    for sol in raw:
                        if isinstance(sol, dict):
                            if any(
                                str(val).startswith(("ConditionSet", "ImageSet", "Piecewise"))
                                or val.has(sp.RootOf)
                                for val in sol.values()
                            ):
                                continue
                            out.append({str(k): str(v) for k, v in sol.items()})
                elif isinstance(raw, dict):
                    out.append({str(k): str(v) for k, v in raw.items()})
                res_q.put((task_id, True, out))
            elif op == "simplify_zero":
                expr_str = payload
                expr = sp.sympify(expr_str)
                res_q.put((task_id, True, bool(sp.simplify(expr) == 0)))
            else:
                res_q.put((task_id, False, f"Unknown op: {op}"))
        except Exception as exc:
            res_q.put((task_id, False, repr(exc)))


def _to_real_symbols(expr: sp.Basic) -> sp.Basic:
    reps = {s: sp.Symbol(s.name, real=True) for s in expr.free_symbols if not s.is_real}
    return expr.xreplace(reps) if reps else expr


class _TimedWorkerClient:
    """Lazy persistent worker providing hard timeouts on Windows without fork."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: mp.Process | None = None
        self._req_q: mp.Queue | None = None
        self._res_q: mp.Queue | None = None
        self._next_id = 1

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        ctx = mp.get_context("spawn")
        self._req_q = ctx.Queue()
        self._res_q = ctx.Queue()
        self._proc = ctx.Process(
            target=_solve_worker_loop,
            args=(self._req_q, self._res_q, os.getpid()),
            daemon=True,
        )
        self._proc.start()
        # Wait for SymPy import + worker readiness cleanly, failing fast if the child crashes
        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            try:
                got_id, ok, _ = self._res_q.get(timeout=0.15)
                if got_id != 0 or not ok:
                    self._shutdown_locked()
                return
            except queue.Empty:
                if self._proc is None or not self._proc.is_alive():
                    self._shutdown_locked()
                    return
        self._shutdown_locked()

    def _shutdown_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.is_alive() and self._req_q is not None:
                self._req_q.put(None)
                self._proc.join(timeout=0.5)
        except Exception:
            pass
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=0.5)
        self._proc = None
        self._req_q = None
        self._res_q = None

    def shutdown(self) -> None:
        """Stop the background worker cleanly if running."""
        with self._lock:
            self._shutdown_locked()

    def call(self, op: str, payload: Any, timeout_s: float = 1.5) -> tuple[bool, Any]:
        """Run a SymPy operation in the isolated worker with a hard timeout."""
        with self._lock:
            self._ensure_started()
            if self._req_q is None or self._res_q is None:
                return False, "worker_start_failed"
            task_id = self._next_id
            self._next_id += 1
            self._req_q.put((task_id, op, payload))
            try:
                while True:
                    got_id, ok, result = self._res_q.get(timeout=timeout_s)
                    if got_id == task_id:
                        return ok, result
            except queue.Empty:
                self._shutdown_locked()
                return False, "timeout"


_WORKER_REGISTRY_LOCK = threading.Lock()
_ALL_WORKERS: list[_TimedWorkerClient] = []
_THREAD_LOCAL = threading.local()


def _get_thread_worker() -> _TimedWorkerClient:
    """Return a dedicated SymPy timeout worker per thread for safe parallel execution."""
    worker = getattr(_THREAD_LOCAL, "worker", None)
    if worker is None:
        worker = _TimedWorkerClient()
        _THREAD_LOCAL.worker = worker
        with _WORKER_REGISTRY_LOCK:
            _ALL_WORKERS.append(worker)
    return worker


def shutdown_sandbox_worker() -> None:
    """Explicitly terminate all active persistent SymPy timeout workers."""
    with _WORKER_REGISTRY_LOCK:
        workers = list(_ALL_WORKERS)
        _ALL_WORKERS.clear()
    for w in workers:
        w.shutdown()


atexit.register(shutdown_sandbox_worker)


def parse_equations(raw: str | Sequence[str]) -> list[sp.Equality]:
    """Parse one equation string, semicolon-delimited string, or sequence into Eq list."""
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(";") if p.strip()]
    else:
        parts = [str(p).strip() for p in raw if str(p).strip()]
    if not parts:
        raise ValueError("No equations provided.")

    eqs: list[sp.Equality] = []
    for part in parts:
        if "=" in part:
            chunks = part.split("=")
            if len(chunks) != 2:
                raise ValueError(f"Expected single '=' in equation: {part}")
            lhs = parse_expr(chunks[0], local_dict=_SAFE_LOCALS, transformations=_PARSE_TRANSFORMS)
            rhs = parse_expr(chunks[1], local_dict=_SAFE_LOCALS, transformations=_PARSE_TRANSFORMS)
            eqs.append(sp.Eq(lhs, rhs))
        elif part.startswith("Eq(") and part.endswith(")"):
            parsed = sp.sympify(part)
            if isinstance(parsed, sp.Equality):
                eqs.append(parsed)
            else:
                eqs.append(sp.Eq(parsed, 0))
        else:
            expr = parse_expr(part, local_dict=_SAFE_LOCALS, transformations=_PARSE_TRANSFORMS)
            eqs.append(expr if isinstance(expr, sp.Equality) else sp.Eq(expr, 0))
    return eqs


def equations_from_strs(eq_strs: Sequence[str]) -> list[sp.Equality]:
    """Rehydrate serialized SymPy Eq strings stored on ChalkboardState."""
    out: list[sp.Equality] = []
    for s in eq_strs:
        parsed = sp.sympify(s)
        if isinstance(parsed, sp.Equality):
            out.append(parsed)
        elif parsed is sp.false or parsed is False:
            out.append(sp.Eq(sp.Integer(1), sp.Integer(0), evaluate=False))
        elif parsed is sp.true or parsed is True:
            continue
        else:
            out.append(sp.Eq(parsed, 0, evaluate=False))
    return out


def extract_domain_constraints(eqs: Sequence[sp.Basic], source: str = "original") -> list[DomainConstraint]:
    """Collect nonzero denominators, nonnegative even roots, and positive log arguments."""
    constraints: list[DomainConstraint] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, expr: sp.Basic) -> None:
        if expr.is_number:
            return
        expr_s = str(expr)
        key = (kind, expr_s)
        if key not in seen:
            seen.add(key)
            constraints.append(DomainConstraint(kind=kind, expr_str=expr_s, source=source))

    def walk(node: sp.Basic) -> None:
        if isinstance(node, sp.Pow):
            base, exp = node.args
            if exp.is_number and exp.is_real and float(exp) < 0:
                add("nonzero", base)
            elif isinstance(exp, sp.Rational) and exp.q % 2 == 0 and exp.p > 0:
                add("nonnegative", base)
        elif node.func == sp.log and node.args:
            add("positive", node.args[0])
        for arg in node.args:
            walk(arg)

    for eq in eqs:
        walk(eq)
    return constraints


def create_initial_state(
    raw: str | Sequence[str],
    *,
    extra_constraints: Sequence[DomainConstraint] = (),
) -> ChalkboardState:
    """Build the initial ChalkboardState from equation input."""
    eqs = parse_equations(raw)
    symbols = sorted(
        {s for eq in eqs for s in eq.free_symbols},
        key=lambda sym: sym.name,
    )
    constraints = extract_domain_constraints(eqs, source="original")
    seen_cons = {(c.kind, c.expr_str) for c in constraints}
    for ec in extra_constraints:
        if (ec.kind, ec.expr_str) not in seen_cons:
            constraints.append(ec)
            seen_cons.add((ec.kind, ec.expr_str))
    eq_strs = tuple(str(eq) for eq in eqs)
    return ChalkboardState(
        original_eq_strs=eq_strs,
        active_eq_strs=eq_strs,
        original_vars=tuple(s.name for s in symbols),
        active_vars=tuple(s.name for s in symbols),
        substitutions=(),
        constraints=tuple(constraints),
        visited_fingerprints=(canonical_eq_fingerprint(eqs),),
        depth=0,
    )


def _sanitize_eq_list(raw_eqs: Sequence[sp.Basic]) -> tuple[bool, list[sp.Equality]]:
    """Filter tautologies (True) and reject branches containing contradictions (False)."""
    kept: list[sp.Equality] = []
    for eq in raw_eqs:
        if eq is sp.false or eq is False:
            return False, []
        if eq is sp.true or eq is True:
            continue
        if isinstance(eq, sp.Equality):
            if eq.lhs == eq.rhs:
                continue
            kept.append(eq)
    if not kept:
        return False, []
    return True, kept


def canonical_eq_fingerprint(eqs: Sequence[sp.Basic]) -> str:
    """Compact order-independent fingerprint for loop detection."""
    return " | ".join(sorted(str(eq) for eq in eqs))


def expr_complexity(eqs: Sequence[sp.Basic]) -> int:
    """Deterministic complexity score combining ops, radicals, and nesting depth."""
    total = 0
    for eq in eqs:
        if isinstance(eq, bool) or eq in (sp.true, sp.false):
            total += 1
            continue
        diff = eq.lhs - eq.rhs if isinstance(eq, sp.Equality) else eq
        if isinstance(diff, bool) or diff in (sp.true, sp.false):
            total += 1
            continue
        total += int(sp.count_ops(diff, visual=False))
        for sub in sp.preorder_traversal(diff):
            if isinstance(sub, sp.Pow):
                _, exp = sub.args
                if isinstance(exp, sp.Rational) and exp.q != 1:
                    total += 4
                elif exp.is_number and exp.is_real and float(exp) < 0:
                    total += 3
            elif hasattr(sub, "func") and sub.func in (sp.log, sp.exp, sp.sin, sp.cos, sp.tan):
                total += 4
    return max(1, total)


def bounded_sympy_solve(
    eqs: Sequence[sp.Equality],
    var_names: Sequence[str],
    *,
    timeout_s: float = 1.5,
    use_worker: bool = True,
) -> tuple[bool, list[dict[str, str]]]:
    """Run SymPy solve with a hard timeout; returns (ok, list_of_assignment_dicts)."""
    if not var_names:
        return True, []
    eq_strs = [str(eq) for eq in eqs]
    if use_worker:
        ok, res = _get_thread_worker().call("solve", (eq_strs, list(var_names)), timeout_s=timeout_s)
        if not ok:
            return False, []
        return True, res

    syms = [sp.Symbol(v, real=True) for v in var_names]
    eq_real = [_to_real_symbols(e) for e in eqs]
    try:
        raw = sp.solve(eq_real, syms, dict=True)
        out: list[dict[str, str]] = []
        if isinstance(raw, list):
            for sol in raw:
                if isinstance(sol, dict) and not any(
                    str(val).startswith(("ConditionSet", "ImageSet", "Piecewise"))
                    or val.has(sp.RootOf)
                    for val in sol.values()
                ):
                    out.append({str(k): str(v) for k, v in sol.items()})
        return True, out
    except Exception:
        return False, []


def is_sympy_stumper(raw: str | Sequence[str], timeout_s: float = 1.2) -> bool:
    """Return True if raw sympy.solve() fails, times out, or leaves solutions incomplete."""
    state = create_initial_state(raw)
    eqs = equations_from_strs(state.active_eq_strs)
    ok, sols = bounded_sympy_solve(eqs, state.original_vars, timeout_s=timeout_s, use_worker=True)
    if not ok or not sols:
        return True
    # Check if every original variable is resolved to a closed constant/expression without original vars
    orig_set = {sp.Symbol(v) for v in state.original_vars}
    for sol in sols:
        if set(sol.keys()) != set(state.original_vars):
            return True
        for val_str in sol.values():
            val_expr = sp.sympify(val_str)
            if val_expr.free_symbols & orig_set:
                return True
    return False


_BOUNDED_TRIG_CMATH: dict[Any, Any] = {
    sp.sin: cmath.sin,
    sp.cos: cmath.cos,
    sp.tan: cmath.tan,
}
_BOUNDED_HYPER_CMATH: dict[Any, Any] = {
    sp.sinh: cmath.sinh,
    sp.cosh: cmath.cosh,
    sp.tanh: cmath.tanh,
}
_BOUNDED_INVERSE_CMATH: dict[Any, Any] = {
    sp.asin: cmath.asin,
    sp.acos: cmath.acos,
    sp.atan: cmath.atan,
    sp.asinh: cmath.asinh,
    sp.acosh: cmath.acosh,
    sp.atanh: cmath.atanh,
}


def _is_finite_complex(z: complex | None) -> bool:
    return (
        z is not None
        and math.isfinite(z.real)
        and math.isfinite(z.imag)
    )


def _bounded_eval_node(node: sp.Basic, env: dict[str, complex]) -> complex | None:
    """Recursively evaluate a SymPy expression in bounded complex double precision.

    Rejects exponential/power towers before mpmath or SymPy .subs() can materialize
    astronomical arbitrary-precision intermediates.
    """
    if isinstance(node, sp.Symbol):
        return env.get(node.name)
    if node is sp.I:
        return 1j
    if isinstance(node, sp.Number) or getattr(node, "is_NumberSymbol", False):
        try:
            z = complex(node.evalf(15))
            return z if _is_finite_complex(z) else None
        except Exception:
            return None

    if isinstance(node, sp.Add):
        acc = 0j
        for arg in node.args:
            val = _bounded_eval_node(arg, env)
            if val is None:
                return None
            acc += val
        return acc if _is_finite_complex(acc) else None

    if isinstance(node, sp.Mul):
        acc = 1.0 + 0j
        for arg in node.args:
            val = _bounded_eval_node(arg, env)
            if val is None:
                return None
            try:
                acc *= val
            except OverflowError:
                return None
            if not _is_finite_complex(acc):
                return None
        return acc

    if isinstance(node, sp.Pow):
        b = _bounded_eval_node(node.base, env)
        e = _bounded_eval_node(node.exp, env)
        if b is None or e is None or abs(e) > 1000.0:
            return None
        if b == 0:
            if e.real <= 0 or e.imag != 0:
                return None
            return 0j
        try:
            if abs(e) * abs(cmath.log(b)) > 650.0:
                return None
            res = b ** e
            return res if _is_finite_complex(res) else None
        except Exception:
            return None

    func = node.func
    if func == sp.exp and len(node.args) == 1:
        arg = _bounded_eval_node(node.args[0], env)
        if arg is None or abs(arg.real) > 650.0:
            return None
        try:
            res = cmath.exp(arg)
            return res if _is_finite_complex(res) else None
        except Exception:
            return None

    if func == sp.log and len(node.args) == 1:
        arg = _bounded_eval_node(node.args[0], env)
        if arg is None or arg == 0:
            return None
        try:
            res = cmath.log(arg)
            return res if _is_finite_complex(res) else None
        except Exception:
            return None

    if func in _BOUNDED_TRIG_CMATH and len(node.args) == 1:
        arg = _bounded_eval_node(node.args[0], env)
        if arg is None or abs(arg.imag) > 650.0:
            return None
        try:
            res = _BOUNDED_TRIG_CMATH[func](arg)
            return res if _is_finite_complex(res) else None
        except Exception:
            return None

    if func in _BOUNDED_HYPER_CMATH and len(node.args) == 1:
        arg = _bounded_eval_node(node.args[0], env)
        if arg is None or (func != sp.tanh and abs(arg.real) > 650.0):
            return None
        try:
            res = _BOUNDED_HYPER_CMATH[func](arg)
            return res if _is_finite_complex(res) else None
        except Exception:
            return None

    if func in _BOUNDED_INVERSE_CMATH and len(node.args) == 1:
        arg = _bounded_eval_node(node.args[0], env)
        if arg is None:
            return None
        try:
            res = _BOUNDED_INVERSE_CMATH[func](arg)
            return res if _is_finite_complex(res) else None
        except Exception:
            return None

    if func == sp.Abs and len(node.args) == 1:
        arg = _bounded_eval_node(node.args[0], env)
        return complex(abs(arg), 0.0) if arg is not None else None

    if not node.args:
        return None

    # Fallback for rarer analytic functions (e.g., LambertW): evaluate args bounded first
    eval_args: list[sp.Basic] = []
    for a in node.args:
        av = _bounded_eval_node(a, env)
        if av is None or abs(av) > 1e150:
            return None
        eval_args.append(sp.Float(av.real) + sp.I * sp.Float(av.imag) if av.imag else sp.Float(av.real))
    try:
        res = complex(func(*eval_args).evalf(15))
        return res if _is_finite_complex(res) else None
    except Exception:
        return None


def safe_evalf_complex(expr: sp.Basic, subs_map: dict[sp.Symbol, Any], *, dps: int = 25) -> complex | None:
    """Safely evaluate expr at subs_map without allowing exp/Pow towers to freeze mpmath.

    Runs a bottom-up bounded double-precision AST check BEFORE SymPy .subs() so
    nested towers like exp(exp(20)) are rejected in microseconds without touching mpmath.
    """
    float_env: dict[str, complex] = {}
    for k, v in subs_map.items():
        sym_name = k.name if isinstance(k, sp.Symbol) else str(k)
        if isinstance(v, (int, float, complex)):
            cv: complex | None = complex(v)
        elif isinstance(v, sp.Basic):
            cv = _bounded_eval_node(v, {})
        else:
            cv = None
        if not _is_finite_complex(cv):
            return None
        assert cv is not None
        float_env[sym_name] = cv

    approx = _bounded_eval_node(expr, float_env)
    if approx is None:
        return None
    if dps <= 15:
        return approx

    try:
        subbed = expr.subs(subs_map)
        cval = complex(subbed.evalf(dps))
        return cval if _is_finite_complex(cval) else None
    except Exception:
        return None


def _eval_numeric_eqs(eqs: Sequence[sp.Equality], assignments: dict[str, float]) -> float | None:
    """Evaluate max |LHS - RHS| at numeric assignment; returns None on domain/overflow errors."""
    subs_map = {sp.Symbol(k): v for k, v in assignments.items()}
    max_res = 0.0
    for eq in eqs:
        diff = eq.lhs - eq.rhs
        val = safe_evalf_complex(diff, subs_map, dps=20)
        if val is None or abs(val.imag) > 1e-7:
            return None
        max_res = max(max_res, abs(val.real))
    return max_res


def _find_variable_clusters(eqs: Sequence[sp.Equality], var_names: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Group variables by equation connectivity so large systems decompose cleanly."""
    adj: dict[str, set[str]] = {v: set() for v in var_names}
    for eq in eqs:
        syms = [s.name for s in eq.free_symbols if s.name in adj]
        for v in syms:
            adj[v].update(syms)
    seen: set[str] = set()
    clusters: list[tuple[str, ...]] = []
    for v in var_names:
        if v in seen:
            continue
        comp: list[str] = []
        stack = [v]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - seen)
        clusters.append(tuple(sorted(comp)))
    return tuple(clusters)


def find_nontrivial_subexprs(eqs: Sequence[sp.Equality], var_names: Sequence[str]) -> list[tuple[sp.Basic, int, int]]:
    """Find candidate sub-expressions for substitution: (expr, occurrences, sub_nodes)."""
    var_set = {sp.Symbol(v) for v in var_names}
    counts: dict[sp.Basic, int] = {}
    for eq in eqs:
        diff = eq.lhs - eq.rhs
        for node in sp.preorder_traversal(diff):
            if node.is_Atom or isinstance(node, sp.Equality):
                continue
            if node.is_number:
                continue
            if not (node.free_symbols & var_set):
                continue
            if node == diff or node == -diff:
                continue
            # Skip simple negation -x unless repeated inside nontrivial context
            if isinstance(node, sp.Mul) and len(node.args) == 2 and node.args[0] == -1 and node.args[1].is_Symbol:
                continue
            counts[node] = counts.get(node, 0) + 1

            # Extract normalized non-constant Add sub-patterns inside any Add AST node
            if isinstance(node, sp.Add):
                var_terms = [a for a in node.args if (a.free_symbols & var_set)]
                seen_norms: set[sp.Basic] = set()
                if 2 <= len(var_terms) <= 6:
                    norm_full = normalize_add_pattern(var_terms)
                    if norm_full is not None and norm_full != node and norm_full != -node and norm_full != diff:
                        seen_norms.add(norm_full)
                if 3 <= len(var_terms) <= 6:
                    for i in range(len(var_terms)):
                        for j in range(i + 1, len(var_terms)):
                            norm_pair = normalize_add_pattern((var_terms[i], var_terms[j]))
                            if (
                                norm_pair is not None
                                and norm_pair != node
                                and norm_pair != -node
                                and norm_pair != diff
                            ):
                                seen_norms.add(norm_pair)
                for cand in seen_norms:
                    counts[cand] = counts.get(cand, 0) + 1

        # Also extract x + c/x or x^2 style inner chunks inside Add terms
        if isinstance(diff, sp.Add):
            recip_pairs = [
                a for a in diff.args
                if any(isinstance(sub, sp.Pow) and sub.args[1] == -1 for sub in sp.preorder_traversal(a))
            ]
            if recip_pairs:
                for v in var_names:
                    sym = sp.Symbol(v)
                    for sign in (1, -1):
                        cand = sym + sign / sym
                        if diff.has(1 / sym) and diff.has(sym):
                            counts[cand] = max(counts.get(cand, 0), 2)

    ranked: list[tuple[sp.Basic, int, int]] = []
    for node, occ in counts.items():
        # Skip single-occurrence nested compound radicals/wrappers (e.g. sqrt(10*x + sqrt(x+15)))
        # so isolate_and_square / root refinement handle them directly rather than hiding x inside u_0.
        if (
            occ == 1
            and isinstance(node, sp.Pow)
            and bool(node.args[0].free_symbols & var_set)
            and node.args[0].has(sp.Pow, sp.exp, sp.log, sp.sin, sp.cos, sp.tan)
        ):
            continue
        sub_nodes = int(sp.count_ops(node)) + 1
        # Keep nonlinear, radical, reciprocal, transcendental, or repeated multi-op chunks
        is_interesting = (
            occ >= 2
            or isinstance(node, (sp.Pow, sp.log, sp.exp, sp.sin, sp.cos, sp.tan))
            or sub_nodes >= 2
        )
        if is_interesting:
            ranked.append((node, occ, sub_nodes))
    ranked.sort(key=lambda item: (item[1] * item[2], item[2]), reverse=True)
    return ranked[:8]


def probe_state(state: ChalkboardState) -> ProbeReport:
    """Run Inner Observe: structural scan + fast numerical probing."""
    eqs = equations_from_strs(state.active_eq_strs)
    var_names = state.active_vars

    has_radicals = any(
        isinstance(sub, sp.Pow) and isinstance(sub.args[1], sp.Rational) and sub.args[1].q % 2 == 0
        for eq in eqs
        for sub in sp.preorder_traversal(eq)
    )
    has_denominators = any(
        isinstance(sub, sp.Pow) and sub.args[1].is_number and sub.args[1].is_real and float(sub.args[1]) < 0
        for eq in eqs
        for sub in sp.preorder_traversal(eq)
    )
    has_logs = any(eq.has(sp.log) for eq in eqs)
    has_trig = any(eq.has(sp.sin, sp.cos, sp.tan) for eq in eqs)
    has_exp = any(eq.has(sp.exp) or (isinstance(sub, sp.Pow) and not sub.args[1].is_number)
                  for eq in eqs for sub in sp.preorder_traversal(eq))

    subexprs = find_nontrivial_subexprs(eqs, var_names)
    clusters = _find_variable_clusters(eqs, var_names)

    sign_changes = 0
    near_hits: list[dict[str, float]] = []
    min_res: float | None = None
    sampled = 0

    if len(var_names) == 1 and len(eqs) == 1:
        v = var_names[0]
        grid = [-128.0, -64.0, -32.0, -16.0, -8.0, -5.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0,
                0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 12.0, 15.0, 20.0, 25.0,
                32.0, 48.0, 64.0, 128.0, 256.0]
        prev_signed: float | None = None
        diff_expr = eqs[0].lhs - eqs[0].rhs
        sym = sp.Symbol(v)
        for pt in grid:
            sampled += 1
            val = safe_evalf_complex(diff_expr, {sym: pt}, dps=15)
            if val is None or abs(val.imag) > 1e-7:
                prev_signed = None
                continue
            r = abs(val.real)
            min_res = r if min_res is None else min(min_res, r)
            if r < 1e-4:
                near_hits.append({v: pt})
            if prev_signed is not None and prev_signed * val.real < 0:
                sign_changes += 1
            prev_signed = val.real
    elif 1 <= len(var_names) <= 4:
        pts = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
        # Deterministic sparse diagonal/basis probes so multi-var never blows up
        probe_dicts: list[dict[str, float]] = [{v: c for v in var_names} for c in pts]
        for idx, v in enumerate(var_names):
            d = {other: 1.0 for other in var_names}
            d[v] = float(idx + 2)
            probe_dicts.append(d)
        for assign in probe_dicts:
            sampled += 1
            r = _eval_numeric_eqs(eqs, assign)
            if r is not None:
                min_res = r if min_res is None else min(min_res, r)
                if r < 1e-4:
                    near_hits.append(assign)

    return ProbeReport(
        sampled_points=sampled,
        sign_changes=sign_changes,
        near_zero_hits=tuple(near_hits[:5]),
        min_residual=min_res,
        has_radicals=has_radicals,
        has_denominators=has_denominators,
        has_logs=has_logs,
        has_trig=has_trig,
        has_exponentials=has_exp,
        repeated_subexprs=tuple(str(s[0]) for s in subexprs[:5]),
        variable_clusters=clusters,
    )


def _fold_add_subexpr(add_node: sp.Add, subexpr: sp.Add, alias_sym: sp.Symbol) -> sp.Basic:
    """Fold scalar multiples k*subexpr inside a single Add node when exact and simpler."""
    probe_bases: list[sp.Basic] = []
    for t in subexpr.args:
        if not t.free_symbols:
            continue
        _, base = t.as_coeff_Mul()
        if base not in probe_bases:
            probe_bases.append(base)
    if not probe_bases:
        return add_node

    cur: sp.Basic = add_node
    for _ in range(2):
        if not isinstance(cur, sp.Add):
            break
        cur_ops = int(sp.count_ops(cur))
        replaced = False
        for base in probe_bases:
            c_sub = subexpr.coeff(base)
            if c_sub == 0:
                continue
            c_expr = cur.coeff(base)
            if c_expr == 0:
                continue
            ratio = sp.simplify(c_expr / c_sub)
            if ratio == 0 or ratio.free_symbols:
                continue
            rem = sp.expand(cur - ratio * subexpr)
            candidate = rem + ratio * alias_sym
            if int(sp.count_ops(candidate)) < cur_ops:
                if sp.expand(cur - (rem + ratio * subexpr)) == 0:
                    cur = candidate
                    replaced = True
                    break
        if not replaced:
            break
    return cur


def _fold_add_subexpr_recursive(expr: sp.Basic, subexpr: sp.Add, alias_sym: sp.Symbol) -> sp.Basic:
    """Recursively fold scalar multiples of an Add subexpr inside exp/Pow/denominators."""
    if expr.is_Atom or not (expr.free_symbols & subexpr.free_symbols):
        return expr
    new_args = tuple(_fold_add_subexpr_recursive(a, subexpr, alias_sym) for a in expr.args)
    if new_args != expr.args:
        rebuilt = expr.func(*new_args)
    else:
        rebuilt = expr
    if isinstance(rebuilt, sp.Add):
        return _fold_add_subexpr(rebuilt, subexpr, alias_sym)
    return rebuilt


def _smart_substitute_expr(expr: sp.Basic, subexpr: sp.Basic, alias_sym: sp.Symbol) -> sp.Basic:
    """Substitute subexpr -> alias, also folding scaled sums and reciprocal powers."""
    out = expr.subs(subexpr, alias_sym)

    # 1. Fold scalar multiples of a multi-term Add subexpr recursively FIRST
    #    (must run before expand(), which splits exp(a+b) -> exp(a)*exp(b) and hides nested Add terms).
    if isinstance(subexpr, sp.Add) and len(subexpr.args) >= 2:
        try:
            out = _fold_add_subexpr_recursive(out, subexpr, alias_sym)
            out_exp = sp.expand(out, power_exp=False)
            if isinstance(out_exp, sp.Add):
                folded_top = _fold_add_subexpr(out_exp, subexpr, alias_sym)
                if int(sp.count_ops(folded_top)) < int(sp.count_ops(out)):
                    out = folded_top
        except Exception:
            pass

    # 2. Handle reciprocal powers: u = a + c/a (where a*b = c) -> a^2 + b^2 = u^2 - 2c, etc.
    if isinstance(subexpr, sp.Add) and len(subexpr.args) == 2:
        a, b = subexpr.args
        try:
            prod = sp.simplify(a * b)
            if prod.is_number and prod != 0:
                out = sp.expand(out, power_exp=False)
                # Fold powers a^k + b^k cleanly
                for k, repl in (
                    (2, alias_sym**2 - 2 * prod),
                    (3, alias_sym**3 - 3 * prod * alias_sym),
                    (4, alias_sym**4 - 4 * prod * alias_sym**2 + 2 * prod**2),
                ):
                    coeff_a = out.coeff(a**k)
                    coeff_b = out.coeff(b**k)
                    if coeff_a != 0 and sp.simplify(coeff_a - coeff_b) == 0:
                        out = sp.expand(out - coeff_a * (a**k + b**k) + coeff_a * repl, power_exp=False)
        except Exception:
            pass

    # 3. Handle exp(k*x) when subexpr is exp(x)
    if subexpr.func == sp.exp and len(subexpr.args) == 1:
        arg = subexpr.args[0]
        for k in (2, 3, 4, -1, -2):
            out = out.subs(sp.exp(k * arg), alias_sym**k)

    # 4. Handle x^(k*m) when subexpr is x^k
    if isinstance(subexpr, sp.Pow) and subexpr.args[1].is_Integer:
        base, p = subexpr.args
        if int(p) > 1:
            for m in (2, 3, 4):
                out = out.subs(base ** (int(p) * m), alias_sym**m)

    return out


def _structural_radical_seeds(expr: sp.Basic, var_sym: sp.Symbol) -> list[float]:
    """Generate monotone/nested-surd root seeds by equating linear radicand chunks to constant surds."""
    const_targets: list[float] = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0]
    linear_forms: list[tuple[float, float]] = []

    def _add_const(val: Any) -> None:
        try:
            f = float(sp.N(val, 15))
            if math.isfinite(f) and 0.0 <= f <= 2000.0 and not any(abs(f - p) < 1e-9 for p in const_targets):
                const_targets.append(f)
        except Exception:
            pass

    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and isinstance(node.args[1], sp.Rational) and node.args[1].q % 2 == 0:
            base = node.args[0]
            if not node.free_symbols:
                _add_const(base)
                if isinstance(base, sp.Add):
                    for term in base.args:
                        _add_const(term)
                        if term.has(sp.Pow) and not term.free_symbols:
                            _add_const(sp.expand(term**2))
            else:
                try:
                    poly = sp.Poly(base, var_sym)
                    if poly.degree() == 1:
                        a_val, b_val = [float(sp.N(c, 15)) for c in poly.all_coeffs()]
                        if math.isfinite(a_val) and math.isfinite(b_val) and abs(a_val) > 1e-12:
                            pair = (a_val, b_val)
                            if pair not in linear_forms:
                                linear_forms.append(pair)
                    if isinstance(base, sp.Add):
                        lin_sub = sp.Add(*[t for t in base.args if t.free_symbols and not t.has(sp.Pow)])
                        if lin_sub != 0:
                            sub_poly = sp.Poly(lin_sub, var_sym)
                            if sub_poly.degree() == 1:
                                a_val, b_val = [float(sp.N(c, 15)) for c in sub_poly.all_coeffs()]
                                if math.isfinite(a_val) and math.isfinite(b_val) and abs(a_val) > 1e-12:
                                    pair = (a_val, b_val)
                                    if pair not in linear_forms:
                                        linear_forms.append(pair)
                except Exception:
                    pass
        elif isinstance(node, sp.Mul) and not node.free_symbols and any(isinstance(a, sp.Pow) for a in node.args):
            _add_const(sp.expand(node**2))

    out_seeds: list[float] = []
    for a_val, b_val in linear_forms[:8]:
        for c_val in const_targets[:24]:
            s_cand = (c_val - b_val) / a_val
            if math.isfinite(s_cand) and abs(s_cand) <= 1000.0 and not any(abs(s_cand - prev) < 1e-9 for prev in out_seeds):
                out_seeds.append(s_cand)
    return out_seeds[:32]


def solve_1var_numeric_roots(diff: sp.Basic, sym: sp.Symbol, max_seconds: float = 1.6) -> list[str]:
    """Locate and verify high-precision real roots of a 1-variable expression `diff == 0`."""
    t_start = time.monotonic()
    grid = sorted(
        set(
            [-12.0 + 0.5 * i for i in range(49)]
            + [-0.25, -0.1, 0.1, 0.25]
            + [float(k) for k in range(13, 37)]
            + [-256.0, -128.0, -64.0, -48.0, -32.0, -24.0, -20.0, -18.0, -16.0, -14.0]
            + [40.0, 48.0, 64.0, 80.0, 96.0, 128.0, 192.0, 256.0]
        )
    )
    brackets: list[tuple[float, float, float]] = []
    near_seeds: list[float] = []
    prev_pt: tuple[float, float] | None = None

    structural_seeds = _structural_radical_seeds(diff, sym)
    for s_seed in structural_seeds:
        if abs(s_seed) > 1000.0:
            continue
        cval_s = safe_evalf_complex(diff, {sym: s_seed}, dps=15)
        if cval_s is not None and abs(cval_s.imag) <= 1e-10 and math.isfinite(cval_s.real):
            if abs(cval_s.real) < 0.25:
                near_seeds.append(s_seed)

    scan_budget = min(0.7, max_seconds * 0.45)
    for gx in grid:
        if time.monotonic() - t_start > scan_budget:
            break
        cval = safe_evalf_complex(diff, {sym: gx}, dps=15)
        if cval is None or abs(cval.imag) > 1e-10 or not math.isfinite(cval.real):
            prev_pt = None
            continue
        gy = float(cval.real)
        if abs(gy) < 0.08 and not any(abs(gx - ns) < 1e-9 for ns in near_seeds):
            near_seeds.append(gx)
        if prev_pt is not None:
            px, py = prev_pt
            if py * gy < 0.0:
                brackets.append((px, gx, py))
        prev_pt = (gx, gy)

    found_vals: list[tuple[float, str]] = []

    def _record_root(r_val: Any) -> None:
        try:
            r_mp = mpmath.mpf(str(mpmath.re(r_val)))
            if abs(mpmath.im(r_val)) > mpmath.mpf("1e-20"):
                return
        except Exception:
            return
        r_float = float(r_mp)
        if not math.isfinite(r_float) or abs(r_float) > 1e6:
            return
        if any(abs(r_float - prev[0]) < 1e-8 for prev in found_vals):
            return
        res_c = safe_evalf_complex(diff, {sym: sp.Float(str(r_mp), 60)}, dps=55)
        if res_c is not None and abs(res_c) < 1e-30:
            r_nearest = int(round(r_float)) if abs(r_float) < 1e12 else None
            if r_nearest is not None and abs(r_mp - mpmath.mpf(r_nearest)) < mpmath.mpf("1e-25"):
                str_rep = str(r_nearest)
            else:
                str_rep = mpmath.nstr(r_mp, 55)
            found_vals.append((r_float, str_rep))

    with mpmath.workdps(60):
        mp_fn = None
        if not diff.has(sp.Float):
            try:
                mp_fn = sp.lambdify(sym, diff, modules="mpmath")
            except Exception:
                mp_fn = None

        def _eval_mp(x_m: mpmath.mpf) -> mpmath.mpf | None:
            if mp_fn is not None:
                try:
                    val = mp_fn(x_m)
                    if mpmath.isfinite(mpmath.re(val)) and abs(mpmath.im(val)) < mpmath.mpf("1e-18"):
                        return mpmath.mpf(mpmath.re(val))
                except Exception:
                    pass
            c = safe_evalf_complex(diff, {sym: sp.Float(str(x_m), 60)}, dps=60)
            if c is None or abs(c.imag) > 1e-18:
                return None
            return mpmath.mpf(repr(c.real))

        for s_seed in structural_seeds[:12]:
            _record_root(mpmath.mpf(repr(s_seed)))

        bisect_budget = max_seconds * 0.75
        for lo_f, hi_f, f_lo in brackets[:8]:
            if time.monotonic() - t_start > bisect_budget:
                break
            lo_m, hi_m = mpmath.mpf(repr(lo_f)), mpmath.mpf(repr(hi_f))
            fl = _eval_mp(lo_m) or mpmath.mpf(repr(f_lo))
            for _ in range(195):
                mid_m = (lo_m + hi_m) * mpmath.mpf("0.5")
                fm = _eval_mp(mid_m)
                if fm is None:
                    break
                if abs(fm) < mpmath.mpf("1e-52") or abs(hi_m - lo_m) < mpmath.mpf("1e-55"):
                    lo_m = hi_m = mid_m
                    break
                if (fl > 0 and fm <= 0) or (fl < 0 and fm >= 0):
                    hi_m = mid_m
                else:
                    lo_m = mid_m
                    fl = fm
            cand_m = (lo_m + hi_m) * mpmath.mpf("0.5")
            _record_root(cand_m)

        for s in near_seeds[:10]:
            if time.monotonic() - t_start > max_seconds:
                break
            try:
                if abs(s) > 1000.0:
                    continue
                root = sp.nsolve(diff, sym, s, tol=1e-45, prec=58, maxsteps=25)
                _record_root(root)
            except Exception:
                continue

    return [item[1] for item in found_vals]


@dataclass
class MoveOutcome:
    """Result of executing or dry-running a CandidateMove on ChalkboardState."""

    applied: bool
    note: str
    new_states: tuple[ChalkboardState, ...] = ()
    candidate_solutions: tuple[dict[str, str], ...] = ()
    added_constraints: tuple[DomainConstraint, ...] = ()
    proved_impossible: bool = False


class _EmptyRealDomainError(Exception):
    """Raised when an atom forces an empty real domain (e.g. log(nonpositive))."""


def _interval_union_pos_mul(
    a_lo: float | None,
    a_hi: float | None,
    a_ls: bool,
    a_hs: bool,
    b_lo: float | None,
    b_hi: float | None,
    b_ls: bool,
    b_hs: bool,
) -> tuple[float | None, float | None, bool, bool]:
    """Conservative real interval multiplication for two factors."""
    # Exact scalar case handled cleanly when both bounds coincide
    if a_lo is not None and a_hi is not None and a_lo == a_hi and not a_ls and not a_hs:
        c = a_lo
        if c == 0.0:
            return (0.0, 0.0, False, False)
        if c > 0.0:
            return (c * b_lo if b_lo is not None else None, c * b_hi if b_hi is not None else None, b_ls, b_hs)
        return (c * b_hi if b_hi is not None else None, c * b_lo if b_lo is not None else None, b_hs, b_ls)
    if b_lo is not None and b_hi is not None and b_lo == b_hi and not b_ls and not b_hs:
        return _interval_union_pos_mul(b_lo, b_hi, False, False, a_lo, a_hi, a_ls, a_hs)

    # Both factors bounded
    if a_lo is not None and a_hi is not None and b_lo is not None and b_hi is not None:
        corners = [a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi]
        strict_pos = (a_lo > 0.0 or (a_lo == 0.0 and a_ls)) and (b_lo > 0.0 or (b_lo == 0.0 and b_ls))
        lo_val = min(corners)
        hi_val = max(corners)
        return (lo_val, hi_val, bool(strict_pos and lo_val == 0.0), False)

    # Both nonnegative with possibly infinite upper bounds
    if a_lo is not None and b_lo is not None and a_lo >= 0.0 and b_lo >= 0.0:
        a_strict_pos = a_lo > 0.0 or a_ls
        b_strict_pos = b_lo > 0.0 or b_ls
        # Only infer positive lower product when neither factor can vanish into inf
        if a_lo > 0.0 and b_lo > 0.0:
            return (a_lo * b_lo, None, a_ls or b_ls, False)
        return (0.0, None, a_strict_pos and b_strict_pos, False)

    # Both nonpositive
    if a_hi is not None and b_hi is not None and a_hi <= 0.0 and b_hi <= 0.0:
        a_strict_neg = a_hi < 0.0 or a_hs
        b_strict_neg = b_hi < 0.0 or b_hs
        if a_hi < 0.0 and b_hi < 0.0:
            return (a_hi * b_hi, None, a_hs or b_hs, False)
        return (0.0, None, a_strict_neg and b_strict_neg, False)

    return (None, None, False, False)


def _eval_real_interval(
    node: sp.Basic,
    con_bounds: dict[str, tuple[float | None, float | None, bool, bool]],
    depth: int = 0,
) -> tuple[float | None, float | None, bool, bool]:
    """Compute provable closed/open interval `[lo, hi]` over valid real inputs."""
    if depth > 40:
        return (None, None, False, False)

    con_hit = con_bounds.get(str(node))

    if not node.free_symbols:
        try:
            c = complex(node.evalf(30))
            if abs(c.imag) < 1e-18 and math.isfinite(c.real):
                v = float(c.real)
                return (v, v, False, False)
        except Exception:
            pass
        return (None, None, False, False)

    if isinstance(node, sp.Symbol):
        return con_hit if con_hit is not None else (None, None, False, False)

    lo_res: float | None = None
    hi_res: float | None = None
    ls_res = False
    hs_res = False

    if isinstance(node, sp.Add):
        lo_acc = 0.0
        hi_acc = 0.0
        lo_ok = True
        hi_ok = True
        ls = False
        hs = False
        for arg in node.args:
            a_lo, a_hi, a_ls, a_hs = _eval_real_interval(arg, con_bounds, depth + 1)
            if a_lo is None:
                lo_ok = False
            else:
                lo_acc += a_lo
                ls = ls or a_ls
            if a_hi is None:
                hi_ok = False
            else:
                hi_acc += a_hi
                hs = hs or a_hs
        lo_res = lo_acc if lo_ok else None
        hi_res = hi_acc if hi_ok else None
        ls_res = ls if lo_ok else False
        hs_res = hs if hi_ok else False

    elif isinstance(node, sp.Mul):
        cur = (1.0, 1.0, False, False)
        for arg in node.args:
            nxt = _eval_real_interval(arg, con_bounds, depth + 1)
            cur = _interval_union_pos_mul(*cur, *nxt)
        lo_res, hi_res, ls_res, hs_res = cur

    elif node.func == sp.exp and len(node.args) == 1:
        a_lo, a_hi, a_ls, a_hs = _eval_real_interval(node.args[0], con_bounds, depth + 1)
        if a_lo is not None and math.isfinite(a_lo):
            clamped = min(a_lo, 50.0)
            lo_res = math.exp(clamped)
            ls_res = bool(a_ls and a_lo <= 50.0)
        else:
            lo_res, ls_res = 0.0, True
        if a_hi is not None and math.isfinite(a_hi) and a_hi <= 50.0:
            hi_res = math.exp(a_hi)
            hs_res = a_hs

    elif node.func == sp.cosh and len(node.args) == 1:
        a_lo, a_hi, a_ls, a_hs = _eval_real_interval(node.args[0], con_bounds, depth + 1)
        if a_lo is not None and a_lo >= 0.0:
            lo_res = math.cosh(min(a_lo, 50.0))
            ls_res = bool(a_ls and a_lo <= 50.0)
        elif a_hi is not None and a_hi <= 0.0:
            lo_res = math.cosh(min(abs(a_hi), 50.0))
            ls_res = bool(a_hs and abs(a_hi) <= 50.0)
        else:
            lo_res, ls_res = 1.0, False

    elif node.func in (sp.sin, sp.cos) and len(node.args) == 1:
        lo_res, hi_res = -1.0, 1.0

    elif node.func == sp.tanh and len(node.args) == 1:
        lo_res, hi_res, ls_res, hs_res = -1.0, 1.0, True, True

    elif node.func == sp.Abs and len(node.args) == 1:
        a_lo, a_hi, a_ls, a_hs = _eval_real_interval(node.args[0], con_bounds, depth + 1)
        if a_lo is not None and a_lo >= 0.0:
            lo_res, hi_res, ls_res, hs_res = a_lo, a_hi, a_ls, a_hs
        elif a_hi is not None and a_hi <= 0.0:
            lo_res, hi_res, ls_res, hs_res = -a_hi, (-a_lo if a_lo is not None else None), a_hs, a_ls
        else:
            lo_res = 0.0
            if a_lo is not None and a_hi is not None:
                hi_res = max(abs(a_lo), abs(a_hi))

    elif node.func == sp.log and len(node.args) == 1:
        a_lo, a_hi, a_ls, a_hs = _eval_real_interval(node.args[0], con_bounds, depth + 1)
        if a_hi is not None and (a_hi < 0.0 or a_hi == 0.0):
            raise _EmptyRealDomainError(f"log argument ({node.args[0]}) <= {a_hi:.4g} <= 0 has no real domain")
        if a_lo is not None and a_lo > 0.0:
            lo_res = math.log(a_lo)
            ls_res = a_ls
        if a_hi is not None and a_hi > 0.0:
            hi_res = math.log(a_hi)
            hs_res = a_hs

    elif isinstance(node, sp.Pow) and len(node.args) == 2:
        base, exp_n = node.base, node.exp
        b_lo, b_hi, b_ls, b_hs = _eval_real_interval(base, con_bounds, depth + 1)
        if exp_n.is_Integer:
            p = int(exp_n)
            if p == 0:
                lo_res, hi_res = 1.0, 1.0
            elif p > 0 and p % 2 == 0:
                if b_lo is not None and b_lo >= 0.0:
                    lo_res = b_lo**p
                    ls_res = b_ls
                    if b_hi is not None and abs(b_hi) < 1e6:
                        hi_res, hs_res = b_hi**p, b_hs
                elif b_hi is not None and b_hi <= 0.0:
                    lo_res = abs(b_hi) ** p
                    ls_res = b_hs
                    if b_lo is not None and abs(b_lo) < 1e6:
                        hi_res, hs_res = abs(b_lo) ** p, b_ls
                else:
                    lo_res = 0.0
            elif p > 0 and p % 2 == 1:
                if b_lo is not None and abs(b_lo) < 1e6:
                    lo_res, ls_res = b_lo**p, b_ls
                if b_hi is not None and abs(b_hi) < 1e6:
                    hi_res, hs_res = b_hi**p, b_hs
            elif p < 0:
                if b_lo is not None and b_lo == 0.0 and b_hi is not None and b_hi == 0.0:
                    raise _EmptyRealDomainError(f"Zero base in {node}")
                if b_lo is not None and (b_lo > 0.0 or (b_lo == 0.0 and b_ls)):
                    if p % 2 == 0 or True:
                        lo_res = 0.0 if (b_hi is None or abs(b_hi) >= 1e6) else (abs(b_hi) ** p if b_hi > 0 else 0.0)
                        ls_res = lo_res == 0.0
                        if b_lo > 0.0 and p < 0 and abs(b_lo) > 1e-12:
                            hi_res, hs_res = b_lo**p, b_ls
        elif isinstance(exp_n, sp.Rational) and exp_n.q % 2 == 0:
            if b_hi is not None and (b_hi < -1e-12 or (exp_n.p < 0 and b_hi <= 0.0)):
                raise _EmptyRealDomainError(f"Even root argument ({base}) <= {b_hi:.4g} leaves no real domain")
            eff_lo = max(0.0, b_lo) if b_lo is not None else 0.0
            eff_ls = bool(b_lo is not None and (b_lo > 0.0 or (b_lo == 0.0 and b_ls)))
            pf = float(exp_n)
            if pf > 0.0:
                lo_res = eff_lo**pf
                ls_res = eff_ls and eff_lo >= 0.0
                if b_hi is not None and b_hi >= 0.0 and b_hi < 1e12:
                    hi_res, hs_res = b_hi**pf, b_hs
            elif pf < 0.0:
                lo_res = 0.0 if (b_hi is None or b_hi >= 1e12) else (b_hi**pf if b_hi > 0.0 else 0.0)
                ls_res = True
                if eff_lo > 1e-12:
                    hi_res, hs_res = eff_lo**pf, eff_ls

    if con_hit is not None:
        c_lo, c_hi, c_ls, c_hs = con_hit
        if c_lo is not None and (lo_res is None or c_lo > lo_res or (c_lo == lo_res and c_ls)):
            lo_res, ls_res = c_lo, c_ls
        if c_hi is not None and (hi_res is None or c_hi < hi_res or (c_hi == hi_res and c_hs)):
            hi_res, hs_res = c_hi, c_hs

    return (lo_res, hi_res, ls_res, hs_res)


def prove_system_range_contradiction(
    eqs: Sequence[sp.Equality],
    constraints: Sequence[DomainConstraint] = (),
) -> tuple[bool, str]:
    """Prove deterministically whether real interval bounds make an equation system impossible."""
    con_bounds: dict[str, tuple[float | None, float | None, bool, bool]] = {}
    for con in constraints:
        if con.kind == "positive":
            con_bounds[str(con.expr_str)] = (0.0, None, True, False)
        elif con.kind == "nonnegative":
            con_bounds.setdefault(str(con.expr_str), (0.0, None, False, False))

    for eq in eqs:
        diff = eq.lhs - eq.rhs
        try:
            lo, hi, ls, hs = _eval_real_interval(diff, con_bounds)
        except _EmptyRealDomainError as exc:
            return True, f"Proved impossible over R: {exc}"
        if lo is not None and (lo > 1e-9 or (lo >= 0.0 and ls)):
            op = ">" if (ls or lo == 0.0) else ">="
            return True, f"Proved no real solution: ({diff}) {op} {lo:.4g} > 0 on valid real domain"
        if hi is not None and (hi < -1e-9 or (hi <= 0.0 and hs)):
            op = "<" if (hs or hi == 0.0) else "<="
            return True, f"Proved no real solution: ({diff}) {op} {hi:.4g} < 0 on valid real domain"
    return False, "No strict interval contradiction established"


def execute_move(
    state: ChalkboardState,
    move: CandidateMove,
    *,
    dry_run: bool = False,
) -> MoveOutcome:
    """Execute one deterministic SymPy move on ChalkboardState."""
    eqs = equations_from_strs(state.active_eq_strs)
    mtype = move.move_type

    if mtype == "substitute_subtree":
        sub_str = move.params.get("subexpr")
        if not sub_str:
            return MoveOutcome(False, "Missing subexpr param")
        subexpr = sp.sympify(sub_str)
        alias_name = f"u_{len(state.substitutions)}"
        alias_sym = sp.Symbol(alias_name)

        new_eqs: list[sp.Equality] = []
        changed = False
        for eq in eqs:
            lhs_n = _smart_substitute_expr(eq.lhs, subexpr, alias_sym)
            rhs_n = _smart_substitute_expr(eq.rhs, subexpr, alias_sym)
            if lhs_n != eq.lhs or rhs_n != eq.rhs:
                changed = True
            new_eqs.append(sp.Eq(lhs_n, rhs_n))
        if not changed:
            return MoveOutcome(False, "Substitution did not match expression")

        ok_eqs, clean_eqs = _sanitize_eq_list(new_eqs)
        if not ok_eqs:
            return MoveOutcome(False, "Substitution yielded empty or contradictory system")
        free_syms = sorted({s.name for e in clean_eqs for s in e.free_symbols})
        if alias_name not in free_syms:
            return MoveOutcome(False, "Alias did not survive rewrite")
        fp = canonical_eq_fingerprint(clean_eqs)
        if fp in state.visited_fingerprints:
            return MoveOutcome(False, "Substitution cycles back to visited state")

        new_state = state.clone_with(
            active_eq_strs=tuple(str(e) for e in clean_eqs),
            active_vars=tuple(free_syms),
            substitutions=state.substitutions + (SubstitutionRecord(alias_name, str(subexpr)),),
            visited_fingerprints=state.visited_fingerprints + (fp,),
            depth=state.depth + 1,
        )
        return MoveOutcome(True, f"Substituted {alias_name} = {subexpr}", new_states=(new_state,))

    if mtype == "isolate_and_square":
        idx = int(move.params.get("eq_index", 0))
        if idx >= len(eqs):
            return MoveOutcome(False, "Equation index out of range")
        eq = eqs[idx]
        diff = eq.lhs - eq.rhs
        radicals = [
            node for node in sp.preorder_traversal(diff)
            if isinstance(node, sp.Pow)
            and isinstance(node.args[1], sp.Rational)
            and node.args[1].q % 2 == 0
            and node.free_symbols
        ]
        if not radicals:
            return MoveOutcome(False, "No even-root radical to isolate")
        # Prefer outermost/top-level variable radicals (direct coeff != 0 and higher complexity) over deeply nested inner ones
        radicals.sort(
            key=lambda r: (
                diff.coeff(r) != 0,
                int(sp.count_ops(r)),
            ),
            reverse=True,
        )
        target_rad = radicals[0]
        # Linear isolate of target_rad: diff = A * target_rad + B = 0 => (A*target_rad)^2 - (-B)^2 = 0
        coeff = sp.simplify(diff.coeff(target_rad))
        if coeff == 0:
            # Fallback: try direct split if top-level Add contains radical term
            if isinstance(diff, sp.Add):
                rad_terms = [a for a in diff.args if a.has(target_rad)]
                rest = diff - sum(rad_terms)
                lhs_part = sum(rad_terms)
                rhs_part = -rest
            else:
                return MoveOutcome(False, "Could not isolate radical term")
        else:
            rest = sp.simplify(diff - coeff * target_rad)
            lhs_part = coeff * target_rad
            rhs_part = -rest

        new_diff = sp.expand(lhs_part**2 - rhs_part**2)
        new_eqs = list(eqs)
        new_eqs[idx] = sp.Eq(new_diff, 0)
        ok_eqs, clean_eqs = _sanitize_eq_list(new_eqs)
        if not ok_eqs:
            return MoveOutcome(False, "Squaring produced contradictory or empty equation")
        fp = canonical_eq_fingerprint(clean_eqs)
        if fp in state.visited_fingerprints:
            return MoveOutcome(False, "Squaring cycles to visited state")
        free_syms = sorted({s.name for e in clean_eqs for s in e.free_symbols})
        new_state = state.clone_with(
            active_eq_strs=tuple(str(e) for e in clean_eqs),
            active_vars=tuple(free_syms),
            visited_fingerprints=state.visited_fingerprints + (fp,),
            depth=state.depth + 1,
        )
        return MoveOutcome(
            True,
            f"Isolated {target_rad} and squared both sides (subject to domain verification)",
            new_states=(new_state,),
        )

    if mtype == "clear_denominators":
        new_eqs = []
        changed = False
        added_cons: list[DomainConstraint] = []
        for eq in eqs:
            diff = eq.lhs - eq.rhs
            num, den = sp.fraction(sp.together(diff))
            if den != 1 and den.free_symbols:
                changed = True
                added_cons.append(DomainConstraint("nonzero", str(den), "clear_denominators"))
                new_eqs.append(sp.Eq(sp.expand(num), 0))
            else:
                new_eqs.append(eq)
        if not changed:
            return MoveOutcome(False, "No variable denominators to clear")
        fp = canonical_eq_fingerprint(new_eqs)
        if fp in state.visited_fingerprints:
            return MoveOutcome(False, "Denominator clear cycles to visited state")
        free_syms = sorted({s.name for e in new_eqs for s in e.free_symbols})
        new_state = state.clone_with(
            active_eq_strs=tuple(str(e) for e in new_eqs),
            active_vars=tuple(free_syms),
            constraints=state.constraints + tuple(added_cons),
            visited_fingerprints=state.visited_fingerprints + (fp,),
            depth=state.depth + 1,
        )
        return MoveOutcome(
            True,
            "Cleared variable denominators via together()",
            new_states=(new_state,),
            added_constraints=tuple(added_cons),
        )

    if mtype == "factor_split":
        idx = int(move.params.get("eq_index", 0))
        if idx >= len(eqs):
            return MoveOutcome(False, "Equation index out of range")
        eq = eqs[idx]
        diff = eq.lhs - eq.rhs
        if int(sp.count_ops(diff)) > 80:
            return MoveOutcome(False, "Expression too large for inline factoring")
        factored = sp.factor(diff)
        factors: list[sp.Basic] = []
        if isinstance(factored, sp.Mul):
            for f in factored.args:
                if isinstance(f, sp.Pow) and f.args[1].is_number and f.args[1].is_real and float(f.args[1]) < 0:
                    continue
                base = f.args[0] if isinstance(f, sp.Pow) and f.args[1].is_positive else f
                if base.free_symbols:
                    factors.append(base)
        if len(factors) < 2:
            return MoveOutcome(False, "Expression does not split into multiple variable factors")

        branches: list[ChalkboardState] = []
        for fac in factors[:4]:
            branch_eqs = list(eqs)
            branch_eqs[idx] = sp.Eq(fac, 0)
            ok_eqs, clean_eqs = _sanitize_eq_list(branch_eqs)
            if not ok_eqs:
                continue
            fp = canonical_eq_fingerprint(clean_eqs)
            if fp in state.visited_fingerprints:
                continue
            free_syms = sorted({s.name for e in clean_eqs for s in e.free_symbols})
            branches.append(
                state.clone_with(
                    active_eq_strs=tuple(str(e) for e in clean_eqs),
                    active_vars=tuple(free_syms),
                    visited_fingerprints=state.visited_fingerprints + (fp,),
                    depth=state.depth + 1,
                )
            )
        if not branches:
            return MoveOutcome(False, "Factored branches already visited")
        return MoveOutcome(
            True,
            f"Factored equation {idx} into {len(branches)} branches",
            new_states=tuple(branches),
        )

    if mtype == "expand_simplify":
        new_eqs = [sp.Eq(sp.expand(eq.lhs - eq.rhs), 0) for eq in eqs]
        ok_eqs, clean_eqs = _sanitize_eq_list(new_eqs)
        if not ok_eqs:
            return MoveOutcome(False, "Expand yielded empty or contradictory system")
        fp = canonical_eq_fingerprint(clean_eqs)
        if fp in state.visited_fingerprints:
            return MoveOutcome(False, "Expand made no structural change")
        free_syms = sorted({s.name for e in clean_eqs for s in e.free_symbols})
        new_state = state.clone_with(
            active_eq_strs=tuple(str(e) for e in clean_eqs),
            active_vars=tuple(free_syms),
            visited_fingerprints=state.visited_fingerprints + (fp,),
            depth=state.depth + 1,
        )
        return MoveOutcome(True, "Expanded and collected terms", new_states=(new_state,))

    if mtype == "eliminate_variable":
        if len(eqs) < 2 or len(state.active_vars) < 2:
            return MoveOutcome(False, "Need >=2 equations and >=2 variables to eliminate")
        var_name = str(move.params.get("var_name", ""))
        eq_idx = int(move.params.get("eq_index", 0))
        if not var_name or eq_idx >= len(eqs):
            return MoveOutcome(False, "Missing elimination target")
        sym = sp.Symbol(var_name)
        eq = eqs[eq_idx]
        if sym not in eq.free_symbols:
            return MoveOutcome(False, f"{var_name} not in equation {eq_idx}")
        # Only perform clean low-degree isolation
        try:
            sols = sp.solve(eq, sym)
        except Exception:
            return MoveOutcome(False, "Could not isolate variable")
        if not sols or len(sols) > 2:
            return MoveOutcome(False, "Elimination produced 0 or >2 branches")

        branches: list[ChalkboardState] = []
        for expr_rep in sols:
            if expr_rep.has(sp.I) or str(expr_rep).startswith("RootOf"):
                continue
            rem_eqs_raw = [
                sp.Eq(sp.simplify(other.lhs.subs(sym, expr_rep) - other.rhs.subs(sym, expr_rep)), 0)
                for j, other in enumerate(eqs)
                if j != eq_idx
            ]
            ok_eqs, rem_eqs = _sanitize_eq_list(rem_eqs_raw)
            if not ok_eqs:
                continue
            fp = canonical_eq_fingerprint(rem_eqs)
            if fp in state.visited_fingerprints:
                continue
            free_syms = sorted({s.name for e in rem_eqs for s in e.free_symbols})
            branches.append(
                state.clone_with(
                    active_eq_strs=tuple(str(e) for e in rem_eqs),
                    active_vars=tuple(free_syms),
                    substitutions=state.substitutions + (SubstitutionRecord(var_name, str(expr_rep)),),
                    visited_fingerprints=state.visited_fingerprints + (fp,),
                    depth=state.depth + 1,
                )
            )
        if not branches:
            return MoveOutcome(False, "Elimination yielded no clean reduced branch")
        return MoveOutcome(
            True,
            f"Eliminated {var_name} using equation {eq_idx} ({len(branches)} branch(es))",
            new_states=tuple(branches),
        )

    if mtype == "log_or_exp_transform":
        idx = int(move.params.get("eq_index", 0))
        if idx >= len(eqs):
            return MoveOutcome(False, "Equation index out of range")
        eq = eqs[idx]
        lhs, rhs = eq.lhs, eq.rhs
        new_eq: sp.Equality | None = None
        added_cons: list[DomainConstraint] = []
        if lhs.func == sp.log and len(lhs.args) == 1 and not rhs.has(sp.log):
            added_cons.append(DomainConstraint("positive", str(lhs.args[0]), "log_exp"))
            new_eq = sp.Eq(lhs.args[0], sp.exp(rhs))
        elif lhs.func == sp.exp and rhs.is_number and rhs.is_real and float(rhs) > 0:
            new_eq = sp.Eq(lhs.args[0], sp.log(rhs))
        elif lhs.func == sp.exp and rhs.func == sp.exp:
            new_eq = sp.Eq(lhs.args[0], rhs.args[0])
        elif isinstance(lhs, sp.Pow) and lhs.args[0].is_number and float(lhs.args[0]) > 0 and rhs.is_number and float(rhs) > 0:
            new_eq = sp.Eq(lhs.args[1] * sp.log(lhs.args[0]), sp.log(rhs))
        else:
            # Try isolating single exp/log term in lhs - rhs
            diff = lhs - rhs
            if isinstance(diff, sp.Add) and len(diff.args) == 2:
                a, b = diff.args
                if a.func == sp.exp and not b.has(sp.exp) and b.is_number and float(-b) > 0:
                    new_eq = sp.Eq(a.args[0], sp.log(-b))
                elif a.func == sp.log and not b.has(sp.log):
                    added_cons.append(DomainConstraint("positive", str(a.args[0]), "log_exp"))
                    new_eq = sp.Eq(a.args[0], sp.exp(-b))
        if new_eq is None:
            return MoveOutcome(False, "No clean log/exp inversion available")
        new_eqs = list(eqs)
        new_eqs[idx] = new_eq
        fp = canonical_eq_fingerprint(new_eqs)
        if fp in state.visited_fingerprints:
            return MoveOutcome(False, "Transform cycles back to visited state")
        free_syms = sorted({s.name for e in new_eqs for s in e.free_symbols})
        new_state = state.clone_with(
            active_eq_strs=tuple(str(e) for e in new_eqs),
            active_vars=tuple(free_syms),
            constraints=state.constraints + tuple(added_cons),
            visited_fingerprints=state.visited_fingerprints + (fp,),
            depth=state.depth + 1,
        )
        return MoveOutcome(
            True,
            f"Applied log/exp inversion on equation {idx}",
            new_states=(new_state,),
            added_constraints=tuple(added_cons),
        )

    if mtype == "trig_rewrite":
        new_eqs = []
        changed = False
        for eq in eqs:
            diff = eq.lhs - eq.rhs
            if int(sp.count_ops(diff)) > 80:
                new_eqs.append(eq)
                continue
            rewritten = diff.rewrite(sp.sin, sp.cos) if diff.has(sp.tan) else sp.trigsimp(diff)
            if rewritten == diff:
                rewritten = sp.expand_trig(diff)
            if rewritten != diff:
                changed = True
            new_eqs.append(sp.Eq(rewritten, 0))
        if not changed:
            return MoveOutcome(False, "Trig rewrite left equation unchanged")
        fp = canonical_eq_fingerprint(new_eqs)
        if fp in state.visited_fingerprints:
            return MoveOutcome(False, "Trig rewrite cycles to visited state")
        free_syms = sorted({s.name for e in new_eqs for s in e.free_symbols})
        new_state = state.clone_with(
            active_eq_strs=tuple(str(e) for e in new_eqs),
            active_vars=tuple(free_syms),
            visited_fingerprints=state.visited_fingerprints + (fp,),
            depth=state.depth + 1,
        )
        return MoveOutcome(True, "Applied trig identity rewrite", new_states=(new_state,))

    if mtype == "sympy_solve_direct":
        if len(eqs) < len(state.active_vars):
            return MoveOutcome(False, "System underdetermined for direct solve; eliminate or substitute first")
        if dry_run:
            # In dry run, estimate readiness cheaply instead of hanging on hard solve
            comp = expr_complexity(eqs)
            ready = comp <= 35 or (len(state.active_vars) == 1 and comp <= 45)
            return MoveOutcome(ready, f"Direct solve readiness check (complexity={comp})")
        ok, sols = bounded_sympy_solve(eqs, state.active_vars, timeout_s=1.5, use_worker=True)
        if not ok or not sols:
            return MoveOutcome(False, "Bounded SymPy solve timed out or returned no explicit roots")
        return MoveOutcome(
            True,
            f"Direct SymPy solve produced {len(sols)} candidate assignment(s)",
            candidate_solutions=tuple(sols),
        )

    if mtype == "numeric_root_refine":
        if move.params.get("audit_contradiction"):
            ok_imp, imp_note = prove_system_range_contradiction(eqs, state.constraints)
            if ok_imp:
                return MoveOutcome(True, imp_note, proved_impossible=True)
            return MoveOutcome(False, imp_note)
        if len(state.active_vars) != 1 or len(eqs) != 1:
            return MoveOutcome(False, "Numeric root refinement requires single-variable reduced equation")
        if dry_run:
            return MoveOutcome(True, "Numeric bracket refinement preview ready")
        v = state.active_vars[0]
        sym = sp.Symbol(v)
        diff = eqs[0].lhs - eqs[0].rhs
        if int(sp.count_ops(diff)) > 140:
            return MoveOutcome(False, "Expression too complex for bounded numeric refinement")

        found_strs = solve_1var_numeric_roots(diff, sym, max_seconds=1.6)
        if not found_strs:
            return MoveOutcome(False, "Numeric refinement found no high-precision roots")
        sols = tuple({v: s_rep} for s_rep in found_strs)
        return MoveOutcome(
            True,
            f"High-precision root refinement found {len(sols)} candidate root(s)",
            candidate_solutions=sols,
        )

    return MoveOutcome(False, f"Unsupported move type: {mtype}")


def generate_candidate_moves(state: ChalkboardState, probe: ProbeReport) -> list[CandidateMove]:
    """Generate candidate moves across all relevant mathematical lenses."""
    eqs = equations_from_strs(state.active_eq_strs)
    candidates: list[CandidateMove] = []

    # 1. Sub-expression substitution lens
    subexprs = find_nontrivial_subexprs(eqs, state.active_vars)
    for subexpr, occ, sub_nodes in subexprs[:4]:
        candidates.append(
            CandidateMove(
                move_type="substitute_subtree",
                target_desc=f"u = {subexpr} (occ={occ}, nodes={sub_nodes})",
                params={"subexpr": str(subexpr)},
            )
        )

    # 2. Radical isolation & squaring lens
    if probe.has_radicals:
        for idx, eq in enumerate(eqs):
            if any(isinstance(sub, sp.Pow) and isinstance(sub.args[1], sp.Rational) and sub.args[1].q % 2 == 0
                   for sub in sp.preorder_traversal(eq)):
                candidates.append(
                    CandidateMove(
                        move_type="isolate_and_square",
                        target_desc=f"eq[{idx}] radical isolation",
                        params={"eq_index": idx},
                    )
                )

    # 3. Rational / denominator clearing lens
    if probe.has_denominators:
        candidates.append(
            CandidateMove(
                move_type="clear_denominators",
                target_desc="LCM denominator clearing",
                params={},
            )
        )

    # 4. Factoring & zero-product split lens
    for idx in range(len(eqs)):
        candidates.append(
            CandidateMove(
                move_type="factor_split",
                target_desc=f"factor eq[{idx}]",
                params={"eq_index": idx},
            )
        )

    # 5. Multi-variable elimination lens
    if len(eqs) >= 2 and len(state.active_vars) >= 2:
        for idx, eq in enumerate(eqs):
            eq_syms = sorted(s.name for s in eq.free_symbols if s.name in state.active_vars)
            # Prefer variables appearing with lowest degree (degree 1 first)
            scored_vars: list[tuple[int, str]] = []
            diff = eq.lhs - eq.rhs
            for v in eq_syms:
                sym = sp.Symbol(v)
                try:
                    deg = sp.degree(diff, sym)
                    deg = int(deg) if deg is not None else 99
                except Exception:
                    deg = 99
                scored_vars.append((deg, v))
            scored_vars.sort()
            for deg, v in scored_vars[:2]:
                if deg <= 2:
                    candidates.append(
                        CandidateMove(
                            move_type="eliminate_variable",
                            target_desc=f"eliminate {v} via eq[{idx}] (deg={deg})",
                            params={"var_name": v, "eq_index": idx},
                        )
                    )

    # 6. Log / exponential inversion lens
    if probe.has_logs or probe.has_exponentials:
        for idx, eq in enumerate(eqs):
            if eq.has(sp.log, sp.exp) or any(isinstance(sub, sp.Pow) and not sub.args[1].is_number
                                             for sub in sp.preorder_traversal(eq)):
                candidates.append(
                    CandidateMove(
                        move_type="log_or_exp_transform",
                        target_desc=f"log/exp inversion on eq[{idx}]",
                        params={"eq_index": idx},
                    )
                )

    # 7. Trig simplification lens
    if probe.has_trig:
        candidates.append(
            CandidateMove(
                move_type="trig_rewrite",
                target_desc="trig identity rewrite",
                params={},
            )
        )

    # 8. Expand & collect lens (especially after squaring or depth > 0)
    candidates.append(
        CandidateMove(
            move_type="expand_simplify",
            target_desc="expand and collect terms",
            params={},
        )
    )

    # 9. Direct SymPy solve (prefer structural simplification first if nonlinear/radical at depth 0)
    if state.depth > 0 or (expr_complexity(eqs) <= 12 and not probe.has_radicals and not probe.has_denominators):
        candidates.append(
            CandidateMove(
                move_type="sympy_solve_direct",
                target_desc="bounded SymPy solve on reduced form",
                params={},
            )
        )

    # 10. Numeric refinement when 1-var transcendental/high-degree probes show sign flip or near-zero,
    # or deterministic range/sign impossibility proof when bounded real intervals cannot cross zero.
    if len(state.active_vars) == 1 and len(eqs) == 1 and (
        probe.sign_changes > 0 or len(probe.near_zero_hits) > 0
    ):
        candidates.append(
            CandidateMove(
                move_type="numeric_root_refine",
                target_desc="probe-guided high-precision root refine",
                params={},
            )
        )
    elif eqs and probe.sign_changes == 0:
        ok_imp, _imp_note = prove_system_range_contradiction(eqs, state.constraints)
        if ok_imp:
            candidates.append(
                CandidateMove(
                    move_type="numeric_root_refine",
                    target_desc="symbolic real-domain range contradiction audit",
                    params={"audit_contradiction": True},
                )
            )

    return candidates
