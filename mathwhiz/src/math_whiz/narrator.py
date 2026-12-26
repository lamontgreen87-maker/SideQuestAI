"""Decoupled Read-Only Math-to-English Narrator & Plug-in Translator Interface.

Keeps Math Whiz's small PyTorch reasoning brain purely symbolic (zero NLP bloat),
while cleanly translating symbolic proof traces, counterexamples, 4-Mind debates,
and Lean 4 certificates into human-readable English—or delegating to an optional
user-supplied translator AI plug-in later.
"""

from __future__ import annotations

from typing import Any, Protocol


class TranslatorBackend(Protocol):
    """Protocol for pluggable natural-language translation over structured math artifacts."""

    def translate_artifact(self, artifact: dict[str, Any]) -> str: ...


class DeterministicMathNarrator:
    """Zero-dependency structural narrator converting symbolic proof traces into plain English."""

    _MOVE_GLOSS: dict[str, str] = {
        "substitute_subtree": "collapsed a repeated sub-expression into a cleaner auxiliary variable",
        "isolate_and_square": "isolated the radical term and cleared the square root while tracking sign bounds",
        "clear_denominators": "cleared fractions across the equation and recorded non-zero denominator guards",
        "factor_split": "factored into independent zero-product solution branches",
        "expand_simplify": "expanded products and collected equivalent terms",
        "eliminate_variable": "solved one relation for a variable and substituted into remaining equations",
        "log_or_exp_transform": "inverted exponential or logarithmic terms back into algebraic form",
        "trig_rewrite": "simplified trigonometric structure using identities",
        "sympy_solve_direct": "solved the simplified expression directly",
        "numeric_root_refine": "located real sign-change brackets and refined roots numerically",
    }

    def translate_artifact(self, artifact: dict[str, Any]) -> str:
        kind = artifact.get("kind", "problem")
        if kind == "theorem":
            return self._narrate_theorem(artifact)
        return self._narrate_problem(artifact)

    def _narrate_problem(self, p: dict[str, Any]) -> str:
        eqs = " ; ".join(p.get("equations", ()))
        verdict = str(p.get("verdict", "UNSOLVED"))
        sols = p.get("solutions") or []
        steps = p.get("trace") or []

        lines: list[str] = [f"Problem: {eqs}"]
        if verdict == "VERIFIED":
            sol_txt = ", ".join(str(s) for s in sols) if sols else "exact symbolic solution set"
            lines.append(
                f"Outcome: Formally VERIFIED ({len(sols)} root(s) checked against the untouched original constraints + 50-digit precision): {sol_txt}."
            )
        elif verdict == "REJECTED":
            lines.append(
                "Outcome: REJECTED cleanly—domain/sign guards caught extraneous or impossible roots instead of bluffing."
            )
        else:
            lines.append(f"Outcome: Currently {verdict} (queued for Fail->Refine bridge drills).")

        if steps:
            lines.append("Reasoning walkthrough:")
            for st in steps[:6]:
                mv = str(st.get("move_type", "step"))
                gloss = self._MOVE_GLOSS.get(mv, st.get("stage_summary", mv))
                lines.append(f"  - Step {st.get('cycle', '?')}: {gloss}.")
        return "\n".join(lines)

    def _narrate_theorem(self, t: dict[str, Any]) -> str:
        status = str(t.get("status", "UNPROVED"))
        stmt = str(t.get("statement", t.get("title", "")))
        lines: list[str] = [f"Theorem Claim ({t.get('topic', 'Math')}): {stmt}"]

        if status == "PROVED":
            cert = t.get("proof_certificate") or "verified symbolic derivation"
            lemmas = t.get("lemmas") or []
            lines.append(f"Verdict: PROVED universally. Key mechanism: {cert}.")
            if lemmas:
                lines.append("Helper lemmas discovered: " + "; ".join(str(x) for x in lemmas))
            if t.get("lean4_verified"):
                lines.append("Formal Check: Typechecked sorry-free inside Lean 4.")
        elif status == "REFUTED":
            cxs = t.get("counterexamples") or []
            cx_txt = str(cxs[0]) if cxs else "counterexample witness found"
            lines.append(f"Verdict: REFUTED with explicit witness {cx_txt}.")
        else:
            lines.append("Verdict: UNPROVED within current tactic horizon (scheduled for smaller bridge drills).")
        return "\n".join(lines)


_ACTIVE_TRANSLATOR: TranslatorBackend = DeterministicMathNarrator()


def register_translator_backend(backend: TranslatorBackend) -> None:
    """Plug in an external or custom translator AI without altering MathWhizNet."""
    global _ACTIVE_TRANSLATOR
    _ACTIVE_TRANSLATOR = backend


def narrate_problem_record(problem: dict[str, Any]) -> dict[str, Any]:
    """Translate a persisted Rung 1 problem record into plain English + structured summary."""
    payload = {"kind": "problem", **problem}
    return {
        "id": problem.get("id"),
        "verdict": problem.get("verdict"),
        "english": _ACTIVE_TRANSLATOR.translate_artifact(payload),
        "backend": type(_ACTIVE_TRANSLATOR).__name__,
    }


def narrate_theorem_record(theorem: dict[str, Any]) -> dict[str, Any]:
    """Translate a persisted Rung 2/3 theorem record into plain English + structured summary."""
    payload = {"kind": "theorem", **theorem}
    return {
        "id": theorem.get("id"),
        "status": theorem.get("status"),
        "lean4_verified": bool(theorem.get("lean4_verified", False)),
        "english": _ACTIVE_TRANSLATOR.translate_artifact(payload),
        "backend": type(_ACTIVE_TRANSLATOR).__name__,
    }
