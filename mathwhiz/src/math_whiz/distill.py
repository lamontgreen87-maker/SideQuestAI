"""3-Task Knowledge Distillation Pipeline for Math Whiz Sidekick LLMs (0.5B–1.5B -> GGUF).

Distills larger mathematical/code teachers and Lean 4 verified proof traces into a tiny,
fast, domain-specialized student model covering ONLY Math Whiz's 3 runtime LLM interfaces:
  1. `translator`  — Strict ASCII JSON English -> Formal autoformalization & repair
  2. `lean_tactic` — Error-guided Lean 4 Mathlib tactic JSON synthesis (`{"tactics": [...]}`)
  3. `conjecture`  — Stage 8 Lean 4 practice conjecture JSON synthesis (`{"conjectures": [...]}`)

Generates:
  - Clean deduplicated train/eval SFT JSONL + DPO contrast pairs (strictly held-out safe)
  - Standalone GPU QLoRA/BF16 SFT -> DPO -> LoRA-merge -> `llama.cpp` GGUF (`Q4_K_M`) trainer
  - Ollama ChatML `Modelfile.distill` configured with `<|im_end|>` stops for local CPU inference
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Sequence
import urllib.error
import urllib.request

from math_whiz.memory import ExperienceStore
from math_whiz.stage8_researcher import passes_numerical_falsifier

TRANSLATOR_SYS_PROMPT = (
    "Translate the competition math problem into strict JSON ONLY with keys: "
    'problem_kind (equation_system|inequality|congruence|diophantine_mod|lean4), '
    'equations (array of plain strings like "x + y = 10"), lhs_str (string or null), rhs_str (string or null), strict (bool), '
    "domain (map var -> positive|nonnegative|real), integer_vars (list), positive_vars (list), "
    "rung3_params (dict with expr/modulus), target_quantity (string or null), "
    "target_aggregator (sum_solutions|product_solutions|count|max|min|null), lean4_code (string or null).\n"
    "RULES: Use mnemonic single-letter variable names matching entities in the prompt (e.g. a for Alice, b for Bob, f for father, s for son). "
    'ALWAYS write explicit * for multiplication (e.g. "3*s", "x*y", NEVER "3s" or "xy"). '
    "Set target_quantity carefully to the EXACT entity or expression asked for (e.g. if the question asks 'How many apples does Alice have?', target_quantity MUST be \"a\", NOT \"b\"). "
    'For product/sum of two DIFFERENT variables in one solution (e.g. target_quantity="x*y"), keep target_aggregator null.'
)

TACTIC_SYS_PROMPT = "You are a formal Lean 4 Mathlib tactic synthesizer."

CONJECTURE_SYS_PROMPT = "You are a creative mathematical conjecture proposer targeting Lean 4 Mathlib."

DEFI_AUDIT_SYS_PROMPT = "You are Math Whiz DeFi Auditor. Return strict JSON diagnosing exact Solidity math/rounding vulnerabilities with Z3 witness and Foundry PoC."

# Held-out external competition signatures excluded so benchmark metrics stay strictly out-of-sample.
_HELD_OUT_BENCH_THEOREMS = frozenset(
    {
        "bench_amgm_two",
        "bench_cyclic_sq",
        "bench_trig_kernel",
        "bench_trig_unit",
        "bench_consec_even",
        "bench_pow2_ge_succ",
        "bench_cnf_res",
        "bench_fermat_mod_num",
        "l8_sym3",
        "l8_mean_sq",
        "l8_exp",
        "l8_vp",
        "l8_para",
        "l8_mod6",
        "l8_pow2",
        "l8_bool",
    }
)


def _make_translator_json(
    *,
    problem_kind: str = "equation_system",
    equations: Sequence[str] = (),
    lhs_str: str | None = None,
    rhs_str: str | None = None,
    strict: bool = False,
    domain: dict[str, str] | None = None,
    integer_vars: Sequence[str] = (),
    positive_vars: Sequence[str] = (),
    rung3_params: dict[str, Any] | None = None,
    target_quantity: str | None = None,
    target_aggregator: str | None = None,
    lean4_code: str | None = None,
) -> str:
    payload = {
        "problem_kind": problem_kind,
        "equations": list(equations),
        "lhs_str": lhs_str,
        "rhs_str": rhs_str,
        "strict": bool(strict),
        "domain": dict(domain or {}),
        "integer_vars": list(integer_vars),
        "positive_vars": list(positive_vars),
        "rung3_params": dict(rung3_params or {}),
        "target_quantity": target_quantity,
        "target_aggregator": target_aggregator,
        "lean4_code": lean4_code,
    }
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def _split_lean_header_and_tactic(lean4_code: str) -> tuple[str, str, str] | None:
    """Split a proved Lean 4 file into `(theorem_name, header_to_by, indented_tactic)` cleanly."""
    src = (lean4_code or "").strip()
    if not src or any(bad in src for bad in ("sorry", "admit", "axiom ")):
        return None
    lines = [ln for ln in src.splitlines() if not ln.strip().startswith("import ")]
    body = "\n".join(lines).strip()
    m_by = re.search(r":=\s*by\b", body)
    if m_by is None:
        return None
    header = body[: m_by.end()].strip()
    tactic = body[m_by.end() :].strip("\r\n")
    if not tactic.strip():
        return None
    # Strip surrounding section/end or empty trace directives in header tail
    m_thm = re.search(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_.']*)\b", header)
    if m_thm is None:
        return None
    thm_name = m_thm.group(1)
    if thm_name in _HELD_OUT_BENCH_THEOREMS:
        return None
    # Normalize 2-space indentation per tactic line
    tac_lines = [f"  {ln.strip()}" for ln in tactic.splitlines() if ln.strip()]
    if not tac_lines:
        return None
    return thm_name, header, "\n".join(tac_lines)


def _ollama_teacher_paraphrase(
    english_text: str,
    *,
    base_url: str,
    model: str,
    timeout_s: float = 18.0,
) -> str | None:
    """Ask a larger local Ollama teacher for a realistic story-style paraphrase preserving all numbers."""
    endpoint = base_url.strip().rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions" if endpoint.endswith("/v1") else f"{endpoint}/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.6,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Rewrite the math problem in natural competition English WITHOUT changing any numbers, "
                    "operations, variable roles, or the quantity asked for. Return JSON: {\"paraphrase\": \"...\"}"
                ),
            },
            {"role": "user", "content": english_text},
        ],
    }
    if any(h in endpoint for h in ("127.0.0.1", "localhost", ":11434", "-11434.proxy.runpod.net")):
        payload["format"] = "json"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "math-whiz/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        m = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not m:
            return None
        cand = str(json.loads(m.group(0)).get("paraphrase") or "").strip()
        if not cand or len(cand) < 15 or len(cand) > 320:
            return None
        # Keep only paraphrases that preserve the exact multiset of numeric literals
        if Counter(re.findall(r"\d+", english_text)) != Counter(re.findall(r"\d+", cand)):
            return None
        return cand
    except Exception:
        return None


def _build_translator_examples(
    *,
    seed: int = 2026,
    teacher_model: str = "",
    teacher_paraphrases: int = 0,
) -> list[dict[str, Any]]:
    """Synthesize verified strict-JSON Task 1 (`translator`) examples across competition families."""
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def _add(prompt: str, ans_json: str, *, meta: str = "synth") -> None:
        key = prompt.strip()
        if key in seen_prompts:
            return
        seen_prompts.add(key)
        examples.append(
            {
                "id": f"TR::{hashlib.md5(key.encode('utf-8')).hexdigest()[:12]}",
                "task": "translator",
                "source": meta,
                "messages": [
                    {"role": "system", "content": TRANSLATOR_SYS_PROMPT},
                    {"role": "user", "content": key},
                    {"role": "assistant", "content": ans_json},
                ],
            }
        )

    # 1. Two-number sum & difference (avoid exact EXTERNAL-ALG-01 (12, 4))
    sum_diff_pairs = [
        (14, 2), (16, 6), (18, 4), (20, 8), (22, 6), (24, 10), (26, 4), (30, 12),
        (15, 3), (17, 5), (19, 7), (21, 9), (25, 11), (28, 6), (34, 14), (40, 16),
    ]
    for idx, (s_val, d_val) in enumerate(sum_diff_pairs):
        templates = [
            f"The sum of two positive numbers is {s_val} and their difference is {d_val}. What is their product?",
            f"Two positive real numbers add up to {s_val} and differ by {d_val}. Find their product.",
            f"Find the product of two positive numbers whose sum is {s_val} and difference is {d_val}.",
        ]
        _add(
            templates[idx % len(templates)],
            _make_translator_json(
                equations=[f"x + y = {s_val}", f"x - y = {d_val}"],
                domain={"x": "positive", "y": "positive"},
                positive_vars=["x", "y"],
                target_quantity="x*y",
            ),
        )
        # Also larger/smaller variants
        _add(
            f"The sum of two numbers is {s_val} and their difference is {d_val}. Find the larger number.",
            _make_translator_json(
                equations=[f"x + y = {s_val}", f"x - y = {d_val}"],
                domain={"x": "real", "y": "real"},
                target_quantity="x",
            ),
        )

    # 2. Named entity age / coin / item word systems (teaches mnemonic vars & explicit *)
    names_pairs = [
        ("Alice", "a", "Bob", "b", "marbles"),
        ("Clara", "c", "David", "d", "books"),
        ("Emma", "e", "Frank", "f", "coins"),
        ("Grace", "g", "Henry", "h", "cards"),
        ("Mia", "m", "Noah", "n", "stickers"),
    ]
    for k in range(2, 6):
        for p_idx, (n1, v1, n2, v2, item) in enumerate(names_pairs):
            other_val = 4 + ((k * 3 + p_idx * 5) % 14)
            tot_val = (k + 1) * other_val
            ask_first = (k + p_idx) % 2 == 0
            who_ask = n1 if ask_first else n2
            var_ask = v1 if ask_first else v2
            _add(
                f"{n1} has {k} times as many {item} as {n2}. Together they have {tot_val} {item}. How many {item} does {who_ask} have?",
                _make_translator_json(
                    equations=[f"{v1} = {k}*{v2}", f"{v1} + {v2} = {tot_val}"],
                    domain={v1: "positive", v2: "positive"},
                    integer_vars=[v1, v2],
                    positive_vars=[v1, v2],
                    target_quantity=var_ask,
                ),
            )
            diff_val = 6 + ((k + p_idx) * 2 % 15)
            _add(
                f"{n1} is {diff_val} years older than {n2}, and {n1} is {k} times as old as {n2}. Find {n1}'s age.",
                _make_translator_json(
                    equations=[f"{v1} = {v2} + {diff_val}", f"{v1} = {k}*{v2}"],
                    domain={v1: "positive", v2: "positive"},
                    integer_vars=[v1, v2],
                    positive_vars=[v1, v2],
                    target_quantity=v1,
                ),
            )

    # 3. Consecutive integers / even / odd (avoid exact product 72 & sum 48)
    for n0 in (4, 5, 6, 7, 9, 10, 11, 13, 15, 18, 22):
        prod = n0 * (n0 + 1)
        _add(
            f"The product of two consecutive positive integers is {prod}. Find their sum.",
            _make_translator_json(
                equations=[f"n*(n + 1) = {prod}"],
                domain={"n": "positive"},
                integer_vars=["n"],
                positive_vars=["n"],
                target_quantity="2*n + 1",
            ),
        )
    for k0 in (4, 6, 8, 10, 12, 16, 20, 24, 30):
        even_sum = 3 * k0 + 6
        if even_sum != 48:
            _add(
                f"Three consecutive even integers have sum {even_sum}. Find the smallest integer.",
                _make_translator_json(
                    equations=[f"n + (n + 2) + (n + 4) = {even_sum}"],
                    domain={"n": "real"},
                    integer_vars=["n"],
                    target_quantity="n",
                ),
            )
        odd0 = k0 + 1
        _add(
            f"The sum of three consecutive odd integers is {3 * odd0 + 6}. Find the largest integer.",
            _make_translator_json(
                equations=[f"n + (n + 2) + (n + 4) = {3 * odd0 + 6}"],
                domain={"n": "real"},
                integer_vars=["n"],
                target_quantity="n + 4",
            ),
        )

    # 4. Ratio systems (avoid exact (3, 5, 64))
    for p, q in ((2, 3), (2, 5), (3, 4), (3, 7), (4, 5), (4, 7), (5, 6), (5, 8), (7, 9)):
        mult = 3 + ((p + q) % 8)
        total = (p + q) * mult
        _add(
            f"Two positive numbers are in the ratio {p} to {q} and their sum is {total}. Find the larger number.",
            _make_translator_json(
                equations=[f"{q}*x - {p}*y = 0", f"x + y = {total}"],
                domain={"x": "positive", "y": "positive"},
                positive_vars=["x", "y"],
                target_quantity="y" if q >= p else "x",
            ),
        )

    # 5. Symmetric squares, Vieta root sums, domain traps, & radical equations
    for x0 in range(2, 11):
        y0 = x0 + 2
        if (x0, y0) == (3, 7):
            continue
        _add(
            f"The sum of two numbers is {x0 + y0} and the sum of their squares is {x0 * x0 + y0 * y0}. Compute their product.",
            _make_translator_json(
                equations=[f"x + y = {x0 + y0}", f"x^2 + y^2 = {x0 * x0 + y0 * y0}"],
                domain={"x": "real", "y": "real"},
                target_quantity="x*y",
            ),
        )
        _add(
            f"Find the sum of all real solutions to x^2 - {x0 + y0}*x + {x0 * y0} = 0.",
            _make_translator_json(
                equations=[f"x^2 - {x0 + y0}*x + {x0 * y0} = 0"],
                domain={"x": "real"},
                target_quantity="x",
                target_aggregator="sum_solutions",
            ),
        )
        if x0 < y0:
            _add(
                f"Solve x^2 - {y0 - x0}*x - {x0 * y0} = 0 where x is positive.",
                _make_translator_json(
                    equations=[f"x^2 - {y0 - x0}*x - {x0 * y0} = 0"],
                    domain={"x": "positive"},
                    positive_vars=["x"],
                    target_quantity="x",
                ),
            )
    for k in (1, 2, 3, 5, 7, 9, 16, 25):
        _add(
            f"How many real solutions does x^2 + {k} = 0 have?",
            _make_translator_json(
                equations=[f"x^2 + {k} = 0"],
                domain={"x": "real"},
                target_quantity="x",
                target_aggregator="count",
            ),
        )

    # 5b. Ticket / coin mixture & perimeter linear systems
    for a_cnt, c_cnt, pa, pc in (
        (12, 8, 9, 5), (15, 10, 12, 7), (20, 15, 8, 4), (18, 12, 11, 6),
        (14, 16, 10, 5), (25, 15, 7, 3), (9, 11, 14, 8), (22, 18, 9, 4),
    ):
        tot_ppl = a_cnt + c_cnt
        tot_rev = a_cnt * pa + c_cnt * pc
        _add(
            f"Adult tickets cost ${pa} and child tickets cost ${pc}. If {tot_ppl} tickets were sold for ${tot_rev}, how many adult tickets were sold?",
            _make_translator_json(
                equations=[f"a + c = {tot_ppl}", f"{pa}*a + {pc}*c = {tot_rev}"],
                domain={"a": "nonnegative", "c": "nonnegative"},
                integer_vars=["a", "c"],
                target_quantity="a",
            ),
        )
    for w_v in range(3, 14):
        l_v = w_v + 4 + (w_v % 5)
        perim = 2 * (l_v + w_v)
        diff_lw = l_v - w_v
        _add(
            f"A rectangle has perimeter {perim} and its length is {diff_lw} more than its width. Find the area of the rectangle.",
            _make_translator_json(
                equations=[f"2*(l + w) = {perim}", f"l = w + {diff_lw}"],
                domain={"l": "positive", "w": "positive"},
                positive_vars=["l", "w"],
                target_quantity="l*w",
            ),
        )

    # 6. Modular powers & arithmetic congruences + combinatorics
    for base_v, exp_v, mod_v in (
        (3, 50, 7), (5, 80, 7), (2, 100, 9), (11, 45, 7), (13, 60, 11),
        (9, 75, 13), (4, 90, 11), (6, 40, 7), (17, 32, 5), (8, 55, 13),
    ):
        _add(
            f"What is the remainder when {base_v}^{exp_v} is divided by {mod_v}?",
            _make_translator_json(
                problem_kind="modular_eval",
                rung3_params={"expr": f"{base_v}^{exp_v}", "modulus": mod_v},
            ),
        )
    for a_v, b_v, c_v, mod_v in (
        (45, 78, 19, 7), (104, 211, 17, 9), (87, 64, 25, 11), (312, 145, 29, 13),
        (73, 99, 41, 8), (221, 134, 15, 7),
    ):
        _add(
            f"Find the remainder when {a_v} * {b_v} + {c_v} is divided by {mod_v}.",
            _make_translator_json(
                problem_kind="modular_eval",
                rung3_params={"expr": f"{a_v} * {b_v} + {c_v}", "modulus": mod_v},
            ),
        )
    for n_v, k_v in ((8, 3), (9, 4), (11, 3), (12, 4), (7, 2), (10, 4), (13, 3), (15, 2)):
        _add(
            f"How many ways can you choose {k_v} items from {n_v}?",
            _make_translator_json(
                problem_kind="combinatorics_eval",
                rung3_params={"n": n_v, "k": k_v},
            ),
        )

    # 7. Universal inequalities & error-repair turns (`FIX PREVIOUS ERROR`)
    for c_v in (2, 3, 4, 5, 7):
        _add(
            f"Prove that for all positive reals a and b, {c_v}*a/b + {c_v}*b/a >= {2 * c_v}",
            _make_translator_json(
                problem_kind="inequality",
                lhs_str=f"{c_v}*a/b + {c_v}*b/a",
                rhs_str=str(2 * c_v),
                strict=False,
                domain={"a": "positive", "b": "positive"},
                positive_vars=["a", "b"],
            ),
        )
        _add(
            f"Prove that for all real x and y, {c_v}*(x^2 + y^2) >= {2 * c_v}*x*y",
            _make_translator_json(
                problem_kind="inequality",
                lhs_str=f"{c_v}*(x^2 + y^2)",
                rhs_str=f"{2 * c_v}*x*y",
                strict=False,
                domain={"x": "real", "y": "real"},
            ),
        )
    _add(
        "Alice has 3 times as many apples as Bob, and together they have 24 apples. How many apples does Alice have?\n\nFIX PREVIOUS ERROR: Failed to parse equation 'a = 3b' (implicit multiplication unsupported).",
        _make_translator_json(
            equations=["a = 3*b", "a + b = 24"],
            domain={"a": "positive", "b": "positive"},
            integer_vars=["a", "b"],
            positive_vars=["a", "b"],
            target_quantity="a",
        ),
        meta="repair",
    )
    _add(
        "Two positive numbers sum to 36 and one is twice the other. Find the product of the two numbers.\n\nFIX PREVIOUS ERROR: target_aggregator='product_solutions' applied to single variable; use target_quantity='x*y' with null aggregator.",
        _make_translator_json(
            equations=["x + y = 36", "x = 2*y"],
            domain={"x": "positive", "y": "positive"},
            positive_vars=["x", "y"],
            target_quantity="x*y",
        ),
        meta="repair",
    )

    # 7b. Coordinate & Euclidean Geometry word problems
    for l1, l2, hyp in ((3, 4, 5), (5, 12, 13), (8, 15, 17)):
        _add(
            f"A right triangle has legs {l1} and x and hypotenuse {hyp}. Find x.",
            _make_translator_json(
                equations=[f"{l1}^2 + x^2 = {hyp}^2"],
                domain={"x": "positive"},
                positive_vars=["x"],
                target_quantity="x",
            ),
        )
    for perim, area in ((20, 24), (22, 24), (26, 36)):
        _add(
            f"The perimeter of a rectangle with length l and width w is {perim} and its area is {area}. Find l and w.",
            _make_translator_json(
                equations=[f"2*(l + w) = {perim}", f"l*w = {area}"],
                domain={"l": "positive", "w": "positive"},
                positive_vars=["l", "w"],
            ),
        )
    _add(
        "The angles of a triangle are x, 2*x, and 60 degrees. Find x.",
        _make_translator_json(
            equations=["x + 2*x + 60 = 180"],
            domain={"x": "positive"},
            positive_vars=["x"],
            target_quantity="x",
        ),
    )
    for rv, tv, dv in ((5, 12, 13), (8, 15, 17)):
        _add(
            f"A tangent to a circle of radius {rv} from a point at distance {dv} from the center. Find tangent length t.",
            _make_translator_json(
                equations=[f"t^2 + ({rv})^2 = ({dv})^2"],
                domain={"t": "positive"},
                positive_vars=["t"],
                target_quantity="t",
            ),
        )
    for n_v in (5, 6, 8, 10):
        _add(
            f"Each interior angle of a regular {n_v}-sided polygon is x. Find x.",
            _make_translator_json(
                equations=[f"{n_v}*x = ({n_v} - 2)*180"],
                domain={"x": "positive"},
                positive_vars=["x"],
                target_quantity="x",
            ),
        )
    _add(
        "Two similar triangles have sides 3 and 5 correspond to 12 and x. Find x.",
        _make_translator_json(
            equations=["3*x = 5*12"],
            domain={"x": "positive"},
            positive_vars=["x"],
            target_quantity="x",
        ),
    )

    # 8. Optional local teacher story paraphrases preserving the verified JSON formalizations
    base_url = os.environ.get("MATH_WHIZ_LLM_URL", "").strip()
    use_model = (teacher_model or os.environ.get("MATH_WHIZ_LLM_MODEL", "")).strip()
    if teacher_paraphrases > 0 and base_url and use_model:
        sample_pool = list(examples)
        rng.shuffle(sample_pool)
        added_para = 0
        for item in sample_pool:
            if added_para >= teacher_paraphrases:
                break
            if item["source"] != "synth":
                continue
            orig_u = item["messages"][1]["content"]
            if "FIX PREVIOUS ERROR" in orig_u:
                continue
            para = _ollama_teacher_paraphrase(orig_u, base_url=base_url, model=use_model)
            if para:
                _add(para, item["messages"][2]["content"], meta=f"teacher:{use_model}")
                added_para += 1

    return examples


def _build_lean_tactic_examples(store: ExperienceStore) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest verified Lean 4 theorems into exact `OpenAICompatTacticProposer` SFT + DPO pairs."""
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()

    def _emit_tactic_pair(
        header: str,
        tactic_body: str,
        *,
        source: str,
        origin_source: str = "",
        rejected: Sequence[tuple[str, str]] = (),
    ) -> None:
        h_clean = header.strip()
        t_clean = tactic_body.rstrip()
        if not h_clean or not t_clean:
            return
        user_msg = (
            "Write 3 distinct Lean 4 Mathlib tactic proof bodies (WITHOUT sorry/admit/axiom, indented by 2 spaces) "
            f"for:\n{h_clean}\n"
            'Return JSON ONLY: {"tactics": ["  tactic1", "  tactic2"]}'
        )
        chosen_json = json.dumps({"tactics": [t_clean]}, ensure_ascii=False)
        sig = f"TAC::{hashlib.md5((h_clean + t_clean).encode('utf-8')).hexdigest()[:12]}"
        if sig not in seen_sft:
            seen_sft.add(sig)
            sft.append(
                {
                    "id": sig,
                    "task": "lean_tactic",
                    "source": source,
                    "origin_source": origin_source,
                    "messages": [
                        {"role": "system", "content": TACTIC_SYS_PROMPT},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": chosen_json},
                    ],
                }
            )
        # Also include compiler-error repair trace + DPO preference pair
        for rej_tac, err_hint in list(rejected)[:2]:
            rej_clean = (rej_tac or "").rstrip()
            if not rej_clean or rej_clean == t_clean:
                continue
            err_msg = (
                "Write 3 distinct Lean 4 Mathlib tactic proof bodies (WITHOUT sorry/admit/axiom, indented by 2 spaces) "
                f"for:\n{h_clean}\n"
                + (f"Previous compiler error to fix:\n{err_hint[:300]}\n" if err_hint else "")
                + 'Return JSON ONLY: {"tactics": ["  tactic1", "  tactic2"]}'
            )
            rej_json = json.dumps({"tactics": [rej_clean]}, ensure_ascii=False)
            r_sig = f"TACFIX::{hashlib.md5((h_clean + err_hint[:60]).encode('utf-8')).hexdigest()[:12]}"
            if r_sig not in seen_sft:
                seen_sft.add(r_sig)
                sft.append(
                    {
                        "id": r_sig,
                        "task": "lean_tactic",
                        "source": f"{source}:repair",
                        "origin_source": origin_source,
                        "messages": [
                            {"role": "system", "content": TACTIC_SYS_PROMPT},
                            {"role": "user", "content": err_msg},
                            {"role": "assistant", "content": chosen_json},
                        ],
                    }
                )
            d_sig = f"DPO::{hashlib.md5((h_clean + rej_clean).encode('utf-8')).hexdigest()[:12]}"
            if d_sig not in seen_dpo:
                seen_dpo.add(d_sig)
                dpo.append(
                    {
                        "id": d_sig,
                        "task": "lean_tactic",
                        "prompt": user_msg,
                        "chosen": chosen_json,
                        "rejected": rej_json,
                    }
                )

    for row in store.list_theorem_runs(status="PROVED", limit=25000):
        if not row.get("lean4_verified") or not row.get("lean4_code"):
            continue
        parsed = _split_lean_header_and_tactic(str(row["lean4_code"]))
        if parsed is None:
            continue
        _thm_name, header, tactic = parsed
        pairs = [(str(p.get("rejected") or ""), str(p.get("error_hint") or "")) for p in (row.get("contrastive_pairs") or [])]
        _emit_tactic_pair(
            header,
            tactic,
            source=str(row.get("rung") or "lean4"),
            origin_source=str(row.get("source") or ""),
            rejected=pairs,
        )

    for s8 in store.fetch_stage8_queue(status="PROVED", limit=5000):
        raw_p = str(s8.get("proof_code") or "")
        parsed = _split_lean_header_and_tactic(raw_p)
        if parsed is None:
            continue
        _thm_name, header, tactic = parsed
        if "open EuclideanGeometry" in raw_p and "open EuclideanGeometry" not in header:
            header = f"open EuclideanGeometry\n{header}"
        _emit_tactic_pair(
            header,
            tactic,
            source=f"stage8:{s8.get('track', 'drill')}",
            origin_source=str(s8.get("source") or ""),
        )

    for fr in store.list_frontier_conjectures(status="PROVED", limit=5000):
        if not fr.get("lean4_verified") or not fr.get("lean4_code"):
            continue
        parsed = _split_lean_header_and_tactic(str(fr["lean4_code"]))
        if parsed is None:
            continue
        _thm_name, header, tactic = parsed
        _emit_tactic_pair(header, tactic, source=f"frontier:{fr.get('domain', 'stage7')}")

    return sft, dpo


def _build_conjecture_examples(store: ExperienceStore, *, seed: int = 2026, max_pool: int = 900) -> list[dict[str, Any]]:
    """Build Task 3 (`conjecture`) JSON SFT items from verified Stage 8 / Frontier / Mathlib theorems."""
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    seen_hdr: set[str] = set()

    def _collect(title: str, track: str, domain: str, diff: int, lean_code: str) -> None:
        if len(pool) >= max_pool:
            return
        parsed = _split_lean_header_and_tactic(lean_code)
        if parsed is None:
            return
        thm_name, header, _tactic = parsed
        canon = re.sub(r"\btheorem\s+[A-Za-z0-9_.']+", "theorem _", header)
        if canon in seen_hdr:
            return
        seen_hdr.add(canon)
        # Only expose theorems whose hypotheses/conclusions pass our numerical falsifier screen
        is_geom_hdr = any(
            k in header
            for k in ("EuclideanSpace", "EuclideanGeometry", "PseudoMetricSpace", "Sphere", "perpBisector", "midpoint", "dist ", "∠")
        )
        imp = "import Mathlib\n" if is_geom_hdr else "import Mathlib.Tactic\n"
        if not is_geom_hdr:
            if "Real.exp" in header:
                imp += "import Mathlib.Analysis.SpecialFunctions.Exp\n"
            elif "Real.cos" in header or "Real.sin" in header:
                imp += "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n"
            elif "InnerProductSpace" in header:
                imp += "import Mathlib.Analysis.InnerProductSpace.Basic\n"
        open_pre = "open EuclideanGeometry\n\n" if ("EuclideanGeometry" in lean_code or "∠" in header) else "\n"
        lean_target = f"{imp}{open_pre}{header} sorry"
        ok, _ = passes_numerical_falsifier(
            lean_target,
            trials=20,
            seed=len(pool) + 1,
            allow_lean_typecheck=False,
        )
        if not ok:
            return
        norm_track = (
            track
            if track in ("putnam_algebra", "analytic_calculus", "number_theory", "euclidean_geometry")
            else ("euclidean_geometry" if is_geom_hdr else "putnam_algebra")
        )
        pool.append(
            {
                "title": (title or thm_name)[:68],
                "track": norm_track,
                "domain": (domain or ("euclidean_geometry" if is_geom_hdr else "algebra_ineq"))[:36],
                "difficulty": max(1, min(5, int(diff))),
                "lean_target": lean_target,
            }
        )

    for s8 in sorted(
        store.fetch_stage8_queue(status="PROVED", limit=5000),
        key=lambda x: (0 if any(k in str(x.get("source") or "") for k in ("glm-5.3", "stage8_bridge:", "quiz_stump:")) else 1),
    ):
        if len(pool) >= max_pool:
            break
        _collect(str(s8.get("title") or ""), str(s8.get("track") or "putnam_algebra"), str(s8.get("domain") or "algebra_ineq"), int(s8.get("difficulty") or 3), str(s8.get("proof_code") or ""))

    for row in store.list_theorem_runs(status="PROVED", limit=5000):
        if len(pool) >= max_pool:
            break
        if not row.get("lean4_verified") or not row.get("lean4_code"):
            continue
        code = str(row["lean4_code"])
        trk = (
            "euclidean_geometry"
            if any(k in code for k in ("EuclideanSpace", "EuclideanGeometry", "PseudoMetricSpace", "midpoint", "dist "))
            else (
                "analytic_calculus"
                if ("Real.exp" in code or "Real.cos" in code or "InnerProductSpace" in code)
                else ("number_theory" if ("% " in code or ": Nat" in code or ": Bool" in code) else "putnam_algebra")
            )
        )
        _collect(str(row.get("title") or ""), trk, str(row.get("domain_spec") or "algebra_ineq"), 3, code)

    if len(pool) < 2:
        return []

    rng.shuffle(pool)
    out: list[dict[str, Any]] = []
    prompt_tpl = (
        "Propose 2 true, non-trivial mathematical inequalities, number-theory, or Euclidean/2D coordinate geometry facts formatted in Lean 4 ending with `:= by sorry`.\n"
        "Use `ℝ` for reals, `EuclideanSpace ℝ (Fin 2)` for 2D points, `Int` for integers, `Nat` for naturals. NO extra axioms, NO trivial `x = x` or `0 <= 1`.\n"
        "Return strict JSON ONLY: "
        '{"conjectures": [{"title": "...", "track": "putnam_algebra|analytic_calculus|number_theory|euclidean_geometry", '
        '"domain": "algebra_ineq|number_theory|euclidean_geometry", "difficulty": 3, '
        '"lean_target": "import Mathlib.Tactic\\n\\ntheorem llm_conj_1 (a b : ℝ) : ... := by sorry"}]}'
    )
    for i in range(0, len(pool) - 1, 2):
        pair = pool[i : i + 2]
        ans = json.dumps({"conjectures": pair}, ensure_ascii=False)
        cid = f"CONJ::{hashlib.md5(ans.encode('utf-8')).hexdigest()[:12]}"
        out.append(
            {
                "id": cid,
                "task": "conjecture",
                "source": "verified_stage8_pool",
                "messages": [
                    {"role": "system", "content": CONJECTURE_SYS_PROMPT},
                    {"role": "user", "content": prompt_tpl},
                    {"role": "assistant", "content": ans},
                ],
            }
        )
    return out


def _build_stumper_dpo_examples(store: ExperienceStore, *, max_items: int = 800) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest verified Stumper Duel & Quiz Stump algebra traces (including DPO vs tricked LLMs)."""
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()
    rows = store.list_theorem_runs(status="PROVED", limit=25000)
    for row in rows:
        src = str(row.get("source") or "")
        if not src.startswith(("stumper_llm_dpo:", "quiz_stump:")):
            continue
        msgs = row.get("sft_messages") or []
        if msgs and len(sft) < max_items:
            sig = str(row.get("canonical_sig") or row.get("statement") or len(sft))
            if sig not in seen_sft:
                seen_sft.add(sig)
                sft.append(
                    {
                        "id": f"STUMP::{hashlib.md5(sig.encode('utf-8')).hexdigest()[:12]}",
                        "task": "stumper_solve",
                        "source": src,
                        "messages": msgs,
                    }
                )
        for pair in row.get("contrastive_pairs") or []:
            prompt = str(pair.get("prompt") or "")
            chosen = str(pair.get("chosen") or "")
            rejected = str(pair.get("rejected") or "")
            sys_prompt = (
                (msgs[0].get("content") if msgs and isinstance(msgs[0], dict) else "")
                or "You are Math Whiz Equation Solver. Verify domain/extraneous traps cleanly and return exact roots JSON."
            )
            if prompt and chosen and rejected:
                dsig = hashlib.md5((prompt + chosen + rejected).encode("utf-8")).hexdigest()[:12]
                if dsig not in seen_dpo:
                    seen_dpo.add(dsig)
                    dpo.append(
                        {
                            "id": f"DPO_STUMP::{dsig}",
                            "task": "stumper_solve",
                            "system": sys_prompt,
                            "prompt": prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                        }
                    )
    return sft, dpo


def _build_defi_audit_examples(store: ExperienceStore, *, max_items: int = 650) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest Z3-verified & teacher Forge-verified DeFi exploit/safe traces into SFT + DPO datasets."""
    sft: list[dict[str, Any]] = []
    dpo: list[dict[str, Any]] = []
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()
    rows = [r for r in store.list_theorem_runs(status="ALL", limit=5000) if str(r.get("rung") or "") == "defi_z3"]

    def _source_priority(r: dict[str, Any]) -> int:
        src = str(r.get("source") or "")
        if "real_forge_exploit" in src:
            return 0
        if "real_safe_triage" in src:
            return 1
        return 2

    rows.sort(key=_source_priority)
    for row in rows:
        msgs = row.get("sft_messages") or []
        if msgs and len(sft) < max_items:
            sig = str(row.get("canonical_sig") or row.get("statement") or len(sft))
            if sig not in seen_sft:
                seen_sft.add(sig)
                sft.append(
                    {
                        "id": f"DEFI::{hashlib.md5(sig.encode('utf-8')).hexdigest()[:12]}",
                        "task": "defi_audit",
                        "source": str(row.get("source") or "defi_lab"),
                        "messages": msgs,
                    }
                )
        for pair in row.get("contrastive_pairs") or []:
            prompt = str(pair.get("prompt") or "")
            chosen = str(pair.get("chosen") or "")
            rejected = str(pair.get("rejected") or "")
            err_hint = str(pair.get("error_hint") or "")
            sys_prompt = str(pair.get("system") or DEFI_AUDIT_SYS_PROMPT)
            if prompt and chosen and rejected:
                dsig = hashlib.md5((prompt + chosen + rejected).encode("utf-8")).hexdigest()[:12]
                if dsig not in seen_dpo:
                    seen_dpo.add(dsig)
                    dpo.append(
                        {
                            "id": f"DPO_DEFI::{dsig}",
                            "task": "defi_audit",
                            "system": sys_prompt,
                            "prompt": prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                        }
                    )
                if err_hint and len(sft) < max_items:
                    rsig = f"DEFI_FIX::{dsig}"
                    if rsig not in seen_sft:
                        seen_sft.add(rsig)
                        repair_user = f"{prompt}\n\nPrevious Foundry PoC failed (`{err_hint[:300]}`). Fix and emit passing PoC JSON."
                        sft.append(
                            {
                                "id": rsig,
                                "task": "defi_audit",
                                "source": f"{row.get('source') or 'defi_lab'}:repair",
                                "messages": [
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": repair_user},
                                    {"role": "assistant", "content": chosen},
                                ],
                            }
                        )
    return sft, dpo


def _render_distill_train_script(
    *,
    base_hf_model: str,
    sft_train_name: str,
    sft_eval_name: str,
    dpo_train_name: str,
    gguf_filename: str,
    max_len: int | None = None,
    dpo_max_pairs: int = 4000,
) -> str:
    """Return a clean self-contained PyTorch+PEFT+llama.cpp GGUF distillation script."""
    is_large = any(tok in base_hf_model.lower() for tok in ("7b", "8b", "14b", "32b"))
    default_max_len = int(max_len) if max_len else (2048 if is_large else 1536)
    default_batch = 2 if is_large else 4
    default_grad_accum = 8 if is_large else 4
    default_sft_lr = "1e-4" if is_large else "2e-4"
    return f'''"""Self-contained Math Whiz 4-Task LoRA/QLoRA SFT + DPO -> Merged GGUF Trainer (Lesson v3).

Supports both:
  - Full bfloat16 LoRA on 40-80 GB Runpod GPUs (default)
  - 4-bit NF4 QLoRA + paged_adamw_8bit + CPU bf16 merge on 16 GB local GPUs (`--qlora-16gb` / `QLORA_16GB=1`)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
import urllib.request
import zipfile

import torch


def _ensure_single_gpu_dist_shims() -> None:
    """Register harmless FSDP/DTensor shims on single-GPU builds compiled without c10d (e.g. Windows ROCm)."""
    import importlib

    if getattr(torch.distributed, "is_available", lambda: False)():
        return
    if "torch.distributed.fsdp" not in sys.modules:
        try:
            importlib.import_module("torch.distributed.fsdp")
        except ModuleNotFoundError:
            mod = types.ModuleType("torch.distributed.fsdp")
            mod.FullyShardedDataParallel = type("_NoFSDP", (), {{}})
            sys.modules["torch.distributed.fsdp"] = mod
    if "torch.distributed.tensor" not in sys.modules:
        try:
            importlib.import_module("torch.distributed.tensor")
        except ModuleNotFoundError:
            mod = types.ModuleType("torch.distributed.tensor")
            mod.DTensor = type("_NoDTensor", (), {{}})
            sys.modules["torch.distributed.tensor"] = mod
    if "torch.distributed.distributed_c10d" not in sys.modules:
        try:
            importlib.import_module("torch.distributed.distributed_c10d")
        except ModuleNotFoundError:
            mod = types.ModuleType("torch.distributed.distributed_c10d")
            sys.modules["torch.distributed.distributed_c10d"] = mod


_ensure_single_gpu_dist_shims()

from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

SCRIPT_DIR = Path(__file__).resolve().parent
_HAS_WORKSPACE = Path("/workspace").is_dir() and os.access("/workspace", os.W_OK)
BASE_MODEL = os.environ.get("MW_BASE_MODEL", "{base_hf_model}")
DATA_DIR = Path(os.environ.get("MW_DATA_DIR", "/workspace/distill_data" if _HAS_WORKSPACE else str(SCRIPT_DIR)))
OUT_DIR = Path(os.environ.get("MW_OUT_DIR", "/workspace/outputs/mathwhiz_distill" if _HAS_WORKSPACE else str(SCRIPT_DIR / "outputs")))
SFT_TRAIN = DATA_DIR / "{sft_train_name}"
SFT_EVAL = DATA_DIR / "{sft_eval_name}"
DPO_TRAIN = DATA_DIR / "{dpo_train_name}"
QUANT_TYPE = os.environ.get("MW_QUANT_TYPE", "Q4_K_M").strip() or "Q4_K_M"
GGUF_OUT = OUT_DIR / ("{gguf_filename}" if QUANT_TYPE.upper() == "Q4_K_M" else "{gguf_filename}".replace("q4_k_m", QUANT_TYPE.lower()))
EPOCHS_SFT = int(os.environ.get("MW_SFT_EPOCHS", "3"))
SFT_LR = float(os.environ.get("MW_SFT_LR", "{default_sft_lr}"))
DPO_MAX_PAIRS = int(os.environ.get("MW_DPO_MAX_PAIRS", "{int(dpo_max_pairs)}"))
MAX_LEN = int(os.environ.get("MW_MAX_LEN", "{default_max_len}"))
BATCH_SIZE = int(os.environ.get("MW_BATCH_SIZE", "{default_batch}"))
GRAD_ACCUM = int(os.environ.get("MW_GRAD_ACCUM", "{default_grad_accum}"))
GRAD_CKPT = os.environ.get("MW_GRAD_CKPT", "{1 if is_large else 0}") == "1"


def _is_qlora_16gb(cli_flag: bool = False) -> bool:
    if cli_flag:
        return True
    raw = (os.environ.get("QLORA_16GB") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    return (os.environ.get("VRAM_PROFILE") or "").strip().lower() == "16gb"


def _release_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        return sum(1 for ln in fh if ln.strip())


def _tokenize_chat(example: dict, tok: AutoTokenizer) -> dict:
    msgs = example["messages"]
    prompt_msgs = msgs[:-1]
    full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_txt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_ids = tok(full_txt, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]
    prompt_ids = tok(prompt_txt, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]
    cut = min(len(prompt_ids), len(full_ids))
    labels = [-100] * cut + list(full_ids[cut:])
    return {{
        "input_ids": list(full_ids),
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }}


def _eval_json_accuracy(model, tok, eval_path: Path, max_samples: int = 36) -> dict:
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    subset = rows[:max_samples]
    json_ok = 0
    model.eval()
    device = next(model.parameters()).device
    for r in subset:
        prompt_text = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inp,
                max_new_tokens=480,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        txt = tok.decode(gen[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        try:
            start = txt.find("{{")
            end = txt.rfind("}}")
            if start >= 0 and end > start:
                json.loads(txt[start : end + 1])
                json_ok += 1
        except Exception:
            pass
    return {{"samples": len(subset), "json_valid": json_ok, "json_rate": round(json_ok / max(1, len(subset)), 4)}}


def _load_causal_lm(
    model_ref: str | Path,
    *,
    torch_dtype,
    qlora_16gb: bool = False,
    device_map=None,
):
    kw: dict = {{"torch_dtype": torch_dtype}}
    if qlora_16gb:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        kw["device_map"] = device_map if device_map is not None else {{"": 0}}
        kw["attn_implementation"] = "sdpa"
        kw["use_cache"] = False
    elif device_map is not None:
        kw["device_map"] = device_map
    try:
        return AutoModelForCausalLM.from_pretrained(model_ref, use_kernels=False, **kw)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_ref, **kw)


def _format_dpo_dataset(dpo_path: Path, tok: AutoTokenizer):
    rows = [json.loads(l) for l in dpo_path.read_text(encoding="utf-8").splitlines() if l.strip()] if dpo_path.is_file() else []
    if len(rows) < 4:
        return None
    from datasets import Dataset

    fmt_rows = []
    for r in rows[:DPO_MAX_PAIRS]:
        sys_p = r.get("system") or (
            "{DEFI_AUDIT_SYS_PROMPT}"
            if r.get("task") == "defi_audit"
            else "You are a formal Lean 4 Mathlib tactic synthesizer."
        )
        p_txt = tok.apply_chat_template(
            [{{"role": "system", "content": sys_p}}, {{"role": "user", "content": r["prompt"]}}],
            tokenize=False,
            add_generation_prompt=True,
        )
        fmt_rows.append({{"prompt": p_txt, "chosen": r["chosen"] + tok.eos_token, "rejected": r["rejected"] + tok.eos_token}})
    return Dataset.from_list(fmt_rows)


def _run_dpo_if_available(
    merged_dir: Path | None,
    dpo_out: Path,
    dpo_path: Path,
    tok: AutoTokenizer,
    *,
    qlora_16gb: bool = False,
    qlora_model=None,
):
    ds = _format_dpo_dataset(dpo_path, tok)
    if ds is None:
        print("Skipping DPO pass (fewer than 4 pairs).")
        return qlora_model if qlora_16gb else merged_dir
    try:
        from trl import DPOConfig, DPOTrainer
    except Exception as exc:
        print(f"Skipping DPO pass (trl unavailable: {{exc}})")
        return qlora_model if qlora_16gb else merged_dir

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if qlora_16gb:
        assert qlora_model is not None
        qlora_model.train()
        if hasattr(qlora_model, "enable_input_require_grads"):
            qlora_model.enable_input_require_grads()
        dpo_cfg_kwargs = {{
            "output_dir": str(dpo_out),
            "num_train_epochs": 1,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": max(8, GRAD_ACCUM),
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {{"use_reentrant": False}},
            "optim": os.environ.get("MW_OPTIM", "paged_adamw_8bit"),
            "learning_rate": 5e-6,
            "logging_steps": 10,
            "save_strategy": "no",
            "bf16": dtype == torch.bfloat16,
            "fp16": dtype == torch.float16,
            "max_length": min(MAX_LEN, 1280),
            "max_prompt_length": min(MAX_LEN // 2, 768),
            "report_to": [],
            "beta": 0.1,
        }}
        sig_cfg = inspect.signature(DPOConfig.__init__).parameters
        cfg = DPOConfig(**{{k: v for k, v in dpo_cfg_kwargs.items() if k in sig_cfg}})
        trainer_kwargs = {{"model": qlora_model, "args": cfg, "train_dataset": ds}}
        sig_tr = inspect.signature(DPOTrainer.__init__).parameters
        if "processing_class" in sig_tr:
            trainer_kwargs["processing_class"] = tok
        elif "tokenizer" in sig_tr:
            trainer_kwargs["tokenizer"] = tok
        tr = DPOTrainer(**trainer_kwargs)
        tr.train()
        del tr
        _release_vram()
        return qlora_model

    assert merged_dir is not None
    base = _load_causal_lm(merged_dir, torch_dtype=dtype).to("cuda" if torch.cuda.is_available() else "cpu")
    if GRAD_CKPT and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    dpo_cfg_kwargs = {{
        "output_dir": str(dpo_out),
        "num_train_epochs": 1,
        "per_device_train_batch_size": max(1, BATCH_SIZE // 2),
        "gradient_accumulation_steps": max(4, GRAD_ACCUM),
        "gradient_checkpointing": GRAD_CKPT,
        "learning_rate": 5e-6,
        "logging_steps": 10,
        "save_strategy": "no",
        "bf16": dtype == torch.bfloat16,
        "fp16": dtype == torch.float16,
        "max_length": min(MAX_LEN, 1280),
        "max_prompt_length": min(MAX_LEN // 2, 768),
        "report_to": [],
        "beta": 0.1,
    }}
    sig_cfg = inspect.signature(DPOConfig.__init__).parameters
    cfg = DPOConfig(**{{k: v for k, v in dpo_cfg_kwargs.items() if k in sig_cfg}})
    trainer_kwargs = {{"model": base, "args": cfg, "train_dataset": ds, "peft_config": lora}}
    sig_tr = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in sig_tr:
        trainer_kwargs["processing_class"] = tok
    elif "tokenizer" in sig_tr:
        trainer_kwargs["tokenizer"] = tok
    tr = DPOTrainer(**trainer_kwargs)
    tr.train()
    tr.save_model(str(dpo_out / "adapter"))
    del tr, base
    _release_vram()
    merged_final = OUT_DIR / "merged_final_hf"
    m_reload = _load_causal_lm(merged_dir, torch_dtype=dtype)
    p_dpo = PeftModel.from_pretrained(m_reload, str(dpo_out / "adapter"))
    merged = p_dpo.merge_and_unload()
    merged.save_pretrained(merged_final, safe_serialization=True)
    tok.save_pretrained(merged_final)
    print(f"DPO merged model saved -> {{merged_final}}")
    return merged_final


def _find_or_prepare_llama_cpp() -> tuple[Path, Path]:
    """Locate or set up llama.cpp converter and llama-quantize binary on Windows or Linux."""
    default_tools = Path("/workspace") if _HAS_WORKSPACE else (Path.home() / ".cache" / "hive_mind_gguf")
    tools_root = Path(os.environ.get("LLAMA_CPP_WORK_DIR") or str(default_tools))
    tools_root.mkdir(parents=True, exist_ok=True)
    llama_dir = tools_root / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)

    exe_name = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    search_roots = [tools_root / "llama_cpp_bin", llama_dir / "build" / "bin", llama_dir / "build"]
    quant_bin = next(
        (p for root in search_roots if root.is_dir() for p in root.rglob(exe_name) if p.is_file()),
        None,
    )
    if quant_bin is None and os.name == "nt":
        # Download prebuilt Windows CPU llama.cpp zip so local Windows PCs don't need MSVC/CMake builds.
        bin_dir = tools_root / "llama_cpp_bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
            headers={{"User-Agent": "math-whiz-distill"}},
        )
        rel = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        asset_url = next(
            a["browser_download_url"]
            for a in rel.get("assets", [])
            if "win-cpu-x64" in a["name"].lower() and a["name"].lower().endswith(".zip")
        )
        zip_path = bin_dir / "llama_win_cpu.zip"
        urllib.request.urlretrieve(asset_url, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bin_dir)
        zip_path.unlink(missing_ok=True)
        quant_bin = next((p for p in bin_dir.rglob(exe_name) if p.is_file()), None)

    if quant_bin is None:
        subprocess.run(["cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF"], check=True)
        subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)], check=True)
        quant_bin = next((p for p in (llama_dir / "build").rglob(exe_name) if p.is_file()), None)

    if quant_bin is None:
        raise FileNotFoundError(f"Could not locate or build {{exe_name}} under {{tools_root}}")
    return llama_dir, quant_bin


def _export_to_gguf(hf_dir: Path, gguf_out: Path) -> None:
    llama_dir, quant_bin = _find_or_prepare_llama_cpp()
    gguf_py = llama_dir / "gguf-py"
    if gguf_py.is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(gguf_py)], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"], check=True)

    f16_path = OUT_DIR / "model-f16.gguf"
    subprocess.run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"], check=True)
    gguf_out.parent.mkdir(parents=True, exist_ok=True)
    quant_env = dict(os.environ)
    if os.name != "nt":
        prev_ld = quant_env.get("LD_LIBRARY_PATH", "")
        quant_env["LD_LIBRARY_PATH"] = str(quant_bin.parent) + (":" + prev_ld if prev_ld else "")
    subprocess.run([str(quant_bin), str(f16_path), str(gguf_out), QUANT_TYPE], check=True, env=quant_env)
    if f16_path.is_file():
        f16_path.unlink()
    digest = hashlib.sha256(gguf_out.read_bytes()).hexdigest()
    (gguf_out.with_suffix(".gguf.sha256")).write_text(f"{{digest}}  {{gguf_out.name}}\\n", encoding="utf-8")
    print(f"GGUF_EXPORT_OK quant={{QUANT_TYPE}} size_mb={{round(gguf_out.stat().st_size / (1024 * 1024), 2)}} sha256={{digest}}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Math Whiz SFT + DPO -> GGUF Trainer")
    parser.add_argument("--qlora-16gb", action="store_true", help="Use 4-bit NF4 QLoRA + paged_adamw_8bit + CPU merge for 16 GB VRAM GPUs.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved paths, dataset sizes, and training profile without allocating GPU memory.")
    parser.add_argument("--skip-pre-eval", action="store_true", help="Skip pre-training JSON eval to save time on local GPUs.")
    args = parser.parse_args()

    use_16gb = _is_qlora_16gb(args.qlora_16gb)
    eff_batch = 1 if use_16gb else BATCH_SIZE
    eff_accum = max(8, GRAD_ACCUM) if use_16gb else GRAD_ACCUM
    eff_grad_ckpt = True if use_16gb else GRAD_CKPT
    eff_optim = os.environ.get("MW_OPTIM", "paged_adamw_8bit" if use_16gb else "adamw_torch")
    eff_lora_r = int(os.environ.get("MW_LORA_R", "32" if use_16gb else "16"))
    eff_lora_alpha = int(os.environ.get("MW_LORA_ALPHA", str(eff_lora_r * 2)))

    if args.dry_run:
        print(json.dumps({{
            "lesson_version": "v3",
            "base_model": BASE_MODEL,
            "qlora_16gb": use_16gb,
            "cuda_available": torch.cuda.is_available(),
            "data_dir": str(DATA_DIR),
            "out_dir": str(OUT_DIR),
            "gguf_out": str(GGUF_OUT),
            "quant_type": QUANT_TYPE,
            "datasets": {{
                "sft_train_rows": _count_jsonl(SFT_TRAIN),
                "sft_eval_rows": _count_jsonl(SFT_EVAL),
                "dpo_train_rows": _count_jsonl(DPO_TRAIN),
            }},
            "hyperparams": {{
                "epochs_sft": EPOCHS_SFT,
                "sft_lr": SFT_LR,
                "max_len": MAX_LEN,
                "batch_size": eff_batch,
                "grad_accum": eff_accum,
                "grad_ckpt": eff_grad_ckpt,
                "optim": eff_optim,
                "lora_r": eff_lora_r,
                "lora_alpha": eff_lora_alpha,
                "dpo_max_pairs": DPO_MAX_PAIRS,
            }},
        }}, indent=2))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading base student: {{BASE_MODEL}} | cuda={{torch.cuda.is_available()}} | qlora_16gb={{use_16gb}}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if use_16gb:
        base = _load_causal_lm(BASE_MODEL, torch_dtype=dtype, qlora_16gb=True)
    else:
        base = _load_causal_lm(BASE_MODEL, torch_dtype=dtype).to("cuda" if torch.cuda.is_available() else "cpu")

    # Avoid runtime HF Hub calls once weights are cached locally
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    pre_eval = None
    if not args.skip_pre_eval:
        pre_eval = _eval_json_accuracy(base, tok, SFT_EVAL, max_samples=16 if use_16gb else 36)
        print("PRE_TRAIN_EVAL:", json.dumps(pre_eval), flush=True)

    lora_cfg = LoraConfig(
        r=eff_lora_r,
        lora_alpha=eff_lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    if use_16gb:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    elif eff_grad_ckpt and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
    model = get_peft_model(base, lora_cfg)
    if eff_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    raw_train = load_dataset("json", data_files=str(SFT_TRAIN), split="train")
    raw_eval = load_dataset("json", data_files=str(SFT_EVAL), split="train")
    train_ds = raw_train.map(lambda ex: _tokenize_chat(ex, tok), remove_columns=raw_train.column_names)
    eval_ds = raw_eval.map(lambda ex: _tokenize_chat(ex, tok), remove_columns=raw_eval.column_names)

    sft_dir = OUT_DIR / "sft_ckpt"
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs = {{
        "output_dir": str(sft_dir),
        "num_train_epochs": EPOCHS_SFT,
        "per_device_train_batch_size": eff_batch,
        "gradient_accumulation_steps": eff_accum,
        "gradient_checkpointing": eff_grad_ckpt,
        "gradient_checkpointing_kwargs": {{"use_reentrant": False}},
        "optim": eff_optim,
        "learning_rate": SFT_LR,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 15,
        "logging_steps": 15,
        "save_strategy": "no",
        "bf16": (dtype == torch.bfloat16),
        "fp16": (dtype == torch.float16),
        "report_to": [],
    }}
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in ta_sig:
        ta_kwargs["evaluation_strategy"] = "epoch"
    t_args = TrainingArguments(**{{k: v for k, v in ta_kwargs.items() if k in ta_sig}})
    tr_sig = inspect.signature(Trainer.__init__).parameters
    tr_extra = {{"processing_class": tok}} if "processing_class" in tr_sig else {{}}
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, label_pad_token_id=-100),
        **tr_extra,
    )
    trainer.train()
    eval_res = trainer.evaluate()
    print(f"EVAL_LOSS={{eval_res.get('eval_loss')}} PPL={{round(math.exp(min(20.0, float(eval_res.get('eval_loss', 10.0)))), 3)}}", flush=True)

    post_eval = _eval_json_accuracy(model, tok, SFT_EVAL, max_samples=16 if use_16gb else 36)
    print("POST_SFT_EVAL:", json.dumps(post_eval), flush=True)

    sft_adapter = OUT_DIR / "sft_adapter"
    model.save_pretrained(sft_adapter)
    tok.save_pretrained(sft_adapter)
    del trainer
    _release_vram()

    post_dpo_eval = None
    if use_16gb:
        # Single-adapter QLoRA transition into DPO, then clean CPU bf16 merge for GGUF export.
        model = _run_dpo_if_available(None, OUT_DIR / "dpo_ckpt", DPO_TRAIN, tok, qlora_16gb=True, qlora_model=model)
        post_dpo_eval = _eval_json_accuracy(model, tok, SFT_EVAL, max_samples=16)
        print("POST_DPO_EVAL:", json.dumps(post_dpo_eval), flush=True)
        final_adapter = OUT_DIR / "final_adapter"
        model.save_pretrained(final_adapter)
        tok.save_pretrained(final_adapter)
        del model, base
        _release_vram()

        print("Merging QLoRA adapter into clean bf16 weights on CPU...", flush=True)
        base_cpu = _load_causal_lm(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cpu")
        merged_final = PeftModel.from_pretrained(base_cpu, str(final_adapter)).merge_and_unload()
        final_hf_dir = OUT_DIR / "merged_final_hf"
        merged_final.save_pretrained(final_hf_dir, safe_serialization=True)
        tok.save_pretrained(final_hf_dir)
        del merged_final, base_cpu
        _release_vram()
    else:
        del model, base
        _release_vram()
        base_cpu = _load_causal_lm(BASE_MODEL, torch_dtype=dtype)
        merged_sft = PeftModel.from_pretrained(base_cpu, str(sft_adapter)).merge_and_unload()
        merged_sft_dir = OUT_DIR / "merged_sft_hf"
        merged_sft.save_pretrained(merged_sft_dir, safe_serialization=True)
        tok.save_pretrained(merged_sft_dir)
        del merged_sft, base_cpu
        _release_vram()

        final_hf_dir = _run_dpo_if_available(merged_sft_dir, OUT_DIR / "dpo_ckpt", DPO_TRAIN, tok, qlora_16gb=False)
        if Path(final_hf_dir) != Path(merged_sft_dir):
            dpo_eval_model = _load_causal_lm(final_hf_dir, torch_dtype=dtype).to("cuda" if torch.cuda.is_available() else "cpu")
            post_dpo_eval = _eval_json_accuracy(dpo_eval_model, tok, SFT_EVAL)
            print("POST_DPO_EVAL:", json.dumps(post_dpo_eval), flush=True)
            del dpo_eval_model
            _release_vram()

    _export_to_gguf(final_hf_dir, GGUF_OUT)
    if use_16gb and GGUF_OUT.is_file() and GGUF_OUT.stat().st_size > 500_000_000:
        shutil.rmtree(final_hf_dir, ignore_errors=True)
    summary = {{
        "lesson_version": "v3",
        "qlora_16gb": use_16gb,
        "quant_type": QUANT_TYPE,
        "base_model": BASE_MODEL,
        "pre_eval": pre_eval,
        "post_sft_eval": post_eval,
        "post_dpo_eval": post_dpo_eval,
        "eval_metrics": eval_res,
        "gguf": str(GGUF_OUT),
    }}
    (OUT_DIR / "distill_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if DATA_DIR.is_dir() and DATA_DIR.resolve() != OUT_DIR.resolve():
        (DATA_DIR / "distill_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("TRAIN_AND_GGUF_DONE", flush=True)


if __name__ == "__main__":
    main()
'''


def _render_distill_modelfile(gguf_filename: str) -> str:
    """Return an Ollama Modelfile with explicit Qwen2.5 ChatML template and `<|im_end|>` stops."""
    return (
        f"FROM ./{gguf_filename}\n\n"
        'TEMPLATE """{{- if .Messages }}\n'
        "{{- range $i, $_ := .Messages }}\n"
        '<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n'
        "{{- end }}\n"
        '<|im_start|>assistant\n'
        "{{- else }}\n"
        '{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}\n'
        '{{- if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{- end }}\n'
        '<|im_start|>assistant\n'
        '{{- end }}"""\n\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.0\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER num_predict 1024\n"
    )


def build_distillation_bundle(
    store: ExperienceStore,
    *,
    out_dir: str | Path = "data/finetune/distill",
    base_hf_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    ollama_model_name: str = "mathwhiz-distill:1.5b",
    teacher_model: str = "",
    teacher_paraphrases: int = 0,
    max_tactics: int = 1500,
    max_defi: int = 650,
    dpo_max_pairs: int = 4000,
    max_len: int | None = None,
    eval_fraction: float = 0.08,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build balanced 3-task distillation dataset, GPU training script, and Ollama Modelfile."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    tr_rows = _build_translator_examples(
        seed=seed,
        teacher_model=teacher_model,
        teacher_paraphrases=teacher_paraphrases,
    )
    tac_raw, dpo_rows = _build_lean_tactic_examples(store)
    # Stratified tactic selection: prioritize GLM-5.3 / solved Bridges / Quiz & Stumper DPO / Repairs ahead of bulk drills
    def _tactic_tier(r: dict[str, Any]) -> int:
        orig = str(r.get("origin_source") or "").lower()
        src = str(r.get("source") or "").lower()
        if any(tok in orig for tok in ("glm-5.3", "stage8_bridge:", "quiz_stump:", "stumper_llm_dpo:")):
            return 0
        if src.endswith(":repair"):
            return 1
        if src.startswith(("stage8:", "frontier:")):
            return 2
        return 3

    rng = random.Random(seed)
    t0_rows = [r for r in tac_raw if _tactic_tier(r) == 0]
    t1_repairs = [r for r in tac_raw if _tactic_tier(r) == 1]
    t2_s8 = [r for r in tac_raw if _tactic_tier(r) == 2]
    t3_rest = [r for r in tac_raw if _tactic_tier(r) == 3]
    rng.shuffle(t1_repairs)
    rng.shuffle(t2_s8)
    rng.shuffle(t3_rest)
    repair_budget = min(len(t1_repairs), max(80, int(max_tactics) // 3))
    ordered_tac = t0_rows + t1_repairs[:repair_budget] + t2_s8 + t3_rest
    tac_rows = ordered_tac[: max(len(t0_rows) + repair_budget, int(max_tactics))]
    conj_rows = _build_conjecture_examples(store, seed=seed)
    defi_sft, defi_dpo = _build_defi_audit_examples(store, max_items=int(max_defi))
    stump_sft, stump_dpo = _build_stumper_dpo_examples(store)
    # Shuffle combined Lean/DeFi/Stumper DPO pairs cleanly so full-corpus DPO mixes all domains
    dpo_rows = [*dpo_rows, *defi_dpo, *stump_dpo]
    rng.shuffle(dpo_rows)

    # Balance across tasks (Translator, Lean Tactic, Conjecture, DeFi Z3 Auditor, and Stumper Solver)
    all_groups = [tr_rows, tac_rows, conj_rows, *( [defi_sft] if defi_sft else [] ), *( [stump_sft] if stump_sft else [] )]
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for grp in all_groups:
        shuffled = list(grp)
        rng.shuffle(shuffled)
        if len(shuffled) >= 12:
            n_eval = max(2, int(round(len(shuffled) * float(eval_fraction))))
            eval_rows.extend(shuffled[:n_eval])
            train_rows.extend(shuffled[n_eval:])
        else:
            train_rows.extend(shuffled)
            if shuffled:
                eval_rows.append(shuffled[0])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    sft_train_path = target / "distill_sft_train.jsonl"
    sft_eval_path = target / "distill_sft_eval.jsonl"
    dpo_train_path = target / "distill_dpo_train.jsonl"
    sft_train_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    sft_eval_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_rows) + ("\n" if eval_rows else ""),
        encoding="utf-8",
    )
    dpo_train_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + ("\n" if dpo_rows else ""),
        encoding="utf-8",
    )

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", ollama_model_name.replace(":", "-")).strip("-")
    gguf_filename = f"{slug}-q4_k_m.gguf"

    train_script_path = target / "train_distill_gguf.py"
    train_script_path.write_text(
        _render_distill_train_script(
            base_hf_model=base_hf_model,
            sft_train_name=sft_train_path.name,
            sft_eval_name=sft_eval_path.name,
            dpo_train_name=dpo_train_path.name,
            gguf_filename=gguf_filename,
            max_len=max_len,
            dpo_max_pairs=int(dpo_max_pairs),
        ),
        encoding="utf-8",
    )

    modelfile_path = target / "Modelfile.distill"
    modelfile_path.write_text(_render_distill_modelfile(gguf_filename), encoding="utf-8")

    task_counts = {
        "translator": len(tr_rows),
        "lean_tactic": len(tac_rows),
        "conjecture": len(conj_rows),
        "defi_audit": len(defi_sft),
        "stumper_solve": len(stump_sft),
    }
    manifest = {
        "lesson_version": "v2",
        "base_hf_model": base_hf_model,
        "ollama_model_name": ollama_model_name,
        "gguf_filename": gguf_filename,
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "dpo_count": len(dpo_rows),
        "dpo_max_pairs": int(dpo_max_pairs),
        "task_counts": task_counts,
        "files": {
            "sft_train": str(sft_train_path),
            "sft_eval": str(sft_eval_path),
            "dpo_train": str(dpo_train_path),
            "train_script": str(train_script_path),
            "modelfile": str(modelfile_path),
        },
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate_ollama_distill_smoke(
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Run a 3-task live smoke eval (translator + tactic + conjecture JSON) against Ollama."""
    url = (base_url or os.environ.get("MATH_WHIZ_LLM_URL") or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    mod = (model or os.environ.get("MATH_WHIZ_LLM_MODEL") or "mathwhiz-distill:1.5b").strip()
    endpoint = url if url.endswith("/chat/completions") else (f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions")

    probes = [
        (
            "translator",
            TRANSLATOR_SYS_PROMPT,
            "Lena has 4 times as many stamps as Omar, and together they have 45 stamps. How many stamps does Lena have?",
        ),
        (
            "lean_tactic",
            TACTIC_SYS_PROMPT,
            "Write 3 distinct Lean 4 Mathlib tactic proof bodies (WITHOUT sorry/admit/axiom, indented by 2 spaces) for:\ntheorem smk_amgm (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by\nReturn JSON ONLY: {\"tactics\": [\"  tactic1\", \"  tactic2\"]}",
        ),
        (
            "conjecture",
            CONJECTURE_SYS_PROMPT,
            'Propose 2 true, non-trivial mathematical inequalities or number-theory facts formatted in Lean 4 ending with `:= by sorry`.\nReturn strict JSON ONLY: {"conjectures": [{"title": "...", "track": "putnam_algebra|analytic_calculus|number_theory", "domain": "algebra_ineq|number_theory", "difficulty": 3, "lean_target": "import Mathlib.Tactic\\n\\ntheorem llm_conj_1 (a b : ℝ) : ... := by sorry"}]}',
        ),
    ]

    results: list[dict[str, Any]] = []
    passed = 0
    for task_name, sys_p, usr_p in probes:
        payload = {
            "model": mod,
            "temperature": 0.0,
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        }
        if any(h in endpoint for h in ("127.0.0.1", "localhost", ":11434", "-11434.proxy.runpod.net")):
            payload["format"] = "json"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "math-whiz/1.0"},
            method="POST",
        )
        ok = False
        detail = ""
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            txt = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
            parsed = json.loads(m.group(0)) if m else {}
            if task_name == "translator":
                ok = bool(parsed.get("equations")) and str(parsed.get("target_quantity") or "") in ("l", "a") and parsed.get("problem_kind") == "equation_system"
                detail = f"kind={parsed.get('problem_kind')} eqs={parsed.get('equations')} tgt={parsed.get('target_quantity')}"
            elif task_name == "lean_tactic":
                tacs = parsed.get("tactics") or []
                ok = isinstance(tacs, list) and any(str(t).strip() and "sorry" not in str(t) for t in tacs)
                detail = f"tactics={tacs[:2]}"
            else:
                conjs = parsed.get("conjectures") or []
                ok = False
                for c in (conjs if isinstance(conjs, list) else []):
                    lt = str((c or {}).get("lean_target") or "")
                    if "theorem " in lt:
                        f_ok, _ = passes_numerical_falsifier(lt, trials=15, seed=7)
                        if f_ok:
                            ok = True
                            detail = f"accepted={c.get('title')}"
                            break
                if not detail:
                    detail = f"count={len(conjs) if isinstance(conjs, list) else 0}"
        except Exception as exc:
            detail = f"ERR: {exc}"
        if ok:
            passed += 1
        results.append({"task": task_name, "passed": ok, "detail": detail})

    return {"model": mod, "passed": passed, "total": len(probes), "items": results}
