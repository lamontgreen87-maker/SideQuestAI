"""4-Pillar DeFi Smart-Contract Security, Z3 SMT & Lean 4 Formal Verification Battery.

Continuously trains Math Whiz 24/7 on real bug-bounty math classes while keeping zero false positives:
1. `z3_exploit_hunt` -- Synthesizes realistic vulnerable Solidity snippets across the 8 DeFi classes,
   proves concrete integer/BitVec exploit witnesses with Z3, emits Foundry PoCs & DPO contrast pairs.
2. `z3_patch_verify` -- Audits properly patched OZ/UniswapV2-style contracts, asserting 0 findings (UNSAT).
3. `defi_ineq_and_lean4` -- Proves DeFi conservation inequalities, refutes broken DeFi math traps via
   `TheoremInvestigator`, and proves parameterized DeFi `Nat`/`ℝ` invariants in Lean 4.
4. `defi_distill_sync` -- Exports updated SFT/DPO bundles (`math_whiz_sft_all.jsonl`, `distill_sft_train.jsonl`)
   so cloud Runpod LoRA & local GGUF fine-tuning learns Solidity math auditing alongside Lean 4 math.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import time
import uuid
from typing import Any

from math_whiz.defi_auditor import audit_solidity_source
from math_whiz.distill import build_distillation_bundle
from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.llm_export import export_llm_finetune_bundle
from math_whiz.memory import ExperienceStore
from math_whiz.theorems import TheoremChallenge, TheoremInvestigator
from math_whiz.trainer import load_active_brain


def _synth_defi_vuln_and_safe_corpus(rng: random.Random) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    bps = rng.choice((10, 25, 30, 50, 100))
    div_const = rng.choice((100, 1000, 10000))
    cast_w = rng.choice((64, 96, 128))
    v_off = rng.choice((3, 6))

    vulns = [
        (
            "ERC-4626 Inflation Vault",
            f"""pragma solidity ^0.8.20;
contract VaultVuln {{
    uint256 totalAssets;
    uint256 totalSupply;
    function deposit(uint256 assets) external view returns (uint256 shares) {{
        shares = (assets * totalSupply) / totalAssets;
    }}
}}""",
        ),
        (
            "Unfavorable Withdraw Floor Rounding",
            """pragma solidity ^0.8.20;
contract WithdrawRoundVuln {
    uint256 totalAssets;
    uint256 totalSupply;
    function withdraw(uint256 assets) external view returns (uint256 shares) {
        shares = (assets * totalSupply) / totalAssets;
    }
}""",
        ),
        (
            f"Division Before Multiplication ({div_const})",
            f"""pragma solidity ^0.8.20;
contract DivMulVuln {{
    function computeReward(uint256 amt, uint256 rate) external pure returns (uint256) {{
        return (amt / {div_const}) * rate;
    }}
}}""",
        ),
        (
            f"Zero-Fee Truncation ({bps} bps)",
            f"""pragma solidity ^0.8.20;
contract FeeVuln {{
    function chargeFee(uint256 amount) external pure returns (uint256 fee) {{
        fee = (amount * {bps}) / 10000;
    }}
}}""",
        ),
        (
            "AMM Linear Spot Pool Drain",
            """pragma solidity ^0.8.20;
contract SpotAMMVuln {
    function swapExact(uint256 dx, uint256 reserveIn, uint256 reserveOut) external pure returns (uint256 out) {
        out = (dx * reserveOut) / reserveIn;
    }
}""",
        ),
        (
            f"Unsafe uint{cast_w} Downcast Truncation",
            f"""pragma solidity ^0.8.20;
contract CastVuln {{
    function packBalance(uint256 bal) external pure returns (uint{cast_w}) {{
        return uint{cast_w}(bal);
    }}
}}""",
        ),
    ]
    safes = [
        (
            f"OZ Virtual-Offset Vault (10**{v_off})",
            f"""pragma solidity ^0.8.20;
contract VaultSafe {{
    uint256 totalAssets;
    uint256 totalSupply;
    function deposit(uint256 assets) external view returns (uint256 shares) {{
        shares = (assets * (totalSupply + 10**{v_off})) / (totalAssets + 1);
    }}
    function withdraw(uint256 assets) external view returns (uint256 shares) {{
        shares = (assets * totalSupply + totalAssets - 1) / totalAssets;
    }}
}}""",
        ),
        (
            "Constant-Product Fee-Safe AMM",
            f"""pragma solidity ^0.8.20;
contract AMMSafe {{
    function swapExact(uint256 dx, uint256 reserveIn, uint256 reserveOut) external pure returns (uint256 out) {{
        out = (dx * reserveOut) / (reserveIn + dx);
    }}
    function chargeFee(uint256 amount) external pure returns (uint256 fee) {{
        fee = (amount * {bps} + 10000 - 1) / 10000;
        require(fee > 0, "zero fee");
    }}
}}""",
        ),
    ]
    rng.shuffle(vulns)
    rng.shuffle(safes)
    return vulns, safes


def _defi_ineq_and_trap_specs(rng: random.Random) -> list[tuple[TheoremChallenge, bool]]:
    k = rng.randint(2, 5)
    specs = [
        (
            TheoremChallenge(
                topic="DeFi AMM Invariant",
                title=f"AMM Constant-Product Fee Surplus Bound (k={k})",
                lhs_str=f"{k}*(x*y + y*f)",
                rhs_str=f"{k}*((x + dx)*y - y*(dx - f))",
                domain={"x": "positive", "y": "positive", "dx": "positive", "f": "positive"},
                source="defi_lab:ineq_amm",
            ),
            False,
        ),
        (
            TheoremChallenge(
                topic="DeFi Trap Refutation",
                title=f"False Linear Spot Swap Safety Trap (k={k})",
                lhs_str=f"{k}*((dx*y)/(x + dx))",
                rhs_str=f"{k}*((dx*y)/x)",
                domain={"x": "positive", "y": "positive", "dx": "positive"},
                source="defi_lab:trap_spot_amm",
            ),
            True,
        ),
        (
            TheoremChallenge(
                topic="DeFi Vault Rounding Trap",
                title=f"False Deposit-Redeem Inflation Safety Trap (k={k})",
                lhs_str=f"{k}*((assets*s)/a)",
                rhs_str=f"{k}*1",
                domain={"assets": "positive", "s": "positive", "a": "positive"},
                source="defi_lab:trap_vault_zero",
            ),
            True,
        ),
        (
            TheoremChallenge(
                topic="DeFi Collateral Invariant",
                title=f"Collateral Top-Up Preserves Health Margin (k={k})",
                lhs_str=f"{k}*(coll + dc)*thresh",
                rhs_str=f"{k}*coll*thresh",
                domain={"coll": "positive", "dc": "positive", "thresh": "positive"},
                source="defi_lab:ineq_health",
            ),
            False,
        ),
    ]
    ineqs = [it for it in specs if not it[1]]
    traps = [it for it in specs if it[1]]
    rng.shuffle(ineqs)
    rng.shuffle(traps)
    out: list[tuple[TheoremChallenge, bool]] = []
    for a, b in zip(ineqs, traps):
        out.extend((a, b))
    return out


def _dynamic_defi_lean_specs(rng: random.Random, uid: str) -> list[dict[str, Any]]:
    k = rng.randint(2, 6)
    specs = [
        {
            "title": f"DeFi mulDivDown Bound (k={k})",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem defilab_muldiv_down_{uid} (a b c : ℕ) : "
                f"{k} * (((a * b) / c) * c) ≤ {k} * (a * b) := by\n"
                f"  exact Nat.mul_le_mul_left {k} (Nat.div_mul_le_self _ _)"
            ),
        },
        {
            "title": "DeFi mulDivUp Ceiling Dominance",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem defilab_muldiv_up_{uid} (a b c : ℕ) (hc : 0 < c) : "
                "a * b ≤ ((a * b + (c - 1)) / c) * c := by sorry"
            ),
        },
        {
            "title": "DeFi Vault Deposit-Redeem No Free Money",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem defilab_vault_safe_{uid} (assets A S : ℕ) (hA : 0 < A) (hS : 0 < S) : "
                "(((assets * S) / A) * A) / S ≤ assets := by sorry"
            ),
        },
        {
            "title": "DeFi AMM Fee Surplus Monotonicity",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem defilab_amm_fee_{uid} (x y dx f : ℝ) (hy : 0 ≤ y) (hdx : 0 ≤ dx) (hf : 0 ≤ f) (hfdx : f ≤ dx) : "
                "x * y ≤ (x + dx) * y - y * (dx - f) := by sorry"
            ),
        },
        {
            "title": "DeFi Fee Split Conservation",
            "lean_target": (
                "import Mathlib.Tactic\n\n"
                f"theorem defilab_feesplit_{uid} (gross b1 b2 denom : ℕ) (hsum : b1 + b2 ≤ denom) (hd : 0 < denom) : "
                "(gross * b1) / denom + (gross * b2) / denom ≤ gross := by sorry"
            ),
        },
    ]
    # Include a bare sorry target for mulDivDown on half the runs to drill Pass-1 Nat.div tactics directly
    specs[0]["lean_target"] = (
        "import Mathlib.Tactic\n\n"
        f"theorem defilab_muldiv_down_{uid} (a b c : ℕ) : ((a * b) / c) * c ≤ a * b := by sorry"
    )
    rng.shuffle(specs)
    return specs


def run_defi_battery_session(
    store: ExperienceStore,
    *,
    count: int = 3,
    seed: int | None = None,
    run_lean4: bool = True,
    checkpoints_dir: str | Path = "checkpoints",
    export_distill: bool = True,
    finetune_dir: str | Path | None = None,
    scan_watch_dir: bool = True,
    watch_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one 4-pillar DeFi Smart-Contract Verification & Bounty training session."""
    t0 = time.perf_counter()
    rng = random.Random(seed if seed is not None else int(time.time() * 1000) & 0xFFFFFFFF)
    uid = uuid.uuid4().hex[:6]
    n_per = max(1, min(6, int(count)))

    vulns, safes = _synth_defi_vuln_and_safe_corpus(rng)
    exploits_found = 0
    for label, sol_code in vulns[:n_per]:
        rep = audit_solidity_source(sol_code, file_path=f"defi_lab:{label}")
        if rep.findings:
            f0 = rep.findings[0]
            exploits_found += 1
            sig = f"DEFI_LAB::EXPLOIT::{f0.category}::{uid}::{exploits_found}"
            chosen_json = json.dumps(
                {
                    "vulnerable": True,
                    "category": f0.category,
                    "severity": f0.severity,
                    "z3_witness": f0.z3_witness,
                    "fix": f0.fix_recommendation,
                    "foundry_poc": f0.foundry_poc,
                },
                ensure_ascii=False,
            )
            rej_json = json.dumps({"vulnerable": False, "summary": "No arithmetic invariant break found."})
            store.upsert_theorem_run(
                canonical_sig=sig,
                topic="DeFi Bug Bounty",
                title=f0.title,
                statement=f"{label}: {f0.summary}",
                domain_spec=f0.category,
                lhs_str=f"{label} ({f0.function_name})",
                rhs_str=f0.severity,
                status="REFUTED",
                proof_certificate=None,
                lemmas=[f0.category],
                counterexamples=[f0.z3_witness],
                barrier_tags=["z3_verified", f0.category],
                trace_steps=[{"step": "z3_smt", "detail": f0.economic_impact}],
                sft_messages=[
                    {
                        "role": "system",
                        "content": "You are Math Whiz DeFi Auditor. Return strict JSON diagnosing exact Solidity math/rounding vulnerabilities with Z3 witness and Foundry PoC.",
                    },
                    {"role": "user", "content": f"Audit this Solidity contract for arithmetic & invariant vulnerabilities:\n```solidity\n{sol_code.strip()}\n```"},
                    {"role": "assistant", "content": chosen_json},
                ],
                contrastive_pairs=[
                    {
                        "prompt": f"Audit Solidity contract ({label}):\n```solidity\n{sol_code.strip()}\n```",
                        "chosen": chosen_json,
                        "rejected": rej_json,
                        "error_hint": f"Missed {f0.category}: {f0.economic_impact}",
                    }
                ],
                cycles_used=1,
                rung="defi_z3",
                lean4_verified=False,
                lean4_code="",
                source="defi_lab:z3_exploit",
            )

    patches_verified = 0
    for label, safe_code in safes[: max(1, min(2, n_per))]:
        rep_s = audit_solidity_source(safe_code, file_path=f"defi_lab_safe:{label}")
        if len(rep_s.findings) == 0 and len(rep_s.safe_checks) >= 1:
            patches_verified += 1
            sig_s = f"DEFI_LAB::SAFE::{uid}::{patches_verified}"
            safe_json = json.dumps(
                {
                    "vulnerable": False,
                    "safe_checks": list(rep_s.safe_checks),
                },
                ensure_ascii=False,
            )
            store.upsert_theorem_run(
                canonical_sig=sig_s,
                topic="DeFi Safe Verification",
                title=f"Verified Patched {label}",
                statement=f"Patched contract passes Z3 UNSAT / invariant safety ({len(rep_s.safe_checks)} checks)",
                domain_spec="defi_safe",
                lhs_str=label,
                rhs_str="0 findings",
                status="PROVED",
                proof_certificate="; ".join(c["note"] for c in rep_s.safe_checks),
                lemmas=[c["function"] for c in rep_s.safe_checks],
                counterexamples=[],
                barrier_tags=["z3_unsat"],
                trace_steps=[{"step": "z3_unsat", "detail": c["note"]} for c in rep_s.safe_checks],
                sft_messages=[
                    {
                        "role": "system",
                        "content": "You are Math Whiz DeFi Auditor. Return strict JSON diagnosing exact Solidity math/rounding vulnerabilities with Z3 witness and Foundry PoC.",
                    },
                    {"role": "user", "content": f"Audit this Solidity contract for arithmetic & invariant vulnerabilities:\n```solidity\n{safe_code.strip()}\n```"},
                    {"role": "assistant", "content": safe_json},
                ],
                contrastive_pairs=[],
                cycles_used=1,
                rung="defi_z3",
                lean4_verified=False,
                lean4_code="",
                source="defi_lab:z3_safe",
            )

    brain = load_active_brain(store, checkpoints_dir)
    thm_inv = TheoremInvestigator(store=store, brain=brain)
    ineq_proved = 0
    traps_refuted = 0
    for ch, is_trap in _defi_ineq_and_trap_specs(rng)[: max(2, min(4, n_per))]:
        trep = thm_inv.investigate(ch, max_cycles=8, record_memory=True, auto_repair=False, run_lean4=False)
        if trep.status == "PROVED" and not is_trap:
            ineq_proved += 1
        elif trep.status == "REFUTED" and is_trap:
            traps_refuted += 1

    lean_ok = bool(get_lean_status().get("mathlib_available")) if run_lean4 else False
    lean_proved = 0
    if lean_ok:
        for spec in _dynamic_defi_lean_specs(rng, uid)[: min(3, n_per)]:
            pres = prove_lean_theorem(spec["lean_target"], store=store, timeout_s=35.0, record_memory=True)
            if pres.proved:
                lean_proved += 1

    distill_sync: dict[str, Any] = {}
    if export_distill:
        ft_root = Path(finetune_dir) if finetune_dir is not None else (Path(store.db_path).parent / "finetune")
        export_llm_finetune_bundle(store, out_dir=ft_root)
        distill_sync = build_distillation_bundle(store, out_dir=ft_root / "distill")

    watch_scan: dict[str, Any] = {}
    if scan_watch_dir and not (watch_dir is None and os.environ.get("PYTEST_CURRENT_TEST")):
        try:
            from math_whiz.notifier import scan_watched_bounty_repos

            watch_scan = scan_watched_bounty_repos(store, watch_dir=watch_dir, deep_verify=False)
        except Exception:
            watch_scan = {}

    return {
        "battery": "defi_lab",
        "exploits_found": exploits_found,
        "patches_verified": patches_verified,
        "ineq_proved": ineq_proved,
        "traps_refuted": traps_refuted,
        "lean_proved": lean_proved,
        "total_completed": exploits_found + patches_verified + ineq_proved + traps_refuted + lean_proved,
        "watch_scan": watch_scan,
        "distill_sync": (
            {"sft_count": distill_sync.get("train_count", 0), "dpo_count": distill_sync.get("dpo_count", 0)}
            if distill_sync
            else {}
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
