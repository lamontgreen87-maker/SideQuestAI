"""Physics Mode: curated & procedurally generated physics challenges solved through math.

Translates physical scenarios (kinematics, relativity, RC circuits, coupled resistors,
oscillators, orbital mechanics) into formal equation systems with real physical domain
constraints (e.g., positive time/mass, speed < c) and runs Gate 1 + Gate 2 verification.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import sympy as sp

from math_whiz.investigator import ScientificInvestigator
from math_whiz.memory import ExperienceStore
from math_whiz.sandbox import create_initial_state, equations_from_strs, is_sympy_stumper
from math_whiz.state import DomainConstraint, Verdict
from math_whiz.tokenizer import canonical_signature_text
from math_whiz.trainer import load_active_brain, run_sleep_cycle


@dataclass(frozen=True)
class PhysicsChallenge:
    """A formalized physics problem with its scenario description and physical constraints."""

    topic: str
    title: str
    description: str
    equations: tuple[str, ...]
    constraints: tuple[DomainConstraint, ...]
    source: str


def _curated_physics_bank() -> list[PhysicsChallenge]:
    return [
        PhysicsChallenge(
            topic="Kinematics",
            title="Braking Distance With Reaction Time",
            description=(
                "A car travels at speed v (m/s) with reaction time 0.5 s and brakes at 5 m/s^2. "
                "Total stopping distance is 45 m: 0.5*v + v**2 / 10 = 45. Find v > 0."
            ),
            equations=("v/2 + v**2/10 = 45",),
            constraints=(DomainConstraint("positive", "v", "physics:speed"),),
            source="physics:kinematics_braking",
        ),
        PhysicsChallenge(
            topic="Kinematics",
            title="Two-Vehicle Pursuit & Catch-Up",
            description=(
                "Car A starts 30 m ahead moving at constant 12 m/s (x = 30 + 12*t). "
                "Car B starts from rest accelerating at 4 m/s^2 (x = 2*t**2). "
                "Find catch-up time t > 0 and distance x."
            ),
            equations=("x = 30 + 12*t", "x = 2*t**2"),
            constraints=(
                DomainConstraint("positive", "t", "physics:time"),
                DomainConstraint("positive", "x", "physics:distance"),
            ),
            source="physics:kinematics_pursuit",
        ),
        PhysicsChallenge(
            topic="Special Relativity",
            title="Relativistic Lorentz Gamma Factor",
            description=(
                "A particle's kinetic energy equals 2*m*c^2, giving gamma = 1/sqrt(1 - beta**2) = 3 "
                "(where beta = v/c in (0, 1)). Solve for speed ratio beta > 0."
            ),
            equations=("1/sqrt(1 - beta**2) = 3",),
            constraints=(
                DomainConstraint("positive", "beta", "physics:relativity_pos"),
                DomainConstraint("positive", "1 - beta", "physics:subluminal"),
            ),
            source="physics:relativity_gamma",
        ),
        PhysicsChallenge(
            topic="Circuits",
            title="RC Capacitor Charging Time",
            description=(
                "A capacitor charges toward 12 V via V(t) = 12*(1 - exp(-t/4)). "
                "Find the time t > 0 (seconds) when capacitor voltage reaches 9 V."
            ),
            equations=("12*(1 - exp(-t/4)) = 9",),
            constraints=(DomainConstraint("positive", "t", "physics:time"),),
            source="physics:rc_circuit",
        ),
        PhysicsChallenge(
            topic="Circuits",
            title="Series & Parallel Resistor Identification",
            description=(
                "Two unknown resistors give 25 Ohm in series (R1 + R2 = 25) and 6 Ohm in parallel "
                "(1/R1 + 1/R2 = 1/6). Find R1 > 0 and R2 > 0."
            ),
            equations=("R1 + R2 = 25", "1/R1 + 1/R2 = 1/6"),
            constraints=(
                DomainConstraint("positive", "R1", "physics:resistance"),
                DomainConstraint("positive", "R2", "physics:resistance"),
            ),
            source="physics:resistors_2var",
        ),
        PhysicsChallenge(
            topic="Oscillations",
            title="Coupled Spring-Mass Period & Potential Energy",
            description=(
                "A mass m on spring k has period T = 2 s (sqrt(m/k) = 1/pi) and total elastic energy "
                "9 J at amplitude A = 0.5 m (k*A^2 / 2 = k/8 = 9). Find positive k and m."
            ),
            equations=("sqrt(m/k) = 1/pi", "k/8 = 9"),
            constraints=(
                DomainConstraint("positive", "m", "physics:mass"),
                DomainConstraint("positive", "k", "physics:stiffness"),
            ),
            source="physics:oscillator",
        ),
        PhysicsChallenge(
            topic="Orbital Mechanics",
            title="Two-Body Orbital & Escape Speed System",
            description=(
                "At orbital radius r, circular speed satisfies v_c = sqrt(mu/r) = 7 and escape speed "
                "satisfies v_e = sqrt(2*mu/r). Given mu = 392, find r > 0 and v_e > 0."
            ),
            equations=("sqrt(392/r) = 7", "v_e = sqrt(2*392/r)"),
            constraints=(
                DomainConstraint("positive", "r", "physics:radius"),
                DomainConstraint("positive", "v_e", "physics:speed"),
            ),
            source="physics:orbital",
        ),
        PhysicsChallenge(
            topic="Kinematics & Drag",
            title="Damped Exponential Speed Target",
            description=(
                "Velocity decays with linear drag plus gravity balance: 20*exp(-t/2) + t = 12. "
                "Find positive crossing time t > 0."
            ),
            equations=("20*exp(-t/2) + t = 12",),
            constraints=(DomainConstraint("positive", "t", "physics:time"),),
            source="physics:drag_transcendental",
        ),
    ]


def _forge_physics_problem(rng: random.Random) -> PhysicsChallenge:
    """Procedurally generate a fresh physics problem with guaranteed physical validity."""
    kind = rng.choice(["braking", "pursuit", "relativity", "rc", "resistors", "ballistics"])

    if kind == "braking":
        tr = rng.choice([sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 4)])
        a = rng.randint(4, 9)
        v_true = rng.randint(10, 30)
        dist = sp.simplify(v_true * tr + sp.Rational(v_true**2, 2 * a))
        return PhysicsChallenge(
            topic="Kinematics",
            title="Custom Reaction + Braking Speed",
            description=(
                f"Reaction time is {tr} s, deceleration is {a} m/s^2, and total stopping distance "
                f"is {dist} m. Solve {tr}*v + v^2/{2*a} = {dist} for initial speed v > 0."
            ),
            equations=(f"({tr})*v + v**2/{2*a} = {dist}",),
            constraints=(DomainConstraint("positive", "v", "physics:speed"),),
            source="physics:gen_braking",
        )

    if kind == "pursuit":
        lead = rng.randint(15, 60)
        v_lead = rng.randint(6, 18)
        a_chase = rng.choice([2, 4, 6])
        t_true = rng.randint(4, 12)
        # Ensure catch-up exists with clean integer/rational target
        half_a = sp.Rational(a_chase, 2)
        lead = int(half_a * t_true**2 - v_lead * t_true)
        if lead <= 0:
            lead = 24
        return PhysicsChallenge(
            topic="Kinematics",
            title="Custom Interceptor Pursuit",
            description=(
                f"Target starts {lead} m ahead at {v_lead} m/s. Interceptor starts from rest "
                f"with acceleration {a_chase} m/s^2. Find catch-up time t > 0 and position x."
            ),
            equations=(f"x = {lead} + {v_lead}*t", f"x = ({half_a})*t**2"),
            constraints=(
                DomainConstraint("positive", "t", "physics:time"),
                DomainConstraint("positive", "x", "physics:distance"),
            ),
            source="physics:gen_pursuit",
        )

    if kind == "relativity":
        gamma = rng.choice([2, 3, 4, 5])
        return PhysicsChallenge(
            topic="Special Relativity",
            title=f"Relativistic Speed for gamma = {gamma}",
            description=(
                f"Find speed ratio beta = v/c in (0, 1) where Lorentz factor 1/sqrt(1 - beta^2) = {gamma}."
            ),
            equations=(f"1/sqrt(1 - beta**2) = {gamma}",),
            constraints=(
                DomainConstraint("positive", "beta", "physics:relativity_pos"),
                DomainConstraint("positive", "1 - beta", "physics:subluminal"),
            ),
            source="physics:gen_relativity",
        )

    if kind == "rc":
        v0 = rng.choice([5, 9, 12, 24])
        tau = rng.randint(2, 8)
        frac = rng.choice([sp.Rational(1, 2), sp.Rational(3, 4), sp.Rational(2, 3)])
        vt = sp.simplify(v0 * frac)
        return PhysicsChallenge(
            topic="Circuits",
            title="Custom RC Charging Time",
            description=(
                f"A {v0} V source charges a capacitor with time constant tau = {tau} s. "
                f"Find t > 0 when V(t) = {vt} V."
            ),
            equations=(f"{v0}*(1 - exp(-t/{tau})) = {vt}",),
            constraints=(DomainConstraint("positive", "t", "physics:time"),),
            source="physics:gen_rc",
        )

    if kind == "resistors":
        r1 = rng.randint(3, 18)
        r2 = rng.randint(3, 18)
        r_sum = r1 + r2
        r_par = sp.Rational(r1 * r2, r1 + r2)
        return PhysicsChallenge(
            topic="Circuits",
            title="Custom Series/Parallel Resistor Pair",
            description=(
                f"Two resistors have series sum {r_sum} Ohm and parallel equivalent {r_par} Ohm. "
                "Find R1 > 0 and R2 > 0."
            ),
            equations=(f"R1 + R2 = {r_sum}", f"1/R1 + 1/R2 = 1/({r_par})"),
            constraints=(
                DomainConstraint("positive", "R1", "physics:resistance"),
                DomainConstraint("positive", "R2", "physics:resistance"),
            ),
            source="physics:gen_resistors",
        )

    # Ballistics with coupled height/time/speed
    v_y = rng.randint(15, 40)
    h_target = rng.randint(5, 25)
    g = 10
    return PhysicsChallenge(
        topic="Ballistics",
        title="Projectile Height & Impact Time",
        description=(
            f"A projectile launched upward with vertical speed {v_y} m/s (g = 10 m/s^2) reaches "
            f"height {h_target} m: {v_y}*t - 5*t^2 = {h_target}. Find valid flight time(s) t > 0."
        ),
        equations=(f"{v_y}*t - 5*t**2 = {h_target}",),
        constraints=(DomainConstraint("positive", "t", "physics:time"),),
        source="physics:gen_ballistics",
    )


def run_physics_session(
    store: ExperienceStore,
    brain: object | None = None,
    *,
    count: int = 4,
    max_cycles: int = 14,
    auto_finetune: bool = False,
    epochs: int = 6,
    checkpoints_dir: str = "checkpoints",
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate/select physics problems with physical domain rules and solve them via Gate 1 + Gate 2."""
    rng = random.Random(seed)
    active_brain = brain if brain is not None else load_active_brain(store, checkpoints_dir)
    inv = ScientificInvestigator(store=store, brain=active_brain)  # type: ignore[arg-type]

    bank = _curated_physics_bank()
    rng.shuffle(bank)

    chosen: list[PhysicsChallenge] = []
    seen_sigs: set[str] = set()
    # Mix curated classics and procedurally generated physics setups
    candidates = list(bank) + [_forge_physics_problem(rng) for _ in range(count * 2)]
    for prob in candidates:
        if len(chosen) >= count:
            break
        try:
            st = create_initial_state(prob.equations, extra_constraints=prob.constraints)
            sig = canonical_signature_text(equations_from_strs(st.original_eq_strs))
        except Exception:
            continue
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        chosen.append(prob)

    items: list[dict[str, Any]] = []
    verified_cnt = 0
    rejected_cnt = 0
    unsolved_cnt = 0

    for prob in chosen:
        st = create_initial_state(prob.equations, extra_constraints=prob.constraints)
        sig = canonical_signature_text(equations_from_strs(st.original_eq_strs))
        stumper = is_sympy_stumper(prob.equations, timeout_s=1.0)
        pid = store.upsert_problem(
            canonical_sig=sig,
            equations=prob.equations,
            source=prob.source,
            sympy_stumper=stumper,
        )

        rep = inv.investigate(
            prob.equations,
            max_cycles=max_cycles,
            record_memory=True,
            problem_id=pid,
            extra_constraints=prob.constraints,
        )
        if rep.verdict == Verdict.VERIFIED:
            verified_cnt += 1
        elif rep.verdict == Verdict.REJECTED:
            rejected_cnt += 1
        else:
            unsolved_cnt += 1

        steps_out = [
            {
                "cycle": s.cycle,
                "stage_summary": s.stage_summary,
                "probe_note": s.probe_note,
                "compared_candidates": s.compared_candidates,
                "move_type": s.hypothesis.chosen.move.move_type if s.hypothesis.chosen else "ABSTAIN",
                "evidence_reasons": list(s.hypothesis.chosen.reasons) if s.hypothesis.chosen else [],
                "experiment_note": s.experiment_note,
                "complexity_before": s.complexity_before,
                "complexity_after": s.complexity_after,
            }
            for s in rep.steps
        ]
        rejected_unphysical = [
            {"assignment": rc.assignment, "reason": rc.rejected_reason}
            for rc in rep.verification.rejected_candidates
        ]

        items.append(
            {
                "problem_id": pid,
                "topic": prob.topic,
                "title": prob.title,
                "description": prob.description,
                "equations": list(prob.equations),
                "constraints": [f"{c.expr_str} ({c.kind})" for c in prob.constraints],
                "verdict": rep.verdict.value,
                "solutions": [dict(s) for s in rep.solutions],
                "rejected_unphysical": rejected_unphysical,
                "cycles_used": rep.cycles_used,
                "completeness_note": rep.verification.completeness_note,
                "steps": steps_out,
            }
        )

    sleep_info: dict[str, Any] | None = None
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
        "count": len(items),
        "verified_count": verified_cnt,
        "rejected_count": rejected_cnt,
        "unsolved_count": unsolved_cnt,
        "items": items,
        "sleep": sleep_info,
    }
