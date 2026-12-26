"""Universal Textbook Curriculum Builder & Autonomous Self-Authoring Queue.

Turns Lawrence's Living Universe Textbook into a comprehensive encyclopedia of
reality spanning Parts I-XII:
  - Gravity & Relativity (I), Cosmology (II), Thermodynamics & Info (III),
    Fluids & Waves (IV), Live Cluster Discoveries (V), Open Conjectures (VI App.),
    Classical Mechanics & Orbits (VII), Electromagnetism & Optics (VIII),
    Quantum & Nuclear Physics (IX), Stars, Galaxies & Planets (X),
    Chemistry, Biology & Living Systems (XI), Mathematics of Reality (XII).

Provides:
  1. `universal_foundation_chapters()` -> 18 Gate-1/Gate-2 verified starter
     chapters across every branch of nature and mathematics (kept distinct from
     `seed_core_textbook()` so baseline 5-chapter unit contracts stay intact).
  2. `UNIVERSAL_AUTHORING_BACKLOG` -> 24+ deeper frontier/cross-disciplinary
     topics for Lawrence's autonomous authoring loop (`author_next_universal_chapter`).
"""
from __future__ import annotations

from typing import Any, Dict, List

UNIVERSAL_PART_TITLES: Dict[int, str] = {
    0: "Part 0 · Basic Physics (Start to Finish)",
    1: "Part I · Gravity, Black Holes & Relativistic Horizons",
    2: "Part II · Cosmology, Supernovae & Cosmic Structure",
    3: "Part III · Thermodynamics, Information & Statistical Physics",
    4: "Part IV · Fluids, Waves & Nonlinear Bounds",
    5: "Part V · Verified Cluster Discoveries (Live Lab)",
    6: "Appendix · Open Frontier Conjectures (Unproven)",
    7: "Part VI · Classical Mechanics, Orbits & Oscillations",
    8: "Part VII · Electromagnetism, Optics & Maxwell Synthesis",
    9: "Part VIII · Quantum Mechanics, Atoms & Nuclear Physics",
    10: "Part IX · Stars, Galaxies & Planetary Equilibrium",
    11: "Part X · Chemistry, Biology & Living Systems Scaling",
    12: "Part XI · Mathematics of Reality (Symmetry, Entropy & Chaos)",
    13: "Part XII · MathBot Frontier Proofs (Live Math Lab)",
    14: "Part 0B · Basic Math (Start to Finish)",
    15: "Part XIII · Chemistry: Orbitals, Equilibrium & Electrochemistry",
    16: "Part XIV · Biology, Neuroscience & Population Ecology",
    17: "Part XV · Earth, Geophysics & Planetary Climate",
    18: "Part XVI · Computing, AI Scaling & Control Theory",
}


def _spec(
    *,
    chapter_id: str,
    part_num: int,
    slug: str,
    chapter_title: str,
    chapter_summary: str,
    order_idx: int,
    pillar: str,
    lesson_id: str,
    title: str,
    level: str,
    source_refs: List[str],
    equations: List[Dict[str, Any]],
    intuition: str,
    variables: List[Dict[str, str]],
    regime_limits: str,
    derivation_steps: List[str],
    universe_anchor: str,
    worked_example: Dict[str, Any],
    problems: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "chapter_id": chapter_id,
        "part_num": part_num,
        "slug": slug,
        "chapter_title": chapter_title,
        "chapter_summary": chapter_summary,
        "order_idx": order_idx,
        "pillar": pillar,
        "lesson_id": lesson_id,
        "title": title,
        "level": level,
        "source_refs": source_refs,
        "equations": equations,
        "intuition": intuition,
        "variables": variables,
        "regime_limits": regime_limits,
        "derivation_steps": derivation_steps,
        "universe_anchor": universe_anchor,
        "worked_example": worked_example,
        "problems": problems,
    }


def universal_foundation_chapters() -> List[Dict[str, Any]]:
    """Return Gate-1/Gate-2 verified chapters: Basic Physics, Basic Math, Universal Atlas, Expanded Subjects, Appendix & MathBot."""
    from lawrence_math_and_appendix_curriculum import (
        appendix_open_conjecture_chapters,
        basic_math_foundation_chapters,
        completed_universal_backlog_chapters,
    )
    from lawrence_subject_expansions import expanded_subject_chapters

    return (
        basic_physics_foundation_chapters()
        + basic_math_foundation_chapters()
        + _universal_cross_domain_chapters()
        + completed_universal_backlog_chapters()
        + expanded_subject_chapters()
        + appendix_open_conjecture_chapters()
        + mathbot_foundation_chapters()
    )


def basic_physics_foundation_chapters() -> List[Dict[str, Any]]:
    """Complete 10-chapter Basic Physics progression from motion & forces through circuits & light quanta."""
    return [
        _spec(
            chapter_id="ch_phys_01_motion",
            part_num=0,
            slug="basic-physics-01-kinematics",
            chapter_title="Basic Physics 1: Position, Velocity & Acceleration",
            chapter_summary="Starting from zero: measuring distance, speed, velocity, and constant acceleration in space and time.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_phys_01_motion",
            title="Lesson 1 · Motion in a Straight Line & Free Fall",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "v_f", "rhs": "v_0 + a_acc * t_el", "vars": {"v_f": "m/s", "v_0": "m/s", "a_acc": "m/s^2", "t_el": "s"}},
                {"lhs": "d_pos", "rhs": "v_0 * t_el + (1/2) * a_acc * t_el**2", "vars": {"d_pos": "m", "v_0": "m/s", "t_el": "s", "a_acc": "m/s^2"}},
            ],
            intuition=(
                "Physics begins by asking two everyday questions: where is an object right now, and how fast is its location changing? "
                "Velocity measures how many meters an object moves each second, while acceleration measures how rapidly that velocity itself speeds up or slows down each second."
            ),
            variables=[
                {"symbol": "d_pos", "units": "m", "meaning": "Displacement traveled from starting point"},
                {"symbol": "v_0", "units": "m/s", "meaning": "Initial velocity at t = 0"},
                {"symbol": "v_f", "units": "m/s", "meaning": "Final velocity after elapsed time t_el"},
                {"symbol": "a_acc", "units": "m/s^2", "meaning": "Constant acceleration (rate of velocity change)"},
                {"symbol": "t_el", "units": "s", "meaning": "Elapsed travel time in seconds"},
            ],
            regime_limits="Exact for uniform 1D acceleration in the non-relativistic regime v << c; air resistance and variable thrust require numerical integration.",
            derivation_steps=[
                "Integrate constant acceleration a_acc over time t_el starting from v_0: v(t) = v_0 + a_acc * t_el.",
                "Because velocity rises linearly, average speed over [0, t_el] equals (v_0 + v_f)/2.",
                "Multiply average velocity by t_el: d_pos = v_0 * t_el + (1/2) * a_acc * t_el^2, checking [m/s * s] + [(m/s^2) * s^2] = m.",
            ],
            universe_anchor="Every object dropped near Earth's surface accelerates downward at g = 9.81 m/s^2 regardless of mass in vacuum, proven by Apollo 15's hammer-and-feather drop on the Moon (g_moon = 1.62 m/s^2).",
            worked_example={
                "prompt": "A stone is dropped from rest (v_0 = 0 m/s) off a cliff at g = 9.81 m/s^2. How far d_pos (in meters) does it fall in t_el = 3.0 s?",
                "solution_python": (
                    "v0 = 0.0\ng = 9.81\nt = 3.0\n"
                    "d = v0 * t + 0.5 * g * (t ** 2)\n"
                    "print(f'ANSWER={d:.6f} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Drop initial term v_0 = 0 and plug constants", "latex": r"\color{#38bdf8}{d} = \frac{1}{2}\left(9.81\,\frac{\text{m}}{\color{#fb7185}{\cancel{\text{s}^2}}}\right)\left(3.0\,\color{#fb7185}{\cancel{\text{s}}}\right)^2"},
                    {"step": 2, "note": "Multiply 4.905 * 9 cleanly", "latex": r"\boxed{\color{#4ade80}{d \approx 44.145\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys01_car_accel",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "An electric car accelerates from rest (v_0 = 0) at a_acc = 4.0 m/s^2 for t_el = 5.0 s. What final speed v_f (in m/s) does it reach?",
                    "hint": "Use v_f = v_0 + a_acc * t_el.",
                    "common_pitfall": "Multiplying by 0.5*t^2 instead of t (that computes distance, not speed!).",
                    "explanation": "At +4 m/s every second for 5 seconds, speed climbs smoothly to 20 m/s (~45 mph).",
                    "solution_python": (
                        "v_f = 0.0 + 4.0 * 5.0\n"
                        "print(f'ANSWER={v_f:.6f} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply acceleration by elapsed seconds", "latex": r"\color{#38bdf8}{v_f} = \left(4.0\,\frac{\text{m}}{\text{s}\cdot\color{#fb7185}{\cancel{\text{s}}}}\right)(5.0\,\color{#fb7185}{\cancel{\text{s}}})"},
                        {"step": 2, "note": "Boxed final velocity", "latex": r"\boxed{\color{#4ade80}{v_f = 20.0\ \text{m/s}}}"},
                    ],
                },
                {
                    "id": "prob_phys01_runway_dist",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A sprinter starting at v_0 = 2.0 m/s accelerates at a_acc = 1.5 m/s^2 for t_el = 4.0 s. How many meters d_pos do they cover?",
                    "hint": "Compute v_0*t + 0.5*a*t^2.",
                    "common_pitfall": "Forgetting the initial velocity displacement term v_0 * t = 8.0 m.",
                    "explanation": "2*4 + 0.5*1.5*16 = 8 + 12 = 20 meters covered.",
                    "solution_python": (
                        "d = 2.0 * 4.0 + 0.5 * 1.5 * (4.0 ** 2)\n"
                        "print(f'ANSWER={d:.6f} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Separate steady coasting + accelerated gain", "latex": r"\color{#38bdf8}{d} = (2.0)(4.0) + \frac{1}{2}(1.5)(16)\,\text{m}"},
                        {"step": 2, "note": "Sum 8 m + 12 m", "latex": r"\boxed{\color{#4ade80}{d = 20.0\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_02_forces",
            part_num=0,
            slug="basic-physics-02-newtons-laws",
            chapter_title="Basic Physics 2: Forces, Newton's Laws & Friction",
            chapter_summary="Why objects resist changes in motion (inertia), how net force bends velocity (F=ma), and how friction opposes sliding.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_phys_02_forces",
            title="Lesson 2 · Forces, Mass, Weight & Friction",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "F_net", "rhs": "m_obj * a_acc", "vars": {"F_net": "N", "m_obj": "kg", "a_acc": "m/s^2"}},
                {"lhs": "F_fric", "rhs": "mu_k * N_norm", "vars": {"F_fric": "N", "mu_k": "1", "N_norm": "N"}},
            ],
            intuition=(
                "An object left completely alone keeps moving at steady speed forever (Newton's First Law). "
                "Forces change motion: pushing twice as hard produces twice the acceleration, while packing twice as much mass makes it twice as stubborn (a = F_net / m)."
            ),
            variables=[
                {"symbol": "F_net", "units": "N", "meaning": "Vector sum of all forces acting on the body (Newtons)"},
                {"symbol": "m_obj", "units": "kg", "meaning": "Inertial mass resisting acceleration"},
                {"symbol": "a_acc", "units": "m/s^2", "meaning": "Resulting acceleration along net force direction"},
                {"symbol": "F_fric", "units": "N", "meaning": "Kinetic sliding friction opposing relative motion"},
                {"symbol": "mu_k", "units": "1", "meaning": "Dimensionless coefficient of kinetic friction"},
                {"symbol": "N_norm", "units": "N", "meaning": "Surface perpendicular support (normal) force"},
            ],
            regime_limits="Valid for constant mass macro-objects moving at v << c; static friction before sliding satisfies F_s <= mu_s * N_norm.",
            derivation_steps=[
                "Define inertial force unit 1 Newton = 1 kg * m / s^2 from momentum rate dp/dt = d(m*v)/dt = m*a.",
                "Sum all pushes minus opposing surface friction: F_net = F_push - mu_k * N_norm.",
                "Divide net unbalanced force by object mass to obtain acceleration a_acc = F_net / m_obj.",
            ],
            universe_anchor="Every bridge truss, car brake pad, rocket thrust-to-weight ratio, and tectonic earthquake slip obeys F_net = m*a and Coulomb dry friction.",
            worked_example={
                "prompt": "You push a 50 kg crate horizontally with 250 N while kinetic friction resists with mu_k = 0.20 (normal force N_norm = 490.5 N). Find acceleration a_acc in m/s^2.",
                "solution_python": (
                    "F_push = 250.0\nF_fric = 0.20 * 490.5\n"
                    "a = (F_push - F_fric) / 50.0\n"
                    "print(f'ANSWER={a:.6f} UNIT=m/s^2')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute opposing friction 0.20 * 490.5 N = 98.1 N", "latex": r"\color{#fbbf24}{F_{\text{fric}}} = 0.20\,(490.5\,\text{N}) = 98.1\,\text{N}"},
                    {"step": 2, "note": "Subtract friction and divide by mass, canceling kg", "latex": r"\color{#38bdf8}{a} = \frac{(250 - 98.1)\,\frac{\color{#fb7185}{\cancel{\text{kg}}}\cdot\text{m}}{\text{s}^2}}{50\,\color{#fb7185}{\cancel{\text{kg}}}} \implies \boxed{\color{#4ade80}{a = 3.038\ \text{m/s}^2}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys02_net_force",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "What net force F_net (in Newtons) accelerates a 1,200 kg car at 2.5 m/s^2?",
                    "hint": "Multiply m_obj * a_acc directly in SI units.",
                    "common_pitfall": "Multiplying by 9.81 unnecessarily—mass in kg already accelerates at 2.5 m/s^2.",
                    "explanation": "1200 kg * 2.5 m/s^2 = 3,000 N.",
                    "solution_python": (
                        "F = 1200.0 * 2.5\n"
                        "print(f'ANSWER={F:.6f} UNIT=N')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Apply F_net = m * a", "latex": r"\color{#38bdf8}{F_{\text{net}}} = (1200\,\text{kg})(2.5\,\text{m/s}^2)"},
                        {"step": 2, "note": "Boxed force", "latex": r"\boxed{\color{#4ade80}{F_{\text{net}} = 3000\ \text{N}}}"},
                    ],
                },
                {
                    "id": "prob_phys02_friction_stop",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A hockey puck rests on rough ice supporting N_norm = 2.0 N with mu_k = 0.15. Compute the resisting friction force F_fric in Newtons.",
                    "hint": "Use F_fric = mu_k * N_norm.",
                    "common_pitfall": "Forgetting mu_k is dimensionless so output remains in Newtons.",
                    "explanation": "0.15 * 2.0 N = 0.30 N friction drag.",
                    "solution_python": (
                        "Ff = 0.15 * 2.0\n"
                        "print(f'ANSWER={Ff:.6f} UNIT=N')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply dimensionless mu_k by normal force", "latex": r"\color{#38bdf8}{F_{\text{fric}}} = 0.15 \times 2.0\,\text{N}"},
                        {"step": 2, "note": "Boxed friction force", "latex": r"\boxed{\color{#4ade80}{F_{\text{fric}} = 0.30\ \text{N}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_03_energy",
            part_num=0,
            slug="basic-physics-03-work-energy",
            chapter_title="Basic Physics 3: Work, Kinetic & Potential Energy",
            chapter_summary="Energy as nature's conserved accounting currency: pushing force over distance converts height into motion.",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_phys_03_energy",
            title="Lesson 3 · Work, Motion Energy & Conservation",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "W_work", "rhs": "F_app * d_move", "vars": {"W_work": "J", "F_app": "N", "d_move": "m"}},
                {"lhs": "K_eng", "rhs": "(1/2) * m_obj * v_spd**2", "vars": {"K_eng": "J", "m_obj": "kg", "v_spd": "m/s"}},
                {"lhs": "U_grav", "rhs": "m_obj * g_acc * h_alt", "vars": {"U_grav": "J", "m_obj": "kg", "g_acc": "m/s^2", "h_alt": "m"}},
            ],
            intuition=(
                "Whenever a force pushes an object forward through a distance, it deposits Energy (measured in Joules). "
                "Energy transforms smoothly between stored height energy (U = m*g*h) and motion energy (K = 1/2 m v^2) while the total sum stays conserved."
            ),
            variables=[
                {"symbol": "W_work", "units": "J", "meaning": "Mechanical work transferred along displacement"},
                {"symbol": "F_app", "units": "N", "meaning": "Force component parallel to motion"},
                {"symbol": "d_move", "units": "m", "meaning": "Distance pushed along force direction"},
                {"symbol": "K_eng", "units": "J", "meaning": "Translational kinetic energy of motion"},
                {"symbol": "U_grav", "units": "J", "meaning": "Near-surface gravitational potential energy"},
                {"symbol": "m_obj", "units": "kg", "meaning": "Object mass"},
                {"symbol": "v_spd", "units": "m/s", "meaning": "Speed magnitude"},
                {"symbol": "g_acc", "units": "m/s^2", "meaning": "Local gravitational field strength (9.81)"},
                {"symbol": "h_alt", "units": "m", "meaning": "Vertical height above reference floor"},
            ],
            regime_limits="Mechanical energy K + U stays exact without friction/drag; U = m*g*h holds near planetary surfaces h << R_planet.",
            derivation_steps=[
                "Start from kinematics v^2 = v_0^2 + 2*a*d and multiply both sides by (1/2)*m_obj.",
                "Recognize m_obj*a = F_app -> change in kinetic energy equals work W = F_app * d_move (Work-Energy Theorem).",
                "For falling height h_alt under gravity F = m*g, equating (1/2)*m*v^2 = m*g*h cancels m cleanly, yielding v = sqrt(2*g*h).",
            ],
            universe_anchor="Every hydroelectric dam, roller-coaster drop, regenerative EV brake, and nutritional Calorie (1 kcal = 4,184 J) tracks Joules of conserved energy.",
            worked_example={
                "prompt": "A 600 kg roller-coaster car starts from rest at h_alt = 25 m (g = 9.81 m/s^2). How much gravitational potential energy U_grav (in Joules) converts to kinetic energy at the bottom?",
                "solution_python": (
                    "U = 600.0 * 9.81 * 25.0\n"
                    "print(f'ANSWER={U:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Check m*g*h produces kg*m^2/s^2 = Joules", "latex": r"\color{#38bdf8}{U_{\text{grav}}} = (600\,\text{kg})(9.81\,\text{m/s}^2)(25\,\text{m})"},
                    {"step": 2, "note": "Evaluate exact Joules", "latex": r"\boxed{\color{#4ade80}{U_{\text{grav}} = 1.4715 \times 10^5\ \text{J} \quad (147.15\ \text{kJ})}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys03_coaster_speed",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Using (1/2)*m*v^2 = m*g*h, compute frictionless bottom speed v_spd (in m/s) after dropping h_alt = 20 m (g = 9.81 m/s^2).",
                    "hint": "Mass m cancels out! Compute math.sqrt(2 * 9.81 * 20).",
                    "common_pitfall": "Forgetting the factor of 2 or forgetting the square root when isolating v.",
                    "explanation": "Light and heavy coasters hit ~19.81 m/s identically after a 20 m drop.",
                    "solution_python": (
                        "import math\n"
                        "v = math.sqrt(2.0 * 9.81 * 20.0)\n"
                        "print(f'ANSWER={v:.6f} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel mass m from both sides", "latex": r"\frac{1}{2}\color{#fb7185}{\cancel{m}} v^2 = \color{#fb7185}{\cancel{m}} g h \implies \color{#38bdf8}{v} = \sqrt{2 g h}"},
                        {"step": 2, "note": "Compute sqrt(392.4)", "latex": r"\boxed{\color{#4ade80}{v \approx 19.809\ \text{m/s}}}"},
                    ],
                },
                {
                    "id": "prob_phys03_kinetic",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute kinetic energy K_eng (in Joules) of a 2.0 kg drone flying at 15.0 m/s.",
                    "hint": "Remember to square velocity: 0.5 * 2 * 15^2.",
                    "common_pitfall": "Forgetting either the 0.5 factor or squaring v.",
                    "explanation": "K = 0.5 * 2 * 225 = 225 J.",
                    "solution_python": (
                        "K = 0.5 * 2.0 * (15.0 ** 2)\n"
                        "print(f'ANSWER={K:.6f} UNIT=J')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Plug mass and squared speed", "latex": r"\color{#38bdf8}{K} = \frac{1}{2}(2.0\,\text{kg})(15.0\,\text{m/s})^2"},
                        {"step": 2, "note": "Boxed Joules", "latex": r"\boxed{\color{#4ade80}{K = 225.0\ \text{J}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_04_momentum",
            part_num=0,
            slug="basic-physics-04-momentum-impulse",
            chapter_title="Basic Physics 4: Momentum, Impulse & Collisions",
            chapter_summary="Why total momentum survives every internal crash while stretching collision duration cuts peak impact force.",
            order_idx=4,
            pillar="frontier_c",
            lesson_id="les_phys_04_momentum",
            title="Lesson 4 · Momentum Conservation & Airbags (Impulse)",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "p_mom", "rhs": "m_obj * v_spd", "vars": {"p_mom": "kg*m/s", "m_obj": "kg", "v_spd": "m/s"}},
                {"lhs": "J_imp", "rhs": "F_avg * dt_col", "vars": {"J_imp": "N*s", "F_avg": "N", "dt_col": "s"}},
            ],
            intuition=(
                "A fast bowling ball is harder to stop than a fast tennis ball because Momentum multiplies mass AND velocity (p = m*v). "
                "When two objects collide, total momentum stays strictly locked; doubling the stopping time dt with an airbag cuts peak force F_avg in half!"
            ),
            variables=[
                {"symbol": "p_mom", "units": "kg*m/s", "meaning": "Linear momentum vector magnitude"},
                {"symbol": "m_obj", "units": "kg", "meaning": "Object mass"},
                {"symbol": "v_spd", "units": "m/s", "meaning": "Velocity"},
                {"symbol": "J_imp", "units": "N*s", "meaning": "Impulse delivered (equals change in momentum dp)"},
                {"symbol": "F_avg", "units": "N", "meaning": "Average impact force during collision"},
                {"symbol": "dt_col", "units": "s", "meaning": "Collision contact duration"},
            ],
            regime_limits="Exact total momentum conservation holds for isolated systems with zero external net force, even in inelastic crashes where kinetic energy converts to heat.",
            derivation_steps=[
                "Rewrite Newton's Second Law as F_net = dp/dt = d(m*v)/dt.",
                "Multiply both sides by collision window dt_col: Impulse J_imp = F_avg * dt_col = Delta p.",
                "Confirm unit equivalence: 1 N*s = (1 kg*m/s^2)*s = 1 kg*m/s identically.",
            ],
            universe_anchor="Governs car airbags and helmet foam (stretching dt from 5 ms to 100 ms drops peak G-force 20x), billiards breaks, and rocket exhaust propulsion.",
            worked_example={
                "prompt": "A 70 kg crash dummy moving at 20 m/s stops against an airbag in dt_col = 0.14 s. Find the magnitude of average stopping force F_avg in Newtons.",
                "solution_python": (
                    "dp = 70.0 * 20.0\n"
                    "F = dp / 0.14\n"
                    "print(f'ANSWER={F:.6f} UNIT=N')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute momentum change J = 70 * 20 = 1,400 N*s", "latex": r"\Delta p = (70\,\text{kg})(20\,\text{m/s}) = 1400\,\text{N}\cdot\text{s}"},
                    {"step": 2, "note": "Divide by airbag time and cancel seconds", "latex": r"\color{#38bdf8}{F_{\text{avg}}} = \frac{1400\,\text{N}\cdot\color{#fb7185}{\cancel{\text{s}}}}{0.14\,\color{#fb7185}{\cancel{\text{s}}}} \implies \boxed{\color{#4ade80}{F_{\text{avg}} = 1.0 \times 10^4\ \text{N}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys04_impulse",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A bat hits a baseball with F_avg = 4,500 N for dt_col = 0.0020 s. Compute impulse J_imp in N*s.",
                    "hint": "Multiply force * duration directly.",
                    "common_pitfall": "Converting milliseconds to seconds incorrectly (2 ms = 0.002 s, not 0.02 s).",
                    "explanation": "4500 * 0.002 = 9.0 N*s of momentum impulse delivered to the ball.",
                    "solution_python": (
                        "J = 4500.0 * 0.002\n"
                        "print(f'ANSWER={J:.6f} UNIT=N*s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply F_avg * dt_col", "latex": r"\color{#38bdf8}{J} = (4500\,\text{N})(0.002\,\text{s})"},
                        {"step": 2, "note": "Boxed impulse", "latex": r"\boxed{\color{#4ade80}{J = 9.0\ \text{N}\cdot\text{s}}}"},
                    ],
                },
                {
                    "id": "prob_phys04_inelastic_stick",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A 2.0 kg toy cart at 6.0 m/s hits and sticks to a stationary 4.0 kg cart. Find their combined final speed v_f (in m/s).",
                    "hint": "Momentum p_before = 2*6 = (2 + 4)*v_f.",
                    "common_pitfall": "Trying to conserve kinetic energy—sticking collisions lose KE into heat/sound!",
                    "explanation": "12 kg*m/s shared across 6 kg yields 2.0 m/s.",
                    "solution_python": (
                        "v_f = (2.0 * 6.0) / (2.0 + 4.0)\n"
                        "print(f'ANSWER={v_f:.6f} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Conserve momentum p_i = p_f and cancel kg", "latex": r"\color{#38bdf8}{v_f} = \frac{2.0\,\color{#fb7185}{\cancel{\text{kg}}}\cdot 6.0\,\text{m/s}}{(2.0 + 4.0)\,\color{#fb7185}{\cancel{\text{kg}}}}"},
                        {"step": 2, "note": "Divide 12 / 6", "latex": r"\boxed{\color{#4ade80}{v_f = 2.0\ \text{m/s}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_05_rotation",
            part_num=0,
            slug="basic-physics-05-circular-torque",
            chapter_title="Basic Physics 5: Circular Motion & Torque",
            chapter_summary="Why turning requires inward centripetal acceleration v^2/r and why wrench leverage multiplies rotational twist r*F.",
            order_idx=5,
            pillar="frontier_c",
            lesson_id="les_phys_05_rotation",
            title="Lesson 5 · Turning Circles, Centripetal Pull & Torque",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "a_cent", "rhs": "v_tan**2 / r_rad", "vars": {"a_cent": "m/s^2", "v_tan": "m/s", "r_rad": "m"}},
                {"lhs": "tau_trq", "rhs": "r_arm * F_perp", "vars": {"tau_trq": "N*m", "r_arm": "m", "F_perp": "N"}},
            ],
            intuition=(
                "Even at constant speed on a circular racetrack, your velocity vector keeps turning inward—requiring constant inward centripetal acceleration v^2/r. "
                "Meanwhile, rotating doors and bolts respond not to force alone, but to Torque = lever arm * perpendicular force."
            ),
            variables=[
                {"symbol": "a_cent", "units": "m/s^2", "meaning": "Inward centripetal acceleration turning direction"},
                {"symbol": "v_tan", "units": "m/s", "meaning": "Tangential speed around circle"},
                {"symbol": "r_rad", "units": "m", "meaning": "Circular turn radius"},
                {"symbol": "tau_trq", "units": "N*m", "meaning": "Rotational torque (turning twist)"},
                {"symbol": "r_arm", "units": "m", "meaning": "Perpendicular lever distance from pivot axis"},
                {"symbol": "F_perp", "units": "N", "meaning": "Force applied perpendicular to lever arm"},
            ],
            regime_limits="Uniform circular speed keeps magnitude constant while turning continuously; rigid-body rotation obeys tau = I * alpha below relativistic rim speeds.",
            derivation_steps=[
                "Compare two velocity arrows spaced by tiny angle dtheta: |dv| = v_tan * dtheta with arclength ds = r_rad * dtheta = v_tan * dt.",
                "Divide |dv|/dt = v_tan * (v_tan/r_rad) -> a_cent = v_tan^2 / r_rad directed radially inward.",
                "Define turning power per radian dW/dtheta = F_perp * (r_arm dtheta)/dtheta = r_arm * F_perp = tau_trq.",
            ],
            universe_anchor="Explains why highway curves are banked, how space-station centrifuges mimic gravity, and why door handles sit far from hinges to maximize torque.",
            worked_example={
                "prompt": "A car rounds a flat curve of radius r_rad = 50 m at speed v_tan = 20 m/s. Compute required inward centripetal acceleration a_cent in m/s^2.",
                "solution_python": (
                    "a_c = (20.0 ** 2) / 50.0\n"
                    "print(f'ANSWER={a_c:.6f} UNIT=m/s^2')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Square speed and cancel one meter factor", "latex": r"\color{#38bdf8}{a_c} = \frac{400\,\text{m}^{\color{#fb7185}{\cancel{2}}\to 1}/\text{s}^2}{50\,\color{#fb7185}{\cancel{\text{m}}}}"},
                    {"step": 2, "note": "Evaluate 400 / 50 (~0.82 g lateral cornering)", "latex": r"\boxed{\color{#4ade80}{a_c = 8.0\ \text{m/s}^2}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys05_torque",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A mechanic pulls perpendicularly with F_perp = 120 N on the end of a r_arm = 0.35 m wrench. Compute applied torque tau_trq in N*m.",
                    "hint": "Multiply lever arm * perpendicular force.",
                    "common_pitfall": "Converting 35 cm poorly (0.35 m, not 3.5 m).",
                    "explanation": "0.35 m * 120 N = 42 N*m of bolt torque.",
                    "solution_python": (
                        "tau = 0.35 * 120.0\n"
                        "print(f'ANSWER={tau:.6f} UNIT=N*m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply lever length by force", "latex": r"\color{#38bdf8}{\tau} = (0.35\,\text{m})(120\,\text{N})"},
                        {"step": 2, "note": "Boxed torque", "latex": r"\boxed{\color{#4ade80}{\tau = 42.0\ \text{N}\cdot\text{m}}}"},
                    ],
                },
                {
                    "id": "prob_phys05_centrifuge",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A rotating centrifuge ring of radius r_rad = 10 m wants Earth gravity a_cent = 9.81 m/s^2. Find rim speed v_tan in m/s.",
                    "hint": "Solve v_tan = math.sqrt(a_cent * r_rad).",
                    "common_pitfall": "Forgetting to take square root after multiplying a_cent * r_rad.",
                    "explanation": "sqrt(9.81 * 10) = 9.9045 m/s simulates 1g inside a 10 m ring.",
                    "solution_python": (
                        "import math\n"
                        "v = math.sqrt(9.81 * 10.0)\n"
                        "print(f'ANSWER={v:.6f} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Rearrange v^2 = a_c * r", "latex": r"\color{#38bdf8}{v_{\text{tan}}} = \sqrt{9.81 \times 10}\,\text{m/s}"},
                        {"step": 2, "note": "Boxed rim speed", "latex": r"\boxed{\color{#4ade80}{v_{\text{tan}} \approx 9.9045\ \text{m/s}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_06_fluids",
            part_num=0,
            slug="basic-physics-06-pressure-buoyancy",
            chapter_title="Basic Physics 6: Fluid Pressure & Buoyancy",
            chapter_summary="Why deep water crushes equally from every direction and why displaced fluid weight lifts floating steel ships.",
            order_idx=6,
            pillar="frontier_c",
            lesson_id="les_phys_06_fluids",
            title="Lesson 6 · Hydrostatic Pressure, Pascal & Archimedes",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "P_fluid", "rhs": "rho_f * g_acc * h_depth", "vars": {"P_fluid": "Pa", "rho_f": "kg/m^3", "g_acc": "m/s^2", "h_depth": "m"}},
                {"lhs": "F_buoy", "rhs": "rho_f * g_acc * V_disp", "vars": {"F_buoy": "N", "rho_f": "kg/m^3", "g_acc": "m/s^2", "V_disp": "m^3"}},
            ],
            intuition=(
                "Fluid pressure grows strictly with the weight of liquid overhead: every 10 meters deeper in water adds roughly one whole atmosphere! "
                "Because pressure at the bottom of a submerged body exceeds pressure at the top, fluid pushes upward by the exact weight of displaced fluid (Archimedes' principle)."
            ),
            variables=[
                {"symbol": "P_fluid", "units": "Pa", "meaning": "Gauge hydrostatic fluid pressure (Pascals = N/m^2)"},
                {"symbol": "rho_f", "units": "kg/m^3", "meaning": "Fluid mass density (water ~ 1000 kg/m^3)"},
                {"symbol": "g_acc", "units": "m/s^2", "meaning": "Gravitational acceleration (9.81 m/s^2)"},
                {"symbol": "h_depth", "units": "m", "meaning": "Vertical depth beneath free surface"},
                {"symbol": "F_buoy", "units": "N", "meaning": "Upward buoyant lift force"},
                {"symbol": "V_disp", "units": "m^3", "meaning": "Submerged volume displacing fluid"},
            ],
            regime_limits="Exact for static incompressible liquids; gases like Earth's atmosphere thin exponentially with altitude because density drops as pressure drops.",
            derivation_steps=[
                "Balance a fluid column of area A and height h_depth: weight W = (rho_f * A * h_depth) * g_acc.",
                "Divide weight by area A -> gauge pressure P_fluid = W/A = rho_f * g_acc * h_depth.",
                "Integrate pressure difference top-to-bottom across submerged block of height dh -> F_buoy = rho_f * g_acc * V_disp.",
            ],
            universe_anchor="Explains why submarines need thick spherical titanium hulls at 4,000 m ocean depth (~40 MPa) and why hollow steel aircraft carriers float easily.",
            worked_example={
                "prompt": "Compute gauge seawater pressure P_fluid (in Pa) at submarine depth h_depth = 100 m (rho_f = 1025 kg/m^3, g = 9.81 m/s^2).",
                "solution_python": (
                    "P = 1025.0 * 9.81 * 100.0\n"
                    "print(f'ANSWER={P:.6e} UNIT=Pa')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel m against m^3 leaving N/m^2 = Pa", "latex": r"\color{#38bdf8}{P} = (1025\,\frac{\text{kg}}{\text{m}^{\color{#fb7185}{3\to 2}}})(9.81\,\frac{\text{m}}{\text{s}^2})(100\,\color{#fb7185}{\cancel{\text{m}}})"},
                    {"step": 2, "note": "Evaluate ~10 atmospheres gauge", "latex": r"\boxed{\color{#4ade80}{P \approx 1.0055 \times 10^6\ \text{Pa}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys06_buoyancy",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A waterproof instrument box displaces V_disp = 0.25 m^3 in freshwater (rho_f = 1000 kg/m^3, g = 9.81 m/s^2). Find buoyant lift F_buoy in Newtons.",
                    "hint": "Compute rho_f * g_acc * V_disp.",
                    "common_pitfall": "Using object mass instead of displaced fluid volume V_disp.",
                    "explanation": "0.25 m^3 of water weighs 250 kg * 9.81 m/s^2 = 2,452.5 N.",
                    "solution_python": (
                        "Fb = 1000.0 * 9.81 * 0.25\n"
                        "print(f'ANSWER={Fb:.6f} UNIT=N')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel m^3 cleanly leaving kg*m/s^2 = N", "latex": r"\color{#38bdf8}{F_{\text{buoy}}} = \left(1000\,\frac{\text{kg}}{\color{#fb7185}{\cancel{\text{m}^3}}}\right)(9.81\,\frac{\text{m}}{\text{s}^2})(0.25\,\color{#fb7185}{\cancel{\text{m}^3}})"},
                        {"step": 2, "note": "Boxed lift force", "latex": r"\boxed{\color{#4ade80}{F_{\text{buoy}} = 2452.5\ \text{N}}}"},
                    ],
                },
                {
                    "id": "prob_phys06_scuba",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At what freshwater depth h_depth (in meters) does gauge pressure reach P_fluid = 1.962e5 Pa (rho_f = 1000 kg/m^3, g = 9.81 m/s^2)?",
                    "hint": "Solve h_depth = P_fluid / (rho_f * g_acc).",
                    "common_pitfall": "Multiplying instead of dividing by 9,810.",
                    "explanation": "196,200 / 9,810 = 20.0 meters underwater (~2 bar gauge).",
                    "solution_python": (
                        "h = 1.962e5 / (1000.0 * 9.81)\n"
                        "print(f'ANSWER={h:.6f} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Divide by rho*g", "latex": r"\color{#38bdf8}{h} = \frac{1.962\times 10^5}{1000 \times 9.81}\,\text{m}"},
                        {"step": 2, "note": "Boxed depth", "latex": r"\boxed{\color{#4ade80}{h = 20.0\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_07_heat",
            part_num=0,
            slug="basic-physics-07-heat-ideal-gas",
            chapter_title="Basic Physics 7: Heat, Calorimetry & Ideal Gas Law",
            chapter_summary="Temperature as microscopic jiggling energy: specific heat warming and the P*V = n*R*T gas equation.",
            order_idx=7,
            pillar="frontier_c",
            lesson_id="les_phys_07_heat",
            title="Lesson 7 · Thermal Heat Energy & Ideal Gases",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "Q_heat", "rhs": "m_obj * c_spec * dT_temp", "vars": {"Q_heat": "J", "m_obj": "kg", "c_spec": "J/(kg*K)", "dT_temp": "K"}},
                {"lhs": "P_gas * V_gas", "rhs": "n_mol * R_gas * T_kel", "vars": {"P_gas": "Pa", "V_gas": "m^3", "n_mol": "mol", "R_gas": "J/(mol*K)", "T_kel": "K"}},
            ],
            intuition=(
                "Heat is invisible microscopic kinetic energy bouncing inside atoms. Raising water temperature takes huge energy (high specific heat 4,184 J/kg/K), "
                "while trapping gas molecules inside a tire raises pressure proportionally when absolute Kelvin temperature climbs."
            ),
            variables=[
                {"symbol": "Q_heat", "units": "J", "meaning": "Thermal heat energy absorbed or released"},
                {"symbol": "c_spec", "units": "J/(kg*K)", "meaning": "Material specific heat capacity"},
                {"symbol": "dT_temp", "units": "K", "meaning": "Temperature step in Kelvin (1 K step = 1 deg C step)"},
                {"symbol": "P_gas", "units": "Pa", "meaning": "Absolute gas pressure"},
                {"symbol": "V_gas", "units": "m^3", "meaning": "Container volume"},
                {"symbol": "n_mol", "units": "mol", "meaning": "Moles of gas molecules"},
                {"symbol": "R_gas", "units": "J/(mol*K)", "meaning": "Ideal gas constant (8.31446)"},
                {"symbol": "T_kel", "units": "K", "meaning": "Absolute Kelvin temperature (Celsius + 273.15)"},
            ],
            regime_limits="Ideal gas law holds at dilute pressures far from condensation/liquefaction; calorimetry Q = m*c*dT applies within one solid/liquid/gas phase (no melting/boiling).",
            derivation_steps=[
                "Define heat capacity per kg c_spec so temperature change dT_temp absorbs Q_heat = m_obj * c_spec * dT_temp.",
                "Sum momentum kicks of N bouncing gas particles hitting walls inside volume V_gas -> P_gas * V_gas = (2/3) * N * <K_atom>.",
                "Identify average translational atom energy <K_atom> = (3/2) * k_B * T_kel -> P_gas * V_gas = n_mol * R_gas * T_kel.",
            ],
            universe_anchor="Water's massive specific heat stabilizes Earth's ocean climate, while PV = nRT explains scuba tanks, weather balloons, and engine pistons.",
            worked_example={
                "prompt": "How much thermal energy Q_heat (in Joules) warms m_obj = 1.5 kg of water (c_spec = 4,184 J/(kg*K)) by dT_temp = 40 K?",
                "solution_python": (
                    "Q = 1.5 * 4184.0 * 40.0\n"
                    "print(f'ANSWER={Q:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel kg and K cleanly leaving Joules", "latex": r"\color{#38bdf8}{Q} = (1.5\,\color{#fb7185}{\cancel{\text{kg}}})\left(4184\,\frac{\text{J}}{\color{#fb7185}{\cancel{\text{kg}}}\cdot\color{#c084fc}{\cancel{\text{K}}}}\right)(40\,\color{#c084fc}{\cancel{\text{K}}})"},
                    {"step": 2, "note": "Evaluate product -> ~251 kJ", "latex": r"\boxed{\color{#4ade80}{Q = 2.5104 \times 10^5\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys07_ideal_gas",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compute absolute pressure P_gas (in Pa) of n_mol = 2.0 mol of gas inside V_gas = 0.050 m^3 at T_kel = 300 K (R_gas = 8.31446 J/(mol*K)).",
                    "hint": "Solve P_gas = n_mol * R_gas * T_kel / V_gas.",
                    "common_pitfall": "Plugging Celsius instead of Kelvin into PV = nRT!",
                    "explanation": "2 * 8.31446 * 300 / 0.05 = 99,773.5 Pa (~1 atmosphere!).",
                    "solution_python": (
                        "P = 2.0 * 8.31446 * 300.0 / 0.050\n"
                        "print(f'ANSWER={P:.6f} UNIT=Pa')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel mol and K leaving J/m^3 = Pa", "latex": r"\color{#38bdf8}{P} = \frac{(2.0\,\color{#fb7185}{\cancel{\text{mol}}})(8.31446\,\frac{\text{J}}{\color{#fb7185}{\cancel{\text{mol}}}\cdot\color{#c084fc}{\cancel{\text{K}}}})(300\,\color{#c084fc}{\cancel{\text{K}}})}{0.050\,\text{m}^3}"},
                        {"step": 2, "note": "Evaluate ~1 atm", "latex": r"\boxed{\color{#4ade80}{P \approx 99773.5\ \text{Pa}}}"},
                    ],
                },
                {
                    "id": "prob_phys07_alu",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A 2.0 kg aluminum pan (c_spec = 900 J/(kg*K)) cools by dT_temp = 50 K. How much heat Q_heat (in Joules) does it release?",
                    "hint": "Evaluate 2.0 * 900 * 50.",
                    "common_pitfall": "Confusing aluminum specific heat (900) with water (4184).",
                    "explanation": "2 * 900 * 50 = 90,000 J released.",
                    "solution_python": (
                        "Q = 2.0 * 900.0 * 50.0\n"
                        "print(f'ANSWER={Q:.6f} UNIT=J')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel kg and K", "latex": r"\color{#38bdf8}{Q} = (2\,\color{#fb7185}{\cancel{\text{kg}}})(900\,\frac{\text{J}}{\color{#fb7185}{\cancel{\text{kg}}}\cdot\color{#c084fc}{\cancel{\text{K}}}})(50\,\color{#c084fc}{\cancel{\text{K}}})"},
                        {"step": 2, "note": "Boxed heat energy", "latex": r"\boxed{\color{#4ade80}{Q = 9.0 \times 10^4\ \text{J}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_08_waves_optics",
            part_num=0,
            slug="basic-physics-08-waves-optics",
            chapter_title="Basic Physics 8: Sound, Waves & Ray Optics",
            chapter_summary="Traveling ripples of energy without carrying matter forward—relating frequency, wavelength, sound speed, and converging lenses.",
            order_idx=8,
            pillar="frontier_c",
            lesson_id="les_phys_08_waves_optics",
            title="Lesson 8 · Waves, Frequency & Thin-Lens Focusing",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "v_wave", "rhs": "f_freq * lam_wave", "vars": {"v_wave": "m/s", "f_freq": "Hz", "lam_wave": "m"}},
                {"lhs": "1 / f_lens", "rhs": "1 / d_obj + 1 / d_img", "vars": {"f_lens": "m", "d_obj": "m", "d_img": "m"}},
            ],
            intuition=(
                "Every wave—sound in air, ripples on water, radio light—travels speed v_wave by oscillating f_freq times per second across crests spaced by wavelength lam_wave. "
                "Higher pitch shrinks wavelength proportionally when wave speed stays fixed, while curved glass bends light rays cleanly to one focal distance f_lens."
            ),
            variables=[
                {"symbol": "v_wave", "units": "m/s", "meaning": "Wave propagation speed"},
                {"symbol": "f_freq", "units": "Hz", "meaning": "Oscillation frequency (cycles per second = s^-1)"},
                {"symbol": "lam_wave", "units": "m", "meaning": "Wavelength (crest-to-crest distance)"},
                {"symbol": "f_lens", "units": "m", "meaning": "Lens focal length"},
                {"symbol": "d_obj", "units": "m", "meaning": "Distance from light source object to lens"},
                {"symbol": "d_img", "units": "m", "meaning": "Distance from lens to crisp focused image"},
            ],
            regime_limits="Thin-lens paraxial equation holds when rays make small angles and lens thickness << f_lens; sub-wavelength slits show wave diffraction instead of sharp rays.",
            derivation_steps=[
                "In one cycle period T = 1/f_freq, the wave crest advances one full wavelength lam_wave -> v_wave = lam_wave / T = f_freq * lam_wave.",
                "By similar triangles of central + parallel light rays bent through focal length f_lens, height ratios sum to 1/d_obj + 1/d_img = 1/f_lens.",
            ],
            universe_anchor="Sound travels ~343 m/s in room air (giving middle-A 440 Hz a 78 cm wavelength), while human corneas and telescopes use 1/f = 1/d_o + 1/d_i.",
            worked_example={
                "prompt": "Compute the wavelength lam_wave (in meters) of concert A sound f_freq = 440 Hz traveling at v_wave = 343 m/s.",
                "solution_python": (
                    "lam = 343.0 / 440.0\n"
                    "print(f'ANSWER={lam:.6f} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Note Hz = s^-1 cancels seconds cleanly", "latex": r"\color{#38bdf8}{\lambda} = \frac{343\,\text{m}/\color{#fb7185}{\cancel{\text{s}}}}{440\,\color{#fb7185}{\cancel{\text{s}^{-1}}}}"},
                    {"step": 2, "note": "Evaluate ~78 cm sound wave", "latex": r"\boxed{\color{#4ade80}{\lambda \approx 0.77955\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys08_lens",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "An object stands d_obj = 0.30 m in front of a converging lens with focal length f_lens = 0.10 m. Compute the image distance d_img in meters.",
                    "hint": "Solve 1/d_img = 1/0.10 - 1/0.30 = 10 - 3.333...",
                    "common_pitfall": "Returning 1/d_img (6.67 m^-1) without taking the reciprocal!",
                    "explanation": "1/d_img = 20/3 m^-1 -> d_img = 3/20 = 0.15 m.",
                    "solution_python": (
                        "inv_di = (1.0 / 0.10) - (1.0 / 0.30)\n"
                        "d_i = 1.0 / inv_di\n"
                        "print(f'ANSWER={d_i:.6f} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Subtract object vergence from lens power", "latex": r"\frac{1}{d_i} = \frac{1}{0.10} - \frac{1}{0.30} = \frac{20}{3}\,\text{m}^{-1}"},
                        {"step": 2, "note": "Invert fraction cleanly", "latex": r"\boxed{\color{#4ade80}{d_i = 0.15\ \text{m}}}"},
                    ],
                },
                {
                    "id": "prob_phys08_wifi",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Wi-Fi radio waves oscillate at f_freq = 2.4e9 Hz moving at v_wave = 2.9979e8 m/s. Find wavelength lam_wave in meters.",
                    "hint": "Divide c / f.",
                    "common_pitfall": "Multiplying c * f instead of dividing c / f.",
                    "explanation": "2.4 GHz radio waves span ~12.49 cm crest to crest.",
                    "solution_python": (
                        "lam = 2.9979e8 / 2.4e9\n"
                        "print(f'ANSWER={lam:.6f} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel s^-1 against s", "latex": r"\color{#38bdf8}{\lambda} = \frac{2.9979\times 10^8\,\text{m/}\color{#fb7185}{\cancel{\text{s}}}}{2.4\times 10^9\,\color{#fb7185}{\cancel{\text{s}^{-1}}}}"},
                        {"step": 2, "note": "Boxed Wi-Fi wavelength", "latex": r"\boxed{\color{#4ade80}{\lambda \approx 0.12491\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_09_circuits",
            part_num=0,
            slug="basic-physics-09-circuits-ohms-law",
            chapter_title="Basic Physics 9: Voltage, Current, Ohm's Law & Power",
            chapter_summary="How electrical pressure (Volts) pushes charge flow (Amps) against circuit resistance (Ohms) to deliver power (Watts).",
            order_idx=9,
            pillar="frontier_c",
            lesson_id="les_phys_09_circuits",
            title="Lesson 9 · DC Circuits, Ohm's Law & Electrical Power",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "V_volt", "rhs": "I_curr * R_res", "vars": {"V_volt": "V", "I_curr": "A", "R_res": "ohm"}},
                {"lhs": "P_elec", "rhs": "I_curr * V_volt", "vars": {"P_elec": "W", "I_curr": "A", "V_volt": "V"}},
            ],
            intuition=(
                "Think of a circuit like water in pipes: Voltage is battery pressure, Current is flow rate in Coulombs/sec (Amperes), and Resistance narrows the pipe. "
                "Power delivered each second simply multiplies pressure drop by flow rate (P = I * V)."
            ),
            variables=[
                {"symbol": "V_volt", "units": "V", "meaning": "Electrical potential difference (Volts = J/C)"},
                {"symbol": "I_curr", "units": "A", "meaning": "Electric current flow rate (Amperes = C/s)"},
                {"symbol": "R_res", "units": "ohm", "meaning": "Electrical resistance (Ohms = V/A)"},
                {"symbol": "P_elec", "units": "W", "meaning": "Electrical power transferred or dissipated (Watts = J/s)"},
            ],
            regime_limits="Ohmic linearity V = I*R holds at steady temperature in metal conductors; semiconductor diodes and transistors follow nonlinear exponential I-V curves.",
            derivation_steps=[
                "Measure energy per unit charge V_volt = dW/dq and current I_curr = dq/dt.",
                "By the chain rule, power P_elec = dW/dt = (dW/dq)*(dq/dt) = V_volt * I_curr.",
                "Substitute Ohm's empirical ratio V_volt = I_curr * R_res -> Joule heating power P_elec = I_curr^2 * R_res = V_volt^2 / R_res.",
            ],
            universe_anchor="Explains everything from phone fast-chargers (USB-C PD 20V * 5A = 100W) and house circuit breakers to why high-voltage power lines transmit energy with less I^2*R wire heat.",
            worked_example={
                "prompt": "A V_volt = 12 V car battery drives current through a R_res = 24 ohm headlamp. Find current I_curr (in Amperes) and check its Watts.",
                "solution_python": (
                    "I = 12.0 / 24.0\n"
                    "print(f'ANSWER={I:.6f} UNIT=A')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Divide Voltage by Ohms (note V/ohm = A)", "latex": r"\color{#38bdf8}{I} = \frac{12\,\color{#fb7185}{\cancel{\text{V}}}}{24\,\color{#fb7185}{\cancel{\text{V}}}/\text{A}}"},
                    {"step": 2, "note": "Evaluate 0.5 A (dissipating 0.5 * 12 = 6 W)", "latex": r"\boxed{\color{#4ade80}{I = 0.50\ \text{A}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys09_toaster",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A toaster plugs into V_volt = 120 V and draws I_curr = 8.0 A. What electrical power P_elec (in Watts) does it consume?",
                    "hint": "Multiply I_curr * V_volt.",
                    "common_pitfall": "Dividing instead of multiplying voltage and current.",
                    "explanation": "8.0 A * 120 V = 960 Watts (Joules per second) turning into glowing coil heat.",
                    "solution_python": (
                        "P = 8.0 * 120.0\n"
                        "print(f'ANSWER={P:.6f} UNIT=W')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply current by voltage", "latex": r"\color{#38bdf8}{P} = (8.0\,\text{A})(120\,\text{V})"},
                        {"step": 2, "note": "Boxed Watts", "latex": r"\boxed{\color{#4ade80}{P = 960.0\ \text{W}}}"},
                    ],
                },
                {
                    "id": "prob_phys09_resistor_power",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A I_curr = 3.0 A current flows through a R_res = 10 ohm heating element. Compute dissipated power P_elec in Watts.",
                    "hint": "First find V = I*R = 30 V, or compute P = I^2 * R.",
                    "common_pitfall": "Using I * R = 30 instead of I^2 * R = 90.",
                    "explanation": "Power rises with the square of current: 3^2 * 10 = 90 W.",
                    "solution_python": (
                        "P = (3.0 ** 2) * 10.0\n"
                        "print(f'ANSWER={P:.6f} UNIT=W')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute V = I*R into P = I*V -> I^2 * R", "latex": r"\color{#38bdf8}{P} = (3.0\,\text{A})^2(10\,\Omega)"},
                        {"step": 2, "note": "Evaluate 9 * 10", "latex": r"\boxed{\color{#4ade80}{P = 90.0\ \text{W}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_phys_10_modern",
            part_num=0,
            slug="basic-physics-10-photons-relativity",
            chapter_title="Basic Physics 10: Light Quanta & Rest Mass-Energy",
            chapter_summary="Completing the foundation: why light carries quantized energy packets E = h*f and why mass itself locks vast E = m*c^2.",
            order_idx=10,
            pillar="frontier_a",
            lesson_id="les_phys_10_modern",
            title="Lesson 10 · Photons, Rest Energy & Gateway to Parts I–XI",
            level="intro",
            source_refs=["eq_mass_energy"],
            equations=[
                {"lhs": "E_phot", "rhs": "h_planck * f_freq", "vars": {"E_phot": "J", "h_planck": "J*s", "f_freq": "Hz"}},
                {"lhs": "E_rest", "rhs": "m_obj * c_light**2", "vars": {"E_rest": "J", "m_obj": "kg", "c_light": "m/s"}},
            ],
            intuition=(
                "Around 1905 physics discovered two shockwaves closing the classical bridge: light waves actually strike atoms in discrete energy packets proportional to frequency (E = h*f), "
                "and stationary matter locks astronomical energy m*c^2—explaining sunlight, nuclear power, and leading straight into Parts I–XI!"
            ),
            variables=[
                {"symbol": "E_phot", "units": "J", "meaning": "Single photon quantum energy"},
                {"symbol": "h_planck", "units": "J*s", "meaning": "Planck quantum constant (6.62607015e-34)"},
                {"symbol": "f_freq", "units": "Hz", "meaning": "Electromagnetic wave frequency"},
                {"symbol": "E_rest", "units": "J", "meaning": "Rest mass-energy equivalence"},
                {"symbol": "m_obj", "units": "kg", "meaning": "Object rest mass"},
                {"symbol": "c_light", "units": "m/s", "meaning": "Speed of light (2.99792458e8)"},
            ],
            regime_limits="Exact for free photons and stationary masses; moving particles carry total E = gamma * m * c^2 covered in Special Relativity (Part I).",
            derivation_steps=[
                "Einstein's photoelectric law sets single light-quantum packet E_phot = h_planck * f_freq to explain instant electron ejection above threshold frequency.",
                "Relativistic energy Taylor-expanded at small v/c gives m*c^2 + (1/2)*m*v^2, establishing rest mass energy E_rest = m_obj * c_light^2.",
            ],
            universe_anchor="Every solar panel relies on E = h*f photons knocking silicon electrons loose, while our Sun fuses 600 million tons of hydrogen every second converting tiny mass deficits into E = mc^2 sunlight.",
            worked_example={
                "prompt": "Compute the single-photon energy E_phot (in Joules) of green laser light oscillating at f_freq = 5.5e14 Hz (h_planck = 6.62607015e-34 J*s).",
                "solution_python": (
                    "E = 6.62607015e-34 * 5.5e14\n"
                    "print(f'ANSWER={E:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel seconds against Hz = s^-1 cleanly", "latex": r"\color{#38bdf8}{E_{\text{phot}}} = (6.62607\times 10^{-34}\,\text{J}\cdot\color{#fb7185}{\cancel{\text{s}}})(5.5\times 10^{14}\,\color{#fb7185}{\cancel{\text{s}^{-1}}})"},
                    {"step": 2, "note": "Evaluate ~2.27 eV visible photon", "latex": r"\boxed{\color{#4ade80}{E_{\text{phot}} \approx 3.6443 \times 10^{-19}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_phys10_xray",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute energy E_phot (in Joules) of a medical X-ray photon with f_freq = 3.0e18 Hz (h_planck = 6.62607015e-34 J*s).",
                    "hint": "Evaluate 6.62607015e-34 * 3.0e18.",
                    "common_pitfall": "Misadding exponents (-34 + 18 = -16).",
                    "explanation": "X-ray photons pack ~1.99e-15 J—roughly 5,500x more energy per hit than green light.",
                    "solution_python": (
                        "E = 6.62607015e-34 * 3.0e18\n"
                        "print(f'ANSWER={E:.6e} UNIT=J')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply Planck h by X-ray frequency", "latex": r"\color{#38bdf8}{E_{\text{phot}}} = (6.62607\times 10^{-34})(3.0\times 10^{18})\,\text{J}"},
                        {"step": 2, "note": "Boxed X-ray quantum", "latex": r"\boxed{\color{#4ade80}{E_{\text{phot}} \approx 1.9878 \times 10^{-15}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_phys10_gram_mc2",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "How many Joules E_rest are locked inside m_obj = 0.0010 kg (1 gram) of matter (c_light = 2.99792458e8 m/s)?",
                    "hint": "Square c first before multiplying by 0.001 kg.",
                    "common_pitfall": "Forgetting to square the speed of light!",
                    "explanation": "One single gram locks ~8.99e13 J—equivalent to burning thousands of tons of coal.",
                    "solution_python": (
                        "c = 2.99792458e8\n"
                        "E = 0.001 * (c ** 2)\n"
                        "print(f'ANSWER={E:.6e} UNIT=J')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Square speed of light c^2 ~ 8.98755e16 m^2/s^2", "latex": r"\color{#38bdf8}{E_{\text{rest}}} = (10^{-3}\,\text{kg})(8.98755\times 10^{16}\,\text{m}^2/\text{s}^2)"},
                        {"step": 2, "note": "Boxed mass energy", "latex": r"\boxed{\color{#4ade80}{E_{\text{rest}} \approx 8.9876 \times 10^{13}\ \text{J}}}"},
                    ],
                },
            ],
        ),
    ]


def mathbot_foundation_chapters() -> List[Dict[str, Any]]:
    """Verified chapters built directly from MathBot's live Lean 4 & SymPy theorem discoveries (`math_whiz.db`)."""
    return [
        _spec(
            chapter_id="ch_mw_yang_mills_sos",
            part_num=13,
            slug="mathbot-yang-mills-mass-gap-sos",
            chapter_title="MathBot 1: Yang-Mills Discrete Mass Gap & Cholesky SOS",
            chapter_summary="How MathBot formally certifies spectral mass gaps 2(x^2+y^2+z^2) <= Q(x,y,z) in Lean 4 via Cholesky Sum-of-Squares.",
            order_idx=1,
            pillar="math",
            lesson_id="les_mw_yang_mills_sos",
            title="MathBot Proof 1 · Yang-Mills Spectral Mass Gap & Sum-of-Squares",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "delta_gap", "rhs": "8*x_1**2 - 8*x_1*y_1 + 11*y_1**2 - 9*y_1*z_1 + 5*z_1**2", "vars": {"delta_gap": "1", "x_1": "1", "y_1": "1", "z_1": "1"}},
            ],
            intuition=(
                "Proving a quantum gauge lattice Hamiltonian cannot collapse smoothly to zero excitation requires showing every nonzero field state stays above a positive energy floor lambda >= 2. "
                "MathBot (`stage8_queue` #1922, tactic `cholesky_sos_nlinarith`) proved `(2)*(x^2 + y^2 + z^2) <= 10*x^2 - 8*x*y + 13*y^2 - 9*y*z + 7*z^2` everywhere in R^3 by subtracting 2*(x^2+y^2+z^2) and factoring the remainder cleanly into pure non-negative squares!"
            ),
            variables=[
                {"symbol": "delta_gap", "units": "1", "meaning": "Excess spectral quadratic gap margin Q(x,y,z) - 2*(x^2+y^2+z^2) >= 0"},
                {"symbol": "x_1", "units": "1", "meaning": "First dimensionless lattice field mode amplitude"},
                {"symbol": "y_1", "units": "1", "meaning": "Second dimensionless lattice field mode amplitude"},
                {"symbol": "z_1", "units": "1", "meaning": "Third dimensionless lattice field mode amplitude"},
            ],
            regime_limits="Certified universally across all (x, y, z) in R^3 via positive-definite Cholesky pivot factorization (`math_whiz.db:stage8:1922`, `1.5b` LLM proposer + Lean 4 zero-sorry verifier).",
            derivation_steps=[
                "Move Rayleigh floor to RHS: delta_gap = (10*x^2 - 8*x*y + 13*y^2 - 9*y*z + 7*z^2) - 2*(x^2 + y^2 + z^2) = 8*x^2 - 8*x*y + 11*y^2 - 9*y*z + 5*z^2.",
                "Complete first Cholesky square removing x*y cross term: 8*(x - y/2)^2 uses 8*x^2 - 8*x*y + 2*y^2, leaving positive diagonal residual 9*y^2 - 9*y*z + 5*z^2.",
                "Complete second square removing y*z cross term: 9*(y - z/2)^2 uses 9*y^2 - 9*y*z + (9/4)*z^2, leaving pure positive square (11/4)*z^2 >= 0!",
            ],
            universe_anchor="Directly matches MathBot's verified Lean 4 theorem `ym_rayleigh_mass_gap_5f2a6e_df2ff6` (`stage8_queue` #1922, tactic `cholesky_sos_nlinarith`), illustrating how SOS certificates turn continuum spectral stability into rock-solid algebra.",
            worked_example={
                "prompt": "Evaluate MathBot's certified Yang-Mills gap margin delta_gap = 8*x^2 - 8*x*y + 11*y^2 - 9*y*z + 5*z^2 at test field mode (x_1, y_1, z_1) = (1, 1, 1) and confirm >= 0.",
                "solution_python": (
                    "x, y, z = 1.0, 1.0, 1.0\n"
                    "dg = 8*(x**2) - 8*x*y + 11*(y**2) - 9*y*z + 5*(z**2)\n"
                    "print(f'ANSWER={dg:.6f} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Factor by Cholesky completion of squares", "latex": r"\color{#38bdf8}{\Delta_{\text{gap}}} = 8\!\left(x - \frac{y}{2}\right)^2 + 9\!\left(y - \frac{z}{2}\right)^2 + \frac{11}{4} z^2"},
                    {"step": 2, "note": "Cancel opposing signs at (1, 1, 1)", "latex": r"\color{#38bdf8}{\Delta_{\text{gap}}} = \color{#fb7185}{\cancel{8}} - \color{#fb7185}{\cancel{8}} + 11 - 9 + 5 = 2 + \frac{9}{4} + \frac{11}{4}"},
                    {"step": 3, "note": "Strict non-negative mass-gap margin verified", "latex": r"\boxed{\color{#4ade80}{\Delta_{\text{gap}} = 7.0 \ge 0}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_ym_eval212",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Evaluate MathBot's Yang-Mills excess quadratic form delta_gap = 8*x^2 - 8*x*y + 11*y^2 - 9*y*z + 5*z^2 at field amplitude (2, 1, 2) (UNIT=1).",
                    "hint": "You can plug directly OR use 8*(x - y/2)^2 + 9*(y - z/2)^2 + (11/4)*z^2.",
                    "common_pitfall": "Dropping negative sign on the -8*x*y and -9*y*z cross terms.",
                    "explanation": "Cholesky form evaluates 8*(1.5)^2 + 9*(0)^2 + 2.75*4 = 18 + 0 + 11 = 29.",
                    "solution_python": (
                        "x, y, z = 2.0, 1.0, 2.0\n"
                        "dg = 8*(x**2) - 8*x*y + 11*(y**2) - 9*y*z + 5*(z**2)\n"
                        "print(f'ANSWER={dg:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Notice second square (y - z/2) vanishes at (1, 2)!", "latex": r"\color{#38bdf8}{\Delta_{\text{gap}}} = 8\left(2 - \frac{1}{2}\right)^2 + \color{#fb7185}{\cancel{9\left(1 - \frac{2}{2}\right)^2}} + \frac{11}{4}(4)"},
                        {"step": 2, "note": "Sum 18 + 11", "latex": r"\boxed{\color{#4ade80}{\Delta_{\text{gap}} = 29.0}}"},
                    ],
                },
                {
                    "id": "prob_mw_ym_pivot3",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Using MathBot's Cholesky sum 8*(x - y/2)^2 + 9*(y - z/2)^2 + C_3 * z^2 = 8*x^2 - 8*x*y + 11*y^2 - 9*y*z + 5*z^2, what exact positive pivot coefficient C_3 multiplies z^2 (UNIT=1)?",
                    "hint": "Subtract (9/4) = 2.25 used by the second square from 5*z^2.",
                    "common_pitfall": "Forgetting the 9*(z/2)^2 = (9/4)*z^2 absorbed into the second square.",
                    "explanation": "5 - 9/4 = 11/4 = 2.75 > 0 proves strict positive-definiteness!",
                    "solution_python": (
                        "c3 = 5.0 - 9.0 / 4.0\n"
                        "print(f'ANSWER={c3:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Subtract (9/4)*z^2 consumed by 9*(y - z/2)^2", "latex": r"\color{#38bdf8}{C_3} = 5 - \frac{9}{4} = \frac{20 - 9}{4}"},
                        {"step": 2, "note": "Final positive diagonal Cholesky pivot", "latex": r"\boxed{\color{#4ade80}{C_3 = 2.75 \quad (11/4)}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_mw_riemann_trig_positivity",
            part_num=13,
            slug="mathbot-riemann-trig-positivity",
            chapter_title="MathBot 2: Riemann Zero-Free Trig Kernel & Positivity",
            chapter_summary="Trigonometric sum-of-squares positivity proved in Lean 4 powering non-vanishing proofs near the Riemann critical boundary.",
            order_idx=2,
            pillar="math",
            lesson_id="les_mw_riemann_trig_positivity",
            title="MathBot Proof 2 · Riemann Trig Positivity Kernels",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "K_mw", "rhs": "2 * (3 + 4 * cos(theta) + sin(theta))**2 + 7", "vars": {"K_mw": "1", "theta": "rad"}},
                {"lhs": "H_zeta", "rhs": "3 + 4 * cos(theta) + cos(2 * theta)", "vars": {"H_zeta": "1", "theta": "rad"}},
            ],
            intuition=(
                "Proving the Riemann zeta function has zero roots along Re(s) = 1—which directly proves the Prime Number Theorem—hinges on trigonometric polynomials that NEVER dip below zero regardless of angle theta. "
                "MathBot's `stage8_queue` #1898 formally certified `0 <= 2*(3 + 4*cos(theta) + sin(theta))^2 + 7` via Lean 4 `positivity`, mirroring Mertens-Hadamard's classic `3 + 4*cos(t) + cos(2t) = 2*(1 + cos(t))^2 >= 0`!"
            ),
            variables=[
                {"symbol": "K_mw", "units": "1", "meaning": "MathBot Stage 7 trig positivity kernel bound (>= 7)"},
                {"symbol": "H_zeta", "units": "1", "meaning": "Classic Hadamard-de la Vallee Poussin trig kernel"},
                {"symbol": "theta", "units": "rad", "meaning": "Phase angle t * log(p) across prime harmonics"},
            ],
            regime_limits="Holds identically across every real phase theta in (-infty, +infty) because square factors remain >= 0 everywhere.",
            derivation_steps=[
                "In Hadamard's classic identity, replace cos(2*theta) = 2*cos^2(theta) - 1 -> 3 + 4*cos(theta) + 2*cos^2(theta) - 1.",
                "Combine constants 3 - 1 = 2 -> factor out 2: 2*(1 + 2*cos(theta) + cos^2(theta)) = 2*(1 + cos(theta))^2 >= 0.",
                "In MathBot's generalized Stage 8 kernel, 2*(...)^2 >= 0 directly guarantees K_mw >= 7 everywhere by `positivity`.",
            ],
            universe_anchor="Directly certifies MathBot `stage8_bridge:1893` (`stage8_queue` #1898, `Stage 7 Frontier riemann_zero_free`), the exact harmonic positivity trick linking prime-number oscillations to analytic continuation.",
            worked_example={
                "prompt": "Evaluate MathBot's trig kernel K_mw = 2*(3 + 4*cos(theta) + sin(theta))^2 + 7 at theta = pi/2 radians.",
                "solution_python": (
                    "import math\n"
                    "th = math.pi / 2.0\n"
                    "k = 2.0 * ((3.0 + 4.0*math.cos(th) + math.sin(th)) ** 2) + 7.0\n"
                    "print(f'ANSWER={k:.6f} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel cos(pi/2) = 0 and plug sin(pi/2) = 1", "latex": r"\color{#38bdf8}{K_{\text{mw}}} = 2\,(3 + \color{#fb7185}{\cancel{4\cos(\pi/2)}} + 1)^2 + 7"},
                    {"step": 2, "note": "Evaluate 2*(16) + 7", "latex": r"\boxed{\color{#4ade80}{K_{\text{mw}} = 39.0}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_riemann_min",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find the strict global minimum possible value of K_mw = 2*(3 + 4*cos(theta) + sin(theta))^2 + 7 across all real angles theta (HINT: check maximum amplitude of 4*cos + sin via sqrt(4^2+1^2)=sqrt(17) ~ 4.123 >= 3!) (UNIT=1).",
                    "hint": "Since sqrt(4^2 + 1^2) = 4.123 > 3, (3 + 4*cos + sin) actually crosses 0 cleanly—making the minimum strictly 7!",
                    "common_pitfall": "Assuming 3 + 4*cos + sin cannot reach 0, whereas amplitude sqrt(17) > 3 guarantees a zero of the squared bracket.",
                    "explanation": "At angles where 4*cos(t) + sin(t) = -3, the squared term drops to 0 cleanly leaving minimum 7.0!",
                    "solution_python": (
                        "print('ANSWER=7.000000 UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Bound 4*cos + sin range [-sqrt(17), +sqrt(17)] covers -3 -> square hits 0", "latex": r"\min_{\theta}\,\color{#fb7185}{\cancel{2(3 + 4\cos\theta + \sin\theta)^2}} + 7 = 7"},
                        {"step": 2, "note": "Exact strictly positive floor", "latex": r"\boxed{\color{#4ade80}{K_{\min} = 7.0}}"},
                    ],
                },
                {
                    "id": "prob_mw_hadamard_pi3",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Evaluate Hadamard's classic zero-free trig kernel H_zeta = 3 + 4*cos(theta) + cos(2*theta) at theta = pi/3 (UNIT=1).",
                    "hint": "cos(pi/3) = 0.5 and H_zeta = 2*(1 + cos(theta))^2.",
                    "common_pitfall": "Evaluating cos(2*pi/3) as +0.5 instead of -0.5.",
                    "explanation": "2*(1 + 0.5)^2 = 2 * 2.25 = 4.5 (matching 3 + 2 - 0.5 = 4.5!).",
                    "solution_python": (
                        "import math\n"
                        "th = math.pi / 3.0\n"
                        "h = 3.0 + 4.0*math.cos(th) + math.cos(2.0*th)\n"
                        "print(f'ANSWER={h:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Use double-angle factorization 2*(1 + cos(pi/3))^2", "latex": r"\color{#38bdf8}{H_\zeta} = 2\left(1 + \frac{1}{2}\right)^2 = 2\left(\frac{9}{4}\right)"},
                        {"step": 2, "note": "Boxed value", "latex": r"\boxed{\color{#4ade80}{H_\zeta = 4.5}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_mw_cauchy_det_trace",
            part_num=13,
            slug="mathbot-cauchy-schwarz-det-trace",
            chapter_title="MathBot 3: Weighted Cauchy-Schwarz & Det-Trace Bounds",
            chapter_summary="Exact square-residual proofs behind MathBot's Lean 4 matrix determinant-trace and Cauchy-Schwarz inequalities.",
            order_idx=3,
            pillar="math",
            lesson_id="les_mw_cauchy_det_trace",
            title="MathBot Proof 3 · Weighted Cauchy-Schwarz & Symmetric Matrices",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "slack_cs", "rhs": "17 * (a_1**2 + b_1**2) - (a_1 + 4*b_1)**2", "vars": {"slack_cs": "1", "a_1": "1", "b_1": "1"}},
                {"lhs": "slack_dt", "rhs": "(a_1 + c_1)**2 - 4 * (a_1*c_1 - b_1**2)", "vars": {"slack_dt": "1", "a_1": "1", "b_1": "1", "c_1": "1"}},
            ],
            intuition=(
                "Every Cauchy-Schwarz inequality (`(u . v)^2 <= ||u||^2 ||v||^2`) and trace-determinant eigenvalue bound (`4 det(A) <= tr(A)^2`) looks mysterious until expanded: "
                "its difference is ALWAYS a single perfect square! MathBot (`stage8_queue` #1876 & #1890) proves these universally in Lean 4 using Cholesky residuals."
            ),
            variables=[
                {"symbol": "slack_cs", "units": "1", "meaning": "Weighted Cauchy-Schwarz slack (equals (4*a - b)^2 >= 0)"},
                {"symbol": "slack_dt", "units": "1", "meaning": "2x2 symmetric discriminant (tr^2 - 4*det = (a - c)^2 + 4*b^2 >= 0)"},
                {"symbol": "a_1", "units": "1", "meaning": "Real scalar / top-left matrix diagonal"},
                {"symbol": "b_1", "units": "1", "meaning": "Real scalar / off-diagonal symmetric matrix entry"},
                {"symbol": "c_1", "units": "1", "meaning": "Real bottom-right matrix diagonal"},
            ],
            regime_limits="Holds across all real entries (a, b, c) in R without positivity assumptions on individual terms.",
            derivation_steps=[
                "Expand MathBot #1876 slack: 17*(a^2 + b^2) - (a + 4b)^2 = 16*a^2 - 8*a*b + b^2 = (4*a - b)^2 >= 0.",
                "Expand MathBot #1890 det-trace slack: (a + c)^2 - 4*(a*c - b^2) = a^2 - 2*a*c + c^2 + 4*b^2 = (a - c)^2 + 4*b^2 >= 0.",
                "Observe equality holds iff (a, b) is parallel to (1, 4) for Cauchy-Schwarz, or matrix A = a*I is scalar isotropic (a=c, b=0).",
            ],
            universe_anchor="Proved directly in MathBot `stage8_queue` #1876 (`Weighted 2D Cauchy-Schwarz (1,4)`) and #1890 (`Symmetric 2x2 Det-Trace Inequality`) via `cholesky_sos_nlinarith`.",
            worked_example={
                "prompt": "Compute MathBot's Cauchy-Schwarz slack 17*(a^2 + b^2) - (a + 4*b)^2 at (a_1, b_1) = (3, 2) and verify exact match with (4*a - b)^2.",
                "solution_python": (
                    "a, b = 3.0, 2.0\n"
                    "sl = 17.0*(a**2 + b**2) - (a + 4.0*b)**2\n"
                    "print(f'ANSWER={sl:.6f} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Factor Lagrange difference cleanly into (4a - b)^2", "latex": r"\color{#38bdf8}{\text{slack}_{\text{CS}}} = (17a^2 + 17b^2) - (a^2 + 8ab + 16b^2) = (4a - b)^2"},
                    {"step": 2, "note": "Evaluate (4*3 - 2)^2 = 10^2", "latex": r"\boxed{\color{#4ade80}{\text{slack}_{\text{CS}} = 100.0}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_det_trace",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "For symmetric 2x2 matrix entries a_1 = 5, b_1 = 2, c_1 = 1, evaluate MathBot's discriminant slack (a + c)^2 - 4*(a*c - b^2) (UNIT=1).",
                    "hint": "Evaluate (a - c)^2 + 4*b^2 or compute 36 - 4*(5 - 4).",
                    "common_pitfall": "Flipping the sign on -4*(-b^2) = +4*b^2.",
                    "explanation": "(5 - 1)^2 + 4*(2)^2 = 16 + 16 = 32, showing real distinct eigenvalues!",
                    "solution_python": (
                        "a, b, c = 5.0, 2.0, 1.0\n"
                        "sl = (a + c)**2 - 4.0*(a*c - b**2)\n"
                        "print(f'ANSWER={sl:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel mixed product 2ac - 4ac = -2ac into (a - c)^2", "latex": r"\color{#38bdf8}{\text{slack}_{\text{DT}}} = (5 - 1)^2 + 4(2)^2"},
                        {"step": 2, "note": "Sum 16 + 16", "latex": r"\boxed{\color{#4ade80}{\text{slack}_{\text{DT}} = 32.0}}"},
                    ],
                },
                {
                    "id": "prob_mw_cs_equality",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "If a_1 = 2.0, what choice of b_1 achieves exact zero slack 17*(a_1^2 + b_1^2) - (a_1 + 4*b_1)^2 = 0 (UNIT=1)?",
                    "hint": "Set 4*a_1 - b_1 = 0!",
                    "common_pitfall": "Solving b = a/4 instead of b = 4*a.",
                    "explanation": "Parallel vectors scale proportionally to (1, 4), giving b = 4*2 = 8.0.",
                    "solution_python": (
                        "b = 4.0 * 2.0\n"
                        "print(f'ANSWER={b:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Force perfect square (4a - b)^2 = 0", "latex": r"4\,(2) - \color{#38bdf8}{b} = 0"},
                        {"step": 2, "note": "Boxed parallel ratio", "latex": r"\boxed{\color{#4ade80}{b_1 = 8.0}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_mw_euclidean_orthog",
            part_num=13,
            slug="mathbot-euclidean-orthogonality-lean4",
            chapter_title="MathBot 4: Lean 4 Inner-Product Orthogonality & Norms",
            chapter_summary="Generalized weighted Pythagorean theorem ||a x + b y||^2 = a^2 ||x||^2 + b^2 ||y||^2 formalized in Mathlib.",
            order_idx=4,
            pillar="math",
            lesson_id="les_mw_euclidean_orthog",
            title="MathBot Proof 4 · Orthogonal Vector Norms & Circumcenters",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "norm_sq_sum", "rhs": "w_a**2 * nx_len**2 + w_b**2 * ny_len**2", "vars": {"norm_sq_sum": "m^2", "w_a": "1", "nx_len": "m", "w_b": "1", "ny_len": "m"}},
            ],
            intuition=(
                "Whenever two vectors stand perpendicular (`x . y = 0`), all cross-terms between weighted combinations vanish cleanly—turning N-dimensional Hilbert geometry into simple Pythagoras. "
                "MathBot (`theorem_runs` #12169 `geom_bridge_dbf59b` & #12168 `geomlab_euclid_pyth`) proves this directly in Lean 4 Mathlib `EuclideanSpace`."
            ),
            variables=[
                {"symbol": "norm_sq_sum", "units": "m^2", "meaning": "Squared Euclidean norm ||w_a*x + w_b*y||^2"},
                {"symbol": "w_a", "units": "1", "meaning": "Dimensionless scalar multiplier along x"},
                {"symbol": "nx_len", "units": "m", "meaning": "Length ||x|| of first orthogonal vector"},
                {"symbol": "w_b", "units": "1", "meaning": "Dimensionless scalar multiplier along y"},
                {"symbol": "ny_len", "units": "m", "meaning": "Length ||y|| of second orthogonal vector"},
            ],
            regime_limits="Requires orthogonality <x, y> = 0; nonzero inner products add the polarization cross term +2*w_a*w_b*<x, y>.",
            derivation_steps=[
                "Expand inner product norm squared: <w_a*x + w_b*y, w_a*x + w_b*y> = w_a^2*||x||^2 + 2*w_a*w_b*<x, y> + w_b^2*||y||^2.",
                "Apply MathBot's orthogonality hypothesis h : x_0*y_0 + x_1*y_1 = 0 -> cross term cancels identically to zero.",
                "Confirm general right-triangle Euclidean geometry recovers a^2 + b^2 = c^2 at w_a = w_b = 1.",
            ],
            universe_anchor="Verified directly in MathBot `theorem_runs` #12169 (`geom_bridge_dbf59b`, tactic `coord2d_cauchy_schwarz`) and #12168 (`euclid_pythag_right`), linking finite-element function norms cleanly to Pythagoras.",
            worked_example={
                "prompt": "For orthogonal vectors of lengths nx_len = 3.0 m and ny_len = 2.0 m weighted by MathBot bridge coefficients w_a = 2, w_b = 4 (`||2x + 4y||^2 = 4||x||^2 + 16||y||^2`), compute norm_sq_sum in m^2.",
                "solution_python": (
                    "ns = (2.0**2)*(3.0**2) + (4.0**2)*(2.0**2)\n"
                    "print(f'ANSWER={ns:.6f} UNIT=m^2')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel orthogonal cross-product 2*w_a*w_b*<x, y> = 0", "latex": r"\color{#38bdf8}{\|2\vec{x} + 4\vec{y}\|^2} = 4\|\vec{x}\|^2 + \color{#fb7185}{\cancel{16\langle\vec{x},\vec{y}\rangle}} + 16\|\vec{y}\|^2"},
                    {"step": 2, "note": "Evaluate 4(9) + 16(4) = 36 + 64", "latex": r"\boxed{\color{#4ade80}{\|2\vec{x} + 4\vec{y}\|^2 = 100.0\ \text{m}^2}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_orthog_len",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find the vector length ||3*x + 4*y|| (in meters) when x and y are orthogonal unit vectors (nx_len = 1.0 m, ny_len = 1.0 m).",
                    "hint": "Compute ||3x + 4y||^2 = 9*1 + 16*1 = 25, then take square root.",
                    "common_pitfall": "Adding 3 + 4 = 7 or forgetting the square root (leaving 25 m^2).",
                    "explanation": "Famous 3-4-5 orthogonal triple gives length 5.0 meters!",
                    "solution_python": (
                        "import math\n"
                        "L = math.sqrt((3.0**2)*1.0 + (4.0**2)*1.0)\n"
                        "print(f'ANSWER={L:.6f} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Apply orthogonal norm theorem and take square root", "latex": r"\color{#38bdf8}{L} = \sqrt{3^2(1)^2 + 4^2(1)^2}\,\text{m}"},
                        {"step": 2, "note": "Evaluate sqrt(25)", "latex": r"\boxed{\color{#4ade80}{L = 5.0\ \text{m}}}"},
                    ],
                },
                {
                    "id": "prob_mw_bridge24",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "In MathBot theorem #12169, orthogonal lengths are nx_len = 5.0 m and ny_len = 5.0 m with w_a = 2, w_b = 4. Find squared norm norm_sq_sum in m^2.",
                    "hint": "Compute 4 * 25 + 16 * 25.",
                    "common_pitfall": "Writing 2*25 + 4*25 instead of squaring weights w_a^2 = 4 and w_b^2 = 16.",
                    "explanation": "(4 + 16) * 25 = 20 * 25 = 500 m^2.",
                    "solution_python": (
                        "ns = 4.0*25.0 + 16.0*25.0\n"
                        "print(f'ANSWER={ns:.6f} UNIT=m^2')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Square weights outside norms: 2^2=4 and 4^2=16", "latex": r"\color{#38bdf8}{\|2\vec{x}+4\vec{y}\|^2} = (4 + 16)\,(5\,\text{m})^2"},
                        {"step": 2, "note": "Evaluate 20 * 25", "latex": r"\boxed{\color{#4ade80}{\text{norm\_sq\_sum} = 500.0\ \text{m}^2}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_mw_nested_radicals",
            part_num=13,
            slug="mathbot-nested-radicals-odd-sum",
            chapter_title="MathBot 5: Nested Radicals & Odd-Sum Induction",
            chapter_summary="Symbolic nested-radical peeling from MathBot's brainstorm engine alongside Lean 4 odd-number telescoping sums.",
            order_idx=5,
            pillar="math",
            lesson_id="les_mw_nested_radicals",
            title="MathBot Proof 5 · Algebraic Peeling & Odd-Sum Induction",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "S_odd", "rhs": "n_terms**2", "vars": {"S_odd": "1", "n_terms": "1"}},
                {"lhs": "x_peel", "rhs": "(y_outer - u_inner) / 10", "vars": {"x_peel": "1", "y_outer": "1", "u_inner": "1"}},
            ],
            intuition=(
                "Nested equations like `sqrt(10x + sqrt(x + 8)) = sqrt(2*sqrt(5) + 120)` look intimidating until peeled layer by layer via monotonicity—exactly how MathBot's symbolic investigator solves 9,800+ stumpers cleanly! "
                "Paired with Lean 4 induction `1 + 3 + 5 + ... + (2n-1) = n^2`, discrete geometry and continuous roots converge cleanly."
            ),
            variables=[
                {"symbol": "S_odd", "units": "1", "meaning": "Sum of first n_terms positive odd integers"},
                {"symbol": "n_terms", "units": "1", "meaning": "Number of summed odd integers"},
                {"symbol": "x_peel", "units": "1", "meaning": "Recovered algebraic root from peeled radical"},
                {"symbol": "y_outer", "units": "1", "meaning": "Outer squared radical target (e.g. 120 + 2*sqrt(5))"},
                {"symbol": "u_inner", "units": "1", "meaning": "Matched nested inner square-root term"},
            ],
            regime_limits="Square-peeling step assumes positive real radicands so x -> sqrt(x) is strictly one-to-one without extraneous negative roots.",
            derivation_steps=[
                "Odd-sum induction (`frontier_conjectures` #1013): base n=0 gives 0 = 0^2; inductive step adds (2n+1) to n^2 -> n^2 + 2n + 1 = (n+1)^2!",
                "Nested radical (`discoveries` #9535): square both sides of sqrt(10x + sqrt(x + 8)) = sqrt(120 + 2*sqrt(5)).",
                "Match rational + irrational parts: 10x = 120 and sqrt(x + 8) = sqrt(20) = 2*sqrt(5) -> unique verified root x = 12.",
            ],
            universe_anchor="Grounds MathBot `discoveries` #9535 (`novelty=75.4`) and Lean 4 `induction_sum_odd` (`frontier_conjectures` #1013)—the same telescoping square trick Galileo used for 1:3:5:7 free-fall distances!",
            worked_example={
                "prompt": "Use MathBot's Lean 4 identity sum_{k=0}^{n-1} (2k+1) = n^2 to find the exact sum S_odd of the first n_terms = 25 positive odd numbers.",
                "solution_python": (
                    "n = 25\n"
                    "s = n ** 2\n"
                    "print(f'ANSWER={s:.6f} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Telescope inductive geometric L-gnomons into n x n square", "latex": r"\color{#38bdf8}{S_{\text{odd}}} = \sum_{k=0}^{24}(2k+1) = 25^2"},
                    {"step": 2, "note": "Evaluate 25^2 cleanly", "latex": r"\boxed{\color{#4ade80}{S_{\text{odd}} = 625}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_radical_9535",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Solve MathBot discovery #9535: sqrt(10*x + sqrt(x + 8)) = sqrt(120 + 2*sqrt(5)) for positive root x (UNIT=1).",
                    "hint": "Square both sides and test rational part 10*x = 120, checking sqrt(12 + 8) = sqrt(20) = 2*sqrt(5)!",
                    "common_pitfall": "Leaving 2 inside sqrt wrongly (2*sqrt(5) = sqrt(4*5) = sqrt(20), not sqrt(10)).",
                    "explanation": "At x = 12, 10*12 = 120 and sqrt(12+8) = sqrt(20) = 2*sqrt(5), exact match!",
                    "solution_python": (
                        "x = 12.0\n"
                        "print(f'ANSWER={x:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Square outer radicals cleanly on both sides", "latex": r"10\color{#38bdf8}{x} + \sqrt{\color{#38bdf8}{x}+8} = 120 + \sqrt{20}"},
                        {"step": 2, "note": "Verify x = 12 satisfies both terms simultaneously", "latex": r"\boxed{\color{#4ade80}{x = 12.0}}"},
                    ],
                },
                {
                    "id": "prob_mw_odd_slice",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Using MathBot's sum_{k=0}^{n-1}(2k+1) = n^2, compute the sum of odd integers strictly between 10 and 30 (i.e. 11 + 13 + ... + 29) (UNIT=1).",
                    "hint": "Subtract the first 5 odds (1..9, n=5 -> 25) from the first 15 odds (1..29, n=15 -> 225)!",
                    "common_pitfall": "Miscounting indices: (2k+1) hits 29 at k=14 (15 terms) and hits 9 at k=4 (5 terms).",
                    "explanation": "15^2 - 5^2 = 225 - 25 = 200.",
                    "solution_python": (
                        "ans = 15**2 - 5**2\n"
                        "print(f'ANSWER={ans:.6f} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel first 5 odd terms via difference of squares", "latex": r"\color{#38bdf8}{S} = 15^2 - 5^2 = (15 - 5)(15 + 5)"},
                        {"step": 2, "note": "Evaluate 10 * 20", "latex": r"\boxed{\color{#4ade80}{S = 200.0}}"},
                    ],
                },
            ],
        ),
    ]


def _universal_cross_domain_chapters() -> List[Dict[str, Any]]:
    """Return curated multi-domain chapters covering Astrophysics, EM, Quantum, Chemistry, Biology, and Math."""
    return [
        # --- Part VII (part_num=7): Classical Mechanics, Orbits & Oscillations ---
        _spec(
            chapter_id="ch_univ_escape_gravity",
            part_num=7,
            slug="newton-escape-velocity",
            chapter_title="Newtonian Gravitation & Escape Velocity",
            chapter_summary="Why kinetic energy must balance gravitational binding depth to leave a planet or star cleanly.",
            order_idx=1,
            pillar="frontier_a",
            lesson_id="les_univ_escape_velocity",
            title="Mechanics 1: Universal Gravitation & Escape Speed",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "v_esc", "rhs": "sqrt(2 * G * M / r)", "vars": {"v_esc": "m/s", "G": "m^3/(kg*s^2)", "M": "kg", "r": "m"}},
            ],
            intuition=(
                "Every massive body pulls downward across all of space with force 1/r^2, creating a gravitational energy well of depth G*M*m/r. "
                "Escape velocity is the exact minimum launch speed whose kinetic energy (1/2)*m*v^2 reaches zero only at infinite separation, independent of the rocket's mass."
            ),
            variables=[
                {"symbol": "v_esc", "units": "m/s", "meaning": "Minimum ballistic escape speed"},
                {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton's gravitational constant (6.67430e-11)"},
                {"symbol": "M", "units": "kg", "meaning": "Mass of central gravitating body"},
                {"symbol": "r", "units": "m", "meaning": "Launch distance from center of mass"},
            ],
            regime_limits="Assumes spherically symmetric mass outside r, zero atmospheric drag, and non-relativistic v_esc << c; when v_esc = c it matches the Schwarzschild radius.",
            derivation_steps=[
                "Write total mechanical energy E_tot = (1/2)*m*v^2 - G*M*m/r.",
                "Require the marginal escape boundary where v -> 0 as r -> infinity, so E_tot = 0.",
                "Cancel probe mass m cleanly from both terms and solve v_esc = sqrt(2*G*M/r).",
                "Check SI units: [(m^3/(kg*s^2))*kg/m]^(1/2) = [m^2/s^2]^(1/2) = m/s.",
            ],
            universe_anchor="Earth's surface escape speed is ~11.186 km/s, the Moon's is ~2.38 km/s (explaining why the Moon cannot hold light gases), and a white dwarf reaches >5,000 km/s.",
            worked_example={
                "prompt": "Compute Earth's surface escape speed v_esc (in m/s) for M_earth = 5.9722e24 kg and R_earth = 6.371e6 m.",
                "solution_python": (
                    "import math\n"
                    "G = 6.67430e-11\n"
                    "M = 5.9722e24\n"
                    "r = 6.371e6\n"
                    "v_esc = math.sqrt(2.0 * G * M / r)\n"
                    "print(f'ANSWER={v_esc:.6e} UNIT=m/s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Write escape formula; note projectile mass m already cancels", "latex": r"\color{#38bdf8}{v_{\text{esc}}} = \sqrt{\frac{2 \, G \, M}{r}}"},
                    {"step": 2, "note": "Substitute SI constants and cancel kg (coral) and m/m (violet)", "latex": r"\color{#38bdf8}{v_{\text{esc}}} = \sqrt{\frac{2(6.6743\times 10^{-11}\,\frac{\text{m}^3}{\color{#fb7185}{\cancel{\text{kg}}}\,\text{s}^2})(5.9722\times 10^{24}\,\color{#fb7185}{\cancel{\text{kg}}})}{6.371\times 10^6\,\color{#c084fc}{\bcancel{\text{m}}}}}"},
                    {"step": 3, "note": "Take square root of m^2/s^2 -> 11.186 km/s", "latex": r"\boxed{\color{#4ade80}{v_{\text{esc}} \approx 1.1186 \times 10^4\ \text{m/s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_moon_vesc",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute the Moon's surface escape speed (in m/s) for M = 7.342e22 kg and r = 1.7374e6 m (G = 6.67430e-11 m^3/(kg*s^2)).",
                    "hint": "Evaluate 2 * G * M / r first, then take math.sqrt().",
                    "common_pitfall": "Forgetting the factor of 2 (which gives circular orbit speed instead of escape speed).",
                    "explanation": "Orbital circular speed is v_esc / sqrt(2); factor sqrt(2) marks the unbound escape threshold (~2.375 km/s).",
                    "solution_python": (
                        "import math\n"
                        "v = math.sqrt(2.0 * 6.67430e-11 * 7.342e22 / 1.7374e6)\n"
                        "print(f'ANSWER={v:.6e} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Plug lunar M and r cleanly", "latex": r"\color{#38bdf8}{v_{\text{esc}}} = \sqrt{\frac{2(6.6743\times 10^{-11})(7.342\times 10^{22})}{1.7374\times 10^6}}"},
                        {"step": 2, "note": "Evaluate root", "latex": r"\boxed{\color{#4ade80}{v_{\text{esc}} \approx 2.3750 \times 10^3\ \text{m/s}}}"},
                    ],
                },
                {
                    "id": "prob_univ_dense_vesc",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A neutron star packs M = 2.8e30 kg inside r = 1.2e4 m. Find its Newtonian escape speed v_esc in m/s.",
                    "hint": "Expect a relativistic fraction of c (roughly 1.76e8 m/s).",
                    "common_pitfall": "Using km instead of m (1.2e4 m) in the denominator.",
                    "explanation": "Even at Newtonian level, neutron-star escape speed exceeds 0.58c, signaling full General Relativity is needed.",
                    "solution_python": (
                        "import math\n"
                        "v = math.sqrt(2.0 * 6.67430e-11 * 2.8e30 / 1.2e4)\n"
                        "print(f'ANSWER={v:.6e} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 2*G*M/r in m^2/s^2", "latex": r"\frac{2(6.6743\times 10^{-11})(2.8\times 10^{30})}{1.2\times 10^4} = 3.1147\times 10^{16}\ \text{m}^2/\text{s}^2"},
                        {"step": 2, "note": "Square root -> relativistic escape scale", "latex": r"\boxed{\color{#4ade80}{v_{\text{esc}} \approx 1.7648 \times 10^8\ \text{m/s}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_kepler_third",
            part_num=7,
            slug="kepler-third-law-orbits",
            chapter_title="Kepler's Third Law & Harmonic Orbit Timing",
            chapter_summary="How gravity links orbital period P to semimajor axis a^3 and lets astronomers weigh stars and planets.",
            order_idx=2,
            pillar="frontier_b",
            lesson_id="les_univ_kepler_third",
            title="Mechanics 2: Kepler's Third Law & Mass Weighing",
            level="undergrad",
            source_refs=["eq_kepler_exoplanet_third"],
            equations=[
                {"lhs": "P_orb", "rhs": "2 * pi * sqrt(a_semi**3 / (G * M_star))", "vars": {"P_orb": "s", "a_semi": "m", "G": "m^3/(kg*s^2)", "M_star": "kg"}},
            ],
            intuition=(
                "Farther planets move through a longer circumference 2*pi*a while experiencing weaker 1/a^2 gravity, causing orbital speed to drop as a^(-1/2). "
                "Combining distance divided by speed forces orbital period P to grow steeply as a^(3/2) and shrink as central mass M^(-1/2)."
            ),
            variables=[
                {"symbol": "P_orb", "units": "s", "meaning": "Complete orbital period"},
                {"symbol": "a_semi", "units": "m", "meaning": "Semimajor axis radius"},
                {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton's gravitational constant"},
                {"symbol": "M_star", "units": "kg", "meaning": "Central host mass (when m_p << M_star)"},
            ],
            regime_limits="Exact for isolated two-body Keplerian motion replacing M_star with total M_1 + M_2; breaks when external third bodies or relativistic perihelion precession grow large.",
            derivation_steps=[
                "Equate Newtonian gravitational acceleration G*M_star/a^2 with circular centripetal acceleration v^2/a.",
                "Substitute orbital speed v = 2*pi*a/P_orb cleanly.",
                "Rearrange P_orb^2 = 4*pi^2 * a^3 / (G*M_star) and take positive root P_orb = 2*pi*sqrt(a^3 / (G*M_star)).",
            ],
            universe_anchor="Astronomers weighed Sgr A* (~4.3 million solar masses) purely from star S2's 16-year orbit using Kepler's exact mass-period law.",
            worked_example={
                "prompt": "Compute Earth's orbital period P_orb (in seconds) at a_semi = 1.4959787e11 m around M_sun = 1.98847e30 kg.",
                "solution_python": (
                    "import math\n"
                    "G = 6.67430e-11\n"
                    "M = 1.98847e30\n"
                    "a = 1.4959787e11\n"
                    "P = 2.0 * math.pi * math.sqrt((a ** 3) / (G * M))\n"
                    "print(f'ANSWER={P:.6e} UNIT=s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Write Kepler harmonic law solved for P_orb", "latex": r"\color{#38bdf8}{P_{\text{orb}}} = 2\pi\sqrt{\frac{a^3}{G\,M}}"},
                    {"step": 2, "note": "Cancel m^3 and kg cleanly inside square root -> sqrt(s^2) = s", "latex": r"\color{#38bdf8}{P_{\text{orb}}} = 2\pi\sqrt{\frac{3.3479\times 10^{33}\,\color{#fb7185}{\cancel{\text{m}^3}}}{(6.6743\times 10^{-11}\,\frac{\color{#fb7185}{\cancel{\text{m}^3}}}{\color{#c084fc}{\cancel{\text{kg}}}\,\text{s}^2})(1.9885\times 10^{30}\,\color{#c084fc}{\cancel{\text{kg}}})}}"},
                    {"step": 3, "note": "Verify exact sidereal year (~3.1558e7 s = 365.26 days)", "latex": r"\boxed{\color{#4ade80}{P_{\text{orb}} \approx 3.1558 \times 10^7\ \text{s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_iss_orbit",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find the orbital period P_orb (in seconds) of a satellite at a_semi = 6.771e6 m (400 km altitude) around Earth (M = 5.9722e24 kg).",
                    "hint": "Remember a_semi is measured from Earth's center, already given as 6.771e6 m (~92 minutes).",
                    "common_pitfall": "Forgetting to cube a_semi before dividing by G*M.",
                    "explanation": "Low-Earth satellites circle the globe in ~5,545 seconds (~92.4 minutes).",
                    "solution_python": (
                        "import math\n"
                        "P = 2.0 * math.pi * math.sqrt((6.771e6 ** 3) / (6.67430e-11 * 5.9722e24))\n"
                        "print(f'ANSWER={P:.6e} UNIT=s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Compute a^3/(G*M)", "latex": r"\color{#38bdf8}{P_{\text{orb}}} = 2\pi\sqrt{\frac{(6.771\times 10^6)^3}{(6.6743\times 10^{-11})(5.9722\times 10^{24})}}"},
                        {"step": 2, "note": "Boxed ISS-scale period in seconds", "latex": r"\boxed{\color{#4ade80}{P_{\text{orb}} \approx 5.5450 \times 10^3\ \text{s}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_harmonic_osc",
            part_num=7,
            slug="simple-harmonic-oscillator",
            chapter_title="Simple Harmonic Motion & Resonant Period",
            chapter_summary="Why nearly every smooth energy minimum in physics vibrates cleanly as a sine wave with period 2*pi*sqrt(m/k).",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_univ_harmonic_osc",
            title="Mechanics 3: Harmonic Oscillator & Stiffness-Mass Scaling",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "T_osc", "rhs": "2 * pi * sqrt(m_mass / k_spring)", "vars": {"T_osc": "s", "m_mass": "kg", "k_spring": "n/m"}},
            ],
            intuition=(
                "Near any stable equilibrium, Taylor expansion begins with a parabola V(x) = (1/2)*k*x^2, producing linear restoring force F = -k*x. "
                "Heavier mass slows acceleration cleanly (increasing T proportional to sqrt(m)), while stiffer springs snap back faster (shrinking T as k^(-1/2)) — independent of amplitude!"
            ),
            variables=[
                {"symbol": "T_osc", "units": "s", "meaning": "Full oscillation period"},
                {"symbol": "m_mass", "units": "kg", "meaning": "Oscillating inertial mass"},
                {"symbol": "k_spring", "units": "n/m", "meaning": "Restoring stiffness constant"},
            ],
            regime_limits="Exact only for linear Hookean restoring force without damping or anharmonic cubic/quartic terms at large amplitude.",
            derivation_steps=[
                "Apply Newton's second law m * d^2x/dt^2 = -k*x.",
                "Test harmonic ansatz x(t) = A*cos(omega*t) to obtain omega^2 = k/m.",
                "Relate period T_osc = 2*pi/omega = 2*pi*sqrt(m/k) and confirm SI units [kg / (kg/s^2)]^(1/2) = s.",
            ],
            universe_anchor="Every quantized photon/phonon mode in quantum field theory and every diatomic molecular bond vibrates as a harmonic oscillator.",
            worked_example={
                "prompt": "Find oscillation period T_osc (in seconds) of m = 0.50 kg on a spring of stiffness k = 200 N/m.",
                "solution_python": (
                    "import math\n"
                    "T = 2.0 * math.pi * math.sqrt(0.50 / 200.0)\n"
                    "print(f'ANSWER={T:.6e} UNIT=s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Note N/m = kg/s^2 so kg cancels cleanly", "latex": r"\color{#38bdf8}{T_{\text{osc}}} = 2\pi\sqrt{\frac{0.50\,\color{#fb7185}{\cancel{\text{kg}}}}{200\,\color{#fb7185}{\cancel{\text{kg}}}/\text{s}^2}} = 2\pi\sqrt{2.5\times 10^{-3}\,\text{s}^2}"},
                    {"step": 2, "note": "Evaluate pi/10 s cleanly", "latex": r"\boxed{\color{#4ade80}{T_{\text{osc}} \approx 3.1416 \times 10^{-1}\ \text{s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_sho_heavy",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If m = 2.0 kg hangs on a k = 50 N/m spring, compute period T_osc in seconds.",
                    "hint": "Ratio m/k = 0.04; sqrt(0.04) = 0.2.",
                    "common_pitfall": "Computing k/m instead of m/k inside the square root (confusing frequency with period).",
                    "explanation": "2*pi * 0.2 = 0.4*pi = 1.2566 s.",
                    "solution_python": (
                        "import math\n"
                        "T = 2.0 * math.pi * math.sqrt(2.0 / 50.0)\n"
                        "print(f'ANSWER={T:.6e} UNIT=s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute m=2, k=50 -> ratio 0.04 s^2", "latex": r"\color{#38bdf8}{T_{\text{osc}}} = 2\pi(0.2\ \text{s})"},
                        {"step": 2, "note": "Exact product", "latex": r"\boxed{\color{#4ade80}{T_{\text{osc}} \approx 1.2566\ \text{s}}}"},
                    ],
                },
            ],
        ),
        # --- Part I (part_num=1): Relativity & Gravity Expansions ---
        _spec(
            chapter_id="ch_univ_lorentz_relativity",
            part_num=1,
            slug="lorentz-factor-relativity",
            chapter_title="Special Relativity: Lorentz Factor & Mass-Energy",
            chapter_summary="Why fast clocks run slow, lengths contract, and mass itself carries energy E = m*c^2.",
            order_idx=3,
            pillar="frontier_a",
            lesson_id="les_univ_lorentz_relativity",
            title="Relativity 1: Lorentz Time Dilation & Rest-Mass Energy",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "gamma_L", "rhs": "1 / sqrt(1 - (v_rel / c)**2)", "vars": {"gamma_L": "1", "v_rel": "m/s", "c": "m/s"}},
                {"lhs": "E_rel", "rhs": "gamma_L * m_0 * c**2", "vars": {"E_rel": "j", "gamma_L": "1", "m_0": "kg", "c": "m/s"}},
            ],
            intuition=(
                "Light's speed c stays strictly identical for every observer regardless of how fast they move. "
                "To keep light speed constant while preserving causality, space and time mix linearly through the Lorentz factor gamma_L, slowing moving clocks and raising kinetic energy steeply toward infinity as v approaches c."
            ),
            variables=[
                {"symbol": "gamma_L", "units": "1", "meaning": "Dimensionless Lorentz time-dilation factor (>= 1)"},
                {"symbol": "v_rel", "units": "m/s", "meaning": "Relative speed between inertial frames"},
                {"symbol": "c", "units": "m/s", "meaning": "Invariant speed of light (2.99792458e8)"},
                {"symbol": "E_rel", "units": "j", "meaning": "Total relativistic particle energy"},
                {"symbol": "m_0", "units": "kg", "meaning": "Invariant particle rest mass"},
            ],
            regime_limits="Requires inertial frames with |v_rel| < c in flat Minkowski spacetime; Taylor-expanding E_rel at v << c yields m_0*c^2 + (1/2)*m_0*v^2 cleanly.",
            derivation_steps=[
                "Compare a vertical light clock bounce time dt_0 = 2*L/c in rest frame against diagonal path c*dt = 2*sqrt(L^2 + (v*dt/2)^2) in moving frame.",
                "Square both sides to solve dt = dt_0 / sqrt(1 - v^2/c^2) = gamma_L * dt_0.",
                "Apply four-momentum conservation p_mu p^mu = -(m_0*c)^2 to yield E_rel = gamma_L * m_0 * c^2.",
            ],
            universe_anchor="Cosmic-ray muons created 15 km up in the atmosphere decay in 2.2 microseconds at rest (enough for only 660 m), yet reach Earth's surface cleanly thanks to gamma_L > 20 time dilation; GPS satellites correct relativistic shifts daily.",
            worked_example={
                "prompt": "Compute Lorentz factor gamma_L for a proton moving at v_rel = 0.8*c (dimensionless).",
                "solution_python": (
                    "import math\n"
                    "g = 1.0 / math.sqrt(1.0 - 0.8**2)\n"
                    "print(f'ANSWER={g:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Note (m/s)/(m/s) cancels leaving dimensionless beta = 0.8", "latex": r"\color{#38bdf8}{\gamma_L} = \frac{1}{\sqrt{1 - (0.8)^2}} = \frac{1}{\sqrt{1 - 0.64}}"},
                    {"step": 2, "note": "Recognize 3-4-5 right triangle -> 1 / 0.6 = 5/3", "latex": r"\boxed{\color{#4ade80}{\gamma_L \approx 1.6667}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_rel_99c",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At v_rel = 0.99*c, compute the dimensionless Lorentz factor gamma_L.",
                    "hint": "1 - 0.99^2 = 0.0199; take 1 / sqrt(0.0199).",
                    "common_pitfall": "Forgetting to square 0.99 inside the square root.",
                    "explanation": "Clocks moving at 99% of light speed tick ~7.09 times slower than stationary clocks.",
                    "solution_python": (
                        "import math\n"
                        "g = 1.0 / math.sqrt(1.0 - 0.99**2)\n"
                        "print(f'ANSWER={g:.6e} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 1 - 0.9801 = 0.0199", "latex": r"\color{#38bdf8}{\gamma_L} = \frac{1}{\sqrt{0.0199}}"},
                        {"step": 2, "note": "Exact reciprocal root", "latex": r"\boxed{\color{#4ade80}{\gamma_L \approx 7.0888}}"},
                    ],
                },
                {
                    "id": "prob_univ_emc2_1kg",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compute the pure rest-mass energy E_rel (in Joules, gamma_L = 1) of m_0 = 1.0e-3 kg (1 gram of matter) with c = 2.99792458e8 m/s.",
                    "hint": "Use E = m_0 * c^2 in SI Joules.",
                    "common_pitfall": "Using grams (1.0) instead of kg (1e-3) when computing SI Joules.",
                    "explanation": "One single gram of matter holds ~8.99e13 Joules — roughly comparable to a strategic nuclear yield.",
                    "solution_python": (
                        "E = 1.0e-3 * (2.99792458e8 ** 2)\n"
                        "print(f'ANSWER={E:.6e} UNIT=J')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Plug 1e-3 kg and c^2", "latex": r"\color{#38bdf8}{E_0} = (10^{-3}\,\text{kg})(2.9979\times 10^8\,\text{m/s})^2"},
                        {"step": 2, "note": "Compute boxed Joules", "latex": r"\boxed{\color{#4ade80}{E_0 \approx 8.9876 \times 10^{13}\ \text{J}}}"},
                    ],
                },
            ],
        ),
        # --- Part VIII (part_num=8): Electromagnetism, Fields & Maxwell ---
        _spec(
            chapter_id="ch_univ_coulomb_em",
            part_num=8,
            slug="coulomb-electrostatic-force",
            chapter_title="Coulomb's Law & Electrostatic Fields",
            chapter_summary="Why electrical repulsion dwarfs gravity by 10^36 inside atoms while canceling smoothly across neutral matter.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_univ_coulomb_em",
            title="EM 1: Coulomb Electrostatic Force & Inverse-Square Field",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "F_elec", "rhs": "k_e * q_1 * q_2 / r_sep**2", "vars": {"F_elec": "N", "k_e": "N*m^2/C^2", "q_1": "C", "q_2": "C", "r_sep": "m"}},
            ],
            intuition=(
                "Electric charge sources radial field lines spreading uniformly across spherical shells of area 4*pi*r^2, producing the inverse-square law k_e*q_1*q_2/r^2. "
                "Unlike gravity (always attractive), opposite charges pull together so matter self-neutralizes on large scales while governing all atomic bonds at nanometers."
            ),
            variables=[
                {"symbol": "F_elec", "units": "N", "meaning": "Electrostatic force magnitude"},
                {"symbol": "k_e", "units": "N*m^2/C^2", "meaning": "Coulomb constant 1/(4*pi*eps_0) = 8.98755e9"},
                {"symbol": "q_1", "units": "C", "meaning": "Charge #1 in Coulombs"},
                {"symbol": "q_2", "units": "C", "meaning": "Charge #2 in Coulombs"},
                {"symbol": "r_sep", "units": "m", "meaning": "Separation distance between charges"},
            ],
            regime_limits="Exact in electrostatics (stationary point charges in vacuum); moving charges add Lorentz magnetic terms and relativistic Lienard-Wiechert retarded fields.",
            derivation_steps=[
                "Integrate Gauss's Law div(E) = rho/eps_0 over a sphere of radius r centered on point charge q_1: 4*pi*r^2 * E = q_1/eps_0.",
                "Obtain radial electric field E = (1/(4*pi*eps_0))*q_1/r^2 = k_e*q_1/r^2.",
                "Multiply by test charge q_2 -> F_elec = k_e*q_1*q_2/r^2 with [N*m^2/C^2]*[C^2]/[m^2] = [N].",
            ],
            universe_anchor="Two elementary charges inside a hydrogen atom experience electric attraction ~2.3e39 times stronger than their mutual Newtonian gravity.",
            worked_example={
                "prompt": "Compute electrostatic force F_elec (in N) between two protons (q = 1.60217663e-19 C) separated by r = 1.0e-10 m (1 Angstrom atomic scale).",
                "solution_python": (
                    "k_e = 8.9875517923e9\n"
                    "q = 1.602176634e-19\n"
                    "r = 1.0e-10\n"
                    "F = k_e * q * q / (r ** 2)\n"
                    "print(f'ANSWER={F:.6e} UNIT=N')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Write Coulomb law and track C^2 & m^2 cancellations", "latex": r"\color{#38bdf8}{F_e} = \frac{(8.9876\times 10^9\,\frac{\text{N}\cdot\color{#fb7185}{\cancel{\text{m}^2}}}{\color{#c084fc}{\cancel{\text{C}^2}}})(1.6022\times 10^{-19}\,\color{#c084fc}{\cancel{\text{C}}})^2}{(10^{-10}\,\text{m})^2}"},
                    {"step": 2, "note": "Compute nano-Newton atomic force", "latex": r"\boxed{\color{#4ade80}{F_e \approx 2.3071 \times 10^{-8}\ \text{N}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_coulomb_bohr",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute F_elec (in N) at the Bohr radius r_sep = 5.29177e-11 m between electron and proton magnitudes (q = 1.602176634e-19 C, k_e = 8.98755179e9 N*m^2/C^2).",
                    "hint": "Notice r shrunk roughly 2x compared to 1 Angstrom, so force jumps nearly 4x!",
                    "common_pitfall": "Forgetting to square r_sep in the denominator.",
                    "explanation": "At Bohr radius a_0, electrostatic pull is ~8.2387e-8 N, holding hydrogen bound.",
                    "solution_python": (
                        "F = 8.98755179e9 * (1.602176634e-19 ** 2) / (5.29177e-11 ** 2)\n"
                        "print(f'ANSWER={F:.6e} UNIT=N')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Plug a_0 = 5.29177e-11 m", "latex": r"\color{#38bdf8}{F_e} = \frac{2.3071\times 10^{-28}}{(5.29177\times 10^{-11})^2}"},
                        {"step": 2, "note": "Boxed atomic Newton force", "latex": r"\boxed{\color{#4ade80}{F_e \approx 8.2387 \times 10^{-8}\ \text{N}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_lorentz_magnetism",
            part_num=8,
            slug="lorentz-cyclotron-radius",
            chapter_title="Magnetic Lorentz Force & Cyclotron Orbits",
            chapter_summary="Why magnetic fields bend charged particles into tight spirals across LHC rings, auroras, and galaxies.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_univ_lorentz_magnetism",
            title="EM 2: Lorentz Deflection & Cyclotron Larmor Radius",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "r_cyc", "rhs": "m_part * v_perp / (q_chg * B_mag)", "vars": {"r_cyc": "m", "m_part": "kg", "v_perp": "m/s", "q_chg": "C", "B_mag": "T"}},
            ],
            intuition=(
                "Magnetic force q*(v x B) acts strictly perpendicular to velocity, so it does zero mechanical work—changing direction without changing speed. "
                "Curving speed v inside field B traps plasma ions and LHC protons on circular tracks of radius m*v/(q*B)."
            ),
            variables=[
                {"symbol": "r_cyc", "units": "m", "meaning": "Cyclotron / gyroradius of circular bend"},
                {"symbol": "m_part", "units": "kg", "meaning": "Particle mass"},
                {"symbol": "v_perp", "units": "m/s", "meaning": "Speed perpendicular to magnetic field B"},
                {"symbol": "q_chg", "units": "C", "meaning": "Electric charge magnitude"},
                {"symbol": "B_mag", "units": "T", "meaning": "Magnetic flux density in Tesla (kg/(C*s))"},
            ],
            regime_limits="Non-relativistic expression; replace m_part with relativistic gamma_L*m_0 at synchrotron/LHC energies and account for synchrotron radiation losses.",
            derivation_steps=[
                "Equate transverse magnetic force q*v_perp*B to centripetal force m*v_perp^2 / r_cyc.",
                "Cancel one power of v_perp cleanly and isolate r_cyc = m_part*v_perp / (q_chg*B_mag).",
                "Check SI dims: [kg*(m/s)] / [C * kg/(C*s)] = m.",
            ],
            universe_anchor="Steers solar-wind plasma into Earth's polar auroras, focuses beams around CERN's 27 km LHC dipole ring, and sets magnetic confinement scales inside tokamak fusion reactors.",
            worked_example={
                "prompt": "Find the cyclotron radius r_cyc (in meters) of a proton (m = 1.6726219e-27 kg, q = 1.6021766e-19 C) moving at v_perp = 1.0e6 m/s in a B = 2.0 T MRI-strength magnetic field.",
                "solution_python": (
                    "m = 1.67262192e-27\n"
                    "q = 1.602176634e-19\n"
                    "r = m * 1.0e6 / (q * 2.0)\n"
                    "print(f'ANSWER={r:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Write gyroradius law; expand 1 T = 1 kg/(C*s)", "latex": r"\color{#38bdf8}{r_{\text{cyc}}} = \frac{(1.6726\times 10^{-27}\,\color{#fb7185}{\cancel{\text{kg}}})(10^6\,\text{m}/\color{#c084fc}{\cancel{\text{s}}})}{(1.6022\times 10^{-19}\,\color{#fbbf24}{\cancel{\text{C}}})(2.0\,\frac{\color{#fb7185}{\cancel{\text{kg}}}}{\color{#fbbf24}{\cancel{\text{C}}}\cdot\color{#c084fc}{\cancel{\text{s}}}})}"},
                    {"step": 2, "note": "Evaluate cleanly in meters (~5.22 mm)", "latex": r"\boxed{\color{#4ade80}{r_{\text{cyc}} \approx 5.2198 \times 10^{-3}\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_electron_earth_b",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "An electron (m = 9.1093837e-31 kg, q = 1.6021766e-19 C) enters Earth's B = 5.0e-5 T field at v_perp = 1.0e6 m/s. Find r_cyc in meters.",
                    "hint": "Electrons are ~1836x lighter than protons, giving tight spirals.",
                    "common_pitfall": "Using proton mass instead of electron mass 9.109e-31 kg.",
                    "explanation": "Fast electrons spiral tightly around Earth's field lines (~11.4 cm radius).",
                    "solution_python": (
                        "r = 9.1093837e-31 * 1.0e6 / (1.602176634e-19 * 5.0e-5)\n"
                        "print(f'ANSWER={r:.6e} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute electron parameters", "latex": r"\color{#38bdf8}{r_{\text{cyc}}} = \frac{(9.1094\times 10^{-31})(10^6)}{(1.6022\times 10^{-19})(5.0\times 10^{-5})}"},
                        {"step": 2, "note": "Boxed gyroradius (~0.114 m)", "latex": r"\boxed{\color{#4ade80}{r_{\text{cyc}} \approx 1.1371 \times 10^{-1}\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_maxwell_light",
            part_num=8,
            slug="maxwell-speed-of-light",
            chapter_title="Maxwell's Synthesis: Speed of Light & Photon Quanta",
            chapter_summary="How electric permittivity eps_0 and magnetic permeability mu_0 fix c = 1/sqrt(mu_0*eps_0), unifying electricity, magnetism, and light.",
            order_idx=3,
            pillar="frontier_a",
            lesson_id="les_univ_maxwell_light",
            title="EM 3: Maxwell Wave Speed c & Photon Energy Quantization",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "c_em", "rhs": "1 / sqrt(mu_0 * eps_0)", "vars": {"c_em": "m/s", "mu_0": "N/A^2", "eps_0": "F/m"}},
                {"lhs": "E_phot", "rhs": "h_p * c_em / lam_w", "vars": {"E_phot": "J", "h_p": "J*s", "c_em": "m/s", "lam_w": "m"}},
            ],
            intuition=(
                "Changing magnetic fields curl electric fields into existence, and changing electric fields curl magnetic fields right back. "
                "Maxwell proved those coupled ripples race through empty vacuum at exact speed 1/sqrt(mu_0*eps_0) = c — light itself — arriving quantized in packets E = h*c/lambda."
            ),
            variables=[
                {"symbol": "c_em", "units": "m/s", "meaning": "Electromagnetic wave propagation speed"},
                {"symbol": "mu_0", "units": "N/A^2", "meaning": "Vacuum magnetic permeability (~1.256637e-6)"},
                {"symbol": "eps_0", "units": "F/m", "meaning": "Vacuum electric permittivity (~8.8541878e-12)"},
                {"symbol": "E_phot", "units": "J", "meaning": "Single photon quantum energy"},
                {"symbol": "h_p", "units": "J*s", "meaning": "Planck constant (6.62607015e-34)"},
                {"symbol": "lam_w", "units": "m", "meaning": "Electromagnetic wavelength"},
            ],
            regime_limits="Exact in linear vacuum; inside optical glass/plasma replace speed by c/n(omega) with dispersive index of refraction n.",
            derivation_steps=[
                "Take curl of Faraday's law curl(E) = -dB/dt and substitute Ampere-Maxwell curl(B) = mu_0*eps_0 * dE/dt in charge-free vacuum.",
                "Use curl(curl E) = -nabla^2 E to uncover the wave equation d^2E/dt^2 = (1/(mu_0*eps_0)) * nabla^2 E.",
                "Identify wave speed c = 1/sqrt(mu_0*eps_0) ~ 2.99792e8 m/s, and pair with Planck relation E = h*nu = h*c/lambda.",
            ],
            universe_anchor="Every astronomical spectrum from 21-cm neutral hydrogen radio waves to TeV gamma-ray bursts obeys E_phot = h*c/lambda across billions of light-years.",
            worked_example={
                "prompt": "Verify Maxwell's speed of light c_em (in m/s) from vacuum constants mu_0 = 1.256637062e-6 N/A^2 and eps_0 = 8.854187813e-12 F/m.",
                "solution_python": (
                    "import math\n"
                    "c = 1.0 / math.sqrt(1.256637062e-6 * 8.854187813e-12)\n"
                    "print(f'ANSWER={c:.6e} UNIT=m/s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Multiply mu_0 * eps_0 -> exact [s^2/m^2]", "latex": r"\mu_0 \varepsilon_0 \approx (1.2566\times 10^{-6})(8.8542\times 10^{-12}) = 1.11265\times 10^{-17}\ \frac{\text{s}^2}{\text{m}^2}"},
                    {"step": 2, "note": "Take reciprocal square root -> speed of light", "latex": r"\boxed{\color{#4ade80}{c_{\text{em}} \approx 2.9979 \times 10^8\ \text{m/s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_green_photon",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find the energy E_phot (in Joules) of a single green photon of wavelength lam_w = 5.0e-7 m (500 nm) using h_p = 6.62607015e-34 J*s and c_em = 2.99792458e8 m/s.",
                    "hint": "Cancel meters cleanly in (h * c) / lambda leaving Joules.",
                    "common_pitfall": "Leaving wavelength in nanometers (500) instead of converting to meters (5e-7).",
                    "explanation": "One green photon carries ~3.97e-19 Joules (~2.48 eV, right in the molecular excitation band of chlorophyll & vision).",
                    "solution_python": (
                        "E = 6.62607015e-34 * 2.99792458e8 / 5.0e-7\n"
                        "print(f'ANSWER={E:.6e} UNIT=J')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute h*c/lambda with unit cancellations", "latex": r"\color{#38bdf8}{E_{\text{phot}}} = \frac{(6.6261\times 10^{-34}\,\text{J}\cdot\color{#fb7185}{\cancel{\text{s}}})(2.9979\times 10^8\,\color{#c084fc}{\cancel{\text{m}}}/\color{#fb7185}{\cancel{\text{s}}})}{5.0\times 10^{-7}\,\color{#c084fc}{\cancel{\text{m}}}}"},
                        {"step": 2, "note": "Boxed photon energy in Joules", "latex": r"\boxed{\color{#4ade80}{E_{\text{phot}} \approx 3.9729 \times 10^{-19}\ \text{J}}}"},
                    ],
                },
            ],
        ),
        # --- Part IX (part_num=9): Quantum Mechanics, Atoms & Nuclear Physics ---
        _spec(
            chapter_id="ch_univ_debroglie_well",
            part_num=9,
            slug="debroglie-quantum-confinement",
            chapter_title="Matter Waves & Quantum Box Zero-Point Energy",
            chapter_summary="Why particles behave as standing probability waves and why squeezing an electron raises its minimum energy steeply as 1/L^2.",
            order_idx=1,
            pillar="frontier_a",
            lesson_id="les_univ_debroglie_well",
            title="Quantum 1: de Broglie Wavelength & Confinement Zero-Point Energy",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "lam_dB", "rhs": "h_p / (m_part * v_part)", "vars": {"lam_dB": "m", "h_p": "J*s", "m_part": "kg", "v_part": "m/s"}},
                {"lhs": "E_box", "rhs": "h_p**2 / (8 * m_part * L_box**2)", "vars": {"E_box": "J", "h_p": "J*s", "m_part": "kg", "L_box": "m"}},
            ],
            intuition=(
                "Every moving piece of matter carries an intrinsic quantum wavelength h/(m*v). "
                "Confining a wave inside a box of width L forces half a standing wavelength lambda = 2*L to fit snugly inside the walls, guaranteeing a nonzero kinetic zero-point floor E_box proportional to 1/L^2 that stops atoms from collapsing."
            ),
            variables=[
                {"symbol": "lam_dB", "units": "m", "meaning": "de Broglie matter wavelength"},
                {"symbol": "h_p", "units": "J*s", "meaning": "Planck constant (6.62607015e-34)"},
                {"symbol": "m_part", "units": "kg", "meaning": "Particle mass"},
                {"symbol": "v_part", "units": "m/s", "meaning": "Particle speed"},
                {"symbol": "E_box", "units": "J", "meaning": "Ground-state confinement energy (n = 1)"},
                {"symbol": "L_box", "units": "m", "meaning": "Width of confining quantum well"},
            ],
            regime_limits="Non-relativistic particle wave mechanics (v << c); relativistic speeds replace momentum by gamma*m*v.",
            derivation_steps=[
                "Invoke de Broglie relation p = h_p / lambda -> lambda = h_p / (m*v).",
                "Impose vanishing wavefunction nodes at x = 0 and x = L_box: L_box = n * lambda/2 -> lambda_1 = 2*L_box.",
                "Plug p_1 = h_p / (2*L_box) into kinetic energy E = p_1^2 / (2*m) = h_p^2 / (8*m*L_box^2).",
            ],
            universe_anchor="Explains why quantum dots shift emission colors purely by crystal nanoparticle radius and why neutron/electron degeneracy pressure stabilizes dead stars.",
            worked_example={
                "prompt": "Compute the ground-state confinement energy E_box (in Joules) of an electron (m = 9.1093837e-31 kg) in a L_box = 1.0e-9 m (1 nm) quantum well.",
                "solution_python": (
                    "h = 6.62607015e-34\n"
                    "m = 9.1093837e-31\n"
                    "L = 1.0e-9\n"
                    "E = (h ** 2) / (8.0 * m * (L ** 2))\n"
                    "print(f'ANSWER={E:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Note (J*s)^2 / (kg*m^2) = J * (kg*m^2/s^2)*s^2/(kg*m^2) = J", "latex": r"\color{#38bdf8}{E_{\text{box}}} = \frac{(6.6261\times 10^{-34}\,\text{J}\cdot\text{s})^2}{8(9.1094\times 10^{-31}\,\text{kg})(10^{-9}\,\text{m})^2}"},
                    {"step": 2, "note": "Evaluate nanometer quantum-dot floor (~0.376 eV)", "latex": r"\boxed{\color{#4ade80}{E_{\text{box}} \approx 6.0247 \times 10^{-20}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_debroglie_elec",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find the de Broglie wavelength lam_dB (in meters) of an electron (m = 9.1093837e-31 kg) moving at v_part = 1.0e6 m/s.",
                    "hint": "Divide h_p = 6.62607015e-34 by m_part * v_part.",
                    "common_pitfall": "Multiplying instead of dividing by velocity.",
                    "explanation": "A 10^6 m/s electron has a ~0.727 nm matter wavelength—close to interatomic spacing, enabling electron diffraction.",
                    "solution_python": (
                        "lam = 6.62607015e-34 / (9.1093837e-31 * 1.0e6)\n"
                        "print(f'ANSWER={lam:.6e} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Expand J*s = kg*m^2/s to cancel kg and m/s", "latex": r"\color{#38bdf8}{\lambda_{dB}} = \frac{6.6261\times 10^{-34}}{9.1094\times 10^{-25}}"},
                        {"step": 2, "note": "Boxed wavelength in meters", "latex": r"\boxed{\color{#4ade80}{\lambda_{dB} \approx 7.2739 \times 10^{-10}\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_nuclear_decay",
            part_num=9,
            slug="radioactive-half-life-decay",
            chapter_title="Nuclear Decay, Half-Life & Cosmic Clocks",
            chapter_summary="Why independent quantum tunneling creates exact memoryless exponential half-lives for dating rocks and stars.",
            order_idx=2,
            pillar="frontier_b",
            lesson_id="les_univ_nuclear_decay",
            title="Quantum 2: Exponential Nuclear Decay & Half-Life",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "N_rem", "rhs": "N_0 * exp(-lam_dec * t_elap)", "vars": {"N_rem": "1", "N_0": "1", "lam_dec": "s^-1", "t_elap": "s"}},
            ],
            intuition=(
                "An unstable nucleus carries zero internal aging memory: its quantum barrier tunneling probability per second lambda is strictly constant. "
                "When a constant fraction decays each second (dN/dt = -lambda*N), population falls smoothly along e^(-lambda*t), halving every fixed interval ln(2)/lambda."
            ),
            variables=[
                {"symbol": "N_rem", "units": "1", "meaning": "Remaining undecayed nucleus count"},
                {"symbol": "N_0", "units": "1", "meaning": "Initial undecayed nucleus count"},
                {"symbol": "lam_dec", "units": "s^-1", "meaning": "Decay rate constant ln(2)/t_{1/2}"},
                {"symbol": "t_elap", "units": "s", "meaning": "Elapsed time"},
            ],
            regime_limits="Exact statistical limit for large ensembles N_0 >> 1 of isolated identical unstable nuclei; individual small samples follow Poisson fluctuations.",
            derivation_steps=[
                "Model constant per-nucleus decay hazard dN/dt = -lam_dec * N.",
                "Separate variables dN/N = -lam_dec dt and integrate cleanly from N_0 at t=0.",
                "Solve t_{1/2} by setting N_rem/N_0 = 1/2 -> lam_dec * t_{1/2} = ln(2).",
            ],
            universe_anchor="Uranium-lead radiometric clocks dated Earth's oldest zircon crystals to ~4.4 billion years and Type Ia supernovae light curves glow via Nickel-56 -> Cobalt-56 decay.",
            worked_example={
                "prompt": "Starting from N_0 = 1000 atoms with lam_dec = 1.0e-3 s^-1, compute N_rem left after t_elap = 1000 s.",
                "solution_python": (
                    "import math\n"
                    "N = 1000.0 * math.exp(-1.0e-3 * 1000.0)\n"
                    "print(f'ANSWER={N:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Note s^-1 * s cancels leaving dimensionless exponent -1", "latex": r"\color{#38bdf8}{N} = 1000\,e^{-(10^{-3}\,\color{#fb7185}{\cancel{\text{s}^{-1}}})(1000\,\color{#fb7185}{\cancel{\text{s}}})} = 1000\,e^{-1}"},
                    {"step": 2, "note": "Evaluate 1000 / e (~367.88 atoms remaining)", "latex": r"\boxed{\color{#4ade80}{N \approx 367.88}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_decay_half",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If N_0 = 8000 nuclei have decay constant lam_dec = 0.05 s^-1, how many remain after t_elap = 40 s?",
                    "hint": "Compute 8000 * math.exp(-0.05 * 40).",
                    "common_pitfall": "Omitting the minus sign inside the exponential (which produces growth instead of decay).",
                    "explanation": "With lam*t = 2.0, 8000 * e^(-2) = 1082.68 nuclei survive.",
                    "solution_python": (
                        "import math\n"
                        "N = 8000.0 * math.exp(-0.05 * 40.0)\n"
                        "print(f'ANSWER={N:.6e} UNIT=1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Exponent -0.05 * 40 = -2", "latex": r"\color{#38bdf8}{N} = 8000\,e^{-2}"},
                        {"step": 2, "note": "Exact surviving count", "latex": r"\boxed{\color{#4ade80}{N \approx 1.0827 \times 10^3}}"},
                    ],
                },
            ],
        ),
        # --- Part III (part_num=3): Statistical Physics & Carnot Thermo ---
        _spec(
            chapter_id="ch_univ_carnot_kinetic",
            part_num=3,
            slug="carnot-efficiency-equipartition",
            chapter_title="Carnot Heat-Engine Ceiling & Thermal Speed",
            chapter_summary="Why no engine can exceed 1 - T_c/T_h efficiency and why temperature is mean kinetic energy per molecule.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_univ_carnot_kinetic",
            title="Thermo 2: Carnot Efficiency Bound & Molecular Speed",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "eta_C", "rhs": "1 - T_cold / T_hot", "vars": {"eta_C": "1", "T_cold": "K", "T_hot": "K"}},
                {"lhs": "v_rms", "rhs": "sqrt(3 * k_B * T_hot / m_mol)", "vars": {"v_rms": "m/s", "k_B": "J/K", "T_hot": "K", "m_mol": "kg"}},
            ],
            intuition=(
                "Heat engines cannot convert random thermal motion 100% into work without dumping waste entropy to a colder sink—capping peak efficiency cleanly at 1 - T_cold/T_hot. "
                "On the microscopic scale, Kelvin temperature simply measures average molecular kinetic energy via (1/2)*m*v_rms^2 = (3/2)*k_B*T."
            ),
            variables=[
                {"symbol": "eta_C", "units": "1", "meaning": "Maximum thermodynamic Carnot efficiency"},
                {"symbol": "T_cold", "units": "K", "meaning": "Cold heat sink Kelvin temperature"},
                {"symbol": "T_hot", "units": "K", "meaning": "Hot reservoir Kelvin temperature"},
                {"symbol": "v_rms", "units": "m/s", "meaning": "Root-mean-square gas molecule speed"},
                {"symbol": "k_B", "units": "J/K", "meaning": "Boltzmann constant (1.380649e-23)"},
                {"symbol": "m_mol", "units": "kg", "meaning": "Single molecule mass"},
            ],
            regime_limits="Carnot bound assumes reversible quasistatic cycles; real power plants run faster at Curzon-Ahlborn endoreversible efficiency 1 - sqrt(T_c/T_h). Kelvin absolute T required.",
            derivation_steps=[
                "Require zero net entropy change over a reversible cycle: Q_hot/T_hot - Q_cold/T_cold = 0.",
                "Substitute Q_cold/Q_hot = T_cold/T_hot into W/Q_hot = 1 - Q_cold/Q_hot -> eta_C = 1 - T_cold/T_hot.",
                "Apply 3D ideal gas equipartition (1/2)*m_mol*v_rms^2 = (3/2)*k_B*T_hot to isolate v_rms.",
            ],
            universe_anchor="Explains power-plant turbine limits, stellar accretion efficiency, and why fast hydrogen molecules escape Earth's upper atmosphere while heavier N2/O2 stay bound.",
            worked_example={
                "prompt": "Compute Carnot peak efficiency eta_C (dimensionless) between a T_hot = 900 K boiler and T_cold = 300 K cooling sink.",
                "solution_python": (
                    "eta = 1.0 - (300.0 / 900.0)\n"
                    "print(f'ANSWER={eta:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel Kelvin cleanly in temperature ratio", "latex": r"\color{#38bdf8}{\eta_C} = 1 - \frac{300\,\color{#fb7185}{\cancel{\text{K}}}}{900\,\color{#fb7185}{\cancel{\text{K}}}} = 1 - \frac{1}{3}"},
                    {"step": 2, "note": "Boxed efficiency (66.7%)", "latex": r"\boxed{\color{#4ade80}{\eta_C \approx 6.6667 \times 10^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_n2_vrms",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Find the RMS speed v_rms (in m/s) of a Nitrogen molecule (m_mol = 4.6517e-26 kg) in a T_hot = 300 K room (k_B = 1.380649e-23 J/K).",
                    "hint": "Compute math.sqrt(3 * k_B * 300 / m_mol).",
                    "common_pitfall": "Using Celsius (27 C) instead of Kelvin (300 K).",
                    "explanation": "Room-temperature air molecules race around at ~517 m/s—faster than the speed of sound!",
                    "solution_python": (
                        "import math\n"
                        "v = math.sqrt(3.0 * 1.380649e-23 * 300.0 / 4.6517e-26)\n"
                        "print(f'ANSWER={v:.6e} UNIT=m/s')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 3*k_B*T/m in m^2/s^2", "latex": r"\color{#38bdf8}{v_{\text{rms}}} = \sqrt{\frac{3(1.3806\times 10^{-23})(300)}{4.6517\times 10^{-26}}}"},
                        {"step": 2, "note": "Boxed speed (~517 m/s)", "latex": r"\boxed{\color{#4ade80}{v_{\text{rms}} \approx 5.1683 \times 10^2\ \text{m/s}}}"},
                    ],
                },
            ],
        ),
        # --- Part IV (part_num=4): Waves, Optics & Diffusion ---
        _spec(
            chapter_id="ch_univ_brownian_diffusion",
            part_num=4,
            slug="brownian-diffusion-random-walk",
            chapter_title="Brownian Motion, Random Walks & Diffusion Scale",
            chapter_summary="Why uncorrelated microscopic collisions spread particles slowly with sqrt(2*D*t) rather than linearly with time.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_univ_brownian_diffusion",
            title="Transport 1: Brownian Diffusion & Square-Root Spread",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "x_rms", "rhs": "sqrt(2 * D_diff * t_elap)", "vars": {"x_rms": "m", "D_diff": "m^2/s", "t_elap": "s"}},
            ],
            intuition=(
                "A wandering molecule forgets its direction after every collision, stepping randomly forward or back. "
                "Positive and negative steps mostly cancel, causing average displacement to grow as the square root of time sqrt(2*D*t)—fast across micron biological cells, agonizingly slow across meters."
            ),
            variables=[
                {"symbol": "x_rms", "units": "m", "meaning": "1D root-mean-square diffusion distance"},
                {"symbol": "D_diff", "units": "m^2/s", "meaning": "Diffusion coefficient"},
                {"symbol": "t_elap", "units": "s", "meaning": "Elapsed diffusion interval"},
            ],
            regime_limits="Requires unbiased random steps on scales >> mean free path; directed fluid currents or Levy flights break the t^(1/2) law.",
            derivation_steps=[
                "Write Fick's diffusion PDE dc/dt = D * d^2c/dx^2.",
                "Notice fundamental Green's function Gaussian width scales as sigma^2 = 2*D*t.",
                "Take root x_rms = sqrt(2*D*t) and check [m^2/s * s]^(1/2) = m.",
            ],
            universe_anchor="Governs why oxygen crosses cell membranes in milliseconds, why solar-core photons take ~100,000 years to random-walk out of the Sun, and sets Einstein-Smoluchowski proof of atoms.",
            worked_example={
                "prompt": "Find RMS distance x_rms (in meters) diffused by a protein (D = 1.0e-10 m^2/s) inside water in t_elap = 10 s.",
                "solution_python": (
                    "import math\n"
                    "x = math.sqrt(2.0 * 1.0e-10 * 10.0)\n"
                    "print(f'ANSWER={x:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel seconds inside sqrt -> meters", "latex": r"\color{#38bdf8}{x_{\text{rms}}} = \sqrt{2(10^{-10}\,\frac{\text{m}^2}{\color{#fb7185}{\cancel{\text{s}}}})(10\,\color{#fb7185}{\cancel{\text{s}}})} = \sqrt{2\times 10^{-9}\,\text{m}^2}"},
                    {"step": 2, "note": "Evaluate ~44.7 microns", "latex": r"\boxed{\color{#4ade80}{x_{\text{rms}} \approx 4.4721 \times 10^{-5}\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_diff_air",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Perfume molecules in still air have D_diff = 1.0e-5 m^2/s. How far (x_rms in m) do they spread by pure diffusion in t_elap = 100 s?",
                    "hint": "Compute sqrt(2 * 1e-5 * 100).",
                    "common_pitfall": "Assuming distance grows linearly with t instead of sqrt(t).",
                    "explanation": "Pure diffusion in still air covers only ~4.5 cm in 100 seconds—air currents (convection) carry scents across rooms.",
                    "solution_python": (
                        "import math\n"
                        "x = math.sqrt(2.0 * 1.0e-5 * 100.0)\n"
                        "print(f'ANSWER={x:.6e} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Compute sqrt(2e-3)", "latex": r"\color{#38bdf8}{x_{\text{rms}}} = \sqrt{2\times 10^{-3}\ \text{m}^2}"},
                        {"step": 2, "note": "Boxed meters (~4.47 cm)", "latex": r"\boxed{\color{#4ade80}{x_{\text{rms}} \approx 4.4721 \times 10^{-2}\ \text{m}}}"},
                    ],
                },
            ],
        ),
        # --- Part X (part_num=10): Stars, Galaxies & Planetary Equilibrium ---
        _spec(
            chapter_id="ch_univ_stellar_planetary_eq",
            part_num=10,
            slug="stellar-luminosity-planetary-equilibrium",
            chapter_title="Stellar Blackbody Radiation & Habitable Zone Equilibrium",
            chapter_summary="How Stefan-Boltzmann T^4 radiation balances starlight vs planetary emission to set habitable zone temperatures.",
            order_idx=1,
            pillar="frontier_b",
            lesson_id="les_univ_stellar_planetary_eq",
            title="Astrophysics 1: Stefan-Boltzmann Stars & Planetary Equilibrium",
            level="undergrad",
            source_refs=["eq_stefan_boltzmann_flux"],
            equations=[
                {"lhs": "L_star", "rhs": "4 * pi * R_star**2 * sigma_sb * T_star**4", "vars": {"L_star": "W", "R_star": "m", "sigma_sb": "W/(m^2*K^4)", "T_star": "K"}},
                {"lhs": "T_eq", "rhs": "T_star * sqrt(R_star / (2 * d_orb))", "vars": {"T_eq": "K", "T_star": "K", "R_star": "m", "d_orb": "m"}},
            ],
            intuition=(
                "Every hot glowing body pours out photons steeply proportional to temperature^4 across its entire spherical surface 4*pi*R^2. "
                "Intercepting a small disk fraction of that starlight and re-radiating over a full globe locks a planet's zero-albedo equilibrium temperature directly to T_star * sqrt(R_star / (2*d_orb))."
            ),
            variables=[
                {"symbol": "L_star", "units": "W", "meaning": "Total bolometric stellar luminosity in Watts"},
                {"symbol": "R_star", "units": "m", "meaning": "Stellar photosphere radius"},
                {"symbol": "sigma_sb", "units": "W/(m^2*K^4)", "meaning": "Stefan-Boltzmann constant (5.670374e-8)"},
                {"symbol": "T_star", "units": "K", "meaning": "Effective stellar surface temperature"},
                {"symbol": "T_eq", "units": "K", "meaning": "Zero-albedo rocky planet equilibrium Kelvin temp"},
                {"symbol": "d_orb", "units": "m", "meaning": "Planet orbital distance from host star"},
            ],
            regime_limits="T_eq above sets zero-albedo blackbody baseline; reflective clouds reduce absorbed flux by (1-A_B)^(1/4) while atmospheric greenhouse gases warm surfaces further (e.g. Earth +33 K).",
            derivation_steps=[
                "Integrate Stefan-Boltzmann blackbody flux F = sigma_sb*T_star^4 over sphere area 4*pi*R_star^2 -> L_star.",
                "Equate stellar power absorbed across planet silhouette (L_star / (4*pi*d_orb^2)) * pi*R_p^2 with planet emission 4*pi*R_p^2*sigma_sb*T_eq^4.",
                "Cancel pi*R_p^2 and sigma_sb cleanly -> T_eq = T_star * sqrt(R_star / (2*d_orb)).",
            ],
            universe_anchor="Gives Earth's solar blackbody baseline (~278.6 K zero-albedo, ~255 K with 0.30 albedo, lifted to ~288 K liquid-water life temperature by our atmosphere).",
            worked_example={
                "prompt": "Compute Earth's zero-albedo blackbody temperature T_eq (in K) for T_star = 5772 K, R_star = 6.957e8 m, and d_orb = 1.4959787e11 m.",
                "solution_python": (
                    "import math\n"
                    "T_eq = 5772.0 * math.sqrt(6.957e8 / (2.0 * 1.4959787e11))\n"
                    "print(f'ANSWER={T_eq:.6e} UNIT=K')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel meters inside square root leaving pure Kelvin", "latex": r"\color{#38bdf8}{T_{\text{eq}}} = 5772\,\text{K}\sqrt{\frac{6.957\times 10^8\,\color{#fb7185}{\cancel{\text{m}}}}{2(1.4960\times 10^{11}\,\color{#fb7185}{\cancel{\text{m}}})}}"},
                    {"step": 2, "note": "Evaluate ~278.6 K (+5.5 C zero-albedo baseline)", "latex": r"\boxed{\color{#4ade80}{T_{\text{eq}} \approx 2.7859 \times 10^2\ \text{K}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_solar_lum",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Calculate the Sun's total luminosity L_star (in Watts) from R_star = 6.957e8 m, T_star = 5772 K, and sigma_sb = 5.670374419e-8 W/(m^2*K^4).",
                    "hint": "Evaluate 4 * pi * R_star^2 * sigma_sb * T_star^4 cleanly.",
                    "common_pitfall": "Raising T_star to the 2nd power instead of the 4th power.",
                    "explanation": "Reproduces the exact IAU solar luminosity ~3.828e26 Watts shining across the Solar System.",
                    "solution_python": (
                        "import math\n"
                        "L = 4.0 * math.pi * (6.957e8 ** 2) * 5.670374419e-8 * (5772.0 ** 4)\n"
                        "print(f'ANSWER={L:.6e} UNIT=W')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel m^2 and K^4 cleanly", "latex": r"\color{#38bdf8}{L_\odot} = 4\pi(6.957\times 10^8)^2 (5.6704\times 10^{-8})(5772)^4"},
                        {"step": 2, "note": "Boxed solar luminosity (~3.83e26 W)", "latex": r"\boxed{\color{#4ade80}{L_\odot \approx 3.8275 \times 10^{26}\ \text{W}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_jeans_collapse",
            part_num=10,
            slug="jeans-gravitational-star-collapse",
            chapter_title="Jeans Instability & Birth of Stars and Galaxies",
            chapter_summary="The critical wavelength where gas thermal pressure loses to self-gravity, collapsing molecular clouds into new stars.",
            order_idx=2,
            pillar="frontier_b",
            lesson_id="les_univ_jeans_collapse",
            title="Astrophysics 2: Jeans Collapse Threshold in Cosmic Gas",
            level="undergrad",
            source_refs=["eq_jeans_gravitational_scale"],
            equations=[
                {"lhs": "lam_J", "rhs": "c_s * sqrt(pi / (G * rho_0))", "vars": {"lam_J": "m", "c_s": "m/s", "G": "m^3/(kg*s^2)", "rho_0": "kg/m^3"}},
            ],
            intuition=(
                "Every gas cloud is locked in a tug-of-war between random thermal sound pressure pushing outward and self-gravity pulling inward. "
                "When a cloud grows larger than the Jeans length lam_J, sound waves take longer to cross than gravity takes to free-fall—so pressure loses and the cloud fragments into stars."
            ),
            variables=[
                {"symbol": "lam_J", "units": "m", "meaning": "Critical Jeans collapse wavelength"},
                {"symbol": "c_s", "units": "m/s", "meaning": "Gas acoustic sound speed"},
                {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton's gravitational constant"},
                {"symbol": "rho_0", "units": "kg/m^3", "meaning": "Mean cloud mass density"},
            ],
            regime_limits="Linearized Jeans swindle around uniform static gas; magnetic pressure (Alfven waves), rotation shear, and supersonic turbulence raise the effective collapse threshold.",
            derivation_steps=[
                "Perturb Euler + Poisson continuity/momentum equations with plane wave exp(i*(k*x - omega*t)).",
                "Obtain Jeans dispersion relation omega^2 = c_s^2 * k^2 - 4*pi*G*rho_0.",
                "Set instability threshold omega^2 = 0 -> k_J = sqrt(4*pi*G*rho_0)/c_s -> lam_J = 2*pi/k_J = c_s*sqrt(pi/(G*rho_0)).",
            ],
            universe_anchor="Explains why cold dense molecular cores (~10 K, c_s ~ 200 m/s) collapse into solar-mass stars while hot ionized HII gas resists collapse.",
            worked_example={
                "prompt": "Compute Jeans collapse length lam_J (in m) in a cold molecular cloud (c_s = 250 m/s, rho_0 = 1.0e-17 kg/m^3).",
                "solution_python": (
                    "import math\n"
                    "lam = 250.0 * math.sqrt(math.pi / (6.67430e-11 * 1.0e-17))\n"
                    "print(f'ANSWER={lam:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Check 1/(G*rho_0) carries units [s^2]", "latex": r"\color{#38bdf8}{\lambda_J} = (250\,\frac{\text{m}}{\color{#fb7185}{\cancel{\text{s}}}})\sqrt{\frac{\pi}{(6.6743\times 10^{-11})(10^{-17})\,\text{s}^{-2}}}"},
                    {"step": 2, "note": "Evaluate ~0.056 light-year core scale", "latex": r"\boxed{\color{#4ade80}{\lambda_J \approx 5.4240 \times 10^{14}\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_jeans_warm",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "In warmer gas with c_s = 1000 m/s and rho_0 = 1.0e-19 kg/m^3, compute Jeans length lam_J in meters.",
                    "hint": "Notice c_s grew 4x and rho_0 dropped 100x (10x in sqrt), raising lam_J by 40x.",
                    "common_pitfall": "Plugging rho_0 in g/cm^3 instead of kg/m^3 (1 g/cm^3 = 1000 kg/m^3).",
                    "explanation": "Warm diffuse clouds resist collapse up to ~2.17e16 m (~2.3 light-years).",
                    "solution_python": (
                        "import math\n"
                        "lam = 1000.0 * math.sqrt(math.pi / (6.67430e-11 * 1.0e-19))\n"
                        "print(f'ANSWER={lam:.6e} UNIT=m')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Plug warm c_s and diffuse rho_0", "latex": r"\color{#38bdf8}{\lambda_J} = 1000\sqrt{\frac{\pi}{6.6743\times 10^{-30}}}"},
                        {"step": 2, "note": "Boxed Jeans length", "latex": r"\boxed{\color{#4ade80}{\lambda_J \approx 2.1696 \times 10^{16}\ \text{m}}}"},
                    ],
                },
            ],
        ),
        # --- Part XI (part_num=11): Chemistry, Biology & Living Systems ---
        _spec(
            chapter_id="ch_univ_arrhenius_kinetics",
            part_num=11,
            slug="arrhenius-chemical-activation",
            chapter_title="Arrhenius Chemical Reaction Rates & Activation Barriers",
            chapter_summary="Why molecular reactions explode exponentially when temperature climbs enough to clear activation barrier E_a.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_univ_arrhenius_kinetics",
            title="Chemistry & Life 1: Arrhenius Activation & Boltzmann Barrier",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "k_rate", "rhs": "A_freq * exp(-E_act / (R_gas * T_env))", "vars": {"k_rate": "s^-1", "A_freq": "s^-1", "E_act": "J/mol", "R_gas": "J/(mol*K)", "T_env": "K"}},
            ],
            intuition=(
                "Molecules do not react merely by touching—they must slam together carrying enough energy to climb chemical activation hill E_act. "
                "The fraction of Boltzmann collisions clearing that barrier jumps exponentially as e^(-E_act/(R*T)), explaining catalysts, cooking, and enzyme biology."
            ),
            variables=[
                {"symbol": "k_rate", "units": "s^-1", "meaning": "First-order reaction rate constant"},
                {"symbol": "A_freq", "units": "s^-1", "meaning": "Attempt collision frequency prefactor"},
                {"symbol": "E_act", "units": "J/mol", "meaning": "Molar activation energy barrier"},
                {"symbol": "R_gas", "units": "J/(mol*K)", "meaning": "Universal molar gas constant (8.31446)"},
                {"symbol": "T_env", "units": "K", "meaning": "Absolute Kelvin temperature"},
            ],
            regime_limits="Assumes Maxwell-Boltzmann thermal equilibrium over E_act >> R*T_env; deep cryo temperatures enter quantum proton/electron tunneling regimes.",
            derivation_steps=[
                "Count thermal fraction exceeding activation threshold E_act in Boltzmann distribution: P(E >= E_act) = exp(-E_act / (R_gas*T)).",
                "Multiply attempt frequency A_freq by barrier-crossing probability -> k_rate = A_freq*exp(-E_act/(R_gas*T)).",
                "Confirm exponent E_act/(R_gas*T) is strictly dimensionless: [J/mol] / ([J/(mol*K)] * K) = 1.",
            ],
            universe_anchor="Every enzyme catalyst in living cells works by cutting E_act so biological reactions run billions of times faster at safe body temperatures ~310 K.",
            worked_example={
                "prompt": "Compute rate constant k_rate (in s^-1) for A_freq = 1.0e13 s^-1, barrier E_act = 7.5e4 J/mol, R_gas = 8.3144626 J/(mol*K), and T_env = 300 K.",
                "solution_python": (
                    "import math\n"
                    "k = 1.0e13 * math.exp(-7.5e4 / (8.3144626 * 300.0))\n"
                    "print(f'ANSWER={k:.6e} UNIT=s^-1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Check exponent is dimensionless", "latex": r"-\frac{7.5\times 10^4\,\color{#fb7185}{\cancel{\text{J/mol}}}}{(8.3145\,\frac{\color{#fb7185}{\cancel{\text{J}}}}{\color{#fb7185}{\cancel{\text{mol}}}\cdot\color{#c084fc}{\cancel{\text{K}}}})(300\,\color{#c084fc}{\cancel{\text{K}}})} \approx -30.068"},
                    {"step": 2, "note": "Evaluate ~0.874 reactions per second", "latex": r"\boxed{\color{#4ade80}{k_{\text{rate}} \approx 8.7429 \times 10^{-1}\ \text{s}^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_arrh_catalyst",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A catalyst lowers E_act to 5.0e4 J/mol (A_freq = 1.0e13 s^-1, T_env = 300 K, R_gas = 8.3144626 J/(mol*K)). Compute new k_rate in s^-1.",
                    "hint": "Evaluate 1.0e13 * math.exp(-5.0e4 / (8.3144626 * 300)).",
                    "common_pitfall": "Converting kJ to J incorrectly (50 kJ/mol = 5.0e4 J/mol).",
                    "explanation": "Cutting the barrier by 33% speeds the chemical reaction up by more than 22,000x!",
                    "solution_python": (
                        "import math\n"
                        "k = 1.0e13 * math.exp(-5.0e4 / (8.3144626 * 300.0))\n"
                        "print(f'ANSWER={k:.6e} UNIT=s^-1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Exponent drops from -30.07 to -20.045", "latex": r"\color{#38bdf8}{k_{\text{rate}}} = 10^{13}\,e^{-20.045}"},
                        {"step": 2, "note": "Boxed catalyzed rate", "latex": r"\boxed{\color{#4ade80}{k_{\text{rate}} \approx 1.9701 \times 10^4\ \text{s}^{-1}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_kleiber_metabolism",
            part_num=11,
            slug="kleiber-biological-metabolic-scaling",
            chapter_title="Kleiber's 3/4 Law & Fractal Vascular Scaling of Life",
            chapter_summary="Why elephants burn far less energy per gram than mice — fractal 3D nutrient networks force metabolic rate ~ Mass^(3/4).",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_univ_kleiber_metabolism",
            title="Chemistry & Life 2: Kleiber's 3/4 Metabolic Allometric Law",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "P_met", "rhs": "P_ref * (M_org / M_ref)**(3/4)", "vars": {"P_met": "W", "P_ref": "W", "M_org": "kg", "M_ref": "kg"}},
            ],
            intuition=(
                "Rather than scaling proportionally with mass M^1 or naive surface-to-volume cooling M^(2/3), biological organisms supply cells through space-filling fractal blood/branch networks. "
                "West-Brown-Enquist proved optimal fractal transport yields power scaling M^(3/4) across 21 orders of magnitude—from microbes to blue whales."
            ),
            variables=[
                {"symbol": "P_met", "units": "W", "meaning": "Basal biological metabolic power in Watts"},
                {"symbol": "P_ref", "units": "W", "meaning": "Mammalian reference metabolic scale (~3.4 W at 1 kg)"},
                {"symbol": "M_org", "units": "kg", "meaning": "Organism total body mass"},
                {"symbol": "M_ref", "units": "kg", "meaning": "Reference 1 kg mass scale"},
            ],
            regime_limits="Empirical scaling across vascular animals and plants spanning 1e-18 to 1e5 kg with ~15-30% taxon prefactor variance between endotherms, ectotherms, and unicells.",
            derivation_steps=[
                "Model body volume filled by a hierarchical branching vascular tree with area-preserving terminal capillaries.",
                "Minimize total hydraulic impedance so capillary density scales sublinearly across body length R ~ M^(1/3) plus extra fractal branch dimension -> effective 4th-dimensional geometry scaling 3/4.",
                "Verify exact units: dimensionless ratio (M_org/M_ref)^(3/4) * P_ref [W] preserves Watts identically.",
            ],
            universe_anchor="Predicts why lifespan rises as M^(1/4), heart rate slows as M^(-1/4), and mammals across all sizes take roughly ~1 billion total heartbeats per lifetime.",
            worked_example={
                "prompt": "Using Kleiber baseline P_ref = 3.4 W at M_ref = 1.0 kg, predict basal metabolic power P_met (in Watts) of a M_org = 70.0 kg human.",
                "solution_python": (
                    "P = 3.4 * ((70.0 / 1.0) ** 0.75)\n"
                    "print(f'ANSWER={P:.6e} UNIT=W')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel kg cleanly inside fractional power", "latex": r"\color{#38bdf8}{P_{\text{met}}} = 3.4\,\text{W}\left(\frac{70\,\color{#fb7185}{\cancel{\text{kg}}}}{1\,\color{#fb7185}{\cancel{\text{kg}}}}\right)^{3/4}"},
                    {"step": 2, "note": "Evaluate ~82 W resting human lightbulb budget (~1,700 kcal/day)", "latex": r"\boxed{\color{#4ade80}{P_{\text{met}} \approx 8.2348 \times 10^1\ \text{W}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_kleiber_elephant",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Estimate basal metabolic power P_met (in Watts) of an M_org = 4000 kg elephant (P_ref = 3.4 W, M_ref = 1.0 kg).",
                    "hint": "Evaluate 3.4 * (4000**0.75).",
                    "common_pitfall": "Scaling linearly (4000 * 3.4 = 13,600 W), which overpredicts by nearly 8x!",
                    "explanation": "A 4,000 kg elephant uses only ~1,711 W—not 13,600 W—preventing fatal overheating.",
                    "solution_python": (
                        "P = 3.4 * (4000.0 ** 0.75)\n"
                        "print(f'ANSWER={P:.6e} UNIT=W')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 4000^(3/4) ~ 503.2", "latex": r"\color{#38bdf8}{P_{\text{met}}} = 3.4\,(4000)^{0.75}"},
                        {"step": 2, "note": "Boxed metabolic power in Watts", "latex": r"\boxed{\color{#4ade80}{P_{\text{met}} \approx 1.7110 \times 10^3\ \text{W}}}"},
                    ],
                },
            ],
        ),
        # --- Part XII (part_num=12): Mathematics of Reality (Information & Chaos) ---
        _spec(
            chapter_id="ch_univ_shannon_entropy",
            part_num=12,
            slug="shannon-information-entropy",
            chapter_title="Shannon Information Entropy & Bits of Surprise",
            chapter_summary="Unifying thermodynamic Boltzmann disorder and digital communication bits into one universal measure of uncertainty.",
            order_idx=1,
            pillar="math",
            lesson_id="les_univ_shannon_entropy",
            title="Math of Reality 1: Binary Shannon Entropy & Landauer Link",
            level="undergrad",
            source_refs=["eq_landauer_erasure"],
            equations=[
                {"lhs": "H_bits", "rhs": "-(p_prob * log(p_prob) + (1 - p_prob) * log(1 - p_prob)) / log(2)", "vars": {"H_bits": "bits", "p_prob": "1"}},
            ],
            intuition=(
                "An already-guaranteed event (p = 0 or p = 1) carries zero surprise—zero information. "
                "Maximum uncertainty peaks at a fair 50/50 coin flip (1 bit), matching the exact logarithmic count of microstates S = k_B*ln(W) in statistical mechanics!"
            ),
            variables=[
                {"symbol": "H_bits", "units": "bits", "meaning": "Binary Shannon entropy in bits per trial"},
                {"symbol": "p_prob", "units": "1", "meaning": "Probability of outcome 1 (0 < p < 1)"},
            ],
            regime_limits="Strictly symmetric concave function on open interval (0,1); extends to 0 safely at endpoints using lim_{p->0+} p*log(p) = 0.",
            derivation_steps=[
                "Assign surprise I(p) = -log_2(p) so independent events satisfy additivity I(p1*p2) = I(p1) + I(p2).",
                "Take expectation value over binary outcomes p and (1-p): H(p) = -p*log_2(p) - (1-p)*log_2(1-p).",
                "Rewrite base-2 logarithm cleanly via natural log ratio ln(x)/ln(2) and verify symmetry around peak p = 1/2.",
            ],
            universe_anchor="Every compression codec, error-correcting deep-space Voyager radio link, DNA base pair (~2 bits/base), and black-hole horizon area bit bound flows from Shannon entropy.",
            worked_example={
                "prompt": "Compute binary Shannon entropy H_bits (in bits) of a biased sensor reading p_prob = 0.25 vs 0.75.",
                "solution_python": (
                    "import math\n"
                    "p = 0.25\n"
                    "H = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0)\n"
                    "print(f'ANSWER={H:.6e} UNIT=bits')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Write binary entropy using log base 2", "latex": r"\color{#38bdf8}{H} = -\left[0.25\log_2(0.25) + 0.75\log_2(0.75)\right]"},
                    {"step": 2, "note": "Note -0.25*(-2) = +0.50 plus +0.3113 -> less than 1 bit", "latex": r"\boxed{\color{#4ade80}{H \approx 8.1128 \times 10^{-1}\ \text{bits}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_shannon_rare",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If a detector triggers rarely with p_prob = 0.10, compute its binary Shannon entropy H_bits in bits.",
                    "hint": "Use -(0.1*log(0.1) + 0.9*log(0.9))/log(2).",
                    "common_pitfall": "Computing natural nats without dividing by math.log(2) to convert to bits.",
                    "explanation": "Rare predictable streams carry only ~0.469 bits per sample and compress strongly.",
                    "solution_python": (
                        "import math\n"
                        "p = 0.10\n"
                        "H = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0)\n"
                        "print(f'ANSWER={H:.6e} UNIT=bits')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute p = 0.10 cleanly", "latex": r"\color{#38bdf8}{H} = -\frac{0.10\ln(0.10) + 0.90\ln(0.90)}{\ln(2)}"},
                        {"step": 2, "note": "Boxed bits", "latex": r"\boxed{\color{#4ade80}{H \approx 4.6900 \times 10^{-1}\ \text{bits}}}"},
                    ],
                },
            ],
        ),
        _spec(
            chapter_id="ch_univ_logistic_carrying",
            part_num=12,
            slug="logistic-growth-carrying-capacity",
            chapter_title="Exponential Compounding, Saturation & Chaos Onset",
            chapter_summary="Why unchecked exponential growth hits finite environmental saturation and flips discrete maps toward period-doubling chaos.",
            order_idx=2,
            pillar="math",
            lesson_id="les_univ_logistic_carrying",
            title="Math of Reality 2: Logistic Growth & Carrying Capacity",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "dN_dt", "rhs": "r_grow * N_pop * (1 - N_pop / K_cap)", "vars": {"dN_dt": "s^-1", "r_grow": "s^-1", "N_pop": "1", "K_cap": "1"}},
            ],
            intuition=(
                "Every reproducing system doubles steadily when resources are open (r*N), then brakes linearly via (1 - N/K) as finite capacity K fills up—producing the famous S-shaped sigmoid shared across epidemics, ecosystems, and neural activations."
            ),
            variables=[
                {"symbol": "dN_dt", "units": "s^-1", "meaning": "Instantaneous population growth rate"},
                {"symbol": "r_grow", "units": "s^-1", "meaning": "Intrinsic growth rate constant"},
                {"symbol": "N_pop", "units": "1", "meaning": "Current population size"},
                {"symbol": "K_cap", "units": "1", "meaning": "Maximum sustainable carrying capacity"},
            ],
            regime_limits="Continuous ODE converges smoothly to K_cap; discrete-time finite steps x_{n+1} = mu*x_n*(1-x_n) bifurcate through period-doubling chaos above mu = 3.56995!",
            derivation_steps=[
                "Start from linear fractional growth (1/N)*dN/dt = r_grow*(1 - N/K_cap).",
                "Notice inflection peak speed occurs strictly at half carrying capacity N = K_cap / 2.",
                "Verify equilibrium fixed points at N* = 0 (unstable) and N* = K_cap (stable attractor).",
            ],
            universe_anchor="Describes laser threshold saturation, microbial colonies, cosmic dark-energy density transitions, and Feigenbaum's universal chaos constant delta = 4.6692.",
            worked_example={
                "prompt": "Find peak growth rate dN_dt (in s^-1) at inflection N_pop = 500 when r_grow = 0.2 s^-1 and K_cap = 1000.",
                "solution_python": (
                    "r = 0.2 * 500.0 * (1.0 - 500.0 / 1000.0)\n"
                    "print(f'ANSWER={r:.6e} UNIT=s^-1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Evaluate braking factor (1 - 500/1000) = 0.5", "latex": r"\color{#38bdf8}{\frac{dN}{dt}} = (0.2\,\text{s}^{-1})(500)(1 - 0.5)"},
                    {"step": 2, "note": "Boxed peak rate", "latex": r"\boxed{\color{#4ade80}{\frac{dN}{dt} = 50.0\ \text{s}^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_logistic_80pct",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At 80% saturation (N_pop = 800, K_cap = 1000, r_grow = 0.2 s^-1), what is the slowed growth rate dN_dt in s^-1?",
                    "hint": "Compute 0.2 * 800 * (1 - 0.8).",
                    "common_pitfall": "Ignoring the (1 - N/K) braking factor near saturation.",
                    "explanation": "Although population is larger than 500, growth slows down to 32/s as unused capacity shrinks to 20%.",
                    "solution_python": (
                        "r = 0.2 * 800.0 * (1.0 - 800.0 / 1000.0)\n"
                        "print(f'ANSWER={r:.6e} UNIT=s^-1')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply 0.2 * 800 * 0.2", "latex": r"\color{#38bdf8}{\frac{dN}{dt}} = 160 \times 0.2"},
                        {"step": 2, "note": "Boxed slowed growth rate", "latex": r"\boxed{\color{#4ade80}{\frac{dN}{dt} = 32.0\ \text{s}^{-1}}}"},
                    ],
                },
            ],
        ),
    ]


# Deep autonomous backlog across every domain of the universe so Lawrence keeps expanding
# the textbook continuously with next-wave physics, math, computing, and quantum frontiers.
UNIVERSAL_AUTHORING_BACKLOG: List[Dict[str, Any]] = [
    {"part_num": 10, "pillar": "frontier_a", "level": "undergrad", "topic": "Chandrasekhar White Dwarf Electron-Degeneracy Mass Ceiling (~1.44 M_sun)"},
    {"part_num": 9, "pillar": "frontier_c", "level": "phd", "topic": "BCS Superconductivity Energy Gap & Cooper Pair Condensation"},
    {"part_num": 8, "pillar": "frontier_c", "level": "undergrad", "topic": "Laser Population Inversion & Einstein Spontaneous-Stimulated A/B Ratio"},
    {"part_num": 9, "pillar": "frontier_a", "level": "phd", "topic": "Topological Berry Phase & Integer Quantum Hall Conductance Plateaus"},
    {"part_num": 12, "pillar": "math", "level": "undergrad", "topic": "Hamming Error-Correcting Codes & Shannon Noisy-Channel Capacity Limit"},
    {"part_num": 4, "pillar": "frontier_c", "level": "undergrad", "topic": "Low-Reynolds Stokes Flow & Purcell Micro-Swimming Scallop Theorem"},
    {"part_num": 2, "pillar": "frontier_b", "level": "undergrad", "topic": "Big Bang Nucleosynthesis Deuterium Bottleneck & Helium-4 Yield"},
    {"part_num": 1, "pillar": "frontier_a", "level": "phd", "topic": "Gravitational-Wave Non-Linear Christodoulou Memory Offset Effect"},
    {"part_num": 3, "pillar": "frontier_c", "level": "phd", "topic": "Wilson Renormalization Group Fixed Points & Critical Exponents"},
    {"part_num": 12, "pillar": "math", "level": "undergrad", "topic": "Spherical Harmonics Orthogonality & Laplace Multipole Expansions"},
    {"part_num": 13, "pillar": "math", "level": "undergrad", "topic": "Quadratic Modular Obstructions ((n+k)^2 + 1 mod 4) & ZMod Arithmetic Proofs"},
    {"part_num": 13, "pillar": "math", "level": "undergrad", "topic": "Symmetric Transcendental Substitutions (u = x + 1/x) in Symbolic Root Solving"},
]
