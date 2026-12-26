"""Extended Universal Textbook Chapters: Basic Math (Start to Finish), Full Science Backlog & Open Conjectures.

Provides Gate-1 (SymPy SI unit + Python execution + KaTeX scratch check) and
Gate-2 (6-pillar thoroughness critic >= 80) verified chapters covering:
  - Part 0B (part_num=14): Basic Math (Start to Finish) — 8 sequential chapters
    from Algebra & Exponentials through Calculus, Linear Algebra, ODEs,
    Probability/Bayes, and Multivariable Gradient/Divergence/Curl.
  - Parts VII–XI (part_num=8..12): Remaining Universal Science & Reality Math
    chapters (E&M/Materials, Quantum/Nuclear, Compact Stars, Chem/Bio/Earth,
    Symmetries/Fourier/Bayes/Geometry).
  - Appendix (part_num=6): 4 Open Frontier Conjectures rigorously separated from
    settled physical law (`allow_conjectures=True`).
  - Advanced Part XII (part_num=13): Supplemental MathBot modular & substitution
    deep-dives for live seeding beyond the 5-chapter unit-contract baseline.
"""
from __future__ import annotations

from typing import Any, Dict, List


def _chap(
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
    """Build a canonical curriculum lesson specification compatible with Gate-1 and Gate-2."""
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


def basic_math_foundation_chapters() -> List[Dict[str, Any]]:
    """Return 8 progressive chapters (`part_num=14`) forming Basic Math (Start to Finish)."""
    return [
        _chap(
            chapter_id="ch_math01_algebra_exponentials",
            part_num=14,
            slug="basic-math-1-algebra-exponentials",
            chapter_title="Basic Math 1: Algebra, Functions, Exponentials & Logarithms",
            chapter_summary="How linear/quadratic balancing solves unknowns and how exponentials invert logarithms across compound growth and radioactive decay.",
            order_idx=1,
            pillar="math",
            lesson_id="les_math01_algebra_exponentials",
            title="Basic Math 1: Algebra, Exponentials & Logarithms",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "y_val", "rhs": "y_0 * exp(k_rate * t_var)", "vars": {"y_val": "1", "y_0": "1", "k_rate": "s^-1", "t_var": "s"}},
            ],
            intuition=(
                "Algebra treats equations as balanced scales: any operation performed identically on both sides preserves truth while isolating an unknown variable. "
                "When a quantity multiplies or shrinks by a constant percentage per step, linear addition turns into exponential scaling exp(k*t), and the natural logarithm ln() reverses that growth back into linear time."
            ),
            variables=[
                {"symbol": "y_val", "units": "1", "meaning": "Normalized output value after growth or decay"},
                {"symbol": "y_0", "units": "1", "meaning": "Initial dimensionless amplitude at t = 0"},
                {"symbol": "k_rate", "units": "s^-1", "meaning": "Continuous fractional growth/decay rate constant"},
                {"symbol": "t_var", "units": "s", "meaning": "Elapsed time interval"},
            ],
            regime_limits="Pure exponential scaling assumes unconstrained resources or independent Poisson decay events; carrying-capacity limits add a nonlinear saturation factor (1 - y/K) at high density.",
            derivation_steps=[
                "Note exp(u) and ln(u) are exact functional inverses for u > 0: ln(exp(k_rate * t_var)) = k_rate * t_var.",
                "Divide both sides of y_val = y_0 * exp(k_rate * t_var) by y_0, then apply ln() to isolate doubling time t_half_2 = ln(2) / k_rate.",
                "Verify limiting limit: as k_rate * t_var -> 0, Taylor expansion exp(u) ~ 1 + u recovers linear fractional change cleanly.",
            ],
            universe_anchor="Controls pH chemistry acidity scales, acoustic decibels, stellar magnitude brightness steps, and continuous compound interest / biological cell doubling.",
            worked_example={
                "prompt": "Find the continuous doubling time t_double (in s) when fractional growth rate k_rate = 0.034657 s^-1.",
                "solution_python": (
                    "import math\n"
                    "k = 0.034657\n"
                    "t_d = math.log(2.0) / k\n"
                    "print(f'ANSWER={t_d:.6e} UNIT=s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Set ratio y/y_0 = 2 and apply natural log", "latex": r"\ln(2) = \ln\!\left(e^{\color{#38bdf8}{k}\,t_d}\right) = \color{#38bdf8}{k}\,t_d"},
                    {"step": 2, "note": "Cancel units s^-1 -> s in denominator", "latex": r"t_d = \frac{0.693147}{0.034657\,\color{#fb7185}{\text{s}^{-1}}} = 20.00\,\color{#4ade80}{\text{s}}"},
                    {"step": 3, "note": "Box exact doubling time", "latex": r"\boxed{\color{#4ade80}{t_d \approx 2.0000 \times 10^1\ \text{s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math01_exp_3h",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If y_0 = 5.0 grows continuously at k_rate = 0.1 s^-1 for t_var = 10.0 s, find y_val (dimensionless).",
                    "hint": "Compute k_rate * t_var = 1.0, then evaluate 5.0 * exp(1.0).",
                    "common_pitfall": "Multiplying 5.0 * 0.1 * 10 linearly instead of evaluating e^1 = 2.71828.",
                    "explanation": "Exponential e^1 multiplies the initial amount by Euler's number ~2.71828, yielding ~13.5914.",
                    "solution_python": "import math\ny = 5.0 * math.exp(0.1 * 10.0)\nprint(f'ANSWER={y:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute exponent 0.1 * 10.0 = 1.0", "latex": r"\color{#38bdf8}{y} = 5.0 \cdot e^{(0.1\,\color{#fb7185}{\cancel{\text{s}^{-1}}})(10.0\,\color{#fb7185}{\cancel{\text{s}}})} = 5.0 \cdot e^1"},
                        {"step": 2, "note": "Box dimensionless output", "latex": r"\boxed{\color{#4ade80}{y \approx 1.3591 \times 10^1}}"},
                    ],
                },
                {
                    "id": "prob_math01_sym_log_solve",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "Solve exp(2*x) = 7 symbolically for x in terms of log(7) (enter a SymPy expression like log(7)/2).",
                    "hint": "Take the natural log of both sides to cancel exp().",
                    "common_pitfall": "Forgetting to divide by the coefficient 2 inside exp(2*x).",
                    "explanation": "Taking ln on both sides gives 2*x = ln(7), so dividing by 2 yields x = log(7)/2.",
                    "expected_expr": "log(7)/2",
                    "scratch_steps": [
                        {"step": 1, "note": "Take ln of both sides", "latex": r"\color{#c084fc}{\cancel{\ln}}(\color{#c084fc}{\cancel{e}}^{2x}) = \ln(7) \implies 2x = \ln(7)"},
                        {"step": 2, "note": "Isolate x", "latex": r"\boxed{\color{#4ade80}{x = \frac{\ln(7)}{2}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math02_trig_euler",
            part_num=14,
            slug="basic-math-2-trigonometry-euler",
            chapter_title="Basic Math 2: Trigonometry, Unit Circle & Euler's Identity",
            chapter_summary="Unifying right triangles, circular phase projections (cos, sin), and complex exponentials into rotating phasors.",
            order_idx=2,
            pillar="math",
            lesson_id="les_math02_trig_euler",
            title="Basic Math 2: Trigonometry & Complex Phasors",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "r_proj", "rhs": "A_amp * cos(omega_ang * t_s)", "vars": {"r_proj": "m", "A_amp": "m", "omega_ang": "s^-1", "t_s": "s"}},
            ],
            intuition=(
                "Sine and cosine are simply the vertical and horizontal coordinates of a point gliding around a unit circle at angle theta in radians. "
                "Euler's formula e^(i*theta) = cos(theta) + i*sin(theta) shows that oscillation and circular rotation are the exact same geometric motion seen on the real axis versus the complex plane."
            ),
            variables=[
                {"symbol": "r_proj", "units": "m", "meaning": "Horizontal real-axis harmonic projection"},
                {"symbol": "A_amp", "units": "m", "meaning": "Peak circle radius / oscillation amplitude"},
                {"symbol": "omega_ang", "units": "s^-1", "meaning": "Angular frequency in radians per second"},
                {"symbol": "t_s", "units": "s", "meaning": "Elapsed oscillation time"},
            ],
            regime_limits="Exact for Euclidean right triangles and circular phase angles; small-angle approximation sin(theta) ~ theta degrades rapidly above 0.3 radians (~17 degrees).",
            derivation_steps=[
                "Pythagoras on the unit circle x^2 + y^2 = 1 immediately establishes cos(theta)^2 + sin(theta)^2 = 1 for every real angle.",
                "Combining Maclaurin series of exp(i*theta), cos(theta), and i*sin(theta) gives Euler's rotation bridge exp(i*theta) = cos(theta) + i*sin(theta).",
                "Differentiating exp(i*omega*t) pulls down a factor i*omega (90-degree phase shift), turning harmonic ODEs into pure algebra.",
            ],
            universe_anchor="Governs AC electric power grids, quantum wavefunction phase evolution exp(-i*E*t/hbar), radio signal modulation, and Fourier spectra.",
            worked_example={
                "prompt": "Find horizontal displacement r_proj (in m) for A_amp = 4.0 m at theta = omega_ang * t_s = pi/3 rad.",
                "solution_python": (
                    "import math\n"
                    "r = 4.0 * math.cos(math.pi / 3.0)\n"
                    "print(f'ANSWER={r:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Recall cos(pi/3) = 1/2 exactly", "latex": r"\color{#38bdf8}{r_{\text{proj}}} = 4.0\,\text{m} \cdot \cos\!\left(\frac{\pi}{3}\right)"},
                    {"step": 2, "note": "Box exact horizontal coordinate", "latex": r"\boxed{\color{#4ade80}{r_{\text{proj}} = 2.00\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math02_pyth_chord",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If A_amp = 5.0 m and horizontal projection is x = 3.0 m in the first quadrant, find the vertical projection y = A_amp * sin(theta) in meters.",
                    "hint": "Use Pythagorean identity x^2 + y^2 = A_amp^2.",
                    "common_pitfall": "Forgetting to subtract 3^2 from 5^2 before taking the square root.",
                    "explanation": "From cos^2 + sin^2 = 1, y = sqrt(25 - 9) = 4.0 m (classic 3-4-5 right triangle).",
                    "solution_python": "import math\ny = math.sqrt(5.0**2 - 3.0**2)\nprint(f'ANSWER={y:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Apply circle identity y^2 = A^2 - x^2", "latex": r"\color{#38bdf8}{y} = \sqrt{5.0^2 - 3.0^2}\,\text{m} = \sqrt{16}\,\text{m}"},
                        {"step": 2, "note": "Box vertical leg", "latex": r"\boxed{\color{#4ade80}{y = 4.00\ \text{m}}}"},
                    ],
                },
                {
                    "id": "prob_math02_sym_trig",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "Simplify the expression sin(x)**2 + cos(x)**2 + 3*cos(2*x)*0 + 2 into its exact single constant or reduced SymPy expression.",
                    "hint": "Apply the Pythagorean trigonometric identity sin^2(x) + cos^2(x) = 1.",
                    "common_pitfall": "Leaving sin(x)^2 + cos(x)^2 unsimplified.",
                    "explanation": "Because sin^2(x) + cos^2(x) = 1 identically and 0*cos(2*x) = 0, the sum reduces identically to 3.",
                    "expected_expr": "3",
                    "scratch_steps": [
                        {"step": 1, "note": "Collapse trig identity sin^2 + cos^2 -> 1", "latex": r"\color{#c084fc}{(\sin^2 x + \cos^2 x)} + 0 + 2 = \color{#fbbf24}{1} + 2"},
                        {"step": 2, "note": "Box simplified identity", "latex": r"\boxed{\color{#4ade80}{3}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math03_limits_derivatives",
            part_num=14,
            slug="basic-math-3-limits-derivatives",
            chapter_title="Basic Math 3: Limits, Derivatives & Optimization Rates",
            chapter_summary="Taking instantaneous rates of change from secant slopes, chaining composite derivatives, and finding exact maxima/minima.",
            order_idx=3,
            pillar="math",
            lesson_id="les_math03_limits_derivatives",
            title="Basic Math 3: Limits, Derivatives & Optimization",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "v_inst", "rhs": "a_const * t_var + v_0", "vars": {"v_inst": "m/s", "a_const": "m/s^2", "t_var": "s", "v_0": "m/s"}},
            ],
            intuition=(
                "A derivative zooms in on a curve until any smooth bend looks like a straight tangent line; its slope measures instantaneous sensitivity dy/dx. "
                "Setting derivative df/dx = 0 pinpoints horizontal tangent flats where smooth functions reach peaks, valleys, or equilibrium minima."
            ),
            variables=[
                {"symbol": "v_inst", "units": "m/s", "meaning": "Instantaneous derivative dx/dt of quadratic motion"},
                {"symbol": "a_const", "units": "m/s^2", "meaning": "Constant second derivative d^2x/dt^2"},
                {"symbol": "t_var", "units": "s", "meaning": "Time coordinate"},
                {"symbol": "v_0", "units": "m/s", "meaning": "Initial slope at t_var = 0"},
            ],
            regime_limits="Requires local continuity and smoothness; breaks at sharp corners (|x| at 0), vertical cusps, or jump discontinuities.",
            derivation_steps=[
                "Expand secant quotient ((t+h)^2 - t^2)/h = 2*t + h and take limit h -> 0 to drop the vanishing O(h) term.",
                "Apply Chain Rule d/dx f(g(x)) = f'(g(x)) * g'(x) for nested physics laws.",
                "Locate stationary extrema via f'(x*) = 0 and verify concavity f''(x*) > 0 (minimum) vs < 0 (maximum).",
            ],
            universe_anchor="Gives velocity and acceleration from radar curves, marginal gradient descent in neural networks, and Euler-Lagrange optics Snell's law least-time minima.",
            worked_example={
                "prompt": "Find maximum height (in m) of y(t) = 20*t - 5*t^2 by solving dy/dt = 0 for optimal t*.",
                "solution_python": (
                    "t_star = 20.0 / 10.0\n"
                    "y_max = 20.0 * t_star - 5.0 * (t_star ** 2)\n"
                    "print(f'ANSWER={y_max:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Differentiate y(t) -> dy/dt = 0", "latex": r"\frac{dy}{dt} = 20 - 10t^* = 0 \implies \color{#38bdf8}{t^* = 2.0\ \text{s}}"},
                    {"step": 2, "note": "Substitute t* back into y(t)", "latex": r"\boxed{\color{#4ade80}{y_{\max} = 20(2) - 5(4) = 20.0\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math03_sym_chain",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "Using the Chain Rule, find the derivative d/dx of sin(x**2) (enter a SymPy expression such as 2*x*cos(x**2)).",
                    "hint": "Outer derivative of sin(u) is cos(u); multiply by inner derivative du/dx = 2*x.",
                    "common_pitfall": "Omitting the inner derivative factor 2*x.",
                    "explanation": "Applying chain rule to f(u) = sin(u) with u = x^2 gives cos(x^2) * 2*x = 2*x*cos(x^2).",
                    "expected_expr": "2*x*cos(x**2)",
                    "scratch_steps": [
                        {"step": 1, "note": "Let u = x^2; compute outer * inner derivative", "latex": r"\frac{d}{dx}\sin(\color{#38bdf8}{x^2}) = \cos(\color{#38bdf8}{x^2}) \cdot \frac{d}{dx}(\color{#38bdf8}{x^2})"},
                        {"step": 2, "note": "Box exact Chain Rule derivative", "latex": r"\boxed{\color{#4ade80}{2x\cos(x^2)}}"},
                    ],
                },
                {
                    "id": "prob_math03_opt_box",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "What positive x (in m) minimizes the cost sum f(x) = x + 16/x for x > 0?",
                    "hint": "Differentiate df/dx = 1 - 16/x^2 and set equal to zero.",
                    "common_pitfall": "Leaving x^2 = 16 unrooted or keeping negative root when domain requires x > 0.",
                    "explanation": "Setting 1 - 16/x^2 = 0 gives x^2 = 16 -> x = 4.0 m (with f''(4) = 32/64 > 0 confirming minimum).",
                    "solution_python": "import math\nx_opt = math.sqrt(16.0)\nprint(f'ANSWER={x_opt:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Set df/dx = 0", "latex": r"1 - \frac{16}{x^2} = 0 \implies \color{#38bdf8}{x^2 = 16}"},
                        {"step": 2, "note": "Box positive minimizer", "latex": r"\boxed{\color{#4ade80}{x^* = 4.00\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math04_integrals_ftc",
            part_num=14,
            slug="basic-math-4-integrals-ftc",
            chapter_title="Basic Math 4: Integrals, Accumulation & Fundamental Theorem",
            chapter_summary="Adding infinitely thin slices into exact work, probability mass, and volume via anti-derivatives.",
            order_idx=4,
            pillar="math",
            lesson_id="les_math04_integrals_ftc",
            title="Basic Math 4: Definite Integrals & Fundamental Theorem",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "W_work", "rhs": "(1/2) * k_spring * x_max**2", "vars": {"W_work": "J", "k_spring": "N/m", "x_max": "m"}},
            ],
            intuition=(
                "Integration slices a varying curve into tiny rectangles f(x)*dx and sums them to track total accumulated displacement, work, or charge. "
                "The Fundamental Theorem of Calculus proves this infinite sum doesn't need millions of tiny pieces: it equals the endpoint difference F(b) - F(a) of any antiderivative."
            ),
            variables=[
                {"symbol": "W_work", "units": "J", "meaning": "Accumulated integral of spring force F(x) = k*x from 0 to x_max"},
                {"symbol": "k_spring", "units": "N/m", "meaning": "Linear Hooke spring stiffness constant"},
                {"symbol": "x_max", "units": "m", "meaning": "Upper integration stretch endpoint"},
            ],
            regime_limits="Requires Riemann or Lebesgue integrability across the finite interval; improper infinite integrals require convergent tail decay (e.g. faster than 1/x).",
            derivation_steps=[
                "Partition [0, x_max] into n subintervals and notice sum k*x_i * dx converges to triangular area (base x_max) * (height k*x_max) / 2.",
                "Identify antiderivative F(x) = (1/2)*k*x^2 whose derivative recovers F'(x) = k*x identically.",
                "Verify dimensional homogeneity: (N/m) * m^2 = N*m = J cleanly.",
            ],
            universe_anchor="Computes rocket impulse, gravitational potential energy, cumulative radiation dosage, and total normalized probability integral = 1 across quantum wavefunctions.",
            worked_example={
                "prompt": "Integrate force F(x) = 200*x N from x=0 to x=0.30 m to obtain stored work W_work (in J).",
                "solution_python": (
                    "W = 0.5 * 200.0 * (0.30 ** 2)\n"
                    "print(f'ANSWER={W:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Evaluate antiderivative (1/2)*k*x^2 at boundaries", "latex": r"\color{#38bdf8}{W} = \int_0^{0.30} 200\,x\,dx = \left[\frac{1}{2}\left(200\,\frac{\text{N}}{\color{#fb7185}{\cancel{\text{m}}}}\right) x^{\color{#fb7185}{2}}\right]_0^{0.30\,\text{m}}"},
                    {"step": 2, "note": "Box accumulated Joules", "latex": r"\boxed{\color{#4ade80}{W = 100 \times 0.09 = 9.00\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math04_sym_anti",
                    "problem_type": "symbolic",
                    "difficulty": 1,
                    "prompt": "Find the antiderivative (with zero constant C=0) of f(x) = 3*x**2 + exp(x) (enter a SymPy expression).",
                    "hint": "Increase power on 3*x^2 by 1 and divide by 3; recall exp(x) is its own antiderivative.",
                    "common_pitfall": "Multiplying 3*x^2 by 3 instead of dividing by the new exponent 3.",
                    "explanation": "Since d/dx (x^3 + exp(x)) = 3*x^2 + exp(x), the exact antiderivative is x**3 + exp(x).",
                    "expected_expr": "x**3 + exp(x)",
                    "scratch_steps": [
                        {"step": 1, "note": "Apply power rule (3*x^3)/3 -> x^3", "latex": r"\int (3x^2 + e^x)\,dx = \frac{\color{#fb7185}{\cancel{3}} x^3}{\color{#fb7185}{\cancel{3}}} + e^x"},
                        {"step": 2, "note": "Box exact antiderivative", "latex": r"\boxed{\color{#4ade80}{x^3 + e^x}}"},
                    ],
                },
                {
                    "id": "prob_math04_def_area",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compute the definite integral of f(x) = 4*x**3 from x = 1.0 to x = 2.0 (dimensionless).",
                    "hint": "Antiderivative F(x) = x^4; compute F(2) - F(1).",
                    "common_pitfall": "Forgetting to subtract the lower bound F(1) = 1^4 = 1.",
                    "explanation": "With F(x) = x^4, F(2) - F(1) = 16 - 1 = 15.0.",
                    "solution_python": "ans = 2.0**4 - 1.0**4\nprint(f'ANSWER={ans:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate [x^4] from 1 to 2", "latex": r"\color{#38bdf8}{\int_1^2 4x^3\,dx} = 2^4 - 1^4 = 16 - 1"},
                        {"step": 2, "note": "Box definite area", "latex": r"\boxed{\color{#4ade80}{I = 15.0}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math05_linear_algebra",
            part_num=14,
            slug="basic-math-5-linear-algebra-eigenvalues",
            chapter_title="Basic Math 5: Vectors, Matrices, Determinants & Eigenvalues",
            chapter_summary="Representing coupled linear systems as space transformations whose invariant axes reveal natural frequencies and principal modes.",
            order_idx=5,
            pillar="math",
            lesson_id="les_math05_linear_algebra",
            title="Basic Math 5: Matrices, Determinants & Eigenvalues",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "det_a", "rhs": "a_11 * a_22 - a_12 * a_21", "vars": {"det_a": "1", "a_11": "1", "a_22": "1", "a_12": "1", "a_21": "1"}},
            ],
            intuition=(
                "A matrix transforms space linearly by stretching, rotating, or shearing coordinate axes, and its determinant measures the exact factor by which areas or volumes scale. "
                "Eigenvectors are special directions that stay aligned along their own span under the matrix, scaling solely by eigenvalue lambda — turning coupled equations into independent diagonal problems."
            ),
            variables=[
                {"symbol": "det_a", "units": "1", "meaning": "Determinant area-scaling factor of a 2x2 matrix"},
                {"symbol": "a_11", "units": "1", "meaning": "Top-left diagonal matrix entry"},
                {"symbol": "a_22", "units": "1", "meaning": "Bottom-right diagonal matrix entry"},
                {"symbol": "a_12", "units": "1", "meaning": "Top-right off-diagonal entry"},
                {"symbol": "a_21", "units": "1", "meaning": "Bottom-left off-diagonal entry"},
            ],
            regime_limits="Invertibility A^{-1} fails whenever det(A) = 0 (at least one zero eigenvalue collapsing space onto a lower-dimensional hyperplane).",
            derivation_steps=[
                "Write eigenvalue equation (A - lambda*I)*v = 0; nontrivial solutions v != 0 exist iff det(A - lambda*I) = 0.",
                "For 2x2 matrix [[a,b],[c,d]], characteristic polynomial is lambda^2 - Tr(A)*lambda + det(A) = 0.",
                "Check symmetric real matrices A = A^T always yield real eigenvalues and orthogonal eigenvectors.",
            ],
            universe_anchor="Underlies principal component analysis (PCA), coupled crystal vibrations, quantum observable eigenstates H|psi>=E|psi>, and Lorentz metric transformations.",
            worked_example={
                "prompt": "Find the larger eigenvalue lambda_max of symmetric matrix [[5, 2], [2, 2]] (dimensionless).",
                "solution_python": (
                    "import math\n"
                    "tr = 5.0 + 2.0\n"
                    "det = 5.0 * 2.0 - 2.0 * 2.0\n"
                    "lam_max = 0.5 * (tr + math.sqrt(tr**2 - 4.0 * det))\n"
                    "print(f'ANSWER={lam_max:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute Trace = 7 and Det = 10 - 4 = 6", "latex": r"\lambda^2 - \color{#38bdf8}{7}\lambda + \color{#fbbf24}{6} = 0 \implies (\lambda - 6)(\lambda - 1) = 0"},
                    {"step": 2, "note": "Select larger root lambda_max", "latex": r"\boxed{\color{#4ade80}{\lambda_{\max} = 6.00}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math05_det_val",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute the determinant of matrix [[4, 3], [2, 5]] (dimensionless).",
                    "hint": "Evaluate a_11*a_22 - a_12*a_21 = 4*5 - 3*2.",
                    "common_pitfall": "Adding instead of subtracting the cross product a_12*a_21.",
                    "explanation": "Determinant = (4)(5) - (3)(2) = 20 - 6 = 14.0.",
                    "solution_python": "det = 4.0 * 5.0 - 3.0 * 2.0\nprint(f'ANSWER={det:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Subtract secondary product 3*2 from main diagonal 4*5", "latex": r"\det = (4)(5) - (3)(2) = 20 - 6"},
                        {"step": 2, "note": "Box determinant", "latex": r"\boxed{\color{#4ade80}{\det(A) = 14.0}}"},
                    ],
                },
                {
                    "id": "prob_math05_conc_zero_det",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Explain physically and geometrically why a square matrix with det(A) = 0 cannot be inverted uniquely.",
                    "hint": "Connect det(A) to volume scaling and nullspace / zero eigenvalue collapse.",
                    "common_pitfall": "Saying only 'division by zero' without linking to collapsed dimensions or non-unique vectors.",
                    "explanation": "When determinant is zero, at least one eigenvalue equals zero and collapses a dimension into the nullspace, mapping distinct vectors onto the same output so no unique inverse exists.",
                    "scratch_steps": [
                        {"step": 1, "note": "Relate det to eigenvalue product", "latex": r"\det(A) = \prod_i \lambda_i = 0 \implies \exists\,\lambda_k = 0"},
                        {"step": 2, "note": "Distinct vectors collide in nullspace; information lost", "latex": r"\boxed{\color{#4ade80}{\dim(\text{im}\,A) < n \implies A^{-1}\ \text{undefined}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math06_odes_oscillators",
            part_num=14,
            slug="basic-math-6-odes-oscillators",
            chapter_title="Basic Math 6: Ordinary Differential Equations & Harmonic Oscillators",
            chapter_summary="Connecting laws written in derivatives (rate of change) directly to exponential transients and resonant sinusoidal oscillations.",
            order_idx=6,
            pillar="math",
            lesson_id="les_math06_odes_oscillators",
            title="Basic Math 6: ODEs & Harmonic Oscillator Modes",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "omega_0", "rhs": "sqrt(k_eff / m_eff)", "vars": {"omega_0": "s^-1", "k_spring": "N/m", "k_eff": "N/m", "m_eff": "kg"}},
            ],
            intuition=(
                "Nature states physical rules locally via differential equations relating present state y to its own speed y' and curvature y''. "
                "Trying exponential ansatz y = exp(r*t) turns differentiation d/dt into multiplication by r, exposing exponential relaxation when r is real and pure resonance when r = +/- i*omega_0 is imaginary."
            ),
            variables=[
                {"symbol": "omega_0", "units": "s^-1", "meaning": "Natural undamped angular frequency"},
                {"symbol": "k_eff", "units": "N/m", "meaning": "Linear restoring stiffness coefficient"},
                {"symbol": "m_eff", "units": "kg", "meaning": "Effective inertial mass"},
            ],
            regime_limits="Linear superposition holds strictly when restoring force F = -k*x has small amplitude without anharmonic x^3 saturation or Coulomb dry friction.",
            derivation_steps=[
                "Substitute trial mode x(t) = exp(r*t) into second-order ODE m_eff*x'' + k_eff*x = 0.",
                "Obtain characteristic root equation m_eff*r^2 + k_eff = 0 => r = +/- i*sqrt(k_eff / m_eff).",
                "Check N/m divided by kg -> (kg*m/s^2)/(m*kg) = s^-2, so square root recovers rad/s cleanly.",
            ],
            universe_anchor="Every near-minimum equilibrium potential V(x) ~ (1/2)V''(x_0)(x-x_0)^2 in molecules, bridges, RLC circuits, and crystal phonons obeys this identical harmonic ODE.",
            worked_example={
                "prompt": "Find angular frequency omega_0 (in s^-1) for m_eff = 2.0 kg and k_eff = 50.0 N/m.",
                "solution_python": (
                    "import math\n"
                    "omega = math.sqrt(50.0 / 2.0)\n"
                    "print(f'ANSWER={omega:.6e} UNIT=s^-1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel kg inside N/m = kg/s^2", "latex": r"\color{#38bdf8}{\omega_0} = \sqrt{\frac{50.0\,\color{#fb7185}{\cancel{\text{kg}}}/\text{s}^2}{2.0\,\color{#fb7185}{\cancel{\text{kg}}}}} = \sqrt{25\,\text{s}^{-2}}"},
                    {"step": 2, "note": "Box natural angular frequency", "latex": r"\boxed{\color{#4ade80}{\omega_0 = 5.00\ \text{s}^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math06_sym_exp_decay",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "Solve dy/dt = -3*y with initial condition y(0) = 5 symbolically as a function of t (enter a SymPy expression like 5*exp(-3*t)).",
                    "hint": "Characteristic root of y' + 3*y = 0 is r = -3.",
                    "common_pitfall": "Writing +3*t inside exp() so it grows instead of decaying.",
                    "explanation": "Separation of variables dy/y = -3*dt yields y(t) = y(0)*exp(-3*t) = 5*exp(-3*t).",
                    "expected_expr": "5*exp(-3*t)",
                    "scratch_steps": [
                        {"step": 1, "note": "Integrate d(ln y) = -3 dt with y(0) = 5", "latex": r"\ln\!\left(\frac{\color{#38bdf8}{y}}{5}\right) = -3t"},
                        {"step": 2, "note": "Exponentiate both sides cleanly", "latex": r"\boxed{\color{#4ade80}{y(t) = 5e^{-3t}}}"},
                    ],
                },
                {
                    "id": "prob_math06_damping_tau",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "An underdamped oscillator amplitude decays as A(t) = 1.0*exp(-0.2*t). At what time t (in s) does amplitude drop to e^-2 (~0.1353)?",
                    "hint": "Set exponent 0.2*t = 2.0.",
                    "common_pitfall": "Dividing 0.2 by 2 instead of 2 by 0.2.",
                    "explanation": "Equating exp(-0.2*t) = exp(-2) gives t = 2.0 / 0.2 = 10.0 s.",
                    "solution_python": "t = 2.0 / 0.2\nprint(f'ANSWER={t:.6e} UNIT=s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Match negative exponents -0.2*t = -2", "latex": r"0.2\,t = 2 \implies t = \frac{2}{0.2}"},
                        {"step": 2, "note": "Box decay time", "latex": r"\boxed{\color{#4ade80}{t = 10.0\ \text{s}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math07_probability_bayes",
            part_num=14,
            slug="basic-math-7-probability-bayes",
            chapter_title="Basic Math 7: Probability, Standard Error & Bayes' Theorem",
            chapter_summary="Quantifying noise floor shrinkage ~ 1/sqrt(N) under repeated trials and updating hypothesis probabilities rigorously with data.",
            order_idx=7,
            pillar="math",
            lesson_id="les_math07_probability_bayes",
            title="Basic Math 7: Probability, sqrt(N) Scaling & Bayes",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "sigma_mean", "rhs": "sigma_single / sqrt(n_samples)", "vars": {"sigma_mean": "1", "sigma_single": "1", "n_samples": "1"}},
            ],
            intuition=(
                "Independent random errors cancel partly positive against negative as variance adds linearly n_samples*sigma^2, shrinking uncertainty on the average as 1/sqrt(n_samples). "
                "Meanwhile Bayes' Theorem turns observed evidence into calibrated belief updates: posterior odds equal prior odds times the likelihood ratio."
            ),
            variables=[
                {"symbol": "sigma_mean", "units": "1", "meaning": "Standard error of the sample mean"},
                {"symbol": "sigma_single", "units": "1", "meaning": "Single-measurement noise standard deviation"},
                {"symbol": "n_samples", "units": "1", "meaning": "Number of independent observations"},
            ],
            regime_limits="Assumes independent finite-variance draws; fails if trials are correlated or heavy-tailed Cauchy distributions have infinite variance (or if systematic bias dominates statistical error).",
            derivation_steps=[
                "Variance of sum of N independent identically distributed variables scales as Var(sum X_i) = N * sigma^2.",
                "Dividing sum by N scales variance by 1/N^2, yielding Var(mean) = sigma^2 / N and standard error sigma / sqrt(N).",
                "Bayes identity P(H|D) = P(D|H)*P(H) / P(D) follows symmetrically from joint factorization P(H,D) = P(H|D)P(D) = P(D|H)P(H).",
            ],
            universe_anchor="Every LIGO gravitational-wave detection significance, collider 5-sigma Higgs threshold, and Lawrence BIC evidence update rests on sqrt(N) noise decay and Bayes ratios.",
            worked_example={
                "prompt": "If single-trial uncertainty sigma_single = 12.0, find standard error sigma_mean after n_samples = 144 independent runs.",
                "solution_python": (
                    "import math\n"
                    "se = 12.0 / math.sqrt(144.0)\n"
                    "print(f'ANSWER={se:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Take sqrt(144) = 12 cleanly", "latex": r"\color{#38bdf8}{\sigma_{\text{mean}}} = \frac{12.0}{\sqrt{144}} = \frac{\color{#fb7185}{\cancel{12.0}}}{\color{#fb7185}{\cancel{12.0}}}"},
                    {"step": 2, "note": "Box collapsed error", "latex": r"\boxed{\color{#4ade80}{\sigma_{\text{mean}} = 1.00}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math07_bayes_posterior",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A rare cosmic signal has prior P(H)=0.10, true-positive likelihood P(D|H)=0.90, and false-positive rate P(D|not H)=0.05. Compute exact posterior P(H|D).",
                    "hint": "Denominator total evidence P(D) = 0.90*0.10 + 0.05*0.90.",
                    "common_pitfall": "Ignoring the denominator base-rate false positives 0.05*0.90.",
                    "explanation": "Numerator = 0.09, false-positive evidence = 0.045, total P(D) = 0.135 -> P(H|D) = 0.09/0.135 = 2/3 ~ 0.6667.",
                    "solution_python": "p_d = 0.90 * 0.10 + 0.05 * 0.90\npost = (0.90 * 0.10) / p_d\nprint(f'ANSWER={post:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Sum total probability P(D)", "latex": r"P(D) = 0.09 + 0.045 = 0.135"},
                        {"step": 2, "note": "Divide joint probability by P(D)", "latex": r"\boxed{\color{#4ade80}{P(H\mid D) = \frac{0.09}{0.135} \approx 0.6667}}"},
                    ],
                },
                {
                    "id": "prob_math07_conc_4x",
                    "problem_type": "conceptual",
                    "difficulty": 1,
                    "prompt": "Why does cutting random measurement uncertainty in half require 4x as many independent observations instead of 2x?",
                    "hint": "Relate sample count N inside sqrt(N) to standard error scaling.",
                    "common_pitfall": "Assuming noise shrinks linearly 1/N instead of inverse square root 1/sqrt(N).",
                    "explanation": "Because independent variances add linearly as N, standard error decreases proportional to 1/sqrt(N); halving error requires sqrt(N) to double, so N must quadruple (4x).",
                    "scratch_steps": [
                        {"step": 1, "note": "Scale target sigma / 2 against 1/sqrt(N)", "latex": r"\frac{1}{\sqrt{\color{#38bdf8}{N}}} = \frac{1}{2} \implies \sqrt{N} = 2"},
                        {"step": 2, "note": "Square both sides -> 4x trials", "latex": r"\boxed{\color{#4ade80}{N_2 = 4\,N_1}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_math08_multivar_vector_calc",
            part_num=14,
            slug="basic-math-8-multivariable-vector-calculus",
            chapter_title="Basic Math 8: Multivariable Calculus — Gradient, Divergence & Curl",
            chapter_summary="Connecting multidimensional steepest ascent gradients, local outflow divergence, and swirl curl into Gauss and Stokes conservation laws.",
            order_idx=8,
            pillar="math",
            lesson_id="les_math08_multivar_vector_calc",
            title="Basic Math 8: Gradient, Divergence & Curl",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "flux_out", "rhs": "div_E * vol_V", "vars": {"flux_out": "V*m", "div_E": "V/m^2", "vol_V": "m^3"}},
            ],
            intuition=(
                "In 3D fields, the gradient points straight uphill along steepest potential climb (so force is -grad U). "
                "Divergence measures whether vector arrows expand outward from a local source like electric charge, while curl measures local twisting circulation like an induced magnetic vortex."
            ),
            variables=[
                {"symbol": "flux_out", "units": "V*m", "meaning": "Net vector surface flux enclosing small volume"},
                {"symbol": "div_E", "units": "V/m^2", "meaning": "Uniform divergence dEx/dx + dEy/dy + dEz/dz"},
                {"symbol": "vol_V", "units": "m^3", "meaning": "Enclosed 3D spatial volume"},
            ],
            regime_limits="Requires piecewise smooth vector fields and orientable manifolds; singular point charges require Dirac delta distributions via Gauss's integral theorem.",
            derivation_steps=[
                "Directional derivative along unit vector u equals dot(grad f, u), peaking strictly when u aligns with grad f.",
                "Stokes/Gauss theorems sum tiny boundary cancelations inside a volume/surface so interior fluxes cancel identically leaving only the outer boundary.",
                "Vector identity div(curl F) = 0 and curl(grad f) = 0 enforce Maxwell magnetic no-monopole and conservative-field structure identically.",
            ],
            universe_anchor="Forms the exact differential backbone of all four Maxwell equations, Navier-Stokes fluid vorticity, and general-relativistic covariant conservation.",
            worked_example={
                "prompt": "Compute magnitude |grad f| at point (x=3, y=4) for scalar potential f(x, y) = x^2 + y^2 (dimensionless units).",
                "solution_python": (
                    "import math\n"
                    "gx, gy = 2.0 * 3.0, 2.0 * 4.0\n"
                    "mag = math.hypot(gx, gy)\n"
                    "print(f'ANSWER={mag:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Take partials (df/dx, df/dy) = (2x, 2y)", "latex": r"\color{#38bdf8}{\nabla f}(3,4) = (6,\,8)"},
                    {"step": 2, "note": "Compute Euclidean norm sqrt(6^2 + 8^2)", "latex": r"\boxed{\color{#4ade80}{|\nabla f| = \sqrt{36 + 64} = 10.0}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math08_div_calc",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Find the divergence (dFx/dx + dFy/dy + dFz/dz) of F(x, y, z) = (2*x^2, 3*y, -z) evaluated at point (x=2, y=1, z=5).",
                    "hint": "Differentiate each component with respect to its matching coordinate before plugging x=2.",
                    "common_pitfall": "Evaluating d/dx(2*x^2) = 2 instead of 4*x.",
                    "explanation": "Divergence is 4*x + 3 - 1 = 4*x + 2; at x = 2 this equals 8 + 2 = 10.0.",
                    "solution_python": "div_val = 4.0 * 2.0 + 3.0 - 1.0\nprint(f'ANSWER={div_val:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Sum partial derivatives cleanly", "latex": r"\nabla \cdot \mathbf{F} = \frac{\partial (2x^2)}{\partial x} + \frac{\partial (3y)}{\partial y} + \frac{\partial (-z)}{\partial z} = 4x + 3 - 1"},
                        {"step": 2, "note": "Substitute x = 2 -> boxed divergence", "latex": r"\boxed{\color{#4ade80}{\nabla \cdot \mathbf{F} = 4(2) + 2 = 10.0}}"},
                    ],
                },
                {
                    "id": "prob_math08_sym_grad_x",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "Find the x-partial derivative df/dx of f(x, y) = x**3 * y + 5*y**2 (enter a SymPy expression).",
                    "hint": "Hold y fixed as a constant while differentiating with respect to x.",
                    "common_pitfall": "Differentiating the pure-y term 5*y^2 instead of setting its x-derivative to zero.",
                    "explanation": "Holding y constant, d/dx(x^3 * y) = 3*x^2*y and d/dx(5*y^2) = 0.",
                    "expected_expr": "3*x**2*y",
                    "scratch_steps": [
                        {"step": 1, "note": "Hold y constant; derivative of 5y^2 vanishes", "latex": r"\frac{\partial}{\partial x}(x^3 y + \color{#fb7185}{\cancel{5y^2}}) = 3x^2 y"},
                        {"step": 2, "note": "Box partial derivative", "latex": r"\boxed{\color{#4ade80}{\frac{\partial f}{\partial x} = 3x^2 y}}"},
                    ],
                },
            ],
        ),
    ]


def completed_universal_backlog_chapters() -> List[Dict[str, Any]]:
    """Return Gate-1/Gate-2 verified chapters completing all pending Science & Math of Reality tracks."""
    return [
        # --- Part VII (part_num=8): Electromagnetism, Optics & Semiconductor Physics ---
        _chap(
            chapter_id="ch_univ_faraday_lenz",
            part_num=8,
            slug="faraday-induction-lenz-law",
            chapter_title="Faraday Electromagnetic Induction, Magnetic Flux & Lenz Opposition",
            chapter_summary="How changing magnetic flux threads an electric loop to generate voltage while conserving energy against the external push.",
            order_idx=4,
            pillar="frontier_c",
            lesson_id="les_univ_faraday_lenz",
            title="E&M 4: Faraday Induction & Lenz's Law",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "V_emf", "rhs": "N_turns * delta_Phi / delta_t", "vars": {"V_emf": "V", "N_turns": "1", "delta_Phi": "Wb", "delta_t": "s"}},
            ],
            intuition=(
                "Static magnets create zero electric currents; only motion or time-varying magnetic flux Phi = B*A*cos(theta) circulates an electric field around a closed coil. "
                "Lenz's minus sign guarantees induced currents create magnetic pushback opposing the change—otherwise perpetual energy would sprout from free acceleration."
            ),
            variables=[
                {"symbol": "V_emf", "units": "V", "meaning": "Magnitude of induced electromotive voltage"},
                {"symbol": "N_turns", "units": "1", "meaning": "Number of closed wire turns"},
                {"symbol": "delta_Phi", "units": "Wb", "meaning": "Change in magnetic flux through coil loop"},
                {"symbol": "delta_t", "units": "s", "meaning": "Time interval over which flux changes"},
            ],
            regime_limits="Exact macroscopic Maxwell-Faraday integral law; ignores wire self-inductance L*dI/dt back-EMF saturation when driven at ultra-high switching frequencies.",
            derivation_steps=[
                "Integrate Maxwell's curl(E) = -dB/dt across an open loop surface via Stokes' theorem to relate line integral emf to -dPhi/dt.",
                "Scale across N_turns wound in series and evaluate flux Wb/s -> (J/A)/s -> J/(A*s) = J/C = V cleanly.",
                "Check quasi-static dB/dt -> 0 recovers conservative electrostatics curl(E) = 0.",
            ],
            universe_anchor="Powers practically every electric generator, wind turbine, MRI receiver coil, transformer grid, and geomagnetic storm induction current on Earth.",
            worked_example={
                "prompt": "Find induced voltage magnitude V_emf (in V) across N_turns = 200 turns if magnetic flux drops by delta_Phi = 0.015 Wb in delta_t = 0.050 s.",
                "solution_python": "emf = 200.0 * 0.015 / 0.050\nprint(f'ANSWER={emf:.6e} UNIT=V')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Substitute N_turns * delta_Phi / delta_t", "latex": r"\color{#38bdf8}{\mathcal{E}} = 200 \times \frac{0.015\,\text{Wb}}{0.050\,\text{s}}"},
                    {"step": 2, "note": "Box induced voltage", "latex": r"\boxed{\color{#4ade80}{\mathcal{E} = 60.0\ \text{V}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_faraday_coil",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A 50-turn coil experiences a flux jump delta_Phi = 0.040 Wb in delta_t = 0.20 s. Compute induced voltage magnitude V_emf in Volts.",
                    "hint": "Compute 50 * 0.040 / 0.20.",
                    "common_pitfall": "Forgetting to multiply by the 50 coil turns.",
                    "explanation": "Multiplying 50 turns by 0.20 Wb/s yields 10.0 V.",
                    "solution_python": "emf = 50.0 * 0.040 / 0.20\nprint(f'ANSWER={emf:.6e} UNIT=V')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate flux rate 0.040 / 0.20 = 0.20 Wb/s", "latex": r"\mathcal{E} = 50 \times 0.20\,\frac{\text{Wb}}{\text{s}}"},
                        {"step": 2, "note": "Box Volts", "latex": r"\boxed{\color{#4ade80}{\mathcal{E} = 10.0\ \text{V}}}"},
                    ],
                },
                {
                    "id": "prob_univ_lenz_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does dropping a strong magnet down a non-magnetic copper pipe slow its fall dramatically even though copper isn't ferromagnetic?",
                    "hint": "Invoke induced eddy currents from changing flux and Lenz's opposition force.",
                    "common_pitfall": "Claiming copper attracts the magnet statically.",
                    "explanation": "Falling magnetic flux induces swirling eddy currents inside conducting copper whose own magnetic field opposes the magnet motion per Lenz's law, dissipating potential energy as heat.",
                    "scratch_steps": [
                        {"step": 1, "note": "Moving magnet varies dPhi/dt through copper wall", "latex": r"\mathcal{E} = -\frac{d\Phi}{dt} \implies I_{\text{eddy}} \neq 0"},
                        {"step": 2, "note": "Magnetic braking opposes gravity cleanly", "latex": r"\boxed{\color{#4ade80}{F_{\text{Lenz}} \text{ resists downward motion}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_rc_circuit",
            part_num=8,
            slug="rc-circuit-time-constant",
            chapter_title="RC Circuit Exponential Charging, Time Constant tau = RC & Stored Energy",
            chapter_summary="Why pairing capacitance storage with resistance limits creates universal exponential RC timing.",
            order_idx=5,
            pillar="frontier_c",
            lesson_id="les_univ_rc_circuit",
            title="E&M 5: RC Exponential Charging & Time Constant",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "tau_rc", "rhs": "R_ohm * C_cap", "vars": {"tau_rc": "s", "R_ohm": "Ohm", "C_cap": "F"}},
                {"lhs": "U_cap", "rhs": "(1/2) * C_cap * V_bat**2", "vars": {"U_cap": "J", "C_cap": "F", "V_bat": "V"}},
            ],
            intuition=(
                "A capacitor stores charge like a pressure tank while a resistor acts like a narrow valve restricting flow rate I = V/R. "
                "As voltage across the capacitor builds up, less driving pressure remains across the resistor, slowing charge arrival exponentially on timescale tau = R*C."
            ),
            variables=[
                {"symbol": "tau_rc", "units": "s", "meaning": "Exponential RC time constant (63.2% step charge)"},
                {"symbol": "R_ohm", "units": "Ohm", "meaning": "Series electrical resistance"},
                {"symbol": "C_cap", "units": "F", "meaning": "Capacitance"},
                {"symbol": "U_cap", "units": "J", "meaning": "Electrostatic energy stored inside capacitor"},
                {"symbol": "V_bat", "units": "V", "meaning": "Charging voltage applied across plates"},
            ],
            regime_limits="Assumes lumped ideal R and C elements without parasitic inductance or dielectric breakdown under excessive voltage.",
            derivation_steps=[
                "Write Kirchhoff loop V_bat = I*R_ohm + q/C_cap with I = dq/dt, separating linear ODE dq/(C*V_bat - q) = dt / (R*C).",
                "Integrate from q(0) = 0 to obtain q(t) = C_cap * V_bat * (1 - exp(-t / (R_ohm*C_cap))).",
                "Integrate energy int_0^Q (q/C) dq = Q^2/(2C) = (1/2)*C*V_bat^2 cleanly.",
            ],
            universe_anchor="Forms the heartbeat of neuron membrane spikes (~10 ms RC time constants), camera flash capacitors, and audio low-pass filters.",
            worked_example={
                "prompt": "Find time constant tau_rc (in s) and stored energy U_cap (in J) for R_ohm = 2.0e4 Ohm, C_cap = 5.0e-5 F, V_bat = 12.0 V (report tau_rc).",
                "solution_python": "tau = 2.0e4 * 5.0e-5\nprint(f'ANSWER={tau:.6e} UNIT=s')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Multiply Ohms * Farads cleanly -> seconds", "latex": r"\color{#38bdf8}{\tau_{RC}} = (2.0\times 10^4\,\Omega)(5.0\times 10^{-5}\,\text{F})"},
                    {"step": 2, "note": "Box RC time constant", "latex": r"\boxed{\color{#4ade80}{\tau_{RC} = 1.00\ \text{s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_rc_energy",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "How much electrostatic energy U_cap (in J) is stored in a C_cap = 2.0e-4 F capacitor charged to V_bat = 10.0 V?",
                    "hint": "Compute (1/2) * C * V^2.",
                    "common_pitfall": "Omitting the factor 1/2 from (1/2)*C*V^2 (half the battery work dissipates as heat in R).",
                    "explanation": "Energy stored is 0.5 * 2e-4 * 100 = 0.01 J.",
                    "solution_python": "U = 0.5 * 2.0e-4 * (10.0 ** 2)\nprint(f'ANSWER={U:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute C and V^2", "latex": r"\color{#38bdf8}{U} = \frac{1}{2}(2.0\times 10^{-4}\,\text{F})(100\,\text{V}^2)"},
                        {"step": 2, "note": "Box Joules", "latex": r"\boxed{\color{#4ade80}{U = 1.00 \times 10^{-2}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_univ_rc_sym_vt",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "An initially charged capacitor V(0)=10 V discharges through R*C = 2 s. Enter V(t) as a SymPy expression in t.",
                    "hint": "Discharging follows V(t) = V_0 * exp(-t / tau).",
                    "common_pitfall": "Writing (1 - exp(-t/2)) which describes charging instead of decaying discharge.",
                    "explanation": "With tau = 2 s and V(0) = 10, discharge decay obeys V(t) = 10*exp(-t/2).",
                    "expected_expr": "10*exp(-t/2)",
                    "scratch_steps": [
                        {"step": 1, "note": "Apply V(t) = V_0 exp(-t/tau) with V_0=10, tau=2", "latex": r"\color{#38bdf8}{V(t)} = 10\,e^{-t / 2}"},
                        {"step": 2, "note": "Box exponential decay function", "latex": r"\boxed{\color{#4ade80}{V(t) = 10e^{-t/2}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_bragg_optics",
            part_num=8,
            slug="bragg-diffraction-thin-lens",
            chapter_title="Bragg Crystal Diffraction & Optical Thin-Lens / Interference Limits",
            chapter_summary="Constructive wave path-difference interference across atomic crystal planes and focal image formation.",
            order_idx=6,
            pillar="frontier_c",
            lesson_id="les_univ_bragg_optics",
            title="E&M 6: Bragg Diffraction & Ray Optics",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "lam_x", "rhs": "2 * d_lat * sin(theta_rad) / n_ord", "vars": {"lam_x": "m", "d_lat": "m", "theta_rad": "rad", "n_ord": "1"}},
            ],
            intuition=(
                "Waves bouncing off parallel crystal atomic sheets interfere constructively only when the deeper ray's extra round-trip detour 2*d*sin(theta) equals an exact whole number of wavelengths. "
                "That sharp angular fingerprint turned X-ray diffraction into the ruler that mapped DNA's double helix and silicon crystal lattices."
            ),
            variables=[
                {"symbol": "lam_x", "units": "m", "meaning": "Incident X-ray or matter wavelength"},
                {"symbol": "d_lat", "units": "m", "meaning": "Interplanar crystal lattice spacing"},
                {"symbol": "theta_rad", "units": "rad", "meaning": "Grazing Bragg incidence angle"},
                {"symbol": "n_ord", "units": "1", "meaning": "Integer diffraction order (1, 2, ...)"},
            ],
            regime_limits="Assumes elastic specular wave scattering off periodic planes where lam_x <= 2*d_lat; fails when beam divergence or thermal lattice disorder exceeds coherence length.",
            derivation_steps=[
                "Draw adjacent crystal planes separated by perpendicular spacing d_lat; descending wave travels extra path d*sin(theta) before reflection and d*sin(theta) after.",
                "Require total phase path difference 2*d_lat*sin(theta_rad) = n_ord * lam_x for constructive peaks.",
                "Limit check: if lam_x > 2*d_lat, no real sin(theta) <= 1 exists and diffraction cannot occur.",
            ],
            universe_anchor="Franklin & Gosling's 1952 Bragg diffraction patterns revealed DNA helical spacing d = 0.34 nm; modern synchrotrons resolve protein structures at sub-angstrom accuracy.",
            worked_example={
                "prompt": "Find first-order (n_ord = 1) Bragg wavelength lam_x (in m) for lattice spacing d_lat = 2.0e-10 m at grazing angle theta = 30 deg (sin(30 deg) = 0.5).",
                "solution_python": "lam = 2.0 * 2.0e-10 * 0.5 / 1.0\nprint(f'ANSWER={lam:.6e} UNIT=m')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Compute 2 * d * sin(pi/6) = 2 * d * 0.5 = d", "latex": r"\color{#38bdf8}{\lambda} = \frac{2(2.0\times 10^{-10}\,\text{m})\,(0.5)}{1}"},
                    {"step": 2, "note": "Box X-ray wavelength", "latex": r"\boxed{\color{#4ade80}{\lambda = 2.00 \times 10^{-10}\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_bragg_n2",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Using X-rays of wavelength lam_x = 1.50e-10 m on spacing d_lat = 3.00e-10 m, find sin(theta) for second-order (n_ord = 2) reflection (dimensionless).",
                    "hint": "Solve sin(theta) = n_ord * lam_x / (2 * d_lat).",
                    "common_pitfall": "Omitting factor of 2 in denominator of Bragg's formula.",
                    "explanation": "sin(theta) = 2 * 1.50e-10 / (2 * 3.00e-10) = 0.50 (theta = 30 degrees).",
                    "solution_python": "s = 2.0 * 1.50e-10 / (2.0 * 3.00e-10)\nprint(f'ANSWER={s:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel factor 2 in numerator and denominator", "latex": r"\sin\theta = \frac{\color{#fb7185}{\cancel{2}}(1.50\times 10^{-10}\,\color{#c084fc}{\cancel{\text{m}}})}{\color{#fb7185}{\cancel{2}}(3.00\times 10^{-10}\,\color{#c084fc}{\cancel{\text{m}}})}"},
                        {"step": 2, "note": "Box dimensionless sine", "latex": r"\boxed{\color{#4ade80}{\sin\theta = 0.50}}"},
                    ],
                },
                {
                    "id": "prob_univ_lens_focal",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A converging thin lens has object distance d_o = 0.60 m and image distance d_i = 0.30 m. Find focal length f = 1 / (1/d_o + 1/d_i) in meters.",
                    "hint": "Add reciprocals 1/0.60 + 1/0.30, then invert.",
                    "common_pitfall": "Forgetting to take reciprocal after computing 1/f = 5.0 m^-1.",
                    "explanation": "1/f = 1/0.60 + 1/0.30 = 1.6667 + 3.3333 = 5.0 m^-1, so f = 0.20 m.",
                    "solution_python": "f = 1.0 / (1.0/0.60 + 1.0/0.30)\nprint(f'ANSWER={f:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Combine thin-lens powers in m^-1", "latex": r"\frac{1}{f} = \frac{1}{0.60\,\text{m}} + \frac{1}{0.30\,\text{m}} = 5.0\,\text{m}^{-1}"},
                        {"step": 2, "note": "Invert for focal length", "latex": r"\boxed{\color{#4ade80}{f = 0.20\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_semiconductor_photoelectric",
            part_num=8,
            slug="semiconductor-bandgap-photocurrent",
            chapter_title="Semiconductor Band Gaps & Planck-Einstein Photocurrent Thresholds",
            chapter_summary="Why crystalline solids lock electrons behind forbidden energy gaps and how single photons kick electrons free only above cutoff frequency.",
            order_idx=7,
            pillar="frontier_c",
            lesson_id="les_univ_semiconductor_photoelectric",
            title="E&M & Condensed Matter 7: Band Gaps & Photoelectric Cutoff",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "e_gap", "rhs": "h_planck * c_light / lam_cut", "vars": {"e_gap": "J", "h_planck": "J*s", "c_light": "m/s", "lam_cut": "m"}},
            ],
            intuition=(
                "In an isolated atom electrons sit on sharp energy rungs; pack trillions of silicon atoms into a crystal and rungs smear into filled valence and empty conduction bands separated by band gap E_gap. "
                "A photon shorter than cutoff wavelength lam_cut = h*c/E_gap carries enough single-quantum punch to bridge that band gap instantly."
            ),
            variables=[
                {"symbol": "e_gap", "units": "J", "meaning": "Band gap or metallic work-function energy threshold"},
                {"symbol": "h_planck", "units": "J*s", "meaning": "Planck constant (6.62607015e-34)"},
                {"symbol": "c_light", "units": "m/s", "meaning": "Vacuum light speed (2.99792458e8)"},
                {"symbol": "lam_cut", "units": "m", "meaning": "Longest photon wavelength able to excite carriers"},
            ],
            regime_limits="Single-photon threshold holds cleanly at normal solar/LED intensities; intense ultrafast lasers enable weak multi-photon absorption across sub-gap IR light.",
            derivation_steps=[
                "Combine photon quantum energy E = h*nu with wave identity c = lam * nu => E = h*c/lam.",
                "Require h*c/lam >= e_gap to cross the forbidden gap into conducting states.",
                "Check silicon bandgap 1.12 eV (= 1.794e-19 J) -> cutoff ~1107 nm near-infrared limit of solar cells.",
            ],
            universe_anchor="Determines the exact color of LEDs, maximum Shockley-Queisser solar cell efficiency (~33%), and camera CMOS photon detection limits.",
            worked_example={
                "prompt": "Compute cutoff photon wavelength lam_cut (in m) for a silicon semiconductor bandgap e_gap = 1.7944e-19 J (1.12 eV).",
                "solution_python": (
                    "h = 6.62607015e-34\nc = 2.99792458e8\neg = 1.7944e-19\n"
                    "lam = h * c / eg\nprint(f'ANSWER={lam:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Invert E_gap = h*c / lam_cut cleanly", "latex": r"\color{#38bdf8}{\lambda_{\text{cut}}} = \frac{(6.6261\times 10^{-34}\,\color{#fb7185}{\cancel{\text{J}}}\cdot\color{#c084fc}{\cancel{\text{s}}})(2.9979\times 10^8\,\text{m}/\color{#c084fc}{\cancel{\text{s}}})}{1.7944\times 10^{-19}\,\color{#fb7185}{\cancel{\text{J}}}}"},
                    {"step": 2, "note": "Box near-IR silicon cutoff", "latex": r"\boxed{\color{#4ade80}{\lambda_{\text{cut}} \approx 1.1070 \times 10^{-6}\ \text{m} \quad (1107\ \text{nm})}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_gap_blue_led",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute photon bandgap energy e_gap (in J) emitted by a 4.50e-7 m (450 nm) blue GaN LED.",
                    "hint": "Evaluate h*c / 4.50e-7 in SI.",
                    "common_pitfall": "Plugging 450 without 1e-9 meters factor.",
                    "explanation": "E_gap = 6.626e-34 * 2.998e8 / 4.5e-7 = 4.414e-19 J (~2.76 eV).",
                    "solution_python": "e = 6.62607015e-34 * 2.99792458e8 / 4.50e-7\nprint(f'ANSWER={e:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute h*c / lambda canceling m and s", "latex": r"\color{#38bdf8}{E_{\text{gap}}} = \frac{1.98645\times 10^{-25}\,\text{J}\cdot\color{#fb7185}{\cancel{\text{m}}}}{4.50\times 10^{-7}\,\color{#fb7185}{\cancel{\text{m}}}}"},
                        {"step": 2, "note": "Box Joules", "latex": r"\boxed{\color{#4ade80}{E_{\text{gap}} \approx 4.4143 \times 10^{-19}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_univ_conc_solar_loss",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Explain why a single-junction silicon solar cell wastes energy from photons BOTH below E_gap and far above E_gap.",
                    "hint": "Compare sub-bandgap transmission with thermal relaxation down to band edge.",
                    "common_pitfall": "Thinking higher-energy blue photons convert 100% into voltage.",
                    "explanation": "Sub-gap infrared photons fail to excite electrons across the bandgap and pass straight through, while excess energy above E_gap from ultraviolet photons rapidly thermalizes into lattice heat before extraction.",
                    "scratch_steps": [
                        {"step": 1, "note": "Two loss channels bracket optimal E_gap (~1.1-1.4 eV)", "latex": r"h\nu < E_{\text{gap}} \Rightarrow \text{transmitted}, \quad h\nu \gg E_{\text{gap}} \Rightarrow \text{phonon heat}"},
                        {"step": 2, "note": "Shockley-Queisser limit ~33% emerges", "latex": r"\boxed{\color{#4ade80}{\text{Usable work } \approx E_{\text{gap}}\ \text{per absorbed photon}}}"},
                    ],
                },
            ],
        ),
        # --- Part VIII (part_num=9): Quantum Mechanics, Atoms & Nuclear Physics ---
        _chap(
            chapter_id="ch_univ_heisenberg_uncertainty",
            part_num=9,
            slug="heisenberg-uncertainty-principle",
            chapter_title="Heisenberg Position-Momentum Uncertainty Bound (dx * dp >= hbar / 2)",
            chapter_summary="Why localizing any quantum wave packet into tighter space necessarily broadens its spatial frequencies and zero-point momentum.",
            order_idx=3,
            pillar="frontier_a",
            lesson_id="les_univ_heisenberg_uncertainty",
            title="Quantum 3: Heisenberg Position-Momentum Uncertainty",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "dp_min", "rhs": "hbar / (2 * dx_m)", "vars": {"dp_min": "kg*m/s", "hbar": "J*s", "dx_m": "m"}},
            ],
            intuition=(
                "A wave packet is built by adding plane waves of different momenta; squeezing it into a tiny box dx requires mixing a huge range of wavelengths (dp ~ hbar/dx). "
                "Uncertainty is NOT clumsy measurement equipment—it is an exact Fourier theorem built into matter waves themselves."
            ),
            variables=[
                {"symbol": "dp_min", "units": "kg*m/s", "meaning": "Minimum momentum standard deviation"},
                {"symbol": "hbar", "units": "J*s", "meaning": "Reduced Planck constant (1.054571817e-34)"},
                {"symbol": "dx_m", "units": "m", "meaning": "Position localization standard deviation"},
            ],
            regime_limits="Exact universal Cauchy-Schwarz operator inequality [x, p] = i*hbar; Gaussian wave packets saturate the lower equality hbar/2.",
            derivation_steps=[
                "Apply Robertson-Schrodinger inequality sigma_A*sigma_B >= |(1/2i)<[A,B]>| to canonical commutator [x, p] = i*hbar.",
                "Obtain strict lower bound dx_m * dp_min >= hbar / 2 cleanly.",
                "Check J*s / m = (kg*m^2/s^2)*s / m = kg*m/s momentum units and macroscopic limit hbar -> 0 recovers exact classical phase space.",
            ],
            universe_anchor="Explains why electrons never collapse into atomic nuclei, drives white-dwarf electron degeneracy pressure against gravity, and sets quantum optical squeezed-state limits.",
            worked_example={
                "prompt": "Find minimum momentum spread dp_min (in kg*m/s) for an electron localized within dx_m = 5.0e-11 m (Bohr atom scale).",
                "solution_python": (
                    "hbar = 1.054571817e-34\ndp = hbar / (2.0 * 5.0e-11)\n"
                    "print(f'ANSWER={dp:.6e} UNIT=kg*m/s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute hbar / (2*dx) expanding J*s = kg*m^2/s", "latex": r"\color{#38bdf8}{\Delta p_{\min}} = \frac{1.0546\times 10^{-34}\,\text{kg}\cdot\text{m}^2/\text{s}}{2(5.0\times 10^{-11}\,\color{#fb7185}{\cancel{\text{m}}})}"},
                    {"step": 2, "note": "Box minimum momentum spread", "latex": r"\boxed{\color{#4ade80}{\Delta p_{\min} \approx 1.0546 \times 10^{-24}\ \text{kg}\cdot\text{m/s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_heis_proton",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Confine a nucleon inside a nucleus radius dx_m = 2.0e-15 m. Compute minimum momentum spread dp_min (in kg*m/s).",
                    "hint": "Evaluate hbar / (2 * 2.0e-15).",
                    "common_pitfall": "Using h instead of reduced hbar = h/(2*pi), or dropping factor 2 in denominator.",
                    "explanation": "Squeezing to femtometer scale forces huge momentum spread 2.636e-20 kg*m/s (~MeV kinetic energies inside nuclei).",
                    "solution_python": "dp = 1.054571817e-34 / (2.0 * 2.0e-15)\nprint(f'ANSWER={dp:.6e} UNIT=kg*m/s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute nuclear dx = 2e-15 m", "latex": r"\Delta p_{\min} = \frac{1.0546\times 10^{-34}}{4.0\times 10^{-15}}\,\text{kg}\cdot\text{m/s}"},
                        {"step": 2, "note": "Box nucleon momentum", "latex": r"\boxed{\color{#4ade80}{\Delta p_{\min} \approx 2.6364 \times 10^{-20}\ \text{kg}\cdot\text{m/s}}}"},
                    ],
                },
                {
                    "id": "prob_univ_heis_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Explain physically why an electron inside a hydrogen atom cannot simply spiral into the proton to minimize electrostatic energy.",
                    "hint": "Balance electrostatic attraction -k*e^2/r against Heisenberg confinement kinetic energy p^2/(2*m) ~ hbar^2/(2*m*r^2).",
                    "common_pitfall": "Saying the proton repels the electron classically.",
                    "explanation": "Compressing radius r shrinks potential energy like -1/r, yet Heisenberg uncertainty forces confinement momentum p ~ hbar/r so kinetic energy blows up faster as +1/r^2, stabilizing equilibrium cleanly at Bohr radius a_0.",
                    "scratch_steps": [
                        {"step": 1, "note": "Minimize total atomic energy E(r) = T_kin + U_elec", "latex": r"E(r) \sim \frac{\hbar^2}{2 m r^2} - \frac{k_e e^2}{r}"},
                        {"step": 2, "note": "Kinetic 1/r^2 barrier stops collapse cleanly", "latex": r"\boxed{\color{#4ade80}{r_{\min} = a_0 \approx 5.29\times 10^{-11}\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_bohr_rydberg",
            part_num=9,
            slug="hydrogen-bohr-rydberg-spectra",
            chapter_title="Hydrogen Atom Bohr Radius & Rydberg Spectral Energy Transitions",
            chapter_summary="Quantized orbital standing waves fix hydrogen's atomic size and discrete rainbow emission barcode lines.",
            order_idx=4,
            pillar="frontier_a",
            lesson_id="les_univ_bohr_rydberg",
            title="Quantum 4: Hydrogen Bohr Radius & Rydberg Spectra",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "dE_trans", "rhs": "E_ryd * (1 / n_low**2 - 1 / n_high**2)", "vars": {"dE_trans": "J", "E_ryd": "J", "n_low": "1", "n_high": "1"}},
            ],
            intuition=(
                "An electron orbiting a proton must wrap an exact integer number n of de Broglie waves around its circumference to avoid destructive self-cancellation. "
                "Allowed energies therefore lock onto quantized ladders E_n = -13.6 eV / n^2, producing razor-sharp optical photon spectral fingerprints used across all astronomy."
            ),
            variables=[
                {"symbol": "dE_trans", "units": "J", "meaning": "Photon energy emitted in transition n_high -> n_low"},
                {"symbol": "E_ryd", "units": "J", "meaning": "Hydrogen ground-state Rydberg binding energy (2.17987e-18 J)"},
                {"symbol": "n_low", "units": "1", "meaning": "Lower principal quantum number"},
                {"symbol": "n_high", "units": "1", "meaning": "Upper principal quantum number (n_high > n_low)"},
            ],
            regime_limits="Exact non-relativistic hydrogen energy ladder ignoring small fine-structure relativistic spin-orbit and Lamb quantum corrections (~10^-4 fractional).",
            derivation_steps=[
                "Enforce standing-wave angular momentum quantization m*v*r = n*hbar alongside Coulomb centripetal balance m*v^2/r = k_e*e^2/r^2.",
                "Solve ground-state Bohr radius a_0 = hbar^2 / (m_e*k_e*e^2) = 5.2918e-11 m and energy E_ryd = k_e*e^2/(2*a_0) = 2.17987e-18 J.",
                "Subtract upper minus lower level energies to emit photon dE_trans = E_ryd*(1/n_low^2 - 1/n_high^2).",
            ],
            universe_anchor="Hydrogen Lyman-alpha and H-alpha (n=3 -> n=2, 656 nm red) spectral lines measure cosmological galaxy redshifts back to cosmic dawn.",
            worked_example={
                "prompt": "Compute H-alpha emission photon energy dE_trans (in J) when hydrogen drops from n_high = 3 to n_low = 2 (E_ryd = 2.17987e-18 J).",
                "solution_python": (
                    "E_ryd = 2.17987236e-18\n"
                    "dE = E_ryd * (1.0/4.0 - 1.0/9.0)\n"
                    "print(f'ANSWER={dE:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute fraction 1/4 - 1/9 = 5/36", "latex": r"\color{#38bdf8}{\Delta E} = E_{\text{Ryd}}\left(\frac{1}{2^2} - \frac{1}{3^2}\right) = E_{\text{Ryd}} \cdot \frac{5}{36}"},
                    {"step": 2, "note": "Box red H-alpha photon Joules", "latex": r"\boxed{\color{#4ade80}{\Delta E \approx 3.0276 \times 10^{-19}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_lyman_alpha",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute Lyman-alpha UV photon energy dE_trans (in J) for n_high = 2 -> n_low = 1 (E_ryd = 2.179872e-18 J).",
                    "hint": "Notice factor (1/1 - 1/4) = 3/4.",
                    "common_pitfall": "Multiplying by 1/2 instead of 1/2^2 = 1/4.",
                    "explanation": "(3/4) * 2.179872e-18 J = 1.6349e-18 J (10.2 eV, 121.6 nm UV).",
                    "solution_python": "dE = 2.17987236e-18 * (1.0 - 0.25)\nprint(f'ANSWER={dE:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate (1/1^2 - 1/2^2) = 0.75", "latex": r"\Delta E = (2.1799\times 10^{-18}\,\text{J})\,(0.75)"},
                        {"step": 2, "note": "Box UV photon energy", "latex": r"\boxed{\color{#4ade80}{\Delta E \approx 1.6349 \times 10^{-18}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_univ_sym_bohr_ratio",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "In the Bohr model, orbital radii scale as r_n = a_0 * n^2. Express the ratio r_n / a_0 for quantum level n in SymPy.",
                    "hint": "Enter n**2.",
                    "common_pitfall": "Entering 1/n**2 (which scales energy magnitude, whereas radius grows outward as n^2).",
                    "explanation": "Angular momentum n*hbar alongside Coulomb attraction yields orbital radius r_n = a_0 * n**2.",
                    "expected_expr": "n**2",
                    "scratch_steps": [
                        {"step": 1, "note": "Balance mvr = n*hbar and mv^2/r = ke^2/r^2 -> r proportional to n^2", "latex": r"\color{#38bdf8}{r_n} = a_0\,n^2 \implies \frac{r_n}{a_0} = n^2"},
                        {"step": 2, "note": "Box quadratic scaling", "latex": r"\boxed{\color{#4ade80}{n^2}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_compton_scattering",
            part_num=9,
            slug="compton-photon-electron-scattering",
            chapter_title="Compton Photon-Electron Scattering Wavelength Shift",
            chapter_summary="Proving light packets carry real particle momentum by watching X-rays recoil to longer wavelengths off free electrons.",
            order_idx=5,
            pillar="frontier_a",
            lesson_id="les_univ_compton_scattering",
            title="Quantum 5: Compton Relativistic Billiards Shift",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "d_lam", "rhs": "(h_planck / (m_e * c_light)) * (1 - cos(theta_rad))", "vars": {"d_lam": "m", "h_planck": "J*s", "m_e": "kg", "c_light": "m/s", "theta_rad": "rad"}},
            ],
            intuition=(
                "Classical light waves would shake an electron at the exact incoming frequency without changing color. "
                "Instead, scattered X-rays emerge slightly redder (longer wavelength) by an exact relativistic momentum-energy collision amount h/(m_e*c) * (1 - cos theta) independent of beam intensity."
            ),
            variables=[
                {"symbol": "d_lam", "units": "m", "meaning": "Scattered minus incoming photon wavelength shift"},
                {"symbol": "h_planck", "units": "J*s", "meaning": "Planck constant (6.62607015e-34)"},
                {"symbol": "m_e", "units": "kg", "meaning": "Electron rest mass (9.1093837e-31)"},
                {"symbol": "c_light", "units": "m/s", "meaning": "Vacuum speed of light (2.99792458e8)"},
                {"symbol": "theta_rad", "units": "rad", "meaning": "Photon deflection scattering angle"},
            ],
            regime_limits="Applies to quasi-free target electrons (photon energy >> atomic binding energy); inverse Compton scattering upshifts photons off hot relativistic electrons.",
            derivation_steps=[
                "Conserve relativistic 4-momentum P_photon + P_e = P'_photon + P'_e with P_photon = (E/c, E/c * n_hat) and E'_e^2 - (p'_e c)^2 = m_e^2 c^4.",
                "Take dot product to eliminate recoil electron momentum and simplify 1/E' - 1/E = (1 - cos theta)/(m_e*c^2).",
                "Convert E = h*c/lambda to recover universal shift d_lam = lam_C*(1 - cos theta) with Compton wavelength lam_C = 2.4263e-12 m.",
            ],
            universe_anchor="Thermal Sunyaev-Zel'dovich inverse-Compton spectral distortion of the CMB maps hot galaxy clusters across billions of light-years.",
            worked_example={
                "prompt": "Find photon wavelength shift d_lam (in m) at backscattering angle theta_rad = pi rad (180 degrees, cos = -1).",
                "solution_python": (
                    "import math\nh = 6.62607015e-34\nme = 9.1093837e-31\nc = 2.99792458e8\n"
                    "dl = (h / (me * c)) * (1.0 - math.cos(math.pi))\nprint(f'ANSWER={dl:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute Compton wavelength lam_C = 2.4263e-12 m and multiply (1 - (-1)) = 2", "latex": r"\color{#38bdf8}{\Delta\lambda} = \frac{h}{m_e c}\,(1 - \cos\pi) = 2\lambda_C"},
                    {"step": 2, "note": "Box maximum backscatter shift", "latex": r"\boxed{\color{#4ade80}{\Delta\lambda \approx 4.8526 \times 10^{-12}\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_compton_90deg",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute Compton wavelength shift d_lam (in m) when an X-ray scatters at 90 degrees (cos(pi/2) = 0).",
                    "hint": "At 90 degrees, (1 - 0) = 1 so d_lam equals the electron Compton wavelength h/(m_e*c).",
                    "common_pitfall": "Multiplying by 2 or forgetting c in denominator of h/(m_e*c).",
                    "explanation": "At 90 degrees, d_lam = h/(m_e*c) = 2.4263e-12 m.",
                    "solution_python": "dl = 6.62607015e-34 / (9.1093837e-31 * 2.99792458e8)\nprint(f'ANSWER={dl:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel kg and s leaving meters", "latex": r"\lambda_C = \frac{6.6261\times 10^{-34}\,\text{J}\cdot\text{s}}{(9.1094\times 10^{-31}\,\text{kg})(2.9979\times 10^8\,\text{m/s})}"},
                        {"step": 2, "note": "Box Compton wavelength", "latex": r"\boxed{\color{#4ade80}{\Delta\lambda \approx 2.4263 \times 10^{-12}\ \text{m}}}"},
                    ],
                },
                {
                    "id": "prob_univ_compton_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why is fractional wavelength change tiny for visible light scattering off electrons compared with hard X-rays?",
                    "hint": "Compare absolute shift d_lam (~2.4 pm) to visible wavelength (~500 nm) vs X-ray wavelength (~50 pm).",
                    "common_pitfall": "Thinking d_lam depends on initial wavelength lambda (Compton shift is independent of lambda!).",
                    "explanation": "Compton shift d_lam depends solely on scattering angle and electron mass (~2.4e-12 m), which is negligible (~0.0005%) compared to a 500 nm visible wave yet massive relative to a 20 pm X-ray.",
                    "scratch_steps": [
                        {"step": 1, "note": "d_lam is fixed ~2.43 pm regardless of incoming wavelength", "latex": r"\frac{\Delta\lambda}{\lambda_{\text{vis}}} \sim \frac{2.4\ \text{pm}}{500{,}000\ \text{pm}} \ll \frac{\Delta\lambda}{\lambda_X}"},
                        {"step": 2, "note": "Fractional shift grows at short X-ray/gamma wavelengths", "latex": r"\boxed{\color{#4ade80}{\text{Constant } \Delta\lambda,\ \text{large fractional shift at high energy}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_nuclear_binding",
            part_num=9,
            slug="nuclear-binding-curve-q-value",
            chapter_title="Nuclear Binding Energy Curve, Iron-56 Peak & Fusion vs Fission Q-Value",
            chapter_summary="Why fusing light nuclei below iron and splitting heavy actinides above iron both convert lost nuclear mass directly into starlight.",
            order_idx=6,
            pillar="frontier_b",
            lesson_id="les_univ_nuclear_binding",
            title="Nuclear 6: Binding Mass Defect & Reaction Q-Value",
            level="undergrad",
            source_refs=["eq_mass_energy"],
            equations=[
                {"lhs": "Q_nuc", "rhs": "dm_defect * c_light**2", "vars": {"Q_nuc": "J", "dm_defect": "kg", "c_light": "m/s"}},
            ],
            intuition=(
                "A bound atomic nucleus actually weighs LESS than its separate protons and neutrons summed alone; that missing mass defect delta_m escaped as binding energy E = dm*c^2. "
                "Because Iron/Nickel-62 sits at maximum binding stability per nucleon, moving uphill from either Hydrogen fusion or Uranium fission releases energy."
            ),
            variables=[
                {"symbol": "Q_nuc", "units": "J", "meaning": "Exothermic nuclear reaction Q-value energy release"},
                {"symbol": "dm_defect", "units": "kg", "meaning": "Initial minus final total rest mass defect"},
                {"symbol": "c_light", "units": "m/s", "meaning": "Vacuum speed of light (2.99792458e8)"},
            ],
            regime_limits="Requires overcoming Coulomb electrostatic repulsion barrier via quantum tunneling at megakelvin stellar cores or thermal neutron capture.",
            derivation_steps=[
                "Compare reactant rest mass sum minus product rest mass sum: dm_defect = sum(M_reactants) - sum(M_products).",
                "Multiply by c^2 = 8.98755e16 m^2/s^2 so tiny 0.7% hydrogen-to-helium fusion mass loss releases ~6.3e14 J/kg.",
                "Verify iron-peak minimum enthalpy implies exothermic fusion halts cleanly at iron cores in massive stars.",
            ],
            universe_anchor="Powers the Sun (~600 million tons of hydrogen fused per second), core-collapse supernovae when iron cores run out of exothermic reactions, and clean nuclear reactors.",
            worked_example={
                "prompt": "Compute D-T fusion energy Q_nuc (in J) per reaction where mass defect dm_defect = 3.133e-29 kg (0.01888 u).",
                "solution_python": (
                    "dm = 3.133e-29\nc = 2.99792458e8\nQ = dm * (c ** 2)\n"
                    "print(f'ANSWER={Q:.6e} UNIT=J')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Multiply mass defect by c^2 = 8.98755e16 m^2/s^2", "latex": r"\color{#38bdf8}{Q_{\text{nuc}}} = (3.133\times 10^{-29}\,\text{kg})(8.9876\times 10^{16}\,\text{m}^2/\text{s}^2)"},
                    {"step": 2, "note": "Box reaction energy (~17.6 MeV)", "latex": r"\boxed{\color{#4ade80}{Q_{\text{nuc}} \approx 2.8158 \times 10^{-12}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_nuc_solar_ton",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Converting dm_defect = 1.0 kg of hydrogen mass deficit cleanly into energy yields how many Joules Q_nuc?",
                    "hint": "Compute 1.0 * c^2.",
                    "common_pitfall": "Forgetting to square c = 2.9979e8 m/s.",
                    "explanation": "E = 1.0 * c^2 = 8.98755e16 J — matching global electricity consumption for hours per kilogram converted.",
                    "solution_python": "Q = 1.0 * (2.99792458e8 ** 2)\nprint(f'ANSWER={Q:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Square speed of light c^2", "latex": r"Q = 1.0\,\text{kg}\cdot(2.9979\times 10^8\,\text{m/s})^2"},
                        {"step": 2, "note": "Box relativistic mass energy", "latex": r"\boxed{\color{#4ade80}{Q \approx 8.9876 \times 10^{16}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_univ_nuc_iron_peak",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does an aging massive star's iron core collapse cataclysmically into a supernova once silicon burning finishes producing Iron-56?",
                    "hint": "Check whether fusing iron absorbs energy (endothermic) instead of releasing heat to hold up gravity.",
                    "common_pitfall": "Saying iron is simply too heavy without referencing binding-energy peak stability.",
                    "explanation": "Because Iron/Nickel sits at the peak binding energy per nucleon, fusing iron absorbs rather than releases thermal energy, robbing the core of pressure support against gravity.",
                    "scratch_steps": [
                        {"step": 1, "note": "Beyond Fe-56/Ni-62, nuclear binding per nucleon drops", "latex": r"\text{Fusion }(A < 56) \Rightarrow \Delta E > 0, \quad \text{Fusion }(A \ge 56) \Rightarrow \Delta E < 0"},
                        {"step": 2, "note": "Heat stops; gravitational collapse ensues", "latex": r"\boxed{\color{#4ade80}{\text{Iron cannot burn exothermically}}}"},
                    ],
                },
            ],
        ),
        # --- Part IX (part_num=10): Stars, Galaxies & Compact Objects ---
        _chap(
            chapter_id="ch_univ_eddington_luminosity",
            part_num=10,
            slug="eddington-radiative-luminosity-ceiling",
            chapter_title="Eddington Radiative Luminosity Ceiling for Accreting Stars and Quasars",
            chapter_summary="Maximum radiative power any spherical star or quasar can emit before photon radiation pressure blows its own gas envelope outward.",
            order_idx=3,
            pillar="frontier_a",
            lesson_id="les_univ_eddington_luminosity",
            title="Astrophysics 3: Eddington Radiative Ceiling",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "L_edd", "rhs": "4 * pi * G * M_star * m_p * c_light / sigma_T", "vars": {"L_edd": "W", "G": "m^3/(kg*s^2)", "M_star": "kg", "m_p": "kg", "c_light": "m/s", "sigma_T": "m^2"}},
            ],
            intuition=(
                "Even light pushes matter via Thomson scattering off free electrons bound electrostatically to protons. "
                "When outward radiation force on ionized gas matches inward gravitational pull G*M*m_p/r^2, luminosity hits an exact mass-proportional speed limit — the Eddington ceiling."
            ),
            variables=[
                {"symbol": "L_edd", "units": "W", "meaning": "Eddington critical maximum radiative luminosity"},
                {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton gravitational constant (6.67430e-11)"},
                {"symbol": "M_star", "units": "kg", "meaning": "Central star or black-hole mass"},
                {"symbol": "m_p", "units": "kg", "meaning": "Proton mass per ion-electron pair (1.67262e-27)"},
                {"symbol": "c_light", "units": "m/s", "meaning": "Vacuum light speed (2.99792458e8)"},
                {"symbol": "sigma_T", "units": "m^2", "meaning": "Thomson electron scattering cross section (6.65246e-29)"},
            ],
            regime_limits="Assumes steady spherical symmetry in fully ionized pure hydrogen; dusty neutral gas, magnetic channels, or disk beaming can temporarily exceed spherical L_edd locally.",
            derivation_steps=[
                "Equate outward radiation force (L*sigma_T)/(4*pi*r^2*c) on one electron-proton pair to inward gravity G*M*m_p/r^2.",
                "Notice spherical 1/r^2 dilution cancels cleanly on both sides! Solve directly for L_edd.",
                "Check SI dimensions: (m^3/kg/s^2)*kg*kg*(m/s)/m^2 = kg*m^2/s^3 = W cleanly.",
            ],
            universe_anchor="Directly sets the ~120 solar-mass upper ceiling for stable stars and limits how rapidly JWST's early supermassive black holes can accrete gas.",
            worked_example={
                "prompt": "Compute Eddington luminosity L_edd (in W) for a 1.0 M_sun star (M_sun = 1.98847e30 kg).",
                "solution_python": (
                    "import math\nG = 6.67430e-11\nM = 1.98847e30\nmp = 1.6726219e-27\nc = 2.99792458e8\nsig = 6.6524587e-29\n"
                    "L = 4.0 * math.pi * G * M * mp * c / sig\nprint(f'ANSWER={L:.6e} UNIT=W')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel 1/r^2 geometry; divide by Thomson cross section m^2", "latex": r"\color{#38bdf8}{L_{\text{Edd}}} = \frac{4\pi G M_\odot m_p c}{\sigma_T}"},
                    {"step": 2, "note": "Box solar Eddington limit (~32,000 L_sun)", "latex": r"\boxed{\color{#4ade80}{L_{\text{Edd}} \approx 1.257 \times 10^{31}\ \text{W}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_edd_quasar",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A distant JWST quasar radiates at its Eddington ceiling with black hole mass 1.0e8 M_sun (1.98847e38 kg). Find L_edd in Watts.",
                    "hint": "Scale solar Eddington value cleanly by factor 1.0e8.",
                    "common_pitfall": "Thinking 10^8 solar masses scales nonlinearly instead of directly linearly in M.",
                    "explanation": "L_edd is strictly proportional to M, giving 1.257e39 W (~3.28e12 solar luminosities).",
                    "solution_python": (
                        "import math\nG = 6.67430e-11\nM = 1.98847e38\nmp = 1.6726219e-27\nc = 2.99792458e8\nsig = 6.6524587e-29\n"
                        "L = 4.0 * math.pi * G * M * mp * c / sig\nprint(f'ANSWER={L:.6e} UNIT=W')\n"
                    ),
                    "scratch_steps": [
                        {"step": 1, "note": "Linear mass scaling M_q = 10^8 M_sun", "latex": r"\color{#38bdf8}{L_{\text{Edd}}} = 10^8 \cdot (1.257\times 10^{31}\,\text{W})"},
                        {"step": 2, "note": "Box quasar power", "latex": r"\boxed{\color{#4ade80}{L_{\text{Edd}} \approx 1.257 \times 10^{39}\ \text{W}}}"},
                    ],
                },
                {
                    "id": "prob_univ_edd_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does the spherical Eddington luminosity ceiling NOT depend on distance r from the black hole?",
                    "hint": "Compare the 1/r^2 decay of flux against the 1/r^2 decay of gravity.",
                    "common_pitfall": "Expecting outer gas shells to blow away easier than inner shells.",
                    "explanation": "Both outward photon flux L/(4*pi*r^2) and inward Newtonian gravity G*M*m_p/r^2 drop radially as 1/r^2, so radius cancels identically at every shell.",
                    "scratch_steps": [
                        {"step": 1, "note": "Divide both inverse-square forces -> r^2 cancels", "latex": r"\frac{L \sigma_T}{4\pi \color{#fb7185}{\cancel{r^2}} c} = \frac{G M m_p}{\color{#fb7185}{\cancel{r^2}}}"},
                        {"step": 2, "note": "Mass alone sets global ceiling", "latex": r"\boxed{\color{#4ade80}{L_{\text{Edd}} \propto M\ \text{(independent of radius)}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_stellar_mass_lum",
            part_num=10,
            slug="main-sequence-mass-luminosity-lifespan",
            chapter_title="Stellar Main-Sequence Mass-Luminosity Law (L ~ M^3.5) & Stellar Lifespan",
            chapter_summary="Why massive blue stars burn their huge hydrogen reservoirs catastrophically fast and die in millions of years while red dwarfs live trillions.",
            order_idx=4,
            pillar="frontier_b",
            lesson_id="les_univ_stellar_mass_lum",
            title="Astrophysics 4: Mass-Luminosity & Stellar Lifespans",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "t_life", "rhs": "t_sun * (M_star / M_sun)**(-2.5)", "vars": {"t_life": "s", "t_sun": "s", "M_star": "kg", "M_sun": "kg"}},
            ],
            intuition=(
                "A star ten times heavier than the Sun starts with 10x more fuel, yet crushing central gravity forces radiative luminosity roughly 3,000x brighter (L ~ M^3.5). "
                "Dividing fuel reserve ~M by burn rate ~M^3.5 yields lifespan ~ M^-2.5: massive stars live fast and die young."
            ),
            variables=[
                {"symbol": "t_life", "units": "s", "meaning": "Main-sequence core hydrogen fusion lifetime"},
                {"symbol": "t_sun", "units": "s", "meaning": "Solar main-sequence lifetime (~3.1558e17 s = 10 Gyr)"},
                {"symbol": "M_star", "units": "kg", "meaning": "Stellar mass"},
                {"symbol": "M_sun", "units": "kg", "meaning": "Solar mass (1.98847e30 kg)"},
            ],
            regime_limits="Power exponent ~3.5 holds best from 0.5 to 20 solar masses; extreme supergiants approach radiation-pressure L ~ M^1 linear Eddington scaling.",
            derivation_steps=[
                "Hydrostatic balance sets central pressure P ~ G*M^2/R^4 and temperature kT ~ G*M*m_p/R.",
                "Photon diffusion radiative transfer L ~ R^4 * T^4 / (kappa * M) eliminates R to yield L ~ M^3.5 (~3 for pure Thomson opacity).",
                "Lifetime t ~ Fuel / Luminosity ~ M / M^3.5 = M^-2.5 cleanly.",
            ],
            universe_anchor="Explains why red dwarfs (0.1 M_sun) remain stably habitable for over a trillion years while 15 M_sun O-stars explode as supernovae inside ~12 million years.",
            worked_example={
                "prompt": "Find main-sequence lifetime t_life (in s) of a 4.0 M_sun blue star given t_sun = 3.1558e17 s (10 billion yr).",
                "solution_python": "t = 3.1558e17 * (4.0 ** (-2.5))\nprint(f'ANSWER={t:.6e} UNIT=s')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Evaluate 4^(-2.5) = 1 / 32 cleanly", "latex": r"\color{#38bdf8}{t_{\text{life}}} = (3.1558\times 10^{17}\,\text{s})\cdot \frac{1}{4^{5/2}} = \frac{3.1558\times 10^{17}}{32}\,\text{s}"},
                    {"step": 2, "note": "Box shortened lifetime (~312 Myr)", "latex": r"\boxed{\color{#4ade80}{t_{\text{life}} \approx 9.8619 \times 10^{15}\ \text{s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_ms_10msun",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Estimate lifetime t_life (in s) of a 10.0 M_sun star using t_sun = 3.1558e17 s.",
                    "hint": "10^(-2.5) = 1 / (100 * sqrt(10)) = 0.00316228.",
                    "common_pitfall": "Scaling as M^-1 instead of M^-2.5.",
                    "explanation": "10^-2.5 ~ 3.162e-3 shortens life by 316x down to ~9.98e14 s (~31.6 Myr).",
                    "solution_python": "t = 3.1558e17 * (10.0 ** (-2.5))\nprint(f'ANSWER={t:.6e} UNIT=s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 10^-2.5 = 0.0031623", "latex": r"t = 3.1558\times 10^{17}\,\text{s} \times 3.1623\times 10^{-3}"},
                        {"step": 2, "note": "Box lifetime seconds", "latex": r"\boxed{\color{#4ade80}{t_{\text{life}} \approx 9.9795 \times 10^{14}\ \text{s}}}"},
                    ],
                },
                {
                    "id": "prob_univ_ms_conc",
                    "problem_type": "conceptual",
                    "difficulty": 1,
                    "prompt": "Why do globular clusters lacking bright blue stars act as cosmic clocks revealing the cluster's minimum age?",
                    "hint": "Connect the main-sequence turnoff mass to lifetime scaling t ~ M^-2.5.",
                    "common_pitfall": "Thinking blue stars never formed instead of burning through hydrogen earlier.",
                    "explanation": "All stars in a cluster form together; any star more massive than the turnoff mass has exhausted its hydrogen fuel per t ~ M^-2.5, directly dating the cluster age.",
                    "scratch_steps": [
                        {"step": 1, "note": "Blue high-M stars leave main sequence earliest", "latex": r"t_{\text{turnoff}} \propto M_{\text{turnoff}}^{-2.5}"},
                        {"step": 2, "note": "Turnoff color directly timestamps age", "latex": r"\boxed{\color{#4ade80}{\text{Cluster Age} \approx t_{\text{life}}(M_{\text{turnoff}})}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_buchdahl_compact",
            part_num=10,
            slug="neutron-star-buchdahl-compactness",
            chapter_title="Neutron Star Buchdahl Compactness Limit (GM / c^2 R < 4/9) & Pulsar Timing",
            chapter_summary="General relativity's absolute stability wall separating the densest neutron stars from mandatory collapse into a black hole.",
            order_idx=5,
            pillar="frontier_b",
            lesson_id="les_univ_buchdahl_compact",
            title="Astrophysics 5: Buchdahl Limit & Compact Stars",
            level="undergrad",
            source_refs=["eq_schwarzschild_radius"],
            equations=[
                {"lhs": "chi_comp", "rhs": "G * M_star / (c_light**2 * R_star)", "vars": {"chi_comp": "1", "G": "m^3/(kg*s^2)", "M_star": "kg", "c_light": "m/s", "R_star": "m"}},
            ],
            intuition=(
                "In Newton's gravity any dense rock can support higher weight by pushing harder; in Einstein's gravity internal pressure ITSELF gravitates. "
                "Buchdahl's theorem proves once dimensionless compactness GM/(c^2 R) crosses 4/9 (~0.4444), central pressure spikes to infinity and NO stable static star can survive."
            ),
            variables=[
                {"symbol": "chi_comp", "units": "1", "meaning": "Dimensionless relativistic compactness ratio GM/(c^2 R)"},
                {"symbol": "G", "units": "m^3/(kg*s^2)", "meaning": "Newton gravitational constant (6.67430e-11)"},
                {"symbol": "M_star", "units": "kg", "meaning": "Compact star mass"},
                {"symbol": "c_light", "units": "m/s", "meaning": "Vacuum speed of light (2.99792458e8)"},
                {"symbol": "R_star", "units": "m", "meaning": "Stellar outer radius"},
            ],
            regime_limits="Assumes spherically symmetric isotropic non-decreasing inward density fluid; real nuclear equations of state (TOV ceiling ~2.2 M_sun) collapse slightly sooner ~chi ~ 0.30.",
            derivation_steps=[
                "Compare stellar radius R_star to Schwarzschild horizon r_s = 2*G*M/c^2 -> compactness chi_comp = r_s / (2 * R_star).",
                "Solve interior Tolman-Oppenheimer-Volkoff pressure gradient dp/dr -> central pressure diverges cleanly at sqrt(1 - 2*chi_comp) = 1/3.",
                "Square both sides: 1 - 2*chi_comp = 1/9 => chi_comp = 4/9 (R_star = 9/8 * r_s) strictly.",
            ],
            universe_anchor="Measured directly by NASA's NICER X-ray pulsar observatory and LIGO GW170817 tidal deformability of 1.4-to-2.1 solar-mass, ~12 km neutron stars.",
            worked_example={
                "prompt": "Compute dimensionless compactness chi_comp of a canonical 1.4 M_sun (2.7839e30 kg) neutron star with radius R_star = 1.2e4 m (12 km).",
                "solution_python": (
                    "G = 6.67430e-11\nM = 2.78386e30\nc = 2.99792458e8\nR = 1.2e4\n"
                    "chi = G * M / ((c ** 2) * R)\nprint(f'ANSWER={chi:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute gravitational length GM/c^2 ~ 2.067 km and divide by 12 km", "latex": r"\color{#38bdf8}{\chi_{\text{comp}}} = \frac{2.067\,\text{km}}{12.0\,\text{km}}"},
                    {"step": 2, "note": "Box dimensionless compactness (< 4/9 = 0.444)", "latex": r"\boxed{\color{#4ade80}{\chi_{\text{comp}} \approx 0.1723}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_buchdahl_rmin",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Find the absolute Buchdahl minimum radius R_min (in m) for a M_star = 2.0 M_sun (3.97694e30 kg) object using GM/(c^2 R_min) = 4/9.",
                    "hint": "Solve R_min = (9/4) * G*M/c^2.",
                    "common_pitfall": "Using 4/9 instead of inverting it to 9/4.",
                    "explanation": "With r_s = 5.907 km, R_min = (9/8)*r_s = (9/4)*GM/c^2 = 6645 m (well below real nuclear radii).",
                    "solution_python": "R = (9.0 / 4.0) * 6.67430e-11 * 3.97694e30 / (2.99792458e8 ** 2)\nprint(f'ANSWER={R:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Invert chi = 4/9 -> R = (9/4)*(GM/c^2)", "latex": r"R_{\min} = \frac{9}{4}\cdot\frac{G M}{c^2}"},
                        {"step": 2, "note": "Box theoretical minimum radius", "latex": r"\boxed{\color{#4ade80}{R_{\min} \approx 6.645 \times 10^3\ \text{m}}}"},
                    ],
                },
                {
                    "id": "prob_univ_buchdahl_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does increasing central pressure inside an ultra-compact star in General Relativity eventually backfire and accelerate collapse?",
                    "hint": "Remember all forms of energy density AND pressure act as gravitational source terms in Einstein's stress-energy tensor.",
                    "common_pitfall": "Assuming mass density alone creates gravity like in Newton's law.",
                    "explanation": "Unlike Newtonian gravity, relativistic pressure appears directly in the stress-energy tensor and gravitates positively, creating a runaway feedback loop past chi = 4/9.",
                    "scratch_steps": [
                        {"step": 1, "note": "Relativistic active gravity density scales with (rho + 3p/c^2)", "latex": r"\text{Higher } p \implies \text{stronger self-gravity } \implies \text{needs even higher } p"},
                        {"step": 2, "note": "Feedback diverges cleanly at R = 9/8 r_s", "latex": r"\boxed{\color{#4ade80}{\chi \ge 4/9 \implies \text{unstoppable collapse}}}"},
                    ],
                },
            ],
        ),
        # --- Part X (part_num=11): Chemistry, Biology & Earth Systems ---
        _chap(
            chapter_id="ch_univ_gibbs_free_energy",
            part_num=11,
            slug="chemical-gibbs-free-energy-equilibrium",
            chapter_title="Chemical Thermodynamics: Gibbs Free Energy (dG = dH - T dS) & Equilibrium",
            chapter_summary="Predicting whether chemical and biological reactions ignite spontaneously by racing enthalpy heat release against entropy disorder.",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_univ_gibbs_free_energy",
            title="Chem & Bio 3: Gibbs Free Energy & Spontaneity",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "dG_mol", "rhs": "dH_mol - T_kel * dS_mol", "vars": {"dG_mol": "J/mol", "dH_mol": "J/mol", "T_kel": "K", "dS_mol": "J/(mol*K)"}},
            ],
            intuition=(
                "Nature constantly plays two desires against each other: reactions like forming tight bonds that release heat (negative dH), yet warming temperatures amplify the universe's push toward higher entropy disorder (positive T*dS). "
                "Gibbs free energy dG = dH - T*dS combines both: whenever dG < 0, total universe entropy rises and the reaction can proceed spontaneously."
            ),
            variables=[
                {"symbol": "dG_mol", "units": "J/mol", "meaning": "Molar Gibbs free energy change (dG < 0 spontaneous)"},
                {"symbol": "dH_mol", "units": "J/mol", "meaning": "Molar enthalpy bond-heat change"},
                {"symbol": "T_kel", "units": "K", "meaning": "Absolute reaction temperature"},
                {"symbol": "dS_mol", "units": "J/(mol*K)", "meaning": "Molar entropy disorder change"},
            ],
            regime_limits="Applies strictly at constant pressure and temperature; kinetics/activation barriers (Arrhenius) can still freeze thermodynamically favorable reactions unless catalyzed.",
            derivation_steps=[
                "Demand total universe entropy dS_total = dS_sys + dS_env >= 0 at constant T, P where heat absorbed by surroundings satisfies dS_env = -dH_sys / T.",
                "Multiply both sides by -T to define dG = -T*dS_total = dH - T*dS <= 0.",
                "Cross-temperature transition dG = 0 identifies exact melting/decomposition threshold T_eq = dH / dS.",
            ],
            universe_anchor="Controls ATP biological cellular hydrolysis (-30.5 kJ/mol powering muscles), ice melting at 273 K, industrial ammonia synthesis, and battery cell voltages.",
            worked_example={
                "prompt": "Find Gibbs free energy dG_mol (in J/mol) at T_kel = 300.0 K when dH_mol = -50000.0 J/mol and dS_mol = -100.0 J/(mol*K).",
                "solution_python": "dg = -50000.0 - 300.0 * (-100.0)\nprint(f'ANSWER={dg:.6e} UNIT=J/mol')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Cancel K in T*dS: K * J/(mol*K) -> J/mol", "latex": r"\color{#38bdf8}{\Delta G} = -50{,}000\,\frac{\text{J}}{\text{mol}} - (300\,\color{#fb7185}{\cancel{\text{K}}})\!\left(-100\,\frac{\text{J}}{\text{mol}\cdot\color{#fb7185}{\cancel{\text{K}}}}\right)"},
                    {"step": 2, "note": "Box negative spontaneous Gibbs change", "latex": r"\boxed{\color{#4ade80}{\Delta G = -2.00 \times 10^4\ \text{J/mol}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_gibbs_teq",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Water ice melts with dH_mol = 6008.0 J/mol and dS_mol = 22.0 J/(mol*K). Compute equilibrium melting temperature T_eq = dH_mol / dS_mol in Kelvin.",
                    "hint": "Set dG_mol = 0 => T_eq = 6008 / 22.",
                    "common_pitfall": "Converting dH to kJ without converting dS.",
                    "explanation": "At dG = 0, T_eq = 6008 / 22 = 273.09 K (0 degrees C cleanly!).",
                    "solution_python": "T = 6008.0 / 22.0\nprint(f'ANSWER={T:.6e} UNIT=K')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel J/mol cleanly leaving Kelvin", "latex": r"T_{\text{eq}} = \frac{6008\,\color{#fb7185}{\cancel{\text{J/mol}}}}{22.0\,\color{#fb7185}{\cancel{\text{J/mol}}}\cdot\text{K}^{-1}}"},
                        {"step": 2, "note": "Box freezing point", "latex": r"\boxed{\color{#4ade80}{T_{\text{eq}} \approx 2.7309 \times 10^2\ \text{K}}}"},
                    ],
                },
                {
                    "id": "prob_univ_gibbs_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Explain why diamond thermodynamics (negative dG converting slowly to graphite) does not make engagement rings crumble today.",
                    "hint": "Distinguish thermodynamic spontaneity (dG < 0) from chemical kinetic activation energy barriers.",
                    "common_pitfall": "Confusing dG < 0 with fast reaction speed.",
                    "explanation": "Thermodynamic dG indicates only equilibrium direction, whereas kinetic activation barriers (Arrhenius exponential factor) hold diamond metastably locked at room temperature.",
                    "scratch_steps": [
                        {"step": 1, "note": "dG controls direction; Ea controls rate", "latex": r"\Delta G < 0\ \text{(favorable)},\quad E_a \gg k_B T \implies \text{metastable rate} \approx 0"},
                        {"step": 2, "note": "Thermodynamics != Kinetics", "latex": r"\boxed{\color{#4ade80}{\text{High kinetic barrier protects metastable state}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_michaelis_menten",
            part_num=11,
            slug="michaelis-menten-enzyme-kinetics",
            chapter_title="Michaelis-Menten Enzyme Saturation Kinetics & Biological Catalysis",
            chapter_summary="Why enzyme catalysis rises linearly when substrates are scarce yet hits an immovable speed ceiling when every active site is occupied.",
            order_idx=4,
            pillar="frontier_c",
            lesson_id="les_univ_michaelis_menten",
            title="Chem & Bio 4: Michaelis-Menten Enzyme Saturation",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "v_rxn", "rhs": "V_max * s_norm / (k_half + s_norm)", "vars": {"v_rxn": "s^-1", "V_max": "s^-1", "s_norm": "1", "k_half": "1"}},
            ],
            intuition=(
                "Imagine tollbooths processing cars: when traffic S is light, cars arrive rarely so throughput rises linearly; once every booth stays busy non-stop, throughput saturates cleanly at V_max. "
                "The Michaelis constant K_m marks the exact concentration where speed reaches half maximum V_max/2."
            ),
            variables=[
                {"symbol": "v_rxn", "units": "s^-1", "meaning": "Normalized catalytic turnover rate per enzyme molecule"},
                {"symbol": "V_max", "units": "s^-1", "meaning": "Maximum saturated turnover rate (k_cat)"},
                {"symbol": "s_norm", "units": "1", "meaning": "Substrate concentration normalized to 1 mM reference"},
                {"symbol": "k_half", "units": "1", "meaning": "Normalized half-saturation Michaelis constant K_m"},
            ],
            regime_limits="Assumes steady-state enzyme-substrate intermediate and single non-cooperative binding pocket; allosteric hemoglobin exhibits steeper sigmoidal Hill curves.",
            derivation_steps=[
                "Apply quasi-steady-state balance k_1*[E]*[S] = (k_{-1} + k_cat)*[ES] with enzyme conservation [E]_0 = [E] + [ES].",
                "Solve bound fraction [ES]/[E]_0 = [S]/(K_m + [S]) defining K_m = (k_{-1} + k_cat)/k_1.",
                "Verify limits: [S] << K_m -> first-order linear (V_max/K_m)*[S]; [S] >> K_m -> zero-order ceiling V_max.",
            ],
            universe_anchor="Universal quantitative law across metabolic enzymes, PCR DNA polymerase kinetics, drug receptor saturation, and ecological Monod microbial growth.",
            worked_example={
                "prompt": "Find catalytic turnover rate v_rxn (in s^-1) at normalized substrate s_norm = 4.0 if k_half = 2.0 and V_max = 150.0 s^-1.",
                "solution_python": "v = 150.0 * 4.0 / (2.0 + 4.0)\nprint(f'ANSWER={v:.6e} UNIT=s^-1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Compute active-site occupancy 4 / (2 + 4) = 2/3", "latex": r"\color{#38bdf8}{v_{\text{rxn}}} = 150.0\,\text{s}^{-1} \cdot \frac{4.0}{2.0 + 4.0}"},
                    {"step": 2, "note": "Box enzyme rate", "latex": r"\boxed{\color{#4ade80}{v_{\text{rxn}} = 100.0\ \text{s}^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_mm_90pct",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "What normalized ratio s_norm / k_half (dimensionless) is needed to achieve 90% of V_max?",
                    "hint": "Solve S/(K + S) = 0.90.",
                    "common_pitfall": "Guessing S = 1.8*K instead of solving 0.9*(K+S) = S.",
                    "explanation": "Solving S = 0.9*K + 0.9*S -> 0.1*S = 0.9*K -> S/K_m = 9.0 (hyperbolic saturation needs 9x K_m just for 90%!).",
                    "solution_python": "ratio = 0.90 / (1.0 - 0.90)\nprint(f'ANSWER={ratio:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Rearrange v/V_max = r/(1+r) = 0.9", "latex": r"0.9(1 + r) = r \implies 0.1\,r = 0.9"},
                        {"step": 2, "note": "Box dimensionless ratio", "latex": r"\boxed{\color{#4ade80}{S / K_m = 9.00}}"},
                    ],
                },
                {
                    "id": "prob_univ_mm_conc",
                    "problem_type": "conceptual",
                    "difficulty": 1,
                    "prompt": "Why does raising enzyme concentration double V_max while leaving Michaelis constant K_m unchanged?",
                    "hint": "Compare intrinsic pocket binding affinity K_m against total enzyme catalyst count [E]_0.",
                    "common_pitfall": "Thinking K_m changes linearly with [E]_0.",
                    "explanation": "K_m reflects intrinsic single-molecule binding and catalysis rates independent of enzyme count, whereas V_max = k_cat*[E]_0 scales directly with the number of active catalytic sites.",
                    "scratch_steps": [
                        {"step": 1, "note": "Inspect definitions of K_m vs V_max", "latex": r"V_{\max} = k_{\text{cat}} [E]_0, \qquad K_m = \frac{k_{-1} + k_{\text{cat}}}{k_1}"},
                        {"step": 2, "note": "Binding affinity independent of enzyme count", "latex": r"\boxed{\color{#4ade80}{V_{\max}\ \text{doubles},\ K_m\ \text{invariant}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_earth_radiative_budget",
            part_num=11,
            slug="earth-radiative-energy-budget-thermostat",
            chapter_title="Earth Radiative Energy Budget, Carbon-Silicate Thermostat & Greenhouse Delta-T",
            chapter_summary="Balancing absorbed solar cross-section sunlight against Stefan-Boltzmann spherical infrared emission across rocky worlds.",
            order_idx=5,
            pillar="frontier_b",
            lesson_id="les_univ_earth_radiative",
            title="Earth & Planets 5: Radiative Balance & Greenhouse Effect",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "T_eq", "rhs": "(S_solar * (1 - alpha_alb) / (4 * sigma_sb))**(1/4)", "vars": {"T_eq": "K", "S_solar": "W/m^2", "alpha_alb": "1", "sigma_sb": "W/(m^2*K^4)"}},
            ],
            intuition=(
                "A planet intercepts incoming sunlight across a flat circular disk shadow pi*R^2, yet radiates infrared warmth outward across its entire spinning sphere 4*pi*R^2 — creating the universal factor 1/4. "
                "Reflective ice/clouds bounce fraction alpha away, giving bare-rock equilibrium T_eq = 255 K while infrared-absorbing greenhouse gases raise Earth's real surface to a liquid-water 288 K."
            ),
            variables=[
                {"symbol": "T_eq", "units": "K", "meaning": "Effective top-of-atmosphere radiative blackbody temperature"},
                {"symbol": "S_solar", "units": "W/m^2", "meaning": "Solar constant irradiance at planet orbit (~1361 W/m^2 at 1 AU)"},
                {"symbol": "alpha_alb", "units": "1", "meaning": "Bond planetary reflectivity albedo (~0.30 for Earth)"},
                {"symbol": "sigma_sb", "units": "W/(m^2*K^4)", "meaning": "Stefan-Boltzmann constant (5.67037e-8)"},
            ],
            regime_limits="Assumes uniform fast-rotating blackbody emission before atmospheric greenhouse infrared opacity layers or geothermal tidal heating.",
            derivation_steps=[
                "Equate absorbed disk power pi*R^2 * S_solar * (1 - alpha_alb) to spherical Stefan-Boltzmann output 4*pi*R^2 * sigma_sb * T_eq^4.",
                "Cancel pi*R^2 identically cleanly leaving factor 1/4 and solve fourth root for T_eq.",
                "Compare Earth T_eq ~ 254.6 K against surface 288 K -> +33 K natural greenhouse warming.",
            ],
            universe_anchor="Explains why Earth stays buffered by carbonate-silicate rain weathering over billions of years while runaway CO2 boiled Venus to 737 K.",
            worked_example={
                "prompt": "Compute Earth's effective bare radiative temperature T_eq (in K) for S_solar = 1361.0 W/m^2 and Bond albedo alpha_alb = 0.30.",
                "solution_python": (
                    "sig = 5.6703744e-8\nT = (1361.0 * (1.0 - 0.30) / (4.0 * sig)) ** 0.25\n"
                    "print(f'ANSWER={T:.6e} UNIT=K')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Evaluate absorbed flux (1361*0.7)/4 = 238.18 W/m^2", "latex": r"\color{#38bdf8}{T_{\text{eq}}} = \left(\frac{238.18\,\color{#fb7185}{\cancel{\text{W/m}^2}}}{5.6704\times 10^{-8}\,\color{#fb7185}{\cancel{\text{W/m}^2}}/\text{K}^4}\right)^{1/4}"},
                    {"step": 2, "note": "Box radiative blackbody temperature", "latex": r"\boxed{\color{#4ade80}{T_{\text{eq}} \approx 2.5458 \times 10^2\ \text{K} \quad (-18.6^\circ\text{C})}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_earth_ice_albedo",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "In a Snowball-Earth glaciation albedo jumps to alpha_alb = 0.60 at S_solar = 1361.0 W/m^2. Compute the colder T_eq in Kelvin.",
                    "hint": "Notice (1 - 0.60) drops absorbed flux from 0.70 down to 0.40.",
                    "common_pitfall": "Multiplying T_eq linearly by 0.40/0.70 instead of raising to the 1/4 power.",
                    "explanation": "Higher reflection lowers radiative equilibrium to 221.3 K, illustrating ice-albedo positive climate feedback.",
                    "solution_python": "T = (1361.0 * 0.40 / (4.0 * 5.6703744e-8)) ** 0.25\nprint(f'ANSWER={T:.6e} UNIT=K')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute fourth root with (1 - 0.60) = 0.40", "latex": r"T_{\text{snow}} = \left(\frac{1361 \times 0.40}{4\sigma_{SB}}\right)^{1/4}"},
                        {"step": 2, "note": "Box snowball temperature", "latex": r"\boxed{\color{#4ade80}{T_{\text{snow}} \approx 2.2127 \times 10^2\ \text{K}}}"},
                    ],
                },
                {
                    "id": "prob_univ_earth_greenhouse_conc",
                    "problem_type": "conceptual",
                    "difficulty": 1,
                    "prompt": "Why does an infrared-absorbing greenhouse atmosphere warm the surface without violating conservation of energy?",
                    "hint": "Notice top-of-atmosphere emission must still match absorbed sunlight while radiating from colder higher altitude.",
                    "common_pitfall": "Thinking greenhouse gases create extra energy inside the atmosphere.",
                    "explanation": "Greenhouse molecules absorb outgoing surface infrared radiation and shift the effective emission layer higher and colder into the troposphere; because temperature drops with altitude, raising the emission altitude raises the underlying surface temperature by ~33 K while top-of-atmosphere energy stays balanced.",
                    "scratch_steps": [
                        {"step": 1, "note": "Emission altitude rises along convective lapse rate while T_top stays T_eq", "latex": r"T_{\text{surface}} \approx T_{\text{eq}} + \Gamma\,z_{\text{emit}} > T_{\text{eq}}"},
                        {"step": 2, "note": "Net TOA flux still zero cleanly", "latex": r"\boxed{\color{#4ade80}{F_{\text{in}} = F_{\text{out}} = \sigma_{SB} T_{\text{eq}}^4}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_dna_eigen_threshold",
            part_num=11,
            slug="dna-replication-fidelity-eigen-threshold",
            chapter_title="DNA Replication Fidelity, Proofreading & Eigen's Error Threshold",
            chapter_summary="Why genomes hit a hard maximum length inverse to per-base copying error rate before hereditary information melts into random mutations.",
            order_idx=6,
            pillar="frontier_c",
            lesson_id="les_univ_dna_eigen_threshold",
            title="Biology & Information 6: Genome Length & Eigen Error Limit",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "n_max_bp", "rhs": "log(s_fit) / mu_err", "vars": {"n_max_bp": "1", "s_fit": "1", "mu_err": "1"}},
            ],
            intuition=(
                "Copying a genetic blueprint of N letters with per-base error mu leaves fraction (1 - mu)^N ~ exp(-mu*N) completely uncorrupted. "
                "Eigen proved that unless selection advantage ln(s_fit) beats copying decay mu*N, exact replication melts away cleanly — limiting RNA viruses to ~10 kb while proofreading DNA reaches billions."
            ),
            variables=[
                {"symbol": "n_max_bp", "units": "1", "meaning": "Maximum sustainable genome length in base pairs"},
                {"symbol": "s_fit", "units": "1", "meaning": "Master-sequence replication fitness advantage (> 1)"},
                {"symbol": "mu_err", "units": "1", "meaning": "Mutation error probability per copied nucleotide"},
            ],
            regime_limits="Assumes steady asexual single-sequence fitness peak; horizontal gene exchange, diploid recombination, and DNA repair enzymes shift effective fidelity upward.",
            derivation_steps=[
                "Probability of zero copying errors across length N is Q = (1 - mu_err)^N ~ exp(-mu_err * N) for small mu_err.",
                "Quasispecies selection requires master offspring rate s_fit * Q > 1 => exp(ln(s_fit) - mu_err * N) > 1.",
                "Take natural logs cleanly: n_max_bp = ln(s_fit) / mu_err (roughly 1 / mu_err for order-one advantage).",
            ],
            universe_anchor="Explains why error-prone RNA viruses (mu ~ 1e-4) never exceed ~30,000 bases (like coronaviruses with rare proofreading), whereas bacteria/eukaryotes add exonuclease repair (mu ~ 1e-9) enabling complex organisms.",
            worked_example={
                "prompt": "Find maximum genome size n_max_bp (in bases) for viral error rate mu_err = 1.0e-4 per base and master fitness ratio s_fit = e (ln s_fit = 1.0).",
                "solution_python": "import math\nn = math.log(math.e) / 1.0e-4\nprint(f'ANSWER={n:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Compute ln(e) / mu_err = 1 / 1e-4", "latex": r"\color{#38bdf8}{N_{\max}} = \frac{\ln(e)}{1.0\times 10^{-4}} = \frac{1.0}{10^{-4}}"},
                    {"step": 2, "note": "Box 10,000 base RNA ceiling", "latex": r"\boxed{\color{#4ade80}{N_{\max} = 1.00 \times 10^4\ \text{bases}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_eigen_euk",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Proofreading drops DNA copying error to mu_err = 1.0e-9 per base with s_fit = 2.7182818 (ln s = 1). What genome length n_max_bp becomes sustainable?",
                    "hint": "Invert 1.0 / 1.0e-9.",
                    "common_pitfall": "Miscounting powers of 10 in 1 / 1e-9.",
                    "explanation": "Cutting per-base errors 100,000x unlocks 10^9-base multicellular genomes safely below Eigen's error catastrophe.",
                    "solution_python": "n = 1.0 / 1.0e-9\nprint(f'ANSWER={n:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Invert error probability 10^-9", "latex": r"N_{\max} = \frac{1}{1.0\times 10^{-9}}"},
                        {"step": 2, "note": "Box gigabase threshold", "latex": r"\boxed{\color{#4ade80}{N_{\max} = 1.00 \times 10^9\ \text{bases}}}"},
                    ],
                },
                {
                    "id": "prob_univ_eigen_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why do lethal-mutagenesis antiviral drugs kill fast-mutating RNA viruses by INCREASING their mutation rate slightly?",
                    "hint": "Compare viral genome size N against a shrunken Eigen ceiling ln(s)/mu.",
                    "common_pitfall": "Assuming more mutations only help viruses evolve faster.",
                    "explanation": "RNA viruses already live right near Eigen's error threshold; nudging per-base mutation mu upward drops the maximum copyable genome below N, collapsing genetic identity into error catastrophe.",
                    "scratch_steps": [
                        {"step": 1, "note": "Increasing mu shrinks sustainable length ln(s)/mu below fixed viral genome N", "latex": r"\mu \uparrow \implies \frac{\ln s}{\mu} < N_{\text{virus}}"},
                        {"step": 2, "note": "Population loses functional master sequence", "latex": r"\boxed{\color{#4ade80}{\text{Information melts across error catastrophe}}}"},
                    ],
                },
            ],
        ),
        # --- Part XI (part_num=12): Mathematics of Reality ---
        _chap(
            chapter_id="ch_univ_noether_symmetry",
            part_num=12,
            slug="noether-theorem-symmetries-conservation",
            chapter_title="Noether's Theorem: Continuous Symmetries Produce Exact Conservation Laws",
            chapter_summary="Why invariance of physical laws under time shifts, space shifts, and rotations mathematically enforces energy, momentum, and angular momentum conservation.",
            order_idx=3,
            pillar="math",
            lesson_id="les_univ_noether_symmetry",
            title="Math of Reality 3: Noether's Symmetry-Conservation Theorem",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "L_z", "rhs": "m_mass * r_rad**2 * omega_rot", "vars": {"L_z": "kg*m^2/s", "m_mass": "kg", "r_rad": "m", "omega_rot": "s^-1"}},
            ],
            intuition=(
                "Every fundamental conservation law is actually a hidden statement of symmetry: if today's experiment works identically tomorrow (time translation symmetry), energy MUST stay constant. "
                "Emmy Noether proved in 1918 that every continuous symmetry of the action integral creates an exact conserved current one-to-one."
            ),
            variables=[
                {"symbol": "L_z", "units": "kg*m^2/s", "meaning": "Conserved angular momentum conjugate to rotational angle symmetry"},
                {"symbol": "m_mass", "units": "kg", "meaning": "Orbiting mass"},
                {"symbol": "r_rad", "units": "m", "meaning": "Orbital radial distance"},
                {"symbol": "omega_rot", "units": "s^-1", "meaning": "Angular rotation speed"},
            ],
            regime_limits="Exact for variational Euler-Lagrange systems with continuous Lie symmetry of the action modulo total boundary derivatives; explicit time-dependent external driving breaks time-shift energy conservation.",
            derivation_steps=[
                "Perturb generalized coordinate q_i -> q_i + eps*delta_q inside Lagrangian variation delta L = sum (dL/dq_i)*delta_q + (dL/dq_dot_i)*d/dt(delta_q) = 0.",
                "Substitute Euler-Lagrange motion equation dL/dq_i = d/dt(dL/dq_dot_i) to combine into total derivative d/dt [sum (dL/dq_dot_i)*delta_q] = 0.",
                "When L depends only on radial distance r and angular speed phi_dot (rotational invariance dL/dphi = 0), conjugate momentum L_z = dL/d(phi_dot) = m*r^2*omega stays strictly conserved!",
            ],
            universe_anchor="Forms the unifying dictionary of modern physics: time invariance -> Energy, spatial shift -> Momentum, U(1) phase -> Electric charge, SU(3) -> Color charge.",
            worked_example={
                "prompt": "A contracting ice skater/cloud drops radius from r_1 = 2.0 m (omega_1 = 3.0 s^-1) to r_2 = 1.0 m conserving L_z = m*r^2*omega. Find new angular speed omega_2 (in s^-1).",
                "solution_python": "w2 = 3.0 * ((2.0 / 1.0) ** 2)\nprint(f'ANSWER={w2:.6e} UNIT=s^-1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Conserve m*r_1^2*w_1 = m*r_2^2*w_2 -> cancel mass", "latex": r"\color{#38bdf8}{\omega_2} = \omega_1 \left(\frac{r_1}{r_2}\right)^2 = 3.0\,\text{s}^{-1}\cdot \left(\frac{2.0\,\color{#fb7185}{\cancel{\text{m}}}}{1.0\,\color{#fb7185}{\cancel{\text{m}}}}\right)^2"},
                    {"step": 2, "note": "Box spun-up angular rate", "latex": r"\boxed{\color{#4ade80}{\omega_2 = 12.0\ \text{s}^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_noether_lz",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Calculate conserved angular momentum L_z (in kg*m^2/s) for m_mass = 2.0 kg orbiting at r_rad = 3.0 m with omega_rot = 4.0 s^-1.",
                    "hint": "Compute m * r^2 * omega.",
                    "common_pitfall": "Forgetting to square orbital radius r_rad.",
                    "explanation": "L_z = 2.0 * 9.0 * 4.0 = 72.0 kg*m^2/s.",
                    "solution_python": "L = 2.0 * (3.0 ** 2) * 4.0\nprint(f'ANSWER={L:.6e} UNIT=kg*m^2/s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 2 * 3^2 * 4 cleanly", "latex": r"\color{#38bdf8}{L_z} = (2.0\,\text{kg})(9.0\,\text{m}^2)(4.0\,\text{s}^{-1})"},
                        {"step": 2, "note": "Box angular momentum", "latex": r"\boxed{\color{#4ade80}{L_z = 72.0\ \text{kg}\cdot\text{m}^2/\text{s}}}"},
                    ],
                },
                {
                    "id": "prob_univ_noether_cosmo_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does an expanding cosmological universe fail to conserve global photon energy even while Einstein's equations hold cleanly?",
                    "hint": "Ask whether an expanding FLRW scale factor a(t) possesses time-translation symmetry.",
                    "common_pitfall": "Claiming General Relativity violates energy conservation arbitrarily.",
                    "explanation": "Because the cosmic expansion scale factor a(t) changes explicitly over cosmic time, time-translation invariance is broken globally, so per Noether's theorem global energy isn't conserved as photons redshift.",
                    "scratch_steps": [
                        {"step": 1, "note": "a(t) varies in time -> breaks time symmetry", "latex": r"\frac{\partial g_{\mu\nu}}{\partial t} \neq 0 \implies \text{No global time-Killing vector}"},
                        {"step": 2, "note": "Photons lose energy cleanly via stretching", "latex": r"\boxed{\color{#4ade80}{\lambda \propto a(t),\ E_\gamma \propto a(t)^{-1}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_fourier_bandwidth",
            part_num=12,
            slug="fourier-transform-bandwidth-duality",
            chapter_title="Fourier Space-Frequency Transform & Bandwidth-Time Uncertainty Duality",
            chapter_summary="Unpacking any complicated sound or gravitational wave into pure sine harmonics and proving short pulses demand wide frequency bandwidth.",
            order_idx=4,
            pillar="math",
            lesson_id="les_univ_fourier_bandwidth",
            title="Math of Reality 4: Fourier Spectra & Bandwidth Duality",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "df_min", "rhs": "1 / (4 * pi * dt_pulse)", "vars": {"df_min": "Hz", "dt_pulse": "s"}},
            ],
            intuition=(
                "Every signal lives two dual lives at once: a movie playing across time, or a recipe listing how much of each pure frequency note it contains. "
                "Pinching a pulse into a brief snap dt requires adding high and low frequencies together over bandwidth df >= 1/(4*pi*dt) — the exact classical grandfather of quantum uncertainty."
            ),
            variables=[
                {"symbol": "df_min", "units": "Hz", "meaning": "Minimum frequency bandwidth standard deviation"},
                {"symbol": "dt_pulse", "units": "s", "meaning": "Temporal pulse width standard deviation"},
            ],
            regime_limits="Requires square-integrable L^2 waveforms with well-defined second moments; Gaussian bell-curve pulses minimize the time-bandwidth product strictly at equality.",
            derivation_steps=[
                "Write Fourier pair g_hat(f) = int g(t) * exp(-2*pi*i*f*t) dt mapping sharp peaks in time to wide oscillations in frequency.",
                "Apply Cauchy-Schwarz inequality to inner product of t*g(t) and dg/dt, transforming dg/dt into 2*pi*i*f*g_hat(f) by Parseval's identity.",
                "Recover exact reciprocal bound sigma_f * sigma_t >= 1 / (4*pi) with 1/s = Hz dimensions cleanly.",
            ],
            universe_anchor="Powers LIGO matched-filter chirp templates, JPEG/MP3 spectral compression, MRI slice imaging, and quantum commutator [x, p] = i*hbar via de Broglie p = h*k/(2*pi).",
            worked_example={
                "prompt": "Find minimum frequency bandwidth df_min (in Hz) required to synthesize a Gaussian optical pulse with temporal width dt_pulse = 1.0e-12 s (1 ps).",
                "solution_python": (
                    "import math\ndf = 1.0 / (4.0 * math.pi * 1.0e-12)\n"
                    "print(f'ANSWER={df:.6e} UNIT=Hz')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Invert 4*pi*dt with s^-1 -> Hz", "latex": r"\color{#38bdf8}{\Delta f_{\min}} = \frac{1}{4\pi (1.0\times 10^{-12}\,\text{s})}"},
                    {"step": 2, "note": "Box GHz optical bandwidth", "latex": r"\boxed{\color{#4ade80}{\Delta f_{\min} \approx 7.9577 \times 10^{10}\ \text{Hz} \quad (79.6\ \text{GHz})}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_fourier_ms",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "What minimum bandwidth df_min (in Hz) can form a clean dt_pulse = 1.0e-3 s (1 ms) audio click?",
                    "hint": "Compute 1 / (4*pi * 1.0e-3).",
                    "common_pitfall": "Omitting 4*pi and computing plain 1/dt = 1000 Hz.",
                    "explanation": "Gaussian minimum gives 1/(4*pi*0.001) = 79.58 Hz bandwidth.",
                    "solution_python": "import math\ndf = 1.0 / (4.0 * math.pi * 1.0e-3)\nprint(f'ANSWER={df:.6e} UNIT=Hz')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 1 / (4*pi*0.001 s)", "latex": r"\Delta f_{\min} = \frac{1000\,\text{Hz}}{4\pi}"},
                        {"step": 2, "note": "Box audio bandwidth", "latex": r"\boxed{\color{#4ade80}{\Delta f_{\min} \approx 7.9577 \times 10^1\ \text{Hz}}}"},
                    ],
                },
                {
                    "id": "prob_univ_fourier_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does turning an optical pulse into an ultra-short femtosecond flash automatically blur it into many different rainbow wavelengths?",
                    "hint": "Invoke Fourier wave superposition and time-frequency reciprocity.",
                    "common_pitfall": "Thinking diffraction blurs color rather than finite pulse duration itself requiring wide spectrum.",
                    "explanation": "To make waves cancel destructively everywhere outside a tiny femtosecond window, a broad continuum of frequencies must overlap simultaneously, enforcing df >= 1/(4*pi*dt).",
                    "scratch_steps": [
                        {"step": 1, "note": "Shorter pulse forces destructive cancellation outside dt", "latex": r"\Delta t \to 0 \implies \Delta f \ge \frac{1}{4\pi\,\Delta t} \to \infty"},
                        {"step": 2, "note": "Broad rainbow spectrum unavoidable", "latex": r"\boxed{\color{#4ade80}{\text{Sharp in time } \iff \text{Broad in frequency}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_bayesian_inference",
            part_num=12,
            slug="bayesian-inference-likelihood-evidence",
            chapter_title="Bayesian Inference & Likelihood Evidence Ratio Updating Under Uncertainty",
            chapter_summary="Comparing competing physical models rigorously via posterior odds and penalizing over-parameterized overfitting with BIC.",
            order_idx=5,
            pillar="math",
            lesson_id="les_univ_bayesian_inference",
            title="Math of Reality 5: Bayesian Odds & BIC Model Selection",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "odds_post", "rhs": "odds_prior * K_bayes", "vars": {"odds_post": "1", "odds_prior": "1", "K_bayes": "1"}},
            ],
            intuition=(
                "Scientific experiments rarely prove hypotheses true/false in isolation; they multiply how strongly the evidence favors model M1 over null model M0 via the Bayes factor K_bayes. "
                "Extra adjustable parameters get penalized automatically through the marginal likelihood (approximated by delta BIC) so over-fitted wiggle curves lose to parsimonious physical laws."
            ),
            variables=[
                {"symbol": "odds_post", "units": "1", "meaning": "Posterior odds P(M1|D)/P(M0|D) after seeing data"},
                {"symbol": "odds_prior", "units": "1", "meaning": "Prior odds P(M1)/P(M0) before data"},
                {"symbol": "K_bayes", "units": "1", "meaning": "Bayes likelihood evidence ratio P(D|M1)/P(D|M0)"},
            ],
            regime_limits="Sensitive to extreme prior assumptions when data is sparse; BIC approximation to log Bayes factor assumes large Gaussian sample counts n >> k parameters.",
            derivation_steps=[
                "Write Bayes theorem for competing hypotheses M1 vs M0 and divide equations so common marginal denominator P(D) cancels identically!",
                "Obtain odds form P(M1|D)/P(M0|D) = [P(M1)/P(M0)] * [P(D|M1)/P(D|M0)].",
                "Apply Laplace saddle-point integral to marginal evidence P(D|M) ~ L_max * n^(-k/2) => -2 ln P(D|M) ~ -2 ln L_max + k ln n (Bayesian Information Criterion).",
            ],
            universe_anchor="Forms Lawrence's exact falsification rule: candidate discoveries only earn `DATA_TESTED` status when delta BIC / Bayes evidence crosses threshold.",
            worked_example={
                "prompt": "A skeptical theory starts with prior odds 0.05 (1-in-20). An experiment yields Bayes factor K_bayes = 120.0. Compute posterior odds odds_post.",
                "solution_python": "odds = 0.05 * 120.0\nprint(f'ANSWER={odds:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Multiply prior odds by likelihood evidence ratio", "latex": r"\color{#38bdf8}{\text{Odds}_{\text{post}}} = 0.05 \times 120.0"},
                    {"step": 2, "note": "Box 6:1 posterior favor", "latex": r"\boxed{\color{#4ade80}{\text{Odds}_{\text{post}} = 6.00}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_bayes_odds_prob",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Convert posterior odds = 3.0 cleanly into posterior probability P = odds / (1 + odds) (dimensionless).",
                    "hint": "Evaluate 3.0 / (1.0 + 3.0).",
                    "common_pitfall": "Confusing odds 3:1 with 30% or 1/3.",
                    "explanation": "Odds of 3-to-1 mean 3 successes out of 3 + 1 = 4 total cases, giving P = 0.75.",
                    "solution_python": "p = 3.0 / (1.0 + 3.0)\nprint(f'ANSWER={p:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Convert odds O to probability O/(1+O)", "latex": r"P = \frac{3.0}{1 + 3.0}"},
                        {"step": 2, "note": "Box posterior probability", "latex": r"\boxed{\color{#4ade80}{P = 0.75}}"},
                    ],
                },
                {
                    "id": "prob_univ_bayes_occam_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does Bayesian Information Criterion (BIC = k*ln(n) - 2*ln L) punish models with extra free parameters k?",
                    "hint": "Connect parameter volume prior dilution and Occam's razor against overfitting noise.",
                    "common_pitfall": "Thinking complex equations are better whenever training residuals shrink slightly.",
                    "explanation": "Adding extra parameters spreads prior probability thinner over vast parameter possibilities without improving genuine out-of-sample predictability unless log-likelihood beats penalty k*ln(n).",
                    "scratch_steps": [
                        {"step": 1, "note": "More parameters incur penalty k*ln(n)", "latex": r"\Delta\text{BIC} = -2\Delta\ln L + \Delta k \ln n"},
                        {"step": 2, "note": "Simpler theory wins ties automatically", "latex": r"\boxed{\color{#4ade80}{\text{Quantified Occam's Razor}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_univ_gaussian_curvature_gb",
            part_num=12,
            slug="gaussian-curvature-gauss-bonnet",
            chapter_title="Gaussian Curvature, Geodesic Deviation & Manifold Euler Characteristic",
            chapter_summary="Measuring intrinsic spacetime curvature from inside a surface and linking local bending directly to global topology via Gauss-Bonnet.",
            order_idx=6,
            pillar="math",
            lesson_id="les_univ_gaussian_curvature",
            title="Math of Reality 6: Gaussian Curvature & Gauss-Bonnet",
            level="phd",
            source_refs=[],
            equations=[
                {"lhs": "chi_euler", "rhs": "K_gauss * A_surf / (2 * pi)", "vars": {"chi_euler": "1", "K_gauss": "m^-2", "A_surf": "m^2"}},
            ],
            intuition=(
                "Gauss's Remarkable Theorem proves an ant confined inside a 2D surface can measure curvature K = 1/R^2 purely from triangle angle sums without ever stepping into a 3rd dimension. "
                "Even more magically, integrating K over any closed smooth shape always equals 2*pi*chi_euler — locking local curvature geometry rigidly to global holes!"
            ),
            variables=[
                {"symbol": "chi_euler", "units": "1", "meaning": "Topological Euler characteristic (2 for sphere, 0 for torus)"},
                {"symbol": "K_gauss", "units": "m^-2", "meaning": "Constant intrinsic Gaussian curvature (1/R^2 for sphere)"},
                {"symbol": "A_surf", "units": "m^2", "meaning": "Total closed surface area (4*pi*R^2 for sphere)"},
            ],
            regime_limits="Gauss-Bonnet integer chi = 2*(1 - g) holds cleanly across compact orientable smooth 2-manifolds without boundary edges; manifolds with boundary add geodesic boundary curvature integral.",
            derivation_steps=[
                "Compute Gaussian curvature K = kappa_1 * kappa_2 as product of principal curvatures: sphere of radius R gives K = (1/R)*(1/R) = 1/R^2.",
                "Integrate constant curvature over total sphere area 4*pi*R^2: int K dA = (1/R^2)*(4*pi*R^2) = 4*pi = 2*pi * 2 cleanly!",
                "Deforming a sphere smoothly into an ellipsoid shifts local K here and there yet integral remains strictly locked at 4*pi (chi = 2).",
            ],
            universe_anchor="Forms the direct mathematical ancestor of Einstein's Riemann curvature tensor in General Relativity and explains quantized topological Hall/Chern phases in condensed matter.",
            worked_example={
                "prompt": "Check Gaussian integral invariant chi_euler for a sphere of radius R = 5.0 m where K_gauss = 1/R^2 = 0.04 m^-2 and A_surf = 4*pi*R^2 = 314.159265 m^2.",
                "solution_python": (
                    "import math\nR = 5.0\nK = 1.0 / (R ** 2)\nA = 4.0 * math.pi * (R ** 2)\nchi = K * A / (2.0 * math.pi)\n"
                    "print(f'ANSWER={chi:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel R^2 and 2*pi in Gauss-Bonnet integral", "latex": r"\color{#38bdf8}{\chi} = \frac{1}{2\pi}\left(\frac{1}{\color{#fb7185}{\cancel{R^2}}}\right)(4\pi\,\color{#fb7185}{\cancel{R^2}}) = \frac{4\pi}{2\pi}"},
                    {"step": 2, "note": "Box topological sphere invariant", "latex": r"\boxed{\color{#4ade80}{\chi = 2.00}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_univ_gauss_sphere_tri",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "On a unit sphere (K = 1 m^-2), an octant geodesic triangle has three 90-degree (pi/2 rad) angles, so area A = sum(angles) - pi = 3*(pi/2) - pi. Compute A (in m^2).",
                    "hint": "Evaluate pi/2 ~ 1.5708.",
                    "common_pitfall": "Thinking spherical triangles still sum to 180 degrees (pi rad).",
                    "explanation": "Positive curvature creates angle excess sum - pi = pi/2 = 1.5708 steradians (1/8 of sphere's 4*pi total area).",
                    "solution_python": "import math\nA = 3.0 * (math.pi / 2.0) - math.pi\nprint(f'ANSWER={A:.6e} UNIT=m^2')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute Girard spherical excess 3pi/2 - pi = pi/2", "latex": r"\color{#38bdf8}{A} = \frac{3\pi}{2} - \pi = \frac{\pi}{2}\,\text{m}^2"},
                        {"step": 2, "note": "Box spherical triangle area", "latex": r"\boxed{\color{#4ade80}{A \approx 1.5708\ \text{m}^2}}"},
                    ],
                },
                {
                    "id": "prob_univ_gauss_donut_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why must EVERY smooth donut (torus, g=1, chi=0) necessarily have negative saddle curvature on its inner ring to balance positive outside curvature?",
                    "hint": "Apply Gauss-Bonnet integral int K dA = 2*pi*(2 - 2g) = 0.",
                    "common_pitfall": "Thinking curvature could stay positive everywhere around a torus.",
                    "explanation": "Because a torus has one handle (g = 1 -> chi = 0), Gauss-Bonnet forces the integral of Gaussian curvature to vanish identically; positive outer-rim dome curvature must cancel negative inner-hole saddle curvature.",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate topological invariant chi = 2 - 2(1) = 0", "latex": r"\iint K\,dA = 2\pi\chi = 0"},
                        {"step": 2, "note": "Inner negative saddle cancels outer dome", "latex": r"\boxed{\color{#4ade80}{K_{\text{outer}} > 0,\ K_{\text{inner}} < 0}}"},
                    ],
                },
            ],
        ),
    ]


def appendix_open_conjecture_chapters() -> List[Dict[str, Any]]:
    """Return 4 Appendix chapters (`part_num=6`) clearly isolating unsolved conjectures & Millennium gaps."""
    return [
        _chap(
            chapter_id="ch_app_yang_mills_gap",
            part_num=6,
            slug="appendix-yang-mills-mass-gap",
            chapter_title="Appendix 1 (Open Conjecture): Yang-Mills Continuum Mass Gap",
            chapter_summary="Unproven Millennium frontier: why non-Abelian gauge fields appear confined with strictly positive glueball mass Delta_YM > 0 even when bare gluons are massless.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_app_yang_mills_gap",
            title="Appendix 1 · Open Frontier: Yang-Mills Continuum Mass Gap",
            level="phd",
            source_refs=[],
            equations=[
                {"lhs": "Delta_ym", "rhs": "c_gap * lam_qcd", "vars": {"Delta_ym": "J", "c_gap": "1", "lam_qcd": "J"}},
            ],
            intuition=(
                "Even though pure Yang-Mills gluon equations look classically scale-free and massless, quantum renormalization runs coupling strong in the infrared and lattice QCD measures a positive lightest excitation ~1.7 GeV. "
                "Finite-lattice matrix Cholesky coercivity can be proved in Lean 4, yet proving the continuum 4D limit a -> 0 exists constructively with Delta_YM > 0 remains an open Millennium Prize conjecture."
            ),
            variables=[
                {"symbol": "Delta_ym", "units": "J", "meaning": "Conjectured non-zero continuum spectral mass gap"},
                {"symbol": "c_gap", "units": "1", "meaning": "Order-one lattice/continuum dimensionless glueball coefficient"},
                {"symbol": "lam_qcd", "units": "J", "meaning": "QCD renormalization confinement energy scale (~200 MeV)"},
            ],
            regime_limits="CONJECTURE IN 4D CONTINUUM: Rigorously established on finite lattice spacing a > 0 strong-coupling approximations and verified numerically; full non-perturbative 4D continuum Wightman existence + mass gap remains unproven.",
            derivation_steps=[
                "Dimensional transmutation swaps dimensionless bare coupling g(mu) for physical scale lam_qcd = mu*exp(-1/(2*beta_0*g^2)).",
                "Bridge MathBot finite discrete quadratic Hamiltonians H >= delta_gap * I verified via Cholesky SOS vs infinite-volume Continuum gap Delta_ym.",
                "Explicit open gap: uniform coercivity independent of lattice ultraviolet cutoff a -> 0 is NOT yet proved mathematically.",
            ],
            universe_anchor="Confines quarks inside protons and neutrons cleanly inside CERN LHC collisions; bridges MathWhiz Stage 7 lattice spectral coercivity runs with 4D continuum gauge field theory.",
            worked_example={
                "prompt": "Estimate glueball mass-gap energy Delta_ym (in J) for lam_qcd = 3.204e-11 J (200 MeV) and lattice coefficient c_gap = 8.5.",
                "solution_python": "gap = 8.5 * 3.204e-11\nprint(f'ANSWER={gap:.6e} UNIT=J')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Convert 200 MeV = 3.204e-11 J and multiply dimensionless coefficient", "latex": r"\color{#38bdf8}{\Delta_{\text{YM}}} \approx 8.5 \times (3.204\times 10^{-11}\,\text{J}) \cdot \frac{\color{#fb7185}{\cancel{\text{MeV}}}}{\color{#fb7185}{\cancel{\text{MeV}}}}"},
                    {"step": 2, "note": "Box glueball gap energy (~1.7 GeV)", "latex": r"\boxed{\color{#4ade80}{\Delta_{\text{YM}} \approx 2.7234 \times 10^{-10}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_app_ym_mass_gev",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compute glueball mass-gap energy Delta_ym (in J) if c_gap = 6.0 and confinement scale lam_qcd = 3.204e-11 J (200 MeV).",
                    "hint": "Compute 6.0 * 3.204e-11.",
                    "common_pitfall": "Treating c_gap as carrying energy units instead of dimensionless ratio.",
                    "explanation": "Multiplying 6.0 * 3.204e-11 J yields 1.9224e-10 J (~1.2 GeV).",
                    "solution_python": "gap = 6.0 * 3.204e-11\nprint(f'ANSWER={gap:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply scalar factor by J", "latex": r"\Delta_{\text{YM}} = 6.0 \times 3.204\times 10^{-11}\,\text{J}"},
                        {"step": 2, "note": "Box conjectural Joules", "latex": r"\boxed{\color{#4ade80}{\Delta_{\text{YM}} \approx 1.9224 \times 10^{-10}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_app_ym_conc",
                    "problem_type": "conceptual",
                    "difficulty": 3,
                    "prompt": "Distinguish what MathBot proves rigorously on discrete Yang-Mills forms vs what remains unproven in the Clay Millennium Mass Gap problem.",
                    "hint": "Contrast finite-dimensional quadratic coercivity against the 4D continuum limit a -> 0 and Osterwalder-Schrader reconstruction.",
                    "common_pitfall": "Claiming numerical lattice QCD already counts as a rigorous continuum mathematical proof.",
                    "explanation": "Finite-lattice Cholesky SOS proves positivity on finite grids or toy matrices cleanly, whereas proving an interacting 4D Wightman quantum gauge theory exists in the continuum limit a -> 0 with positive spectral gap remains an open conjecture.",
                    "scratch_steps": [
                        {"step": 1, "note": "Separate proven discrete bound from open continuum limit", "latex": r"\delta_{\text{lattice}}(a) > 0\ \text{(Proved)} \quad \not\Rightarrow \quad \lim_{a \to 0} \Delta(a) > 0\ \text{(OPEN)}"},
                        {"step": 2, "note": "Marked strictly as OPEN CONJECTURE", "latex": r"\boxed{\color{#4ade80}{\text{Uniform } a \to 0 \text{ continuum limit unproven}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_app_navier_stokes_smoothness",
            part_num=6,
            slug="appendix-navier-stokes-3d-smoothness",
            chapter_title="Appendix 2 (Open Conjecture): Navier-Stokes 3D Global Smoothness",
            chapter_summary="Unproven Millennium frontier: whether viscosity always tames nonlinear vortex stretching in 3D fluids or finite-time singularities can erupt.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_app_navier_stokes",
            title="Appendix 2 · Open Frontier: 3D Navier-Stokes Blow-Up",
            level="phd",
            source_refs=[],
            equations=[
                {"lhs": "dZ_dt", "rhs": "c_str * Z_ens**(3/2) - nu_vis * Z_ens", "vars": {"dZ_dt": "s^-3", "c_str": "1", "Z_ens": "s^-2", "nu_vis": "s^-1"}},
            ],
            intuition=(
                "In 2D fluids, vortex tubes cannot stretch longitudinally so viscosity strictly keeps flows smooth forever. "
                "In 3D, swirling vortex lines can stretch thinner and spin faster (growing enstrophy Z^(3/2)) racing against linear viscous damping (-nu*Z) — whether smooth solutions can blow up in finite time remains unproven."
            ),
            variables=[
                {"symbol": "dZ_dt", "units": "s^-3", "meaning": "Heuristic enstrophy growth-minus-dissipation balance rate"},
                {"symbol": "c_str", "units": "1", "meaning": "Dimensionless nonlinear vortex-stretching coefficient"},
                {"symbol": "Z_ens", "units": "s^-2", "meaning": "Spatially averaged squared vorticity enstrophy density"},
                {"symbol": "nu_vis", "units": "s^-1", "meaning": "Effective scaled viscous damping rate across active eddy modes"},
            ],
            regime_limits="CONJECTURE / OPEN PDE GAP: Leray-Hopf weak global solutions exist; Caffarelli-Kohn-Nirenberg bounds singular set to 1D parabolic Hausdorff measure zero; full 3D smooth global regularity remains OPEN.",
            derivation_steps=[
                "Compare energy conservation d(||u||^2)/dt = -2*nu*||grad u||^2 (strictly bounded) with vorticity stretching d||omega||^2/dt <= C*||omega||^3 - nu*||grad omega||^2.",
                "In 2D, vortex-stretching term omega . grad(u) vanishes identically cleanly; in 3D, Sobolev embedding exponents stop short of closing the energy-enstrophy gap!",
                "Check normalized ODE toy blow-up when stretching amplitude c_str * sqrt(Z) beats viscous threshold.",
            ],
            universe_anchor="Anchored to Lawrence Frontier C PDE dissipation research and MathWhiz Stage 7 Lyapunov energy-dissipation inequalities.",
            worked_example={
                "prompt": "Using the toy enstrophy race dZ_dt = 0.5*Z^(3/2) - 4.0*Z, find the critical threshold vorticity squared Z_crit (in s^-2) where nonlinear stretching equals damping (dZ_dt = 0).",
                "solution_python": "Z_crit = (4.0 / 0.5) ** 2\nprint(f'ANSWER={Z_crit:.6e} UNIT=s^-2')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Cancel common factor Z_ens cleanly -> 0.5*sqrt(Z) = 4.0 s^-1", "latex": r"0.5\,Z^{3/2} = 4.0\,Z \implies \sqrt{\color{#38bdf8}{Z_{\text{crit}}}} = \frac{4.0\,\text{s}^{-1}}{0.5}\,\frac{\color{#fb7185}{\cancel{Z}}}{\color{#fb7185}{\cancel{Z}}}"},
                    {"step": 2, "note": "Square both sides cleanly", "latex": r"\boxed{\color{#4ade80}{Z_{\text{crit}} = 64.0\ \text{s}^{-2}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_app_ns_zcrit2",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "If nu_vis = 6.0 s^-1 and c_str = 0.5, find critical threshold Z_crit = (nu_vis / c_str)^2 in s^-2.",
                    "hint": "Divide 6.0 / 0.5 = 12, then square cleanly.",
                    "common_pitfall": "Stopping at sqrt(Z_crit) = 12 without squaring.",
                    "explanation": "Setting 0.5*sqrt(Z) = 6.0 s^-1 gives sqrt(Z) = 12.0 s^-1 => Z_crit = 144.0 s^-2.",
                    "solution_python": "Z = (6.0 / 0.5) ** 2\nprint(f'ANSWER={Z:.6e} UNIT=s^-2')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Solve sqrt(Z) = 6 / 0.5 = 12 s^-1", "latex": r"\sqrt{Z_{\text{crit}}} = \frac{6.0\,\text{s}^{-1}}{0.5} = 12.0\,\text{s}^{-1}"},
                        {"step": 2, "note": "Box enstrophy threshold", "latex": r"\boxed{\color{#4ade80}{Z_{\text{crit}} = 1.4400 \times 10^2\ \text{s}^{-2}}}"},
                    ],
                },
                {
                    "id": "prob_app_ns_conc",
                    "problem_type": "conceptual",
                    "difficulty": 3,
                    "prompt": "Explain mathematically why global smoothness IS completely proved for 2D Navier-Stokes yet remains OPEN in 3D.",
                    "hint": "Examine the vortex stretching term (omega . grad) u when vorticity is strictly perpendicular to a 2D flow plane.",
                    "common_pitfall": "Thinking 2D simply has fewer numbers rather than an exact vanishing geometric term.",
                    "explanation": "In 2D planar flow, vorticity vector omega points strictly out of the plane orthogonal to all velocity gradients, killing vortex stretching (omega . grad)u = 0 identically and locking enstrophy finite forever; in 3D, vortex stretching concentrates vorticity into filaments faster than critical Sobolev bounds control.",
                    "scratch_steps": [
                        {"step": 1, "note": "Check 2D orthogonality Kills stretching term", "latex": r"\text{2D: } (\omega \cdot \nabla)\mathbf{u} \equiv 0 \implies \text{Enstrophy bounded}"},
                        {"step": 2, "note": "3D Sobolev gap remains open", "latex": r"\boxed{\color{#4ade80}{\text{3D vortex stretching vs viscosity is OPEN}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_app_riemann_primes",
            part_num=6,
            slug="appendix-riemann-prime-error-bound",
            chapter_title="Appendix 3 (Open Conjecture): Riemann Hypothesis & Prime Counting Error",
            chapter_summary="Unproven Millennium frontier: why prime number ripples appear pinned strictly to critical line Re(s) = 1/2 giving square-root random-walk error bounds.",
            order_idx=3,
            pillar="math",
            lesson_id="les_app_riemann_primes",
            title="Appendix 3 · Open Frontier: Riemann Zero Strip & Prime Error",
            level="phd",
            source_refs=[],
            equations=[
                {"lhs": "err_rh", "rhs": "sqrt(x_num) * log(x_num)", "vars": {"err_rh": "1", "x_num": "1"}},
            ],
            intuition=(
                "Primes look scattered at first glance, yet Riemann showed their distribution error around smooth integral Li(x) is a harmonic sum of zeta zeros Re(rho). "
                "The Riemann Hypothesis states EVERY nontrivial zero sits precisely on Re(rho) = 1/2 — minimizing prime fluctuations to pure square-root random-walk size ~ sqrt(x)*log(x)."
            ),
            variables=[
                {"symbol": "err_rh", "units": "1", "meaning": "RH-predicted prime counting error bound |pi(x) - Li(x)| scale"},
                {"symbol": "x_num", "units": "1", "meaning": "Upper integer bound x >= 10"},
            ],
            regime_limits="UNPROVEN CONJECTURE: Verified numerically for over 10 trillion zeros; unconditionally proved strictly inside zero-free region Re(s) < 1 - c/log(t); Re(s)=1/2 equality for ALL zeros remains OPEN.",
            derivation_steps=[
                "Explicit Riemann prime formula links error sum_{rho} x^rho / rho over zeta nontrivial zeros rho = sigma + i*t.",
                "Since |x^{sigma + i*t}| = x^sigma, forcing maximal real part sigma = 1/2 caps every harmonic wave cleanly at O(sqrt(x)).",
                "Compare MathBot proven de la Vallee Poussin trig inequality 3 + 4*cos(theta) + cos(2*theta) >= 0 (which proves Re(s) < 1) vs the open 1/2 strip gap!",
            ],
            universe_anchor="Ties pure multiplicative primes directly to random-matrix eigenvalues of quantum chaotic spectra and modern cryptography guarantees.",
            worked_example={
                "prompt": "Estimate the characteristic RH prime error scale sqrt(x_num)*log(x_num) at x_num = 1.0e8 (100 million).",
                "solution_python": "import math\nerr = math.sqrt(1.0e8) * math.log(1.0e8)\nprint(f'ANSWER={err:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Cancel log base factor e -> compute sqrt(10^8)*ln(10^8)", "latex": r"\color{#38bdf8}{\text{err}_{\text{RH}}} = \sqrt{10^8}\,\color{#c084fc}{\cancel{\log_e}}(e^{18.4207}) = 10^4 \times 18.4207"},
                    {"step": 2, "note": "Box fluctuation error envelope", "latex": r"\boxed{\color{#4ade80}{\text{err}_{\text{RH}} \approx 1.8421 \times 10^5}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_app_riemann_1e12",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compute the RH error scale sqrt(x_num)*log(x_num) at x_num = 1.0e12 (1 trillion).",
                    "hint": "sqrt(10^12) = 10^6 and ln(10^12) = 12 * ln(10) ~ 27.631.",
                    "common_pitfall": "Using base-10 log(10^12)=12 instead of natural log ln(10^12)=27.631.",
                    "explanation": "Multiplying 10^6 by 27.631 yields 2.7631e7 (~0.07% of the ~3.76e10 primes below 1 trillion).",
                    "solution_python": "import math\nerr = math.sqrt(1.0e12) * math.log(1.0e12)\nprint(f'ANSWER={err:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 10^6 * 12*ln(10)", "latex": r"\text{err}_{\text{RH}} = 10^6 \times 27.6310"},
                        {"step": 2, "note": "Box error scale", "latex": r"\boxed{\color{#4ade80}{\text{err}_{\text{RH}} \approx 2.7631 \times 10^7}}"},
                    ],
                },
                {
                    "id": "prob_app_riemann_conc",
                    "problem_type": "conceptual",
                    "difficulty": 3,
                    "prompt": "Why does proving 3 + 4*cos(theta) + cos(2*theta) >= 0 establish ONLY that no zeta zeros lie on Re(s) = 1, leaving Re(s) = 1/2 open?",
                    "hint": "Look at zeta(s) Euler product convergence boundary Re(s) = 1.",
                    "common_pitfall": "Thinking trig positivity reaches inside the critical strip Re(s) < 1.",
                    "explanation": "The trigonometric non-negativity trick exploits ln zeta(s) just to the right of boundary Re(s) = 1 where the Euler product converges; it cannot penetrate deep inside the critical strip 1/2 < Re(s) < 1 without completely new symmetry or spectral positivity.",
                    "scratch_steps": [
                        {"step": 1, "note": "Euler product convergence fails below Re(s)=1", "latex": r"3 + 4\cos\theta + \cos 2\theta \ge 0 \implies \text{No zeros on }\text{Re}(s)=1"},
                        {"step": 2, "note": "Gap 1/2 < Re(s) < 1 remains open", "latex": r"\boxed{\color{#4ade80}{\text{Critical line } \text{Re}(s)=1/2\ \text{is OPEN}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_app_bh_page_curve",
            part_num=6,
            slug="appendix-black-hole-page-curve-qbh",
            chapter_title="Appendix 4 (Open Conjecture): Page Curve & Quantum Horizon Entropy Corrections",
            chapter_summary="Unproven quantum-gravity frontier: how evaporating black holes appear to preserve unitary information via Page-curve turnover and logarithmic log(A/l_P^2) entropy terms.",
            order_idx=4,
            pillar="frontier_a",
            lesson_id="les_app_bh_page_curve",
            title="Appendix 4 · Open Frontier: Page Curve & Quantum Horizon Log",
            level="phd",
            source_refs=["eq_area_log_quantum_corr", "eq_qnm_nonlinear_overtone_conj"],
            equations=[
                {"lhs": "S_qbh", "rhs": "k_B * (A / (4 * l_P**2) + alpha_q * log(A / l_P**2))", "vars": {"S_qbh": "J/K", "k_B": "J/K", "A": "m^2", "l_P": "m", "alpha_q": "1"}},
            ],
            intuition=(
                "Hawking's naive calculation says radiation entropy grows monotonically until the black hole vanishes, erasing initial quantum information — conflicting directly with unitary quantum mechanics! "
                "Quantum extremal island calculations predict fine-grained radiation entropy bends downward along the Page curve past half-evaporation, alongside conjectural alpha_q*log(A/l_P^2) UV corrections."
            ),
            variables=[
                {"symbol": "S_qbh", "units": "J/K", "meaning": "Quantum-corrected black hole entropy"},
                {"symbol": "k_B", "units": "J/K", "meaning": "Boltzmann constant (1.380649e-23)"},
                {"symbol": "A", "units": "m^2", "meaning": "Horizon area"},
                {"symbol": "l_P", "units": "m", "meaning": "Planck length (1.616255e-35 m)"},
                {"symbol": "alpha_q", "units": "1", "meaning": "Model-dependent quantum one-loop logarithmic coefficient"},
            ],
            regime_limits="CONJECTURE / QUANTUM GRAVITY FRONTIER: One-loop log coefficient alpha_q varies across string/LQG calculations, and dynamical Page curve microstate unitarity in 4D Lorentzian spacetime lacks direct observational test.",
            derivation_steps=[
                "Start from leading semi-classical Bekenstein-Hawking term S_BH = k_B * A / (4*l_P^2).",
                "Include one-loop quantum fluctuations generating sub-leading alpha_q * log(A / l_P^2) correction.",
                "Explicit open gap: exact 4D value of alpha_q and microscopic Lorentzian bulk decoding of Hawking radiation remain unproven!",
            ],
            universe_anchor="Ties directly to Lawrence Frontier A canonical conjectures (`eq_area_log_quantum_corr`, `eq_qnm_nonlinear_overtone_conj`) and LIGO black-hole spectroscopy sensitivity bounds.",
            worked_example={
                "prompt": "Compute the dimensionless area ratio A / l_P^2 for a microscopic horizon area A = 1.0e-60 m^2 (l_P = 1.616255e-35 m) showing why log corrections only matter near Planck scale.",
                "solution_python": "r = 1.0e-60 / (1.616255e-35 ** 2)\nprint(f'ANSWER={r:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Compute Planck area l_P^2 = 2.6123e-70 m^2 and divide", "latex": r"\color{#38bdf8}{A / \ell_P^2} = \frac{1.0\times 10^{-60}\,\color{#fb7185}{\cancel{\text{m}^2}}}{2.6123\times 10^{-70}\,\color{#fb7185}{\cancel{\text{m}^2}}}"},
                    {"step": 2, "note": "Box Planck-area pixel count (~3.83e9 bits vs ~10^77 for Sun)", "latex": r"\boxed{\color{#4ade80}{A / \ell_P^2 \approx 3.8281 \times 10^9}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_app_bh_bits_1e62",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Evaluate the logarithmic term ln(A / l_P^2) for area ratio A / l_P^2 = 1.0e10 (dimensionless).",
                    "hint": "Compute math.log(1.0e10).",
                    "common_pitfall": "Entering base-10 log = 10 instead of natural log = 23.0259.",
                    "explanation": "Whereas leading area gives 2.5e9 bits, ln(1e10) contributes only ~23.03.",
                    "solution_python": "import math\nv = math.log(1.0e10)\nprint(f'ANSWER={v:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 10 * ln(10)", "latex": r"\ln(10^{10}) = 10\ln(10) \approx 23.0259"},
                        {"step": 2, "note": "Box logarithmic entropy scale", "latex": r"\boxed{\color{#4ade80}{2.3026 \times 10^1}}"},
                    ],
                },
                {
                    "id": "prob_app_bh_conc",
                    "problem_type": "conceptual",
                    "difficulty": 3,
                    "prompt": "Why does alpha_q * log(A/l_P^2) change astrophysical LIGO/EHT black holes by an unobservably tiny fraction?",
                    "hint": "Compare log(10^78) ~ 180 against leading term 10^78.",
                    "common_pitfall": "Ignoring the enormous scale separation A / l_P^2 ~ 10^77 for solar-mass black holes.",
                    "explanation": "A solar-mass horizon contains A/(4*l_P^2) ~ 10^77 entropy bits, whereas the logarithmic quantum correction contributes only ~alpha_q * 180 bits—suppressed by over 74 orders of magnitude outside Planck-scale evaporation.",
                    "scratch_steps": [
                        {"step": 1, "note": "Compare 10^77 leading pixels vs ln(10^77) ~ 177", "latex": r"\frac{\ln(A/\ell_P^2)}{A/\ell_P^2} \sim \frac{177}{10^{77}} \approx 10^{-75}"},
                        {"step": 2, "note": "Macroscopic physics cleanly insensitive", "latex": r"\boxed{\color{#4ade80}{\text{Observable only near } A \sim \ell_P^2}}"},
                    ],
                },
            ],
        ),
    ]


def advanced_mathbot_foundation_chapters() -> List[Dict[str, Any]]:
    """Return supplemental deep pure-math MathBot chapters (`part_num=13`) completing Part XII foundations."""
    return [
        _chap(
            chapter_id="ch_mw_quadratic_mod4",
            part_num=13,
            slug="mathbot-quadratic-mod4-obstructions",
            chapter_title="MathBot 6: Quadratic Modular Obstructions ((n+k)^2 + 1 mod 4)",
            chapter_summary="Proving entire infinite families of Diophantine equations unsolvable cleanly by compressing integers into tiny modular clock arithmetic.",
            order_idx=6,
            pillar="math",
            lesson_id="les_mw_quadratic_mod4",
            title="MathBot 6: Quadratic Modular Obstructions (ZMod 4)",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "r_mod", "rhs": "s_even**2", "vars": {"r_mod": "1", "s_even": "1"}},
            ],
            intuition=(
                "Checking infinite integers one by one is impossible, yet every integer squared leaves remainder strictly 0 or 1 mod 4! "
                "That means (n + k)^2 + 1 can ONLY equal 1 or 2 mod 4 — never divisible by 4, creating instant airtight Diophantine impossibility proofs in Lean 4."
            ),
            variables=[
                {"symbol": "r_mod", "units": "1", "meaning": "Even square remainder test value"},
                {"symbol": "s_even", "units": "1", "meaning": "Doubled integer parameter 2*k"},
            ],
            regime_limits="Applies over integer ring Z; modular obstructions do not forbid real or complex roots (only exact integer Diophantine solutions).",
            derivation_steps=[
                "Partition integers into even m = 2*j (m^2 = 4*j^2 === 0 mod 4) and odd m = 2*j + 1 (m^2 = 4*(j^2 + j) + 1 === 1 mod 4).",
                "Add +1 to square remainder set {0, 1} -> achievable remainders become {1, 2} mod 4 strictly avoiding 0.",
                "Verify directly inside MathBot Stage 8 Lean 4 `ZMod 4` tactic cleanly.",
            ],
            universe_anchor="Generalized by Hasse-Minkowski local-global principles and Fermat's two-square primes p === 1 (mod 4) theorem in number theory.",
            worked_example={
                "prompt": "Compute (17^2 + 1) % 4 to verify non-divisibility by 4 explicitly.",
                "solution_python": "rem = (17**2 + 1) % 4\nprint(f'ANSWER={rem:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Note 17 === 1 (mod 4) => 17^2 === 1", "latex": r"(17^2 + 1) \equiv (1^2 + 1) \pmod 4"},
                    {"step": 2, "note": "Box nonzero remainder 2", "latex": r"\boxed{\color{#4ade80}{\text{rem} = 2 \neq 0 \pmod 4}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_mod4_check",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Evaluate (14**2 + 1) % 4 (dimensionless remainder 0..3).",
                    "hint": "14 is even, so 14^2 is divisible by 4.",
                    "common_pitfall": "Multiplying 196+1 wrongly instead of reducing 14 mod 4 = 2 -> 4+1.",
                    "explanation": "Since 14 = 2*7, 14^2 = 196 = 4*49 === 0 mod 4, so 197 % 4 = 1.",
                    "solution_python": "rem = (14**2 + 1) % 4\nprint(f'ANSWER={rem:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Reduce even base square mod 4 -> 0", "latex": r"(14^2 + 1) \equiv \color{#fb7185}{0} + 1 \pmod 4"},
                        {"step": 2, "note": "Box remainder", "latex": r"\boxed{\color{#4ade80}{\text{rem} = 1}}"},
                    ],
                },
                {
                    "id": "prob_mw_mod4_conc",
                    "problem_type": "conceptual",
                    "difficulty": 2,
                    "prompt": "Why does proving no solution exists modulo 4 settle the equation over ALL infinite integers without any upper bound search?",
                    "hint": "Remember ring homomorphism Z -> Z/4Z preserves equality identically.",
                    "common_pitfall": "Thinking modular remainders only check small integers.",
                    "explanation": "Any integer solution x, y satisfying A = B must simultaneously preserve equality of remainders A === B (mod 4); if no residue pair (0,1,2,3) satisfies the congruence, zero integer solutions can exist anywhere in Z.",
                    "scratch_steps": [
                        {"step": 1, "note": "Ring projection Z -> Z/4Z must commute", "latex": r"a = b \in \mathbb{Z} \implies a \equiv b \pmod 4"},
                        {"step": 2, "note": "Contrapositive eliminates all of Z instantly", "latex": r"\boxed{\color{#4ade80}{\text{Empty mod } 4 \implies \text{No solutions in } \mathbb{Z}}}"},
                    ],
                },
            ],
        ),
        _chap(
            chapter_id="ch_mw_symmetric_subs",
            part_num=13,
            slug="mathbot-symmetric-transcendental-substitutions",
            chapter_title="MathBot 7: Symmetric Transcendental Substitutions (u = x + 1/x)",
            chapter_summary="Collapsing high-degree reciprocal and transcendental equations via palindromic substitution u = x + 1/x into solvable quadratics.",
            order_idx=7,
            pillar="math",
            lesson_id="les_mw_symmetric_subs",
            title="MathBot 7: Palindromic & Reciprocal Substitutions",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "sq_rec", "rhs": "u_pal**2 - 2", "vars": {"sq_rec": "1", "u_pal": "1"}},
            ],
            intuition=(
                "Palindromic equations like x^2 + 1/x^2 - 5*(x + 1/x) + 8 = 0 look degree-4 from outside, yet their symmetry under flipping x <-> 1/x hides a secret variable u = x + 1/x. "
                "Substituting x^2 + 1/x^2 = u^2 - 2 drops quartics straight down into ordinary quadratics, exactly how MathWhiz's Neural Subgoal Decoder cracks hard equations."
            ),
            variables=[
                {"symbol": "sq_rec", "units": "1", "meaning": "Symmetric reciprocal sum x^2 + 1/x^2"},
                {"symbol": "u_pal", "units": "1", "meaning": "Palindromic substitution variable u = x + 1/x"},
            ],
            regime_limits="Requires nonzero x != 0 and real reciprocal bound |x + 1/x| >= 2 (real solutions x exist only when quadratic root satisfies |u| >= 2!).",
            derivation_steps=[
                "Square u_pal = x + 1/x cleanly: u_pal^2 = x^2 + 2*(x)*(1/x) + 1/x^2 = x^2 + 1/x^2 + 2.",
                "Subtract 2 -> exact algebraic identity x^2 + 1/x^2 = u_pal^2 - 2.",
                "Check AM-GM domain trap: if solving quadratic produces u = 1 (|u| < 2), equation x + 1/x = 1 has zero real roots (discriminant < 0)!",
            ],
            universe_anchor="Directly mirrors MathWhiz's Arena Held-Out benchmark equations and SubgoalDecoder hidden-substitution discovery curriculum.",
            worked_example={
                "prompt": "Find the larger positive real root x of x + 1/x = 5/2 (u = 2.5).",
                "solution_python": "import math\nx = 0.5 * (2.5 + math.sqrt(2.5**2 - 4.0))\nprint(f'ANSWER={x:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Clear denominator: 2*x^2 - 5*x + 2 = 0", "latex": r"(2x - 1)(x - 2) = 0"},
                    {"step": 2, "note": "Select larger root x = 2.0", "latex": r"\boxed{\color{#4ade80}{x = 2.00}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_mw_rec_sym",
                    "problem_type": "symbolic",
                    "difficulty": 2,
                    "prompt": "Express x**3 + 1/x**3 purely as a polynomial in u = x + 1/x (enter a SymPy expression in u).",
                    "hint": "Expand (x + 1/x)**3 = x**3 + 3*(x + 1/x) + 1/x**3.",
                    "common_pitfall": "Omitting the middle cross term -3*u.",
                    "explanation": "Expanding u^3 = x^3 + 3*x + 3/x + 1/x^3 gives x^3 + 1/x^3 = u**3 - 3*u.",
                    "expected_expr": "u**3 - 3*u",
                    "scratch_steps": [
                        {"step": 1, "note": "Expand binomial cube u^3", "latex": r"u^3 = x^3 + \frac{1}{x^3} + 3\!\left(x + \frac{1}{x}\right) = x^3 + \frac{1}{x^3} + 3u"},
                        {"step": 2, "note": "Isolate cubic reciprocal sum", "latex": r"\boxed{\color{#4ade80}{x^3 + \frac{1}{x^3} = u^3 - 3u}}"},
                    ],
                },
                {
                    "id": "prob_mw_rec_trap_num",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Evaluate x^2 + 1/x^2 when u = x + 1/x = 4.0 (dimensionless).",
                    "hint": "Apply u^2 - 2.",
                    "common_pitfall": "Computing u^2 + 2 = 18 instead of subtracting +2.",
                    "explanation": "From (x + 1/x)^2 = x^2 + 2 + 1/x^2, subtracting 2 gives 16 - 2 = 14.0.",
                    "solution_python": "val = 4.0**2 - 2.0\nprint(f'ANSWER={val:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 4^2 - 2", "latex": r"x^2 + \frac{1}{x^2} = 4^2 - 2"},
                        {"step": 2, "note": "Box exact square reciprocal", "latex": r"\boxed{\color{#4ade80}{14.0}}"},
                    ],
                },
            ],
        ),
    ]
