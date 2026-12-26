"""Expanded Subject Curricula for SideQuestAI & Lawrence's Living Universe Textbook.

Fills the thin/missing disciplines with Gate-1 (SymPy SI + Python execution),
Gate-2 (Critic >= 95/100), and Gate-3 verifiable chapters across:
  - Cosmology additions (`part_num=2`): CMB acoustic horizon, Inflation e-folds, BAO/Growth
  - Chemistry (`part_num=15`): Ionization shells, Equilibrium & Van 't Hoff, pH Buffers, Nernst
  - Biology & Neuroscience (`part_num=16`): Membrane Nernst, Predator-Prey, Hardy-Weinberg, Hill cooperativity
  - Earth, Geophysics & Climate (`part_num=17`): Seismic P/S ranging, Fault energy, Coriolis Rossby waves
  - Computing, AI Scaling & Control (`part_num=18`): Amdahl speedup, Shannon capacity, Neural scaling, PID damping
  - Bridging Mathematics (`part_num=12`): Complex phasor wavelets, RK4 & Newton convergence
"""
from __future__ import annotations

from typing import Any, Dict, List


def _make_spec(**kwargs: Any) -> Dict[str, Any]:
    from lawrence_universal_curriculum import _spec

    return _spec(**kwargs)


def expanded_subject_chapters() -> List[Dict[str, Any]]:
    """Return 20 multi-discipline chapters expanding Cosmology, Chem, Bio, Earth, CS/AI & Math."""
    return [
        # =====================================================================
        # COSMOLOGY EXPANSION (part_num=2)
        # =====================================================================
        _make_spec(
            chapter_id="ch_cosmo_cmb_horizon",
            part_num=2,
            slug="cmb-acoustic-sound-horizon",
            chapter_title="Cosmic Microwave Background: Photon-Baryon Sound Horizon & Acoustic Peaks",
            chapter_summary="Why primordial sound waves in the plasma before recombination imprint a calibrated 1-degree ruler across the CMB sky.",
            order_idx=4,
            pillar="frontier_b",
            lesson_id="les_cosmo_cmb_horizon",
            title="Cosmology 4: CMB Plasma Sound Speed & Acoustic Angle",
            level="undergrad",
            source_refs=["eq_friedmann_flat"],
            equations=[
                {"lhs": "c_sound", "rhs": "c / sqrt(3 * (1 + R_baryon))", "vars": {"c_sound": "m/s", "c": "m/s", "R_baryon": "1"}},
                {"lhs": "theta_s", "rhs": "r_s_star / D_ang", "vars": {"theta_s": "rad", "r_s_star": "m", "D_ang": "m"}},
            ],
            intuition=(
                "Before hydrogen combined into neutral atoms 380,000 years after the Big Bang, photons and baryons formed a tightly coupled relativistic fluid. "
                "Photon radiation pressure resisted gravitational infall into dark-matter wells, driving standing acoustic oscillations whose frozen sound horizon creates the first CMB peak near 1 degree."
            ),
            variables=[
                {"symbol": "c_sound", "units": "m/s", "meaning": "Relativistic photon-baryon acoustic sound speed"},
                {"symbol": "c", "units": "m/s", "meaning": "Vacuum speed of light"},
                {"symbol": "R_baryon", "units": "1", "meaning": "Baryon-to-photon momentum density ratio 3*rho_b / (4*rho_gamma)"},
                {"symbol": "theta_s", "units": "rad", "meaning": "Observed angular acoustic scale on the sky"},
                {"symbol": "r_s_star", "units": "m", "meaning": "Comoving sound horizon at photon decoupling"},
                {"symbol": "D_ang", "units": "m", "meaning": "Angular diameter distance to last-scattering surface"},
            ],
            regime_limits="Tight-coupling fluid limit holds prior to recombination z ~ 1100; diffusion Silk damping attenuates higher multipoles l > 1000.",
            derivation_steps=[
                "In a pure radiation fluid (R_baryon -> 0), pressure P = rho*c^2/3 yields exact acoustic speed c / sqrt(3) ~ 0.577c.",
                "Adding non-relativistic baryon inertia increases total inertial density without adding pressure, dividing c_sound^2 by (1 + R_baryon).",
                "Projecting physical sound horizon r_s_star across comoving angular distance D_ang sets multipole peak spacing l_A = pi / theta_s.",
            ],
            universe_anchor="Planck CMB measurements pin theta_s = 0.010411 rad (~0.596 deg), measuring flat spatial geometry to better than 0.2%.",
            worked_example={
                "prompt": "Compute plasma sound speed c_sound (in m/s) just before recombination when baryon-to-photon loading R_baryon = 0.62.",
                "solution_python": (
                    "import math\n"
                    "c = 2.99792458e8\n"
                    "cs = c / math.sqrt(3.0 * (1.0 + 0.62))\n"
                    "print(f'ANSWER={cs:.6e} UNIT=m/s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Keep units on c while dividing dimensionless sqrt(3*(1+0.62))", "latex": r"\color{#38bdf8}{c_s} = \frac{2.9979\times 10^8\,\text{m/s}}{\sqrt{3(1 + \color{#fb7185}{\cancel{0.62}})}}"},
                    {"step": 2, "note": "Baryon drag slows waves below pure relativistic c/sqrt(3)", "latex": r"\boxed{\color{#4ade80}{c_s \approx 1.3599 \times 10^8\ \text{m/s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cosmo_cmb_pure_rad",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At early times when baryons are negligible (R_baryon = 0), calculate c_sound in m/s.",
                    "hint": "Evaluate c / sqrt(3).",
                    "common_pitfall": "Using c instead of c / sqrt(3) for a relativistic radiation fluid.",
                    "explanation": "With P = u/3, sound propagates at c/sqrt(3) ~ 1.73085e8 m/s.",
                    "solution_python": "import math\ncs = 2.99792458e8 / math.sqrt(3.0)\nprint(f'ANSWER={cs:.6e} UNIT=m/s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate c / sqrt(3)", "latex": r"c_s = \frac{2.9979\times 10^8}{\sqrt{3}}\,\text{m/s}"},
                        {"step": 2, "note": "Relativistic limit", "latex": r"\boxed{\color{#4ade80}{c_s \approx 1.7309 \times 10^8\ \text{m/s}}}"},
                    ],
                },
                {
                    "id": "prob_cosmo_cmb_angle",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Given sound horizon r_s_star = 4.46e24 m and angular distance D_ang = 4.28e26 m, compute angular scale theta_s (rad).",
                    "hint": "Divide r_s_star / D_ang.",
                    "common_pitfall": "Mixing Mpc and meters without consistent units.",
                    "explanation": "theta_s = 4.46e24 / 4.28e26 ~ 0.010421 rad (first CMB peak at l ~ 300).",
                    "solution_python": "th = 4.46e24 / 4.28e26\nprint(f'ANSWER={th:.6e} UNIT=rad')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Cancel meters between horizon and distance", "latex": r"\theta_s = \frac{4.46\times 10^{24}\,\color{#fb7185}{\cancel{\text{m}}}}{4.28\times 10^{26}\,\color{#fb7185}{\cancel{\text{m}}}}"},
                        {"step": 2, "note": "Acoustic sky scale in radians", "latex": r"\boxed{\color{#4ade80}{\theta_s \approx 1.0421 \times 10^{-2}\ \text{rad}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_cosmo_inflation_efolds",
            part_num=2,
            slug="cosmic-inflation-efolds-horizon",
            chapter_title="Cosmic Inflation: Exponential E-Foldings & Spatial Flatness",
            chapter_summary="How a brief phase of accelerated vacuum expansion drives spatial curvature toward zero and solves the causal horizon puzzle.",
            order_idx=5,
            pillar="frontier_b",
            lesson_id="les_cosmo_inflation_efolds",
            title="Cosmology 5: Inflationary E-Folds & Flatness Attraction",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "N_efold", "rhs": "H_inf * dt_inf", "vars": {"N_efold": "1", "H_inf": "s^-1", "dt_inf": "s"}},
                {"lhs": "omega_dev", "rhs": "omega_0 * exp(-2 * N_efold)", "vars": {"omega_dev": "1", "omega_0": "1", "N_efold": "1"}},
            ],
            intuition=(
                "If cosmic expansion decelerates, tiny departures from spatial flatness grow unstable and force fine-tuning. "
                "Driving quasi-de Sitter expansion with constant Hubble rate H_inf causes the scale factor to grow e^(N_efold) times, stretching space flat by e^(-2*N_efold) in fractions of a microsecond."
            ),
            variables=[
                {"symbol": "N_efold", "units": "1", "meaning": "Number of inflationary Hubble e-foldings"},
                {"symbol": "H_inf", "units": "s^-1", "meaning": "Quasi-de Sitter Hubble expansion rate during inflation"},
                {"symbol": "dt_inf", "units": "s", "meaning": "Duration of accelerated inflationary epoch"},
                {"symbol": "omega_dev", "units": "1", "meaning": "Curvature offset |Omega - 1| after inflation"},
                {"symbol": "omega_0", "units": "1", "meaning": "Initial pre-inflation curvature offset |Omega_ini - 1|"},
            ],
            regime_limits="Slow-roll approximation holds while Hubble parameter H_inf evolves slowly (|dH/dt| << H_inf^2) before reheating.",
            derivation_steps=[
                "Integrate da/a = H_inf * dt from start to end of inflation to obtain scale growth factor exp(N_efold) with N_efold = H_inf * dt_inf.",
                "Because |Omega - 1| = k*c^2 / (a^2 * H^2), holding H ~ constant forces curvature deviation to decay exponentially as exp(-2 * N_efold).",
                "Check dimensionless balance: s^-1 * s = 1 inside exp(-2 * N_efold).",
            ],
            universe_anchor="Requires roughly N_efold >= 60 e-folds so today's entire observable Universe originates inside one causally connected patch.",
            worked_example={
                "prompt": "Compute inflationary e-folds N_efold when Hubble rate H_inf = 1.0e37 s^-1 lasts for dt_inf = 6.5e-36 s.",
                "solution_python": "N = 1.0e37 * 6.5e-36\nprint(f'ANSWER={N:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Cancel inverse seconds with seconds cleanly", "latex": r"\color{#38bdf8}{N_e} = (1.0\times 10^{37}\,\color{#fb7185}{\cancel{\text{s}^{-1}}})(6.5\times 10^{-36}\,\color{#fb7185}{\cancel{\text{s}}})"},
                    {"step": 2, "note": "Sufficient e-folds to flatten space", "latex": r"\boxed{\color{#4ade80}{N_e = 65.0}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cosmo_inf_flat",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If pre-inflation curvature offset is omega_0 = 0.5 and N_efold = 10, find omega_dev = omega_0 * exp(-2*N_efold).",
                    "hint": "Evaluate 0.5 * math.exp(-20).",
                    "common_pitfall": "Omitting the factor of 2 in the exponent -2*N_efold.",
                    "explanation": "Already after 10 e-folds, curvature shrinks by e^(-20) to ~1.03e-9.",
                    "solution_python": "import math\nw = 0.5 * math.exp(-20.0)\nprint(f'ANSWER={w:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Exponentiate -2 * 10 = -20", "latex": r"|\Omega - 1| = 0.5\,e^{-20}"},
                        {"step": 2, "note": "Flatness suppression", "latex": r"\boxed{\color{#4ade80}{|\Omega - 1| \approx 1.0306 \times 10^{-9}}}"},
                    ],
                },
                {
                    "id": "prob_cosmo_inf_growth",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "What minimum N_efold suppresses omega_0 = 1.0 down to omega_dev = 1.0e-52?",
                    "hint": "Solve exp(-2*N) = 1e-52 => N = -ln(1e-52) / 2.",
                    "common_pitfall": "Taking base-10 log without converting by ln(10).",
                    "explanation": "N_efold = 52 * ln(10) / 2 ~ 59.87 e-folds, which is the famous ~60 e-fold bound.",
                    "solution_python": "import math\nN = -math.log(1.0e-52) / 2.0\nprint(f'ANSWER={N:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Invert exponential", "latex": r"N_e = -\frac{\ln(10^{-52})}{2}"},
                        {"step": 2, "note": "Threshold e-folds", "latex": r"\boxed{\color{#4ade80}{N_e \approx 59.87}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_cosmo_bao_growth",
            part_num=2,
            slug="bao-ruler-and-linear-growth",
            chapter_title="Baryon Acoustic Oscillations (BAO) & Linear Matter Growth Rate",
            chapter_summary="Measuring dark energy evolution with the 150 Mpc fossil sound ruler in galaxy clustering and gravitational growth rates.",
            order_idx=6,
            pillar="frontier_b",
            lesson_id="les_cosmo_bao_growth",
            title="Cosmology 6: BAO Standard Ruler & Structure Growth Index",
            level="undergrad",
            source_refs=["eq_friedmann_flat"],
            equations=[
                {"lhs": "f_growth", "rhs": "Omega_mz**gamma_gr", "vars": {"f_growth": "1", "Omega_mz": "1", "gamma_gr": "1"}},
            ],
            intuition=(
                "The same acoustic shell that froze into the CMB left an excess of galaxies ~150 Mpc around primordial overdensities. "
                "Meanwhile, gravity competes against dark-energy acceleration so linear density growth d(ln D)/d(ln a) scales tightly as Omega_m(z)^0.55 in General Relativity."
            ),
            variables=[
                {"symbol": "f_growth", "units": "1", "meaning": "Linear cosmological structure growth rate f = d ln(delta)/d ln(a)"},
                {"symbol": "Omega_mz", "units": "1", "meaning": "Matter density fraction Omega_m(z) at redshift z"},
                {"symbol": "gamma_gr", "units": "1", "meaning": "Linder gravitational growth index (~0.55 in GR)"},
            ],
            regime_limits="Linear perturbation regime k < 0.1 h/Mpc; modified gravity theories predict shifted gamma_gr away from 0.55.",
            derivation_steps=[
                "Perturb the Friedmann fluid equations to track dark-matter density contrast delta(t) = d(rho)/rho.",
                "In matter-dominated eras Omega_m ~ 1, delta scales as scale factor a so f_growth = 1.",
                "When dark energy raises expansion friction, growth slows to Linder approximation f_growth ~ Omega_m(z)^gamma_gr.",
            ],
            universe_anchor="DESI, SDSS/BOSS, and Euclid galaxy redshift surveys use BAO + redshift-space distortions to test GR via f*sigma_8 and gamma_gr ~ 0.55.",
            worked_example={
                "prompt": "Compute today's linear growth rate f_growth in flat LCDM with Omega_mz = 0.315 and gamma_gr = 0.55.",
                "solution_python": "f = 0.315 ** 0.55\nprint(f'ANSWER={f:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Both Omega_m and exponent are dimensionless ratios", "latex": r"\color{#38bdf8}{f_{\text{growth}}} = (\color{#fb7185}{\cancel{0.315}})^{0.55}"},
                    {"step": 2, "note": "Box modern suppressed growth rate (< 1 due to dark energy)", "latex": r"\boxed{\color{#4ade80}{f_{\text{growth}} \approx 5.3005 \times 10^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cosmo_bao_z1",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At redshift z = 1, matter density fraction rises to Omega_mz = 0.785. Compute f_growth for gamma_gr = 0.55.",
                    "hint": "Evaluate 0.785**0.55.",
                    "common_pitfall": "Multiplying 0.785 * 0.55 instead of raising to exponent 0.55.",
                    "explanation": "At z = 1 matter dominates more strongly, raising growth rate to ~0.875.",
                    "solution_python": "f = 0.785 ** 0.55\nprint(f'ANSWER={f:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate power law", "latex": r"f_{\text{growth}} = 0.785^{0.55}"},
                        {"step": 2, "note": "Higher z growth rate", "latex": r"\boxed{\color{#4ade80}{f_{\text{growth}} \approx 8.7531 \times 10^{-1}}}"},
                    ],
                },
                {
                    "id": "prob_cosmo_bao_dgp",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A modified-gravity model predicts gamma_gr = 0.68 at Omega_mz = 0.315. Compute its lower growth rate f_growth.",
                    "hint": "Evaluate 0.315**0.68.",
                    "common_pitfall": "Expecting larger gamma to increase f when Omega_mz < 1.",
                    "explanation": "Because 0 < 0.315 < 1, raising gamma_gr to 0.68 lowers growth to ~0.4557.",
                    "solution_python": "f = 0.315 ** 0.68\nprint(f'ANSWER={f:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Base < 1 drops faster with higher exponent", "latex": r"f_{\text{DGP}} = 0.315^{0.68}"},
                        {"step": 2, "note": "Distinguishable from GR", "latex": r"\boxed{\color{#4ade80}{f_{\text{DGP}} \approx 4.5567 \times 10^{-1}}}"},
                    ],
                },
            ],
        ),

        # =====================================================================
        # CHEMISTRY EXPANSION (part_num=15)
        # =====================================================================
        _make_spec(
            chapter_id="ch_chem_periodic_ionization",
            part_num=15,
            slug="chemistry-orbital-screening-ionization",
            chapter_title="Atomic Orbitals, Effective Nuclear Charge & Ionization Energy",
            chapter_summary="Why electron shielding across shells governs periodic ionization trends and chemical bond valency.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_chem_periodic_ionization",
            title="Chemistry 1: Effective Charge Screening & Ionization Energy",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "I_ion", "rhs": "R_ryd * Z_eff**2 / n_shell**2", "vars": {"I_ion": "J", "R_ryd": "J", "Z_eff": "1", "n_shell": "1"}},
            ],
            intuition=(
                "An outer valence electron does not feel the full +Z charge of the atomic nucleus—inner shell electrons screen much of that attraction down to Z_eff. "
                "Across a periodic table row, Z_eff grows while shell n stays fixed, tightening the atom and climbing ionization energy ~ Z_eff^2 / n^2."
            ),
            variables=[
                {"symbol": "I_ion", "units": "J", "meaning": "Binding ionization energy required to remove valence electron"},
                {"symbol": "R_ryd", "units": "J", "meaning": "Rydberg energy scale (~2.17987e-18 J = 13.6057 eV)"},
                {"symbol": "Z_eff", "units": "1", "meaning": "Slater screened effective nuclear charge Z - sigma"},
                {"symbol": "n_shell", "units": "1", "meaning": "Principal valence quantum shell number"},
            ],
            regime_limits="Slater-screened hydrogenic scaling explains periodic trends cleanly; multi-electron spin exchange causes small subshell dips (Be->B, N->O).",
            derivation_steps=[
                "Replace bare atomic charge Z with inner-electron screened charge Z_eff = Z - sigma in the radial Coulomb potential.",
                "Substitute Z -> Z_eff inside Bohr orbital energy scale E_n = -R_ryd * Z_eff^2 / n_shell^2.",
                "Notice units stay strictly in Joules since both Z_eff and n_shell are dimensionless.",
            ],
            universe_anchor="Explains why alkali metals (Z_eff ~ 2.2 in high n shells) donate electrons explosively while noble gases lock valence electrons tight.",
            worked_example={
                "prompt": "Compute approximate valence binding energy I_ion (in Joules) for Lithium valence electron with Z_eff = 1.30 in shell n_shell = 2 (R_ryd = 2.17987e-18 J).",
                "solution_python": "I = 2.17987e-18 * (1.30**2) / (2**2)\nprint(f'ANSWER={I:.6e} UNIT=J')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Keep Joule unit while dividing dimensionless Z_eff^2/n^2", "latex": r"\color{#38bdf8}{I_{\text{ion}}} = 2.1799\times 10^{-18}\,\text{J}\cdot\frac{\color{#fb7185}{\cancel{1.30^2}}}{\color{#fb7185}{\cancel{2^2}}}"},
                    {"step": 2, "note": "Match ~5.4 eV Lithium experimental scale", "latex": r"\boxed{\color{#4ade80}{I_{\text{ion}} \approx 9.2099 \times 10^{-19}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_chem_ion_neon",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "For n_shell = 2 and Z_eff = 5.85 (Ne-like screening), compute I_ion in Joules (R_ryd = 2.17987e-18 J).",
                    "hint": "Evaluate 2.17987e-18 * (5.85**2) / 4.",
                    "common_pitfall": "Forgetting to square Z_eff or n_shell.",
                    "explanation": "Increased Z_eff across Period 2 multiplies binding energy over 20x cleanly.",
                    "solution_python": "I = 2.17987e-18 * (5.85**2) / 4.0\nprint(f'ANSWER={I:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Substitute Z_eff = 5.85, n = 2", "latex": r"I_{\text{ion}} = 2.1799\times 10^{-18}\,\text{J}\cdot\frac{34.2225}{4}"},
                        {"step": 2, "note": "Boxed Joule energy", "latex": r"\boxed{\color{#4ade80}{I_{\text{ion}} \approx 1.8650 \times 10^{-17}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_chem_ion_na",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Stepping down to Period 3 (n_shell = 3) with Z_eff = 2.20, compute I_ion in Joules.",
                    "hint": "Divide by 3^2 = 9.",
                    "common_pitfall": "Dividing by n=3 instead of n^2=9.",
                    "explanation": "Stepping up a shell drops binding to ~1.17e-18 J, making Sodium reactive.",
                    "solution_python": "I = 2.17987e-18 * (2.20**2) / 9.0\nprint(f'ANSWER={I:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Divide 2.20^2 by 9", "latex": r"I_{\text{ion}} = 2.1799\times 10^{-18}\cdot\frac{4.84}{9}\,\text{J}"},
                        {"step": 2, "note": "Alkali valence energy", "latex": r"\boxed{\color{#4ade80}{I_{\text{ion}} \approx 1.1723 \times 10^{-18}\ \text{J}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_chem_equilibrium_vant_hoff",
            part_num=15,
            slug="chemical-equilibrium-constant",
            chapter_title="Chemical Equilibrium Constant (K_eq) & Free-Energy Balance",
            chapter_summary="How Gibbs standard free energy quantitatively sets product-to-reactant equilibrium ratios across temperatures.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_chem_equilibrium_vant_hoff",
            title="Chemistry 2: Chemical Equilibrium Constant K_eq",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "K_eq", "rhs": "exp(-dG_std / (R_gas * T_kel))", "vars": {"K_eq": "1", "dG_std": "J/mol", "R_gas": "J/(mol*K)", "T_kel": "K"}},
            ],
            intuition=(
                "Even strongly favorable reactions do not convert 100% of reactants—forward and reverse rates reach a dynamic stalemate determined exponentially by how far Gibbs standard energy sits below thermal energy R*T."
            ),
            variables=[
                {"symbol": "K_eq", "units": "1", "meaning": "Dimensionless thermodynamic equilibrium constant"},
                {"symbol": "dG_std", "units": "J/mol", "meaning": "Standard molar Gibbs free energy of reaction"},
                {"symbol": "R_gas", "units": "J/(mol*K)", "meaning": "Universal molar gas constant (8.31446 J/(mol*K))"},
                {"symbol": "T_kel", "units": "K", "meaning": "Absolute reaction temperature in Kelvin"},
            ],
            regime_limits="Ideal activity regime; real ionic solutions at high molarity require activity coefficients gamma_i.",
            derivation_steps=[
                "Express chemical potential mu_i = mu_i^0 + R*T*ln(a_i) for reactants and products.",
                "At equilibrium, sum(nu_i * mu_i) = 0 gives dG_std = -R_gas * T_kel * ln(K_eq).",
                "Exponentiate and confirm units inside exp(...) cancel completely: (J/mol) / (J/mol) = 1.",
            ],
            universe_anchor="Controls Haber-Bosch industrial fertilizer yields, ocean carbonate dissolving, and hemoglobin oxygen saturation equilibria.",
            worked_example={
                "prompt": "Compute equilibrium constant K_eq at T_kel = 298.15 K when standard Gibbs free energy is dG_std = -11400.0 J/mol (R_gas = 8.31446 J/(mol*K)).",
                "solution_python": (
                    "import math\n"
                    "K = math.exp(-(-11400.0) / (8.31446 * 298.15))\n"
                    "print(f'ANSWER={K:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel J/mol and Kelvin inside the exponent", "latex": r"\color{#38bdf8}{K_{\text{eq}}} = \exp\!\left(\frac{+11{,}400\,\color{#fb7185}{\cancel{\text{J/mol}}}}{8.3145\,\color{#fb7185}{\cancel{\text{J/(mol}\cdot\text{K)}}}\cdot 298.15\,\color{#fb7185}{\cancel{\text{K}}}}\right)"},
                    {"step": 2, "note": "Negative dG pushes K_eq sharply above 1", "latex": r"\boxed{\color{#4ade80}{K_{\text{eq}} \approx 9.9410 \times 10^1}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_chem_keq_pos",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If dG_std = +5700.0 J/mol at T_kel = 298.15 K, find K_eq (< 1 reactant-favored).",
                    "hint": "Evaluate math.exp(-5700 / (8.31446 * 298.15)).",
                    "common_pitfall": "Dropping the negative sign in exp(-dG/RT).",
                    "explanation": "Positive dG_std gives K_eq ~ 0.1003, showing 10x reactant preference at equilibrium.",
                    "solution_python": "import math\nK = math.exp(-5700.0 / (8.31446 * 298.15))\nprint(f'ANSWER={K:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute -5700 / 2478.96 ~ -2.299", "latex": r"K_{\text{eq}} = e^{-2.2993}"},
                        {"step": 2, "note": "Reactant-favored constant", "latex": r"\boxed{\color{#4ade80}{K_{\text{eq}} \approx 1.0033 \times 10^{-1}}}"},
                    ],
                },
                {
                    "id": "prob_chem_keq_hot",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Doubling temperature to T_kel = 596.30 K with dG_std = -11400.0 J/mol changes K_eq to what value?",
                    "hint": "Higher T brings K_eq closer to 1.",
                    "common_pitfall": "Assuming hotter reactions always give higher K_eq.",
                    "explanation": "K_eq = sqrt(99.41) ~ 9.9704, showing Le Chatelier suppression of exothermic favorability.",
                    "solution_python": "import math\nK = math.exp(11400.0 / (8.31446 * 596.30))\nprint(f'ANSWER={K:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Halve the exponent", "latex": r"K_{\text{eq}} = e^{4.5987 / 2}"},
                        {"step": 2, "note": "Shifted K_eq", "latex": r"\boxed{\color{#4ade80}{K_{\text{eq}} \approx 9.9704}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_chem_acid_base_henderson",
            part_num=15,
            slug="acid-base-ph-buffers",
            chapter_title="Acids, Bases, Logarithmic pH & Henderson-Hasselbalch Buffers",
            chapter_summary="How weak-acid conjugate pairs absorb acid/base shocks to lock blood pH and ocean chemistry steady.",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_chem_acid_base_henderson",
            title="Chemistry 3: pH Scale & Buffer Henderson-Hasselbalch Law",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "pH_val", "rhs": "pKa_val + log(A_base / HA_acid) / log(10)", "vars": {"pH_val": "1", "pKa_val": "1", "A_base": "mol", "HA_acid": "mol"}},
            ],
            intuition=(
                "Protons span more than 14 orders of magnitude in aqueous solution, so chemists compress H+ activity into log10 pH. "
                "Mixing equal conjugate base A- and weak acid HA creates a buffer anchored right at pH = pKa that resists added strong acid."
            ),
            variables=[
                {"symbol": "pH_val", "units": "1", "meaning": "Logarithmic acidity index (-log10 [H+])"},
                {"symbol": "pKa_val", "units": "1", "meaning": "Weak acid dissociation constant index (-log10 Ka)"},
                {"symbol": "A_base", "units": "mol", "meaning": "Conjugate base moles in shared buffer volume"},
                {"symbol": "HA_acid", "units": "mol", "meaning": "Protonated weak acid moles in shared buffer volume"},
            ],
            regime_limits="Accurate inside buffer window pKa +/- 1.5; breaks at extreme dilution where water auto-ionization (10^-7 M) competes.",
            derivation_steps=[
                "Take -log10 of acid equilibrium Ka = [H+][A-] / [HA] to split pKa = pH - log10([A-]/[HA]).",
                "Cancel shared solution volume V cleanly inside [A-]/[HA] = (n_A/V)/(n_HA/V) = A_base / HA_acid.",
                "Verify dimensionless log argument mol / mol = 1.",
            ],
            universe_anchor="Human arterial blood uses the bicarbonate buffer (pKa ~ 6.1, ~20:1 ratio) to hold life-critical pH tightly at 7.40.",
            worked_example={
                "prompt": "Find buffer pH_val for acetic acid (pKa_val = 4.76) with A_base = 0.30 mol and HA_acid = 0.15 mol.",
                "solution_python": (
                    "import math\n"
                    "ph = 4.76 + math.log10(0.30 / 0.15)\n"
                    "print(f'ANSWER={ph:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel moles inside ratio 0.30/0.15 = 2", "latex": r"\color{#38bdf8}{\text{pH}} = 4.76 + \log_{10}\!\left(\frac{0.30\,\color{#fb7185}{\cancel{\text{mol}}}}{0.15\,\color{#fb7185}{\cancel{\text{mol}}}}\right)"},
                    {"step": 2, "note": "Add log10(2) ~ 0.3010", "latex": r"\boxed{\color{#4ade80}{\text{pH} \approx 5.0610}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_chem_ph_equal",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "When conjugate base matches weak acid (A_base = 0.25 mol, HA_acid = 0.25 mol) for lactic acid (pKa_val = 3.86), what is pH_val?",
                    "hint": "log10(1) = 0.",
                    "common_pitfall": "Thinking equal mixtures always give pH = 7.",
                    "explanation": "At half-equivalence [A-] = [HA], log10(1) = 0 so pH equals pKa_val = 3.86.",
                    "solution_python": "ph = 3.86 + 0.0\nprint(f'ANSWER={ph:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Ratio is 1 -> log10(1) = 0", "latex": r"\text{pH} = 3.86 + \log_{10}(1)"},
                        {"step": 2, "note": "Peak buffer midpoint", "latex": r"\boxed{\color{#4ade80}{\text{pH} = 3.860}}"},
                    ],
                },
                {
                    "id": "prob_chem_ph_blood",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compute blood pH_val for bicarbonate pKa_val = 6.10 when ratio A_base/HA_acid = 20.0 (e.g. 0.20 mol / 0.01 mol).",
                    "hint": "Evaluate 6.10 + math.log10(20.0).",
                    "common_pitfall": "Using natural ln(20) instead of base-10 log10(20).",
                    "explanation": "log10(20) ~ 1.301 gives 6.10 + 1.301 = 7.401 healthy blood pH!",
                    "solution_python": "import math\nph = 6.10 + math.log10(20.0)\nprint(f'ANSWER={ph:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate base-10 log of 20", "latex": r"\text{pH} = 6.10 + 1.3010"},
                        {"step": 2, "note": "Physiological arterial pH", "latex": r"\boxed{\color{#4ade80}{\text{pH} \approx 7.4010}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_chem_electrochem_nernst",
            part_num=15,
            slug="electrochemistry-nernst-potential",
            chapter_title="Electrochemistry, Faraday Work & the Nernst Battery Voltage Law",
            chapter_summary="Translating chemical reaction free energy directly into electrical voltage in batteries, fuel cells & corrosion.",
            order_idx=4,
            pillar="frontier_c",
            lesson_id="les_chem_electrochem_nernst",
            title="Chemistry 4: Electrochemistry & Nernst Cell Voltage",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "E_cell", "rhs": "E_std - (V_therm / n_elec) * log(Q_rxn)", "vars": {"E_cell": "V", "E_std": "V", "V_therm": "V", "n_elec": "1", "Q_rxn": "1"}},
            ],
            intuition=(
                "An electrochemical cell converts chemical Gibbs energy -dG directly into electrical work n*F*E_cell per mole of electrons pushed across a circuit. "
                "As reactants deplete and reaction quotient Q_rxn builds up, thermal entropy V_therm = R*T/F drags voltage smoothly downward until equilibrium hits zero volts."
            ),
            variables=[
                {"symbol": "E_cell", "units": "V", "meaning": "Measured open-circuit electrochemical potential"},
                {"symbol": "E_std", "units": "V", "meaning": "Standard-state redox cell potential (at Q = 1)"},
                {"symbol": "V_therm", "units": "V", "meaning": "Thermal voltage scale R*T/F (~0.02569 V at 298.15 K)"},
                {"symbol": "n_elec", "units": "1", "meaning": "Moles of electrons transferred per reaction step"},
                {"symbol": "Q_rxn", "units": "1", "meaning": "Instantaneous product-to-reactant activity quotient"},
            ],
            regime_limits="Open-circuit equilibrium potential; under heavy load current, internal resistance I*R and mass-transport polarization drop terminal voltage below E_cell.",
            derivation_steps=[
                "Equate reversible electrical work -n*F*E_cell = dG = dG^0 + R*T*ln(Q_rxn).",
                "Divide both sides by -n*F to identify E_std = -dG^0/(n*F) and thermal voltage scale V_therm = R*T/F.",
                "Verify every term shares Volts strictly since n_elec and ln(Q_rxn) are dimensionless.",
            ],
            universe_anchor="Governs lithium-ion EV battery voltage sag, hydrogen fuel cells, oxygen sensors in exhaust pipes, and galactic corrosion potentials.",
            worked_example={
                "prompt": "Find Daniell cell voltage E_cell (V) at 298 K (V_therm = 0.025693 V) with E_std = 1.10 V, n_elec = 2 electrons, and Q_rxn = 10.0.",
                "solution_python": (
                    "import math\n"
                    "E = 1.10 - (0.025693 / 2.0) * math.log(10.0)\n"
                    "print(f'ANSWER={E:.6e} UNIT=V')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Keep Volts on V_therm while dividing dimensionless electron count n=2", "latex": r"\color{#38bdf8}{E_{\text{cell}}} = 1.10\,\text{V} - \frac{0.02569\,\text{V}}{\color{#fb7185}{\cancel{2}}}\ln(10)"},
                    {"step": 2, "note": "Voltage drops by ~0.0296 V per decade of Q", "latex": r"\boxed{\color{#4ade80}{E_{\text{cell}} \approx 1.0704\ \text{V}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_chem_nernst_boost",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If reactant excess drives Q_rxn = 0.01 (E_std = 1.10 V, V_therm = 0.025693 V, n_elec = 2), calculate elevated E_cell (V).",
                    "hint": "Notice ln(0.01) is negative, raising E_cell above 1.10 V.",
                    "common_pitfall": "Applying the wrong sign when Q_rxn < 1.",
                    "explanation": "Rich reactants raise open-circuit voltage to ~1.1592 V.",
                    "solution_python": "import math\nE = 1.10 - (0.025693 / 2.0) * math.log(0.01)\nprint(f'ANSWER={E:.6e} UNIT=V')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Subtract negative ln(0.01) -> positive boost", "latex": r"E_{\text{cell}} = 1.10 - 0.01285(-4.6052)\,\text{V}"},
                        {"step": 2, "note": "Boosted cell voltage", "latex": r"\boxed{\color{#4ade80}{E_{\text{cell}} \approx 1.1592\ \text{V}}}"},
                    ],
                },
                {
                    "id": "prob_chem_nernst_li",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "For a 1-electron (n_elec = 1) Li-ion step with E_std = 3.70 V, V_therm = 0.025693 V, and Q_rxn = 100, compute E_cell (V).",
                    "hint": "Use n_elec = 1 and math.log(100).",
                    "common_pitfall": "Mixing ln vs log10.",
                    "explanation": "Voltage drops by 2 * 0.0592 V ~ 0.1183 V down to ~3.5817 V.",
                    "solution_python": "import math\nE = 3.70 - 0.025693 * math.log(100.0)\nprint(f'ANSWER={E:.6e} UNIT=V')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate n=1 decade drop", "latex": r"E_{\text{cell}} = 3.70 - 0.02569\,(4.6052)\,\text{V}"},
                        {"step": 2, "note": "Boxed Li voltage", "latex": r"\boxed{\color{#4ade80}{E_{\text{cell}} \approx 3.5817\ \text{V}}}"},
                    ],
                },
            ],
        ),

        # =====================================================================
        # BIOLOGY & NEUROSCIENCE EXPANSION (part_num=16)
        # =====================================================================
        _make_spec(
            chapter_id="ch_bio_nernst_hodgkin",
            part_num=16,
            slug="neuroscience-membrane-nernst-potential",
            chapter_title="Neuroscience: Ion Channels, Nernst Membrane Equilibrium & Action Potentials",
            chapter_summary="Why neurons charge across lipid membranes to ~-70 mV and fire all-or-nothing electric spikes via K+ vs Na+ channel gates.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_bio_nernst_hodgkin",
            title="Biology & Neuro 1: Neural Ion Membrane Equilibrium",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "V_mem", "rhs": "(V_therm / z_val) * log(C_out / C_in)", "vars": {"V_mem": "V", "V_therm": "V", "z_val": "1", "C_out": "mol", "C_in": "mol"}},
            ],
            intuition=(
                "Every neuron is a tiny salty battery: pumps pack potassium K+ inside and sodium Na+ outside. "
                "Diffusion tries to push K+ outward down its concentration ratio until an electrical voltage V_mem pulls the positive ions back in exact balance."
            ),
            variables=[
                {"symbol": "V_mem", "units": "V", "meaning": "Transmembrane equilibrium reversal potential (inside vs outside)"},
                {"symbol": "V_therm", "units": "V", "meaning": "Thermal ion voltage k_B*T/e (~0.0267 V at 310 K body temp)"},
                {"symbol": "z_val", "units": "1", "meaning": "Signed valence charge of diffusing ion (+1 for K+/Na+, -1 for Cl-)"},
                {"symbol": "C_out", "units": "mol", "meaning": "Extracellular ion amount in fixed volume"},
                {"symbol": "C_in", "units": "mol", "meaning": "Intracellular ion amount in matching volume"},
            ],
            regime_limits="Single-ion permeability equilibrium; multi-ion resting neurons require the weighted Goldman-Hodgkin-Katz conductance formula.",
            derivation_steps=[
                "Balance chemical concentration gradient force k_B*T*ln(C_out/C_in) against electrical energy z_val * q_e * V_mem.",
                "Divide by z_val * q_e with V_therm = k_B*T / q_e = R*T / F.",
                "Verify units: V_therm [V] times dimensionless log(mol/mol) yields Volts cleanly.",
            ],
            universe_anchor="Explains why mammalian neurons rest near -70 mV (K+ dominated) yet shoot rapidly toward +50 mV (Na+ channel rush) during every heartbeat and thought.",
            worked_example={
                "prompt": "At body temperature (V_therm = 0.026715 V), find potassium (z_val = 1) equilibrium potential V_mem (V) with C_out = 4.0 mol and C_in = 140.0 mol.",
                "solution_python": "import math\nV = 0.026715 * math.log(4.0 / 140.0)\nprint(f'ANSWER={V:.6e} UNIT=V')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Cancel concentration moles inside log ratio 4/140", "latex": r"\color{#38bdf8}{V_K} = (0.026715\,\text{V})\ln\!\left(\frac{4\,\color{#fb7185}{\cancel{\text{mol}}}}{140\,\color{#fb7185}{\cancel{\text{mol}}}}\right)"},
                    {"step": 2, "note": "Negative ~ -95 mV potassium equilibrium", "latex": r"\boxed{\color{#4ade80}{V_K \approx -9.4981 \times 10^{-2}\ \text{V}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_bio_na_spike",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute sodium Na+ (z_val = 1, V_therm = 0.026715 V) spike peak potential V_mem (V) for C_out = 145.0 mol and C_in = 15.0 mol.",
                    "hint": "Notice C_out > C_in flips V_mem positive.",
                    "common_pitfall": "Inverting C_out/C_in and getting negative Na+ voltage.",
                    "explanation": "When Na+ gates open, V_mem pulls positively toward +60.6 mV (+0.0606 V).",
                    "solution_python": "import math\nV = 0.026715 * math.log(145.0 / 15.0)\nprint(f'ANSWER={V:.6e} UNIT=V')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute ln(145/15) = +2.2687", "latex": r"V_{\text{Na}} = 0.026715\,(2.2687)\,\text{V}"},
                        {"step": 2, "note": "Action potential spike target", "latex": r"\boxed{\color{#4ade80}{V_{\text{Na}} \approx +6.0608 \times 10^{-2}\ \text{V}}}"},
                    ],
                },
                {
                    "id": "prob_bio_ca_valence",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "For divalent calcium Ca2+ (z_val = 2, V_therm = 0.026715 V) with C_out = 2.0 mol and C_in = 1.0e-4 mol, compute V_mem (V).",
                    "hint": "Divide V_therm by z_val = 2.",
                    "common_pitfall": "Using z_val = 1 instead of 2 for Ca2+.",
                    "explanation": "Halving slope due to +2 charge yields ~+0.1323 V driving synaptic release.",
                    "solution_python": "import math\nV = (0.026715 / 2.0) * math.log(2.0 / 1.0e-4)\nprint(f'ANSWER={V:.6e} UNIT=V')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Divide thermal voltage by valence 2", "latex": r"V_{\text{Ca}} = \frac{0.026715}{2}\ln(20000)\,\text{V}"},
                        {"step": 2, "note": "Strong positive calcium drive", "latex": r"\boxed{\color{#4ade80}{V_{\text{Ca}} \approx +1.3229 \times 10^{-1}\ \text{V}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_bio_predator_prey",
            part_num=16,
            slug="lotka-volterra-predator-prey-ecology",
            chapter_title="Ecology: Lotka-Volterra Predator-Prey Cycles & Coexistence Equilibrium",
            chapter_summary="How coupled birth and predation differential equations generate perpetual oscillations in ecosystems and conserved orbit invariants.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_bio_predator_prey",
            title="Biology & Neuro 2: Predator-Prey Cycles & Oscillation Period",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "T_cycle", "rhs": "2 * pi / sqrt(alpha_prey * gamma_pred)", "vars": {"T_cycle": "s", "pi": "1", "alpha_prey": "s^-1", "gamma_pred": "s^-1"}},
            ],
            intuition=(
                "More rabbits feed more foxes; more foxes eat down rabbits; starved foxes decline; rabbits rebound. "
                "Near coexistence equilibrium, linearized predator-prey waves oscillate like a harmonic spring whose frequency is the geometric mean sqrt(birth_rate * death_rate)!"
            ),
            variables=[
                {"symbol": "T_cycle", "units": "s", "meaning": "Small-amplitude ecological predator-prey cycle period"},
                {"symbol": "pi", "units": "1", "meaning": "Circle constant pi (~3.14159)"},
                {"symbol": "alpha_prey", "units": "s^-1", "meaning": "Prey intrinsic reproduction rate"},
                {"symbol": "gamma_pred", "units": "s^-1", "meaning": "Predator natural starvation decay rate"},
            ],
            regime_limits="Small oscillations around coexistence fixed point; large nonlinear swings stretch period and suffer stochastic extinction if minimum population hits < 1 individual.",
            derivation_steps=[
                "Linearize dX/dt = alpha*X - beta*X*Y and dY/dt = delta*X*Y - gamma*Y around fixed point (X*, Y*) = (gamma/delta, alpha/beta).",
                "Jacobian eigenvalues at fixed point equal purely imaginary +/- i*sqrt(alpha_prey * gamma_pred).",
                "Invert angular frequency omega = sqrt(alpha_prey * gamma_pred) cleanly into period T_cycle = 2*pi/omega [s].",
            ],
            universe_anchor="Classic Hudson Bay lynx-hare trapping logs, marine plankton blooms, and phage-bacteria predator loops follow this exact harmonic coupling.",
            worked_example={
                "prompt": "Compute oscillation period T_cycle (in s) when prey birth rate alpha_prey = 4.0e-8 s^-1 and predator decay rate gamma_pred = 9.0e-8 s^-1.",
                "solution_python": (
                    "import math\n"
                    "T = 2.0 * math.pi / math.sqrt(4.0e-8 * 9.0e-8)\n"
                    "print(f'ANSWER={T:.6e} UNIT=s')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Extract s^-1 cleanly from sqrt(s^-1 * s^-1)", "latex": r"\color{#38bdf8}{T_{\text{cycle}}} = \frac{2\pi}{\sqrt{(4\times 10^{-8})(9\times 10^{-8})}\,\color{#fb7185}{\cancel{\text{s}^{-1}}}}"},
                    {"step": 2, "note": "Yields ~1.047e8 seconds (~3.3 years)", "latex": r"\boxed{\color{#4ade80}{T_{\text{cycle}} \approx 1.0472 \times 10^8\ \text{s}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_bio_pp_fast",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "For microbial phage-bacteria waves with alpha_prey = 1.0e-3 s^-1 and gamma_pred = 4.0e-4 s^-1, compute period T_cycle in seconds.",
                    "hint": "Compute 2*pi / sqrt(4e-7).",
                    "common_pitfall": "Using arithmetic mean instead of geometric mean sqrt(alpha * gamma).",
                    "explanation": "Period is ~9,935 seconds (~2.76 hours).",
                    "solution_python": "import math\nT = 2.0 * math.pi / math.sqrt(1.0e-3 * 4.0e-4)\nprint(f'ANSWER={T:.6e} UNIT=s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate sqrt(4e-7) = 6.3246e-4 s^-1", "latex": r"T_{\text{cycle}} = \frac{2\pi}{6.3246\times 10^{-4}\,\text{s}^{-1}}"},
                        {"step": 2, "note": "Microbial wave period", "latex": r"\boxed{\color{#4ade80}{T_{\text{cycle}} \approx 9.9346 \times 10^3\ \text{s}}}"},
                    ],
                },
                {
                    "id": "prob_bio_pp_double",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "If both alpha_prey and gamma_pred double from alpha_prey=4e-8, gamma_pred=9e-8 to 8e-8 and 18e-8 s^-1, compute new period T_cycle (s).",
                    "hint": "Period halves directly when both rates double.",
                    "common_pitfall": "Dividing by sqrt(2) instead of 2 when BOTH rates double.",
                    "explanation": "Geometric mean doubles cleanly, cutting cycle time in half to ~5.236e7 s.",
                    "solution_python": "import math\nT = 2.0 * math.pi / math.sqrt(8.0e-8 * 1.8e-7)\nprint(f'ANSWER={T:.6e} UNIT=s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Doubling both inside sqrt pulls out factor 2", "latex": r"T' = \frac{T}{2}"},
                        {"step": 2, "note": "Halved cycle time", "latex": r"\boxed{\color{#4ade80}{T_{\text{cycle}} \approx 5.2360 \times 10^7\ \text{s}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_bio_hardy_weinberg",
            part_num=16,
            slug="hardy-weinberg-population-genetics",
            chapter_title="Population Genetics: Hardy-Weinberg Equilibrium & Selection Carriers",
            chapter_summary="How random Mendelian mating preserves allele frequencies across generations and predicts hidden recessive carrier pools.",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_bio_hardy_weinberg",
            title="Biology & Neuro 3: Hardy-Weinberg Carrier Law",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "f_hetero", "rhs": "2 * p_freq * (1 - p_freq)", "vars": {"f_hetero": "1", "p_freq": "1"}},
            ],
            intuition=(
                "Sexually reproducing populations shuffle chromosomes cleanly like cards each generation: absent mutation, migration, selection, or drift, allele frequencies stay frozen forever while recessive carriers outnumber affected homozygotes enormously via 2*p*q."
            ),
            variables=[
                {"symbol": "f_hetero", "units": "1", "meaning": "Heterozygote carrier genotype frequency (2pq)"},
                {"symbol": "p_freq", "units": "1", "meaning": "Dominant allele fraction p in gene pool (0 <= p <= 1)"},
            ],
            regime_limits="Assumes infinitely large random-mating diploid population without selection, migration, or genetic drift.",
            derivation_steps=[
                "Pair maternal allele choice (p or q = 1-p) independently with paternal allele choice: (p + q)^2 = p^2 + 2*p*q + q^2 = 1.",
                "Notice heterozygotes combine both orders (Aa or aA) yielding 2*p*(1 - p).",
                "Maximum carrier diversity occurs symmetrically at p = 0.50 where f_hetero = 0.50.",
            ],
            universe_anchor="Allows clinical geneticists to compute ~1-in-25 Cystic Fibrosis carrier prevalence directly from ~1-in-2,500 recessive incidence (q^2 = 1/2500 -> q = 1/50 -> 2pq ~ 0.0392).",
            worked_example={
                "prompt": "A rare recessive condition affects q^2 = 1/10000 births (recessive frequency q = 0.01, so p_freq = 0.99). Find heterozygote carrier fraction f_hetero.",
                "solution_python": "f = 2.0 * 0.99 * (1.0 - 0.99)\nprint(f'ANSWER={f:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Substitute q = 1 - p = 0.01", "latex": r"\color{#38bdf8}{f_{\text{hetero}}} = 2(0.99)(\color{#fb7185}{\cancel{1 - 0.99}}0.01)"},
                    {"step": 2, "note": "~1.98% of population carries one copy (198x affected count!)", "latex": r"\boxed{\color{#4ade80}{f_{\text{hetero}} = 1.9800 \times 10^{-2}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_bio_hw_cf",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "When recessive frequency is q = 0.02 (p_freq = 0.98), calculate carrier frequency f_hetero.",
                    "hint": "Evaluate 2 * 0.98 * 0.02.",
                    "common_pitfall": "Forgetting factor 2 in 2*p*q.",
                    "explanation": "Carriers represent 2*0.98*0.02 = 3.92% (~1 in 25.5 people).",
                    "solution_python": "f = 2.0 * 0.98 * 0.02\nprint(f'ANSWER={f:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 2 * 0.98 * 0.02", "latex": r"2pq = 2(0.98)(0.02)"},
                        {"step": 2, "note": "Carrier fraction", "latex": r"\boxed{\color{#4ade80}{f_{\text{hetero}} = 3.9200 \times 10^{-2}}}"},
                    ],
                },
                {
                    "id": "prob_bio_hw_peak",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find maximum heterozygote frequency f_hetero at allele balance p_freq = 0.50.",
                    "hint": "2 * 0.5 * 0.5.",
                    "common_pitfall": "Returning 0.25 instead of 0.50.",
                    "explanation": "Exactly 50% of individuals are heterozygotes at p = q = 0.5.",
                    "solution_python": "f = 2.0 * 0.5 * 0.5\nprint(f'ANSWER={f:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Equal alleles p=q=0.5", "latex": r"2(0.5)(0.5) = 0.50"},
                        {"step": 2, "note": "Maximum diversity", "latex": r"\boxed{\color{#4ade80}{f_{\text{hetero}} = 5.0000 \times 10^{-1}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_bio_hill_allostery",
            part_num=16,
            slug="cooperative-hill-binding-hemoglobin",
            chapter_title="Molecular Cooperativity: The Hill Equation & Hemoglobin Switch",
            chapter_summary="Why hemoglobin's n ~ 2.8 cooperative switch turns flat Michaelis-Menten curves into sharp biological oxygen delivery.",
            order_idx=4,
            pillar="frontier_c",
            lesson_id="les_bio_hill_allostery",
            title="Biology & Neuro 4: Cooperative Hill Oxygen Binding",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "theta_sat", "rhs": "L_ratio**n_hill / (1 + L_ratio**n_hill)", "vars": {"theta_sat": "1", "L_ratio": "1", "n_hill": "1"}},
            ],
            intuition=(
                "A single-site protein (myoglobin, n=1) binds oxygen hyperbolically and refuses to let go in muscles. "
                "Four-subunit hemoglobin shifts shape cooperatively as the first O2 lands (n_hill ~ 2.8), making saturation jump steeply across lung-to-tissue pressures!"
            ),
            variables=[
                {"symbol": "theta_sat", "units": "1", "meaning": "Fractional ligand receptor binding saturation (0..1)"},
                {"symbol": "L_ratio", "units": "1", "meaning": "Normalized ligand concentration ratio [L] / K_0.5"},
                {"symbol": "n_hill", "units": "1", "meaning": "Hill cooperativity coefficient (n > 1 positive switch)"},
            ],
            regime_limits="Phenomenological allosteric curve fitting symmetric MWC/KNF cooperativity; at n_hill = 1 reduces strictly to Michaelis-Menten saturation.",
            derivation_steps=[
                "Write simultaneous n-ligand binding P + n*L <-> P*L_n with half-saturation dissociation ratio L_ratio = [L]/K_0.5.",
                "Take ratio of occupied sites L_ratio^n_hill over total states (1 + L_ratio^n_hill).",
                "Check n_hill = 1 reduces identically to L / (K + L) non-cooperative kinetics.",
            ],
            universe_anchor="Allows hemoglobin in lungs (pO2 ~ 100 mmHg, ~98% loaded) to unload sharply inside active tissues (pO2 ~ 26 mmHg, 50% -> 20% at low pH).",
            worked_example={
                "prompt": "Compute oxygen saturation theta_sat for hemoglobin cooperativity n_hill = 2.8 when normalized pressure ratio L_ratio = 2.0 (above P50).",
                "solution_python": "th = (2.0**2.8) / (1.0 + 2.0**2.8)\nprint(f'ANSWER={th:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "All arguments L_ratio and n_hill are dimensionless", "latex": r"\color{#38bdf8}{\theta_{\text{sat}}} = \frac{2.0^{2.8}}{1 + \color{#fb7185}{\cancel{0}}2.0^{2.8}}"},
                    {"step": 2, "note": "Doubling L jumps saturation to ~87.4% (vs only 66.7% at n=1!)", "latex": r"\boxed{\color{#4ade80}{\theta_{\text{sat}} \approx 8.7442 \times 10^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_bio_hill_half",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "What saturation theta_sat results at L_ratio = 0.5 with cooperativity n_hill = 2.8?",
                    "hint": "Evaluate (0.5**2.8) / (1 + 0.5**2.8).",
                    "common_pitfall": "Thinking halving pressure drops saturation to 1/3 (only true for n=1).",
                    "explanation": "Cooperative unloading drops sharply all the way down to ~12.56% (helping muscles harvest O2!).",
                    "solution_python": "th = (0.5**2.8) / (1.0 + 0.5**2.8)\nprint(f'ANSWER={th:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 0.5^2.8 ~ 0.1436", "latex": r"\theta_{\text{sat}} = \frac{0.1436}{1 + 0.1436}"},
                        {"step": 2, "note": "Sharp unloading fraction", "latex": r"\boxed{\color{#4ade80}{\theta_{\text{sat}} \approx 1.2558 \times 10^{-1}}}"},
                    ],
                },
                {
                    "id": "prob_bio_hill_gene",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "A sharp genetic switch with n_hill = 4.0 reaches what activation theta_sat at L_ratio = 3.0?",
                    "hint": "Evaluate 3^4 / (1 + 3^4) = 81/82.",
                    "common_pitfall": "Using 3*4 instead of 3^4.",
                    "explanation": "Hill index 4 gives a nearly digital biological on-switch (~98.78%).",
                    "solution_python": "th = (3.0**4) / (1.0 + 3.0**4)\nprint(f'ANSWER={th:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 3^4 = 81", "latex": r"\theta_{\text{sat}} = \frac{81}{82}"},
                        {"step": 2, "note": "Digital genetic switch", "latex": r"\boxed{\color{#4ade80}{\theta_{\text{sat}} \approx 9.8780 \times 10^{-1}}}"},
                    ],
                },
            ],
        ),

        # =====================================================================
        # EARTH, GEOPHYSICS & CLIMATE EXPANSION (part_num=17)
        # =====================================================================
        _make_spec(
            chapter_id="ch_earth_seismic_pwaves",
            part_num=17,
            slug="seismic-p-s-wave-ranging",
            chapter_title="Seismology: P-Wave vs S-Wave Speeds & Earthquake Epicenter Ranging",
            chapter_summary="Why longitudinal compression P-waves outrun transverse shear S-waves through rock, letting seismometers triangulate quakes.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_earth_seismic_pwaves",
            title="Earth & Geophysics 1: P/S Seismic Ranging Law",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "d_epi", "rhs": "dt_lag * v_P * v_S / (v_P - v_S)", "vars": {"d_epi": "m", "dt_lag": "s", "v_P": "m/s", "v_S": "m/s"}},
            ],
            intuition=(
                "Every earthquake fires two distinct elastic waves through Earth's crust: fast compression P-waves (v_P ~ 6 km/s) followed by slower destructive shear S-waves (v_S ~ 3.5 km/s). "
                "Just like counting seconds between lightning and thunder, multiplying the S-minus-P arrival lag by harmonic speed difference measures distance to the epicenter!"
            ),
            variables=[
                {"symbol": "d_epi", "units": "m", "meaning": "Distance along ray path from seismic station to hypocenter"},
                {"symbol": "dt_lag", "units": "s", "meaning": "Time lag (t_S - t_P) between S-wave and P-wave arrival"},
                {"symbol": "v_P", "units": "m/s", "meaning": "Primary longitudinal compressional wave speed"},
                {"symbol": "v_S", "units": "m/s", "meaning": "Secondary transverse shear wave speed (< v_P)"},
            ],
            regime_limits="Assumes uniform average crustal velocity ratio; deep mantle rays bend strongly through refracted spherical shells and shadow out S-waves in Earth's liquid outer core.",
            derivation_steps=[
                "Write travel times t_P = d_epi / v_P and t_S = d_epi / v_S.",
                "Subtract: dt_lag = t_S - t_P = d_epi * (1/v_S - 1/v_P) = d_epi * (v_P - v_S) / (v_P * v_S).",
                "Invert for d_epi and verify units: s * (m^2/s^2) / (m/s) = m identically.",
            ],
            universe_anchor="Powers ShakeAlert early-warning seismic networks—detecting the fast P-wave 10–30 seconds before damaging S-waves strike nearby cities.",
            worked_example={
                "prompt": "A seismic station measures dt_lag = 18.0 s in granite crust where v_P = 6000 m/s and v_S = 3500 m/s. Find hypocenter distance d_epi (m).",
                "solution_python": (
                    "d = 18.0 * 6000.0 * 3500.0 / (6000.0 - 3500.0)\n"
                    "print(f'ANSWER={d:.6e} UNIT=m')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Cancel seconds across dt_lag and denominator speed difference", "latex": r"\color{#38bdf8}{d_{\text{epi}}} = \frac{18\,\color{#fb7185}{\cancel{\text{s}}}\cdot 6000\cdot 3500\,\text{m}^2/\color{#fb7185}{\cancel{\text{s}^2}}}{2500\,\text{m}/\color{#fb7185}{\cancel{\text{s}}}}"},
                    {"step": 2, "note": "151.2 km epicenter distance", "latex": r"\boxed{\color{#4ade80}{d_{\text{epi}} = 1.5120 \times 10^5\ \text{m}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_earth_ps_near",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "With dt_lag = 5.0 s, v_P = 6000 m/s, and v_S = 3500 m/s, how close is the quake d_epi (m)?",
                    "hint": "Evaluate 5 * 6000 * 3500 / 2500.",
                    "common_pitfall": "Multiplying dt_lag * (v_P - v_S) instead of harmonic speed (v_P*v_S)/(v_P-v_S).",
                    "explanation": "Every 1 second of S-P lag corresponds to ~8.4 km, so 5 s = 42,000 m (42 km).",
                    "solution_python": "d = 5.0 * 6000.0 * 3500.0 / 2500.0\nprint(f'ANSWER={d:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Effective differential speed 6000*3500/2500 = 8400 m/s", "latex": r"d = 5.0\,\text{s} \times 8400\,\text{m/s}"},
                        {"step": 2, "note": "Close hypocenter", "latex": r"\boxed{\color{#4ade80}{d_{\text{epi}} = 4.2000 \times 10^4\ \text{m}}}"},
                    ],
                },
                {
                    "id": "prob_earth_ps_poisson",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "For ideal Poisson crust where v_P = sqrt(3) * v_S with v_S = 3600 m/s, compute dt_lag = 10 s distance d_epi (m).",
                    "hint": "First find v_P = sqrt(3)*3600 ~ 6235.38 m/s.",
                    "common_pitfall": "Rounding v_P prematurely.",
                    "explanation": "Yields ~85,176 m distance.",
                    "solution_python": "import math\nvs = 3600.0\nvp = math.sqrt(3.0) * vs\nd = 10.0 * vp * vs / (vp - vs)\nprint(f'ANSWER={d:.6e} UNIT=m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate Poisson factor vs * sqrt(3)/(sqrt(3)-1)", "latex": r"d = 10\,\text{s}\cdot\frac{\sqrt{3}}{\sqrt{3}-1}\,3600\,\text{m/s}"},
                        {"step": 2, "note": "Exact crustal distance", "latex": r"\boxed{\color{#4ade80}{d_{\text{epi}} \approx 8.5176 \times 10^4\ \text{m}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_earth_gutenberg_richter",
            part_num=17,
            slug="earthquake-moment-energy-scaling",
            chapter_title="Statistical Seismology: Earthquake Moment Magnitude & Radiated Energy",
            chapter_summary="Why each +1 step in moment magnitude M_w releases ~31.6x more elastic rupture energy across fault networks.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_earth_gutenberg_richter",
            title="Earth & Geophysics 2: Seismic Energy & Magnitude Law",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "E_seis", "rhs": "E_ref * 10**(3 * M_w / 2)", "vars": {"E_seis": "J", "E_ref": "J", "M_w": "1"}},
            ],
            intuition=(
                "Fault ruptures release colossal elastic energy spanning fifteen orders of magnitude—a magnitude 8 quake releases ~31.6 times the energy of magnitude 7, and nearly 1,000 times magnitude 6, not just 10 percent more."
            ),
            variables=[
                {"symbol": "E_seis", "units": "J", "meaning": "Estimated radiated seismic wave energy in Joules"},
                {"symbol": "E_ref", "units": "J", "meaning": "Gutenberg-Richter M_w=0 baseline reference energy (6.30957e4 J = 10^4.8 J)"},
                {"symbol": "M_w", "units": "1", "meaning": "Dimensionless seismic moment magnitude"},
            ],
            regime_limits="Empirical Gutenberg-Richter radiated-energy correlation assumes constant typical stress drop (~3 MPa); slow-slip silent earthquakes deviate in radiated efficiency.",
            derivation_steps=[
                "Start from empirical seismic energy law log10(E_seis [J]) = 4.8 + 1.5 * M_w.",
                "Raise 10 to both sides: E_seis = 10^4.8 * 10^(1.5 * M_w) = E_ref * 10^(3*M_w/2).",
                "Every +2 magnitude units multiplies energy by 10^3 = 1,000x!",
            ],
            universe_anchor="Explains why Gutenberg-Richter b-value ~ 1 frequency statistics show small M3 quakes happen 1,000x more often than M6 quakes, while mega-quakes dominate Earth's cumulative slip budget.",
            worked_example={
                "prompt": "Calculate radiated seismic energy E_seis (in Joules) for an M_w = 6.0 earthquake (E_ref = 10**4.8 = 6.30957e4 J).",
                "solution_python": "E = (10.0 ** 4.8) * (10.0 ** (1.5 * 6.0))\nprint(f'ANSWER={E:.6e} UNIT=J')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Keep Joule unit on E_ref while evaluating dimensionless 10^(1.5*6)", "latex": r"\color{#38bdf8}{E_{\text{seis}}} = (10^{4.8}\,\text{J})\cdot 10^{\color{#fb7185}{\cancel{1.5\times 6}}\,9.0}"},
                    {"step": 2, "note": "~6.31e13 J (~15 kilotons TNT equivalent)", "latex": r"\boxed{\color{#4ade80}{E_{\text{seis}} \approx 6.3096 \times 10^{13}\ \text{J}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_earth_mw8",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Compute radiated seismic energy E_seis (J) for an M_w = 8.0 mega-thrust quake (E_ref = 10**4.8 J).",
                    "hint": "Evaluate 10**(4.8 + 1.5*8).",
                    "common_pitfall": "Scaling linearly by 8/6 instead of exponential 10^(1.5*dM).",
                    "explanation": "Notice 10^(16.8) ~ 6.31e16 J — exactly 1,000x bigger than M6!",
                    "solution_python": "E = 10.0 ** (4.8 + 1.5 * 8.0)\nprint(f'ANSWER={E:.6e} UNIT=J')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute exponent 4.8 + 12 = 16.8", "latex": r"E_{\text{seis}} = 10^{16.8}\,\text{J}"},
                        {"step": 2, "note": "Mega-thrust energy", "latex": r"\boxed{\color{#4ade80}{E_{\text{seis}} \approx 6.3096 \times 10^{16}\ \text{J}}}"},
                    ],
                },
                {
                    "id": "prob_earth_mw_step1",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "What energy ratio E(M=7) / E(M=6) results from a +1.0 increase in moment magnitude?",
                    "hint": "Compute 10**1.5.",
                    "common_pitfall": "Confusing wave amplitude factor (10x per magnitude) with wave energy factor (31.62x).",
                    "explanation": "Energy rises by sqrt(1000) ~ 31.623x per single unit of magnitude.",
                    "solution_python": "r = 10.0 ** 1.5\nprint(f'ANSWER={r:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 10^1.5", "latex": r"\frac{E_7}{E_6} = 10^{1.5}"},
                        {"step": 2, "note": "Per-magnitude multiplier", "latex": r"\boxed{\color{#4ade80}{\text{Ratio} \approx 31.623}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_earth_coriolis_rossby",
            part_num=17,
            slug="geophysical-coriolis-rossby-number",
            chapter_title="Geophysical Fluid Dynamics: Coriolis Force & Atmospheric Rossby Number",
            chapter_summary="Why Earth's spin deflects hurricanes, trade winds, and ocean gyres whenever wind advection is slower than planetary rotation.",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_earth_coriolis_rossby",
            title="Earth & Geophysics 3: Coriolis Parameter & Rossby Spin",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "Ro_num", "rhs": "U_flow / (2 * Omega_rot * sin(lat_rad) * L_scale)", "vars": {"Ro_num": "1", "U_flow": "m/s", "Omega_rot": "s^-1", "lat_rad": "1", "L_scale": "m"}},
            ],
            intuition=(
                "Bathtub drains have huge Rossby numbers—they ignore Earth's gentle spin. "
                "Cyclones and jet streams span thousands of kilometers, forcing Rossby number Ro << 1 so Coriolis balances pressure gradients into spinning geostrophic loops!"
            ),
            variables=[
                {"symbol": "Ro_num", "units": "1", "meaning": "Dimensionless Rossby number (inertial / Coriolis ratio)"},
                {"symbol": "U_flow", "units": "m/s", "meaning": "Characteristic horizontal wind or ocean current speed"},
                {"symbol": "Omega_rot", "units": "s^-1", "meaning": "Planetary angular spin rate (7.2921e-5 s^-1 for Earth)"},
                {"symbol": "lat_rad", "units": "1", "meaning": "Latitude angle in radians (avoiding zero exactly on equator)"},
                {"symbol": "L_scale", "units": "m", "meaning": "Characteristic horizontal storm or eddy length scale"},
            ],
            regime_limits="Mid-latitude geostrophic balance holds for Ro_num << 1; fails right near the equator where sin(lat_rad) -> 0 and inside small tornadoes where Ro >> 1.",
            derivation_steps=[
                "Compare convective inertial acceleration U^2 / L against mid-latitude Coriolis acceleration f_c * U where f_c = 2 * Omega_rot * sin(lat_rad).",
                "Cancel U once cleanly to form dimensionless ratio Ro_num = U_flow / (2 * Omega_rot * sin(lat_rad) * L_scale).",
                "Verify exact units: (m/s) / (s^-1 * m) = 1.",
            ],
            universe_anchor="Determines why mid-latitude weather systems span L_scale ~ 1,000 km and explains Jupiter's tightly banded Great Red Spot.",
            worked_example={
                "prompt": "Calculate Rossby number Ro_num for a synoptic storm U_flow = 15 m/s spanning L_scale = 1.0e6 m at 45 deg latitude (lat_rad = 0.785398, Omega_rot = 7.2921e-5 s^-1).",
                "solution_python": (
                    "import math\n"
                    "Ro = 15.0 / (2.0 * 7.2921e-5 * math.sin(math.pi / 4.0) * 1.0e6)\n"
                    "print(f'ANSWER={Ro:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute Coriolis f_c ~ 1.0313e-4 s^-1 and cancel m, s", "latex": r"\color{#38bdf8}{\text{Ro}} = \frac{15\,\color{#fb7185}{\cancel{\text{m/s}}}}{1.0313\times 10^{-4}\,\color{#fb7185}{\cancel{\text{s}^{-1}}}\cdot 10^6\,\color{#fb7185}{\cancel{\text{m}}}}"},
                    {"step": 2, "note": "Ro ~ 0.145 << 1 => strong geostrophic cyclone spin!", "latex": r"\boxed{\color{#4ade80}{\text{Ro} \approx 1.4545 \times 10^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_earth_ro_ocean",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "An ocean eddy has slower U_flow = 0.50 m/s over L_scale = 1.0e5 m at 30 deg latitude (lat_rad = 0.523599, Omega_rot = 7.2921e-5 s^-1). Compute Ro_num.",
                    "hint": "Notice sin(30 deg) = 0.5.",
                    "common_pitfall": "Using degrees instead of radians inside sin().",
                    "explanation": "Ocean mesoscale eddies have Ro ~ 0.0686, tightly locked to Earth's spin.",
                    "solution_python": "import math\nRo = 0.50 / (2.0 * 7.2921e-5 * math.sin(math.pi / 6.0) * 1.0e5)\nprint(f'ANSWER={Ro:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Use f_c = Omega_rot = 7.2921e-5 s^-1 at 30 deg", "latex": r"\text{Ro} = \frac{0.50}{7.2921}"},
                        {"step": 2, "note": "Ocean eddy Rossby number", "latex": r"\boxed{\color{#4ade80}{\text{Ro} \approx 6.8567 \times 10^{-2}}}"},
                    ],
                },
                {
                    "id": "prob_earth_ro_drain",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "For a bathtub vortex (U_flow = 0.5 m/s, L_scale = 0.10 m at 45 deg latitude, f_c = 1.0313e-4 s^-1), find Ro_num.",
                    "hint": "Check if Ro >> 1.",
                    "common_pitfall": "Assuming Coriolis decides small sink drainage swirls.",
                    "explanation": "Ro ~ 48,482 >> 1 proves bathtub drains are dominated by basin asymmetry, not Earth's rotation!",
                    "solution_python": "Ro = 0.5 / (1.0313e-4 * 0.10)\nprint(f'ANSWER={Ro:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Divide 0.5 / 1.0313e-5", "latex": r"\text{Ro} = \frac{0.5}{1.0313\times 10^{-5}}"},
                        {"step": 2, "note": "Non-geostrophic bathtub vortex", "latex": r"\boxed{\color{#4ade80}{\text{Ro} \approx 4.8482 \times 10^4}}"},
                    ],
                },
            ],
        ),

        # =====================================================================
        # COMPUTING, AI SCALING & CONTROL THEORY (part_num=18)
        # =====================================================================
        _make_spec(
            chapter_id="ch_cs_amdahl_complexity",
            part_num=18,
            slug="computing-amdahl-parallel-speedup",
            chapter_title="Parallel Computing & Complexity: Amdahl's Law Speedup Ceiling",
            chapter_summary="Why throwing 1,000 GPUs at a workload hits a brick wall set by whatever serial fraction stays un-parallelizable.",
            order_idx=1,
            pillar="frontier_c",
            lesson_id="les_cs_amdahl_complexity",
            title="Computing & AI 1: Amdahl's Parallel Speedup Law",
            level="intro",
            source_refs=[],
            equations=[
                {"lhs": "S_speedup", "rhs": "1 / ((1 - p_par) + p_par / N_cores)", "vars": {"S_speedup": "1", "p_par": "1", "N_cores": "1"}},
            ],
            intuition=(
                "Suppose 90% of a job splits across parallel GPU cores while 10% runs serially on a single thread. "
                "Even with infinite GPUs, that untouched 10% serial bottleneck limits your maximum possible speedup to strictly 1 / 0.10 = 10x!"
            ),
            variables=[
                {"symbol": "S_speedup", "units": "1", "meaning": "Overall program wall-clock speedup factor T(1) / T(N)"},
                {"symbol": "p_par", "units": "1", "meaning": "Fraction of single-thread runtime eligible for parallelization (0..1)"},
                {"symbol": "N_cores", "units": "1", "meaning": "Number of parallel worker lanes or GPUs"},
            ],
            regime_limits="Fixed problem-size strong scaling without communication overhead; Weak (Gustafson) scaling lifts ceiling when dataset size scales up with N_cores.",
            derivation_steps=[
                "Normalize single-core total time to 1 = (1 - p_par) serial + p_par parallel.",
                "Running on N_cores shrinks only the parallel piece to p_par / N_cores while serial remains (1 - p_par).",
                "Divide original time 1 by new time to obtain Amdahl speedup ceiling S_max = 1 / (1 - p_par) as N_cores -> infinity.",
            ],
            universe_anchor="Governs multi-GPU LLM tensor-parallel scaling, database query sharding, and ScienceBot 8-lane batch throughput.",
            worked_example={
                "prompt": "Compute parallel speedup S_speedup when p_par = 0.80 of an inference pipeline runs across N_cores = 8 GPUs.",
                "solution_python": "S = 1.0 / ((1.0 - 0.80) + 0.80 / 8.0)\nprint(f'ANSWER={S:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Keep 0.20 serial cost + divide 0.80 across 8 GPUs", "latex": r"\color{#38bdf8}{S_8} = \frac{1}{0.20 + \color{#fb7185}{\cancel{\frac{0.80}{8}}}\,0.10}"},
                    {"step": 2, "note": "Only 3.33x faster even on 8 GPUs!", "latex": r"\boxed{\color{#4ade80}{S_8 \approx 3.3333}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cs_amdahl_ceil",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If 5% of work stays strictly serial (p_par = 0.95) even on N_cores = 1000 GPUs, find speedup S_speedup.",
                    "hint": "Evaluate 1 / (0.05 + 0.95 / 1000).",
                    "common_pitfall": "Thinking 1,000 GPUs always run 950x faster.",
                    "explanation": "Speedup tops out near 19.63x—never above 20x!",
                    "solution_python": "S = 1.0 / (0.05 + 0.95 / 1000.0)\nprint(f'ANSWER={S:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Total denominator time = 0.05095", "latex": r"S_{1000} = \frac{1}{0.05 + 0.00095}"},
                        {"step": 2, "note": "Ceiling effect", "latex": r"\boxed{\color{#4ade80}{S_{1000} \approx 1.9627 \times 10^1}}"},
                    ],
                },
                {
                    "id": "prob_cs_amdahl_p90",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "For p_par = 0.90 across N_cores = 10 workers, what speedup S_speedup is achieved?",
                    "hint": "Denominator is 0.10 + 0.09.",
                    "common_pitfall": "Writing 0.90 instead of dividing by 10.",
                    "explanation": "S_10 = 1 / 0.19 ~ 5.263x.",
                    "solution_python": "S = 1.0 / (0.10 + 0.90 / 10.0)\nprint(f'ANSWER={S:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Sum 0.10 + 0.09", "latex": r"S_{10} = \frac{1}{0.19}"},
                        {"step": 2, "note": "10-worker speedup", "latex": r"\boxed{\color{#4ade80}{S_{10} \approx 5.2632}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_cs_shannon_capacity",
            part_num=18,
            slug="shannon-hartley-channel-capacity",
            chapter_title="Information Theory: Shannon-Hartley Noisy Channel Capacity Limit",
            chapter_summary="How signal bandwidth and noise floor set an unbreakable bit-rate speed limit across fiber optics, Wi-Fi & deep-space links.",
            order_idx=2,
            pillar="frontier_c",
            lesson_id="les_cs_shannon_capacity",
            title="Computing & AI 2: Shannon-Hartley Channel Bit Rate",
            level="undergrad",
            source_refs=["eq_landauer_erasure"],
            equations=[
                {"lhs": "C_bits", "rhs": "B_hz * log(1 + snr_lin) / log(2)", "vars": {"C_bits": "s^-1", "B_hz": "Hz", "snr_lin": "1"}},
            ],
            intuition=(
                "Every physical wire and radio channel blurs signals with thermal noise. "
                "Claude Shannon proved that below rate C_bits = B * log2(1 + S/N), clever error-correcting codes transmit data arbitrarily error-free—above it, errors become mathematically unavoidable."
            ),
            variables=[
                {"symbol": "C_bits", "units": "s^-1", "meaning": "Maximum error-free channel bit rate (bits per second)"},
                {"symbol": "B_hz", "units": "Hz", "meaning": "Usable analog signal frequency bandwidth"},
                {"symbol": "snr_lin", "units": "1", "meaning": "Linear signal-to-noise power ratio S/N"},
            ],
            regime_limits="Additive white Gaussian noise channel; real channels undergo fading and multi-path interference, requiring LDPC/Turbo codes to approach Shannon limit.",
            derivation_steps=[
                "Sphere-pack distinguishable N-dimensional noise balls inside signal power sphere of radius sqrt(B * (S + N)).",
                "Volume ratio yields maximum distinct messages per second raising to base-2 log: C_bits = B_hz * log2(1 + snr_lin).",
                "Verify exact units: Hz = s^-1 times dimensionless log2(1 + snr_lin) yields bits per second (s^-1).",
            ],
            universe_anchor="Underpins 5G cellular links, Starlink beams, Voyager 1 deep-space transmissions from >24 billion km away, and error-correcting codes.",
            worked_example={
                "prompt": "Compute channel capacity C_bits (bits/s = s^-1) for a B_hz = 2.0e7 Hz (20 MHz) Wi-Fi link with linear signal-to-noise snr_lin = 31.0.",
                "solution_python": (
                    "import math\n"
                    "C = 2.0e7 * math.log2(1.0 + 31.0)\n"
                    "print(f'ANSWER={C:.6e} UNIT=s^-1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Keep Hz = s^-1 while evaluating dimensionless log2(32) = 5", "latex": r"\color{#38bdf8}{C} = (2.0\times 10^7\,\text{s}^{-1})\cdot\log_2(\color{#fb7185}{\cancel{1 + 31}}\,32)"},
                    {"step": 2, "note": "Exactly 100 Mbps clean capacity ceiling", "latex": r"\boxed{\color{#4ade80}{C = 1.0000 \times 10^8\ \text{s}^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cs_shan_deep",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "A deep-space probe operates at B_hz = 1.0e5 Hz and weak snr_lin = 1.0 (0 dB). Find capacity C_bits in s^-1.",
                    "hint": "Evaluate 1e5 * log2(2) = 1e5.",
                    "common_pitfall": "Returning 0 when S = N (SNR = 1 gives 1 + 1 = 2 -> 1 bit/Hz!).",
                    "explanation": "Even when noise equals signal power, capacity equals 100 kbps cleanly!",
                    "solution_python": "import math\nC = 1.0e5 * math.log2(2.0)\nprint(f'ANSWER={C:.6e} UNIT=s^-1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "log2(1+1) = 1 bit per Hz", "latex": r"C = 10^5\times 1\,\text{s}^{-1}"},
                        {"step": 2, "note": "Channel limit", "latex": r"\boxed{\color{#4ade80}{C = 1.0000 \times 10^5\ \text{s}^{-1}}}"},
                    ],
                },
                {
                    "id": "prob_cs_shan_double_bw",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "Compare doubling snr_lin to 63.0 vs doubling bandwidth: at B_hz = 2.0e7 Hz, compute C_bits when snr_lin = 63.0.",
                    "hint": "log2(64) = 6.",
                    "common_pitfall": "Expecting doubling SNR to double capacity (it only adds +1 bit/Hz!).",
                    "explanation": "Doubling power lifts capacity only from 100 to 120 Mbps, showing why high bandwidth beats brute power!",
                    "solution_python": "import math\nC = 2.0e7 * math.log2(64.0)\nprint(f'ANSWER={C:.6e} UNIT=s^-1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute log2(64) = 6", "latex": r"C = 2.0\times 10^7\times 6\,\text{s}^{-1}"},
                        {"step": 2, "note": "Logarithmic power scaling", "latex": r"\boxed{\color{#4ade80}{C = 1.2000 \times 10^8\ \text{s}^{-1}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_cs_neural_scaling",
            part_num=18,
            slug="machine-learning-neural-scaling-laws",
            chapter_title="Machine Learning: Chinchilla Neural Compute-Optimal Scaling Laws",
            chapter_summary="Why transformer loss drops predictably as smooth power laws in model parameters and training tokens—balanced optimally when N ~ sqrt(C).",
            order_idx=3,
            pillar="frontier_c",
            lesson_id="les_cs_neural_scaling",
            title="Computing & AI 3: Neural Loss Power-Law Scaling",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "L_excess", "rhs": "A_scale / N_params**alpha_n + B_scale / D_tokens**beta_d", "vars": {"L_excess": "1", "A_scale": "1", "N_params": "1", "alpha_n": "1", "B_scale": "1", "D_tokens": "1", "beta_d": "1"}},
            ],
            intuition=(
                "Deep neural language models obey shockingly clean power-law thermodynamics: reducible cross-entropy loss decays cleanly as N^(-alpha) + D^(-beta). "
                "Because total FLOPs C ~ 6*N*D, wasting budget on huge parameters trained on few tokens leaves accuracy on the table compared to joint Chinchilla scaling!"
            ),
            variables=[
                {"symbol": "L_excess", "units": "1", "meaning": "Excess cross-entropy test loss above irreducible text entropy"},
                {"symbol": "A_scale", "units": "1", "meaning": "Empirical model-parameter prefactor (~406 in Chinchilla)"},
                {"symbol": "N_params", "units": "1", "meaning": "Non-embedding model parameter count"},
                {"symbol": "alpha_n", "units": "1", "meaning": "Parameter scaling exponent (~0.34)"},
                {"symbol": "B_scale", "units": "1", "meaning": "Empirical dataset-token prefactor (~410 in Chinchilla)"},
                {"symbol": "D_tokens", "units": "1", "meaning": "Training corpus token count"},
                {"symbol": "beta_d", "units": "1", "meaning": "Token scaling exponent (~0.28)"},
            ],
            regime_limits="Over-parameterized compute-frontier fit above irreducible natural-language entropy ~1.69 nats; inference-heavy serving models intentionally over-train D >> 20*N.",
            derivation_steps=[
                "Minimize L(N, D) = E_0 + A*N^(-alpha) + B*D^(-beta) subject to fixed FLOP constraint C = 6*N*D via Lagrange multipliers.",
                "Set dL/dN = lambda * 6*D and dL/dD = lambda * 6*N -> balanced exponents alpha*A*N^(-alpha) = beta*B*D^(-beta).",
                "For alpha ~ beta ~ 0.34/0.28, compute-optimal tokens track roughly D ~ 20 * N parameters.",
            ],
            universe_anchor="Guided modern LLM architecture sizing from 1B edge models to frontier clusters, matching ~20 tokens per parameter.",
            worked_example={
                "prompt": "Using Chinchilla parameters A_scale=406.4, alpha_n=0.34, B_scale=410.7, beta_d=0.28, compute excess loss L_excess for an 8B model (N_params=8e9) trained on D_tokens=1.6e11 tokens.",
                "solution_python": (
                    "L = 406.4 / (8.0e9 ** 0.34) + 410.7 / (1.6e11 ** 0.28)\n"
                    "print(f'ANSWER={L:.6e} UNIT=1')\n"
                ),
                "scratch_steps": [
                    {"step": 1, "note": "Compute parameter term (~0.1846) and token term (~0.3127)", "latex": r"\color{#38bdf8}{L_{\text{ex}}} = \frac{406.4}{(8\times 10^9)^{\color{#fb7185}{\cancel{0}}0.34}} + \frac{410.7}{(1.6\times 10^{11})^{0.28}}"},
                    {"step": 2, "note": "Balanced reducible loss (~0.4973 nats above entropy floor)", "latex": r"\boxed{\color{#4ade80}{L_{\text{ex}} \approx 4.9729 \times 10^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cs_chinchilla_10x",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If compute increases 100x so both N_params = 8e10 and D_tokens = 1.6e12 rise 10x, compute new L_excess (A=406.4, alpha=0.34, B=410.7, beta=0.28).",
                    "hint": "Evaluate 406.4 / (8e10**0.34) + 410.7 / (1.6e12**0.28).",
                    "common_pitfall": "Expecting 100x compute to slash loss by 100x instead of power-law ~2x.",
                    "explanation": "100x FLOPs brings excess loss down smoothly from 0.497 to ~0.2485 nats.",
                    "solution_python": "L = 406.4 / (8.0e10 ** 0.34) + 410.7 / (1.6e12 ** 0.28)\nprint(f'ANSWER={L:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Scale both terms down by 10^-0.34 and 10^-0.28", "latex": r"L_{\text{ex}}' = 0.0844 + 0.1641"},
                        {"step": 2, "note": "Predictable power-law gain", "latex": r"\boxed{\color{#4ade80}{L_{\text{ex}}' \approx 2.4847 \times 10^{-1}}}"},
                    ],
                },
                {
                    "id": "prob_cs_chinchilla_flops",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "How many total training FLOPs does C_flops = 6 * N_params * D_tokens consume at N=8e9, D=1.6e11?",
                    "hint": "Multiply 6 * 8e9 * 1.6e11.",
                    "common_pitfall": "Using factor 2 (forward only) instead of 6 (forward + backward weight gradients).",
                    "explanation": "Requires 7.68e21 FLOPs (~7.68 zettaFLOPs).",
                    "solution_python": "C = 6.0 * 8.0e9 * 1.6e11\nprint(f'ANSWER={C:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Multiply 6 * 8e9 * 1.6e11", "latex": r"C = 6(8\times 10^9)(1.6\times 10^{11})"},
                        {"step": 2, "note": "Total training compute", "latex": r"\boxed{\color{#4ade80}{C \approx 7.6800 \times 10^{21}}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_cs_pid_control",
            part_num=18,
            slug="control-theory-pid-damping-stability",
            chapter_title="Robotics & Control Theory: Feedback Damping Ratio & Settling Speed",
            chapter_summary="How proportional-derivative gains turn oscillatory mechanical joints into critically damped precision actuators.",
            order_idx=4,
            pillar="frontier_c",
            lesson_id="les_cs_pid_control",
            title="Computing & AI 4: Feedback Damping Ratio & Settling Time",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "zeta_damp", "rhs": "k_deriv / (2 * sqrt(m_inertia * k_prop))", "vars": {"zeta_damp": "1", "k_deriv": "N*s/m", "m_inertia": "kg", "k_prop": "N/m"}},
                {"lhs": "t_settle", "rhs": "4 / (zeta_damp * omega_nat)", "vars": {"t_settle": "s", "zeta_damp": "1", "omega_nat": "s^-1"}},
            ],
            intuition=(
                "A proportional controller P pulls a robot arm back like a spring—strong P means fast correction, but zero damping causes endless ringing overshoot! "
                "Derivative velocity friction D injects damping k_deriv, aiming for damping ratio zeta_damp ~ 0.7–1.0 for rapid overshoot-free settling."
            ),
            variables=[
                {"symbol": "zeta_damp", "units": "1", "meaning": "Dimensionless closed-loop damping ratio (<1 ringing, =1 critical)"},
                {"symbol": "k_deriv", "units": "N*s/m", "meaning": "Velocity derivative control damping gain (kg/s)"},
                {"symbol": "m_inertia", "units": "kg", "meaning": "Effective actuated mass"},
                {"symbol": "k_prop", "units": "N/m", "meaning": "Proportional stiffness spring gain"},
                {"symbol": "t_settle", "units": "s", "meaning": "2% exponential settling time 4/(zeta*omega_n)"},
                {"symbol": "omega_nat", "units": "s^-1", "meaning": "Undamped natural frequency sqrt(k_prop/m_inertia)"},
            ],
            regime_limits="Linear second-order plant without actuator saturation, backlash, or excessive sensor lag; pure derivative gain amplifies high-frequency measurement noise unless filtered.",
            derivation_steps=[
                "Insert PD control F = -k_prop*x - k_deriv*(dx/dt) into m*d^2x/dt^2 = F -> characteristic polynomial s^2 + (k_deriv/m)*s + k_prop/m = 0.",
                "Match standard form s^2 + 2*zeta*omega_n*s + omega_n^2 = 0 to identify omega_nat = sqrt(k_prop/m) and zeta_damp = k_deriv / (2*sqrt(m*k_prop)).",
                "Verify dimensions cleanly: (N*s/m) = kg/s matches sqrt(kg * N/m) = sqrt(kg^2/s^2) = kg/s!",
            ],
            universe_anchor="Controls Falcon 9 booster gimballing, CNC laser positioning, drone attitude loops, and surgical robot arms.",
            worked_example={
                "prompt": "For a m_inertia = 2.0 kg actuator with k_prop = 50.0 N/m and k_deriv = 14.0 N*s/m, compute damping ratio zeta_damp.",
                "solution_python": "import math\nz = 14.0 / (2.0 * math.sqrt(2.0 * 50.0))\nprint(f'ANSWER={z:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Note N*s/m = kg/s cancels denominator sqrt(kg * N/m) = kg/s cleanly", "latex": r"\color{#38bdf8}{\zeta} = \frac{14\,\color{#fb7185}{\cancel{\text{kg/s}}}}{2\sqrt{2\cdot 50}\,\color{#fb7185}{\cancel{\text{kg/s}}}}"},
                    {"step": 2, "note": "Near optimal 0.707 Butterworth response!", "latex": r"\boxed{\color{#4ade80}{\zeta = 7.0000 \times 10^{-1}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_cs_pid_settle",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At zeta_damp = 0.70 and natural frequency omega_nat = 5.0 s^-1, compute 2% settling time t_settle (s).",
                    "hint": "Evaluate 4 / (0.70 * 5.0).",
                    "common_pitfall": "Omitting factor 4 (~e^-4 = 0.0183 < 2% threshold).",
                    "explanation": "Settles within 2% of target in 1.1429 seconds.",
                    "solution_python": "t = 4.0 / (0.70 * 5.0)\nprint(f'ANSWER={t:.6e} UNIT=s')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Compute 4 / 3.5", "latex": r"t_s = \frac{4}{0.70\times 5.0\,\text{s}^{-1}}"},
                        {"step": 2, "note": "Settling time", "latex": r"\boxed{\color{#4ade80}{t_s \approx 1.1429\ \text{s}}}"},
                    ],
                },
                {
                    "id": "prob_cs_pid_crit",
                    "problem_type": "numeric",
                    "difficulty": 2,
                    "prompt": "What exact k_deriv (in N*s/m) achieves critical damping (zeta_damp = 1.0) on m_inertia = 2.0 kg, k_prop = 50.0 N/m?",
                    "hint": "Set k_deriv = 2 * sqrt(m_inertia * k_prop).",
                    "common_pitfall": "Forgetting factor 2 in critical damping formula.",
                    "explanation": "Needs k_deriv = 2 * 10 = 20.0 N*s/m for fastest zero-overshoot convergence.",
                    "solution_python": "import math\nkd = 2.0 * math.sqrt(2.0 * 50.0)\nprint(f'ANSWER={kd:.6e} UNIT=N*s/m')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 2 * sqrt(100)", "latex": r"k_d = 2\sqrt{100}\,\frac{\text{N}\cdot\text{s}}{\text{m}}"},
                        {"step": 2, "note": "Critical damping gain", "latex": r"\boxed{\color{#4ade80}{k_d = 20.0\ \text{N}\cdot\text{s}/\text{m}}}"},
                    ],
                },
            ],
        ),

        # =====================================================================
        # BRIDGING MATHEMATICS EXPANSION (part_num=12)
        # =====================================================================
        _make_spec(
            chapter_id="ch_math_bridge_complex_phasor",
            part_num=12,
            slug="complex-analysis-cauchy-phasor-waves",
            chapter_title="Complex Analysis: Euler Phasors, Contour Attenuation & Analytic Continuity",
            chapter_summary="Why representing oscillations and quantum amplitudes as complex rotating vectors e^(i*theta) makes interference, impedance & residues effortless.",
            order_idx=7,
            pillar="math",
            lesson_id="les_math_bridge_complex_phasor",
            title="Math of Reality 7: Complex Interference & Phasor Magnitude",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "A_net", "rhs": "sqrt(A_1**2 + A_2**2 + 2 * A_1 * A_2 * cos(dphi))", "vars": {"A_net": "1", "A_1": "1", "A_2": "1", "dphi": "1"}},
            ],
            intuition=(
                "Two waves do not simply add intensities A1^2 + A2^2—complex phasors A1 + A2*e^(i*dphi) retain relative phase dphi, creating constructive peaks (dphi=0) and destructive quiet zones (dphi=pi) inside antennas, lasers, and quantum amplitudes!"
            ),
            variables=[
                {"symbol": "A_net", "units": "1", "meaning": "Resultant complex phasor modulus |A1 + A2*exp(i*dphi)|"},
                {"symbol": "A_1", "units": "1", "meaning": "Amplitude of first complex phasor"},
                {"symbol": "A_2", "units": "1", "meaning": "Amplitude of second complex phasor"},
                {"symbol": "dphi", "units": "1", "meaning": "Relative phase offset in radians"},
            ],
            regime_limits="Exact linear superposition across AC circuits, linear optics, and quantum Hilbert amplitudes; breaks in nonlinear optical saturation.",
            derivation_steps=[
                "Compute squared complex norm |A1 + A2*(cos(dphi) + i*sin(dphi))|^2 = (A1 + A2*cos(dphi))^2 + (A2*sin(dphi))^2.",
                "Apply Pythagorean identity cos^2(dphi) + sin^2(dphi) = 1 to simplify directly to law of cosines in phasor space.",
                "Check dphi = pi/2 recovers orthogonal Pythagorean norm sqrt(A1^2 + A2^2).",
            ],
            universe_anchor="Governs LIGO laser interferometer strain fringe contrast, AC RLC complex impedance, and quantum double-slit probability interference.",
            worked_example={
                "prompt": "Compute combined phasor magnitude A_net when A_1 = 3.0 and A_2 = 4.0 interfere at relative phase dphi = pi/3 (60 deg).",
                "solution_python": "import math\nA = math.sqrt(9.0 + 16.0 + 2.0 * 3.0 * 4.0 * math.cos(math.pi / 3.0))\nprint(f'ANSWER={A:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Note cos(pi/3) = 0.5 cancels factor 2 cleanly", "latex": r"\color{#38bdf8}{A_{\text{net}}} = \sqrt{3^2 + 4^2 + \color{#fb7185}{\cancel{2}}(3)(4)(\color{#fb7185}{\cancel{0.5}})}"},
                    {"step": 2, "note": "Evaluate sqrt(25 + 12) = sqrt(37)", "latex": r"\boxed{\color{#4ade80}{A_{\text{net}} \approx 6.0828}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math_phasor_dest",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Find A_net when A_1 = 5.0 and A_2 = 3.0 arrive out of phase at dphi = pi (180 deg).",
                    "hint": "cos(pi) = -1 reduces inside sqrt to (A1 - A2)^2.",
                    "common_pitfall": "Adding amplitudes regardless of sign.",
                    "explanation": "Destructive interference cancels down cleanly to |5 - 3| = 2.0.",
                    "solution_python": "import math\nA = math.sqrt(25.0 + 9.0 + 2.0 * 5.0 * 3.0 * math.cos(math.pi))\nprint(f'ANSWER={A:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 25 + 9 - 30 = 4", "latex": r"A_{\text{net}} = \sqrt{4}"},
                        {"step": 2, "note": "Destructive cancelation", "latex": r"\boxed{\color{#4ade80}{A_{\text{net}} = 2.0000}}"},
                    ],
                },
                {
                    "id": "prob_math_phasor_quad",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "At quadrature phase dphi = pi/2 with A_1 = 3.0 and A_2 = 4.0, compute A_net.",
                    "hint": "cos(pi/2) = 0.",
                    "common_pitfall": "Expecting linear addition instead of orthogonal sum.",
                    "explanation": "Incoherent quadrature phasors yield exact 3-4-5 triangle A_net = 5.0.",
                    "solution_python": "import math\nA = math.sqrt(3.0**2 + 4.0**2)\nprint(f'ANSWER={A:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Cosine term vanishes cleanly", "latex": r"A_{\text{net}} = \sqrt{9 + 16}"},
                        {"step": 2, "note": "Quadrature result", "latex": r"\boxed{\color{#4ade80}{A_{\text{net}} = 5.0000}}"},
                    ],
                },
            ],
        ),
        _make_spec(
            chapter_id="ch_math_bridge_rk4_numerical",
            part_num=12,
            slug="numerical-methods-rk4-step-error",
            chapter_title="Numerical Methods: Euler vs RK4 Step-Size Error Scaling",
            chapter_summary="Why cutting time step dt in half cuts Euler errors by only 2x while 4th-order Runge-Kutta slashes global integration error by 16x!",
            order_idx=8,
            pillar="math",
            lesson_id="les_math_bridge_rk4_numerical",
            title="Math of Reality 8: Numerical RK4 Order-4 Convergence",
            level="undergrad",
            source_refs=[],
            equations=[
                {"lhs": "err_rk4", "rhs": "c_const * h_step**4", "vars": {"err_rk4": "1", "c_const": "1", "h_step": "1"}},
            ],
            intuition=(
                "Every computational physics simulator discretizes smooth time into finite steps h_step. "
                "Euler's 1st-order rule leaks error linearly ~ h, forcing millions of steps for orbital stability, whereas 4th-order Runge-Kutta (RK4) shrinks global drift as h^4!"
            ),
            variables=[
                {"symbol": "err_rk4", "units": "1", "meaning": "Global cumulative numerical integration error at step h_step"},
                {"symbol": "c_const", "units": "1", "meaning": "Asymptotic Taylor remainder prefactor set by solution smoothness"},
                {"symbol": "h_step", "units": "1", "meaning": "Dimensionless normalized integration step size h / T_char"},
            ],
            regime_limits="Requires smooth C^5 solutions without shock discontinuities; stiff PDEs require implicit solvers and orbital long-term integrations prefer symplectic Verlet rules.",
            derivation_steps=[
                "Match four slope evaluations (k1 midpoint, k2, k3, endpoint k4) to annihilate local Taylor truncation errors through O(h^4).",
                "Accumulate N ~ 1/h steps cleanly: global error ~ (1/h) * O(h^5) = O(h^4).",
                "Halving step h_step -> h_step/2 shrinks error by (1/2)^4 = 1/16.",
            ],
            universe_anchor="Powers rocket trajectory solvers, ScienceBot numerical ODE checks, N-body spacecraft rendezvous, and real-time flight simulators.",
            worked_example={
                "prompt": "With smoothness factor c_const = 2.0 at step size h_step = 0.05, compute RK4 global error scale err_rk4.",
                "solution_python": "err = 2.0 * (0.05 ** 4)\nprint(f'ANSWER={err:.6e} UNIT=1')\n",
                "scratch_steps": [
                    {"step": 1, "note": "Compute 0.05^4 = 6.25e-6", "latex": r"\color{#38bdf8}{\text{err}_{\text{RK4}}} = 2.0 \cdot \color{#fb7185}{\cancel{0.05^4}}\,6.25\times 10^{-6}"},
                    {"step": 2, "note": "Already accurate to ~1.25e-5 with just 20 steps!", "latex": r"\boxed{\color{#4ade80}{\text{err}_{\text{RK4}} = 1.2500 \times 10^{-5}}}"},
                ],
            },
            problems=[
                {
                    "id": "prob_math_rk4_halve",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "Halve the step size to h_step = 0.025 (c_const = 2.0). Compute the new global RK4 error err_rk4.",
                    "hint": "Evaluate 2.0 * (0.025**4) or divide 1.25e-5 by 16.",
                    "common_pitfall": "Dividing error by 4 instead of 2^4 = 16.",
                    "explanation": "Cutting h in half drops global error 16x down to 7.8125e-7!",
                    "solution_python": "err = 2.0 * (0.025 ** 4)\nprint(f'ANSWER={err:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Divide prior error by 16", "latex": r"\text{err}' = \frac{1.25\times 10^{-5}}{16}"},
                        {"step": 2, "note": "Quartic precision jump", "latex": r"\boxed{\color{#4ade80}{\text{err}' = 7.8125 \times 10^{-7}}}"},
                    ],
                },
                {
                    "id": "prob_math_rk4_coarse",
                    "problem_type": "numeric",
                    "difficulty": 1,
                    "prompt": "If step grows 4x larger to h_step = 0.20 (c_const = 2.0), compute err_rk4.",
                    "hint": "Evaluate 2.0 * (0.20**4).",
                    "common_pitfall": "Using factor 4 instead of 4^4 = 256.",
                    "explanation": "Error explodes 256x up to 3.2e-3 when quadrupling step size.",
                    "solution_python": "err = 2.0 * (0.20 ** 4)\nprint(f'ANSWER={err:.6e} UNIT=1')\n",
                    "scratch_steps": [
                        {"step": 1, "note": "Evaluate 2 * 0.0016", "latex": r"\text{err} = 2.0\,(0.0016)"},
                        {"step": 2, "note": "Coarse step error", "latex": r"\boxed{\color{#4ade80}{\text{err} = 3.2000 \times 10^{-3}}}"},
                    ],
                },
            ],
        ),
    ]
