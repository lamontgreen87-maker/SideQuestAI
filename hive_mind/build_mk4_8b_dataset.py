"""Build the Clean Qwen3-8B (`ScienceBot Mk4-8B`) Training Datasets:
  1. `mk4_8b_sft.jsonl`:
     - Curated `<think>` + Math-First Scientist SFT (`mk4_replay_warmup_sft.jsonl`, zero "Jupititor"/Frankenstein contamination)
     - Verified Antigravity-authored physics repairs (`mk4_ag_shard_*_sft.jsonl`)
     - Verified live Dynamic Sectionizer + Shard + Recombiner trajectories (`mk4_sharded_sft.jsonl`)
     - Explicit canonical Sectionizer `2..6` granularity demonstrations (2-section simple vs 4-section standard vs 5-section coupled ODE)
  2. `mk4_8b_method_dpo.jsonl`:
     - Filters OUT trivial 4B-only syntax/JSON crashes (broken JSON braces, missing quotes) that give 8B near-zero gradient,
       and KEEPS high-signal **Scientific & Methodological Hard Negatives**:
         * Valid JSON/Python that guesses mental-math `assert` bounds vs invariant-only `np.isfinite`
         * Printing `FAIL` on a genuine `HONEST_NULL` vs honest null reporting
         * Faking `np.random` catalog data vs loading real `OPEN_CATALOGS_MANIFEST` / `GWTC_CATALOG_PATH` columns
         * Over-rambling `<think>` (>400 words) vs crisp `[OBSERVE -> COMPARE -> HYPOTHESIS]` reasoning
         * Antigravity-repaired physics/unit failures (`mk4_ag_shard_*_dpo.jsonl`)
         * Sectionizer granularity contrasts (clean 1-operation sections with shared SI units vs bloated/unit-mismatched splits)
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "memory" / "training"

SCOUT_SYS = (
    "You are ScienceBot Mk4-8B Sectionizer & Hypothesis Architect. Keep <think> concise (<120 words): "
    "identify the governing physical equation, units, and independent computational seams, then output ONLY the requested plain-text lines."
)
WRITER_SYS = (
    "You are ScienceBot Mk4-8B, an Experimental Scientist governed by the Math-First Scientific Engine. "
    "Keep <think> concise (<160 words): run [1. OBSERVE -> 2. COMPARE -> 3. HYPOTHESIS] and check SI units, "
    "then output valid JSON. Assert ONLY `np.isfinite(...)` (never guessed numeric bounds!), never invent numbers not printed by Python, "
    "and ALWAYS end stdout with `PASS` (`VERDICT=CONFIRMED` or `VERDICT=HONEST_NULL`)."
)


def _has_legacy_scar(text: str) -> bool:
    tl = (text or "").lower()
    return any(
        bad in tl
        for bad in (
            "jupititor",
            "during host reboot",
            "pod_idle_bridge",
            "solve kvl & kcl algebraically",
        )
    )


def _extract_json_after_think(text: str) -> Dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i : j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_canonical_sectionizer_examples() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Seed canonical 2-section, 4-section, and 5-section Sectionizer SFT + DPO contrasts for Qwen3-8B."""
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    cases = [
        # Case 1: Simple algebraic relation -> 2 sections (don't over-shard!)
        {
            "prompt": (
                "Domain: Relativistic Astrophysics\n"
                "Assigned arXiv Paper:\nTitle: Gravitational redshift saturation near ultra-compact Tolman VII spheres\n"
                "Abstract: We compare the exact surface gravitational redshift z_surf = (1 - 2*G*M/(R*c^2))^(-1/2) - 1 for M = 2.05 M_sun, R = 11.2 km against the weak-field Newtonian approximation z_weak = G*M/(R*c^2).\n"
                "Target Hypothesis: Exact relativistic surface redshift exceeds weak-field Newtonian approximation by >20% at M = 2.05 M_sun, R = 11.2 km.\n"
                "YOUR ONLY JOB IS SECTIONING: Decide how many small ~15-line Python sections (`2` to `6`) are needed so EVERY section performs ONLY ONE mathematical operation."
            ),
            "chosen": (
                "<think>\n"
                "This is a direct comparison between one exact algebraic formula z_surf and one weak-field baseline z_weak at fixed M=2.05 M_sun, R=11.2e3 m. "
                "No catalog loading or ODE solver is required, so 2 clean sections avoid unnecessary overhead while isolating the exact GR calculation from the weak-field control.\n"
                "</think>\n"
                "SECTION_COUNT: 2\n"
                "SHARED_CONSTANTS: G=6.67430e-11 m^3/(kg*s^2), c=2.99792458e8 m/s, M_sun=1.98847e30 kg, M=2.05*M_sun, R=11.2e3 m\n"
                "SECTION_1: Compute compactness beta = G*M/(R*c^2) and exact general-relativistic surface redshift z_surf = (1 - 2*beta)**(-0.5) - 1.\n"
                "SECTION_2: Compute weak-field Newtonian baseline z_weak = G*M/(R*c^2) in identical SI units and fractional excess (z_surf - z_weak)/z_weak."
            ),
            "rejected": (
                "<think>\n"
                "Let's break this into 6 sections and also load GWTC_CATALOG_PATH and run a Monte Carlo loop inside Section 1.\n"
                "</think>\n"
                "SECTION_COUNT: 6\n"
                "SHARED_CONSTANTS: R=11.2 (in km in Section 1 and meters in Section 2), seed=42\n"
                "SECTION_1: Load GWTC_CATALOG_PATH, convert units, compute z_surf, z_weak, run 10000 bootstrap trials, and fit a polynomial.\n"
                "SECTION_2: Re-compute z_surf again with R=11.2."
            ),
        },
        # Case 2: Coupled multi-step ODE + null + sweep -> 5 sections (split thoroughly!)
        {
            "prompt": (
                "Domain: Nonlinear Dynamics & Plasma Physics\n"
                "Assigned arXiv Paper:\nTitle: Collisional damping of nonlinear Langmuir wave envelopes in warm magnetized plasma\n"
                "Abstract: We model envelope amplitude A(t) under cubic Landau-damped evolution dA/dt = -nu_c*A - alpha*A^3 over t in [0, 50] s with A(0)=1.2 V/m, nu_c=0.04 s^-1, alpha=0.09 (V/m)^-2 s^-1, comparing against undamped linear exponential decay (alpha=0) and sweeping alpha across [0.01, 0.25].\n"
                "Target Hypothesis: Cubic nonlinear damping reduces terminal amplitude A(50) by >35% relative to pure linear collisional decay (alpha=0).\n"
                "YOUR ONLY JOB IS SECTIONING: Decide how many small ~15-line Python sections (`2` to `6`) are needed so EVERY section performs ONLY ONE mathematical operation."
            ),
            "chosen": (
                "<think>\n"
                "This problem couples parameter/timescale calibration, nonlinear ODE integration (solve_ivp), an analytic/ODE linear null baseline (alpha=0), "
                "a Bernoulli exact analytic cross-check, and an 8-point nonlinear parameter sweep over alpha. Splitting into 5 single-operation ~15-line sections keeps every call trivial and unit-consistent.\n"
                "</think>\n"
                "SECTION_COUNT: 5\n"
                "SHARED_CONSTANTS: A0=1.2 V/m, nu_c=0.04 s^-1, alpha=0.09 V^-2*m^2*s^-1, t_end=50.0 s\n"
                "SECTION_1: Calibrate dimensionless nonlinearity ratio gamma = alpha*(A0**2)/nu_c and characteristic damping time tau_c = 1/nu_c.\n"
                "SECTION_2: Integrate nonlinear ODE dA/dt = -nu_c*A - alpha*A**3 on [0, 50] s via scipy.integrate.solve_ivp to measure A_nonlin(50).\n"
                "SECTION_3: Compute independent linear collisional baseline A_lin(50) = A0*exp(-nu_c*t_end) for alpha=0 in identical V/m units.\n"
                "SECTION_4: Verify exact Bernoulli closed-form solution A_exact(50) against numerical ODE A_nonlin(50) to confirm integration accuracy.\n"
                "SECTION_5: Sweep alpha across 10 values in np.linspace(0.01, 0.25, 10) and measure suppression ratio A_nonlin(50)/A_lin(50) slope."
            ),
            "rejected": (
                "<think>\n"
                "Put the ODE solver, linear baseline, Monte Carlo noise, and alpha sweep all inside Section 1 so there are fewer sections.\n"
                "</think>\n"
                "SECTION_COUNT: 2\n"
                "SHARED_CONSTANTS: use default units\n"
                "SECTION_1: Write a full solve_ivp solver for dA/dt, also solve alpha=0, also sweep alpha across 20 values and run stats.ttest_ind and polyfit all in one script.\n"
                "SECTION_2: Print summary."
            ),
        },
        # Case 3: Observational catalog mission -> 4 sections
        {
            "prompt": (
                "Domain: Observational Cosmology & Supernovae\n"
                "Assigned Empirical Catalog Mission:\nPantheon+SH0ES Slice #7: Test Hubble residual scatter sigma(mu_sh0es - mu_LCDM) between low-z (0.01 < zhd < 0.10) and high-z (zhd >= 0.50) Type Ia supernovae.\n"
                "Target Hypothesis: High-redshift SNe (zhd >= 0.50) exhibit larger distance-modulus residual scatter than low-redshift SNe (0.01 < zhd < 0.10) after flat-LambdaCDM subtraction.\n"
                "YOUR ONLY JOB IS SECTIONING: Decide how many small ~15-line Python sections (`2` to `6`) are needed so EVERY section performs ONLY ONE mathematical operation."
            ),
            "chosen": (
                "<think>\n"
                "Catalog analysis needs: (1) clean non-null filtering & cohort counts from Pantheon+, (2) flat-LambdaCDM residual scatter in low-z cohort, "
                "(3) flat-LambdaCDM residual scatter in high-z cohort + Levene/F variance comparison, and (4) 8-bin redshift sweep of residual MAD. Four 15-line sections isolate each operation cleanly.\n"
                "</think>\n"
                "SECTION_COUNT: 4\n"
                "SHARED_CONSTANTS: c_kms=299792.458 km/s, H0=73.04 km/s/Mpc, Omega_m=0.334, z_low_band=(0.01, 0.10), z_high_min=0.50\n"
                "SECTION_1: Load Pantheon+ rows from OPEN_CATALOGS_MANIFEST, filter non-null zhd, mu_sh0es, mu_err > 0, and report clean low-z and high-z sample counts.\n"
                "SECTION_2: Compute flat-LambdaCDM theoretical distance modulus and Hubble residual standard deviation & MAD for the low-z (0.01 < zhd < 0.10) cohort.\n"
                "SECTION_3: Compute Hubble residual standard deviation & Levene test p-value for the high-z (zhd >= 0.50) cohort against low-z in identical mag units.\n"
                "SECTION_4: Sweep 8 redshift quantiles across Pantheon+ and measure residual scatter vs redshift correlation."
            ),
            "rejected": (
                "<think>\n"
                "Generate synthetic supernova redshifts with np.random.uniform instead of opening the catalog file.\n"
                "</think>\n"
                "SECTION_COUNT: 3\n"
                "SHARED_CONSTANTS: N=500 synthetic SNe\n"
                "SECTION_1: Generate z = np.random.uniform(0.01, 1.0, 500) and fake mu_sh0es.\n"
                "SECTION_2: Compare first half vs second half.\n"
                "SECTION_3: Sweep random noise."
            ),
        },
    ]

    for c in cases:
        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SCOUT_SYS},
                    {"role": "user", "content": c["prompt"]},
                    {"role": "assistant", "content": c["chosen"]},
                ]
            }
        )
        dpo_rows.append(
            {
                "family": "sectionizer_granularity_8b",
                "prompt": [
                    {"role": "system", "content": SCOUT_SYS},
                    {"role": "user", "content": c["prompt"]},
                ],
                "chosen": c["chosen"],
                "rejected": c["rejected"],
            }
        )
    return sft_rows, dpo_rows


def build_8b_datasets() -> Dict[str, int]:
    sft_out: List[Dict[str, Any]] = []
    dpo_out: List[Dict[str, Any]] = []
    seen_sft_hashes: set[str] = set()
    seen_dpo_hashes: set[str] = set()
    sft_title_counts: Dict[str, int] = {}
    sft_rut_counts: Dict[str, int] = {"shadow_radius": 0, "radiated_mass_frac": 0, "gwtc_37": 0, "kerr_qnm": 0}
    dpo_rut_counts: Dict[str, int] = {"shadow_radius": 0, "radiated_mass_frac": 0, "gwtc_37": 0}

    def _normalize_think_turn(content: str) -> str:
        c = (content or "").strip()
        if "</think>" in c and "<think>" not in c:
            c = "<think>\n" + c
        return c

    def _rut_bucket(text: str) -> str:
        tl = (text or "").lower()
        if "shadow radius" in tl or "sgr a*" in tl or "einstein-gauss-bonnet" in tl:
            return "shadow_radius"
        if "radiated mass fraction" in tl:
            return "radiated_mass_frac"
        if "3.7" in tl and ("gwtc" in tl or "ringdown" in tl):
            return "gwtc_37"
        if "quasinormal" in tl and "kerr" in tl:
            return "kerr_qnm"
        return ""

    def _add_sft(rec: Dict[str, Any], allow_rut_bypass: bool = False) -> None:
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return
        norm_msgs = []
        has_valid_think = False
        assist_blob = ""
        for m in msgs:
            role = str(m.get("role") or "")
            content = str(m.get("content") or "")
            if role == "assistant":
                content = _normalize_think_turn(content)
                if "<think>" not in content or "</think>" not in content:
                    return
                has_valid_think = True
                assist_blob += "\n" + content
            norm_msgs.append({"role": role, "content": content})
        if not has_valid_think:
            return

        blob = json.dumps(norm_msgs, ensure_ascii=False)
        if _has_legacy_scar(blob):
            return

        # Cap repetitive Sgr A* / GWTC-3.7 / radiated-mass ruts so 8B stays domain-diverse
        if not allow_rut_bypass:
            rb = _rut_bucket(assist_blob)
            if rb:
                if sft_rut_counts.get(rb, 0) >= 3:
                    return
                sft_rut_counts[rb] = sft_rut_counts.get(rb, 0) + 1
            m_t = re.search(r'"title"\s*:\s*"([^"]+)"', assist_blob)
            if m_t:
                tpfx = re.sub(r"[^a-z0-9]+", " ", m_t.group(1).lower()).strip()[:42]
                if tpfx and sft_title_counts.get(tpfx, 0) >= 3:
                    return
                if tpfx:
                    sft_title_counts[tpfx] = sft_title_counts.get(tpfx, 0) + 1

        h = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
        if h not in seen_sft_hashes:
            seen_sft_hashes.add(h)
            sft_out.append({"messages": norm_msgs})

    # 1. Canonical Sectionizer SFT + DPO
    canon_sft, canon_dpo = _build_canonical_sectionizer_examples()
    for r in canon_sft:
        _add_sft(r)
    dpo_out.extend(canon_dpo)

    # 2. Curated Replay SFT (`mk4_replay_warmup_sft.jsonl`)
    replay_path = TRAIN_DIR / "mk4_replay_warmup_sft.jsonl"
    if replay_path.exists():
        for ln in replay_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if "messages" in obj:
                _add_sft(obj)
            elif obj.get("prompt") and obj.get("completion"):
                p = obj["prompt"]
                msgs = list(p) if isinstance(p, list) else [{"role": "system", "content": WRITER_SYS}, {"role": "user", "content": str(p)}]
                msgs.append({"role": "assistant", "content": str(obj["completion"])})
                _add_sft({"messages": msgs})

    # 3. Antigravity-repaired physics SFT (`mk4_ag_shard_*_sft.jsonl`)
    for p_str in sorted(glob.glob(str(TRAIN_DIR / "mk4_ag_shard_*_sft.jsonl"))):
        for ln in Path(p_str).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if "messages" in obj:
                    _add_sft(obj)
            except Exception:
                pass

    # 4. Live Verified Sharded / Sectionizer trajectories (`mk4_sharded_sft.jsonl`)
    sharded_sft_path = TRAIN_DIR / "mk4_sharded_sft.jsonl"
    sharded_added = 0
    if sharded_sft_path.exists():
        for ln in sharded_sft_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            resp = str(rec.get("response") or "").strip()
            if not resp or _has_legacy_scar(resp):
                continue
            stage = str(rec.get("role_stage") or "")
            if stage in ("decomposer", "sectionizer", "hypothesis_scout"):
                user_txt = str(rec.get("mission") or "").strip()
                if rec.get("hypothesis_in"):
                    user_txt += "\nHypothesis Brief:\n" + str(rec["hypothesis_in"]).strip()
                sys_txt = SCOUT_SYS
            else:
                user_txt = str(rec.get("prompt") or "").strip()
                sys_txt = WRITER_SYS
            if user_txt and "</think>" in resp:
                _add_sft(
                    {
                        "messages": [
                            {"role": "system", "content": sys_txt},
                            {"role": "user", "content": user_txt},
                            {"role": "assistant", "content": resp},
                        ]
                    },
                    allow_rut_bypass=True,
                )
                sharded_added += 1

    # 5. Filter `mk4_thinking_dpo.jsonl` + `mk4_ag_shard_*_dpo.jsonl` for Qwen3-8B Hard Scientific Negatives!
    #    Drop pairs where `rejected` is just broken JSON/missing code (4B syntax noise),
    #    KEEP pairs where `rejected` parses as JSON (or is a reasoning-length contrast / Antigravity physics repair)
    #    so 8B learns subtle scientific, unit, statistical, and reasoning boundaries!
    dropped_syntax_4b = 0
    kept_hard_negatives = 0
    dpo_sources = [TRAIN_DIR / "mk4_thinking_dpo.jsonl"] + [
        Path(p) for p in sorted(glob.glob(str(TRAIN_DIR / "mk4_ag_shard_*_dpo.jsonl")))
    ]
    for src in dpo_sources:
        if not src.exists():
            continue
        is_ag = "ag_shard" in src.name
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                pair = json.loads(ln)
            except Exception:
                continue
            chosen = _normalize_think_turn(str(pair.get("chosen") or ""))
            rejected = _normalize_think_turn(str(pair.get("rejected") or ""))
            prompt = pair.get("prompt")
            fam = str(pair.get("family") or "")
            if not chosen or not rejected or not prompt or "<think>" not in chosen or "</think>" not in chosen:
                continue
            if "qwen3_32b" in fam.lower():
                continue
            if _has_legacy_scar(chosen) or _has_legacy_scar(str(prompt)):
                continue
            rb_d = _rut_bucket(chosen)
            if rb_d in dpo_rut_counts and not is_ag:
                if dpo_rut_counts[rb_d] >= 8:
                    continue
                dpo_rut_counts[rb_d] += 1
            c_obj = _extract_json_after_think(chosen)
            if not c_obj or not str(c_obj.get("experiment_code") or "").strip():
                continue

            r_obj = _extract_json_after_think(rejected)
            r_code = str((r_obj or {}).get("experiment_code") or "")
            # Is this a genuine 8B-worthy contrast rather than a pure 4B broken-JSON/empty-code crash?
            has_scientific_flaw = bool(
                is_ag
                or "concise_think" in fam
                or "anti_hack" in fam
                or "assert" in r_code
                or "PASS = False" in r_code
                or "np.random" in r_code
                or "GWTC_CATALOG_PATH" in r_code
                or (r_obj is not None and len(r_code) >= 40)
            )
            if not has_scientific_flaw:
                dropped_syntax_4b += 1
                continue

            h = hashlib.sha1(f"{chosen[:300]}||{rejected[:300]}".encode("utf-8")).hexdigest()[:16]
            if h in seen_dpo_hashes:
                continue
            seen_dpo_hashes.add(h)
            dpo_out.append(
                {
                    "family": fam or ("antigravity_8b_repair" if is_ag else "methodological_hard_negative_8b"),
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
            kept_hard_negatives += 1

    out_sft_path = TRAIN_DIR / "mk4_8b_sft.jsonl"
    out_dpo_path = TRAIN_DIR / "mk4_8b_method_dpo.jsonl"
    out_sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_out) + "\n", encoding="utf-8")
    out_dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_out) + "\n", encoding="utf-8")

    return {
        "sft_total": len(sft_out),
        "sharded_sft_included": sharded_added,
        "dpo_8b_total": len(dpo_out),
        "kept_hard_negatives": kept_hard_negatives,
        "dropped_trivial_4b_syntax_pairs": dropped_syntax_4b,
    }


if __name__ == "__main__":
    stats = build_8b_datasets()
    print(json.dumps(stats, indent=2))
