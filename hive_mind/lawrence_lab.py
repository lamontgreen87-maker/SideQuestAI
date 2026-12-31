"""Lawrence Invention Lab — Autonomous Hypothesis Synthesis & Sandbox Experimentation.

Gives Lawrence his own closed-loop scientific invention process independent of
ScienceBot's research loop:
  1. Select an invention target from `lawrence.db` (open tension, unlinked
     cross-frontier Rosetta equation pair, verified principle, or user topic).
  2. Synthesize a falsifiable physical/mathematical mechanism, candidate equation
     with SI units, null baseline prediction, and a self-contained Python
     simulation/numerical lab script.
  3. Validate through 3 deterministic gates:
       - Gate 1: Static AST firewall (reusing `codebot.audit_code_ast`)
       - Gate 2: SymPy & SI dimensional homogeneity (`universe_canon.validate_equation_candidate`)
       - Gate 3: Isolated subprocess execution (`python -I -X utf8`) with
         quantitative measurement & null/ablation verification.
  4. Repair failed scripts/equations iteratively up to `max_repairs` times.
  5. Log every run (`CONFIRMED`, `REFUTED`, `ERROR`) in `lawrence.db`
     (`lab_experiments`), promote confirmed discoveries into `equations`,
     `equation_edges`, `principles`, and `test_verdicts`, and record SFT pairs.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import urllib.error
import urllib.request

from codebot import audit_code_ast
from universe_canon import validate_equation_candidate

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = Path(os.getenv("MEM_DIR", str(BASE_DIR / "memory")))
LAWRENCE_DB = Path(os.getenv("LAWRENCE_DB_FILE", str(MEM_DIR / "lawrence.db")))
TRAIN_DIR = MEM_DIR / "training"
LAB_SFT_FILE = TRAIN_DIR / "lawrence_lab_sft.jsonl"
RUNPOD_PROGRESS_FILE = TRAIN_DIR / "runpod_live_progress.json"

GWTC_CATALOG_FILE = MEM_DIR / "gwtc_catalog.json"
GWOSC_STRAIN_MANIFEST = MEM_DIR / "gwosc_strain" / "manifest.json"
OPEN_CATALOGS_MANIFEST = MEM_DIR / "open_catalogs" / "manifest.json"

_OBS_DOMAIN_KEYWORDS = (
    "gwtc", "gwosc", "ligo", "strain", ".hdf5", "hdf5",
    "exoplanet", "kepler", "pl_orbper", "pl_eqt", "pl_rade",
    "pantheon", "supernova", "sne", "sh0es", "hubble residual",
    "gaia", "parallax", "chime", "frb", "dm_fitb", "scat_time",
    "noaa", "sunspot", "solar cycle", "chem_elements", "electronegativity",
    "ionization_energy", "atomic_radius", "atomic weight", "earthquake",
    "cern_dimuon", "dimuon", "invariant_mass_gev", "iaea_nuclides", "nuclide",
    "binding_per_a_kev", "superconductors", "supercon", "critical_temp",
    "climate_co2_enso", "mauna loa", "gistemp", "oni_enso",
    "nasa_fireballs", "fireball", "bolide", "nasa_neos", "asteroid", "moid_au",
    "smbh_quasars", "smbh_msigma", "xray_binary_bhs", "blackcat", "log_bh_msun",
    "log_edd_ratio", "log_sigma_kms", "kerr_gpu_lab", "ringdown", "qnm",
    "chi_eff", "chirp_mass", "lumina", "reionization", "sdss", "desi",
    "gravitational-wave", "gravitational wave", "compact binary",
)

_SYNTHETIC_RNG_CALLS = {
    "normal", "standard_normal", "rand", "random", "randn", "gauss", "uniform", "beta",
    "gamma", "exponential", "poisson", "binomial", "randint", "randrange",
    "lognormal", "chisquare", "multivariate_normal", "triangular",
    "weibull", "vonmises",
}

_CATALOG_ENV_TOKENS = ("GWTC_CATALOG_PATH", "OPEN_CATALOGS_MANIFEST", "GWOSC_STRAIN_MANIFEST")

_KNOWN_REAL_DATA_MARKERS = (
    "gwtc", "gwosc", "hdf5", "exoplanet", "pantheon", "gaia",
    "chime", "chem", "noaa", "solar", "earthquake", "open_catalogs", "eht",
    "cern_dimuon", "dimuon", "iaea_nuclides", "nuclide", "superconductors", "supercon",
    "climate_co2_enso", "gistemp", "enso", "nasa_fireballs", "fireball", "nasa_neos", "asteroid",
    "smbh_quasars", "smbh_msigma", "xray_binary_bhs", "blackcat", "kerr_gpu_lab",
)

_HTTP_UA = "LawrenceLab/1.0"

_EXTRA_BLOCKED_PATTERNS = (
    "shutil.rmtree",
    "os.remove",
    "os.unlink",
    "subprocess.",
    "socket.",
)

WHO_WHAT_WHY_KEYS: Tuple[str, ...] = ("who", "what", "why")

SCIENTIFIC_METHOD_STEPS: Tuple[str, ...] = (
    "1_observe_and_question",
    "2_who_what_why_frame",
    "3_hypothesis_and_null",
    "4_controlled_experiment",
    "5_analysis_and_verdict",
    "6_conclusion_and_next",
)

_PLACEHOLDER_STRS = {"", "n/a", "na", "none", "null", "tbd", "todo", "unknown", "..."}


def build_structured_who_what_why(
    *,
    actor: str = "Lawrence",
    target_organ: str = "lawrence_lab",
    observer_or_system: str = "",
    beneficiary: str = "",
    observable: str = "",
    equation: str = "",
    regime: str = "",
    causal_mechanism: str = "",
    confounder_risk: str = "",
    decision_reason: str = "",
) -> Dict[str, str]:
    """Construct a grounded WHO / WHAT / WHY cognitive frame without fabricating data."""
    who_parts = [f"Actor={actor}->{target_organ}"]
    if observer_or_system:
        who_parts.append(f"Observer/System={observer_or_system}")
    if beneficiary:
        who_parts.append(f"Serves={beneficiary}")

    what_parts = []
    if observable:
        what_parts.append(f"Observable={observable}")
    if equation:
        what_parts.append(f"Law={equation}")
    if regime:
        what_parts.append(f"Regime={regime}")

    why_parts = []
    if causal_mechanism:
        why_parts.append(f"Mechanism={causal_mechanism}")
    if confounder_risk:
        why_parts.append(f"Confounder/Failure={confounder_risk}")
    if decision_reason:
        why_parts.append(f"Rationale={decision_reason}")

    return {
        "who": " | ".join(who_parts)[:360],
        "what": (" | ".join(what_parts) or observable or equation or "Target scientific relation")[:360],
        "why": (" | ".join(why_parts) or causal_mechanism or decision_reason or "First-principles falsification")[:360],
    }


def extract_who_what_why(
    prop: Mapping[str, Any],
    *,
    fallback_frame: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Normalize WHO / WHAT / WHY from either nested `who_what_why` dict or top-level keys."""
    nested = prop.get("who_what_why") if isinstance(prop.get("who_what_why"), Mapping) else {}
    fb = fallback_frame if isinstance(fallback_frame, Mapping) else {}
    out: Dict[str, str] = {}
    for k in WHO_WHAT_WHY_KEYS:
        val = str(nested.get(k) or prop.get(k) or fb.get(k) or "").strip()
        out[k] = val[:400]
    return out


def validate_who_what_why(frame: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Verify WHO, WHAT, and WHY are all present and substantive."""
    errs: List[str] = []
    for k in WHO_WHAT_WHY_KEYS:
        val = str(frame.get(k) or "").strip()
        if val.lower() in _PLACEHOLDER_STRS or len(val) < 12:
            errs.append(f"WHO/WHAT/WHY Brain missing substantive `{k}` framing (>= 12 chars)")
    return (len(errs) == 0), errs


def extract_scientific_method(
    prop: Mapping[str, Any],
    *,
    fallback_target: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    verdict: str = "",
    control_passed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Normalize 6-step Ordered Scientific Method record for DB storage and UI rendering."""
    sm_in = prop.get("scientific_method") if isinstance(prop.get("scientific_method"), Mapping) else {}
    fb = fallback_target if isinstance(fallback_target, Mapping) else {}

    def _pick(*keys: str, default: str = "", limit: int = 420) -> str:
        for k in keys:
            v = str(sm_in.get(k) or prop.get(k) or "").strip()
            if v:
                return v[:limit]
        return default[:limit]

    obs = _pick("observation", "observe", default=str(fb.get("title") or ""))
    qst = _pick("question", "research_question", default=str(fb.get("context") or ""))
    hyp = _pick("hypothesis", default=str(fb.get("title") or ""))
    null_p = _pick("null_prediction", "null_hypothesis")
    crit = _pick("pre_registered_criterion", "pass_criterion", "criterion")
    ctrl = _pick("control_plan", "negative_control", "control")
    ana = _pick("analysis", "error_analysis")
    conc = _pick("conclusion", "conclusion_summary")
    nxt = _pick("next_question", "follow_up")
    if not ana and isinstance(metrics, Mapping) and metrics:
        ana = f"Verdict={verdict or 'PENDING'} | ControlPassed={control_passed} | Metrics={json.dumps(dict(metrics))[:240]}"

    stages_complete = all(
        len(x) >= 10 and x.lower() not in _PLACEHOLDER_STRS
        for x in (obs, qst, hyp, null_p, crit, ctrl, conc, nxt)
    )
    return {
        "observation": obs,
        "question": qst,
        "hypothesis": hyp,
        "null_prediction": null_p,
        "pre_registered_criterion": crit,
        "control_plan": ctrl,
        "analysis": ana,
        "conclusion": conc,
        "next_question": nxt,
        "control_passed": control_passed,
        "stages": list(SCIENTIFIC_METHOD_STEPS),
        "stages_complete": stages_complete,
    }


def validate_scientific_method_proposal(prop: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Enforce WHO/WHAT/WHY Brain and full Scientific Method fields before running sandbox."""
    errs: List[str] = []
    www = extract_who_what_why(prop)
    _, www_errs = validate_who_what_why(www)
    errs.extend(www_errs)

    sm_in = prop.get("scientific_method") if isinstance(prop.get("scientific_method"), Mapping) else {}
    required_pairs = (
        ("observation", ("observation", "observe"), "1. Observation"),
        ("question", ("question", "research_question"), "1. Research Question"),
        ("hypothesis", ("hypothesis",), "3. Falsifiable Hypothesis"),
        ("null_prediction", ("null_prediction", "null_hypothesis"), "3. Null Baseline Prediction"),
        ("pre_registered_criterion", ("pre_registered_criterion", "pass_criterion", "criterion"), "3. Pre-Registered Pass/Fail Criterion"),
        ("control_plan", ("control_plan", "negative_control", "control"), "4. Negative/Limiting Control Design"),
        ("conclusion", ("conclusion", "conclusion_summary"), "6. Scientific Conclusion"),
        ("next_question", ("next_question", "follow_up"), "6. Next Frontier Question"),
    )
    for _, aliases, label in required_pairs:
        val = ""
        for a in aliases:
            v = str(sm_in.get(a) or prop.get(a) or "").strip()
            if v:
                val = v
                break
        if val.lower() in _PLACEHOLDER_STRS or len(val) < 10:
            errs.append(f"Scientific Method missing {label} (>= 10 chars)")
    return (len(errs) == 0), errs


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.strip().encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _open_db(db_path: Path, timeout: float = 15.0) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def ensure_lab_schema(db_path: Path = LAWRENCE_DB) -> None:
    """Create and migrate the `lab_experiments` table in `lawrence.db` if absent."""
    conn = _open_db(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS lab_experiments (
                id TEXT PRIMARY KEY,
                tension_id TEXT DEFAULT '',
                invention_name TEXT NOT NULL,
                domain TEXT NOT NULL,
                pillar TEXT NOT NULL DEFAULT 'frontier_a',
                hypothesis TEXT NOT NULL,
                lhs_expr TEXT DEFAULT '',
                rhs_expr TEXT DEFAULT '',
                vars_json TEXT DEFAULT '{}',
                dims_checked INTEGER DEFAULT 0,
                null_prediction TEXT DEFAULT '',
                who_text TEXT DEFAULT '',
                what_text TEXT DEFAULT '',
                why_text TEXT DEFAULT '',
                scientific_method_json TEXT DEFAULT '{}',
                control_passed INTEGER DEFAULT 0,
                experiment_code TEXT NOT NULL,
                sandbox_output TEXT DEFAULT '',
                metrics_json TEXT DEFAULT '{}',
                verdict TEXT NOT NULL,
                promoted_eq_id TEXT DEFAULT '',
                promoted_principle_id TEXT DEFAULT '',
                attempts INTEGER DEFAULT 1,
                duration_ms REAL DEFAULT 0.0,
                model_used TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_lab_experiments_created
                ON lab_experiments(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_lab_experiments_verdict
                ON lab_experiments(verdict, created_at DESC);
            """
        )
        existing_cols = {
            str(r[1]) for r in conn.execute("PRAGMA table_info(lab_experiments)").fetchall()
        }
        migrations = (
            ("who_text", "TEXT DEFAULT ''"),
            ("what_text", "TEXT DEFAULT ''"),
            ("why_text", "TEXT DEFAULT ''"),
            ("scientific_method_json", "TEXT DEFAULT '{}'"),
            ("control_passed", "INTEGER DEFAULT 0"),
            ("real_data_used", "INTEGER DEFAULT 0"),
            ("data_source", "TEXT DEFAULT ''"),
        )
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE lab_experiments ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw LLM output, tolerating markdown code fences."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", txt, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced + [txt]
    for cand in candidates:
        s = cand.strip()
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(s[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def _strip_code_fences(code: str) -> str:
    txt = str(code or "").strip()
    m = re.match(r"^```(?:python|py)?\s*\n(.*?)\n```\s*$", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return txt


def load_env_var(name: str) -> str:
    """Read an environment variable from process env or `C:/dt/hive_mind/.env`."""
    val = (os.getenv(name) or "").strip()
    if val:
        return val
    env_p = BASE_DIR / ".env"
    if env_p.is_file():
        prefix = f"{name}="
        for ln in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if s.startswith(prefix):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _load_openrouter_key() -> str:
    return load_env_var("OPENROUTER_API_KEY")


def _extract_attr_or_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def target_requires_real_data(
    target: Mapping[str, Any],
    prop: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when target/hypothesis makes empirical claims covered by local real catalogs."""
    if not (GWTC_CATALOG_FILE.is_file() or OPEN_CATALOGS_MANIFEST.is_file() or GWOSC_STRAIN_MANIFEST.is_file()):
        return False
    parts = [
        str(target.get("title") or ""),
        str(target.get("domain") or ""),
        str(target.get("context") or ""),
    ]
    if isinstance(prop, Mapping):
        parts.extend([
            str(prop.get("invention_name") or ""),
            str(prop.get("domain") or ""),
            str(prop.get("hypothesis") or ""),
        ])
    blob = " ".join(parts).lower()
    return any(kw in blob for kw in _OBS_DOMAIN_KEYWORDS)


def audit_real_data_usage(code: str) -> Tuple[bool, List[str]]:
    """Enforce that observational experiments load real catalogs via env paths and do not synthesize datasets."""
    reasons: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError while auditing real-data usage: {exc}"]

    str_consts: set[str] = set()
    call_names: set[str] = set()
    synth_calls: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            str_consts.add(node.value)
        elif isinstance(node, ast.Call):
            fn_name = _extract_attr_or_name(node.func)
            if fn_name:
                call_names.add(fn_name)
                if fn_name in _SYNTHETIC_RNG_CALLS:
                    synth_calls.append(fn_name)

    uses_catalog_helper = any(
        fn in call_names for fn in ("load_catalog", "load_gwtc_events", "load_gwosc_strain")
    )
    if not uses_catalog_helper:
        if not any(tok in str_consts for tok in _CATALOG_ENV_TOKENS):
            reasons.append(
                "Real-Data Guard: code must read catalog data via `open_catalog_loader` (`load_catalog`/`load_gwtc_events`/`load_gwosc_strain`) "
                "or os.environ (`GWTC_CATALOG_PATH`, `OPEN_CATALOGS_MANIFEST`, or `GWOSC_STRAIN_MANIFEST`)."
            )
        if not any(rn in call_names for rn in ("open", "load", "read_text", "read_bytes", "File")):
            reasons.append("Real-Data Guard: code must actually open/parse the catalog file on disk (`open`/`json.load`/`h5py.File` or `load_catalog`).")
    if synth_calls:
        bad = ", ".join(sorted(set(synth_calls)))
        reasons.append(
            f"Real-Data Guard: synthetic random generator call(s) `{bad}` forbidden on empirical catalog targets "
            "(use `rng.permutation` / `rng.choice` only to shuffle real loaded records for controls)."
        )
    return (len(reasons) == 0), reasons


def _resolve_active_ollama_endpoint() -> Optional[Tuple[str, str]]:
    """Return `(base_url, model)` if local Ollama or a live RunPod Ollama Pod is reachable."""
    explicit_url = (os.getenv("LAWRENCE_LAB_OLLAMA_URL") or "").strip().rstrip("/")
    explicit_model = (
        os.getenv("LAWRENCE_LAB_MODEL")
        or os.getenv("LAWRENCE_OLLAMA_MODEL")
        or os.getenv("SCIENCEBOT_VERSION_NAME")
        or "sciencebot-mk6-8b"
    ).strip()
    if explicit_url:
        return explicit_url, explicit_model

    local_url = (os.getenv("LAWRENCE_OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
    try:
        req = urllib.request.Request(f"{local_url}/api/tags", headers={"User-Agent": _HTTP_UA}, method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as r:
            if r.status == 200:
                return local_url, explicit_model
    except Exception:
        pass

    if os.getenv("LAWRENCE_LAB_ALLOW_POD", "1") == "1" and RUNPOD_PROGRESS_FILE.is_file():
        try:
            age_s = time.time() - RUNPOD_PROGRESS_FILE.stat().st_mtime
            data = json.loads(RUNPOD_PROGRESS_FILE.read_text(encoding="utf-8", errors="ignore"))
            pod_id = str(data.get("pod_id") or "").strip()
            health = str(data.get("pod_health") or "").upper()
            if pod_id and "STOPPED" not in health and age_s < 300.0:
                pod_model = str(data.get("model") or explicit_model).strip()
                return f"https://{pod_id}-11434.proxy.runpod.net", pod_model
        except Exception:
            pass
    return None


def _parse_lab_stdout(output: str) -> Tuple[str, Dict[str, Any]]:
    """Extract structured verdict (`CONFIRMED` | `REFUTED` | `INVALID`) and metrics JSON."""
    metrics: Dict[str, Any] = {}
    verdict = ""
    for line in (output or "").splitlines():
        s = line.strip()
        if s.startswith("LAB_JSON:"):
            raw = s[len("LAB_JSON:") :].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    metrics.update(parsed)
            except Exception:
                pass
        elif s.startswith("LAB_VERDICT:"):
            v = s[len("LAB_VERDICT:") :].strip().upper()
            if "CONFIRMED" in v:
                verdict = "CONFIRMED"
            elif "REFUTED" in v or "FALSIFIED" in v:
                verdict = "REFUTED"

    if not verdict:
        upper = (output or "").upper()
        if "LAB_VERDICT: CONFIRMED" in upper:
            verdict = "CONFIRMED"
        elif "LAB_VERDICT: REFUTED" in upper or "LAB_VERDICT: FALSIFIED" in upper:
            verdict = "REFUTED"
    return verdict, metrics


def _has_finite_numeric_metrics(metrics: Mapping[str, Any]) -> bool:
    """Verify `metrics` carries at least one finite real numeric measurement (no NaN/Inf/empty)."""
    found_num = False
    for _, val in metrics.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            if not math.isfinite(float(val)):
                return False
            found_num = True
    return found_num


def call_backup_llm_json(
    prompt: str,
    *,
    max_tokens: int = 2200,
    temperature: float = 0.25,
    user_agent: str = _HTTP_UA,
    allow_pod_fallback: Optional[bool] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Query OpenRouter -> Groq -> optional Pod Ollama with User-Agent & HTTP 429 fast failover."""
    errors: List[str] = []
    or_key = _load_openrouter_key()
    if or_key:
        pref = (os.getenv("LAWRENCE_ADVISOR_MODEL") or "nvidia/nemotron-3.5-super-vl:free").strip()
        or_models: List[str] = []
        for m in (pref, "nvidia/nemotron-3.5-lightning:free", "openrouter/free"):
            if m and m not in or_models:
                or_models.append(m)
        for cand in or_models:
            try:
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=json.dumps({
                        "model": cand,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "reasoning": {"enabled": False},
                    }).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {or_key}",
                        "Content-Type": "application/json",
                        "User-Agent": user_agent,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=35) as r:
                    body = json.loads(r.read().decode("utf-8", errors="ignore"))
                msg = (body.get("choices") or [{}])[0].get("message") or {}
                parsed = _extract_json_object(str(msg.get("content") or "")) or _extract_json_object(str(msg.get("reasoning") or ""))
                if parsed:
                    return parsed, f"openrouter:{body.get('model') or cand}"
                errors.append(f"or_empty:{cand}")
            except urllib.error.HTTPError as he:
                errors.append(f"or_{he.code}")
                if he.code == 429:
                    break  # Daily :free quota exhausted -> immediately fail over to Groq
            except Exception as exc:
                errors.append(f"or_err:{str(exc)[:60]}")

    gq_key = load_env_var("GROQ_API_KEY")
    if gq_key:
        pref_gq = (os.getenv("LAWRENCE_GROQ_MODEL") or "qwen/qwen3.8-27b").strip()
        gq_models: List[str] = []
        for m in (pref_gq, "qwen/qwen3.6-27b"):
            if m and m not in gq_models:
                gq_models.append(m)
        for cand in gq_models:
            for use_json_mode in (True, False):
                payload: Dict[str, Any] = {
                    "model": cand,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max(max_tokens, 2800),
                    "temperature": temperature,
                }
                if use_json_mode:
                    payload["response_format"] = {"type": "json_object"}
                try:
                    req = urllib.request.Request(
                        "https://api.groq.com/openai/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Authorization": f"Bearer {gq_key}",
                            "Content-Type": "application/json",
                            "User-Agent": user_agent,
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=45) as r:
                        body = json.loads(r.read().decode("utf-8", errors="ignore"))
                    msg = (body.get("choices") or [{}])[0].get("message") or {}
                    parsed = _extract_json_object(str(msg.get("content") or "")) or _extract_json_object(str(msg.get("reasoning") or ""))
                    if parsed:
                        return parsed, f"groq:{body.get('model') or cand}"
                    errors.append(f"groq_empty:{cand}")
                    break
                except urllib.error.HTTPError as he:
                    errors.append(f"groq_{he.code}")
                    if use_json_mode and he.code == 400:
                        continue
                    if he.code == 429:
                        break
                    break
                except Exception as exc:
                    errors.append(f"groq_err:{str(exc)[:60]}")
                    break

    pod_allowed = (
        allow_pod_fallback
        if allow_pod_fallback is not None
        else (os.getenv("LAWRENCE_LAB_ALLOW_POD_FALLBACK", "0") == "1")
    )
    if pod_allowed:
        ep = _resolve_active_ollama_endpoint()
        if ep:
            base_url, model_name = ep
            try:
                req = urllib.request.Request(
                    f"{base_url}/api/chat",
                    data=json.dumps({
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "options": {"num_predict": max_tokens, "temperature": temperature},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "User-Agent": user_agent},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=75) as r:
                    body = json.loads(r.read().decode("utf-8", errors="ignore"))
                parsed = _extract_json_object(str(((body.get("message") or {}).get("content")) or ""))
                if parsed:
                    return parsed, f"ollama:{model_name}"
            except Exception as exc:
                errors.append(f"pod_err:{str(exc)[:60]}")

    return None, "err:" + (";".join(errors) or "no_llm_provider")


def execute_lab_sandbox(
    code: str,
    *,
    timeout_s: float = 30.0,
    require_control: bool = False,
    require_real_data: bool = False,
) -> Dict[str, Any]:
    """Run Lawrence's generated invention experiment in an AST-guarded isolated subprocess."""
    t0 = time.perf_counter()
    clean_code = textwrap.dedent(_strip_code_fences(code)).replace("\r\n", "\n").strip()
    if not clean_code:
        return {
            "ok": False,
            "verdict": "ERROR",
            "output": "Empty experiment code.",
            "metrics": {},
            "real_data_used": False,
            "data_source": "",
            "elapsed_ms": 0.0,
            "code": "",
        }

    for bad in _EXTRA_BLOCKED_PATTERNS:
        if bad in clean_code:
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": f"Blocked unsafe pattern '{bad}' in lab script.",
                "metrics": {},
                "real_data_used": False,
                "data_source": "",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "code": clean_code[:12000],
            }

    ast_res = audit_code_ast(
        clean_code,
        is_test=False,
        allow_network=False,
        allow_random_simulation=True,
    )
    if not ast_res.get("ok"):
        return {
            "ok": False,
            "verdict": "ERROR",
            "output": f"AST security check failed: {'; '.join(ast_res.get('reasons') or ['unknown'])}",
            "metrics": {},
            "real_data_used": False,
            "data_source": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "code": clean_code[:12000],
        }

    real_ast_ok, real_reasons = audit_real_data_usage(clean_code)
    if require_real_data and not real_ast_ok:
        return {
            "ok": False,
            "verdict": "ERROR",
            "output": "; ".join(real_reasons),
            "metrics": {},
            "real_data_used": False,
            "data_source": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "code": clean_code[:12000],
        }

    with tempfile.TemporaryDirectory(prefix="lawrence_lab_") as tmp_str:
        tmp_dir = Path(tmp_str)
        script_path = tmp_dir / "lab_experiment.py"
        sbx_preamble = (
            "import sys as _ll_sys\n"
            f"if {repr(str(BASE_DIR))} not in _ll_sys.path:\n"
            f"    _ll_sys.path.insert(0, {repr(str(BASE_DIR))})\n"
        )
        script_path.write_text(sbx_preamble + clean_code, encoding="utf-8")

        env: Dict[str, str] = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "TEMP": tmp_str,
            "TMP": tmp_str,
            "HOME": tmp_str,
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        }
        if GWTC_CATALOG_FILE.is_file():
            env["GWTC_CATALOG_PATH"] = str(GWTC_CATALOG_FILE)
        if GWOSC_STRAIN_MANIFEST.is_file():
            env["GWOSC_STRAIN_MANIFEST"] = str(GWOSC_STRAIN_MANIFEST)
        if OPEN_CATALOGS_MANIFEST.is_file():
            env["OPEN_CATALOGS_MANIFEST"] = str(OPEN_CATALOGS_MANIFEST)

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(script_path)],
                cwd=tmp_str,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": f"Lab sandbox timed out after {timeout_s:.0f}s.",
                "metrics": {},
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "code": clean_code[:12000],
            }

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        combined = "\n".join(part for part in (out, f"STDERR: {err}" if err else "") if part)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if proc.returncode != 0:
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": (combined or f"Process exited with code {proc.returncode}")[:2500],
                "metrics": {},
                "elapsed_ms": elapsed_ms,
                "code": clean_code[:12000],
            }

        verdict, metrics = _parse_lab_stdout(out)
        if verdict not in ("CONFIRMED", "REFUTED"):
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": f"Missing explicit 'LAB_VERDICT: CONFIRMED|REFUTED' in output.\n{combined[:2000]}",
                "metrics": metrics,
                "elapsed_ms": elapsed_ms,
                "code": clean_code[:12000],
            }

        if not _has_finite_numeric_metrics(metrics):
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": f"Missing valid finite numeric measurements in 'LAB_JSON: {{...}}'.\n{combined[:2000]}",
                "metrics": metrics,
                "control_passed": None,
                "elapsed_ms": elapsed_ms,
                "code": clean_code[:12000],
            }

        ctrl_raw = metrics.get("control_passed")
        ctrl_passed: Optional[bool] = ctrl_raw if isinstance(ctrl_raw, bool) else None
        has_ctrl_metric = any(
            isinstance(metrics.get(k), (int, float))
            and not isinstance(metrics.get(k), bool)
            and math.isfinite(float(metrics[k]))
            for k in ("control_metric", "null_metric", "limit_error", "scrambled_metric", "null_err")
        )
        if require_control and (ctrl_passed is None or not has_ctrl_metric):
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": (
                    "Scientific Method gate failed: LAB_JSON must emit boolean `control_passed` "
                    "and a finite numeric control/null measurement (`control_metric` or `null_metric`).\n"
                    f"{combined[:2000]}"
                ),
                "metrics": metrics,
                "control_passed": ctrl_passed,
                "elapsed_ms": elapsed_ms,
                "code": clean_code[:12000],
            }

        data_src = str(metrics.get("data_source") or "").strip()
        cat_rows_raw = metrics.get("catalog_rows")
        has_valid_rows = (
            isinstance(cat_rows_raw, (int, float))
            and not isinstance(cat_rows_raw, bool)
            and math.isfinite(float(cat_rows_raw))
            and float(cat_rows_raw) >= 5.0
        )
        src_marker_ok = bool(data_src) and any(m in data_src.lower() for m in _KNOWN_REAL_DATA_MARKERS)
        if require_real_data and (not src_marker_ok or not has_valid_rows):
            return {
                "ok": False,
                "verdict": "ERROR",
                "output": (
                    "Real-Data Guard failed: LAB_JSON must include non-empty `data_source` "
                    "(matching GWTC/GWOSC/Exoplanets/Pantheon/Gaia/CHIME/NOAA/Chem/Earthquakes) "
                    "and numeric `catalog_rows` >= 5 loaded from disk.\n"
                    f"{combined[:1800]}"
                ),
                "metrics": metrics,
                "control_passed": ctrl_passed,
                "real_data_used": False,
                "data_source": data_src,
                "elapsed_ms": elapsed_ms,
                "code": clean_code[:12000],
            }

        real_data_verified = bool(real_ast_ok and src_marker_ok and has_valid_rows)
        final_out = combined[:2500]
        if ctrl_passed is False and verdict == "CONFIRMED":
            verdict = "REFUTED"
            final_out = (
                "[ScientificMethodGate] Negative/limiting control failed (control_passed=False); "
                "CONFIRMED downgraded to REFUTED.\n" + final_out
            )[:2500]
        elif verdict == "CONFIRMED":
            try:
                from scientific_validity_gate import check_scientific_validity
                gate_err = check_scientific_validity(
                    code=clean_code,
                    out=final_out,
                    data_first=bool(real_data_verified),
                )
            except Exception:
                gate_err = None
            if gate_err:
                verdict = "REFUTED"
                ctrl_passed = False
                final_out = (
                    f"[ScientificValidityGate] {gate_err}; "
                    "CONFIRMED downgraded to REFUTED.\n" + final_out
                )[:2500]

        return {
            "ok": True,
            "verdict": verdict,
            "output": final_out,
            "metrics": metrics,
            "control_passed": ctrl_passed,
            "real_data_used": real_data_verified,
            "data_source": data_src[:120],
            "elapsed_ms": elapsed_ms,
            "code": clean_code[:12000],
        }


class LawrenceInventionLab:
    """Autonomous Hypothesis Synthesis, Numerical/Symbolic Sandbox, and World-Model Promotion."""

    def __init__(self, brain: Any = None, *, db_path: Optional[Path] = None) -> None:
        self.brain = brain
        if db_path is not None:
            self.db_path = Path(db_path)
        elif brain is not None and hasattr(brain, "db_path"):
            self.db_path = Path(brain.db_path)
        else:
            self.db_path = LAWRENCE_DB
        ensure_lab_schema(self.db_path)

    def select_lab_target(self, *, focus_prompt: str = "", domain: str = "", pillar: str = "") -> Dict[str, Any]:
        """Select the highest-value open question, unlinked equation pair, or user prompt to test."""
        clean_focus = (focus_prompt or "").strip()
        if clean_focus:
            return {
                "kind": "user_prompt",
                "tension_id": "",
                "title": clean_focus[:110],
                "domain": (domain or "Cross-Domain Frontier").strip(),
                "pillar": (pillar or "frontier_a").strip(),
                "context": clean_focus,
                "source_eq_ids": [],
                "who_what_why": build_structured_who_what_why(
                    actor="Lawrence",
                    target_organ="lawrence_lab",
                    observer_or_system=f"Physical/mathematical system in {(domain or 'Cross-Domain Frontier').strip()}",
                    beneficiary="User inquiry + Rosetta Universe Knowledge Graph",
                    observable=clean_focus[:160],
                    regime="Target scope specified by user focus",
                    causal_mechanism="Derive testable mechanism and verify vs null/limiting control",
                    decision_reason="Direct user/autonomous exploration prompt",
                ),
            }

        conn = _open_db(self.db_path)
        try:
            # 1. Prefer an open tension (user_idea / frontier_conjecture / empirical_anomaly) not recently lab-tested
            t_row = conn.execute(
                """
                SELECT t.id, t.title, t.domain, t.tension_type, t.question, t.hypothesis, t.metadata_json
                FROM tensions t
                WHERE t.status IN ('OPEN', 'ASSIGNED')
                  AND t.title NOT LIKE '%VERIFIED_SECTION_MEASUREMENTS%'
                  AND t.title NOT LIKE '%SEC%_OUT%'
                  AND t.title NOT LIKE '%HONEST_NULL%'
                  AND NOT EXISTS (
                      SELECT 1 FROM lab_experiments le
                      WHERE le.tension_id = t.id
                        AND le.created_at > datetime('now', '-6 hours')
                  )
                ORDER BY
                    CASE WHEN t.tension_type = 'user_idea' THEN 0
                         WHEN t.tension_type = 'frontier_conjecture' THEN 1
                         ELSE 2 END,
                    t.priority DESC,
                    t.attempts ASC,
                    t.created_at DESC
                LIMIT 1
                """
            ).fetchone()
            if t_row:
                meta: Dict[str, Any] = {}
                try:
                    meta = json.loads(str(t_row["metadata_json"] or "{}"))
                except Exception:
                    meta = {}
                eq_ids = [str(x) for x in (meta.get("equation_id"), meta.get("dst_eq_id")) if x]
                t_dom = str(t_row["domain"] or "Mathematical Physics")
                return {
                    "kind": "tension",
                    "tension_id": str(t_row["id"]),
                    "title": str(t_row["title"]),
                    "domain": t_dom,
                    "pillar": str(meta.get("pillar") or "frontier_a"),
                    "context": (
                        f"Tension [{t_row['tension_type']}]: {t_row['title']}\n"
                        f"Question: {t_row['question']}\n"
                        f"Hypothesis: {t_row['hypothesis']}"
                    ),
                    "source_eq_ids": eq_ids,
                    "who_what_why": build_structured_who_what_why(
                        actor="Lawrence",
                        target_organ="lawrence_lab",
                        observer_or_system=f"Observers & regimes in {t_dom}",
                        beneficiary=f"Closes open tension {t_row['id']} & downstream cluster bots",
                        observable=str(t_row["question"] or t_row["title"])[:160],
                        causal_mechanism=str(t_row["hypothesis"] or t_row["title"])[:160],
                        decision_reason=f"Priority open tension ({t_row['tension_type']})",
                    ),
                }

            # 2. Pick an unlinked cross-frontier equation pair to invent a testable bridge
            pair = conn.execute(
                """
                SELECT a.id AS a_id, a.name AS a_name, a.domain AS a_domain, a.pillar AS a_pillar,
                       a.lhs_expr AS a_lhs, a.rhs_expr AS a_rhs, a.vars_json AS a_vars,
                       b.id AS b_id, b.name AS b_name, b.domain AS b_domain, b.pillar AS b_pillar,
                       b.lhs_expr AS b_lhs, b.rhs_expr AS b_rhs, b.vars_json AS b_vars
                FROM equations a
                JOIN equations b ON a.id < b.id AND a.pillar != b.pillar
                WHERE a.status != 'REFUTED' AND b.status != 'REFUTED'
                  AND NOT EXISTS (
                      SELECT 1 FROM equation_edges e
                      WHERE (e.src_eq_id = a.id AND e.dst_eq_id = b.id)
                         OR (e.src_eq_id = b.id AND e.dst_eq_id = a.id)
                  )
                ORDER BY RANDOM()
                LIMIT 1
                """
            ).fetchone()
            if pair:
                return {
                    "kind": "cross_frontier_bridge",
                    "tension_id": "",
                    "title": f"Bridge {pair['a_name']} <-> {pair['b_name']}"[:120],
                    "domain": str(pair["a_domain"] or "Mathematical Physics"),
                    "pillar": str(pair["a_pillar"] or "frontier_a"),
                    "context": (
                        f"Invent a testable physical/mathematical bridge between two cross-frontier laws:\n"
                        f"A [{pair['a_pillar']} · {pair['a_name']}]: {pair['a_lhs']} = {pair['a_rhs']} (vars={pair['a_vars']})\n"
                        f"B [{pair['b_pillar']} · {pair['b_name']}]: {pair['b_lhs']} = {pair['b_rhs']} (vars={pair['b_vars']})"
                    ),
                    "source_eq_ids": [str(pair["a_id"]), str(pair["b_id"])],
                    "who_what_why": build_structured_who_what_why(
                        actor="Lawrence",
                        target_organ="lawrence_lab",
                        observer_or_system=f"Cross-frontier regimes ({pair['a_pillar']} <-> {pair['b_pillar']})",
                        beneficiary="Unifies isolated Rosetta Knowledge Graph pillars",
                        observable=f"{pair['a_lhs']} = {pair['a_rhs']} <-> {pair['b_lhs']} = {pair['b_rhs']}",
                        causal_mechanism="Discover invariant coupling linking the two pillars",
                        decision_reason="Unlinked equation pair selected for frontier synthesis",
                    ),
                }

            # 3. Fall back to top principle or universal dimensionless discovery
            p_row = conn.execute(
                "SELECT id, title, domain, statement, equation FROM principles ORDER BY novelty_score DESC, updated_at DESC LIMIT 1"
            ).fetchone()
            if p_row:
                return {
                    "kind": "principle_extension",
                    "tension_id": "",
                    "title": f"Extend {p_row['title']}"[:120],
                    "domain": str(p_row["domain"] or "Mathematical Physics"),
                    "pillar": "frontier_a",
                    "context": (
                        f"Extend or stress-test verified principle: {p_row['title']}\n"
                        f"Statement: {p_row['statement']}\n"
                        f"Equation: {p_row['equation']}"
                    ),
                    "source_eq_ids": [],
                    "who_what_why": build_structured_who_what_why(
                        actor="Lawrence",
                        target_organ="lawrence_lab",
                        observer_or_system=f"Physical systems governed by {p_row['domain'] or 'Mathematical Physics'}",
                        beneficiary="Tests generalization limits & prevents overclaiming",
                        observable=str(p_row["equation"] or p_row["title"])[:160],
                        causal_mechanism=str(p_row["statement"] or p_row["title"])[:160],
                        decision_reason="Extend highest-novelty verified principle into boundary regime",
                    ),
                }
        finally:
            conn.close()

        return {
            "kind": "autonomous_frontier",
            "tension_id": "",
            "title": "Horizon Dissipation & Spectral Scaling Law",
            "domain": "Mathematical Physics",
            "pillar": "frontier_a",
            "context": (
                "Invent a falsifiable dimensionless scaling law or entropy-dissipation bound "
                "and test it numerically across parameter regimes against a null model in Python."
            ),
            "source_eq_ids": [],
            "who_what_why": build_structured_who_what_why(
                actor="Lawrence",
                target_organ="lawrence_lab",
                observer_or_system="Open horizon thermodynamics / dissipative spectral system",
                beneficiary="Seeds new first-principles quantitative law in Rosetta",
                observable="Dimensionless entropy-dissipation invariant vs baseline",
                causal_mechanism="Symmetry & fluctuation-dissipation consistency",
                decision_reason="Autonomous exploration fallback when queue is clear",
            ),
        }

    def _ask_lab_llm(self, prompt: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """Query local Ollama (if running) or OpenRouter -> Groq -> optional Pod Ollama."""
        pref_provider = (os.getenv("LAWRENCE_LAB_PROVIDER") or "auto").strip().lower()
        local_url = (os.getenv("LAWRENCE_OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
        local_model = (
            os.getenv("LAWRENCE_LAB_MODEL")
            or os.getenv("LAWRENCE_OLLAMA_MODEL")
            or os.getenv("SCIENCEBOT_VERSION_NAME")
            or "sciencebot-mk6-8b"
        ).strip()

        def _try_local_ollama() -> Tuple[Optional[Dict[str, Any]], str]:
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{local_url}/api/tags", headers={"User-Agent": _HTTP_UA}, method="GET"), timeout=1.2) as r:
                    if r.status != 200:
                        return None, ""
                req = urllib.request.Request(
                    f"{local_url}/api/chat",
                    data=json.dumps({
                        "model": local_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "options": {"num_predict": 1800, "temperature": 0.3},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "User-Agent": _HTTP_UA},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=75) as r:
                    body = json.loads(r.read().decode("utf-8", errors="ignore"))
                parsed = _extract_json_object(str(((body.get("message") or {}).get("content")) or ""))
                if parsed:
                    return parsed, f"ollama:{local_model}"
            except Exception:
                pass
            return None, ""

        if pref_provider == "ollama":
            res, mod = _try_local_ollama()
            if res:
                return res, mod
            return call_backup_llm_json(prompt, max_tokens=2200, temperature=0.3, allow_pod_fallback=True)

        if pref_provider == "auto":
            res, mod = _try_local_ollama()
            if res:
                return res, mod
        return call_backup_llm_json(prompt, max_tokens=2200, temperature=0.3)

    @staticmethod
    def _build_invention_prompt(target: Mapping[str, Any], *, repair_error: str = "", prev_candidate: Optional[Mapping[str, Any]] = None) -> str:
        repair_block = ""
        if repair_error:
            prev_eq = ""
            if prev_candidate:
                prev_eq = f"Previous formula: {prev_candidate.get('lhs', '')} = {prev_candidate.get('rhs', '')}\n"
            repair_block = (
                "\n\n=== REPAIR REQUIRED FROM PREVIOUS ATTEMPT ===\n"
                f"{prev_eq}"
                f"Failure reason:\n{repair_error}\n"
                "Ask WHY it failed across WHO/WHAT/WHY + Scientific Method controls, fix the SI units, SymPy syntax, missing stages, or Python bug so it passes cleanly."
            )

        www_seed = target.get("who_what_why") if isinstance(target.get("who_what_why"), Mapping) else {}
        www_hint = (
            f"Seed Brain Context -> WHO: {www_seed.get('who', '')} | WHAT: {www_seed.get('what', '')} | WHY: {www_seed.get('why', '')}\n\n"
            if www_seed
            else ""
        )

        needs_real_data = target_requires_real_data(target)
        data_guard_block = ""
        if needs_real_data:
            data_guard_block = (
                "\n=== REAL-DATA GUARD & VERIFIED STATS TOOLKIT (STRICTLY ENFORCED) ===\n"
                "You MUST load REAL data from disk — DO NOT use `np.random.normal`, `rng.normal`, `random.gauss`, `np.random.uniform`, or hardcoded mock tables.\n"
                "USE the verified 1-line sandbox libraries `open_catalog_loader` and `sci_stats_kit` (already on `sys.path`!) so you NEVER hit NaN/KeyError/broken-control bugs:\n"
                "- `from open_catalog_loader import load_catalog, load_gwtc_events, load_gwosc_strain`\n"
                "- `from sci_stats_kit import partial_ols_test, power_law_test, spearman_holdout_test, sign_asymmetry_test, group_comparison_test, autocorrelation_adjusted_test, finite_arrays`\n"
                "- Exact catalog names & key columns:\n"
                "  * `load_gwtc_events(['mass_1_source','mass_2_source','chirp_mass_source','chi_eff','final_mass_source','luminosity_distance','redshift','network_matched_filter_snr'])` (data_source='gwtc_catalog.json')\n"
                "  * `load_catalog('exoplanets', ['pl_rade','pl_bmasse','pl_orbper','pl_orbeccen','pl_eqt','pl_insol','st_teff','st_mass','st_rad','st_age','st_met','sy_pnum'])`\n"
                "  * `load_catalog('chime_frb', ['dm_fitb','dm_exc_ne2001','fluence','flux','width_fitb','scat_time','snr_fitb','is_repeater','gb'])`\n"
                "  * `load_catalog('pantheon_sne', ['zhd','zhel','m_b_corr','mu_sh0es','mu_err'])` | `load_catalog('gaia_stars', ['bp_rp','abs_mg','radial_velocity','v_tan_kms','dist_pc','teff_gspphot','mh_gspphot'])`\n"
                "  * `load_catalog('ocean_buoys', ['wind_ms','wave_height_m','wave_steepness','dom_period_s','gust_factor','pressure_hpa','air_temp_c','water_temp_c'])` (use `autocorrelation_adjusted_test`!)\n"
                "  * `load_catalog('pdb_proteins', ['mw_kda','resolution_a','residue_count','atoms_per_residue','protein_chains','ligand_count'])` | `load_catalog('iaea_nuclides', ['z','n','a','n_over_z','binding_per_a_kev','sn_kev','sp_kev','charge_radius_fm'])`\n"
                "  * `load_catalog('fermi_4fgl', ['abs_bii','detection_significance','pivot_energy','log10_energy_flux','pl_index','lp_beta','variability_index','frac_variability'])` | `load_catalog('atnf_pulsars', ['abs_bii','log10_period','dm','radio_sp_idx','log10_b_surf','log10_edot','is_msp'])`\n"
                "  * `load_catalog('fermi_grbs', ['log10_t90','log10_fluence','log10_epeak','band_alpha','is_short_grb'])` | `load_catalog('sdss_galaxies', ['z','abs_mag_r','u_r_color','g_r_color','concentration','log10_vel_disp'])`\n"
                "- Clean 5-line pattern:\n"
                "  `cat = load_catalog('exoplanets', ['pl_orbeccen','st_age','pl_orbper'])`\n"
                "  `res = spearman_holdout_test(cat, 'pl_orbeccen', 'st_age', controls=['pl_orbper'], n_perm=400)`\n"
                "  `passed = res['verdict'] == 'CONFIRMED'; ctrl_ok = res['p_perm_hold'] < 0.01`\n"
                "  `print('LAB_JSON: ' + json.dumps({'samples': res['n_disc']+res['n_hold'], 'data_source': 'exoplanets.json', 'catalog_rows': res['n_disc']+res['n_hold'], 'metric': res['rho_hold'], 'null_metric': 0.0, 'control_metric': res['p_perm_hold'], 'control_passed': bool(ctrl_ok), 'max_rel_error': abs(res['rho_disc']-res['rho_hold'])}))`\n"
                "  `print('LAB_VERDICT: CONFIRMED' if (passed and ctrl_ok) else 'LAB_VERDICT: REFUTED')`\n"
                "- NEVER permute a single 1D array to compare `mean(perm)` vs `mean(orig)` or threshold counts (order-invariant tautology! Use `sign_asymmetry_test` or paired 2-variable `spearman_holdout_test`/`partial_ols_test`), and NEVER write `X - X` self-subtraction checks.\n"
                "- `LAB_JSON` MUST include `'data_source'` (e.g. `'gwtc_catalog.json'` or `'exoplanets.json'`) and `'catalog_rows'` (int >= 5).\n\n"
            )

        return (
            "You are Lawrence running your WHO / WHAT / WHY Brain AND 6-Step Scientific Method inside your Autonomous Invention Lab.\n"
            "First reason through the WHO / WHAT / WHY Brain:\n"
            "- [WHO]: Exact physical actors/fields/observers, cluster executor, and who/what frontier benefits or breaks.\n"
            "- [WHAT]: Exact measurable observables, SI variables, governing equation, boundary regime, and null model.\n"
            "- [WHY]: First-principles causal mechanism (symmetry/conservation/thermodynamics), why the null fails, and confounders.\n\n"
            "Then follow ALL 6 Ordered Scientific Method steps rigorously:\n"
            "1. Observation & Question -> 2. Who/What/Why Framing -> 3. Hypothesis H1 vs Null H0 & Pre-Registered Pass Criterion -> "
            "4. Controlled Python Sandbox Experiment (MUST test BOTH H1 vs H0 AND a negative/scrambled/limiting-case control!) -> "
            "5. Error/Residual Analysis & Honest Verdict -> 6. Conclusion & Sharpest Next Question.\n\n"
            f"Target [{target.get('kind')} | {target.get('pillar')} | {target.get('domain')}]:\n"
            f"{target.get('context')}\n"
            f"{www_hint}"
            f"{data_guard_block}"
            "Strict requirements for `experiment_code`:\n"
            "1. Pure Python + standard `math` / `numpy` / `scipy` / `sympy` / `h5py` only (NO `subprocess`, `socket`, `requests`, `urllib`, `eval`, `exec`, file writes, or silent `except: pass`).\n"
            "2. Run a real parameter sweep or catalog/PDE/symbolic test (>= 10 samples or >= 5 events) comparing H1 against BOTH a naive null baseline (`null_metric`) AND a negative/limiting-case control (`control_metric` and boolean `control_passed`).\n"
            "3. Honest science: compute real errors/residuals and set `verdict = 'CONFIRMED'` ONLY if BOTH the pre-registered test criterion passes AND `control_passed` is True; otherwise print `REFUTED`.\n"
            "4. Must print EXACTLY two parseable summary lines at the end:\n"
            "   print('LAB_JSON: ' + json.dumps({'samples': N, 'data_source': '...', 'catalog_rows': N, 'metric': val, 'null_metric': base, 'control_metric': ctrl_val, 'control_passed': bool(ctrl_ok), 'max_rel_error': err}))\n"
            "   print('LAB_VERDICT: CONFIRMED' if (passed and ctrl_ok) else 'LAB_VERDICT: REFUTED')\n\n"
            "Return STRICT valid JSON only with keys:\n"
            "{\n"
            '  "invention_name": "Short name of new mechanism or law",\n'
            '  "domain": "...",\n'
            '  "pillar": "frontier_a|frontier_b|frontier_c",\n'
            '  "who_what_why": {\n'
            '    "who": "Physical actors, observer frame, and impacted frontier/beneficiary",\n'
            '    "what": "Exact observables, SI equations, parameters, and valid regime",\n'
            '    "why": "First-principles causal mechanism, why null fails, and confounders audited"\n'
            '  },\n'
            '  "scientific_method": {\n'
            '    "observation": "Concrete anomaly or gap observed before hypothesizing",\n'
            '    "question": "Sharp falsifiable scientific question",\n'
            '    "hypothesis": "Test hypothesis H1 mechanism & scaling",\n'
            '    "null_prediction": "What naive/uncoupled H0 predicts",\n'
            '    "pre_registered_criterion": "Exact numeric threshold locked before running (e.g. delta_bic > 6 and rel_err < 1e-3)",\n'
            '    "control_plan": "Scrambled/permutation negative control or limiting-case g->0 check",\n'
            '    "analysis": "How residuals, sensitivity, and errors are evaluated",\n'
            '    "conclusion": "Scientific interpretation & regime breakdown boundary",\n'
            '    "next_question": "Sharpest next experimental or formal question"\n'
            '  },\n'
            '  "hypothesis": "Falsifiable scientific claim",\n'
            '  "lhs": "SymPy LHS symbol (e.g. omega_shift; avoid reserved letters E, I, S, N, Q, O and NEVER put pearsonr/mean/sum calls here; leave \'\' if purely statistical)",\n'
            '  "rhs": "Pure algebraic SymPy RHS (e.g. kappa * c**3 / (G * M), NEVER function calls like pearsonr(...))",\n'
            '  "vars_units": {"sym": "SI unit (m, kg, s, J, K, W, m/s, m^3/(kg*s^2), 1)"},\n'
            '  "null_prediction": "What the naive uncoupled/null baseline predicts",\n'
            '  "experiment_code": "Full self-contained Python script testing H1, null, and control"\n'
            "}"
            f"{repair_block}"
        )

    def run_invention_cycle(
        self,
        *,
        focus_prompt: str = "",
        domain: str = "",
        pillar: str = "",
        max_repairs: int = 2,
        timeout_s: float = 30.0,
        strict_method: bool = True,
        auto_study: bool = True,
        _llm_generator: Optional[Callable[[str], Tuple[Optional[Dict[str, Any]], str]]] = None,
        _study_exam_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        _draft_generator: Optional[Callable[[int, str], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run one full Lawrence Who/What/Why + Scientific Method Lab invention cycle."""
        t_start = time.perf_counter()
        target = self.select_lab_target(focus_prompt=focus_prompt, domain=domain, pillar=pillar)

        last_prop: Optional[Dict[str, Any]] = None
        last_model = ""
        last_sbx: Dict[str, Any] = {
            "ok": False,
            "verdict": "ERROR",
            "output": "",
            "metrics": {},
            "control_passed": None,
            "code": "",
        }
        dims_checked = False
        dim_error = ""
        attempts = 0
        repair_err = ""

        for attempt in range(1, max(1, int(max_repairs)) + 2):
            attempts = attempt
            prompt = self._build_invention_prompt(target, repair_error=repair_err, prev_candidate=last_prop)
            if _llm_generator is not None:
                prop, model_used = _llm_generator(prompt)
            else:
                prop, model_used = self._ask_lab_llm(prompt)

            if not prop or not isinstance(prop, dict):
                if str(model_used or "").startswith("err:"):
                    last_model = str(model_used)
                    repair_err = f"All LLM providers failed ({model_used})."
                    break
                repair_err = "LLM returned invalid or empty JSON."
                continue

            last_prop = prop
            last_model = model_used or last_model

            if strict_method:
                sm_ok, sm_errs = validate_scientific_method_proposal(prop)
                if not sm_ok:
                    repair_err = "; ".join(sm_errs)[:450]
                    continue

            lhs = str(prop.get("lhs") or "").strip()
            rhs = str(prop.get("rhs") or "").strip()
            vars_u = prop.get("vars_units") if isinstance(prop.get("vars_units"), dict) else {}
            code = str(prop.get("experiment_code") or "")
            needs_real = target_requires_real_data(target, prop)

            if lhs and rhs:
                val = validate_equation_candidate(lhs, rhs, vars_u, require_all_units=True)
                dims_checked = bool(val.get("valid") and val.get("dims_checked"))
                if not dims_checked:
                    dim_error = "; ".join(val.get("errors") or ["SI dimensional check failed"])[:220]
                    # For pure symbolic equations retry SI units on early attempts, but NEVER abort
                    # a real-data catalog experiment (or final attempt with executable code) solely
                    # because statistical variable names aren't in the rigid SI lookup dictionary.
                    is_final_attempt = attempt >= max(1, int(max_repairs)) + 1
                    if not (needs_real and code.strip()) and not (is_final_attempt and code.strip()):
                        repair_err = f"Equation dimensional check failed for `{lhs} = {rhs}`: {dim_error}"
                        continue
            else:
                dims_checked = False
                dim_error = ""

            sbx = execute_lab_sandbox(
                code,
                timeout_s=timeout_s,
                require_control=bool(strict_method),
                require_real_data=bool(needs_real),
            )
            # Fast CodeBot 3.0 local Python repair when a sandbox script hits a runtime bug
            if not (sbx.get("ok") and sbx.get("verdict") in ("CONFIRMED", "REFUTED")) and code.strip():
                err_txt = str(sbx.get("output") or "")
                if any(tok in err_txt for tok in ("KeyError", "TypeError", "ValueError", "NameError", "SyntaxError", "IndentationError", "AttributeError", "IndexError")):
                    try:
                        from codebot import CodeBot
                        cb_res = CodeBot().repair_experiment_script(
                            broken_code=code,
                            error_output=err_txt[:1200],
                            mission_context=f"Lawrence Lab experiment: {prop.get('invention_name') or target.get('title')}. Must emit LAB_JSON and LAB_VERDICT.",
                            source="lawrence_lab",
                            run_fn=lambda candidate: (
                                (lambda _r: {"ok": bool(_r.get("ok") and _r.get("verdict") in ("CONFIRMED", "REFUTED")), "output": str(_r.get("output") or ""), "_sbx": _r})(
                                    execute_lab_sandbox(
                                        candidate,
                                        timeout_s=timeout_s,
                                        require_control=bool(strict_method),
                                        require_real_data=bool(needs_real),
                                    )
                                )
                            ),
                            max_repairs=1,
                        )
                        repaired_code = str((cb_res or {}).get("code") or (cb_res or {}).get("experiment_code") or "").strip()
                        if repaired_code and repaired_code != code.strip():
                            sbx_cb = execute_lab_sandbox(
                                repaired_code,
                                timeout_s=timeout_s,
                                require_control=bool(strict_method),
                                require_real_data=bool(needs_real),
                            )
                            if sbx_cb.get("ok") and sbx_cb.get("verdict") in ("CONFIRMED", "REFUTED"):
                                sbx = sbx_cb
                                prop["experiment_code"] = repaired_code
                    except Exception:
                        pass
            last_sbx = sbx
            if sbx.get("ok") and sbx.get("verdict") in ("CONFIRMED", "REFUTED"):
                break
            repair_err = str(sbx.get("output") or "Sandbox execution failed.")[:600]

        verdict = str(last_sbx.get("verdict") or "ERROR")
        if not last_sbx.get("ok"):
            verdict = "ERROR"
            if dim_error and not last_sbx.get("output"):
                last_sbx["output"] = f"Dimensional check failed: {dim_error}"

        inv_name = str((last_prop or {}).get("invention_name") or target.get("title") or "Untitled Lab Invention")[:140]
        eff_domain = str((last_prop or {}).get("domain") or target.get("domain") or "Mathematical Physics")[:80]
        eff_pillar = str((last_prop or {}).get("pillar") or target.get("pillar") or "frontier_a").strip()
        if eff_pillar not in ("frontier_a", "frontier_b", "frontier_c"):
            eff_pillar = "frontier_a"
        sm_in = (last_prop or {}).get("scientific_method") if isinstance((last_prop or {}).get("scientific_method"), Mapping) else {}
        hyp = str((last_prop or {}).get("hypothesis") or sm_in.get("hypothesis") or target.get("context") or inv_name)[:600]
        lhs_expr = str((last_prop or {}).get("lhs") or "").strip()
        rhs_expr = str((last_prop or {}).get("rhs") or "").strip()
        vars_u = (last_prop or {}).get("vars_units") if isinstance((last_prop or {}).get("vars_units"), dict) else {}
        null_pred = str((last_prop or {}).get("null_prediction") or sm_in.get("null_prediction") or "")[:300]
        metrics = last_sbx.get("metrics") if isinstance(last_sbx.get("metrics"), dict) else {}
        ctrl_passed = last_sbx.get("control_passed")
        www_frame = extract_who_what_why(last_prop or {}, fallback_frame=target.get("who_what_why"))
        sm_record = extract_scientific_method(
            last_prop or {},
            fallback_target=target,
            metrics=metrics,
            verdict=verdict,
            control_passed=ctrl_passed,
        )
        duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        record = self._record_lab_result(
            target=target,
            invention_name=inv_name,
            domain=eff_domain,
            pillar=eff_pillar,
            hypothesis=hyp,
            lhs_expr=lhs_expr,
            rhs_expr=rhs_expr,
            vars_units=vars_u,
            dims_checked=dims_checked,
            null_prediction=null_pred,
            who_what_why=www_frame,
            scientific_method=sm_record,
            control_passed=bool(ctrl_passed) if isinstance(ctrl_passed, bool) else False,
            real_data_used=bool(last_sbx.get("real_data_used")),
            data_source=str(last_sbx.get("data_source") or ""),
            experiment_code=str(last_sbx.get("code") or (last_prop or {}).get("experiment_code") or ""),
            sandbox_output=repair_err if (verdict == "ERROR" and str(last_model).startswith("err:")) else str(last_sbx.get("output") or repair_err or ""),
            metrics=metrics,
            verdict=verdict,
            attempts=attempts,
            duration_ms=duration_ms,
            model_used=last_model,
        )
        should_study = bool(
            auto_study
            and record.get("verdict") == "CONFIRMED"
            and (
                _study_exam_fn is not None
                or _draft_generator is not None
                or (_llm_generator is None and not os.getenv("PYTEST_CURRENT_TEST"))
            )
        )
        if should_study:
            try:
                from lawrence_textbook import LawrenceTextbook

                tb_sci = getattr(self.brain, "science_db", None) if self.brain is not None else None
                tb = LawrenceTextbook(db_path=self.db_path, science_db=tb_sci) if tb_sci else LawrenceTextbook(db_path=self.db_path)
                study_item = {
                    "source_kind": "lab_discovery",
                    "source_id": record.get("promoted_eq_id") or record.get("promoted_principle_id") or record["id"],
                    "chapter_id": _stable_id("ch", f"discovery:{record.get('promoted_eq_id') or record['id']}"),
                    "name": inv_name,
                    "domain": eff_domain,
                    "pillar": eff_pillar,
                    "lhs_expr": lhs_expr,
                    "rhs_expr": rhs_expr,
                    "vars_json": json.dumps(dict(vars_u)),
                    "regime": f"Lawrence Lab Sandbox ({last_model or 'lab'})",
                    "status": "DATA_TESTED" if record.get("promoted_eq_id") else "PRINCIPLE",
                    "statement": hyp,
                    "lab_context": {
                        "id": record["id"],
                        "who_text": www_frame.get("who", ""),
                        "what_text": www_frame.get("what", ""),
                        "why_text": www_frame.get("why", ""),
                        "scientific_method_json": json.dumps(sm_record, ensure_ascii=False),
                        "hypothesis": hyp,
                        "metrics_json": json.dumps(dict(metrics)),
                    },
                    "source_refs": [
                        x for x in (record.get("promoted_eq_id"), record.get("promoted_principle_id")) if x
                    ] or [record["id"]],
                }
                record["learning"] = tb.study_and_cover_discovery(
                    study_item,
                    _study_exam_fn=_study_exam_fn,
                    _draft_generator=_draft_generator,
                )
            except Exception as exc:
                record["learning"] = {"ok": False, "published": False, "error": str(exc)[:180]}
        return record

    def _record_lab_result(
        self,
        *,
        target: Mapping[str, Any],
        invention_name: str,
        domain: str,
        pillar: str,
        hypothesis: str,
        lhs_expr: str,
        rhs_expr: str,
        vars_units: Mapping[str, Any],
        dims_checked: bool,
        null_prediction: str,
        who_what_why: Mapping[str, str],
        scientific_method: Mapping[str, Any],
        control_passed: bool,
        real_data_used: bool = False,
        data_source: str = "",
        experiment_code: str,
        sandbox_output: str,
        metrics: Mapping[str, Any],
        verdict: str,
        attempts: int,
        duration_ms: float,
        model_used: str,
    ) -> Dict[str, Any]:
        now = _now_iso()
        exp_id = _stable_id("lab", f"{invention_name}:{lhs_expr}={rhs_expr}:{now}")
        promoted_eq_id = ""
        promoted_principle_id = ""
        tension_id = str(target.get("tension_id") or "")

        conn = _open_db(self.db_path)
        try:
            if verdict == "CONFIRMED":
                if lhs_expr and rhs_expr and dims_checked:
                    eq_id = _stable_id("lab_eq", f"{lhs_expr}={rhs_expr}")
                    bic_delta = float(metrics.get("delta_bic") or metrics.get("bic_delta") or 0.0) if isinstance(metrics.get("delta_bic") or metrics.get("bic_delta"), (int, float)) else 0.0
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO equations(
                            id, name, domain, pillar, lhs_expr, rhs_expr, vars_json,
                            regime, status, bic_delta, source_ref, created_at, updated_at
                        )
                        VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'DATA_TESTED', ?, ?, ?, ?)
                        """,
                        (
                            eq_id,
                            invention_name[:140],
                            domain,
                            pillar,
                            lhs_expr,
                            rhs_expr,
                            json.dumps(dict(vars_units)),
                            f"Lawrence Lab Sandbox ({model_used or 'lab'})",
                            bic_delta,
                            f"lawrence_lab:{exp_id}",
                            now,
                            now,
                        ),
                    )
                    promoted_eq_id = eq_id
                    for src_eq in target.get("source_eq_ids") or []:
                        edge_id = _stable_id("edge", f"{eq_id}:EXTENDS:{src_eq}")
                        conn.execute(
                            "INSERT OR IGNORE INTO equation_edges(id, src_eq_id, dst_eq_id, relation, note, created_at) VALUES(?, ?, ?, 'EXTENDS', ?, ?)",
                            (edge_id, eq_id, str(src_eq), f"Confirmed in Lawrence Lab ({exp_id})", now),
                        )

                pid = _stable_id("lab_prin", f"{invention_name}:{lhs_expr}={rhs_expr}")
                eq_str = f"{lhs_expr} = {rhs_expr}" if lhs_expr and rhs_expr else ""
                stmt = f"{hypothesis} Metrics: {json.dumps(dict(metrics))[:240]}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO principles(
                        id, title, domain, source_bot, statement, equation,
                        evidence_ref, confidence, novelty_score, created_at, updated_at
                    )
                    VALUES(?, ?, ?, 'lawrence_lab', ?, ?, ?, 0.86, 84, ?, ?)
                    """,
                    (pid, invention_name[:140], domain, stmt[:700], eq_str[:240], f"lawrence_lab:{exp_id}", now, now),
                )
                promoted_principle_id = pid

            if tension_id:
                conn.execute(
                    """
                    INSERT INTO test_verdicts(tension_id, organ, verdict, extracted_equation, bic_delta, empirical_score, summary, created_at)
                    VALUES(?, 'lawrence_lab', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tension_id,
                        verdict,
                        f"{lhs_expr} = {rhs_expr}" if lhs_expr and rhs_expr else "",
                        float(metrics.get("delta_bic") or 0.0) if isinstance(metrics.get("delta_bic"), (int, float)) else 0.0,
                        1.0 if verdict == "CONFIRMED" else 0.0,
                        f"{invention_name}: {json.dumps(dict(metrics))[:200]}",
                        now,
                    ),
                )
                if verdict == "CONFIRMED":
                    conn.execute(
                        "UPDATE tensions SET status = 'RESOLVED', resolved_at = ? WHERE id = ?",
                        (now, tension_id),
                    )
                else:
                    conn.execute("UPDATE tensions SET attempts = attempts + 1 WHERE id = ?", (tension_id,))

            conn.execute(
                """
                INSERT INTO lab_experiments(
                    id, tension_id, invention_name, domain, pillar, hypothesis,
                    lhs_expr, rhs_expr, vars_json, dims_checked, null_prediction,
                    who_text, what_text, why_text, scientific_method_json, control_passed,
                    real_data_used, data_source,
                    experiment_code, sandbox_output, metrics_json, verdict,
                    promoted_eq_id, promoted_principle_id, attempts, duration_ms, model_used, created_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    tension_id,
                    invention_name,
                    domain,
                    pillar,
                    hypothesis,
                    lhs_expr,
                    rhs_expr,
                    json.dumps(dict(vars_units)),
                    1 if dims_checked else 0,
                    null_prediction,
                    str(who_what_why.get("who") or ""),
                    str(who_what_why.get("what") or ""),
                    str(who_what_why.get("why") or ""),
                    json.dumps(dict(scientific_method), ensure_ascii=False),
                    1 if control_passed else 0,
                    1 if real_data_used else 0,
                    str(data_source or "")[:120],
                    experiment_code,
                    sandbox_output,
                    json.dumps(dict(metrics)),
                    verdict,
                    promoted_eq_id,
                    promoted_principle_id,
                    attempts,
                    duration_ms,
                    model_used,
                    now,
                ),
            )
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO kv_meta(k, v) VALUES('lab_last_run_at', ?), ('lab_last_title', ?), ('lab_last_verdict', ?)",
                    (now, invention_name[:120], verdict),
                )
            except sqlite3.OperationalError:
                pass
            conn.commit()
        finally:
            conn.close()

        if verdict == "CONFIRMED":
            self._append_lab_sft(
                target=target,
                invention_name=invention_name,
                domain=domain,
                pillar=pillar,
                hypothesis=hypothesis,
                lhs_expr=lhs_expr,
                rhs_expr=rhs_expr,
                vars_units=vars_units,
                null_prediction=null_prediction,
                who_what_why=who_what_why,
                scientific_method=scientific_method,
                experiment_code=experiment_code,
                metrics=metrics,
            )

        return {
            "ok": verdict != "ERROR",
            "id": exp_id,
            "tension_id": tension_id,
            "invention_name": invention_name,
            "domain": domain,
            "pillar": pillar,
            "hypothesis": hypothesis,
            "equation": f"{lhs_expr} = {rhs_expr}" if lhs_expr and rhs_expr else "",
            "dims_checked": dims_checked,
            "null_prediction": null_prediction,
            "who_what_why": dict(who_what_why),
            "scientific_method": dict(scientific_method),
            "control_passed": bool(control_passed),
            "real_data_used": bool(real_data_used),
            "data_source": str(data_source or ""),
            "metrics": dict(metrics),
            "verdict": verdict,
            "promoted_eq_id": promoted_eq_id,
            "promoted_principle_id": promoted_principle_id,
            "attempts": attempts,
            "duration_ms": duration_ms,
            "model_used": model_used,
            "sandbox_output": sandbox_output,
            "experiment_code": experiment_code,
            "created_at": now,
        }

    @staticmethod
    def _append_lab_sft(
        *,
        target: Mapping[str, Any],
        invention_name: str,
        domain: str,
        pillar: str,
        hypothesis: str,
        lhs_expr: str,
        rhs_expr: str,
        vars_units: Mapping[str, Any],
        null_prediction: str,
        who_what_why: Mapping[str, str],
        scientific_method: Mapping[str, Any],
        experiment_code: str,
        metrics: Mapping[str, Any],
    ) -> None:
        try:
            TRAIN_DIR.mkdir(parents=True, exist_ok=True)
            row = {
                "prompt": f"Using your WHO/WHAT/WHY Brain and 6-Step Scientific Method, invent and verify in sandbox a testable mechanism for [{domain}]: {target.get('context') or invention_name}",
                "completion": json.dumps(
                    {
                        "invention_name": invention_name,
                        "domain": domain,
                        "pillar": pillar,
                        "who_what_why": dict(who_what_why),
                        "scientific_method": dict(scientific_method),
                        "hypothesis": hypothesis,
                        "lhs": lhs_expr,
                        "rhs": rhs_expr,
                        "vars_units": dict(vars_units),
                        "null_prediction": null_prediction,
                        "experiment_code": experiment_code,
                    },
                    ensure_ascii=False,
                ),
                "metrics": dict(metrics),
                "source": "lawrence_lab",
                "created_at": _now_iso(),
            }
            with LAB_SFT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            sys.stderr.write(f"[lawrence_lab] failed to append SFT row: {exc}\n")

    def get_lab_summary(self, *, limit: int = 12) -> Dict[str, Any]:
        """Return summary counts and recent sandbox experiments from `lawrence.db`."""
        ensure_lab_schema(self.db_path)
        lim = max(1, min(50, int(limit or 12)))
        conn = _open_db(self.db_path)
        try:
            counts: Dict[str, int] = {"CONFIRMED": 0, "REFUTED": 0, "ERROR": 0}
            for r in conn.execute("SELECT verdict, COUNT(*) AS cnt FROM lab_experiments GROUP BY verdict").fetchall():
                counts[str(r["verdict"])] = int(r["cnt"] or 0)
            total = sum(counts.values())
            promoted = int((conn.execute("SELECT COUNT(*) FROM lab_experiments WHERE promoted_eq_id != ''").fetchone() or [0])[0] or 0)
            control_ok_cnt = int((conn.execute("SELECT COUNT(*) FROM lab_experiments WHERE control_passed = 1").fetchone() or [0])[0] or 0)
            real_data_cnt = int((conn.execute("SELECT COUNT(*) FROM lab_experiments WHERE real_data_used = 1").fetchone() or [0])[0] or 0)
            rows = conn.execute(
                """
                SELECT id, tension_id, invention_name, domain, pillar, hypothesis,
                       lhs_expr, rhs_expr, dims_checked, who_text, what_text, why_text,
                       scientific_method_json, control_passed, real_data_used, data_source,
                       verdict, promoted_eq_id,
                       promoted_principle_id, metrics_json, sandbox_output, experiment_code,
                       attempts, duration_ms, model_used, created_at
                FROM lab_experiments
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
            recent: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    item["metrics"] = json.loads(str(item.pop("metrics_json", "{}") or "{}"))
                except Exception:
                    item["metrics"] = {}
                try:
                    item["scientific_method"] = json.loads(str(item.pop("scientific_method_json", "{}") or "{}"))
                except Exception:
                    item["scientific_method"] = {}
                item["who_what_why"] = {
                    "who": str(item.pop("who_text", "") or ""),
                    "what": str(item.pop("what_text", "") or ""),
                    "why": str(item.pop("why_text", "") or ""),
                }
                item["control_passed"] = bool(item.get("control_passed"))
                item["real_data_used"] = bool(item.get("real_data_used"))
                item["data_source"] = str(item.get("data_source") or "")
                item["dims_checked"] = bool(item.get("dims_checked"))
                item["equation"] = f"{item['lhs_expr']} = {item['rhs_expr']}" if item.get("lhs_expr") and item.get("rhs_expr") else ""
                recent.append(item)
            return {
                "total": total,
                "confirmed": counts.get("CONFIRMED", 0),
                "refuted": counts.get("REFUTED", 0),
                "errors": counts.get("ERROR", 0),
                "control_verified": control_ok_cnt,
                "real_data_verified": real_data_cnt,
                "promoted_equations": promoted,
                "recent": recent,
            }
        finally:
            conn.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Lawrence's autonomous Invention Lab & Sandbox.")
    parser.add_argument("--once", action="store_true", help="Run a single invention + sandbox experiment cycle.")
    parser.add_argument("--loop", action="store_true", help="Continuously run Lab invention cycles.")
    parser.add_argument("--interval", type=float, default=180.0, help="Seconds between autonomous Lab cycles in --loop mode.")
    parser.add_argument("--topic", default="", help="Optional specific invention topic/mechanism to test.")
    parser.add_argument("--domain", default="", help="Optional physics/math domain.")
    args = parser.parse_args(argv)

    from lawrence_brain import get_shared_lawrence_brain

    brain = get_shared_lawrence_brain()
    lab = LawrenceInventionLab(brain=brain)

    def _run_one() -> Dict[str, Any]:
        brain.sync_world_model()
        res = lab.run_invention_cycle(focus_prompt=args.topic, domain=args.domain)
        print(
            f"[LawrenceLab] {res['verdict']} · {res['invention_name']} "
            f"({res.get('equation') or 'numeric'}) · metrics={json.dumps(res.get('metrics') or {})} "
            f"({res['duration_ms']}ms)",
            flush=True,
        )
        learn_res = res.get("learning")
        if not learn_res:
            learn_res = brain.study_and_cover_new_science(max_new=1)
        if isinstance(learn_res, dict) and (learn_res.get("attempted") or learn_res.get("study_id")):
            print(
                f"[LawrenceStudy] studied={learn_res.get('studied_ok') or learn_res.get('studied', 0)} "
                f"published={learn_res.get('published', 0)} lesson={learn_res.get('lesson_id', '')}",
                flush=True,
            )
        return res

    if args.loop and not args.once:
        interval = max(20.0, float(args.interval or 180.0))
        while True:
            try:
                _run_one()
            except KeyboardInterrupt:
                print("[LawrenceLab] Stopped by user.", flush=True)
                break
            except Exception as exc:
                print(f"[LawrenceLab] Cycle error: {exc}", file=sys.stderr, flush=True)
            time.sleep(interval)
        return 0

    _run_one()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
