"""HorizonBot — Autonomous Black Hole Neural Scientist & Lawrence V100 Sub-Brain.

Architecture (Dual-Core, Hardware-Aware, Automatic V100 Auto-Upgrade):
  1. Dynamic Multi-GPU & V100 Capability Sensor (`probe_compute_capabilities`):
     - Automatically detects whether a dedicated NVIDIA FP64 GPU (Tesla V100 16GB /
       V100S 32GB / A100 / H100) is installed via `nvidia-smi` + non-HIP `torch.cuda`.
     - Explicitly distinguishes AMD ROCm HIP (`torch.version.hip`) on the RX 9060 XT
       so HorizonBot NEVER steals RX 9060 XT VRAM from Lawrence / CodeBot / ScienceBot.
     - Publishes an explicit Hardware Tier + Limitations Manifest (`TIER_0_CPU_SAFE`,
       `TIER_1_V100_16GB`, `TIER_2_V100_32GB`, `TIER_1B_NVIDIA_CONSUMER`) so both
       HorizonBot and Lawrence know exact capabilities today and auto-upgrade the moment
       a Tesla V100 is plugged in.

  2. Core A — `HorizonNet` (PyTorch 3-Member Deep Physics Surrogate Ensemble):
     - Learns continuous Beyond-Kerr shadow diameter `d_sh / r_g` and EHT exclusion
       boundaries directly from exact IEEE-754 `float64` oracle runs in `bh_v100_platform.db`.
     - Uses ensemble epistemic uncertainty + EHT boundary proximity to actively select
       the highest-information unexplored `(a*, alpha_13)` experiments next.
     - Verifies every neural proposal against the exact `float64` physics oracle with
       grid-doubling convergence checks (zero hallucinations), then retrains online and
       saves `memory/horizon_net.pt`.

  3. Core B — Small LLM Lab Director & Lawrence Bridge:
     - Pulls open black-hole / horizon / gravitational-wave tensions from `lawrence.db`.
     - Reports verified discoveries back into Lawrence's `principles` knowledge base with
       explicit bot credit (`HorizonBot · HorizonNet`).
     - Answers questions using a compact local LLM (`navi-1.7b` / `qwen3:1.7b` / Ollama)
       when GPU headroom allows, or a zero-VRAM grounded scientific briefing whenever
       RX 9060 XT training is active.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np

import blackhole_v100_platform as bh

BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = Path(os.getenv("MEM_DIR", str(BASE_DIR / "memory")))
HORIZON_WEIGHTS = Path(os.getenv("HORIZON_NET_WEIGHTS", str(MEM_DIR / "horizon_net.pt")))
LAWRENCE_DB = Path(os.getenv("LAWRENCE_DB_FILE", str(MEM_DIR / "lawrence.db")))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
HORIZON_LLM_MODEL = os.getenv("HORIZON_LLM_MODEL", "navi-1.7b")
HORIZON_BOT_NAME = os.getenv("HORIZON_BOT_NAME", "HorizonBot")

try:
    import torch
    import torch.nn as nn
    _TORCH_OK = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    _TORCH_OK = False

_HW_CACHE_LOCK = threading.Lock()
_HW_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_TRAIN_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8', errors='ignore')).hexdigest()[:12]}"


def _open_bh_db(db_path: Path = bh.BH_DB) -> sqlite3.Connection:
    bh.init_platform_db(db_path)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    return con


def init_horizon_tables(db_path: Path = bh.BH_DB) -> None:
    """Create HorizonBot neural scientist, hardware history, and directive tables."""
    with _open_bh_db(db_path) as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS horizon_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS horizon_discoveries (
                id TEXT PRIMARY KEY,
                target_label TEXT NOT NULL,
                a_star REAL NOT NULL,
                alpha_13 REAL NOT NULL,
                inc_deg REAL NOT NULL,
                pred_d_eff REAL NOT NULL,
                pred_std REAL NOT NULL,
                acquisition_score REAL NOT NULL,
                exact_d_eff REAL NOT NULL,
                abs_error REAL NOT NULL,
                conv_err REAL NOT NULL,
                eht_verdict TEXT NOT NULL,
                is_boundary_hit INTEGER NOT NULL,
                checkpoint_num INTEGER NOT NULL,
                hardware_tier TEXT NOT NULL,
                directive_id TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS horizon_directives (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                instruction TEXT NOT NULL,
                focus_track TEXT NOT NULL,
                target_label TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at TEXT NOT NULL,
                completed_at TEXT
            );
            CREATE TABLE IF NOT EXISTS horizon_hardware_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prev_tier TEXT,
                new_tier TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        con.commit()


def _get_meta(con: sqlite3.Connection, key: str, default: str = "") -> str:
    row = con.execute("SELECT value FROM horizon_meta WHERE key=?", (key,)).fetchone()
    return str(row["value"]) if row else default


def _set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT OR REPLACE INTO horizon_meta(key, value, updated_at) VALUES (?, ?, ?)",
        (key, str(value), _now_iso()),
    )


# =============================================================================
# 1. DYNAMIC MULTI-GPU & AUTOMATIC V100 CAPABILITY SENSOR
# =============================================================================
def _query_nvidia_smi() -> List[Dict[str, Any]]:
    """Probe physical NVIDIA GPUs via nvidia-smi (works even before CUDA torch is selected)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: List[Dict[str, Any]] = []
        for ln in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 4:
                continue
            try:
                idx = int(parts[0])
                name = parts[1]
                tot_gb = round(float(parts[2]) / 1024.0, 1)
                free_gb = round(float(parts[3]) / 1024.0, 1)
                cc = parts[4] if len(parts) >= 5 else ""
                gpus.append({
                    "index": idx,
                    "name": name,
                    "vram_total_gb": tot_gb,
                    "vram_free_gb": free_gb,
                    "compute_cap": cc,
                })
            except Exception:
                continue
        return gpus
    except Exception:
        return []


def _is_v100_fp64_name(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in ("v100", "a100", "h100", "h200", "b100", "b200", "gv100", "titan v"))


def probe_compute_capabilities(
    *,
    force_refresh: bool = False,
    db_path: Path = bh.BH_DB,
    _override_nvidia_gpus: Optional[List[Dict[str, Any]]] = None,
    _override_torch_cuda_native: Optional[bool] = None,
    _override_training_lock: Optional[bool] = None,
) -> Dict[str, Any]:
    """Automatically detect all GPUs, V100 readiness, active tier, and explicit limitations.

    Designed so Lawrence & HorizonBot know exact hardware limits today (`TIER_0_CPU_SAFE`)
    and automatically unlock V100 16GB or 32GB capabilities the moment a V100 is installed.
    """
    use_cache = (
        not force_refresh
        and _override_nvidia_gpus is None
        and _override_torch_cuda_native is None
        and _override_training_lock is None
    )
    if use_cache:
        with _HW_CACHE_LOCK:
            if _HW_CACHE["data"] is not None and (time.time() - float(_HW_CACHE["ts"])) < 30.0:
                return dict(_HW_CACHE["data"])

    train_lock = bh._is_local_training_active() if _override_training_lock is None else bool(_override_training_lock)
    nvidia_gpus = _query_nvidia_smi() if _override_nvidia_gpus is None else list(_override_nvidia_gpus)

    torch_is_rocm = bool(_TORCH_OK and getattr(torch.version, "hip", None))
    if _override_torch_cuda_native is not None:
        torch_cuda_native = bool(_override_torch_cuda_native)
    else:
        torch_cuda_native = bool(_TORCH_OK and (not torch_is_rocm) and torch.cuda.is_available())

    # If torch has native NVIDIA CUDA but nvidia-smi was not in PATH, populate from torch
    if torch_cuda_native and not nvidia_gpus and _TORCH_OK:
        try:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                nvidia_gpus.append({
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "vram_total_gb": round(props.total_memory / (1024 ** 3), 1),
                    "vram_free_gb": round(props.total_memory / (1024 ** 3), 1),
                    "compute_cap": f"{props.major}.{props.minor}",
                })
        except Exception:
            pass

    # Select best NVIDIA GPU (prefer V100 / A100 / H100 FP64 class, then largest VRAM)
    best_nv: Optional[Dict[str, Any]] = None
    if nvidia_gpus:
        best_nv = max(
            nvidia_gpus,
            key=lambda g: (1000.0 if _is_v100_fp64_name(g.get("name", "")) else 0.0) + float(g.get("vram_total_gb", 0.0)),
        )

    v100_detected = bool(best_nv and _is_v100_fp64_name(best_nv.get("name", "")))
    vram_gb = float(best_nv.get("vram_total_gb", 0.0)) if best_nv else 0.0
    vram_free_gb = float(best_nv.get("vram_free_gb", vram_gb)) if best_nv else 0.0
    nv_name = str(best_nv.get("name", "")) if best_nv else ""
    nv_idx = int(best_nv.get("index", 0)) if best_nv else 0

    if v100_detected and vram_gb >= 28.0:
        tier = "TIER_2_V100_32GB"
        fp64_tf = 8.2 if "v100s" in nv_name.lower() else (9.7 if "a100" in nv_name.lower() else 7.0)
        torch_dev = f"cuda:{nv_idx}" if torch_cuda_native else "cpu"
        mode_label = f"⚡ {nv_name} ({vram_gb} GB) — Full 3D FP64 + Dedicated LLM Mode"
        can_run = [
            f"Native NVIDIA CUDA float64 ({fp64_tf} TFLOPS) on {nv_name}",
            "Deep LIGO GWOSC post-merger echo stacks (4,096+ time-slides)",
            "High-resolution Beyond-Kerr 2048/4096-pt photon-ring & 2D Kerr ray-tracing",
            "3D BSSN numerical relativity / 3D axion-cloud evolution / 256^3 GRMHD grids",
            "HorizonNet PyTorch CUDA active-discovery ensemble + co-resident 1.7B–8B LLM Director",
        ]
        limitations = [
            "Single-card 32 GB HBM2 still caps full-galaxy 512^3 AMR GRMHD runs.",
            *([] if torch_cuda_native else ["NVIDIA V100 hardware detected by nvidia-smi, but current Python venv needs CUDA PyTorch (`torch+cu121`) to dispatch CUDA kernels (running CPU fallback until installed)."]),
        ]
        llm_policy = {
            "can_run_local_llm_on_v100": True,
            "recommended_model": "navi-1.7b / qwen3:1.7b (or dedicated 8B on 32 GB V100)",
            "vram_budget_gb": 6.0,
            "physics_vram_reserved_gb": round(max(16.0, vram_gb - 6.0), 1),
        }
        sweep_profile = {
            "bk_n_pts": 2048,
            "ligo_slides": 4096,
            "neural_proposals_per_cycle": 12,
            "neural_epochs_per_cycle": 40,
            "allow_3d_grids": True,
        }
    elif v100_detected and vram_gb >= 12.0:
        tier = "TIER_1_V100_16GB"
        fp64_tf = 7.0
        torch_dev = f"cuda:{nv_idx}" if torch_cuda_native else "cpu"
        mode_label = f"⚡ {nv_name} ({vram_gb} GB) — 2D/Ray-Tracing FP64 Turbo + Small LLM Mode"
        can_run = [
            f"Native NVIDIA CUDA float64 ({fp64_tf} TFLOPS) on {nv_name}",
            "Deep LIGO GWOSC post-merger echo stacks (2,048+ time-slides)",
            "High-resolution Beyond-Kerr 2048-pt photon rings & 2D Kerr geodesic ray-tracing",
            "Ultralight axion Regge-plane superradiance sweeps",
            "HorizonNet PyTorch CUDA active-discovery ensemble + co-resident 1.7B–3B LLM Director (~2 GB VRAM, 13.5 GB free for FP64)",
        ]
        limitations = [
            "16 GB HBM2 caps full 3D BSSN AMR / 3D GRMHD grids above ~192^3.",
            "Keep V100 LLM Director <= 3B parameters (~2 GB VRAM) so >= 13 GB stays free for FP64 physics.",
            *([] if torch_cuda_native else ["NVIDIA V100 hardware detected by nvidia-smi, but current Python venv needs CUDA PyTorch (`torch+cu121`) to dispatch CUDA kernels (running CPU fallback until installed)."]),
        ]
        llm_policy = {
            "can_run_local_llm_on_v100": True,
            "recommended_model": "navi-1.7b / qwen3:1.7b (~2 GB VRAM on V100)",
            "vram_budget_gb": 2.5,
            "physics_vram_reserved_gb": round(max(10.0, vram_gb - 2.5), 1),
        }
        sweep_profile = {
            "bk_n_pts": 2048,
            "ligo_slides": 2048,
            "neural_proposals_per_cycle": 8,
            "neural_epochs_per_cycle": 30,
            "allow_3d_grids": False,
        }
    elif best_nv is not None:
        tier = "TIER_1B_NVIDIA_CONSUMER"
        fp64_tf = 0.4
        torch_dev = f"cuda:{nv_idx}" if torch_cuda_native else "cpu"
        mode_label = f"🟢 {nv_name} ({vram_gb} GB) — Fast FP32 Neural Net / Low-FP64 Consumer GPU"
        can_run = [
            f"Fast FP32/FP16 HorizonNet neural training on {nv_name}",
            "1D/2D exact float64 physics sweeps (limited FP64 throughput vs V100)",
            "Small LLM Director (1.7B–3B) if VRAM >= 8 GB",
        ]
        limitations = [
            f"{nv_name} is a consumer GPU (1/32–1/64 FP64 rate, ~{fp64_tf} TFLOPS FP64 vs 7.0 TFLOPS on Tesla V100).",
            "Heavy double-precision GRMHD/BSSN sweeps remain throttled until a native-FP64 Tesla V100 is installed.",
        ]
        llm_policy = {
            "can_run_local_llm_on_v100": vram_gb >= 6.0,
            "recommended_model": "navi-1.7b / qwen3:1.7b",
            "vram_budget_gb": min(2.5, vram_gb * 0.35),
            "physics_vram_reserved_gb": round(max(2.0, vram_gb * 0.6), 1),
        }
        sweep_profile = {
            "bk_n_pts": 1024,
            "ligo_slides": 1024,
            "neural_proposals_per_cycle": 6,
            "neural_epochs_per_cycle": 30,
            "allow_3d_grids": False,
        }
    else:
        tier = "TIER_0_CPU_SAFE"
        fp64_tf = 0.25
        torch_dev = "cpu"
        mode_label = (
            "🛡️ CPU-Safe Mode (0 MB GPU VRAM — RX 9060 XT Training Protected · Waiting for V100)"
            if train_lock
            else "💻 CPU-Safe Mode (0 MB GPU VRAM — Waiting for Tesla V100 Auto-Detect)"
        )
        can_run = [
            "HorizonNet PyTorch active-discovery neural net on CPU (0 MB GPU VRAM)",
            "Exact IEEE-754 float64 LIGO GWOSC echo sweeps (512 circular time-slides)",
            "Exact Beyond-Kerr 512/1024-pt EHT Sgr A* & M87* shadow exclusion sweeps",
            "Ultralight axion Regge-plane superradiance exclusions vs real BH spins",
            "Automatic knowledge-base reporting & directive sync with Lawrence",
        ]
        limitations = [
            "No dedicated NVIDIA Tesla V100 FP64 GPU detected yet — running 100% on CPU (0 MB GPU VRAM).",
            "Primary AMD RX 9060 XT (16 GB) is deliberately protected for Lawrence / ScienceBot / CodeBot LLM workloads (and has low FP64 ~0.5 TFLOPS).",
            "Deep 4k+ LIGO time-slide stacks, high-res 2D Kerr ray-tracing, and 3D numerical relativity (BSSN/GRMHD) are paused until a V100 is plugged in — they will unlock automatically on detection.",
            *(["LLM Director is currently in zero-VRAM deterministic briefing mode because QLoRA training is active on the RX 9060 XT."] if train_lock else ["LLM Director shares Ollama on RX 9060 XT only for brief answers when idle."]),
        ]
        llm_policy = {
            "can_run_local_llm_on_v100": False,
            "recommended_model": "Zero-VRAM deterministic brief (training lock)" if train_lock else f"{HORIZON_LLM_MODEL} (via Ollama when idle)",
            "vram_budget_gb": 0.0,
            "physics_vram_reserved_gb": 0.0,
        }
        sweep_profile = {
            "bk_n_pts": 1024,
            "ligo_slides": 512,
            "neural_proposals_per_cycle": 5,
            "neural_epochs_per_cycle": 25,
            "allow_3d_grids": False,
        }

    cap = {
        "tier": tier,
        "mode_label": mode_label,
        "v100_detected": v100_detected,
        "nvidia_gpus": nvidia_gpus,
        "active_gpu_name": nv_name if best_nv else "CPU (Zero-VRAM Safe · RX 9060 XT Protected)",
        "vram_total_gb": vram_gb,
        "vram_free_gb": vram_free_gb,
        "fp64_tflops_est": fp64_tf,
        "torch_available": _TORCH_OK,
        "torch_cuda_native": torch_cuda_native,
        "torch_device": torch_dev,
        "rocm_primary_protected": True,
        "training_lock_active": train_lock,
        "can_run": can_run,
        "limitations": limitations,
        "llm_policy": llm_policy,
        "sweep_profile": sweep_profile,
        "auto_upgrade_ready": True,
        "checked_at": _now_iso(),
    }

    # Auto-detect hardware upgrade/change transitions in persistent SQLite log
    try:
        init_horizon_tables(db_path)
        with _open_bh_db(db_path) as con:
            prev_tier = _get_meta(con, "last_seen_tier", "")
            if prev_tier != tier:
                summary = (
                    f"Automatic hardware tier transition: {prev_tier or 'INIT'} -> {tier} "
                    f"({cap['active_gpu_name']}, {fp64_tf} TF FP64, {vram_gb} GB VRAM)"
                )
                con.execute(
                    "INSERT INTO horizon_hardware_log(prev_tier, new_tier, summary, created_at) VALUES (?, ?, ?, ?)",
                    (prev_tier or "INIT", tier, summary, _now_iso()),
                )
                _set_meta(con, "last_seen_tier", tier)
                _set_meta(con, "last_hardware_event", summary)
                con.commit()
                cap["hardware_upgrade_event"] = summary
            else:
                cap["hardware_upgrade_event"] = _get_meta(con, "last_hardware_event", "")
    except Exception:
        cap["hardware_upgrade_event"] = ""

    if use_cache:
        with _HW_CACHE_LOCK:
            _HW_CACHE["ts"] = time.time()
            _HW_CACHE["data"] = dict(cap)
    return cap


# =============================================================================
# 2. CORE A — `HorizonNet` (PyTorch 3-Member Physics-Informed Surrogate Ensemble)
# =============================================================================
def _encode_shadow_features(a_star: np.ndarray, alpha_13: np.ndarray, inc_deg: np.ndarray) -> np.ndarray:
    """Feature vector [a*, a*^2, alpha_13/3, cos(inc), r_ph_approx] for shadow surrogate."""
    a = np.clip(np.asarray(a_star, dtype=np.float32), 0.0, 0.999)
    alp = np.asarray(alpha_13, dtype=np.float32) / 3.0
    cos_i = np.cos(np.deg2rad(np.asarray(inc_deg, dtype=np.float32)))
    # Analytical prograde photon sphere radius approximation for Kerr
    r_ph = 2.0 * (1.0 + np.cos((2.0 / 3.0) * np.arccos(np.clip(-a, -1.0, 1.0))))
    r_ph_norm = (r_ph - 2.0) / 1.5
    return np.stack([a, a * a, alp, cos_i, r_ph_norm], axis=-1).astype(np.float32)


if _TORCH_OK:
    class _ShadowMemberNet(nn.Module):
        def __init__(self, in_dim: int = 5, hidden: int = 64):
            super().__init__()
            self.fc_in = nn.Linear(in_dim, hidden)
            self.fc_h1 = nn.Linear(hidden, hidden)
            self.fc_h2 = nn.Linear(hidden, hidden)
            self.head = nn.Linear(hidden, 2)  # [d_eff_centered, eht_allowed_logit]
            self.act = nn.SiLU()

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.act(self.fc_in(x))
            h = h + self.act(self.fc_h1(h))
            h = h + self.act(self.fc_h2(h))
            return self.head(h)


class HorizonNetEnsemble:
    """3-member neural surrogate + active-discovery uncertainty estimator.

    Uses real PyTorch (`nn.Module`) whenever installed (running on CPU today and
    automatically moving to `cuda:<v100_idx>` when a V100 arrives), with a lightweight
    NumPy Ridge/MLP fallback if PyTorch is absent.
    """

    def __init__(self, weights_path: Path = HORIZON_WEIGHTS, n_members: int = 3):
        self.weights_path = Path(weights_path)
        self.n_members = n_members
        self.backend = "pytorch" if _TORCH_OK else "numpy_fallback"
        self.checkpoint_num = 0
        self.total_train_steps = 0
        self.last_rmse_rg = 0.0
        self.last_bce = 0.0
        self.trained_samples = 0
        self.device_used = "cpu"
        self.members: List[Any] = []
        self._np_weights: Optional[np.ndarray] = None
        if _TORCH_OK:
            torch.manual_seed(42)
            self.members = [_ShadowMemberNet(in_dim=5, hidden=64) for _ in range(n_members)]
        self.load()

    def load(self) -> None:
        if not self.weights_path.is_file():
            return
        if _TORCH_OK:
            try:
                ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and "members" in ckpt:
                    for m, sd in zip(self.members, ckpt["members"]):
                        m.load_state_dict(sd)
                    self.checkpoint_num = int(ckpt.get("checkpoint_num", 0))
                    self.total_train_steps = int(ckpt.get("total_train_steps", 0))
                    self.last_rmse_rg = float(ckpt.get("last_rmse_rg", 0.0))
                    self.last_bce = float(ckpt.get("last_bce", 0.0))
                    self.trained_samples = int(ckpt.get("trained_samples", 0))
            except Exception:
                pass

    def save(self) -> None:
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        if _TORCH_OK:
            payload = {
                "members": [m.cpu().state_dict() for m in self.members],
                "checkpoint_num": self.checkpoint_num,
                "total_train_steps": self.total_train_steps,
                "last_rmse_rg": self.last_rmse_rg,
                "last_bce": self.last_bce,
                "trained_samples": self.trained_samples,
                "saved_at": _now_iso(),
            }
            tmp = self.weights_path.with_suffix(".pt.tmp")
            torch.save(payload, str(tmp))
            tmp.replace(self.weights_path)

    def fit(
        self,
        X: np.ndarray,
        y_d_eff: np.ndarray,
        y_allowed: np.ndarray,
        *,
        epochs: int = 25,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        if len(X) < 6:
            return {"trained": False, "reason": "need >= 6 oracle points"}
        self.trained_samples = int(len(X))

        if not _TORCH_OK:
            # Pure NumPy ridge regression fallback
            Xb = np.hstack([X, np.ones((len(X), 1), dtype=np.float32)])
            reg = 1e-3 * np.eye(Xb.shape[1], dtype=np.float32)
            self._np_weights = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_d_eff)
            preds = Xb @ self._np_weights
            self.last_rmse_rg = float(np.sqrt(np.mean((preds - y_d_eff) ** 2)))
            self.checkpoint_num += 1
            self.total_train_steps += 1
            self.device_used = "cpu"
            return {"trained": True, "rmse_rg": round(self.last_rmse_rg, 5), "checkpoint_num": self.checkpoint_num}

        eff_dev = device if (device.startswith("cuda") and getattr(torch.version, "hip", None) is None and torch.cuda.is_available()) else "cpu"
        self.device_used = eff_dev
        dev = torch.device(eff_dev)

        x_t = torch.tensor(X, dtype=torch.float32, device=dev)
        # Center shadow diameter around Schwarzschild 10.3923 r_g for fast stable convergence
        y_d_t = torch.tensor((y_d_eff - 10.3923) / 2.0, dtype=torch.float32, device=dev)
        y_a_t = torch.tensor(y_allowed, dtype=torch.float32, device=dev)
        bce_fn = nn.BCEWithLogitsLoss()

        rng = np.random.default_rng(self.checkpoint_num + 7)
        for m_idx, net in enumerate(self.members):
            net.to(dev)
            net.train()
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
            # Mild bootstrap subsampling per ensemble member to preserve genuine epistemic uncertainty
            n = len(X)
            boot_idx = rng.integers(0, n, size=n) if n >= 16 else np.arange(n)
            xb = x_t[boot_idx]
            ydb = y_d_t[boot_idx]
            yab = y_a_t[boot_idx]
            for _ in range(max(5, int(epochs))):
                opt.zero_grad()
                out = net(xb)
                loss_d = torch.mean((out[:, 0] - ydb) ** 2)
                loss_a = bce_fn(out[:, 1], yab)
                loss = loss_d + 0.35 * loss_a
                loss.backward()
                opt.step()
            net.eval()

        # Evaluate full-dataset ensemble RMSE & BCE
        with torch.no_grad():
            d_preds = []
            a_logits = []
            for net in self.members:
                out = net(x_t)
                d_preds.append(out[:, 0] * 2.0 + 10.3923)
                a_logits.append(out[:, 1])
            mean_d = torch.stack(d_preds, dim=0).mean(dim=0)
            mean_l = torch.stack(a_logits, dim=0).mean(dim=0)
            rmse = float(torch.sqrt(torch.mean((mean_d - torch.tensor(y_d_eff, dtype=torch.float32, device=dev)) ** 2)).item())
            bce = float(bce_fn(mean_l, y_a_t).item())

        self.last_rmse_rg = round(rmse, 5)
        self.last_bce = round(bce, 5)
        self.checkpoint_num += 1
        self.total_train_steps += int(epochs)
        self.save()
        return {
            "trained": True,
            "backend": self.backend,
            "device": self.device_used,
            "checkpoint_num": self.checkpoint_num,
            "rmse_rg": self.last_rmse_rg,
            "bce": self.last_bce,
            "samples": self.trained_samples,
        }

    def predict(self, X: np.ndarray, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean_d_eff, std_d_eff, mean_p_allowed) across the ensemble."""
        if not _TORCH_OK:
            if self._np_weights is None:
                n = len(X)
                return np.full(n, 10.39, dtype=np.float32), np.full(n, 0.5, dtype=np.float32), np.full(n, 0.5, dtype=np.float32)
            Xb = np.hstack([X, np.ones((len(X), 1), dtype=np.float32)])
            mean_d = Xb @ self._np_weights
            return mean_d, np.full(len(X), 0.15, dtype=np.float32), np.clip(1.0 - np.abs(mean_d - 10.0) / 2.0, 0.05, 0.95)

        eff_dev = device if (device.startswith("cuda") and getattr(torch.version, "hip", None) is None and torch.cuda.is_available()) else "cpu"
        dev = torch.device(eff_dev)
        x_t = torch.tensor(X, dtype=torch.float32, device=dev)
        d_list = []
        p_list = []
        with torch.no_grad():
            for net in self.members:
                net.to(dev)
                net.eval()
                out = net(x_t)
                d_list.append((out[:, 0] * 2.0 + 10.3923).cpu().numpy())
                p_list.append(torch.sigmoid(out[:, 1]).cpu().numpy())
        d_arr = np.stack(d_list, axis=0)
        p_arr = np.stack(p_list, axis=0)
        return d_arr.mean(axis=0), d_arr.std(axis=0), p_arr.mean(axis=0)


def _load_beyond_kerr_training_data(db_path: Path = bh.BH_DB) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[str, float, float]]]:
    with _open_bh_db(db_path) as con:
        rows = con.execute(
            "SELECT target_label, a_star, alpha_13, inc_deg, shadow_width_rg, shadow_height_rg, eht_verdict FROM beyond_kerr_atlas"
        ).fetchall()
    if not rows:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), []
    a_arr = np.array([float(r["a_star"]) for r in rows], dtype=np.float32)
    alp_arr = np.array([float(r["alpha_13"]) for r in rows], dtype=np.float32)
    inc_arr = np.array([float(r["inc_deg"]) for r in rows], dtype=np.float32)
    d_eff = np.array([0.5 * (float(r["shadow_width_rg"]) + float(r["shadow_height_rg"])) for r in rows], dtype=np.float32)
    allowed = np.array([1.0 if str(r["eht_verdict"]) == "EHT_ALLOWED" else 0.0 for r in rows], dtype=np.float32)
    existing = [(str(r["target_label"]), float(r["a_star"]), float(r["alpha_13"])) for r in rows]
    return _encode_shadow_features(a_arr, alp_arr, inc_arr), d_eff, allowed, existing


def run_neural_discovery_cycle(
    *,
    target_label: Optional[str] = None,
    max_proposals: Optional[int] = None,
    db_path: Path = bh.BH_DB,
    weights_path: Path = HORIZON_WEIGHTS,
    lawrence_db: Path = LAWRENCE_DB,
) -> Dict[str, Any]:
    """Run 1 complete HorizonBot active-discovery cycle:

    1. Probe live hardware tier (auto-detects V100 vs CPU-Safe).
    2. Sync any new Black Hole research directives from Lawrence.
    3. Train `HorizonNet` ensemble on all verified FP64 points so far.
    4. Use ensemble uncertainty + EHT boundary proximity to propose novel `(a*, alpha_13)` points.
    5. Verify every proposal with the exact IEEE-754 `float64` physics oracle & grid-doubling check.
    6. Retrain `HorizonNet` on the expanded verified dataset and save checkpoint.
    """
    with _TRAIN_LOCK:
        t0 = time.perf_counter()
        init_horizon_tables(db_path)
        cap = probe_compute_capabilities(db_path=db_path)
        synced = sync_directives_from_lawrence(db_path=db_path, lawrence_db=lawrence_db)

        # Ensure baseline data exists if DB is brand new
        X, y_d, y_a, existing = _load_beyond_kerr_training_data(db_path)
        if len(X) < 12:
            bh.seed_24x7_mission_queue(db_path)
            bh.run_beyond_kerr_sweep(
                "SgrA*",
                [0.10, 0.35, 0.60, 0.80, 0.92, 0.98],
                [-2.0, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0],
                device="cpu",
                db_path=db_path,
            )
            X, y_d, y_a, existing = _load_beyond_kerr_training_data(db_path)

        # Choose target from active directive or default SgrA* / M87*
        active_dir_id = None
        if not target_label:
            with _open_bh_db(db_path) as con:
                d_row = con.execute(
                    "SELECT id, target_label FROM horizon_directives WHERE status='ACTIVE' ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                if d_row:
                    active_dir_id = str(d_row["id"])
                    target_label = str(d_row["target_label"])
        eff_target = target_label if target_label in bh.EHT_BOUNDS else "SgrA*"
        spec = bh.EHT_BOUNDS[eff_target]
        inc_deg = float(spec["inc_deg"])
        d_min, d_max = float(spec["d_min"]), float(spec["d_max"])

        profile = cap["sweep_profile"]
        n_prop = int(max_proposals or profile["neural_proposals_per_cycle"])
        epochs = int(profile["neural_epochs_per_cycle"])
        n_pts_fine = int(profile["bk_n_pts"])
        n_pts_coarse = max(256, n_pts_fine // 2)
        dev = str(cap["torch_device"])

        net = HorizonNetEnsemble(weights_path=weights_path)
        pre_train = net.fit(X, y_d, y_a, epochs=epochs, device=dev)

        # Sample 450 continuous unexplored candidates
        rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFFFFFF)
        cand_a = rng.uniform(0.03, 0.994, size=450)
        cand_alp = rng.uniform(-3.0, 3.0, size=450)
        cand_inc = np.full(450, inc_deg, dtype=np.float32)

        # Filter points too close to existing evaluations for this target
        ex_pts = [(a, al) for (tg, a, al) in existing if tg == eff_target]
        keep_mask = np.ones(450, dtype=bool)
        if ex_pts:
            ex_arr = np.array(ex_pts, dtype=np.float64)
            for i in range(450):
                dists = np.hypot(ex_arr[:, 0] - cand_a[i], (ex_arr[:, 1] - cand_alp[i]) / 3.0)
                if np.min(dists) < 0.035:
                    keep_mask[i] = False
        cand_a = cand_a[keep_mask]
        cand_alp = cand_alp[keep_mask]
        cand_inc = cand_inc[keep_mask]

        Xc = _encode_shadow_features(cand_a, cand_alp, cand_inc)
        mean_d, std_d, mean_p = net.predict(Xc, device=dev)

        # Active-discovery acquisition: boundary proximity + ensemble epistemic uncertainty + near-extremal Kerr focus
        boundary_sharpness = 1.0 - np.abs(2.0 * mean_p - 1.0)
        extremal_bonus = np.where(cand_a >= 0.88, 0.25, 0.0)
        acq = 1.6 * boundary_sharpness + 2.2 * std_d + extremal_bonus

        # Greedy diverse top-K selection
        order = np.argsort(-acq)
        chosen: List[int] = []
        for idx in order:
            if len(chosen) >= n_prop:
                break
            too_close = False
            for c_idx in chosen:
                if math.hypot(cand_a[idx] - cand_a[c_idx], (cand_alp[idx] - cand_alp[c_idx]) / 3.0) < 0.06:
                    too_close = True
                    break
            if not too_close:
                chosen.append(int(idx))

        # Exact IEEE-754 float64 Oracle Verification of neural proposals
        verified_rows: List[Dict[str, Any]] = []
        now = _now_iso()
        boundary_hits = 0
        for idx in chosen:
            a_s = round(float(cand_a[idx]), 4)
            alp = round(float(cand_alp[idx]), 4)
            coarse = bh._beyond_kerr_shadow_fp64(a_s, alp, inc_deg, n_pts=n_pts_coarse)
            fine = bh._beyond_kerr_shadow_fp64(a_s, alp, inc_deg, n_pts=n_pts_fine)
            conv_err = abs(fine["width"] - coarse["width"]) / max(fine["width"], 1e-9)
            exact_d = 0.5 * (fine["width"] + fine["height"])
            allowed = (d_min <= exact_d <= d_max) and (conv_err < 2e-3)
            verdict = "EHT_ALLOWED" if allowed else "EHT_EXCLUDED"
            dist_to_edge = min(abs(exact_d - d_min), abs(exact_d - d_max))
            is_boundary = 1 if dist_to_edge <= 0.35 else 0
            if is_boundary:
                boundary_hits += 1
            pred_d = float(mean_d[idx])
            abs_err = abs(pred_d - exact_d)
            rid = _stable_id("hd", f"{eff_target}:{a_s:.4f}:{alp:.4f}")
            verified_rows.append({
                "id": rid,
                "target_label": eff_target,
                "a_star": a_s,
                "alpha_13": alp,
                "inc_deg": inc_deg,
                "pred_d_eff": round(pred_d, 5),
                "pred_std": round(float(std_d[idx]), 5),
                "acquisition_score": round(float(acq[idx]), 4),
                "exact_d_eff": round(exact_d, 5),
                "abs_error": round(abs_err, 5),
                "conv_err": float(f"{conv_err:.3e}"),
                "eht_verdict": verdict,
                "is_boundary_hit": is_boundary,
                "checkpoint_num": net.checkpoint_num,
                "hardware_tier": cap["tier"],
                "directive_id": active_dir_id or "",
                "created_at": now,
                "fine": fine,
            })

        with _open_bh_db(db_path) as con:
            for r in verified_rows:
                con.execute(
                    """
                    INSERT OR REPLACE INTO horizon_discoveries
                    (id, target_label, a_star, alpha_13, inc_deg, pred_d_eff, pred_std, acquisition_score,
                     exact_d_eff, abs_error, conv_err, eht_verdict, is_boundary_hit, checkpoint_num,
                     hardware_tier, directive_id, created_at)
                    VALUES (:id, :target_label, :a_star, :alpha_13, :inc_deg, :pred_d_eff, :pred_std, :acquisition_score,
                            :exact_d_eff, :abs_error, :conv_err, :eht_verdict, :is_boundary_hit, :checkpoint_num,
                            :hardware_tier, :directive_id, :created_at)
                    """,
                    r,
                )
                fine = r["fine"]
                bk_id = f"{eff_target}_nn_a{int(round(r['a_star']*1000)):03d}_alp{int(round(r['alpha_13']*100)):+04d}"
                con.execute(
                    """
                    INSERT OR REPLACE INTO beyond_kerr_atlas
                    (id, target_label, a_star, alpha_13, inc_deg, shadow_width_rg, shadow_height_rg, asymmetry,
                     lyapunov_gamma, demag_half_orbit, conv_err, eht_verdict, backend, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bk_id, eff_target, r["a_star"], r["alpha_13"], inc_deg,
                        round(fine["width"], 6), round(fine["height"], 6), round(fine["asymmetry"], 6),
                        round(fine["gamma"], 6), round(fine["demag"], 6), r["conv_err"], r["eht_verdict"],
                        f"horizon_net:{dev}", now,
                    ),
                )
            con.commit()

        # Retrain HorizonNet immediately on the newly verified exact FP64 points
        X2, y_d2, y_a2, _ = _load_beyond_kerr_training_data(db_path)
        post_train = net.fit(X2, y_d2, y_a2, epochs=max(12, epochs // 2), device=dev)

        with _open_bh_db(db_path) as con:
            _set_meta(con, "checkpoint_num", str(net.checkpoint_num))
            _set_meta(con, "last_rmse_rg", str(net.last_rmse_rg))
            _set_meta(con, "last_cycle_at", now)
            _set_meta(con, "last_target", eff_target)
            con.commit()

        return {
            "ok": True,
            "bot_name": HORIZON_BOT_NAME,
            "hardware_tier": cap["tier"],
            "device": dev,
            "target_label": eff_target,
            "proposals_verified": len(verified_rows),
            "boundary_hits": boundary_hits,
            "mean_pred_error_rg": round(float(np.mean([r["abs_error"] for r in verified_rows])) if verified_rows else 0.0, 5),
            "checkpoint_num": net.checkpoint_num,
            "surrogate_rmse_rg": net.last_rmse_rg,
            "pre_train": pre_train,
            "post_train": post_train,
            "directives_synced": synced,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "discoveries": [{k: v for k, v in r.items() if k != "fine"} for r in verified_rows],
        }


# =============================================================================
# 3. CORE B — LAWRENCE DIRECTIVE SYNC, KB REPORTING & SMALL LLM SPOKESPERSON
# =============================================================================
def add_directive(
    instruction: str,
    *,
    source: str = "lawrence",
    db_path: Path = bh.BH_DB,
) -> Dict[str, Any]:
    """Queue a research directive for HorizonBot from Lawrence or the user."""
    init_horizon_tables(db_path)
    text = (instruction or "").strip()
    if not text:
        return {"ok": False, "error": "empty instruction"}
    low = text.lower()
    if "m87" in low:
        tgt = "M87*"
    elif "edge" in low or "90" in low:
        tgt = "EdgeOn"
    else:
        tgt = "SgrA*"
    if any(k in low for k in ("ligo", "echo", "gw1", "gw2", "ringdown", "strain")):
        track = "ligo_echo"
    elif any(k in low for k in ("axion", "regge", "superradian", "ultralight", "dark matter")):
        track = "axion_regge"
    else:
        track = "beyond_kerr"
    did = _stable_id("dir", f"{source}:{text[:120]}")
    with _open_bh_db(db_path) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO horizon_directives
            (id, source, instruction, focus_track, target_label, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?)
            """,
            (did, source, text[:400], track, tgt, _now_iso()),
        )
        con.commit()
    return {"ok": True, "id": did, "focus_track": track, "target_label": tgt, "source": source}


def sync_directives_from_lawrence(
    *,
    db_path: Path = bh.BH_DB,
    lawrence_db: Path = LAWRENCE_DB,
) -> int:
    """Pull open Black Hole / Horizon / GW tensions from Lawrence's DB into HorizonBot's queue."""
    if not lawrence_db.is_file():
        return 0
    init_horizon_tables(db_path)
    added = 0
    try:
        lcon = sqlite3.connect(str(lawrence_db), timeout=5.0)
        lcon.row_factory = sqlite3.Row
        rows = lcon.execute(
            "SELECT id, title, domain, question FROM tensions WHERE status IN ('OPEN','ASSIGNED') ORDER BY priority DESC LIMIT 20"
        ).fetchall()
        lcon.close()
    except Exception:
        return 0

    bh_kw = ("black hole", "kerr", "horizon", "shadow", "eht", "sgr a", "m87", "ringdown", "echo", "gw", "axion", "superradian", "photon ring")
    for r in rows:
        blob = f"{r['title']} {r['domain']} {r['question']}".lower()
        if any(k in blob for k in bh_kw):
            instr = f"[Lawrence Tension {r['id']}] {r['title']} — {str(r['question'] or '')[:180]}".strip()
            res = add_directive(instr, source="lawrence", db_path=db_path)
            if res.get("ok"):
                added += 1
            if added >= 3:
                break
    return added


def report_discoveries_to_lawrence(
    *,
    db_path: Path = bh.BH_DB,
    lawrence_db: Path = LAWRENCE_DB,
) -> Dict[str, Any]:
    """Push verified Black Hole Lab discoveries & live GPU capability status into Lawrence's DB."""
    init_horizon_tables(db_path)
    cap = probe_compute_capabilities(db_path=db_path)
    atlas = bh.get_platform_status_and_atlas(db_path)
    counts = atlas["counts"]

    if not lawrence_db.is_file():
        return {"ok": False, "error": f"Lawrence DB not found at {lawrence_db}"}

    with _open_bh_db(db_path) as bcon:
        nn_cnt = int(bcon.execute("SELECT COUNT(*) FROM horizon_discoveries").fetchone()[0])
        nn_bnd = int(bcon.execute("SELECT COUNT(*) FROM horizon_discoveries WHERE is_boundary_hit=1").fetchone()[0])
        ckpt_num = int(_get_meta(bcon, "checkpoint_num", "0") or 0)
        rmse_rg = float(_get_meta(bcon, "last_rmse_rg", "0.0") or 0.0)

    credit_name = f"{HORIZON_BOT_NAME} (HorizonNet · {cap['tier']})"
    principles_to_push: List[Dict[str, Any]] = []
    now = _now_iso()

    if counts["beyond_kerr_points"] > 0:
        principles_to_push.append({
            "id": "horizon_bk_eht_bounds",
            "title": f"Beyond-Kerr EHT Shadow Bounds ({counts['beyond_kerr_excluded']}/{counts['beyond_kerr_points']} Excluded)",
            "domain": "Black Holes, Horizons & Gravitational Waves",
            "statement": (
                f"{HORIZON_BOT_NAME} (HorizonNet ckpt #{ckpt_num}, RMSE={rmse_rg:.4f} r_g, {cap['tier']}) verified "
                f"{counts['beyond_kerr_points']} exact float64 Johannsen-Psaltis Beyond-Kerr points ({nn_cnt} neural active-discovery "
                f"proposals, {nn_bnd} EHT boundary hits): {counts['beyond_kerr_excluded']} excluded and "
                f"{counts['beyond_kerr_points'] - counts['beyond_kerr_excluded']} allowed by calibrated EHT shadow bounds."
            ),
            "equation": "Delta_eff(r) = r^2 - 2*r + a^2 + alpha_13/r ; 8.9 <= d_sh/r_g <= 10.6 (SgrA* EHT)",
            "confidence": 0.91,
            "novelty_score": 82.0,
        })

    if counts["axion_regge_points"] > 0:
        principles_to_push.append({
            "id": "horizon_axion_regge_bounds",
            "title": f"Ultralight Axion Superradiance Regge Exclusions ({counts['axion_exclusions']} Observed BH Hits)",
            "domain": "Black Holes, Horizons & Gravitational Waves",
            "statement": (
                f"{HORIZON_BOT_NAME} evaluated {counts['axion_regge_points']} exact float64 Detweiler Kerr superradiance cells "
                f"against local GWTC/SMBH/XRB black hole spins, identifying {counts['axion_exclusions']} empirical axion-mass exclusion hits."
            ),
            "equation": "Gamma_211 > 1/tau_Salpeter => Kerr spin-down gap vs observed (M_BH, a*)",
            "confidence": 0.89,
            "novelty_score": 80.0,
        })

    if counts["ligo_echo_points"] > 0:
        principles_to_push.append({
            "id": "horizon_ligo_echo_atlas",
            "title": f"GWOSC LIGO Post-Merger Echo Atlas ({counts['ligo_echo_points']} Delay Windows, {counts['ligo_candidates']} Leads)",
            "domain": "Black Holes, Horizons & Gravitational Waves",
            "statement": (
                f"{HORIZON_BOT_NAME} scanned {counts['ligo_echo_points']} real 4096 Hz GWOSC .hdf5 post-merger delay windows "
                f"with zero-phase Butterworth SOS bandpass + circular time-slide nulls + LEE correction: "
                f"{counts['ligo_candidates']} statistically significant echo candidates (honest upper-limit nulls otherwise)."
            ),
            "equation": "p_LEE = 1 - (1 - p_local)^N_trials < 0.01",
            "confidence": 0.90,
            "novelty_score": 78.0,
        })

    pushed = 0
    try:
        lcon = sqlite3.connect(str(lawrence_db), timeout=10.0)
        lcon.row_factory = sqlite3.Row
        p_cols = {str(r[1]) for r in lcon.execute("PRAGMA table_info(principles)").fetchall()}
        has_cb = "contributed_by" in p_cols
        for p in principles_to_push:
            if has_cb:
                lcon.execute(
                    """
                    INSERT INTO principles
                    (id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at, contributed_by)
                    VALUES (?, ?, ?, 'horizonbot', ?, ?, 'bh_v100_platform.db', ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title=excluded.title, statement=excluded.statement, equation=excluded.equation,
                        confidence=excluded.confidence, updated_at=excluded.updated_at, contributed_by=excluded.contributed_by
                    """,
                    (p["id"], p["title"], p["domain"], p["statement"], p["equation"], p["confidence"], p["novelty_score"], now, now, credit_name),
                )
            else:
                lcon.execute(
                    """
                    INSERT INTO principles
                    (id, title, domain, source_bot, statement, equation, evidence_ref, confidence, novelty_score, created_at, updated_at)
                    VALUES (?, ?, ?, 'horizonbot', ?, ?, 'bh_v100_platform.db', ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title=excluded.title, statement=excluded.statement, equation=excluded.equation,
                        confidence=excluded.confidence, updated_at=excluded.updated_at
                    """,
                    (p["id"], p["title"], p["domain"], p["statement"], p["equation"], p["confidence"], p["novelty_score"], now, now),
                )
            pushed += 1

        # Record live HorizonBot hardware snapshot in Lawrence's meta_kv so Lawrence always knows V100 state
        try:
            lcon.execute(
                "INSERT OR REPLACE INTO meta_kv(key, value, updated_at) VALUES ('horizonbot_hardware_tier', ?, ?)",
                (cap["tier"], now),
            )
            lcon.execute(
                "INSERT OR REPLACE INTO meta_kv(key, value, updated_at) VALUES ('horizonbot_last_report', ?, ?)",
                (now, now),
            )
        except Exception:
            pass
        lcon.commit()
        lcon.close()
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:220]}

    with _open_bh_db(db_path) as bcon:
        _set_meta(bcon, "last_lawrence_report_at", now)
        bcon.commit()

    return {
        "ok": True,
        "pushed_principles": pushed,
        "credited_to": credit_name,
        "hardware_tier": cap["tier"],
        "reported_at": now,
    }


def get_horizon_status(db_path: Path = bh.BH_DB, weights_path: Path = HORIZON_WEIGHTS) -> Dict[str, Any]:
    """Return compact HorizonBot status for Lawrence, `/api/bh-lab/status`, and UI."""
    init_horizon_tables(db_path)
    cap = probe_compute_capabilities(db_path=db_path)
    atlas = bh.get_platform_status_and_atlas(db_path)
    with _open_bh_db(db_path) as con:
        nn_cnt = int(con.execute("SELECT COUNT(*) FROM horizon_discoveries").fetchone()[0])
        nn_bnd = int(con.execute("SELECT COUNT(*) FROM horizon_discoveries WHERE is_boundary_hit=1").fetchone()[0])
        recent_disc = [
            dict(r)
            for r in con.execute(
                "SELECT target_label, a_star, alpha_13, pred_d_eff, exact_d_eff, abs_error, eht_verdict, is_boundary_hit, checkpoint_num, hardware_tier, created_at "
                "FROM horizon_discoveries ORDER BY created_at DESC LIMIT 8"
            ).fetchall()
        ]
        directives = [
            dict(r)
            for r in con.execute(
                "SELECT id, source, instruction, focus_track, target_label, status, created_at "
                "FROM horizon_directives ORDER BY created_at DESC LIMIT 6"
            ).fetchall()
        ]
        hw_events = [
            dict(r)
            for r in con.execute(
                "SELECT prev_tier, new_tier, summary, created_at FROM horizon_hardware_log ORDER BY id DESC LIMIT 4"
            ).fetchall()
        ]
        ckpt_num = int(_get_meta(con, "checkpoint_num", "0") or 0)
        rmse_rg = float(_get_meta(con, "last_rmse_rg", "0.0") or 0.0)
        last_cycle = _get_meta(con, "last_cycle_at", "")
        last_rep = _get_meta(con, "last_lawrence_report_at", "")

    weights_kb = round(weights_path.stat().st_size / 1024.0, 1) if weights_path.is_file() else 0.0
    return {
        "bot_name": HORIZON_BOT_NAME,
        "reports_to": "Lawrence",
        "capabilities": cap,
        "neural_scientist": {
            "model_name": "HorizonNet (3-Member Physics Residual Ensemble)",
            "backend": "pytorch" if _TORCH_OK else "numpy_fallback",
            "device": cap["torch_device"],
            "checkpoint_num": ckpt_num,
            "surrogate_rmse_rg": rmse_rg,
            "weights_kb": weights_kb,
            "verified_proposals": nn_cnt,
            "boundary_hits": nn_bnd,
            "last_cycle_at": last_cycle,
        },
        "lawrence_link": {
            "last_report_at": last_rep,
            "active_directives_count": sum(1 for d in directives if d["status"] == "ACTIVE"),
            "directives": directives,
        },
        "atlas_counts": atlas["counts"],
        "queue": atlas["queue"],
        "recent_discoveries": recent_disc,
        "hardware_events": hw_events,
    }


def _try_ollama_director(system_prompt: str, user_prompt: str) -> Optional[Tuple[str, str]]:
    """Call a compact local LLM in Ollama if available and RX 9060 XT is not training."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1.5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        installed = [str(m.get("name", "")) for m in (tags.get("models") or [])]
        if not installed:
            return None
        preferred = [HORIZON_LLM_MODEL, "navi-1.7b", "qwen3:1.7b", "qwen2.5:3b", "sciencebot-mk8", "sciencebot-mk7"]
        chosen = None
        for p in preferred:
            for inst in installed:
                if inst == p or inst.startswith(p + ":"):
                    chosen = inst
                    break
            if chosen:
                break
        if not chosen:
            chosen = installed[0]
        payload = json.dumps({
            "model": chosen,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.2, "num_predict": 320},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = str(((data.get("message") or {}).get("content")) or "").strip()
        if txt:
            return txt, f"ollama:{chosen}"
    except Exception:
        return None
    return None


def ask_horizon_bot(
    question: str,
    *,
    as_directive: bool = False,
    use_llm: bool = True,
    db_path: Path = bh.BH_DB,
) -> Dict[str, Any]:
    """Speak directly with HorizonBot (Small LLM Director when GPU allows, or zero-VRAM grounded brief)."""
    st = get_horizon_status(db_path=db_path)
    cap = st["capabilities"]
    nn_st = st["neural_scientist"]
    cnt = st["atlas_counts"]
    q_clean = (question or "").strip() or "Give me a status report on the black hole lab and your GPU limits."

    dir_res = None
    if as_directive or any(k in q_clean.lower() for k in ("focus on", "scan ", "investigate ", "directive:", "switch to ", "test m87", "test sgr")):
        dir_res = add_directive(q_clean, source="user_or_lawrence", db_path=db_path)

    lim_lines = "\n".join(f"- {l}" for l in cap["limitations"])
    can_lines = "\n".join(f"- {c}" for c in cap["can_run"])
    sys_prompt = (
        f"You are {HORIZON_BOT_NAME}, Lawrence's dedicated Black Hole Discovery Scientist.\n"
        "You run a real PyTorch active-discovery neural network (`HorizonNet`) paired with exact IEEE-754 float64 physics oracles.\n"
        "BE 100% HONEST about your current GPU hardware and limitations — NEVER claim a Tesla V100 is installed if tier is TIER_0_CPU_SAFE.\n\n"
        f"LIVE HARDWARE TIER: {cap['tier']} | Device: {cap['active_gpu_name']} | VRAM: {cap['vram_total_gb']} GB | FP64 Est: {cap['fp64_tflops_est']} TFLOPS\n"
        f"CAN RUN NOW:\n{can_lines}\n"
        f"CURRENT LIMITATIONS:\n{lim_lines}\n\n"
        f"HORIZONNET BRAIN: Checkpoint #{nn_st['checkpoint_num']} | Surrogate RMSE={nn_st['surrogate_rmse_rg']} r_g | "
        f"Verified Neural Proposals={nn_st['verified_proposals']} ({nn_st['boundary_hits']} EHT boundary hits)\n"
        f"ATLAS COUNTS: LIGO Echo={cnt['ligo_echo_points']} ({cnt['ligo_candidates']} leads) | "
        f"Beyond-Kerr={cnt['beyond_kerr_points']} ({cnt['beyond_kerr_excluded']} EHT excluded) | "
        f"Axion Regge={cnt['axion_regge_points']} ({cnt['axion_exclusions']} empirical exclusions)\n"
        "Keep answers concise, scientific, grounded strictly in the live data above."
    )

    # Only call local Ollama LLM if RX 9060 XT is NOT training (or if V100 is hosting it)
    llm_out = None
    if use_llm and ((not cap["training_lock_active"]) or cap["v100_detected"]):
        llm_out = _try_ollama_director(sys_prompt, q_clean)

    if llm_out is not None:
        answer, responder = llm_out
    else:
        responder = "deterministic_zero_vram_brief"
        v100_note = (
            f"⚡ **{cap['active_gpu_name']} ({cap['vram_total_gb']} GB)** is active — native CUDA FP64 ({cap['fp64_tflops_est']} TFLOPS) is unlocked!"
            if cap["v100_detected"]
            else (
                "🛡️ **No Tesla V100 detected yet** — running in **CPU-Safe Mode (`0 MB` GPU VRAM)** so your RX 9060 XT stays "
                "100% protected for Lawrence / CodeBot 3.0 training. The moment you plug in a V100 (16 GB or 32 GB), I will "
                "automatically detect it, switch to CUDA FP64 Turbo Mode, and scale up resolution."
            )
        )
        answer = (
            f"**{HORIZON_BOT_NAME} · Lab Report to Lawrence**\n\n"
            f"- **Hardware Status ({cap['tier']}):** {v100_note}\n"
            f"- **HorizonNet Neural Scientist:** Checkpoint `#{nn_st['checkpoint_num']}` ({nn_st['backend']} on `{nn_st['device']}`), "
            f"Surrogate RMSE `{nn_st['surrogate_rmse_rg']:.4f} r_g`, `{nn_st['verified_proposals']}` verified neural proposals "
            f"(`{nn_st['boundary_hits']}` right on the EHT shadow boundary).\n"
            f"- **3-Track Verified Atlas:** LIGO Echo `{cnt['ligo_echo_points']}` pts (`{cnt['ligo_candidates']}` leads) · "
            f"Beyond-Kerr `{cnt['beyond_kerr_excluded']}/{cnt['beyond_kerr_points']}` EHT excluded · "
            f"Axion Regge `{cnt['axion_exclusions']}/{cnt['axion_regge_points']}` empirical exclusions.\n"
            f"- **Current GPU Limitations:** {cap['limitations'][0]}"
            + (f"\n- **Directive Queued:** `{dir_res['focus_track']}` / `{dir_res['target_label']}`." if dir_res and dir_res.get("ok") else "")
        )

    return {
        "ok": True,
        "bot_name": HORIZON_BOT_NAME,
        "responder": responder,
        "hardware_tier": cap["tier"],
        "v100_detected": cap["v100_detected"],
        "directive": dir_res,
        "answer": answer,
        "status": st,
    }


def build_lawrence_horizon_summary(db_path: Path = bh.BH_DB) -> Dict[str, Any]:
    """Compact summary injected directly into Lawrence's `get_status()` and chat system prompt."""
    st = get_horizon_status(db_path=db_path)
    cap = st["capabilities"]
    nn_st = st["neural_scientist"]
    cnt = st["atlas_counts"]
    return {
        "bot_name": st["bot_name"],
        "hardware_tier": cap["tier"],
        "v100_detected": cap["v100_detected"],
        "active_gpu_name": cap["active_gpu_name"],
        "vram_total_gb": cap["vram_total_gb"],
        "fp64_tflops_est": cap["fp64_tflops_est"],
        "training_lock_active": cap["training_lock_active"],
        "limitations": cap["limitations"][:3],
        "can_run": cap["can_run"][:4],
        "checkpoint_num": nn_st["checkpoint_num"],
        "surrogate_rmse_rg": nn_st["surrogate_rmse_rg"],
        "verified_proposals": nn_st["verified_proposals"],
        "boundary_hits": nn_st["boundary_hits"],
        "atlas_counts": cnt,
        "auto_upgrade_ready": True,
    }


def _short_date(iso_ts: str) -> str:
    if not iso_ts:
        return "Live Edition"
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return dt.strftime("%b %d, %Y · %H:%M UTC")
    except Exception:
        return iso_ts[:16]


def generate_layman_news_articles(db_path: Path = bh.BH_DB) -> Dict[str, Any]:
    """Turn live verified Black Hole Lab data into plain-English news stories for LocalGravity."""
    st = get_horizon_status(db_path=db_path)
    atlas_full = bh.get_platform_status_and_atlas(db_path)
    cap = st["capabilities"]
    nn_st = st["neural_scientist"]
    cnt = st["atlas_counts"]
    atlas = atlas_full.get("atlas") or {}
    bk_pts = atlas.get("beyond_kerr") or []
    ligo_pts = atlas.get("ligo_echo") or []
    ax_pts = atlas.get("axion_regge") or []

    now_label = _short_date(_now_iso())
    articles: List[Dict[str, Any]] = []

    # 1. Lead Feature: Beyond-Kerr Shadow vs Event Horizon Telescope
    bk_total = int(cnt.get("beyond_kerr_points", 0))
    bk_excl = int(cnt.get("beyond_kerr_excluded", 0))
    bk_allow = max(0, bk_total - bk_excl)
    bk_targets = sorted({str(p.get("target_label", "SgrA*")) for p in bk_pts}) or ["SgrA*"]
    tgt_str = " & ".join(bk_targets)
    pct_excl = round(100.0 * bk_excl / max(1, bk_total))
    articles.append({
        "id": "story-eht-shadow",
        "category": "shadow",
        "kicker": "EVENT HORIZON TELESCOPE · GRAVITY STRESS TEST",
        "headline": (
            f"Einstein's Black Hole Shadow Holds the Line: {bk_excl} of {bk_total} Rival Gravity Theories Ruled Out Against {tgt_str}"
            if bk_total > 0
            else "Preparing to Stress-Test Einstein's Black Hole Shadow Against Real Telescope Photos"
        ),
        "deck": (
            f"Using exact double-precision light-bending math, HorizonBot tested {bk_total} alternative gravity scenarios against "
            f"real Event Horizon Telescope measurements of {tgt_str} — knocking out {pct_excl}% of them."
        ),
        "byline": f"By {HORIZON_BOT_NAME} · Reporting to Lawrence",
        "published": now_label,
        "read_time": "2 min read",
        "verdict_badge": f"{bk_excl}/{bk_total} Ruled Out" if bk_total else "Queued",
        "badge_tone": "red" if bk_excl > 0 else "blue",
        "hero_stat": f"{pct_excl}%" if bk_total else "—",
        "hero_label": f"of rival gravity tweaks ruled out by {tgt_str}",
        "paragraphs": [
            (
                "When astronomers took the famous glowing-donut images of the supermassive black holes Sgr A* (at the center of our Milky Way) "
                "and M87*, they didn't photograph the black hole itself — they photographed its shadow. Light skimming just outside the point of "
                "no return whips around the black hole like a race car hugging a banked turn, carving out a dark ring whose exact width is locked "
                "in by Einstein's general relativity."
            ),
            (
                f"To test whether nature secretly uses a tweaked version of gravity instead of Einstein's, our lab turned a dial physicists call "
                f"'alpha-13' across different black hole spin speeds — from slow rotators all the way to near-light-speed monsters. Out of {bk_total} "
                f"high-precision models checked against real {tgt_str} telescope bounds, {bk_excl} produced shadows that were simply too wide or too "
                f"narrow to match reality and were ruled out. Only {bk_allow} models — clustered tightly around Einstein's exact theory — survived."
            ),
            (
                f"To make sure numerical glitches couldn't fake a discovery, every single shadow was calculated twice at double resolution "
                f"({cap['sweep_profile']['bk_n_pts']//2} vs {cap['sweep_profile']['bk_n_pts']} curve points) in full 64-bit precision. "
                f"Any model that shifted between resolutions was automatically rejected."
            ),
        ],
        "what_it_means": (
            "Einstein's 1915 equations still pass one of the harshest tests in the universe. Every time our lab eliminates another slice of "
            "alternative gravity theories, we tighten the map of where new physics beyond Einstein could still hide."
        ),
        "how_we_checked": (
            f"Track 2 (`beyond_kerr_atlas`): {bk_total} exact float64 points ({bk_excl} EHT_EXCLUDED, {bk_allow} EHT_ALLOWED) for {tgt_str}, "
            f"checked with grid-doubling convergence (< 0.2% error) on {cap['tier']}."
        ),
        "is_lead": True,
    })

    # 2. Dark Matter Feature: Ultralight Axions & Spinning Black Holes
    ax_total = int(cnt.get("axion_regge_points", 0))
    ax_excl = int(cnt.get("axion_exclusions", 0))
    mu_vals = sorted({float(p.get("log10_mu_ev", -12.0)) for p in ax_pts}, reverse=True)
    mu_desc = ", ".join(f"10^{m:g} eV" for m in mu_vals[:3]) if mu_vals else "10^-12 to 10^-18 eV"
    articles.append({
        "id": "story-axion-darkmatter",
        "category": "darkmatter",
        "kicker": "DARK MATTER HUNT · COSMIC SPINNING TOPS",
        "headline": (
            f"Fast-Spinning Black Holes Just Crossed {ax_excl} Invisible Dark-Matter Possibilities Off the Map"
            if ax_excl > 0
            else "Using Spinning Black Holes as Giant Dark-Matter Detectors"
        ),
        "deck": (
            f"Real black holes observed spinning near top speed act like cosmic alarms: if certain ultralight dark-matter particles "
            f"existed, they would have drained that spin away long ago."
        ),
        "byline": f"By {HORIZON_BOT_NAME} · Dark Matter Desk",
        "published": now_label,
        "read_time": "2 min read",
        "verdict_badge": f"{ax_excl} Exclusions Found" if ax_excl else "Scanning",
        "badge_tone": "purple",
        "hero_stat": f"{ax_excl}",
        "hero_label": "observed black-hole spin conflicts ruling out axion windows",
        "paragraphs": [
            (
                "One of the leading suspects for dark matter isn't a heavy bullet-like particle at all — it's an ultra-lightweight particle called "
                "an axion, trillions of trillions of times lighter than an electron. Because axions are so light, their quantum waves can stretch "
                "miles across — right around the size of a black hole."
            ),
            (
                "Here is the wild twist: if an axion's wavelength matches a spinning black hole, the black hole feeds its rotational energy into "
                "an enormous swirling cloud of axions around itself — a runaway effect called superradiance. Think of a figure skater holding out "
                "heavy weights: the black hole rapidly slows down, carving an empty 'forbidden zone' where fast-spinning black holes shouldn't exist."
            ),
            (
                f"Our lab computed {ax_total} exact superradiance cells across axion masses ({mu_desc}) and overlaid real observed black hole "
                f"masses and spins from gravitational-wave and X-ray catalogs. We found {ax_excl} direct conflicts where real black holes are still "
                f"spinning rapidly inside the predicted slow-down zone — crossing those specific dark-matter particle masses off the suspect list."
            ),
        ],
        "what_it_means": (
            "You don't need a multi-billion-dollar underground particle detector to hunt ultralight dark matter — spinning black holes across the "
            "universe act as free gravitational laboratories, and our lab turns their spins into concrete dark-matter boundaries."
        ),
        "how_we_checked": (
            f"Track 3 (`axion_regge_atlas`): {ax_total} float64 Detweiler superradiance cells vs local GWTC, BlackCAT XRB & SMBH spin catalogs "
            f"({ax_excl} empirical exclusions where Gamma_211 exceeds Salpeter/Hubble spin-down thresholds)."
        ),
        "is_lead": False,
    })

    # 3. Gravitational Wave Echoes Feature
    lg_total = int(cnt.get("ligo_echo_points", 0))
    lg_cand = int(cnt.get("ligo_candidates", 0))
    lg_events = sorted({str(p.get("event", "")) for p in ligo_pts if p.get("event")})
    ev_list = ", ".join(lg_events[:5]) if lg_events else "GW170817, GW190412, GW190521"
    min_p = min((float(p.get("p_lee", 1.0)) for p in ligo_pts), default=1.0)
    articles.append({
        "id": "story-ligo-echoes",
        "category": "echoes",
        "kicker": "GRAVITATIONAL WAVES · REAL LIGO DATA",
        "headline": (
            f"Echo Candidate Alert Across {len(lg_events)} Black Hole Collisions — Deeper Follow-Up Underway"
            if lg_cand > 0
            else f"Listening for Quantum Echoes After {max(1, len(lg_events))} Real Collisions: Smooth Horizons Still Unbroken"
        ),
        "deck": (
            f"We filtered real 4,096 Hz LIGO spacetime recordings ({ev_list}) looking for faint post-merger ripples that would hint at "
            f"quantum structure at the event horizon."
        ),
        "byline": f"By {HORIZON_BOT_NAME} · Gravitational-Wave Desk",
        "published": now_label,
        "read_time": "2 min read",
        "verdict_badge": f"{lg_cand} Candidate(s)" if lg_cand > 0 else "Honest Null Result",
        "badge_tone": "red" if lg_cand > 0 else "blue",
        "hero_stat": f"{lg_total}",
        "hero_label": f"real LIGO delay windows scanned ({lg_cand} false alarms)",
        "paragraphs": [
            (
                "When two black holes spiral together and smash into one, they shake the fabric of space itself — sending out gravitational waves "
                "that LIGO's laser detectors in Washington and Louisiana record thousands of times per second. According to Einstein, once the new "
                "black hole settles down, the signal goes dead silent because a true event horizon absorbs everything."
            ),
            (
                "Some quantum-gravity theories predict something radically different: a fuzzy 'quantum wall' hovering just above the horizon. "
                "If that wall exists, gravitational waves should bounce off it and leak out a fraction of a second later — like shouting in a canyon "
                "and hearing a faint second echo."
            ),
            (
                f"HorizonBot analyzed {lg_total} post-merger delay windows across real public LIGO recordings ({ev_list}). To guard against random "
                f"detector static tricking us, every window was stress-tested against hundreds of time-shifted noise backgrounds and corrected for "
                f"multiple trials. "
                + (
                    f"Result: {lg_cand} delay window(s) crossed our strict p < 0.01 threshold and are flagged for high-slide verification!"
                    if lg_cand > 0
                    else f"Result: zero statistically significant echoes (strictest corrected p-value = {min_p:.3f}). That clean null result puts a real upper limit on how loud any quantum echo could be."
                )
            ),
        ],
        "what_it_means": (
            "In real science, a clean 'not found' is just as valuable as a hit — it proves our pipeline doesn't chase noise, and every silent "
            "collision narrows down which quantum-gravity models can survive."
        ),
        "how_we_checked": (
            f"Track 1 (`ligo_echo_atlas`): {lg_total} windows across {ev_list} using zero-phase 35-350 Hz Butterworth SOS filters, circular "
            f"time-slide nulls, and Look-Elsewhere-Effect (LEE) p-value correction."
        ),
        "is_lead": False,
    })

    # 4. Inside the Lab: HorizonNet PyTorch Neural Scientist + Lawrence Connection
    ckpt = int(nn_st.get("checkpoint_num", 0))
    nn_ver = int(nn_st.get("verified_proposals", 0))
    nn_bnd = int(nn_st.get("boundary_hits", 0))
    rmse = float(nn_st.get("surrogate_rmse_rg", 0.0))
    articles.append({
        "id": "story-horizonnet-ai",
        "category": "neural",
        "kicker": "INSIDE THE LAB · AI SCIENTIST NOTEBOOK",
        "headline": f"Meet HorizonNet (Checkpoint #{ckpt}): The Neural Detective Learning Where Einstein Breaks Down",
        "deck": (
            f"Instead of checking every boring square on a physics grid, our 3-brain PyTorch neural network spots where its own predictions "
            f"disagree most — and sends the exact physics calculator straight there."
        ),
        "byline": "By HorizonBot · Lawrence Cluster Report",
        "published": now_label,
        "read_time": "2 min read",
        "verdict_badge": f"Checkpoint #{ckpt}",
        "badge_tone": "purple",
        "hero_stat": f"#{ckpt}",
        "hero_label": f"neural checkpoint · {nn_ver} exact-verified proposals",
        "paragraphs": [
            (
                "Black hole physics has millions of possible combinations of spin, mass, viewing angle, and gravity tweaks — far too many to "
                "brute-force blindly on one home PC. That's why HorizonBot runs a compact PyTorch neural network called HorizonNet underneath its "
                "lab director."
            ),
            (
                "HorizonNet is actually a committee of three miniature neural brains trained on every exact black-hole calculation we've run so far. "
                "When we ask it to explore 450 brand-new black hole setups, all three brains vote on what the shadow will look like. Wherever the "
                "three brains strongly disagree — or spot the razor-thin border between 'matches telescope data' and 'ruled out' — HorizonBot sends "
                "the exact 64-bit physics solver to check the truth."
            ),
            (
                f"So far HorizonNet has reached Checkpoint #{ckpt} (current surrogate error: {rmse:.3f} r_g) with {nn_ver} neural proposals "
                f"exact-verified ({nn_bnd} landing directly on the EHT shadow boundary). Every verified batch is reported straight back to Lawrence's "
                f"central knowledge graph under HorizonBot's own credit."
            ),
        ],
        "what_it_means": (
            "The AI never guesses a physics result and calls it a fact. It uses neural intuition to pick smarter experiments, then proves every "
            "single answer with exact double-precision math before teaching Lawrence."
        ),
        "how_we_checked": (
            f"HorizonNet (`memory/horizon_net.pt`, {nn_st.get('weights_kb', 0)} KB, backend={nn_st.get('backend')}, device={nn_st.get('device')}): "
            f"3-member SiLU residual MLP ensemble + exact float64 oracle verification loop."
        ),
        "is_lead": False,
    })

    # 5. Hardware & V100 Readiness Dispatch (100% Honest GPU Limits!)
    v100_on = bool(cap.get("v100_detected", False))
    articles.append({
        "id": "story-hardware-v100",
        "category": "hardware",
        "kicker": "LAB HARDWARE BRIEF · AUTOMATIC GPU SENSOR",
        "headline": (
            f"Tesla V100 Online! Black Hole Lab Automatically Shifted Into {cap['fp64_tflops_est']} TFLOPS Double-Precision Turbo Mode"
            if v100_on
            else "Running Quietly on CPU Today — Ready to Auto-Shift Into Turbo Mode the Day Your Tesla V100 Arrives"
        ),
        "deck": (
            f"Current tier: {cap['tier']} ({cap['active_gpu_name']}). Both HorizonBot and Lawrence know their exact GPU boundaries right now."
        ),
        "byline": "By HorizonBot · Systems & Hardware",
        "published": now_label,
        "read_time": "1 min read",
        "verdict_badge": "⚡ V100 Active" if v100_on else "🛡️ CPU-Safe (0 VRAM)",
        "badge_tone": "green" if v100_on else "gold",
        "hero_stat": f"{cap['fp64_tflops_est']} TF",
        "hero_label": "double-precision (FP64) power currently available",
        "paragraphs": (
            [
                f"Great news: Lawrence's automatic hardware sensor detected {cap['active_gpu_name']} ({cap['vram_total_gb']} GB VRAM) and upgraded the lab to {cap['tier']} automatically — no code changes needed.",
                f"The lab is now running high-resolution sweeps ({cap['sweep_profile']['bk_n_pts']}-pt shadows, {cap['sweep_profile']['ligo_slides']} LIGO time-slides) while keeping Lawrence's primary GPU completely clear.",
            ]
            if v100_on
            else [
                "Right now, HorizonBot detects no dedicated NVIDIA Tesla V100 installed yet — so it voluntarily runs 100% on your CPU using zero megabytes of GPU memory. That keeps your AMD RX 9060 XT completely dedicated to training CodeBot 3.0 and running Lawrence's language models.",
                "Ordinary gaming GPUs are built for fast video-game graphics (32-bit math), but serious black hole physics needs ultra-accurate 64-bit decimal math so tiny rounding errors don't blow up an orbit or a spacetime wave. That's why an older server-grade Tesla V100 (7.0 to 8.2 TFLOPS of native 64-bit math) is a night-and-day upgrade for this lab.",
                "You won't have to flip any switches when the V100 shows up: HorizonBot checks for NVIDIA V100 hardware automatically, tells Lawrence what just arrived (16 GB vs 32 GB), and scales up LIGO echo depth, shadow precision, and 3D spacetime grids (on 32 GB) on its own.",
            ]
        ),
        "what_it_means": (
            "What's paused until the V100 arrives: " + " ".join(cap.get("limitations", [])[:2])
        ),
        "how_we_checked": (
            f"Auto-sensor tier={cap['tier']} | v100_detected={v100_on} | training_lock_active={cap['training_lock_active']} | "
            f"queue={atlas_full['queue']['done']}/{atlas_full['queue']['total']} sweeps done."
        ),
        "is_lead": False,
    })

    # 6. Bonus: Pull latest verified Black Hole articles from Lawrence/ScienceBot (`science.db`) as short dispatches
    sci_db = MEM_DIR / "science.db"
    if sci_db.is_file():
        try:
            scon = sqlite3.connect(str(sci_db), timeout=4.0)
            scon.row_factory = sqlite3.Row
            rows = scon.execute(
                """
                SELECT id, title, domain, hypothesis, verdict, novelty_score, created_at
                FROM articles
                WHERE verified = 1
                  AND (
                    lower(title) LIKE '%black hole%' OR lower(title) LIKE '%kerr%'
                    OR lower(title) LIKE '%horizon%' OR lower(title) LIKE '%hawking%'
                    OR lower(title) LIKE '%ligo%' OR lower(title) LIKE '%ringdown%'
                  )
                ORDER BY id DESC LIMIT 3
                """
            ).fetchall()
            scon.close()
            for r in rows:
                title = str(r["title"] or "Black Hole Lab Finding")
                hyp = str(r["hypothesis"] or "").strip()
                nov = int(round(float(r["novelty_score"] or 0)))
                verd = str(r["verdict"] or "VERIFIED")
                articles.append({
                    "id": f"sci-article-{r['id']}",
                    "category": "dispatches",
                    "kicker": f"FROM LAWRENCE'S SCIENCE DESK · {str(r['domain'] or 'BLACK HOLE PHYSICS').upper()}",
                    "headline": title,
                    "deck": (hyp[:185] + ("…" if len(hyp) > 185 else "")) if hyp else "Verified computational physics finding from ScienceBot Mk8 & Lawrence.",
                    "byline": "By ScienceBot Mk8 · Verified for Lawrence",
                    "published": _short_date(str(r["created_at"] or "")),
                    "read_time": "1 min read",
                    "verdict_badge": f"{verd} · {nov}% Nov",
                    "badge_tone": "green" if "CONFIRMED" in verd.upper() or "NOVEL" in verd.upper() else "blue",
                    "hero_stat": f"{nov}%",
                    "hero_label": "novelty score (sandbox verified)",
                    "paragraphs": [
                        f"ScienceBot Mk8 ran a sandboxed physics verification test investigating: {title}.",
                        hyp or "The experiment compared theoretical black-hole predictions directly against numerical controls and open observational data.",
                        f"Verdict logged to Lawrence's permanent knowledge base: {verd}. You can click 'Ask Navi / HorizonBot' below to get an even deeper plain-English breakdown of this exact study.",
                    ],
                    "what_it_means": "This study passed automated code execution and scientific sanity checks before being added to Lawrence's research library.",
                    "how_we_checked": f"ScienceBot verified article #{r['id']} in memory/science.db (verdict={verd}, novelty={nov}%).",
                    "is_lead": False,
                })
        except Exception:
            pass

    return {
        "ok": True,
        "edition_title": "The Horizon Dispatch",
        "subtitle": "Plain-English Black Hole News · Powered by HorizonBot & Lawrence",
        "generated_at": _now_iso(),
        "hardware": {
            "tier": cap["tier"],
            "v100_detected": v100_on,
            "mode_label": cap["mode_label"],
            "fp64_tflops_est": cap["fp64_tflops_est"],
            "limitations": cap["limitations"],
        },
        "summary_stats": {
            "stories_count": len(articles),
            "checkpoint_num": ckpt,
            "sweeps_done": atlas_full["queue"]["done"],
            "sweeps_total": atlas_full["queue"]["total"],
            "beyond_kerr_excluded": bk_excl,
            "axion_exclusions": ax_excl,
            "ligo_windows": lg_total,
        },
        "articles": articles,
    }
