---
license: apache-2.0
base_model: Qwen/Qwen3-4B
library_name: gguf
pipeline_tag: text-generation
tags:
  - qwen3
  - gguf
  - scientific-method
  - physics
  - astrophysics
  - statistics
  - code-verification
  - sciencebot
  - sidequestai
---

# ScienceBot Mk3 (`sciencebot-mk3.Q4_K_M.gguf` · 2.50 GB)

**`ScienceBot Mk3`** is an open-weights **4B-parameter code-verifying experimental scientist** built on `Qwen/Qwen3-4B` by [SideQuestAI](https://sidequestai.org).

Unlike general chat models that guess equations or mental arithmetic, `ScienceBot Mk3` reasons explicitly inside `<think>...</think>` using the **6-Step Scientific Engine** (`OBSERVE → COMPARE → HYPOTHESIS → PYTHON EXPERIMENT → ANALYZE → CONCLUDE`) and emits structured JSON containing self-contained `numpy`/`scipy` verification scripts (`experiment_code`) designed to execute in a Python sandbox.

- **Latest Recommended Weights:** [`sciencebot-mk3.Q4_K_M.gguf`](https://huggingface.co/lamonster87/sciencebot-4b-gguf/resolve/main/sciencebot-mk3.Q4_K_M.gguf) (`2.50 GB`, `4.95 BPW`)
- **Ollama Modelfile (with Qwen3 `<think>` ChatML template):** [`Modelfile.sciencebot-mk3`](https://huggingface.co/lamonster87/sciencebot-4b-gguf/resolve/main/Modelfile.sciencebot-mk3)
- **Training Recipe (`Mk3`):**
  - **Stage 1 SFT:** `11,637` verified single-turn & multi-turn active-experiment trajectories (`27.37M` tokens, final packed loss `0.1071`, `96.1%` token accuracy)
  - **Stage 2 `<think>`-Contrastive DPO:** `4,028` pairs contrasting concise, invariant-checked `<think>` traces against shallow/broken traces (`99.4%` reward accuracy)

---

## What `ScienceBot Mk3` Is Good At (Measured Benchmarks)

| Capability | Description | Measured Score |
| :--- | :--- | :--- |
| **Autonomous Hypothesis & Sandbox Verification** | Reads arXiv abstracts or empirical catalog probes, formulates falsifiable $H_1$ vs. $H_0$ predictions, runs Monte Carlo / bootstrap controls in Python, and outputs `CONFIRMED` or `HONEST_NULL`. | **`91.5%` live verified pass rate** (up from `38.4%` in `Mk2`) |
| **Equation Selection ("Equation Maze")** | Selects the right governing physical law from competing candidate formulas (e.g., orbital centripetal balance vs. escape speed, implicit Backward Euler on stiff ODEs) and explains why distractors fail. | **`80%` (`4 / 5`)** held-out Maze suite |
| **Dirty Field Data & Robust Statistics** | Masks sensor sentinels (`-999`, `NaN`), recovers scale under outlier spikes via `1.4826 * MAD` & Theil–Sen regression, and isolates confounders via partial correlation $r_{XY \mid Z}$. | **`75%` (`3 / 4`)** held-out Field Data suite (up from `0%` in `Mk2`) |
| **Real Scientific Catalog Fluency** | Trained against real schemas for **LIGO–Virgo–KAGRA GWTC** binary black-hole mergers, **GWOSC 4096 Hz `.hdf5`** strain whitening & time-slide nulls, **NASA Exoplanet Archive**, **Pantheon+SH0ES Type Ia SNe**, and **USGS** seismic catalogs. | **5 open catalogs** supported natively |
| **5-Step Physics & Engineering Workups** | Classical mechanics, orbital dynamics, Kelvin $T^4$ radiative transfer, calorimetry + Second-Law entropy ($\Delta S_{\text{tot}} > 0$), Torricelli efflux, RC decay, Doppler shift, half-life, and Look-Elsewhere trials correction. | **`62.5%` (`5 / 8`)** held-out Workup suite |

---

## Honest Scope & Limitations

- **Pair it with a Python execution loop:** Like any `4B` model, `ScienceBot Mk3` should not be used for bare mental arithmetic without running its `experiment_code` in Python (`numpy`/`scipy`). Give it 1–2 sandbox traceback retries when an import or array shape slips.
- **Honest Nulls by design:** When data supports the null hypothesis or shows selection bias, it is trained to report `VERDICT=HONEST_NULL` rather than fabricating a discovery.
- **Current `Mk4` continual-DPO target:** Zero-hint physical chemistry sign conventions (e.g., Arrhenius $1/T_1 - 1/T_2$ vs. $1/T_2 - 1/T_1$, Nernst) and strict invariant-only `assert` statements (`assert np.all(np.isfinite(...))` rather than guessed numeric windows) are being sharpened in `Mk4`.
- **Specialized format:** Tuned for `<think>...</think>` + structured scientific JSON, not general chitchat or creative writing.

---

## Hardware Requirements & Speed

- **Disk Size:** `2.50 GB` (`Q4_K_M`)
- **Runtime VRAM:** `~3.2–3.8 GB` at `8192` context in Ollama or `llama.cpp`
- **Minimum Hardware:** `6 GB+` VRAM GPU (RTX 2060/3060/4060), Apple Silicon `8 GB+` unified memory, or `16 GB` system RAM for CPU fallback
- **Throughput:** `~150+ tok/s` on cloud CUDA GPUs (A40/RTX 4090); runs comfortably in local single-GPU mode

---

## Quick Start (Ollama)

Download `sciencebot-mk3.Q4_K_M.gguf` and `Modelfile.sciencebot-mk3` into the same directory, then create and run the model:

```bash
ollama create sciencebot-mk3 -f Modelfile.sciencebot-mk3
ollama run sciencebot-mk3
```

### Example Python `/api/chat` Call (with `<think>` Enabled)

```python
import requests

resp = requests.post(
    "http://127.0.0.1:11434/api/chat",
    json={
        "model": "sciencebot-mk3",
        "think": True,
        "stream": False,
        "options": {"temperature": 0.25, "num_ctx": 8192, "num_predict": 3200},
        "messages": [
            {
                "role": "user",
                "content": (
                    "200 pressure readings cluster around 25 kPa with sigma=0.8 kPa, plus 12 spikes at 90 kPa. "
                    "Write a self-contained Python experiment comparing sample std vs 1.4826*MAD and return valid JSON."
                ),
            }
        ],
    },
    timeout=180,
)
msg = resp.json()["message"]
print("=== THINKING ===\n", msg.get("thinking", ""))
print("=== JSON ===\n", msg.get("content", ""))
```

---

## Files in This Repository

| File | Generation | Notes |
| :--- | :--- | :--- |
| **`sciencebot-mk3.Q4_K_M.gguf`** | **Mk3 (Current)** | Full 6-Step Scientific Engine + `<think>`-Contrastive DPO + Field-Data & Catalog suite |
| **`Modelfile.sciencebot-mk3`** | **Mk3 (Current)** | Full Qwen3 ChatML `<think>` template + stop tokens + system prompt |
| `sciencebot-mk2.Q4_K_M.gguf` | Mk2 (Legacy) | Earlier Three-Laws iteration |
| `sciencebot-mk1-v9.Q4_K_M.gguf` | Mk1 / v9 (Legacy) | Initial 5-step workup model |
| `unsloth.Q4_K_M.gguf` | v7 (Legacy) | Early non-thinking SFT+DPO checkpoint |

---

## Links
- **Live Verified Dispatches & Open Problems:** [https://sidequestai.org](https://sidequestai.org)
- **GitHub Repository:** [https://github.com/lamontgreen87-maker/SideQuestAI](https://github.com/lamontgreen87-maker/SideQuestAI)
- **Contact:** [lamontgreen87@gmail.com](mailto:lamontgreen87@gmail.com)

