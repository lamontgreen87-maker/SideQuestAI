"""Tests for Conjecture Novelty Audit & Blind MiniF2F / PutnamBench Discovery Ablation."""

from __future__ import annotations

from pathlib import Path

from math_whiz.cli import main as cli_main
from math_whiz.discovery_audit import audit_conjecture_novelty, load_blind_audit_suite
from math_whiz.lean_kernel import get_lean_status
from math_whiz.lean_prover import prove_lean_theorem
from math_whiz.memory import ExperienceStore


def test_conjecture_novelty_audit_and_blind_suite_loader(tmp_path: Path, capsys) -> None:
    """Novelty audit collapses repeated templates cleanly and blind suite loads all tiers."""
    db_path = tmp_path / "audit.db"
    store = ExperienceStore(db_path)

    # Insert 3 trivial clones of |a+b|<=|a|+|b| (Pass 1) and 1 asymmetric quadratic (Pass 2)
    variants = [
        ("THM::1", "llm_proposer:test", "abs_add_le", "import Mathlib.Tactic\n\ntheorem t1 (x y : ℝ) : abs(x + y) <= abs x + abs y := by sorry"),
        ("THM::2", "llm_proposer:test", "abs_add_le", "import Mathlib.Tactic\n\ntheorem t2 (a b : ℝ) : |a + b| ≤ |a| + |b| := by sorry"),
        ("THM::3", "llm_proposer:test", "abs_add_le", "import Mathlib.Tactic\n\ntheorem t3 (u v : Real) : abs (u + v) ≤ abs u + abs v := by sorry"),
        ("THM::4", "llm_proposer:test", "llm_prop_1", "import Mathlib.Tactic\n\ntheorem t4 (a b : ℝ) : 6 * a * b ≤ a ^ 2 + 9 * b ^ 2 := by sorry"),
    ]
    for sig, src, tac, tgt in variants:
        rid = store.enqueue_stage8_target(
            signature=sig,
            title=sig,
            track="putnam_algebra",
            domain="algebra_ineq",
            difficulty=3,
            statement=sig,
            lean_target=tgt,
            is_external_open=False,
            source=src,
        )
        store.update_stage8_target(rid, status="PROVED", winning_tactic=tac)

    nov = audit_conjecture_novelty(store)
    assert nov["llm_proved"] == 4
    assert nov["llm_distinct_math_families"] == 2
    assert nov["pass1_heuristic_wins"] == 3
    assert nov["pass2_neural_wins"] == 1
    assert nov["llm_pass2_wins"] == 1

    items = load_blind_audit_suite()
    assert len(items) == 16
    tiers = {it["tier"] for it in items}
    assert {"minif2f_easy", "minif2f_med", "minif2f_hard", "putnam"} <= tiers
    assert all(it["name"].startswith("blind_") for it in items)

    assert cli_main(["--db", str(db_path), "discovery-audit", "--novelty-only"]) == 0
    out = capsys.readouterr().out
    assert "Stage 8 Conjecture Novelty" in out
    assert "2 distinct families" in out


def test_pass2_ablation_skips_pass1_heuristics() -> None:
    """When allow_pass1_heuristics=False, Pass 1 tactics must not run and only proposer handles proving."""
    assert get_lean_status(refresh=True)["mathlib_available"] is True

    class _NoopProposer:
        def propose_tactics(self, header, *, retrieved_lemmas=(), retrieved_proofs=(), prior_error=None):
            return ()

    # Easily solved by Pass 1, MUST fail under Pass-2 ablation with an empty proposer
    r_abl = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem abl_simple (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by sorry",
        proposer=_NoopProposer(),
        timeout_s=30.0,
        record_memory=False,
        allow_pass1_heuristics=False,
    )
    assert r_abl.proved is False

    class _MockProposer:
        def propose_tactics(self, header, *, retrieved_lemmas=(), retrieved_proofs=(), prior_error=None):
            return (("llm_ablation_sos", "  nlinarith [sq_nonneg (a - b)]"),)

    r_pass2 = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem abl_simple (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by sorry",
        proposer=_MockProposer(),
        timeout_s=30.0,
        record_memory=False,
        allow_pass1_heuristics=False,
    )
    assert r_pass2.proved is True
    assert r_pass2.winning_label == "llm_ablation_sos"


def test_best_first_proof_tree_search_solves_multistep_goal() -> None:
    """BFS Pass 2 must branch on real Lean 4 `trace_state` transitions across >=2 steps."""
    seen_states: list[str] = []

    class _BfsProposer:
        def propose_tactics(self, header, *, retrieved_lemmas=(), retrieved_proofs=(), prior_error=None):
            return ()

        def propose_next_steps(self, header, state_txt, prefix_tactics=(), *, retrieved_lemmas=(), retrieved_proofs=()):
            seen_states.append(state_txt)
            if not prefix_tactics:
                # Emit one failing branch + one state-advancing `intro h`
                return (
                    ("dead_end", "  exact absurd rfl (by decide)"),
                    ("step_intro", "  intro h"),
                )
            if len(prefix_tactics) == 1:
                assert "h :" in state_txt and "⊢" in state_txt
                return (("step_rw", "  rw [← h]"),)
            return (("step_ring", "  ring"),)

    res = prove_lean_theorem(
        "import Mathlib.Tactic\n\ntheorem bfs_two_step (a b : ℝ) : (a + b = 7) → a ^ 2 - b ^ 2 = 7 * (a - b) := by sorry",
        proposer=_BfsProposer(),
        timeout_s=45.0,
        record_memory=False,
        allow_pass1_heuristics=False,
    )
    assert res.proved is True, f"BFS failed: {res.error_summary}"
    assert str(res.winning_label or "").startswith("bfs_d3_")
    assert "intro h" in str(res.winning_tactic or "")
    assert "rw [← h]" in str(res.winning_tactic or "")
    assert len(seen_states) >= 3


def test_runpod_openai_proposer_compat_and_fallback(monkeypatch) -> None:
    """Proposer falls back to local LLM when Runpod key is absent, and parses fenced/dict/Runpod JSON when keyed."""
    import json
    from math_whiz.lean_prover import OpenAICompatTacticProposer, _extract_json_object

    monkeypatch.setenv("MATH_WHIZ_LLM_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MATH_WHIZ_LLM_MODEL", "mathwhiz-distill:1.5b")
    monkeypatch.setenv("MATH_WHIZ_PROVER_URL", "https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1")
    monkeypatch.setenv("MATH_WHIZ_PROVER_MODEL", "glm-5.3")
    monkeypatch.delenv("MATH_WHIZ_PROVER_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.delenv("MATH_WHIZ_LLM_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Without API key, falls back to local Ollama rather than hammering Runpod with 401s
    fb = OpenAICompatTacticProposer()
    assert fb.is_configured is True
    assert fb.base_url == "http://127.0.0.1:11434/v1"
    assert fb.model == "mathwhiz-distill:1.5b"
    assert "b1dd8hy2hqo1nb" in fb.pending_remote_provider or "glm-5.3" in fb.pending_remote_provider

    # Explicit un-keyed Runpod URL refuses unauthenticated calls
    unkeyed = OpenAICompatTacticProposer(
        base_url="https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1",
        model="glm-5.3",
        api_key="",
    )
    assert unkeyed.is_configured is False

    # With RUNPOD_API_KEY, configures Runpod GLM-5.3 with remote timeout/reasoning settings
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_dummy")
    rp = OpenAICompatTacticProposer()
    assert rp.is_configured is True
    assert rp.base_url == "https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1"
    assert rp.model == "glm-5.3"
    assert rp.timeout_s >= 60.0
    assert rp.reasoning_effort == "low"

    # Extract JSON even with Lean `{a : ℝ}` braces in prose and fenced blocks
    messy = 'Note {a : ℝ} is arbitrary:\n```json\n{"tactics": [{"label": "a", "code": "nlinarith"}, "  sorry", "  ring"]}\n```'
    parsed = _extract_json_object(messy)
    assert parsed is not None and len(parsed["tactics"]) == 3

    monkeypatch.setattr(rp, "_call_chat", lambda *a, **kw: messy)
    props = rp.propose_tactics("theorem t (a : ℝ) : a ^ 2 ≥ 0 := by sorry")
    assert props == (("llm_prop_1", "  nlinarith"), ("llm_prop_3", "  ring"))

    # Next-step BFS supports dict items & skips `sorry`
    monkeypatch.setattr(
        rp,
        "_call_chat",
        lambda *a, **kw: json.dumps({"steps": [{"step": "intro h"}, "sorry", "  linarith"]}),
    )
    steps = rp.propose_next_steps("theorem t : True := by sorry", "⊢ True")
    assert steps == (("bfs_step_1", "  intro h"), ("bfs_step_3", "  linarith"))

    # Verify _call_chat sends Runpod OpenAI params and retries without optional extras on HTTP 400
    import io, urllib.error, urllib.request
    sent_payloads: list[dict] = []

    def _fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        sent_payloads.append(body)
        if len(sent_payloads) == 1:
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b""))
        resp_body = json.dumps({"choices": [{"message": {"content": "{\"tactics\":[\"  ring\"]}"}}], "cost": 0.0005})
        class _Resp:
            def __enter__(self_r): return self_r
            def __exit__(self_r, *a): pass
            def read(self_r): return resp_body.encode("utf-8")
        return _Resp()

    rp_http = OpenAICompatTacticProposer()
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out_txt = rp_http._call_chat("sys", "usr")
    assert len(sent_payloads) == 2
    assert sent_payloads[0].get("response_format") == {"type": "json_object"}
    assert sent_payloads[0].get("reasoning_effort") == "low"
    assert sent_payloads[0]["max_tokens"] >= 4096
    assert "response_format" not in sent_payloads[1]
    assert "reasoning_effort" not in sent_payloads[1]
    assert rp_http.last_cost == 0.0005
    assert "ring" in out_txt


def test_full_mathlib_index_per_state_rag_and_extended_competition_parsers(tmp_path: Path, monkeypatch) -> None:
    """Verify full Mathlib indexing with namespace/signatures, per-state RAG, Physics schedule, and ProofNet/FC."""
    import json

    from math_whiz.competition_loader import (
        _normalize_formal_conjecture_file,
        _normalize_proofnet_entry,
        extract_competition_candidates,
    )
    from math_whiz.engine import EngineCoordinator
    from math_whiz.grad_mathlib import MathlibLemmaIndex
    from math_whiz.lean_prover import _retrieve_goal_lemmas
    from math_whiz.memory import ExperienceStore

    # 1. MathlibLemmaIndex scans arbitrary folders (>45 files, full namespace qualification, FTS5 cache)
    ws = tmp_path / "ws"
    m_sub = ws / ".lake" / "packages" / "mathlib" / "Mathlib" / "Algebra" / "Order"
    m_sub.mkdir(parents=True)
    for i in range(52):
        body = (
            f"namespace CustomNS{i}\n"
            f"theorem extra_lemma_{i} (CustomMetricBound : ℝ → ℝ) (x : ℝ) (hx : 0 ≤ x) : 0 ≤ CustomMetricBound x + {i} := by positivity\n"
            f"end CustomNS{i}\n"
            if i == 51
            else f"theorem filler_{i} : True := trivial\n"
        )
        (m_sub / f"File_{i:02d}.lean").write_text(body, encoding="utf-8")

    idx = MathlibLemmaIndex(workspace_dir=ws)
    hits = idx.retrieve(["CustomNS51", "extra_lemma_51"], limit=4)
    assert any(h.name == "CustomNS51.extra_lemma_51" and "0 ≤ CustomMetricBound" in h.signature for h in hits)
    hints = idx.retrieve_hints(["extra_lemma_51"], limit=2)
    assert any("CustomNS51.extra_lemma_51 :" in ln for ln in hints)

    # Cached reload works cleanly from SQLite
    idx_cached = MathlibLemmaIndex(workspace_dir=ws)
    hits2 = idx_cached.retrieve(["extra_lemma_51"], limit=2)
    assert hits2 and hits2[0].name == "CustomNS51.extra_lemma_51"

    # Per-state RAG injects live goal-state symbols even when absent from theorem header
    state_hints = _retrieve_goal_lemmas(
        "theorem t (x : ℝ) : 0 ≤ x := by sorry",
        cur_state="⊢ 0 ≤ CustomMetricBound x",
        include_signatures=True,
        workspace_dir=ws,
    )
    assert any("extra_lemma_51" in sh for sh in state_hints)

    # 2. ProofNet & FormalConjectures normalizers
    pn_parsed = _normalize_proofnet_entry(
        {
            "name": "Artin_2_2_9",
            "header": "import Mathlib\n\nopen Subgroup",
            "formal_statement": "theorem Artin_2_2_9 (n : ℕ) : n = n := sorry",
            "informal_stmt": "Prove reflexivity",
        }
    )
    assert pn_parsed is not None
    assert pn_parsed[0] == "Artin_2_2_9"
    assert pn_parsed[1].endswith(":= by sorry")

    fc_raw = (
        "module\npublic import FormalConjecturesUtil\n@[expose] public section\nnamespace Erdos1\n"
        "set_option linter.style.palomar false in\n"
        "@[category research solved, AMS 5]\ntheorem erdos_1 (n : ℕ) : n = n := by\n  sorry\n"
        "end Erdos1\n"
    )
    fc_parsed = _normalize_formal_conjecture_file(fc_raw, "1")
    assert fc_parsed is not None and fc_parsed[0] == "erdos_1"
    assert "FormalConjecturesUtil" not in fc_parsed[1]
    assert "@[category" not in fc_parsed[1]
    assert fc_parsed[1].endswith(":= by sorry")

    cache = tmp_path / "comp_cache"
    (cache / "proofnet").mkdir(parents=True)
    (cache / "proofnet" / "proofnet_lean4.jsonl").write_text(
        json.dumps(
            {
                "name": "Pugh_1_1",
                "header": "import Mathlib",
                "formal_statement": "theorem Pugh_1_1 (x : ℝ) : x = x := sorry",
                "informal_stmt": "Reflexivity",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (cache / "formal_conjectures" / "FormalConjectures" / "ErdosProblems").mkdir(parents=True)
    (cache / "formal_conjectures" / "FormalConjectures" / "ErdosProblems" / "1.lean").write_text(fc_raw, encoding="utf-8")
    ext_cands = extract_competition_candidates(cache, repos=("proofnet", "formal_conjectures"))
    assert {c["repo"] for c in ext_cands} == {"proofnet", "formal_conjectures"}

    # 3. Physics mode scheduled on cycle % 8 == 7 + stage8_empty_streak backs off stage8_drill after 0/0
    db_eng = tmp_path / "eng_phys.db"
    st = ExperienceStore(db_eng)
    for r in ("r1", "r2", "r3", "stage3_grad"):
        st.update_curriculum_tier(r, tier=5, streak=3, pass_rate=1.0)
    monkeypatch.setattr(
        st,
        "get_stats",
        lambda: {"mathlib_proved": 30, "frontier_lean4": 12, "frontier_domains": 5},
    )
    monkeypatch.setattr(
        st,
        "get_between_lesson_summary",
        lambda: {
            "r1_verified": 10, "r1_traps": 2, "r1_unsolved": 0,
            "r2_proved": 6, "r2_refuted": 1, "r3_proved": 4, "r3_refuted": 0,
            "grad_proved": 6, "grad_refuted": 1, "frontier_new": 6,
            "lean4_new": 12, "mathlib_new": 8, "traces_pos": 40,
            "traces_neg": 10, "contrast_alt_traces": 30, "trap_traces": 6,
        },
    )
    eng = EngineCoordinator(db_path=db_eng, checkpoints_dir=tmp_path / "ckpts", auto_pilot=False, parallel_workers=1)
    assert eng._choose_curriculum_mode(st, cycle_idx=0)[0] == "stage8_drill"
    assert eng._choose_curriculum_mode(st, cycle_idx=7)[0] == "physics"
    eng._stage8_empty_streak = 2
    assert eng._choose_curriculum_mode(st, cycle_idx=4)[0] != "stage8_drill"
