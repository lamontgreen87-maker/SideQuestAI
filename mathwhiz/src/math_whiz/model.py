"""Custom small math-native PyTorch Transformer Brain (Policy + Value + Abstain).

Encodes canonical AST math tokens (no English vocabulary) together with dry-run
evidence features to score competing hypotheses and estimate branch solvability.
Sized cleanly for CPU training and inference on a 32GB Ryzen SER5.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from math_whiz.investigator import CANDIDATE_FEATURE_DIM, EvidenceHeuristicScorer
from math_whiz.sandbox import NUM_MOVE_TYPES
from math_whiz.state import DEBATE_HISTORY_DIM, EXPERIENCE_FEATURE_DIM, MindDebateOutput
from math_whiz.tokenizer import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE

WHY_TENSION_DIM = 8
MAIN_TRIAD_DIM = 12


class MathWhizNet(nn.Module):
    """Compact Transformer encoder over canonical math tokens + candidate scoring MLP."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        max_seq_len: int = 512,
        num_move_types: int = NUM_MOVE_TYPES,
        feature_dim: int = CANDIDATE_FEATURE_DIM,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)

        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.abstain_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self.move_emb = nn.Embedding(num_move_types, 32)
        self.feat_proj = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(d_model + 32 + 64, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def encode_state(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode [B, T] canonical AST token IDs into [B, d_model] state representation."""
        bsz, seq_len = token_ids.shape
        seq_len = min(seq_len, self.max_seq_len)
        token_ids = token_ids[:, :seq_len]
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)

        pad_mask = token_ids.eq(PAD_ID)
        x = self.token_emb(token_ids) + self.pos_emb(positions)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)

        non_pad = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)
        return pooled

    def forward_state_heads(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (state_repr, value_logit, abstain_logit)."""
        state_repr = self.encode_state(token_ids)
        val_logit = self.value_head(state_repr).squeeze(-1)
        abs_logit = self.abstain_head(state_repr).squeeze(-1)
        return state_repr, val_logit, abs_logit

    def score_batch(
        self,
        state_repr: torch.Tensor,
        move_type_ids: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score [N] candidate moves conditioned on [N, d_model] state representations."""
        m_emb = self.move_emb(move_type_ids)
        f_emb = self.feat_proj(candidate_features)
        combined = torch.cat([state_repr, m_emb, f_emb], dim=-1)
        return self.policy_head(combined).squeeze(-1)

    def param_count(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters())


class MathBrain:
    """Inference wrapper implementing BrainScorer using MathWhizNet + evidence prior."""

    def __init__(
        self,
        net: MathWhizNet | None = None,
        *,
        neural_blend: float = 0.65,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.net = (net or MathWhizNet()).to(self.device)
        self.net.eval()
        self.neural_blend = max(0.0, min(1.0, neural_blend))
        self.heuristic = EvidenceHeuristicScorer()

    def score_candidates(
        self,
        state_tokens: list[int],
        move_type_ids: list[int],
        candidate_features: list[list[float]],
    ) -> tuple[list[float], float, float]:
        """Score candidate hypotheses by blending neural judgment with structural prior."""
        h_scores, h_val, h_abs = self.heuristic.score_candidates(
            state_tokens,
            move_type_ids,
            candidate_features,
        )
        if not candidate_features:
            return [], h_val, h_abs

        with torch.no_grad():
            tok_t = torch.tensor([state_tokens[: self.net.max_seq_len]], dtype=torch.long, device=self.device)
            state_repr, val_logit, abs_logit = self.net.forward_state_heads(tok_t)

            n = len(candidate_features)
            rep_state = state_repr.expand(n, -1)
            move_t = torch.tensor(move_type_ids, dtype=torch.long, device=self.device)
            feat_t = torch.tensor(candidate_features, dtype=torch.float32, device=self.device)

            logits = self.net.score_batch(rep_state, move_t, feat_t)
            probs = torch.sigmoid(logits).cpu().tolist()
            n_val = float(torch.sigmoid(val_logit).item())
            n_abs = float(torch.sigmoid(abs_logit).item())

        w = self.neural_blend
        blended = [
            w * (p - 0.15) + (1.0 - w) * hs
            for p, hs in zip(probs, h_scores)
        ]
        val = w * n_val + (1.0 - w) * h_val
        # Abstain only if BOTH neural and structural prior strongly signal dead end
        abstain = min(h_abs, n_abs) if h_abs < 0.5 else 0.5 * (h_abs + n_abs)
        return blended, val, abstain

    def save(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> Path:
        """Save model weights and architecture metadata to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.net.state_dict(),
            "config": {
                "d_model": self.net.d_model,
                "nhead": self.net.nhead,
                "num_layers": self.net.num_layers,
                "dim_feedforward": self.net.dim_feedforward,
                "max_seq_len": self.net.max_seq_len,
            },
            "neural_blend": self.neural_blend,
            "meta": extra_meta or {},
        }
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> MathBrain:
        """Restore MathBrain checkpoint from disk."""
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        cfg = payload.get("config", payload.get("what_config", {}))
        net = MathWhizNet(
            d_model=int(cfg.get("d_model", 128)),
            nhead=int(cfg.get("nhead", 4)),
            num_layers=int(cfg.get("num_layers", 3)),
            dim_feedforward=int(cfg.get("dim_feedforward", 256)),
            max_seq_len=int(cfg.get("max_seq_len", 512)),
        )
        state = payload.get("state_dict") or payload["what_state_dict"]
        net.load_state_dict(state)
        return cls(
            net=net,
            neural_blend=float(payload.get("neural_blend", 0.65)),
            device=device,
        )


WhatNet = MathWhizNet


class WhomNet(nn.Module):
    """Mind 2 (The Experiencer): models lived trajectory, friction, and trap regret risk."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_whom: int = 64,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: int = 128,
        max_seq_len: int = 512,
        num_move_types: int = NUM_MOVE_TYPES,
        feature_dim: int = CANDIDATE_FEATURE_DIM,
        exp_dim: int = EXPERIENCE_FEATURE_DIM,
    ) -> None:
        super().__init__()
        self.d_whom = d_whom
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_whom, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_seq_len, d_whom)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_whom,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_whom)

        self.exp_proj = nn.Sequential(
            nn.Linear(exp_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
        )
        self.state_fuse = nn.Sequential(
            nn.Linear(d_whom + 32, d_whom),
            nn.GELU(),
            nn.LayerNorm(d_whom),
        )
        self.struggle_head = nn.Sequential(
            nn.Linear(d_whom, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.regret_head = nn.Sequential(
            nn.Linear(d_whom, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self.move_emb = nn.Embedding(num_move_types, 16)
        self.feat_proj = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.GELU(),
        )
        self.safety_head = nn.Sequential(
            nn.Linear(d_whom + 16 + 32 + 32, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward_experience(
        self,
        token_ids: torch.Tensor,
        exp_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (whom_repr, exp_embed, struggle_logit, regret_logit)."""
        bsz, seq_len = token_ids.shape
        seq_len = min(seq_len, self.max_seq_len)
        token_ids = token_ids[:, :seq_len]
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)

        pad_mask = token_ids.eq(PAD_ID)
        x = self.token_emb(token_ids) + self.pos_emb(positions)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)
        non_pad = (~pad_mask).unsqueeze(-1).float()
        tok_pooled = (x * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)

        exp_embed = self.exp_proj(exp_features)
        whom_repr = self.state_fuse(torch.cat([tok_pooled, exp_embed], dim=-1))
        struggle_logit = self.struggle_head(whom_repr).squeeze(-1)
        regret_logit = self.regret_head(whom_repr).squeeze(-1)
        return whom_repr, exp_embed, struggle_logit, regret_logit

    def score_safety_batch(
        self,
        whom_repr: torch.Tensor,
        exp_embed: torch.Tensor,
        move_type_ids: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        """Predict felt soundness/safety logits for [N] candidate moves."""
        combined = torch.cat(
            [
                whom_repr,
                exp_embed,
                self.move_emb(move_type_ids),
                self.feat_proj(candidate_features),
            ],
            dim=-1,
        )
        return self.safety_head(combined).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_why_tension_tensor(
    p_what: torch.Tensor,
    p_whom: torch.Tensor,
    what_val: torch.Tensor,
    whom_regret: torch.Tensor,
    candidate_features: torch.Tensor,
) -> torch.Tensor:
    """Construct the 8-D cross-perspective tension tensor watched by WhyNet."""
    diff = p_what - p_whom
    c_drop = candidate_features[:, 2]
    hazard = torch.maximum(candidate_features[:, 9], candidate_features[:, 10])
    return torch.stack(
        [
            p_what,
            p_whom,
            torch.abs(diff),
            diff,
            what_val,
            1.0 - whom_regret,
            c_drop,
            hazard,
        ],
        dim=-1,
    )


class WhyNet(nn.Module):
    """Mind 3 (The Witness / Why): audits causal soundness, invariants, and hidden doubt."""

    def __init__(
        self,
        *,
        d_what: int = 128,
        d_whom: int = 64,
        tension_dim: int = WHY_TENSION_DIM,
        feature_dim: int = CANDIDATE_FEATURE_DIM,
        d_why: int = 96,
    ) -> None:
        super().__init__()
        self.d_what = d_what
        self.d_whom = d_whom
        self.tension_dim = tension_dim
        self.d_why = d_why

        self.what_proj = nn.Sequential(nn.Linear(d_what, 48), nn.GELU())
        self.whom_proj = nn.Sequential(nn.Linear(d_whom, 48), nn.GELU())
        self.tension_proj = nn.Sequential(nn.Linear(tension_dim, 32), nn.GELU())
        self.cand_proj = nn.Sequential(nn.Linear(feature_dim, 32), nn.GELU())

        self.observer_core = nn.Sequential(
            nn.Linear(48 + 48 + 32 + 32, d_why),
            nn.GELU(),
            nn.LayerNorm(d_why),
            nn.Linear(d_why, d_why),
            nn.GELU(),
        )
        self.verdict_head = nn.Linear(d_why, 1)
        self.doubt_head = nn.Linear(d_why, 1)
        self.abstain_head = nn.Linear(d_why, 1)

    def forward(
        self,
        what_repr: torch.Tensor,
        whom_repr: torch.Tensor,
        tension_features: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (why_repr, why_verdict_logit, causal_doubt_prob, why_abstain_logit)."""
        fused = torch.cat(
            [
                self.what_proj(what_repr),
                self.whom_proj(whom_repr),
                self.tension_proj(tension_features),
                self.cand_proj(candidate_features),
            ],
            dim=-1,
        )
        why_repr = self.observer_core(fused)
        why_verdict_logit = self.verdict_head(why_repr).squeeze(-1)
        causal_doubt = torch.sigmoid(self.doubt_head(why_repr).squeeze(-1))
        why_abstain_logit = self.abstain_head(why_repr).squeeze(-1)
        return why_repr, why_verdict_logit, causal_doubt, why_abstain_logit

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_main_triad_tensor(
    p_self: torch.Tensor,
    p_what: torch.Tensor,
    p_whom: torch.Tensor,
    p_why: torch.Tensor,
    what_val: torch.Tensor,
    whom_regret: torch.Tensor,
    whom_struggle: torch.Tensor,
    why_doubt: torch.Tensor,
) -> torch.Tensor:
    """Build the 12-D dual-perspective summary vector (Self vs What/Whom/Why) for MainNet."""
    triad_mean = (p_what + p_whom + p_why) / 3.0
    return torch.stack(
        [
            p_self,
            p_what,
            p_whom,
            p_why,
            torch.abs(p_self - triad_mean),
            torch.abs(p_what - p_whom),
            torch.abs(p_what - p_why),
            torch.abs(p_whom - p_why),
            what_val,
            1.0 - whom_regret,
            whom_struggle,
            why_doubt,
        ],
        dim=-1,
    )


class MainNet(nn.Module):
    """Mind 4 (The Main Mind): forms its own conclusion, tracks the 3-mind debate, and compares both."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = 512,
        num_move_types: int = NUM_MOVE_TYPES,
        d_what: int = 128,
        d_whom: int = 64,
        d_why: int = 96,
        d_self: int = 64,
        triad_dim: int = MAIN_TRIAD_DIM,
        debate_hist_dim: int = DEBATE_HISTORY_DIM,
        feature_dim: int = CANDIDATE_FEATURE_DIM,
        d_main: int = 96,
        nhead: int = 4,
    ) -> None:
        super().__init__()
        self.d_what = d_what
        self.d_whom = d_whom
        self.d_why = d_why
        self.d_self = d_self
        self.d_main = d_main
        self.nhead = nhead
        self.max_seq_len = max_seq_len

        # Perspective 1: Main Mind's own independent problem + fact evaluator
        self.self_tok_emb = nn.Embedding(vocab_size, d_self, padding_idx=PAD_ID)
        self.self_pos_emb = nn.Embedding(max_seq_len, d_self)
        self_layer = nn.TransformerEncoderLayer(
            d_model=d_self,
            nhead=4,
            dim_feedforward=d_self * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_encoder = nn.TransformerEncoder(self_layer, num_layers=1, enable_nested_tensor=False)
        self.self_norm = nn.LayerNorm(d_self)
        self.self_move_emb = nn.Embedding(num_move_types, 16)
        self.self_feat_proj = nn.Sequential(nn.Linear(feature_dim, 32), nn.GELU())
        self.self_cand_core = nn.Sequential(
            nn.Linear(d_self + 16 + 32, d_self),
            nn.GELU(),
            nn.LayerNorm(d_self),
        )
        self.self_cand_head = nn.Linear(d_self, 1)
        self.self_conf_head = nn.Linear(d_self, 1)

        # Perspective 2 Comparator: tracks 3-mind debate + ledger and compares Self vs Debate
        self.self_in = nn.Sequential(nn.Linear(d_self, 28), nn.GELU())
        self.what_in = nn.Sequential(nn.Linear(d_what, 24), nn.GELU())
        self.whom_in = nn.Sequential(nn.Linear(d_whom, 20), nn.GELU())
        self.why_in = nn.Sequential(nn.Linear(d_why, 24), nn.GELU())
        self.hist_in = nn.Sequential(nn.Linear(debate_hist_dim, 16), nn.GELU())
        self.triad_in = nn.Sequential(nn.Linear(triad_dim, 24), nn.GELU())
        self.cand_in = nn.Sequential(nn.Linear(feature_dim, 20), nn.GELU())

        self.point_proj = nn.Sequential(
            nn.Linear(28 + 24 + 20 + 24 + 16 + 24 + 20, d_main),
            nn.GELU(),
            nn.LayerNorm(d_main),
        )
        # Cross-candidate attention lets MainNet compare all logic points simultaneously
        self.cross_point_attn = nn.TransformerEncoderLayer(
            d_model=d_main,
            nhead=nhead,
            dim_feedforward=d_main * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_norm = nn.LayerNorm(d_main)
        self.conclusion_head = nn.Linear(d_main, 1)
        self.trust_head = nn.Linear(d_main, 3)  # weight across [What, Whom, Why] inside Debate
        self.dual_head = nn.Linear(d_main, 2)   # compare Perspective 1 (Self) vs Perspective 2 (Debate)
        self.confidence_head = nn.Linear(d_main, 1)
        self.urgency_head = nn.Linear(d_main, 1)

    def forward_self_state(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Process Main Mind's independent problem representation and confidence before debate."""
        bsz, seq_len = token_ids.shape
        seq_len = min(seq_len, self.max_seq_len)
        token_ids = token_ids[:, :seq_len]
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)

        pad_mask = token_ids.eq(PAD_ID)
        x = self.self_tok_emb(token_ids) + self.self_pos_emb(positions)
        x = self.self_encoder(x, src_key_padding_mask=pad_mask)
        x = self.self_norm(x)
        non_pad = (~pad_mask).unsqueeze(-1).float()
        state_repr = (x * non_pad).sum(dim=1) / non_pad.sum(dim=1).clamp(min=1.0)
        self_conf = torch.sigmoid(self.self_conf_head(state_repr).squeeze(-1))
        return state_repr, self_conf

    def score_self_candidates(
        self,
        self_state_repr: torch.Tensor,
        move_type_ids: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Perspective 1 (Main Mind's own independent score per candidate logic point)."""
        pt = self.self_cand_core(
            torch.cat(
                [
                    self_state_repr,
                    self.self_move_emb(move_type_ids),
                    self.self_feat_proj(candidate_features),
                ],
                dim=-1,
            )
        )
        return pt, self.self_cand_head(pt).squeeze(-1)

    def compare_two_perspectives(
        self,
        self_point_repr: torch.Tensor,
        what_repr: torch.Tensor,
        whom_repr: torch.Tensor,
        why_repr: torch.Tensor,
        debate_hist: torch.Tensor,
        triad_features: torch.Tensor,
        candidate_features: torch.Tensor,
        point_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compare Self Conclusion vs Tracked 3-Mind Debate over [G, N] points."""
        pts = torch.cat(
            [
                self.self_in(self_point_repr),
                self.what_in(what_repr),
                self.whom_in(whom_repr),
                self.why_in(why_repr),
                self.hist_in(debate_hist),
                self.triad_in(triad_features),
                self.cand_in(candidate_features),
            ],
            dim=-1,
        )
        h = self.point_proj(pts)
        h = self.cross_point_attn(h, src_key_padding_mask=point_mask)
        h = self.out_norm(h)

        final_logits = self.conclusion_head(h).squeeze(-1)
        triad_trust = torch.softmax(self.trust_head(h), dim=-1)
        dual_gate = torch.softmax(self.dual_head(h), dim=-1)

        if point_mask is not None:
            valid = (~point_mask).unsqueeze(-1).float()
            pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)

        conclusion_conf = torch.sigmoid(self.confidence_head(pooled).squeeze(-1))
        branch_urgency = torch.sigmoid(self.urgency_head(pooled).squeeze(-1))
        return final_logits, triad_trust, dual_gate, conclusion_conf, branch_urgency

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SubgoalDecoder(nn.Module):
    """Lightweight ground-up GRU AST decoder proposing novel substitutions from What state repr."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_what: int = 128,
        d_hidden: int = 96,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_what = d_what
        self.d_hidden = d_hidden
        self.tok_emb = nn.Embedding(vocab_size, d_hidden)
        self.ctx_proj = nn.Sequential(nn.Linear(d_what, d_hidden), nn.Tanh())
        self.gru = nn.GRU(d_hidden, d_hidden, batch_first=True)
        self.out_proj = nn.Linear(d_hidden, vocab_size)

    def forward(self, state_repr: torch.Tensor, target_in: torch.Tensor) -> torch.Tensor:
        """Compute teacher-forced AST token logits [B, L, V] from [B, d_what] and [B, L]."""
        h0 = self.ctx_proj(state_repr).unsqueeze(0)
        emb = self.tok_emb(target_in)
        out, _ = self.gru(emb, h0)
        return self.out_proj(out)

    @torch.no_grad()
    def beam_propose(
        self,
        state_repr: torch.Tensor,
        *,
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
        max_len: int = 16,
        top_k: int = 2,
    ) -> list[list[int]]:
        """Decode top_k canonical AST subgoal sequences from a [1, d_what] state representation."""
        h0 = self.ctx_proj(state_repr).unsqueeze(0)
        beams: list[tuple[float, list[int], torch.Tensor, bool]] = [(0.0, [bos_id], h0, False)]
        for _ in range(max_len - 1):
            next_beams: list[tuple[float, list[int], torch.Tensor, bool]] = []
            for score, seq, h_cur, done in beams:
                if done:
                    next_beams.append((score, seq, h_cur, True))
                    continue
                inp = torch.tensor([[seq[-1]]], dtype=torch.long, device=state_repr.device)
                emb = self.tok_emb(inp)
                out, h_nxt = self.gru(emb, h_cur)
                logp = torch.log_softmax(self.out_proj(out[0, 0]), dim=-1)
                vals, idxs = torch.topk(logp, k=min(top_k + 2, self.vocab_size))
                for v, ix in zip(vals.tolist(), idxs.tolist()):
                    if len(seq) == 1 and ix == eos_id:
                        continue
                    next_beams.append((score + float(v), seq + [ix], h_nxt, ix == eos_id))
            next_beams.sort(key=lambda b: b[0], reverse=True)
            beams = next_beams[: max(2, top_k * 2)]
            if all(b[3] for b in beams):
                break
        return [b[1] for b in beams[:top_k]]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class FourMindBrain:
    """4-Mind Architecture: Main Mind's Own Conclusion compared with Tracked 3-Mind Debate (What, Whom, Why)."""

    def __init__(
        self,
        *,
        what_net: MathWhizNet | None = None,
        whom_net: WhomNet | None = None,
        why_net: WhyNet | None = None,
        main_net: MainNet | None = None,
        subgoal_net: SubgoalDecoder | None = None,
        neural_blend: float = 0.65,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.what_net = (what_net or MathWhizNet()).to(self.device)
        self.whom_net = (whom_net or WhomNet(max_seq_len=self.what_net.max_seq_len)).to(self.device)
        self.why_net = (
            why_net or WhyNet(d_what=self.what_net.d_model, d_whom=self.whom_net.d_whom)
        ).to(self.device)
        self.main_net = (
            main_net
            or MainNet(
                max_seq_len=self.what_net.max_seq_len,
                d_what=self.what_net.d_model,
                d_whom=self.whom_net.d_whom,
                d_why=self.why_net.d_why,
            )
        ).to(self.device)
        self.subgoal_net = (
            subgoal_net or SubgoalDecoder(d_what=self.what_net.d_model)
        ).to(self.device)
        self.what_net.eval()
        self.whom_net.eval()
        self.why_net.eval()
        self.main_net.eval()
        self.subgoal_net.eval()
        self.neural_blend = max(0.0, min(1.0, neural_blend))
        self.heuristic = EvidenceHeuristicScorer()

    def param_count(self) -> int:
        return (
            self.what_net.param_count()
            + self.whom_net.param_count()
            + self.why_net.param_count()
            + self.main_net.param_count()
            + self.subgoal_net.param_count()
        )

    @torch.no_grad()
    def propose_subgoals(self, state_tokens: list[int], *, top_k: int = 2) -> list[list[int]]:
        """Propose canonical AST substitution subgoals conditioned on encoded math state."""
        if not state_tokens or self.neural_blend <= 0.05:
            return []
        tok_t = torch.tensor(
            [state_tokens[: self.what_net.max_seq_len]],
            dtype=torch.long,
            device=self.device,
        )
        state_repr = self.what_net.encode_state(tok_t)
        return self.subgoal_net.beam_propose(state_repr, top_k=top_k)

    def debate_candidates(
        self,
        state_tokens: list[int],
        move_type_ids: list[int],
        candidate_features: list[list[float]],
        experience_features: list[float] | None = None,
        debate_history: list[float] | None = None,
    ) -> MindDebateOutput:
        """Process Main's own conclusion, watch tracked What/Whom/Why debate, and compare both perspectives."""
        h_scores, h_val, h_abs = self.heuristic.score_candidates(
            state_tokens,
            move_type_ids,
            candidate_features,
        )
        if not candidate_features:
            return MindDebateOutput(
                scores=[],
                value=h_val,
                abstain_prob=h_abs,
                self_probs=[],
                debate_probs=[],
                what_probs=[],
                whom_probs=[],
                why_probs=[],
                main_probs=[],
                trust_weights=(0.34, 0.33, 0.33),
                dual_weights=(0.5, 0.5),
                self_top_idx=0,
                debate_top_idx=0,
                what_top_idx=0,
                whom_top_idx=0,
                why_top_idx=0,
                neural_top_idx=0,
                final_top_idx=0,
                disagreement=0.0,
                self_vs_debate_gap=0.0,
                conflict_alert=0.0,
                whom_struggle=0.5,
                whom_regret=0.0,
                conclusion_confidence=0.0,
                branch_urgency=0.0,
                override_occurred=False,
            )

        exp_vec = (
            list(experience_features[:EXPERIENCE_FEATURE_DIM])
            if experience_features is not None
            else [0.0] * EXPERIENCE_FEATURE_DIM
        )
        if len(exp_vec) < EXPERIENCE_FEATURE_DIM:
            exp_vec.extend([0.0] * (EXPERIENCE_FEATURE_DIM - len(exp_vec)))

        hist_vec = (
            list(debate_history[:DEBATE_HISTORY_DIM])
            if debate_history is not None
            else [0.0] * DEBATE_HISTORY_DIM
        )
        if len(hist_vec) < DEBATE_HISTORY_DIM:
            hist_vec.extend([0.0] * (DEBATE_HISTORY_DIM - len(hist_vec)))

        with torch.no_grad():
            n = len(candidate_features)
            tok_t = torch.tensor(
                [state_tokens[: self.what_net.max_seq_len]],
                dtype=torch.long,
                device=self.device,
            )
            exp_t = torch.tensor([exp_vec], dtype=torch.float32, device=self.device)
            hist_t = torch.tensor([hist_vec], dtype=torch.float32, device=self.device).expand(n, -1)
            move_t = torch.tensor(move_type_ids, dtype=torch.long, device=self.device)
            feat_t = torch.tensor(candidate_features, dtype=torch.float32, device=self.device)

            # Perspective 1: Main Mind processes its OWN conclusion independently before watching debate
            self_state_repr, self_conf_t = self.main_net.forward_self_state(tok_t)
            self_pt_repr, self_logits = self.main_net.score_self_candidates(
                self_state_repr.expand(n, -1),
                move_t,
                feat_t,
            )
            p_self = torch.sigmoid(self_logits)
            self_conf = float(self_conf_t.item())

            # Perspective 2 (The 3 Debating Minds): What (Actor), Whom (Experiencer), Why (Witness)
            what_repr, what_val_logit, what_abs_logit = self.what_net.forward_state_heads(tok_t)
            rep_what = what_repr.expand(n, -1)
            what_logits = self.what_net.score_batch(rep_what, move_t, feat_t)
            p_what = torch.sigmoid(what_logits)
            what_val_vec = torch.sigmoid(what_val_logit).expand(n)
            n_val = float(what_val_vec[0].item())
            what_abs = float(torch.sigmoid(what_abs_logit).item())

            whom_repr, exp_embed, struggle_logit, regret_logit = self.whom_net.forward_experience(tok_t, exp_t)
            rep_whom = whom_repr.expand(n, -1)
            rep_exp = exp_embed.expand(n, -1)
            whom_logits = self.whom_net.score_safety_batch(rep_whom, rep_exp, move_t, feat_t)
            p_whom = torch.sigmoid(whom_logits)
            struggle_vec = torch.sigmoid(struggle_logit).expand(n)
            regret_vec = torch.sigmoid(regret_logit).expand(n)
            struggle = float(struggle_vec[0].item())
            regret = float(regret_vec[0].item())

            tension_t = build_why_tension_tensor(
                p_what,
                p_whom,
                what_val_vec,
                regret_vec,
                feat_t,
            )
            why_repr, why_logits, causal_doubt_t, why_abs_t = self.why_net(
                rep_what,
                rep_whom,
                tension_t,
                feat_t,
            )
            p_why = torch.sigmoid(why_logits)

            # Main Mind tracks the debate ledger and compares Perspective 1 (Self) vs Perspective 2 (Debate)
            triad_t = build_main_triad_tensor(
                p_self,
                p_what,
                p_whom,
                p_why,
                what_val_vec,
                regret_vec,
                struggle_vec,
                causal_doubt_t,
            )
            final_logits_b, trust_w_b, dual_gate_b, conf_b, urgency_b = self.main_net.compare_two_perspectives(
                self_pt_repr.unsqueeze(0),
                rep_what.unsqueeze(0),
                rep_whom.unsqueeze(0),
                why_repr.unsqueeze(0),
                hist_t.unsqueeze(0),
                triad_t.unsqueeze(0),
                feat_t.unsqueeze(0),
            )
            p_reconciled = torch.sigmoid(final_logits_b.squeeze(0))
            trust_w = trust_w_b.squeeze(0)
            dual_gate = dual_gate_b.squeeze(0)

            stacked_debate = torch.stack([p_what, p_whom, p_why], dim=-1)
            p_debate = (trust_w * stacked_debate).sum(dim=-1)
            dual_mix = dual_gate[:, 0] * p_self + dual_gate[:, 1] * p_debate
            concluded_probs = 0.5 * p_reconciled + 0.5 * dual_mix

            self_probs_l = p_self.cpu().tolist()
            debate_probs_l = p_debate.cpu().tolist()
            what_probs_l = p_what.cpu().tolist()
            whom_probs_l = p_whom.cpu().tolist()
            why_probs_l = p_why.cpu().tolist()
            main_probs_l = p_reconciled.cpu().tolist()
            concluded_l = concluded_probs.cpu().tolist()
            trust_l = trust_w.cpu().tolist()
            dual_l = dual_gate.cpu().tolist()
            doubt_l = causal_doubt_t.cpu().tolist()
            why_abs_l = torch.sigmoid(why_abs_t).cpu().tolist()
            conf_val = float(conf_b.item())
            urgency_val = float(urgency_b.item())

        w = self.neural_blend
        scores = [
            w * (cp - 0.05) + (1.0 - w) * hs
            for cp, hs in zip(concluded_l, h_scores)
        ]

        self_top = max(range(n), key=lambda i: self_probs_l[i])
        debate_top = max(range(n), key=lambda i: debate_probs_l[i])
        what_top = max(range(n), key=lambda i: what_probs_l[i])
        whom_top = max(range(n), key=lambda i: whom_probs_l[i])
        why_top = max(range(n), key=lambda i: why_probs_l[i])
        neural_top = max(range(n), key=lambda i: concluded_l[i])
        final_top = max(range(n), key=lambda i: scores[i])

        tw = trust_l[neural_top]
        dw = dual_l[neural_top]
        disagree_triad = max(
            abs(what_probs_l[neural_top] - whom_probs_l[neural_top]),
            abs(what_probs_l[neural_top] - why_probs_l[neural_top]),
            abs(whom_probs_l[neural_top] - why_probs_l[neural_top]),
            abs(what_probs_l[what_top] - whom_probs_l[what_top]),
        )
        self_vs_debate_gap = max(
            abs(self_probs_l[neural_top] - debate_probs_l[neural_top]),
            abs(self_probs_l[self_top] - debate_probs_l[self_top]),
        )
        why_abs = float(why_abs_l[neural_top])
        n_abs = max(what_abs, 0.5 * (regret + why_abs))
        n_val_debated = 0.35 * self_conf + 0.30 * n_val + 0.20 * (1.0 - 0.5 * (struggle + regret)) + 0.15 * conf_val
        val = w * n_val_debated + (1.0 - w) * h_val
        abstain = min(h_abs, n_abs) if h_abs < 0.5 else 0.5 * (h_abs + n_abs)

        return MindDebateOutput(
            scores=scores,
            value=val,
            abstain_prob=abstain,
            self_probs=[float(x) for x in self_probs_l],
            debate_probs=[float(x) for x in debate_probs_l],
            what_probs=[float(x) for x in what_probs_l],
            whom_probs=[float(x) for x in whom_probs_l],
            why_probs=[float(x) for x in why_probs_l],
            main_probs=[float(x) for x in main_probs_l],
            trust_weights=(float(tw[0]), float(tw[1]), float(tw[2])),
            dual_weights=(float(dw[0]), float(dw[1])),
            self_top_idx=self_top,
            debate_top_idx=debate_top,
            what_top_idx=what_top,
            whom_top_idx=whom_top,
            why_top_idx=why_top,
            neural_top_idx=neural_top,
            final_top_idx=final_top,
            disagreement=float(disagree_triad),
            self_vs_debate_gap=float(self_vs_debate_gap),
            conflict_alert=float(max(doubt_l[neural_top], urgency_val, self_vs_debate_gap)),
            whom_struggle=struggle,
            whom_regret=regret,
            conclusion_confidence=conf_val,
            branch_urgency=urgency_val,
            override_occurred=(final_top != what_top or self_top != debate_top),
        )

    def score_candidates(
        self,
        state_tokens: list[int],
        move_type_ids: list[int],
        candidate_features: list[list[float]],
    ) -> tuple[list[float], float, float]:
        """BrainScorer protocol entrypoint executing all 4 minds with default experience context."""
        res = self.debate_candidates(
            state_tokens,
            move_type_ids,
            candidate_features,
            experience_features=None,
            debate_history=None,
        )
        return res.scores, res.value, res.abstain_prob

    def save(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> Path:
        """Atomically save all 4 Mind networks and architecture config to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "four_mind_v2",
            "what_state_dict": self.what_net.state_dict(),
            "whom_state_dict": self.whom_net.state_dict(),
            "why_state_dict": self.why_net.state_dict(),
            "main_state_dict": self.main_net.state_dict(),
            "subgoal_state_dict": self.subgoal_net.state_dict(),
            "what_config": {
                "d_model": self.what_net.d_model,
                "nhead": self.what_net.nhead,
                "num_layers": self.what_net.num_layers,
                "dim_feedforward": self.what_net.dim_feedforward,
                "max_seq_len": self.what_net.max_seq_len,
            },
            "whom_config": {
                "d_whom": self.whom_net.d_whom,
                "nhead": self.whom_net.nhead,
                "num_layers": self.whom_net.num_layers,
                "dim_feedforward": self.whom_net.dim_feedforward,
                "max_seq_len": self.whom_net.max_seq_len,
            },
            "why_config": {
                "d_what": self.why_net.d_what,
                "d_whom": self.why_net.d_whom,
                "d_why": self.why_net.d_why,
            },
            "main_config": {
                "max_seq_len": self.main_net.max_seq_len,
                "d_what": self.main_net.d_what,
                "d_whom": self.main_net.d_whom,
                "d_why": self.main_net.d_why,
                "d_self": self.main_net.d_self,
                "d_main": self.main_net.d_main,
                "nhead": self.main_net.nhead,
            },
            "subgoal_config": {
                "d_what": self.subgoal_net.d_what,
                "d_hidden": self.subgoal_net.d_hidden,
            },
            "neural_blend": self.neural_blend,
            "meta": extra_meta or {},
        }
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> FourMindBrain:
        """Load four_mind_v2, or seamlessly upgrade four_mind_v1 / tri_mind_v1 / legacy checkpoints."""
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        fmt = payload.get("format")
        subgoal_net: SubgoalDecoder | None = None
        if fmt in ("four_mind_v2", "four_mind_v1", "tri_mind_v1"):
            wc = payload.get("what_config", {})
            mc = payload.get("whom_config", {})
            yc = payload.get("why_config", {})
            what_net = MathWhizNet(
                d_model=int(wc.get("d_model", 128)),
                nhead=int(wc.get("nhead", 4)),
                num_layers=int(wc.get("num_layers", 3)),
                dim_feedforward=int(wc.get("dim_feedforward", 256)),
                max_seq_len=int(wc.get("max_seq_len", 512)),
            )
            whom_net = WhomNet(
                d_whom=int(mc.get("d_whom", 64)),
                nhead=int(mc.get("nhead", 4)),
                num_layers=int(mc.get("num_layers", 1)),
                dim_feedforward=int(mc.get("dim_feedforward", 128)),
                max_seq_len=int(mc.get("max_seq_len", 512)),
            )
            why_net = WhyNet(
                d_what=int(yc.get("d_what", what_net.d_model)),
                d_whom=int(yc.get("d_whom", whom_net.d_whom)),
                d_why=int(yc.get("d_why", 96)),
            )
            what_net.load_state_dict(payload["what_state_dict"])
            whom_net.load_state_dict(payload["whom_state_dict"])
            why_net.load_state_dict(payload["why_state_dict"], strict=(fmt in ("four_mind_v2", "four_mind_v1")))

            ec = payload.get("main_config", {})
            main_net = MainNet(
                max_seq_len=int(ec.get("max_seq_len", what_net.max_seq_len)),
                d_what=int(ec.get("d_what", what_net.d_model)),
                d_whom=int(ec.get("d_whom", whom_net.d_whom)),
                d_why=int(ec.get("d_why", why_net.d_why)),
                d_self=int(ec.get("d_self", 64)),
                d_main=int(ec.get("d_main", 96)),
                nhead=int(ec.get("nhead", 4)),
            )
            if fmt == "four_mind_v2" and "main_state_dict" in payload:
                main_net.load_state_dict(payload["main_state_dict"])
            sc = payload.get("subgoal_config", {})
            subgoal_net = SubgoalDecoder(
                d_what=int(sc.get("d_what", what_net.d_model)),
                d_hidden=int(sc.get("d_hidden", 96)),
            )
            if "subgoal_state_dict" in payload:
                subgoal_net.load_state_dict(payload["subgoal_state_dict"])
        else:
            cfg = payload.get("config", {})
            what_net = MathWhizNet(
                d_model=int(cfg.get("d_model", 128)),
                nhead=int(cfg.get("nhead", 4)),
                num_layers=int(cfg.get("num_layers", 3)),
                dim_feedforward=int(cfg.get("dim_feedforward", 256)),
                max_seq_len=int(cfg.get("max_seq_len", 512)),
            )
            what_net.load_state_dict(payload["state_dict"])
            whom_net = WhomNet(max_seq_len=what_net.max_seq_len)
            why_net = WhyNet(d_what=what_net.d_model, d_whom=whom_net.d_whom)
            main_net = MainNet(
                max_seq_len=what_net.max_seq_len,
                d_what=what_net.d_model,
                d_whom=whom_net.d_whom,
                d_why=why_net.d_why,
            )

        return cls(
            what_net=what_net,
            whom_net=whom_net,
            why_net=why_net,
            main_net=main_net,
            subgoal_net=subgoal_net,
            neural_blend=float(payload.get("neural_blend", 0.65)),
            device=device,
        )


TriMindBrain = FourMindBrain
