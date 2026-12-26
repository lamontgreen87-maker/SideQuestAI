"""Newly created PyTorch Policy / Value / Abstain Neural Network (built from scratch)."""

from __future__ import annotations

import torch
import torch.nn as nn

STRATEGIES: tuple[str, ...] = (
    "direct_solve",
    "isolate_radical",
    "square_and_reduce",
    "system_eliminate",
    "reject_impossible",
)
FEATURE_DIM = 8
MAX_CHARS = 160
CHAR_VOCAB = 128


def encode_equation_text(text: str, *, max_len: int = MAX_CHARS) -> list[int]:
    """Encode raw ASCII equation characters into fixed-length token IDs."""
    ids = [min(CHAR_VOCAB - 1, ord(ch)) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def extract_structural_features(equations: list[str] | tuple[str, ...]) -> list[float]:
    """Extract normalized symbolic hazard features for one algebraic state."""
    joined = " ; ".join(equations)
    low = joined.lower()
    has_sqrt = float("sqrt" in low)
    rad_count = float(low.count("sqrt"))
    has_neg_rhs = float("=-" in low.replace(" ", ""))
    eq_count = float(len(equations))
    power_count = float(low.count("^") + low.count("**"))
    denom_count = float("/" in low)
    has_y = float("y" in low)
    len_norm = min(1.0, len(joined) / 80.0)
    return [
        has_sqrt,
        min(1.0, rad_count / 3.0),
        has_neg_rhs,
        min(1.0, eq_count / 4.0),
        min(1.0, power_count / 4.0),
        denom_count,
        has_y,
        len_norm,
    ]


class StarterPolicyValueNet(nn.Module):
    """Fresh small character-encoder + residual policy/value/abstain PyTorch network."""

    def __init__(self, d_model: int = 64, num_strategies: int = len(STRATEGIES)) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(CHAR_VOCAB, d_model, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(d_model + FEATURE_DIM, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(128, num_strategies)
        self.value_head = nn.Linear(128, 1)
        self.abstain_head = nn.Linear(128, 1)

    def forward(self, char_ids: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = (char_ids != 0).float().unsqueeze(-1)
        emb = self.char_emb(char_ids) * mask
        pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        h = self.encoder(torch.cat([pooled, features], dim=-1))
        return self.policy_head(h), torch.sigmoid(self.value_head(h)).squeeze(-1), torch.sigmoid(self.abstain_head(h)).squeeze(-1)

    @torch.no_grad()
    def rank_strategies(self, equations: list[str] | tuple[str, ...]) -> tuple[list[tuple[str, float]], float, float]:
        self.eval()
        ids = torch.tensor([encode_equation_text(" ; ".join(equations))], dtype=torch.long)
        feats = torch.tensor([extract_structural_features(equations)], dtype=torch.float32)
        logits, val, abs_p = self.forward(ids, feats)
        probs = torch.softmax(logits[0], dim=-1).tolist()
        ranked = sorted(zip(STRATEGIES, probs), key=lambda kv: kv[1], reverse=True)
        return ranked, float(val.item()), float(abs_p.item())
