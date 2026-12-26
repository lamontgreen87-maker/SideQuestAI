"""Train a brand-new StarterPolicyValueNet from scratch on generated algebraic puzzles."""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

import torch
import torch.nn as nn

from bot.brain_paths import brain_fingerprint, get_ckpt_path, get_hist_path, is_brain_locked
from bot.neural_net import (
    STRATEGIES,
    StarterPolicyValueNet,
    encode_equation_text,
    extract_structural_features,
)

CKPT_PATH = get_ckpt_path()
HIST_PATH = get_hist_path()


def generate_training_samples(count: int = 240, *, seed: int = 42) -> list[tuple[list[str], int, float]]:
    """Build synthetic (equations, strategy_idx, solvability_target) training pairs."""
    rng = random.Random(seed)
    idx_map = {name: i for i, name in enumerate(STRATEGIES)}
    samples: list[tuple[list[str], int, float]] = []

    for _ in range(count):
        kind = rng.choice(["linear_quad", "radical", "coupled", "impossible_rad"])
        if kind == "linear_quad":
            a = rng.randint(1, 9)
            b = rng.randint(2, 12)
            samples.append(([f"x^2 - {a + b}*x + {a * b} = 0"], idx_map["direct_solve"], 1.0))
        elif kind == "radical":
            m = rng.randint(2, 7)
            x0 = rng.randint(2, 15)
            k = m * m - x0
            rhs = m + x0
            sign = f"+ {k}" if k >= 0 else f"- {-k}"
            samples.append(([f"sqrt(x {sign}) + x = {rhs}"], idx_map["isolate_radical"], 1.0))
        elif kind == "coupled":
            a = rng.randint(2, 10)
            b = rng.randint(2, 10)
            samples.append(([f"x + y = {a + b}", f"x * y = {a * b}"], idx_map["system_eliminate"], 1.0))
        else:
            k = rng.randint(1, 9)
            neg = rng.randint(1, 6)
            samples.append(([f"sqrt(x + {k}) = -{neg}"], idx_map["reject_impossible"], 0.0))
    return samples


def train_starter_network(epochs: int = 30, *, lr: float = 5e-3, seed: int = 42, force: bool = False) -> dict[str, Any]:
    """Initialize & train a fresh PyTorch model from zero weights and save checkpoint."""
    ckpt_path = get_ckpt_path()
    hist_path = get_hist_path()
    if is_brain_locked() and not force:
        raise PermissionError(
            f"Brain is locked by CHALLENGER_BRAIN_LOCK=1 (preserving {ckpt_path}). "
            "Container/code updates will run against the existing weights without modifying them."
        )
    torch.manual_seed(seed)
    samples = generate_training_samples(280, seed=seed)
    rng = random.Random(seed)
    rng.shuffle(samples)
    split = int(0.8 * len(samples))
    train_set, val_set = samples[:split], samples[split:]

    net = StarterPolicyValueNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCELoss()

    x_train = torch.tensor([encode_equation_text(" ; ".join(eqs)) for eqs, _, _ in train_set], dtype=torch.long)
    f_train = torch.tensor([extract_structural_features(eqs) for eqs, _, _ in train_set], dtype=torch.float32)
    y_strat = torch.tensor([st for _, st, _ in train_set], dtype=torch.long)
    y_val = torch.tensor([v for _, _, v in train_set], dtype=torch.float32)

    x_val = torch.tensor([encode_equation_text(" ; ".join(eqs)) for eqs, _, _ in val_set], dtype=torch.long)
    f_val = torch.tensor([extract_structural_features(eqs) for eqs, _, _ in val_set], dtype=torch.float32)
    yv_strat = torch.tensor([st for _, st, _ in val_set], dtype=torch.long)

    epoch_logs: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for ep in range(1, max(1, epochs) + 1):
        net.train()
        opt.zero_grad()
        logits, pred_v, pred_abs = net(x_train, f_train)
        loss = ce_loss(logits, y_strat) + 0.5 * bce_loss(pred_v, y_val) + 0.3 * bce_loss(pred_abs, 1.0 - y_val)
        loss.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            v_logits, _, _ = net(x_val, f_val)
            acc = float((v_logits.argmax(dim=-1) == yv_strat).float().mean().item())
        epoch_logs.append({"epoch": float(ep), "loss": round(float(loss.item()), 4), "val_acc": round(acc, 4)})

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "val_acc": epoch_logs[-1]["val_acc"]}, ckpt_path)
    summary = {
        "epochs": epochs,
        "final_loss": epoch_logs[-1]["loss"],
        "val_accuracy": epoch_logs[-1]["val_acc"],
        "checkpoint": str(ckpt_path),
        "brain_sha256": brain_fingerprint(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "history": epoch_logs,
    }
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train StarterPolicyValueNet from scratch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-3)
    args = ap.parse_args()
    out = train_starter_network(epochs=args.epochs, lr=args.lr)
    print(json.dumps(out, indent=2))
