"""Train the search network to copy the teacher's choices (knowledge distillation).

Usage:
    python train.py --data data/synthetic.npz --out checkpoints/search_model.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from features import FEATURES, N_FEATURES
from model import FrontierScorer, masked_logits

CONFIDENCE_FALLBACK = 0.6   # below this, the robot would ask Gemini instead


def evaluate(model, X, mask, y):
    model.eval()
    with torch.no_grad():
        logits = masked_logits(model(X), mask)
        loss = F.cross_entropy(logits, y).item()
        probs = logits.softmax(-1)
        top_p, pred = probs.max(-1)
        acc = (pred == y).float().mean().item()
        unsure = (top_p < CONFIDENCE_FALLBACK).float().mean().item()
    return loss, acc, unsure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic.npz")
    ap.add_argument("--out", default="checkpoints/search_model.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    d = np.load(args.data)
    assert list(d["features"]) == FEATURES, "feature list differs from features.py"
    X = torch.from_numpy(d["X"])
    mask = torch.from_numpy(d["mask"])
    y = torch.from_numpy(d["y"])

    # split by decision: 80% train, 10% validation, 10% test
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(args.seed))
    n_tr, n_va = int(0.8 * len(y)), int(0.1 * len(y))
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]

    # normalisation from real (unpadded) training rows only
    rows = X[tr][mask[tr]]
    mean, std = rows.mean(0), rows.std(0).clamp_min(1e-6)

    model = FrontierScorer(N_FEATURES, mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val, best_state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        for b in range(0, len(perm), args.batch):
            j = perm[b:b + args.batch]
            loss = F.cross_entropy(masked_logits(model(X[j]), mask[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_loss, val_acc, _ = evaluate(model, X[va], mask[va], y[va])
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  val loss {val_loss:.3f}  val agreement {val_acc:.1%}")

    model.load_state_dict(best_state)
    test_loss, test_acc, unsure = evaluate(model, X[te], mask[te], y[te])

    # baseline: nearest frontier (no AI) on the same test decisions
    dist = X[te][..., FEATURES.index("dist_m")].masked_fill(~mask[te], float("inf"))
    nearest_acc = (dist.argmin(-1) == y[te]).float().mean().item()
    chance = (1.0 / mask[te].sum(-1).float()).mean().item()

    print("\nTest set (decisions never seen in training):")
    print(f"  agreement with teacher       {test_acc:.1%}")
    print(f"  nearest-frontier baseline    {nearest_acc:.1%}")
    print(f"  random choice                {chance:.1%}")
    print(f"  would ask Gemini (p < {CONFIDENCE_FALLBACK})  {unsure:.1%} of decisions")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "features": FEATURES}, args.out)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
