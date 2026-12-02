"""Train an ensemble of MLPs mapping boundary Fourier coefficients to the 12 metrics, and save it.

This script only trains and saves. Evaluation is done from the saved files by src/evaluate.py (accuracy per
target, decision criteria, comparison of runs) and src/uq_metrics.py (uncertainty).

Protocol (ConStellaration paper, Appendix A.4): paper baseline subset (NFP = 3, DESC/VMEC, 0.05 % tails
trimmed), 20 % held out for testing, targets z-scored with training statistics, ensemble of 10 MLPs with
3 layers of 256 units and tanh activations, mean squared error loss.

Choices not specified by the paper (stated in the README):
  * "3 layers" is read as 3 hidden layers of 256 units;
  * inputs are z-scored with training statistics as well;
  * Adam (AdamW when weight decay > 0), learning rate 1e-3 halved when the validation loss stalls for 10 epochs, batch size 256,
    early stopping on a validation set (10 % of the training set);
  * ensemble members differ only by their random seed (initialisation and batch order), not by the data;
  * optional regularisation against overfitting: weight decay (AdamW) and dropout after each hidden layer.
    Hyperparameters are compared on the VALIDATION score only; the test set is reported, never used to choose.

Outputs:
  models/baseline_<split><tag>.pt                 the trained ensemble: weights of every network, architecture,
                                                  input features and normalisation (everything needed to predict
                                                  on new shapes; git-ignored)
  results/baseline_<split><tag>_predictions.npz   per-network test AND validation predictions (z-scored), truth,
                                                  normalisation of the targets, row indices (git-ignored)
  results/baseline_<split><tag>_training_log.json settings, per-network epochs and time, ensemble train/validation MSE

Usage:
    uv run python src/train_baseline.py                      # RAND split, 10 members
    uv run python src/train_baseline.py --n-members 2 --epochs 20   # quick check
    uv run python src/train_baseline.py --weight-decay 1e-4 --dropout 0.1 --tag _wd1e-4_do0.1
    uv run python src/train_baseline.py --threads 2                   # leave CPU cores free for other work
    uv run python src/train_baseline.py --member-seed 1 --tag _s1     # same data split, other network seeds
    uv run python src/evaluate.py --report _A_final                   # then: accuracy and decision criteria
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import data as D


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, width: int = 256, depth: int = 3, dropout: float = 0.0):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def split_rand(base: pd.DataFrame, seed: int, test_frac: float = 0.2) -> tuple[pd.Index, pd.Index]:
    """Random split, identical to the RAND split of notebook 02 for the same seed."""
    rng = np.random.default_rng(seed)
    test = base.index[rng.permutation(len(base))[: int(test_frac * len(base))]]
    return base.index.difference(test), test


def train_member(X_tr, y_tr, X_val, y_val, seed, epochs, patience, batch_size, lr, schedule="plateau",
                 width=256, depth=3, dropout=0.0, weight_decay=0.0):
    """Train one MLP with early stopping on the validation loss; returns the best model and its history.

    AdamW with weight_decay = 0 is the same algorithm as Adam."""
    torch.manual_seed(seed)
    model = MLP(X_tr.shape[1], y_tr.shape[1], width=width, depth=depth, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10) if schedule == "plateau" else None
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(X_tr), generator=gen).split(batch_size):
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X_val), y_val).item()
        history.append(val)
        if sched is not None:
            sched.step(val)
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def save_ensemble(path: Path, models: list, features: list, x_mu, x_sd, y_mu, y_sd, arch: dict, args) -> None:
    """Save everything needed to rebuild the ensemble and predict on new shapes (see load_ensemble)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": [m.state_dict() for m in models], "arch": arch,
                "features": list(features), "x_mu": x_mu.to_numpy(), "x_sd": x_sd.to_numpy(),
                "targets": list(D.TARGETS), "y_mu": y_mu.to_numpy(), "y_sd": y_sd.to_numpy(),
                "args": {k: str(v) for k, v in vars(args).items()}}, path)


def load_ensemble(path: Path) -> tuple[list, dict]:
    """Rebuild a saved ensemble: returns the networks (in eval mode) and the saved dictionary."""
    ckpt = torch.load(path, weights_only=False)
    models = []
    for sd in ckpt["state_dicts"]:
        m = MLP(**ckpt["arch"])
        m.load_state_dict(sd)
        models.append(m.eval())
    return models, ckpt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="RAND", choices=["RAND"])
    p.add_argument("--n-members", type=int, default=10)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42, help="seed of the data split (RAND) and default network seeds")
    p.add_argument("--member-seed", type=int, default=0,
                   help="changes only the network seeds (initialisation, batch order), not the data split; "
                        "0 reproduces the previous runs")
    p.add_argument("--schedule", default="plateau", choices=["plateau", "none"],
                   help="plateau: halve the learning rate when the validation loss stalls for 10 epochs")
    p.add_argument("--width", type=int, default=256, help="units per hidden layer")
    p.add_argument("--depth", type=int, default=3, help="number of hidden layers")
    p.add_argument("--dropout", type=float, default=0.0, help="dropout rate after each hidden layer (0 = off)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (0 = plain Adam)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads used by PyTorch (0 = PyTorch default)")
    p.add_argument("--tag", default="", help="suffix added to the output file names, e.g. _wd1e-4")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models",
                   help="folder where the trained ensemble is saved")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    name = f"baseline_{args.split}{args.tag}"

    base = D.paper_baseline_subset(D.clean(D.load_processed()))
    train_idx, test_idx = split_rand(base, args.seed)
    rng = np.random.default_rng(args.seed + 1)
    val_idx = train_idx[rng.permutation(len(train_idx))[: int(0.1 * len(train_idx))]]
    fit_idx = train_idx.difference(val_idx)
    print(f"split {args.split}: fit {len(fit_idx)} | validation {len(val_idx)} | test {len(test_idx)}")

    features = D.feature_columns(base.loc[fit_idx])
    x_mu, x_sd = base.loc[fit_idx, features].mean(), base.loc[fit_idx, features].std()
    y_mu, y_sd = base.loc[fit_idx, D.TARGETS].mean(), base.loc[fit_idx, D.TARGETS].std()

    def tensors(idx):
        X = ((base.loc[idx, features] - x_mu) / x_sd).to_numpy(np.float32, copy=True)
        y = ((base.loc[idx, D.TARGETS] - y_mu) / y_sd).to_numpy(np.float32, copy=True)
        return torch.from_numpy(X), torch.from_numpy(y)

    (X_fit, y_fit), (X_val, y_val), (X_te, y_te) = tensors(fit_idx), tensors(val_idx), tensors(test_idx)
    print(f"{len(features)} input features, {len(D.TARGETS)} targets")

    preds, preds_val, preds_fit, log, models = [], [], [], [], []
    for k in range(args.n_members):
        t0 = time.time()
        member_seed = args.seed + 100 + 1000 * args.member_seed + k
        model, hist = train_member(X_fit, y_fit, X_val, y_val, member_seed,
                                   args.epochs, args.patience, args.batch_size, args.lr, args.schedule,
                                   args.width, args.depth, args.dropout, args.weight_decay)
        model.eval()
        models.append(model)
        with torch.no_grad():
            preds.append(model(X_te).numpy())
            preds_val.append(model(X_val).numpy())
            preds_fit.append(model(X_fit).numpy())
        log.append({"member": k, "seed": member_seed, "epochs": len(hist), "best_val_mse": float(min(hist)), "seconds": time.time() - t0})
        print(f"  member {k}: {len(hist)} epochs, best validation MSE {min(hist):.4f}, {time.time() - t0:.0f} s")

    val_mse = float(np.mean((np.mean(preds_val, axis=0) - y_val.numpy())**2))   # ensemble, all targets
    fit_mse = float(np.mean((np.mean(preds_fit, axis=0) - y_fit.numpy())**2))   # same, on the training rows
    P = np.stack(preds)                    # (members, n_test, targets), z-scored
    yt = y_te.numpy()
    sd = y_sd.to_numpy()
    arch = {"n_in": len(features), "n_out": len(D.TARGETS), "width": args.width, "depth": args.depth,
            "dropout": args.dropout}
    save_ensemble(args.models / f"{name}.pt", models, features, x_mu, x_sd, y_mu, y_sd, arch, args)
    np.savez_compressed(args.out / f"{name}_predictions.npz",
                        pred_z=P, y_true_z=yt, y_mu=y_mu.to_numpy(), y_sd=sd,
                        test_index=np.asarray(test_idx), targets=np.array(D.TARGETS),
                        pred_val_z=np.stack(preds_val), y_val_z=y_val.numpy(), val_index=np.asarray(val_idx))
    (args.out / f"{name}_training_log.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "ensemble_train_mse": fit_mse,
         "ensemble_val_mse": val_mse, "members": log}, indent=1))

    print(f"\nensemble MSE (all targets, z-scored): train {fit_mse:.4f} | validation {val_mse:.4f}"
          f" | gap x{val_mse / fit_mse:.1f}   <- compare settings on the validation MSE")
    print(f"saved {args.models / f'{name}.pt'} and {args.out / f'{name}_predictions.npz'}")
    print(f"evaluate with: uv run python src/evaluate.py --report {args.tag}")


if __name__ == "__main__":
    main()
