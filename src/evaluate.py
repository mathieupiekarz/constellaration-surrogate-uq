"""Evaluate saved surrogates: accuracy per target, and the two decisions of the study.

Everything that judges a prediction is here, defined once for every script and notebook
(src/train_baseline.py only trains and saves; src/uq_metrics.py judges the uncertainty).

For a candidate shape, an optimiser for the Simple-to-Build QI benchmark needs two answers:
  1. is the shape feasible?  five constraints, combined into the benchmark feasibility score
     (largest normalised violation; 0 = feasible). No shape of the data is feasible, so the study uses
     "near-feasible" = score <= NEAR_FEASIBLE_SCORE, the 10 % best shapes of the baseline subset
     (notebook 02, section 6);
  2. is the shape good?      objective = minimum normalised magnetic gradient scale length (maximise).

Two uses, both from the saved predictions (results/baseline_<split><tag>_predictions.npz), without retraining:

    uv run python src/evaluate.py --report _mlp5x256_wd1e-1_k20  # one run on the TEST set: R2 and RMSE per target,
                                                              # decision criteria; writes ..._metrics.csv
    uv run python src/evaluate.py                             # compare every run on the VALIDATION set
    uv run python src/evaluate.py --pairs mlp5x256_wd1e-1_k20:mlp3x256_k20 --n-boot 2000

Criteria (ensemble mean of each run; MSE in z-scored units, as in the rest of the project):
    mse_12        all 12 targets (the criterion used for the first model selection)
    mse_6         the 6 decision metrics (objective + 5 constraints)
    mse_objective the objective alone                                    -> question 2
    mse_qi_mirror log10 qi and edge mirror ratio, which set the score of 99 % of near-feasible shapes -> question 1
    score_mae     mean |predicted - true| feasibility score, score recomputed from the 5 predicted metrics
    accuracy      share of shapes whose near-feasible label (score <= threshold) is predicted correctly
    false_feasible share of shapes predicted near-feasible that are not (wrongly accepted)
    missed        share of near-feasible shapes predicted not near-feasible (wrongly rejected)
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

OBJECTIVE = "metrics.minimum_normalized_magnetic_gradient_scale_length"
# name: (column, threshold, sense); normalised violation = (x - t) / |t| for "<=", (t - x) / |t| for ">="
CONSTRAINTS = {
    "aspect ratio <= 10": ("metrics.aspect_ratio", 10.0, "<="),
    "|edge iota| / NFP >= 0.25": ("metrics.edge_rotational_transform_over_n_field_periods", 0.25, ">="),
    "log10 qi <= -4": ("metrics.log10_qi", -4.0, "<="),
    "edge mirror ratio <= 0.2": ("metrics.edge_magnetic_mirror_ratio", 0.2, "<="),
    "max elongation <= 5": ("metrics.max_elongation", 5.0, "<="),
}
DECISION_TARGETS = [OBJECTIVE] + [c for c, _, _ in CONSTRAINTS.values()]
Q1_DRIVERS = ["metrics.log10_qi", "metrics.edge_magnetic_mirror_ratio"]
NEAR_FEASIBLE_QUANTILE = 0.10
NEAR_FEASIBLE_SCORE = 0.4818   # 10 % quantile of the score on the baseline subset (notebook 02, section 6)


def violations(d: pd.DataFrame) -> pd.DataFrame:
    """Normalised violation of each constraint (<= 0: satisfied). |edge iota| is used, as in the benchmark."""
    out = {}
    for name, (col, thr, sense) in CONSTRAINTS.items():
        x = d[col].abs() if "rotational_transform" in col else d[col]
        out[name] = (x - thr) / abs(thr) if sense == "<=" else (thr - x) / abs(thr)
    return pd.DataFrame(out, index=d.index)


def feasibility_score(d: pd.DataFrame) -> pd.Series:
    """Benchmark feasibility score: largest normalised violation, clipped at 0 (0 = feasible)."""
    return violations(d).clip(lower=0).max(axis=1)


def decision_criteria(pred_z, y_z, y_mu, y_sd, targets, threshold=NEAR_FEASIBLE_SCORE) -> dict:
    """Decision criteria for one ensemble prediction.

    pred_z, y_z: (n, 12) z-scored ensemble mean and truth; y_mu, y_sd: (12,) training statistics;
    targets: the 12 column names, in the order of the arrays."""
    targets = list(targets)
    col = {t: j for j, t in enumerate(targets)}
    se = (pred_z - y_z) ** 2
    pick = lambda names: se[:, [col[t] for t in names]].mean()
    phys = lambda z: pd.DataFrame(z * y_sd + y_mu, columns=targets)
    s_pred, s_true = feasibility_score(phys(pred_z)).to_numpy(), feasibility_score(phys(y_z)).to_numpy()
    near_pred, near_true = s_pred <= threshold, s_true <= threshold
    return {
        "mse_12": se.mean(),
        "mse_6": pick(DECISION_TARGETS),
        "mse_objective": pick([OBJECTIVE]),
        "mse_qi_mirror": pick(Q1_DRIVERS),
        "score_mae": np.abs(s_pred - s_true).mean(),
        "accuracy": (near_pred == near_true).mean(),
        "false_feasible": (~near_true[near_pred]).mean() if near_pred.any() else np.nan,
        "missed": (~near_pred[near_true]).mean() if near_true.any() else np.nan,
    }


CRITERIA = ["mse_12", "mse_6", "mse_objective", "mse_qi_mirror", "score_mae", "accuracy", "false_feasible", "missed"]
HIGHER_IS_BETTER = {"accuracy"}


def accuracy_table(P: np.ndarray, y_z: np.ndarray, y_sd: np.ndarray, targets: list) -> pd.DataFrame:
    """R2 and RMSE per target of the ensemble mean; P: (networks, n, targets) z-scored, y_z: (n, targets)."""
    mean = P.mean(axis=0)
    rows = []
    for j, t in enumerate(targets):
        err = mean[:, j] - y_z[:, j]
        rows.append({"target": t.replace("metrics.", ""),
                     "rmse_zscored": np.sqrt(np.mean(err**2)),
                     "rmse_physical": np.sqrt(np.mean(err**2)) * y_sd[j],
                     "r2": 1 - np.sum(err**2) / np.sum((y_z[:, j] - y_z[:, j].mean())**2),
                     "rmse_single_member_mean": np.mean([np.sqrt(np.mean((P[m, :, j] - y_z[:, j])**2))
                                                         for m in range(len(P))])})
    return pd.DataFrame(rows)


def report(results: Path, split: str, tag: str, which: str) -> None:
    """Accuracy per target and decision criteria of one run, on the test (default) or validation set."""
    tag = tag if tag.startswith("_") or tag == "" else "_" + tag
    name = f"baseline_{split}{tag}"
    d = np.load(results / f"{name}_predictions.npz")
    key_p, key_y = ("pred_z", "y_true_z") if which == "test" else ("pred_val_z", "y_val_z")
    if key_p not in d.files:
        raise SystemExit(f"{name}: no {which} predictions saved")
    P, y, targets = d[key_p], d[key_y], [str(t) for t in d["targets"]]
    table = accuracy_table(P, y, d["y_sd"], targets)
    crit = decision_criteria(P.mean(axis=0), y, d["y_mu"], d["y_sd"], targets)
    if which == "test":
        table.to_csv(results / f"{name}_metrics.csv", index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(f"=== {name}, {which} set, ensemble of {len(P)} networks ===")
        print(table.to_string(index=False))
    print(f"\nall targets: R2 min {table.r2.min():.4f} | RMSE (z-scored) max {table.rmse_zscored.max():.4f}"
          f"   (paper: R2 > 0.97, RMSE < 0.1 for all metrics)")
    print("decision criteria: " + " | ".join(f"{k} {v:.4f}" for k, v in crit.items()))
    if which == "test":
        print(f"saved {results / f'{name}_metrics.csv'}")


def load_predictions(results: Path, split: str, tag: str, which: str = "test") -> dict:
    """Saved predictions of one run, back in physical units.

    Returns {"targets": 12 column names, "pred": (networks, n, 12) per-network predictions,
    "truth": (n, 12) DataFrame of true values, "index": row index of the shapes in the baseline subset}."""
    tag = tag if tag.startswith("_") or tag == "" else "_" + tag
    d = np.load(results / f"baseline_{split}{tag}_predictions.npz")
    key_p, key_y, key_i = ("pred_z", "y_true_z", "test_index") if which == "test" else ("pred_val_z", "y_val_z", "val_index")
    targets = [str(t) for t in d["targets"]]
    mu, sd = d["y_mu"], d["y_sd"]
    return {"targets": targets, "pred": d[key_p] * sd + mu,
            "truth": pd.DataFrame(d[key_y] * sd + mu, columns=targets, index=d[key_i]), "index": d[key_i]}


# ---------------------------------------------------------------------------------------------------------------
# Decisions with uncertainty (notebook 04): question 1 = near-feasible?, question 2 = which shapes are best?

def network_scores(pred: np.ndarray, targets: list) -> np.ndarray:
    """Feasibility score predicted by every network: pred (networks, n, 12) physical -> (networks, n)."""
    return np.stack([feasibility_score(pd.DataFrame(p, columns=targets)).to_numpy() for p in pred])


def near_feasible_probability(pred: np.ndarray, targets: list, threshold: float = NEAR_FEASIBLE_SCORE) -> np.ndarray:
    """Share of the networks that predict the shape near-feasible (score <= threshold): the ensemble's vote."""
    return (network_scores(pred, targets) <= threshold).mean(axis=0)


def cost_risk_curve(defer_order: np.ndarray, predicted: np.ndarray, truth: np.ndarray) -> pd.DataFrame:
    """Send shapes to the physics code in the given order (most doubtful first) and decide the rest.

    defer_order: indices of all shapes, first to defer first; predicted, truth: boolean labels (near-feasible).
    One row per number m of deferred shapes (0 .. n-1):
      cost            share of shapes sent to the physics code (m / n)
      risk            share of wrong labels among the shapes the surrogate decides alone
      false_feasible  share of the surrogate's 'yes' (among those it decides) that are not near-feasible
      missed          share of the truly near-feasible shapes it decides alone that it labels 'no'"""
    n = len(defer_order)
    p, t = predicted[defer_order], truth[defer_order]
    # counts over the kept shapes order[m:], for every m, as reversed cumulative sums
    rc = lambda x: np.cumsum(x[::-1])[::-1].astype(float)
    kept, wrong = rc(np.ones(n)), rc(p != t)
    yes, wrong_yes = rc(p), rc(p & ~t)
    pos, missed = rc(t), rc(t & ~p)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"cost": np.arange(n) / n, "risk": wrong / kept,
                             "false_feasible": wrong_yes / yes, "missed": missed / pos})


def decision_curves(p_vote: np.ndarray, mean_score: np.ndarray, truth: np.ndarray, seed: int = 0,
                    threshold: float = NEAR_FEASIBLE_SCORE) -> dict:
    """Cost/risk curves of question 1 for one ensemble.

    with uncertainty   label = majority vote (p >= 0.5); defer the most divided votes first (|p - 0.5| small),
                       ties broken by the distance of the mean score to the threshold
    without            label = score of the ensemble mean <= threshold; defer the shapes whose predicted score
                       is closest to the threshold (no use of the disagreement between networks)
    oracle             vote labels; defer exactly the wrong ones first (best possible curve)
    random             vote labels; defer at random (no information)"""
    vote = p_vote >= 0.5
    dist = np.abs(mean_score - threshold)
    by_vote = np.lexsort((dist, np.abs(p_vote - 0.5)))
    rng = np.random.default_rng(seed)
    return {
        "with uncertainty (vote of the networks)": cost_risk_curve(by_vote, vote, truth),
        "without uncertainty (distance to the threshold)": cost_risk_curve(np.argsort(dist), mean_score <= threshold, truth),
        "oracle (defer exactly the errors)": cost_risk_curve(np.argsort(~(vote != truth), kind="stable"), vote, truth),
        "random deferral": cost_risk_curve(rng.permutation(len(truth)), vote, truth),
    }


def cost_for_risk(curve: pd.DataFrame, max_risk: float, column: str = "risk") -> float:
    """Smallest share of shapes to send to the physics code so that the given risk falls to max_risk or below."""
    ok = curve.index[curve[column].fillna(0) <= max_risk]
    return float(curve.loc[ok[0], "cost"]) if len(ok) else np.nan


def pick_best(mu_obj: np.ndarray, sigma_obj: np.ndarray, p_vote: np.ndarray, n: int, min_vote: float = 0.5,
              z: float = 0.0) -> np.ndarray:
    """What an optimiser would keep: among shapes with vote >= min_vote, the n best by mu - z * sigma
    (z = 0: trust the prediction; z = 1.645: prudent, penalise shapes the ensemble is unsure about)."""
    eligible = np.flatnonzero(p_vote >= min_vote)
    return eligible[np.argsort(-(mu_obj[eligible] - z * sigma_obj[eligible]))[:n]]


def pick_report(chosen: np.ndarray, true_obj: np.ndarray, true_near: np.ndarray, n: int) -> dict:
    """True quality of the chosen shapes, against the n truly best near-feasible shapes."""
    ideal = np.argsort(-np.where(true_near, true_obj, -np.inf))[:n]
    ok = chosen[true_near[chosen]]
    return {"chosen": len(chosen),
            "truly near-feasible (%)": 100 * true_near[chosen].mean() if len(chosen) else np.nan,
            "true objective, chosen near-feasible (mean)": true_obj[ok].mean() if len(ok) else np.nan,
            "true objective, ideal (mean)": true_obj[ideal].mean(),
            "found among the true best n (%)": 100 * len(set(chosen) & set(ideal)) / n}


def load_val(path: Path):
    """Ensemble-mean validation prediction of a saved run, or None if the run did not save it."""
    d = np.load(path)
    if "pred_val_z" not in d.files:
        return None
    return dict(pred=d["pred_val_z"].mean(0), y=d["y_val_z"], mu=d["y_mu"], sd=d["y_sd"],
                targets=[str(t) for t in d["targets"]], k=d["pred_val_z"].shape[0])


def rescore(results: Path, split: str, pairs: list[str], n_boot: int, seed: int) -> None:
    runs, skipped = {}, []
    for f in sorted(results.glob(f"baseline_{split}*_predictions.npz")):
        tag = f.name[len(f"baseline_{split}"):-len("_predictions.npz")].lstrip("_") or "(no tag)"
        v = load_val(f)
        (skipped.append(tag) if v is None else runs.__setitem__(tag, v))
    print(f"runs with validation predictions: {len(runs)} | without (cannot be re-scored): {len(skipped)}")

    table = pd.DataFrame({tag: {"K": v["k"], **decision_criteria(v["pred"], v["y"], v["mu"], v["sd"], v["targets"])}
                          for tag, v in runs.items()}).T
    table.index.name = "run"
    table.to_csv(results / f"rescore_decision_{split}_val.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\n=== validation set, ensemble mean of each run ===")
        print(table.to_string())

    # 1) runs repeated with several member seeds (tag ending in _s<k>): mean, std and Welch t-test between groups
    groups = {}
    for tag in runs:
        m = re.fullmatch(r"(.+)_s\d+", tag)
        if m:
            groups.setdefault(m.group(1), []).append(tag)
    groups = {g: t for g, t in groups.items() if len(t) >= 2}
    if len(groups) >= 2:
        print("\n=== seed groups (each run K networks; mean ± std over seeds) ===")
        stats = {g: table.loc[t, CRITERIA].astype(float).agg(["mean", "std", "count"]) for g, t in groups.items()}
        for c in CRITERIA:
            print(f"  {c:15s} " + " | ".join(f"{g}: {s.loc['mean', c]:.4f} ± {s.loc['std', c]:.4f} (n={int(s.loc['count', c])})"
                                            for g, s in stats.items()))
        names = list(groups)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = stats[names[i]], stats[names[j]]
                print(f"\n  {names[i]} - {names[j]}: difference / its standard error (|ratio| > 2: real difference)")
                for c in CRITERIA:
                    diff = a.loc["mean", c] - b.loc["mean", c]
                    se_diff = np.sqrt(a.loc["std", c] ** 2 / a.loc["count", c] + b.loc["std", c] ** 2 / b.loc["count", c])
                    print(f"    {c:15s} {diff:+.4f} / {se_diff:.4f} = {diff / se_diff:+.2f}")

    # 2) paired bootstrap over validation shapes, for single runs (e.g. the K = 20 final models)
    rng = np.random.default_rng(seed)
    for pair in pairs:
        a, b = pair.split(":")
        if a not in runs or b not in runs:
            print(f"\nskip pair {pair}: run not found")
            continue
        va, vb = runs[a], runs[b]
        n = len(va["y"])
        boot = []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)                          # same resampled shapes for both models
            ca = decision_criteria(va["pred"][i], va["y"][i], va["mu"], va["sd"], va["targets"])
            cb = decision_criteria(vb["pred"][i], vb["y"][i], vb["mu"], vb["sd"], vb["targets"])
            boot.append({c: ca[c] - cb[c] for c in CRITERIA})
        boot = pd.DataFrame(boot)
        obs = table.loc[a, CRITERIA].astype(float) - table.loc[b, CRITERIA].astype(float)
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        print(f"\n=== {a} - {b}, paired bootstrap over the {n} validation shapes ({n_boot} resamples) ===")
        for c in CRITERIA:
            better = (obs[c] > 0) == (c in HIGHER_IS_BETTER)
            verdict = "no clear difference" if lo[c] <= 0 <= hi[c] else f"{a if better else b} better"
            print(f"  {c:15s} {obs[c]:+.4f}   95 % interval [{lo[c]:+.4f}, {hi[c]:+.4f}]   {verdict}")
    print(f"\nsaved {results / f'rescore_decision_{split}_val.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", metavar="TAG", help="report one run (e.g. _mlp5x256_wd1e-1_k20) instead of comparing all runs")
    p.add_argument("--set", default="test", choices=["test", "val"], help="with --report: shapes to score")
    p.add_argument("--split", default="RAND")
    p.add_argument("--pairs", nargs="*", default=["mlp5x256_wd1e-1_k20:mlp3x256_k20", "mlp5x256_wd1e-1_k20:mlp6x256_wd2e-1_k20"],
                   help="runs compared by paired bootstrap, as tag_a:tag_b")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = p.parse_args()
    if args.report is not None:
        report(args.results, args.split, args.report, args.set)
    else:
        rescore(args.results, args.split, args.pairs, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
