# constellaration-surrogate-uq

**Can a neural surrogate stand in for the physics code of a stellarator optimiser, and does it know when it
cannot?**

Stellarator design relies on optimisers that evaluate thousands of candidate plasma shapes with an MHD
equilibrium code (VMEC++, minutes per shape). For every candidate, the optimiser needs two answers:

1. **Is the shape feasible?** Does it satisfy the five constraints of the benchmark?
2. **Is it good?** What is the value of the objective, a proxy for how simple the coils can be?

A neural-network surrogate gives both answers in milliseconds, but an optimiser is built to explore shapes it
has never seen, which is where a surrogate is least reliable. A surrogate is only usable if its **uncertainty**
tells the optimiser when to trust it and when to call VMEC++ instead. This project compares
uncertainty-quantification methods on exactly that decision: **how many shapes must still be sent to VMEC++,
and how many wrong decisions does the surrogate make on the others?**

It builds on the open [ConStellaration](https://arxiv.org/abs/2506.19583) dataset and benchmark released by
Proxima Fusion ([dataset](https://huggingface.co/datasets/proxima-fusion/constellaration),
[code](https://github.com/proximafusion/constellaration)).

> **Status (December 2026): work in progress.** The two decisions are answered on a random split of the data;
> out-of-distribution splits and other uncertainty methods (conformal prediction, MC Dropout, NLL) are next.
> Numbers below come from the notebooks, `results/` and `analysis/` in this repository.

## Key result so far

![Cost/risk curve](figures/decision_cost_risk_rand.png)

On a random split (5,349 test shapes, 9.7 % near-feasible), with the reference ensemble of 20 networks
([notebook 04](notebooks/04_decisions_rand.ipynb)):

- **Question 1 (near-feasible?).** Deciding every shape alone, the surrogate gives 2.1 % wrong answers and
  10.8 % of its "yes" are false. Sending to VMEC++ only the shapes on which its 20 networks disagree (7.5 %)
  leaves 0.36 % wrong answers and 2.3 % false "yes".
- **The uncertainty is useful:** to reach 0.5 % wrong answers it needs 37 % fewer VMEC++ calls than a rule that
  ignores it (5.7 % of the shapes instead of 9.0 %). It is still far from ideal: the errors are only 2.1 % of
  the shapes, and it finds only part of them.
- **Question 2 (which shapes are best?).** The 10 best shapes chosen by the surrogate are within 2–4 % of the
  truly best objective. But optimising on the surrogate selects its errors: among its 25 best picks, 20 % are
  not near-feasible. Ranking prudently (μ − 1.645 σ) brings that down to 8 %.

## The problem in one picture

```
shape of the plasma boundary          forward model                      12 metrics
(81 Fourier coefficients + NFP)  ──►  VMEC++ equilibrium + post-processing ──►  (aspect ratio, rotational transform,
                                      (minutes per shape)                     mirror ratio, QI residual, ...)
            │                                                                       ▲
            └──────────────── surrogate: an ensemble of neural networks ────────────┘
                              (milliseconds; trained on ~27k computed shapes)
```

- **Inputs:** the plasma boundary, a 3D surface written as a Fourier series
  $R=\sum r_{\cos}(m,n)\cos(m\theta-N_{fp}n\varphi)$, $Z=\sum z_{\sin}(m,n)\sin(m\theta-N_{fp}n\varphi)$,
  with 81 coefficients that actually vary, plus the number of field periods $N_{fp}$.
- **Outputs:** the 12 metrics of the official forward model (`constellaration/forward_model.py`),
  with $\log_{10}$ applied to the QI residual.
- **Question:** can the surrogate decide feasibility and objective on its own, and does its uncertainty say
  when VMEC++ must be called instead?

## The decision problem

We use the *Simple-to-Build QI* problem of the benchmark: one objective and five constraints, all computed by
the forward model.

| role | metric | requirement |
|---|---|---|
| objective | minimum normalised magnetic gradient scale length $L_{\nabla B}$ | maximise (simpler coils) |
| constraint | aspect ratio $A$ | $\le 10$ |
| constraint | edge rotational transform per field period $\lvert\iota_{edge}\rvert / N_{fp}$ | $\ge 0.25$ |
| constraint | quasi-isodynamicity residual $\log_{10} qi$ | $\le -4$ |
| constraint | edge mirror ratio | $\le 0.2$ |
| constraint | maximum elongation | $\le 5$ |

### What each quantity means

A viable stellarator must confine the plasma (physics), be buildable (coils) and stay compact (cost). Each
quantity guards against one way of failing. Aspect ratio and elongation are pure geometry of the boundary; the
others depend on the magnetic field, which VMEC++ has to compute.

- **Aspect ratio** $A = R_0 / a$ (major over minor radius): a slender torus needs a much larger machine for the
  same plasma volume. $A \le 10$ asks for a device at least as compact as Wendelstein 7-X.
- **Edge rotational transform per field period** $\lvert\iota_{edge}\rvert / N_{fp}$: in a torus, the field
  gradient makes ions and electrons drift vertically in opposite directions; the resulting electric field
  pushes the whole plasma outwards. Twisting the field lines makes a particle alternate between the top and
  the bottom of the cross-section, so the drifts cancel. $\iota$ measures that twist; too little and
  confinement degrades.
- **Quasi-isodynamicity residual** $\log_{10} qi$: particles with a large perpendicular velocity are trapped
  between regions of strong field (magnetic mirrors). In a generic stellarator their drift accumulates bounce
  after bounce until they leave the plasma, including the fusion alpha particles that should heat it. In a
  quasi-isodynamic (QI) field the drift averages to zero over a bounce. $qi$ measures the distance to a perfect
  QI field; $\le 10^{-4}$ is required, the best shape of the data reaches $10^{-3.42}$.
- **Edge mirror ratio** $\Delta = (B_{max} - B_{min}) / (B_{max} + B_{min})$: a QI field needs some variation
  of $B$ to trap particles, but a strong variation needs extreme coils. $\Delta \le 0.2$ means
  $B_{max} / B_{min} \le 1.5$.
- **Maximum elongation** of the cross-sections along the torus: very flat sections need strongly curved coils
  close to the plasma and leave no room for the breeding blanket and the neutron shield.
- **Objective: minimum normalised magnetic gradient scale length** $L_{\nabla B} \approx B / \lvert\nabla B\rvert$,
  normalised by $a / N_{fp}$ and taken at the worst point of the surface: the distance over which the field
  changes. Distant coils can only produce a smooth field, so a large $L_{\nabla B}$ everywhere allows coils far
  from the plasma and less twisted: it is a cheap proxy for coil simplicity.

The thresholds are engineering choices of the benchmark, not laws of physics. They matter here because an
error near a threshold flips a decision: a surrogate that is wrong on $\log_{10} qi$ near −4 accepts a shape
that would lose its alpha particles.

**None of the 26,746 shapes of the paper's baseline subset satisfies all five constraints** (the best
$\log_{10} qi$ is −3.42): the region an optimiser is looking for lies outside the data, so the surrogate *has*
to extrapolate there. The surrogate predicts the 12 metrics of the dataset, as in the paper; the 6 above drive
the decisions.

Since no shape is feasible, we call **near-feasible** the 10 % of shapes with the lowest benchmark feasibility
score (the largest normalised constraint violation): score ≤ 0.4818, 2,675 shapes, which is also the test set
of the FEAS split. Their score is set by $\log_{10} qi$ (75 %) or the edge mirror ratio (24 %): these two
metrics decide 99 % of the feasibility answers ([notebook 02](notebooks/02_dataset_exploration.ipynb),
section 6).

With an uncertainty, the surrogate can answer each question in three ways: *surely yes*, *surely no*, or
*don't know*, in which case VMEC++ is called. For every method we measure the trade-off between the share of
shapes sent to VMEC++ (cost) and the share of wrong decisions among the others (risk), on a random split and on
splits that move towards the feasible region or away from the training data.

## Progress

| step | status |
|---|---|
| Download the dataset, flatten the Fourier matrices, build ML-ready tables | done |
| Shared cleaning and paper-baseline filter (`src/data.py`) | done |
| Exploration: rotational transform, generation methods, failures, targets (notebooks 01, 02) | done |
| OOD splits defined and their distance to the training set measured | done |
| Reproduce the paper's surrogate: ensemble of MLPs (3 × 256, tanh) | done |
| Hyperparameter search, run-to-run noise, final 20-network ensembles ([details](analysis/model_selection.md)) | done |
| Uncertainty metrics on RAND: NLL, 90/95 % coverage, interval width, uncertainty–error correlation | done |
| The two decisions on RAND with uncertainty: cost/risk curve, choice of the best shapes (notebook 04) | done |
| Compare deep ensemble, MC Dropout, conformal prediction (GP optional) on every split | planned |
| Final figures, results and limitations in this README | planned |

## Findings so far (data exploration)

- **182,222 shapes, 158,685 with metrics.** Metrics are missing all-or-nothing: when the forward model
  fails, none of the 12 metrics exists. Failure rate per generation method: NAE initialisations 36.0 %,
  VMEC optimisations 35.8 %, QP initialisations 1.1 %, DESC optimisations ~0 %.
  The surrogate is therefore only ever trained on shapes for which the physics code converged.
- **Four generation methods, four very different shape distributions.** QP and NAE initial guesses use
  only 10 and typically 9 non-zero Fourier coefficients; DESC and VMEC optimisations use all 81.
- **Paper baseline subset:** NFP = 3, DESC or VMEC, 0.05 % tails trimmed per metric. We obtain
  **26,746 shapes vs ~23k reported in the paper.** The gap appears before tail trimming
  (27,050 DESC/VMEC shapes at NFP = 3), with no error flags and almost no duplicates; its cause is unknown.
  Reading "0.05 %" as per end or in total changes the count by 0.6 % only.
- **Consistency checks against the official code:** the stored $A/\iota_{edge}$ equals the aspect ratio
  divided by the *total* edge rotational transform (stored per-period value × $N_{fp}$) on all 158,685 rows,
  to machine precision (max relative error $3\times10^{-16}$).
- **Rotational transform:** 6.4 % of the configurations have a negative $\iota$ (sign = twist direction,
  never changes between axis and edge); in 39 % of them $|\iota|$ decreases from axis to edge.
  Only 35.7 % satisfy $|\iota_{edge}|/N_{fp} \ge 0.25$, from 52 % at NFP = 3 to 15 % at NFP = 4–5.

## Baseline surrogate (RAND split)

Each surrogate is an ensemble of 20 MLPs (tanh, AdamW, early stopping on a validation set), trained on the
paper's baseline subset with a random 80/20 split (19,258 training, 2,139 validation, 5,349 test shapes).
Inputs and targets are z-scored, so an MSE of 1 means "no better than predicting the mean".

| model | architecture | weight decay | validation MSE | test R², 11 metrics | test R², gradient scale length |
|---|---|---|---|---|---|
| paper reproduction (`mlp3x256_k20`) | 3 × 256 | 0 | 0.0508 | 0.936 – 0.990 | 0.757 |
| **A, reference (`mlp5x256_wd1e-1_k20`)** | 5 × 256 | 0.1 | **0.0449** | 0.945 – 0.992 | 0.759 |
| B, comparison (`mlp6x256_wd2e-1_k20`) | 6 × 256 | 0.2 | 0.0457 | 0.943 – 0.993 | 0.756 |

- **A deeper, regularised network is 12 % better than the paper's architecture** on validation, far above the
  measured run-to-run noise (≈ 0.001), and better on 11 of the 12 test metrics (6.5 to 15 % lower RMSE).
- **A and B are statistically indistinguishable** (5 seeds each at $K = 3$: 0.0493 ± 0.0008 vs
  0.0485 ± 0.0010, difference 1.5 standard errors). A is the reference because it is smaller; B was kept
  for the uncertainty study, where it turned out the most over-confident, and is not used further.
- **Re-scored on the decision criteria** (the 6 decision metrics, the feasibility score and the near-feasible
  label, on the validation set; `src/evaluate.py`), A is better than the paper reproduction on log10 qi, the
  mirror ratio and the feasibility score, tied on the objective, and equivalent to B: the choice of A stands.
- **The remaining error is bias, not variance:** fitting $\text{MSE}_K = a + b/K$ gives a floor $a = 0.044$
  for A, so adding networks beyond 20 would not help.
- **We do not reach the paper's reported accuracy** ($R^2 > 0.97$ for every metric). The minimum normalised
  magnetic gradient scale length stays at $R^2 \approx 0.76$ for every architecture tried: it is a minimum over
  the surface, which can jump when its location moves.

How these models were chosen, with every table and every calculation (noise measurement, thresholds,
statistical tests): [`analysis/model_selection.md`](analysis/model_selection.md)
([PDF](analysis/model_selection.pdf)).

## Uncertainty on the RAND split

Does the ensemble know when it is wrong? Each ensemble predicts the mean of its 20 networks and uses their
standard deviation σ as uncertainty. Measured on the 5,349 test shapes ([notebook 03](notebooks/03_uq_rand.ipynb),
`src/uq_metrics.py`):

Means over the 6 decision metrics (objective + 5 constraints):

| K = 20 | paper | A | B |
|---|---|---|---|
| RMSE (z-scored) | 0.221 | **0.205** | 0.206 |
| coverage of the 90 % interval | **0.854** | 0.775 | 0.688 |
| std of (y − μ) / σ (ideal 1) | **1.23** | 1.52 | 1.89 |
| Spearman(σ, \|error\|) | 0.516 | **0.519** | 0.496 |

![Error vs announced uncertainty](figures/uq_rand_error_vs_sigma.png)

- **σ ranks the shapes correctly on average:** the error rises steadily with σ for all three models, so the
  surrogate knows *where* it is likely to be wrong. The ranking is weakest for $\log_{10} qi$ (Spearman 0.36),
  the constraint that decides most feasibility answers.
- **σ is too small:** all ensembles are over-confident, most of all on the objective (coverage 0.66 for A). The
  ensemble only sees the disagreement between its networks, not the error they share; weight decay makes the
  networks agree more than it makes them right, so the more accurate models (A, B) are the less honest.
- **The errors are heavy-tailed:** most errors are smaller than σ, a few are much larger (calibration curves in
  [figures/](figures/uq_rand_calibration.png)), so rescaling σ by a single factor will not be enough everywhere.
- **More networks help the uncertainty, not the prediction:** coverage still rises between 10 (the paper's
  choice) and 20 networks.
- **Next:** the two decisions with this uncertainty (cost/risk curve), recalibration and conformal prediction
  fitted on the validation set, then the same on the out-of-distribution splits.

## Out-of-distribution splits

The paper evaluates its surrogate on a random 80/20 split only. The splits below are ours; for each one we
measure the distance from test shapes to their nearest training shape (standardised Fourier coefficients)
to know *what kind* of shift it is.

| code | train on | test on | type of shift (measured) | test size |
|---|---|---|---|---|
| **RAND** | random 80 % of the baseline subset | remaining 20 % (repeated ~20×) | none: reference | 5,349 |
| **FEAS** | 90 % of the baseline subset furthest from feasibility | 10 % closest to the feasible region (also 5 % and 20 %) | outputs: extreme metrics, familiar shapes | 2,675 |
| **INIT** | baseline subset (DESC + VMEC) | QP / NAE initial guesses, NFP = 3 | outputs: shapes close in input space, different metrics | 41,141 |
| **NFP4** | baseline subset (NFP = 3) | DESC / VMEC shapes with NFP = 4 | relation: same coefficients describe another machine | 22,772 |
| **FAIL** | models trained for RAND | shapes on which the physics code failed, NFP = 3 | inputs: 23 % of them further than 95 % of RAND test shapes | 13,852 |

FAIL has no ground-truth metrics: it is evaluated as a detection task (is the predicted uncertainty higher on
shapes that would crash the real code? AUROC). Each result will be compared with the spread of the RAND
repetitions, with bootstrap confidence intervals.

## Repository layout

```
src/
  download_dataset.py   download the 'default' subset from Hugging Face, build data/processed and data/sample
  data.py               shared cleaning, paper-baseline filter; `python src/data.py` caches the filtered subset
  inspect_parquet.py    inspect parquet files: schema, row counts, missing values, size on disk
  train_baseline.py     train an ensemble of MLPs on the RAND split; saves the ensemble, its predictions and a log
  evaluate.py           constraints, feasibility score and objective; accuracy per target and decision criteria
  uq_metrics.py         score the uncertainty of trained ensembles (coverage, width, NLL, z-std, Spearman, calibration)
notebooks/
  01_iota_exploration.ipynb      rotational transform: shear, A/iota consistency, benchmark constraint
  02_dataset_exploration.ipynb   methods x NFP, failures, baseline subset, targets, inputs, OOD splits
  03_uq_rand.ipynb               calibration of the ensembles on the RAND split (figures in figures/)
  04_decisions_rand.ipynb        the two decisions on the RAND split: objective error, cost/risk, best shapes
analysis/
  model_selection.md    how the baseline surrogate was chosen, with all calculations (also as PDF)
figures/                figures used in this README
models/                 (git-ignored) trained ensembles: weights, architecture, normalisation
results/                metrics (.csv) and training logs (.json) of every run, indexed in results/README.md;
                        predictions (.npz) are git-ignored
data/                   (git-ignored) raw shards, processed table, samples
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.14.

```bash
uv sync                                    # install the locked environment
uv run python src/download_dataset.py      # ~610 MB download, builds data/processed/constellaration.parquet
uv run python src/data.py                  # optional: cache the paper-baseline subset
```

Then open the notebooks in `notebooks/` with the `.venv` kernel. To train the three final surrogates
(about 20 min to 1 h each on a laptop CPU):

```bash
uv run python src/train_baseline.py --n-members 20 --depth 5 --width 256 --weight-decay 1e-1 --tag _mlp5x256_wd1e-1_k20
uv run python src/train_baseline.py --n-members 20 --depth 6 --width 256 --weight-decay 2e-1 --tag _mlp6x256_wd2e-1_k20
uv run python src/train_baseline.py --n-members 20 --tag _mlp3x256_k20
uv run python src/evaluate.py --report _mlp5x256_wd1e-1_k20  # accuracy per target and decision criteria (test set)
uv run python src/evaluate.py                             # compare all runs on the validation set
```

Random operations use fixed seeds: rerunning a command on CPU gives the same numbers.

## Known limitations

- The `method` label is derived from which optimisation-settings column is filled, with priority
  DESC > VMEC > QP > NAE. This is our rule, not the dataset's.
- INIT only contains initial guesses for which the physics code succeeded; with a 36 % failure rate for NAE,
  its test set is biased towards "easy" NAE shapes.
- In NFP4, NFP is constant during training, so the model cannot learn its effect: the split measures how a
  model behaves when the input–output relation changes, not a generalisation in NFP.
- Hyperparameters were searched on depth, width, dropout and weight decay only, about 25 settings on one
  validation set; learning rate, batch size and activation were not tuned.
- The nearest-neighbour distance is a Euclidean distance in 81 dimensions; it says nothing about which
  coefficients matter physically.
- Since no shape satisfies the five constraints, question 1 uses a proxy: *near-feasible* = the 10 % of shapes
  closest to feasibility. Its threshold (0.4818) and the ranking of the binding constraints depend on the
  benchmark's normalisation of the violations.
- The architecture was chosen on the mean error over the 12 metrics, before the study was refocused on the
  6 decision metrics; it was re-checked on the decision criteria afterwards, not re-searched.
- So far the decisions are measured on a random split only, where test shapes resemble training shapes; the
  selections of the best shapes contain 10 to 50 shapes, so their percentages are coarse.

## References

- S. A. Cadena, A. Merlo, et al., *ConStellaration: A dataset of QI-like stellarator plasma boundaries and
  optimization benchmarks*, NeurIPS 2025, [arXiv:2506.19583](https://arxiv.org/abs/2506.19583).
- Dataset: [proxima-fusion/constellaration](https://huggingface.co/datasets/proxima-fusion/constellaration) on Hugging Face.
- Code: [proximafusion/constellaration](https://github.com/proximafusion/constellaration).

## Author

Mathieu Piekarz, engineering student at UTC.
