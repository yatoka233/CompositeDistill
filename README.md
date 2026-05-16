# CompositeDistill

Companion code for **Component-Wise Composite Likelihood Distillation for
Censored Time-to-Event Data**.

This repository is meant to make the paper method readable and runnable on
simulation examples. It is not a general-purpose survival analysis package, and
it does not include the restricted OPTN transplant data used in the paper.

## What Problem This Addresses

Many biomedical survival studies have a small target cohort, rare events, and
covariates that are expensive, selectively measured, or available only under a
structured sampling design. In those settings, training is often based on local
comparisons rather than a fully specified global outcome distribution.

Examples include:

- Cox / DeepSurv-style partial likelihood, where each failure is compared with
  the risk set at that time.
- Nested case-control (NCC) training, where each failure is compared with a
  small sampled subset of controls from its risk set.
- Matched NCC training, where controls must also match the case on design
  variables such as donor or center characteristics.

<p align="center">
  <img
    src="docs/figures/paper_figure1_ncc_measurement.png"
    width="620"
    alt="Time-to-event follow-up with risk-set sampling and selective covariate measurement"
  >
</p>

<p align="center">
  <em>Paper Figure 1 illustrates the setting: outcomes are followed over time,
  while detailed covariates may be measured only within selected risk sets.</em>
</p>

Standard knowledge distillation usually assumes globally normalized prediction
probabilities or directly comparable score scales. That assumption is a poor fit
for these locally normalized objectives. In NCC and matched NCC, the stable
learning signal is the relative risk within each comparability set.

## Method In This Repository

CompositeDistill implements the component-wise KL method from the paper. The
method starts from the observation that Cox, NCC, and matched NCC objectives are
locally normalized: each likelihood component $k$ is defined on a comparability
set $I(k)$, such as a full risk set, sampled NCC set, or matched sampled set.

For a possible event-label pattern $y^{(k)}$ in the component's restricted
outcome space $Y^{(k)}$, the student distribution is

$$f_k(y^{(k)};\beta) = \frac{\exp(\sum_{i \in I(k)} y_i^{(k)} s_\beta(X_i))}{Z_k(\beta)}.$$

The teacher gives each target individual a risk score $\tilde{s}(X_i)$. The
same local normalization converts those teacher scores into a component-level
teacher distribution:

$$\tilde f_k(y^{(k)}) = \frac{\exp(\sum_{i \in I(k)} y_i^{(k)} \tilde{s}(X_i))}{\tilde Z_k}.$$

The proposed transfer term is the component-wise KL divergence from the teacher
distribution to the student distribution:

$$D(\tilde f \Vert f_\beta) = \sum_{k=1}^{K} \mathrm{KL}(\tilde f_k \Vert f_k(\cdot;\beta)).$$

The student is trained with the composite objective

$$\ell_\eta(\beta) = \ell(\beta) - \eta D(\tilde f \Vert f_\beta),$$

where $\eta \ge 0$ controls the amount of teacher guidance. In code we minimize
the negative version of this objective. The important point is that the teacher
is matched to the student inside each comparability set, not by forcing the
student to reproduce a globally calibrated risk score.

The paper also gives an equivalent soft-label view: the observed event indicator
inside a component is blended with the teacher-implied marginal event
probability in that same component,

$$\tilde y_i^{(k)} = \frac{1}{1+\eta} y_i^{(k)} + \frac{\eta}{1+\eta} \tilde p_{ik}.$$

This is why the method is useful for data-limited NCC and matched NCC settings:
the student remains anchored to target outcomes while borrowing local
relative-risk information from a source-trained teacher.

The release code separates two choices:

- **Base objective**: Cox, NCC, or matched NCC target-cohort training.
- **Transfer method**: component-wise KL, MSE score distillation, fine-tuning,
  or CoxKL for Cox-compatible comparisons.

The distillation weight `eta` controls how strongly the teacher guides the
student. The main CLI tunes `eta` together with `temperature` by Optuna
cross-validation inside the target fit cohort, while keeping a fit-validation
split only for early stopping. Held-out test data is supplied separately for
final evaluation. Teacher signal can help or hurt depending on source-target
alignment, so `eta` should not be treated as a fixed universal constant.

<p align="center">
  <img
    src="docs/figures/paper_figure6_eta_sensitivity.png"
    width="780"
    alt="Eta sensitivity curves for component-wise KL distillation"
  >
</p>

<p align="center">
  <em>The paper's eta sweep motivates tuning: teacher guidance can help
  substantially, but the useful strength depends on teacher quality.</em>
</p>

Implementation note: Cox, NCC, and matched NCC do not have three unrelated loss
formulas in this code. They share `component_partial_likelihood_loss()` after
the relevant comparability set has been constructed. Cox applies it to the full
risk-set representation; NCC applies it to each sampled case-control risk set;
matched NCC applies it to each matched sampled risk set.

Fine-tuning is included as a baseline. It copies compatible shared network
parameters from a teacher model before target-cohort training. The input layer is
skipped by default, so teacher and student feature sets can differ.

## When This Code Is Relevant

This code is most relevant when:

- You have censored time-to-event data with `time` and `event` columns.
- Your target cohort is small or event-limited.
- You want to train an NCC or matched NCC student from sampled comparability
  sets.
- You have teacher information from a source cohort or source model, and the
  teacher can be evaluated on target individuals.
- You care about local relative-risk information rather than globally calibrated
  event probabilities.

This code is not intended for:

- Publishing or reproducing the restricted OPTN analysis directly.
- A complete production survival modeling pipeline.
- Arbitrary composite likelihoods beyond the Cox/NCC/matched NCC workflows
  implemented here.

## Data Format

The code accepts NumPy arrays, but the examples use a pandas-style table with
one row per individual.

Minimum columns:

| Column | Meaning | Example |
| --- | --- | --- |
| `duration` | observed follow-up time | `12.4` |
| `event` | event indicator, usually `1` for failure and `0` for censored | `1` |
| feature columns | covariates used by the risk model | `X1`, `X2`, ... |

Matched NCC additionally needs matching variables:

| Column | Meaning | Example |
| --- | --- | --- |
| `match_age_group` | example matching stratum | `2` |
| `match_binary` | example matching stratum | `0` |

Example target table:

```text
X1      X2      X3      ...   duration   event   match_age_group   match_binary
0.12   -1.30    0.44          8.7        1       0                 1
-0.33   0.51   -0.20          15.2       0       0                 1
1.04    0.19    0.88          3.1        1       2                 0
```

For array-based use:

```python
X = data[feature_columns].to_numpy()
event = data["event"].to_numpy()
time = data["duration"].to_numpy()
match_values = data[match_columns].to_numpy()  # only for matched NCC
```

For component-wise KL, the teacher must provide one risk score per fit row:

```python
teacher_score_fit = teacher.predict_risk(X_fit)
```

## Data Flow

The workflow separates fitting from external evaluation:

```text
Source cohort                  Target fit cohort                  External test cohort
features, time, event          features, time, event              features, time, event
      |                               |                                  |
      v                               v                                  |
Fit source teacher           Split into train / validation              |
      |                               |                                  |
      v                               v                                  |
Score target fit rows        Stage 1 Optuna CV on fit-train             |
      |                       choose NN / optimizer parameters           |
      |                               |                                  |
      |                               v                                  |
      |                       Stage 2 Optuna CV on fit-train             |
      |                       choose eta and temperature                 |
      |                               |                                  |
      +-------------+-----------------+                                  |
                    v                                                    |
        Fit final ComponentKL student on fit-train                       |
                    |                                                    |
                    v                                                    |
        Use fit-validation for early stopping                            |
                    |                                                    |
                    +-------------------------> evaluate_fit() <---------+
```

The key alignment step is `teacher_score`: the source teacher is evaluated on
the same fit rows that will appear in the student's comparability sets. Optuna
scores candidate hyperparameters by cross-validation inside the fit cohort's
training split. The fit-validation split is reserved for early stopping. The
test cohort is not passed to the fit helper; it is used only in `evaluate_fit()`.

The target-only baseline uses the target stream only. It runs the same stage-1
Optuna search for neural-network and optimizer parameters, skips teacher
scoring and ComponentKL stage 2, and evaluates once on the external test
cohort.

## Install

From this folder:

```bash
conda env create -f environment.yml
conda activate compositedistill
python -m pip install -e .
```

For an existing environment with the dependencies installed, editable install is
optional:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py
```

## Quick Start

Run the main simulated matched NCC teacher-student workflow:

```bash
python scripts/run_teacher_student_simulation.py \
  --objective matched_ncc \
  --n-source 300 \
  --n-target 240 \
  --n-controls 6 \
  --nn-trials 5 \
  --distill-trials 5 \
  --cv-splits 3 \
  --teacher-epochs 1 \
  --student-epochs 1 \
  --output-dir results/matched_ncc_demo
```

The script prints selected neural-network hyperparameters, selected ComponentKL
hyperparameters (`eta` and `temperature`), and held-out test metrics. If
`--output-dir` is supplied, it writes `metrics.json`, `config.json`, and
`summary.json`. See [scripts/README.md](scripts/README.md) for the full CLI
flow, switch matrix, and additional command examples.

Run an NCC version of the same workflow:

```bash
python scripts/run_teacher_student_simulation.py --objective ncc
```

Run the target-only baseline with the same train-CV / validation-early-stop /
test-evaluation protocol:

```bash
python scripts/run_teacher_student_simulation.py \
  --workflow target_only \
  --objective matched_ncc
```

Run the same CLI with fixed hyperparameters instead of Optuna search:

```bash
python scripts/run_teacher_student_simulation.py \
  --tuning fixed \
  --workflow component_kl \
  --objective matched_ncc \
  --hidden-dim 32 \
  --num-layers 2 \
  --eta 2.0 \
  --temperature 1.0
```

## Training Workflows

The public code supports two main student workflows:

- **Target-only student**: train the student from target outcomes only.
- **ComponentKL distillation**: train the student from target outcomes plus
  teacher risk scores evaluated on the same target rows.

The CLI is the shortest way to run the simulation examples. For custom search
ranges, use the Python workflow helpers.

| Hyperparameters | Teacher information | Public entry point | Teacher input |
| --- | --- | --- | --- |
| Fixed | No teacher | `StudentTrainer(..., transfer_method=None)` | None |
| Fixed | Teacher-guided | `StudentTrainer(..., transfer_method=ComponentKL(...))` | `teacher_score`; `teacher_model` for `FineTune` |
| Optuna search | No teacher | `fit_target_only_with_optuna_selection()` | None |
| Optuna search | Teacher-guided | `fit_component_kl_with_optuna_selection()` | `teacher_score` |

All four routes support NCC and matched NCC. Matched NCC additionally requires
`match_values` during fitting and evaluation. The CLI exposes the same choice
with `--tuning fixed|optuna` and `--workflow target_only|component_kl`.

### Target-Only With Fixed Parameters

Use `StudentTrainer` directly when you want to choose the network and optimizer
settings yourself.

```python
from compositedistill import NCCObjective, RiskMLP, StudentTrainer

objective = NCCObjective(n_controls=8)
model = RiskMLP(
    input_dim=X.shape[1],
    hidden_dim=32,
    num_layers=2,
    dropout=0.10,
)

trainer = StudentTrainer(base_objective=objective, transfer_method=None)
history = trainer.fit(
    X_train,
    event_train,
    time_train,
    model=model,
    epochs=50,
    batch_size=16,
    learning_rate=1e-3,
    weight_decay=1e-4,
)
metrics = trainer.evaluate(X_test, event_test, time_test)
```

For matched NCC, use `MatchedNCCObjective(...)` and pass `match_values=...` to
`fit()`. No teacher model or `teacher_score` is needed.

### Target-Only With Optuna Tuning

Use `fit_target_only_with_optuna_selection()` when the target-only baseline
should use the same split protocol as the distillation workflow: Optuna CV
inside the fit cohort's training split and fit-validation only for early
stopping. The test cohort is not passed to the fit helper; evaluate it
explicitly after model selection. The trained student model is stored at
`student_fit.final_trainer.model`.

```python
from compositedistill import (
    NCCObjective,
    NNHyperparameterSpace,
    evaluate_fit,
    fit_target_only_with_optuna_selection,
)

nn_space = NNHyperparameterSpace(
    hidden_dim_range=(16, 128),
    num_layers_range=(1, 3),
    dropout_range=(0.0, 0.30),
    learning_rate_range=(1e-4, 1e-2),
    weight_decay_range=(1e-6, 1e-3),
    batch_size_choices=(8, 16, 32),
)

student_fit = fit_target_only_with_optuna_selection(
    NCCObjective(n_controls=8),
    X_fit,
    event_fit,
    time_fit,
    nn_space=nn_space,
    n_trials=20,
    n_cv_splits=3,
    epochs=100,
    early_stopping_patience=5,
    seed=2026,
)
test_metrics = evaluate_fit(student_fit, X_test, event_test, time_test)

print(student_fit.nn_hyperparameters)
print(test_metrics)
```

The default NN search space is `hidden_dim=(16, 64)`, `num_layers=(1, 3)`,
`dropout=(0.0, 0.3)`, `learning_rate=(1e-4, 1e-2)`,
`weight_decay=(1e-6, 1e-2)`, and `batch_size` in `{8, 16, 32}`.
For matched NCC, replace the objective with `MatchedNCCObjective(...)` and pass
`match_values=match_values_fit` to the fit helper and
`match_values=match_values_test` to `evaluate_fit()`.

### ComponentKL With Fixed Parameters

Use `StudentTrainer` with `ComponentKL` when you want to set `eta`,
`temperature`, and the student network yourself. `teacher_score` must contain
one teacher risk score for each target row.

```python
from compositedistill import ComponentKL, NCCObjective, RiskMLP, StudentTrainer

objective = NCCObjective(n_controls=8)
model = RiskMLP(
    input_dim=X_train.shape[1],
    hidden_dim=32,
    num_layers=2,
    dropout=0.10,
)

trainer = StudentTrainer(
    base_objective=objective,
    transfer_method=ComponentKL(eta=2.0, temperature=1.0),
)
history = trainer.fit(
    X_train,
    event_train,
    time_train,
    teacher_score=teacher_score_train,
    model=model,
    epochs=50,
    batch_size=16,
    learning_rate=1e-3,
    weight_decay=1e-4,
)
metrics = trainer.evaluate(X_test, event_test, time_test)
```

For matched NCC, pass matching variables to both training and evaluation:

```python
trainer.fit(..., match_values=match_values_train)
metrics = trainer.evaluate(..., strata=match_values_test)
```

### ComponentKL With Optuna Tuning

Use `fit_component_kl_with_optuna_selection()` for the paper-style
teacher-student workflow. Stage 1 tunes the student NN/optimizer parameters.
Stage 2 fixes those NN parameters and tunes `eta` and `temperature`. The
returned fit object contains the final fitted student; external test evaluation
is an explicit follow-up step. The trained student model is stored at
`student_fit.final_trainer.model`.

```python
from compositedistill import (
    DistillationHyperparameterSpace,
    NCCObjective,
    NNHyperparameterSpace,
    evaluate_fit,
    fit_component_kl_with_optuna_selection,
)

nn_space = NNHyperparameterSpace(
    hidden_dim_range=(16, 128),
    num_layers_range=(1, 3),
    dropout_range=(0.0, 0.30),
    learning_rate_range=(1e-4, 1e-2),
    weight_decay_range=(1e-6, 1e-3),
    batch_size_choices=(8, 16, 32),
)
distill_space = DistillationHyperparameterSpace(
    eta_range=(0.0, 10.0),
    temperature_range=(0.5, 5.0),
)

student_fit = fit_component_kl_with_optuna_selection(
    NCCObjective(n_controls=8),
    X_fit,
    event_fit,
    time_fit,
    teacher_score=teacher_score_fit,
    nn_space=nn_space,
    distill_space=distill_space,
    nn_trials=20,
    distill_trials=20,
    n_cv_splits=3,
    epochs=100,
    early_stopping_patience=5,
    seed=2026,
)
test_metrics = evaluate_fit(student_fit, X_test, event_test, time_test)

print(student_fit.nn_hyperparameters)
print(student_fit.distillation_hyperparameters)
print(test_metrics)
```

The default distillation search space is `eta=(0.0, 20.0)` and
`temperature=(0.1, 10.0)`. Both teacher and student scores are divided by
`temperature` before local normalization in the ComponentKL loss.
For matched NCC, replace the objective with `MatchedNCCObjective(...)` and pass
`match_values=match_values_fit` to the fit helper and
`match_values=match_values_test` to `evaluate_fit()`.

## Evaluation Metrics

`StudentTrainer.evaluate()` and `evaluate_fit()` report C-index and predictive
deviance from risk scores. When `match_values` or `strata` are supplied, they
also report stratified C-index and stratified predictive deviance.

The paper also reports MeanAUC and IBS. The public metrics are non-stratified:
they depend on the fitted risk score and survival outcome, not on matched NCC
strata. Use `include_time_metrics=True` in Python or `--include-time-metrics`
in the CLI to add `mean_auc` and `integrated_brier_score` to the reported
metrics.

## Examples

The examples are small smoke runs rather than full paper reproductions. Start
with [examples/README.md](examples/README.md) for a short walkthrough.

- [00_ncc_target_only_simulation.py](examples/00_ncc_target_only_simulation.py):
  NCC student trained only from target outcomes. This is the minimal no-teacher
  baseline; use the CLI with `--workflow target_only` for Optuna tuning.
- [01_matched_ncc_target_only_simulation.py](examples/01_matched_ncc_target_only_simulation.py):
  matched NCC target-only baseline with matched evaluation metrics.
- [02_ncc_component_kl_simulation.py](examples/02_ncc_component_kl_simulation.py):
  ComponentKL on sampled NCC comparability sets.
- [03_matched_ncc_component_kl_simulation.py](examples/03_matched_ncc_component_kl_simulation.py):
  ComponentKL on matched NCC comparability sets.
- [04_matched_ncc_compare_transfer_methods.py](examples/04_matched_ncc_compare_transfer_methods.py):
  side-by-side matched NCC comparison of target-only, ComponentKL, MSE
  distillation, and fine-tuning.
- [05_cox_special_case.py](examples/05_cox_special_case.py):
  Cox / DeepSurv-style special case using CoxKL.
- [06 Optuna workflow](examples/06_matched_ncc_teacher_student_optuna.py):
  compact simulated teacher-student flow with two-stage Optuna tuning and
  held-out test metrics.
- [07 Use precomputed teacher scores](examples/07_use_precomputed_teacher_scores.py):
  bring-your-own-teacher workflow showing row-aligned teacher score arrays for
  both fixed and Optuna ComponentKL training.

## Layout

```text
src/compositedistill/
  base_objectives/      # Cox, NCC, matched NCC objectives
  transfer_methods/     # Component KL, MSE distillation, fine-tuning, CoxKL
  sampling/             # NCC and matched NCC comparability-set sampling
  workflows/            # Target-only and teacher-guided student workflows
  models/               # Small MLP risk-score model
  evaluation/           # Lightweight survival and stratified metrics
  simulation/           # Simulated NCC and matched NCC data generators
scripts/                # Reproducible simulation CLI; see scripts/README.md
examples/               # Small runnable examples
tests/                  # Lightweight tests
docs/                   # Method and release notes
```

## Test

```bash
PYTHONPATH=src python -m pytest -q tests
```

## Citation

Citation metadata will be updated before public release.
