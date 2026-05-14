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
student. It should be selected on target validation data because teacher signal
can help or hurt depending on source-target alignment.

<p align="center">
  <img
    src="docs/figures/paper_figure6_eta_sensitivity.png"
    width="780"
    alt="Eta sensitivity curves for component-wise KL distillation"
  >
</p>

<p align="center">
  <em>The paper's eta sweep shows the intended validation problem: teacher
  guidance can help substantially, but the useful strength depends on teacher
  quality.</em>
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

For component-wise KL, the teacher must provide one risk score per target row:

```python
teacher_score = teacher.predict_risk(X)
```

## Data Flow

The workflow has two streams that meet only when training the student:

```text
Source cohort                         Target cohort
features, time, event                 features, time, event, match variables
      |                                      |
      v                                      v
Fit source teacher                  Split target train / validation / test
      |                                      |
      v                                      v
Score the target rows               Build target comparability sets
      |                              Cox, NCC, or matched NCC
      |                                      |
      +--------------------+-----------------+
                           v
               Train ComponentKL students
                 over candidate eta values
                           |
                           v
             Select eta on target validation
                           |
                           v
             Refit on target train + validation
                           |
                           v
              Report held-out target test metrics
```

The key alignment step is `teacher_score`: the source teacher is evaluated on
the same target rows that will appear in the student's comparability sets. For
matched NCC, validation selection uses stratified predictive deviance by
default.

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
  --eta-values 0,0.5,1,2 \
  --teacher-epochs 1 \
  --student-epochs 1 \
  --output-dir results/matched_ncc_demo
```

The script prints the validation sweep, selected `eta`, and held-out test
metrics. If `--output-dir` is supplied, it also writes `metrics.json`.

Run an NCC version of the same workflow:

```bash
python scripts/run_teacher_student_simulation.py --objective ncc
```

## Examples

The examples are small smoke runs rather than full paper reproductions. Start
with [examples/README.md](examples/README.md) for a short walkthrough.

- [00_ncc_target_only_simulation.py](examples/00_ncc_target_only_simulation.py):
  NCC student trained only from target outcomes. This is the no-teacher
  baseline.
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
- [06 eta-selection workflow](examples/06_matched_ncc_teacher_student_eta_selection.py):
  full simulated teacher-student flow with validation-based `eta` selection and
  held-out test metrics.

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
scripts/                # Reproducible simulation CLI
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
