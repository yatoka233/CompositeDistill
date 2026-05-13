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

Standard knowledge distillation usually assumes globally normalized prediction
probabilities or directly comparable score scales. That assumption is a poor fit
for these locally normalized objectives. In NCC and matched NCC, the stable
learning signal is the relative risk within each comparability set.

## Method In This Repository

CompositeDistill transfers teacher information at the same level as the student
objective. For each comparability set, teacher and student risk scores are
normalized within that set. The proposed transfer method adds a component-wise KL
term that aligns the teacher-induced and student-induced local distributions.

In paper terms, each component `k` has a comparability set `I(k)`: a full Cox
risk set, a sampled NCC case-control set, or a matched NCC case-control set. The
student produces a risk score for every individual in `I(k)`, and the teacher
does the same. Both score vectors are converted into local soft labels by
normalizing only over that component:

```text
p_student(i | I(k)) proportional to exp(student_score_i / temperature)
p_teacher(i | I(k)) proportional to exp(teacher_score_i / temperature)
```

The student minimizes the ordinary component partial-likelihood loss plus a
teacher-alignment term:

```text
target loss + eta * KL(p_teacher(. | I(k)) || p_student(. | I(k)))
```

This is the key difference from ordinary score matching. The method does not ask
the student to match the teacher on an absolute global score scale. It asks the
student to preserve the teacher's relative ordering and uncertainty inside the
same local comparison that defines the student's survival objective.

The release code separates two choices:

- **Base objective**: Cox, NCC, or matched NCC target-cohort training.
- **Transfer method**: component-wise KL, MSE score distillation, fine-tuning,
  or CoxKL for Cox-compatible comparisons.

The distillation weight `eta` controls how strongly the teacher guides the
student. It should be selected on target validation data because teacher signal
can help or hurt depending on source-target alignment.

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

The main teacher-student workflow is:

1. Prepare a source cohort for teacher training.
2. Prepare a target cohort for student training and evaluation.
3. Train a teacher model on the source cohort.
4. Evaluate the teacher on all target rows to get `teacher_score`.
5. Split target rows into train, validation, and test.
6. Build Cox, NCC, or matched NCC comparability sets from the target rows.
7. Train students over an `eta` grid using component-wise KL.
8. Select `eta` by target validation predictive deviance.
9. Refit on target train+validation and report held-out test metrics.

For matched NCC, validation selection uses stratified predictive deviance by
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
