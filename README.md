# CompositeDistill

Companion code for **Component-Wise Composite Likelihood Distillation for
Censored Time-to-Event Data**.

This repository is intended to make the paper method readable and runnable on
simulation examples. It is not a general-purpose survival analysis package.

## Scope

The public code focuses on the paper's main workflow: data-limited nested
case-control (NCC) and matched NCC students trained from locally normalized
comparability-set objectives. Cox / DeepSurv-style training is included as a
special case and comparison objective.

The OPTN transplant case study uses restricted registry data and is not included
in this repository. Public examples use simulated NCC and simulated matched NCC
data only.

## Method

CompositeDistill separates two choices:

- **Base objective**: Cox, NCC, or matched NCC target-cohort training.
- **Transfer method**: component-wise KL, MSE score distillation, fine-tuning,
  or CoxKL for Cox-compatible comparisons.

For component-wise KL, teacher and student scores are normalized within the same
comparability set. The KL term aligns these local distributions, and `eta`
controls the strength of teacher guidance. `eta` should be selected on target
validation data because teacher information can help or hurt depending on
source-target alignment.

Implementation note: Cox, NCC, and matched NCC do not have three unrelated loss
formulas in this code. They share `component_partial_likelihood_loss()` after
the relevant comparability set has been constructed. Cox applies it to the full
risk-set representation; NCC applies it to each sampled case-control risk set;
matched NCC applies it to each matched sampled risk set. The base objective
classes and sampling utilities define which components are used.

Fine-tuning is implemented as a baseline that copies compatible shared network
parameters from a teacher model before training on target outcomes. The input
layer is skipped by default, so teacher and student feature sets can differ.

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

The script trains a source-cohort teacher, evaluates it on target units to
generate teacher scores, selects `eta` on target validation data, refits on
train+validation, and reports held-out test metrics. For matched NCC, selection
uses stratified predictive deviance by default.

Run an NCC version of the same workflow:

```bash
python scripts/run_teacher_student_simulation.py --objective ncc
```

## Examples

The examples are small smoke runs rather than full paper reproductions:

```bash
python examples/00_ncc_target_only_simulation.py
python examples/01_matched_ncc_target_only_simulation.py
python examples/02_ncc_component_kl_simulation.py
python examples/03_matched_ncc_component_kl_simulation.py
python examples/04_matched_ncc_compare_transfer_methods.py
python examples/05_cox_special_case.py
python examples/06_matched_ncc_teacher_student_eta_selection.py
```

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
