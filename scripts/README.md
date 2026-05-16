# Scripts

These scripts are command-line entry points for simulation-only public demos.
They do not read OPTN data or reproduce the private paper experiments.

## Main CLI

Use `run_teacher_student_simulation.py` for the full public workflow:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py
```

By default, this runs a simulated matched NCC ComponentKL workflow with Optuna
tuning. The script:

1. Generates simulated target data.
2. Generates simulated source data when `--workflow component_kl` is used.
3. Splits the target cohort into a fit cohort and an external test cohort.
4. Trains a source teacher and scores target fit rows when teacher guidance is
   enabled.
5. Trains the target student with either fixed hyperparameters or Optuna search.
6. Evaluates the fitted student once on the held-out target test cohort.
7. Optionally writes JSON outputs under `--output-dir`.

The two main switches are:

| Option | Values | Effect |
| --- | --- | --- |
| `--workflow` | `target_only`, `component_kl` | Skip teacher information or use ComponentKL teacher guidance. |
| `--tuning` | `fixed`, `optuna` | Use CLI-specified hyperparameters or search with Optuna. |

Objective selection:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py --objective ncc
PYTHONPATH=src python scripts/run_teacher_student_simulation.py --objective matched_ncc
```

Target-only baseline:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py \
  --workflow target_only \
  --objective matched_ncc
```

Fixed-hyperparameter ComponentKL:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py \
  --tuning fixed \
  --workflow component_kl \
  --objective matched_ncc \
  --hidden-dim 32 \
  --num-layers 2 \
  --dropout 0.1 \
  --learning-rate 1e-3 \
  --weight-decay 1e-4 \
  --batch-size 16 \
  --eta 2.0 \
  --temperature 1.0
```

Optuna ComponentKL with compact smoke settings:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py \
  --workflow component_kl \
  --objective matched_ncc \
  --teacher-nn-trials 1 \
  --nn-trials 1 \
  --distill-trials 1 \
  --cv-splits 2 \
  --teacher-epochs 1 \
  --student-epochs 1
```

Add non-stratified MeanAUC and IBS:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py \
  --include-time-metrics
```

Write outputs:

```bash
PYTHONPATH=src python scripts/run_teacher_student_simulation.py \
  --output-dir results/matched_ncc_demo
```

This creates:

- `metrics.json`: held-out test metrics;
- `config.json`: run configuration;
- `summary.json`: split sizes, selected hyperparameters, and tuning summaries.

## Convenience Wrappers

`run_ncc_simulation.py` runs the minimal NCC target-only example:

```bash
PYTHONPATH=src python scripts/run_ncc_simulation.py
```

It delegates to `examples/00_ncc_target_only_simulation.py`.

`run_matched_ncc_simulation.py` runs the minimal matched NCC target-only
example:

```bash
PYTHONPATH=src python scripts/run_matched_ncc_simulation.py
```

It delegates to `examples/01_matched_ncc_target_only_simulation.py`.
