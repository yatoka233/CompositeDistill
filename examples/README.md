# Examples

These scripts are intentionally small. They are meant to show how the public
API maps to the paper method, not to reproduce the full simulation tables.

Recommended reading order:

- [00_ncc_target_only_simulation.py](00_ncc_target_only_simulation.py):
  builds sampled NCC comparability sets and trains a target-only student.
- [01_matched_ncc_target_only_simulation.py](01_matched_ncc_target_only_simulation.py):
  adds matching variables and reports stratified metrics.
- [02_ncc_component_kl_simulation.py](02_ncc_component_kl_simulation.py):
  adds teacher risk scores and the proposed component-wise KL transfer loss.
- [03_matched_ncc_component_kl_simulation.py](03_matched_ncc_component_kl_simulation.py):
  uses component-wise KL in the matched NCC setting.
- [04_matched_ncc_compare_transfer_methods.py](04_matched_ncc_compare_transfer_methods.py):
  compares target-only training, ComponentKL, MSE score distillation, and
  fine-tuning.
- [05_cox_special_case.py](05_cox_special_case.py):
  shows Cox / DeepSurv as the full-risk-set special case.
- [06 Optuna workflow](06_matched_ncc_teacher_student_optuna.py):
  runs the teacher-student workflow with two-stage Optuna tuning: train a source
  teacher, score target rows, tune the student, and test.
- [07 Precomputed teacher scores](07_use_precomputed_teacher_scores.py):
  shows the bring-your-own-teacher path where teacher risk scores are already
  available and must be row-aligned with the target fit table.

The primary CLI uses the same paper-style two-stage Optuna flow by default.
Use `--workflow target_only` to run the no-teacher baseline with the same
train-CV / validation-early-stop / test-evaluation protocol. The smaller
numbered examples may fix `eta` so they remain easy to read.

## Shared Data Shape

All examples use simulated tabular data with:

- `X1`, `X2`, ... as model features;
- `duration` as observed follow-up time;
- `event` as the failure indicator;
- `match_age_group` and `match_binary` for matched NCC examples.

The examples convert those columns into NumPy arrays before calling the training
API:

```python
X = data[feature_columns].to_numpy()
event = data["event"].to_numpy()
time = data["duration"].to_numpy()
match_values = data[match_columns].to_numpy()
```

For ComponentKL and MSE distillation, `teacher_score` must contain one teacher
risk score per target row. In the smallest examples this is simulated directly;
in the full workflow example it is produced by a source-cohort teacher model.
When teacher scores are precomputed outside the package, keep them in the same
row order as `X_fit`; example 07 shows this alignment explicitly.

## What To Look For

The important API pattern is:

```python
trainer = StudentTrainer(
    base_objective=MatchedNCCObjective(...),
    transfer_method=ComponentKL(eta=...),
)
trainer.fit(
    X,
    event,
    time,
    teacher_score=teacher_score,
    match_values=match_values,
)
```

`base_objective` defines the comparability sets used by the target survival
objective. `transfer_method` defines whether and how teacher information is
added. Setting `transfer_method=None` gives the target-only baseline.

## Run

From the repository root:

```bash
PYTHONPATH=src python examples/06_matched_ncc_teacher_student_optuna.py
```

The scripts print compact metrics to stdout. They do not write paper tables or
private data artifacts.
