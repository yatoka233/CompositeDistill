# Implementation Log

This file tracks code-implementation and migration updates for the public `CompositeDistill/` repository. The README should stay focused on the project and paper story.

## 2026-05-13

- Created the clean public repository scaffold under `CompositeDistill/`.
- Added packaging metadata: `pyproject.toml`, `environment.yml`, `.gitignore`, `LICENSE`, and `CITATION.cff` placeholders.
- Organized the package around the paper story:
  - `base_objectives/` for Cox, NCC, and matched NCC student objectives;
  - `transfer_methods/` for component-wise KL, MSE distillation, fine-tuning, and CoxKL;
  - `sampling/` for NCC and matched NCC comparability-set construction;
  - `simulation/`, `workflows/`, `models/`, `evaluation/`, and `utils/` as migration targets.
- Added lightweight configuration classes for base objectives and transfer methods.
- Added NumPy-based NCC and matched NCC sampling utilities.
- Added simulation scaffolds and NCC-first examples.
- Added initial tests for public imports, NCC sampling, matched NCC sampling, and CoxKL/base-objective validation.
- Verified the scaffold with:
  - `PYTHONPATH=src python -m pytest -q`
  - `PYTHONPATH=src python examples/02_ncc_component_kl_simulation.py`
  - `PYTHONPATH=src python examples/03_matched_ncc_component_kl_simulation.py`
  - `PYTHONPATH=src python examples/04_matched_ncc_compare_transfer_methods.py`

### Target-Only NCC Training Pass

- Migrated the dataset layer into `src/compositedistill/datasets.py`:
  - `SurvivalDataset` for full Cox / DeepSurv-style training;
  - `StratumDataset` and `stratum_collate` for NCC and matched NCC comparability sets.
- Added `src/compositedistill/base_objectives/losses.py` with a clean component partial-likelihood loss.
  - This is used globally for Cox and locally inside each NCC / matched NCC stratum.
- Added `src/compositedistill/models/mlp.py` with a small `RiskMLP` smoke-test model.
- Extended `StudentTrainer.fit()` for target-only training with `transfer_method=None`.
  - Cox uses the full survival dataset.
  - NCC and matched NCC use sampled strata and local per-stratum losses.
  - At this pass, transfer methods intentionally raised `NotImplementedError` until teacher-guided criteria were migrated.
- Added `examples/00_ncc_target_only_simulation.py`, a real target-only NCC smoke training example.
- Added `tests/manual_smoke.py` for the existing `syn` environment, which has `torch` but not `pytest`.
- Verified with the existing `syn` environment:
  - `/home/dengfy/anaconda3/envs/syn/bin/python -m compileall -q src examples scripts tests`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python tests/manual_smoke.py`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python examples/00_ncc_target_only_simulation.py`
- Initial target-only NCC validation used 3 epochs with loss decreasing from `0.4136` to `0.3619`.

### Target-Only Matched NCC And Evaluation Pass

- Added lightweight survival evaluation helpers in `src/compositedistill/evaluation/survival.py`:
  - Harrell-style `concordance_index`;
  - pair-count-weighted `stratified_concordance_index`;
  - Cox-style `predictive_deviance`;
  - stratified Cox partial-likelihood deviance via `stratified_predictive_deviance`.
- Added `StudentTrainer.evaluate()` for fitted target-only students.
- Added `examples/01_matched_ncc_target_only_simulation.py`, which trains a matched NCC student on simulated matching variables and reports C-index, stratified C-index, and predictive deviance.
- Reordered public examples so target-only NCC and matched NCC come before transfer-method scaffolds.
- Added evaluation tests and extended `tests/manual_smoke.py`.
- Verified with the existing `syn` environment:
  - `/home/dengfy/anaconda3/envs/syn/bin/python -m compileall -q src examples scripts tests`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python tests/manual_smoke.py`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python examples/01_matched_ncc_target_only_simulation.py`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python scripts/run_matched_ncc_simulation.py`
- Initial target-only matched NCC validation used 3 epochs with loss decreasing from `0.5075` to `0.4048`, and reported C-index `0.5542`, stratified C-index `0.5599`, predictive deviance `0.5504`, and stratified predictive deviance `0.4017`.

### Teacher-Guided Transfer Loss Pass

- Migrated the teacher-guided loss layer into `src/compositedistill/transfer_methods/losses.py`.
  - `component_kl_breslow_loss` composes the ordinary local Cox / NCC negative partial likelihood with component-wise KL alignment over each local risk set.
  - `mse_distill_breslow_loss` composes the same base objective with risk-score MSE matching.
  - `CoxKL` reuses the component-wise KL path for the full Cox partial-likelihood special case.
- Extended `StudentTrainer.fit()` with `teacher_score`.
  - Target-only training still uses the ordinary Cox, NCC, or matched NCC objective.
  - `ComponentKL`, `MSEDistill`, and `CoxKL` require teacher scores and dispatch through the transfer-loss layer.
  - `FineTune` remains explicitly unimplemented until teacher parameter loading is added.
- Added `simulated_teacher_risk_score()` for simulation examples. The helper uses the staged simulation signal with the correct survival-risk direction.
- Converted transfer examples from configuration scaffolds into runnable smoke scripts:
  - `examples/02_ncc_component_kl_simulation.py`;
  - `examples/03_matched_ncc_component_kl_simulation.py`;
  - `examples/04_matched_ncc_compare_transfer_methods.py`;
  - `examples/05_cox_special_case.py`.
- Added transfer-loss tests and extended `tests/manual_smoke.py` to exercise component KL, MSE distillation, and CoxKL training.
- Verified with the existing `syn` environment:
  - `/home/dengfy/anaconda3/envs/syn/bin/python -m compileall -q CompositeDistill/src CompositeDistill/examples CompositeDistill/scripts CompositeDistill/tests`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/tests/manual_smoke.py`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/examples/00_ncc_target_only_simulation.py`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/examples/01_matched_ncc_target_only_simulation.py`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/examples/02_ncc_component_kl_simulation.py`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/examples/03_matched_ncc_component_kl_simulation.py`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/examples/04_matched_ncc_compare_transfer_methods.py`
  - `PYTHONPATH=CompositeDistill/src /home/dengfy/anaconda3/envs/syn/bin/python CompositeDistill/examples/05_cox_special_case.py`
- Full pytest was not run because the existing `syn` environment does not include `pytest`.

### Fine-Tuning Baseline And Release Clarifications

- Implemented `FineTune` as a parameter-transfer initialization baseline in `StudentTrainer.fit()`.
  - `teacher_model` is now accepted by `fit()`.
  - Shape-compatible shared parameters are copied from the teacher to the student.
  - The input layer is skipped by default so teachers can use more features than students.
  - After initialization, the student trains with the ordinary target Cox, NCC, or matched NCC objective.
- Kept the current component-KL temperature behavior: both teacher and student scores are divided by `temperature` before local normalization.
- Extended the matched NCC transfer-method comparison smoke example to include fine-tuning.
- Confirmed matched evaluation includes stratified predictive deviance through `stratified_predictive_deviance`.

### Teacher-Student Workflow Pass

- Installed `pytest` into the existing `syn` environment for local test validation.
- Added `src/compositedistill/workflows/teacher_student.py` with public helper functions:
  - deterministic train/validation/test split indices;
  - source-cohort teacher training.
- Added tests for split determinism and source-teacher training.

### CLI And README Pass

- Added `scripts/run_teacher_student_simulation.py` as the primary paper-companion CLI.
  - Defaults to a simulated matched NCC teacher-student workflow.
  - Supports an NCC variant through `--objective ncc`.
  - Uses two-stage Optuna as the public training path.
  - Optionally writes `metrics.json` under `--output-dir`.
- Rewrote `README.md` around the public companion-code story:
  - scope and non-OPTN release policy;
  - minimal install instructions;
  - a recommended matched NCC CLI command;
  - small example list and test command.

### Component Loss Naming Clarification

- Renamed the public internal criterion to `component_partial_likelihood_loss()`.
  - Cox, NCC, and matched NCC share this local component criterion.
  - Objective-specific behavior comes from comparability-set construction.
  - `cox_breslow_loss()` is retained as a compatibility alias and Cox-special-case name.
- Updated README and method docs to explain why there is not a separate NCC loss formula in `base_objectives/losses.py`.

### Readability Pass

- Expanded `README.md` with:
  - paper motivation and the gap relative to standard distillation;
  - when the code is and is not appropriate to use;
  - expected tabular data format and array inputs;
  - teacher-student data flow from source teacher training to target student tuning.
- Added targeted docstrings and comments in the main workflow files:
  - `StudentTrainer.fit()` now documents required arrays, teacher scores, matching variables, and precomputed strata;
  - `teacher_student.py` documents how source teacher scores flow into target student training;
  - dataset, sampling, transfer-loss, and CLI files explain comparability-set handling.
- Expanded the method explanation in `README.md` to state the component-level
  local-normalization objective and KL transfer term.
- Added `examples/README.md` plus richer per-example docstrings/comments so each
  script states its role in the paper workflow.
- Extracted two paper figures into `docs/figures/` and linked them from
  `README.md` to illustrate risk-set sampling and eta sensitivity.
- Replaced the README's numbered data-flow list with a compact two-stream
  diagram showing how source teacher scores join target comparability sets.

### Optuna Two-Stage Tuning Pass

- Added `src/compositedistill/workflows/optuna_tuning.py` with paper-style
  tuning helpers:
  - stage 1 selects RiskMLP and optimizer hyperparameters by Optuna CV inside
    the training split;
  - stage 2 fixes those NN hyperparameters and selects ComponentKL `eta` and
    `temperature` by Optuna CV;
  - the validation split is used for early stopping only;
  - the test split is held out for final evaluation.
- Extended `StudentTrainer.fit()` with validation-loss monitoring and early
  stopping.
- Updated the teacher-student CLI to use the Optuna workflow directly.
- Removed the earlier validation-sweep helper so the public API has a single
  teacher-student tuning path.
- Added a lightweight Optuna workflow test.
- Added `fit_target_only_with_optuna_selection()` and `--workflow target_only`
  so the target-only baseline uses the same train-CV, validation-early-stop,
  and held-out-test protocol as ComponentKL stage 1.
- Removed implicit test-set evaluation from the Python Optuna fit helpers.
  They now return a `*Fit` object with the fitted trainer and split indices;
  callers use
  `evaluate_fit_on_split()` when they are ready to report held-out metrics.
- Expanded `README.md` with explicit training recipes for:
  - target-only students with fixed NN/optimizer parameters;
  - target-only students with custom Optuna NN search ranges;
  - ComponentKL students with fixed `eta`, `temperature`, and NN parameters;
  - ComponentKL students with custom Optuna NN and distillation search ranges.

## Next Migration Targets

- Add a compact results writer for simulation examples.
- Finalize citation metadata and public paper link.
