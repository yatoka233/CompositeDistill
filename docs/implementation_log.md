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
  - deterministic train/validation fit split indices;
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
  - external test data is evaluated outside the fit helper.
- Extended `StudentTrainer.fit()` with validation-loss monitoring and early
  stopping.
- Updated the teacher-student CLI to use the Optuna workflow directly.
- Removed the earlier validation-sweep helper so the public API has a single
  teacher-student tuning path.
- Added a lightweight Optuna workflow test.
- Added `fit_target_only_with_optuna_selection()` and `--workflow target_only`
  so the target-only baseline uses the same train-CV and
  validation-early-stop protocol as ComponentKL stage 1.
- Removed implicit test-set evaluation from the Python Optuna fit helpers.
  They now return a `*Fit` object with the fitted trainer and split indices;
  callers use
  `evaluate_fit()` on external test data when they are ready to report held-out
  metrics.
- Expanded `README.md` with explicit training recipes for:
  - target-only students with fixed NN/optimizer parameters;
  - target-only students with custom Optuna NN search ranges;
  - ComponentKL students with fixed `eta`, `temperature`, and NN parameters;
  - ComponentKL students with custom Optuna NN and distillation search ranges.

### Fit/Evaluation API Cleanup

- Renamed public workflow artifacts from generic `*Result` names to `*Fit`
  names so the returned object is clearly a fitted model artifact, not an
  evaluation result:
  - `ComponentKLFit`;
  - `TargetOnlyOptunaFit`;
  - `OptunaComponentKLFit`;
  - `SourceTeacherOptunaFit`.
- Renamed `OptunaStageResult` to `OptunaStageSummary`.
- Renamed `optuna_result_to_dict()` to `optuna_fit_to_dict()`.
- Removed the previous `evaluate_fit_on_split()` API. It still implied that the
  fit data contained a stored test split, which was misleading.
- Added `evaluate_fit(fit, X_test, event_test, time_test, ...)` for explicit
  evaluation on an externally held-out cohort.
- Updated the Optuna fit helpers so their input data means "fit cohort" only:
  the helpers split this cohort into train and validation for CV and early
  stopping, and no longer accept or create a test split.
- Updated `SplitIndices` and `make_train_validation_split()` to contain only
  train/validation indices.
- Updated the simulation CLI so `--test-fraction` is handled outside the fit
  helper: the script first creates an external target fit/test split, passes
  only the fit cohort to the tuning helpers, then calls `evaluate_fit()` once on
  the held-out test cohort.
- Updated `README.md`, `docs/method_overview.md`,
  `docs/matched_ncc_story.md`, `examples/06_matched_ncc_teacher_student_optuna.py`,
  and the workflow tests to reflect the fit-cohort/test-cohort separation.

### Time-Dependent Metrics Pass

- Added non-stratified paper-style survival metrics to
  `src/compositedistill/evaluation/survival.py`:
  - `time_dependent_auc()`;
  - `mean_auc()`;
  - `integrated_brier_score_from_risk()`.
- Kept these metrics independent of matched strata. Matched workflows still use
  the existing stratified C-index and stratified predictive deviance when
  `match_values` are supplied.
- Implemented IBS from a Cox-style risk score by estimating a Breslow baseline
  survival curve, matching the original experiment utility pattern.
- Exported the new metrics from `compositedistill.evaluation` and the top-level
  package namespace.
- Added lightweight evaluation tests for finite MeanAUC and IBS values.

### Results Writer Pass

- Added `src/compositedistill/utils/results.py` with `write_results()`.
  - Writes `metrics.json` for reported metrics.
  - Optionally writes `config.json` for run configuration.
  - Optionally writes `summary.json` for selected hyperparameters, split sizes,
    and other compact metadata.
- Exported `write_results()` through `compositedistill.utils` and the top-level
  package namespace.

### Fixed-Hyperparameter CLI Pass

- Extended `scripts/run_teacher_student_simulation.py` with `--tuning`:
  - `--tuning optuna` preserves the existing Optuna teacher/student workflow;
  - `--tuning fixed` trains with user-specified NN/optimizer parameters.
- Added fixed-mode CLI options for `hidden_dim`, `num_layers`, `dropout`,
  `learning_rate`, `weight_decay`, `batch_size`, `eta`, and `temperature`.
- Kept teacher behavior explicit:
  - `--workflow target_only` skips teacher training and teacher scores;
  - `--workflow component_kl` trains a source teacher, scores target fit rows,
    and trains a ComponentKL student.
- For fixed student fits, split the target fit cohort into train/validation so
  validation remains available for early stopping without using the external
  test cohort.
- Added optional CLI reporting for non-stratified MeanAUC and IBS through
  `--include-time-metrics`.
- Replaced direct CLI JSON writing with `write_results()`, producing
  `metrics.json`, `config.json`, and `summary.json` under `--output-dir`.
- Updated `StudentTrainer` loader construction so empty validation strata are
  tolerated for small NCC smoke runs, while empty training components still
  raise a clear error.

### Precomputed Teacher-Score Example Pass

- Added `examples/07_use_precomputed_teacher_scores.py`.
  - Demonstrates a bring-your-own-teacher-score workflow.
  - Keeps teacher scores as a target-table column and passes
    `teacher_score_fit` in the same row order as `X_fit`.
  - Shows both fixed ComponentKL training and Optuna ComponentKL tuning without
    fitting a source teacher inside the example.
- Updated `examples/README.md` and `README.md` to list the new example and
  emphasize row alignment for precomputed teacher scores.

### README Workflow Matrix Pass

- Added a compact 2 x 2 workflow matrix to `README.md` for:
  - fixed hyperparameters without teacher information;
  - fixed hyperparameters with teacher information;
  - Optuna hyperparameter search without teacher information;
  - Optuna hyperparameter search with teacher information.
- Kept the existing four detailed README recipes as the main usage examples and
  used the matrix only as a navigation aid.
- Documented CLI `--tuning fixed|optuna`, `--workflow target_only|component_kl`,
  and the new `--include-time-metrics` option.
- Updated the README output description for `--output-dir` to reflect
  `metrics.json`, `config.json`, and `summary.json`.

### Validation For This Pass

- Verified with the existing `syn` environment:
  - `/home/dengfy/anaconda3/envs/syn/bin/python -m compileall -q src examples scripts tests`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python -m pytest -q tests`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python scripts/run_teacher_student_simulation.py --tuning fixed --workflow target_only --objective ncc --n-target 120 --n-controls 2 --student-epochs 1 --batch-size 8 --output-dir /tmp/compositedistill-fixed-target`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python scripts/run_teacher_student_simulation.py --tuning fixed --workflow component_kl --objective ncc --n-source 120 --n-target 120 --n-controls 2 --teacher-epochs 1 --student-epochs 1 --batch-size 8 --eta 1.5 --temperature 1.0 --include-time-metrics --output-dir /tmp/compositedistill-fixed-component`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python scripts/run_teacher_student_simulation.py --tuning optuna --workflow target_only --objective ncc --n-target 120 --n-controls 2 --nn-trials 1 --cv-splits 2 --student-epochs 1 --early-stopping-patience 1 --output-dir /tmp/compositedistill-optuna-target`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python scripts/run_teacher_student_simulation.py --tuning optuna --workflow component_kl --objective ncc --n-source 120 --n-target 120 --n-controls 2 --teacher-nn-trials 1 --nn-trials 1 --distill-trials 1 --cv-splits 2 --teacher-epochs 1 --student-epochs 1 --early-stopping-patience 1 --output-dir /tmp/compositedistill-optuna-component`
  - `PYTHONPATH=src /home/dengfy/anaconda3/envs/syn/bin/python examples/07_use_precomputed_teacher_scores.py`
- Final test result: `24 passed`.

### Scripts Documentation Pass

- Added `scripts/README.md`.
  - Documents that scripts are simulation-only public entry points and do not
    use OPTN data.
  - Explains the full `run_teacher_student_simulation.py` flow from simulated
    data generation through held-out test evaluation.
  - Lists the `--workflow target_only|component_kl` and
    `--tuning fixed|optuna` switch matrix.
  - Provides command examples for NCC/matched NCC, target-only, fixed
    ComponentKL, Optuna ComponentKL, time-dependent metrics, and JSON output.
  - Explains that `run_ncc_simulation.py` and
    `run_matched_ncc_simulation.py` are convenience wrappers over examples 00
    and 01.
- Linked `scripts/README.md` from the main README quick start and layout
  sections.

### Release Checklist Refresh

- Updated `.codex/skills/survdistill-release/references/release-checklist.md`
  to reflect the current `CompositeDistill/` release state.
- Marked completed public-release scope, documentation, simulation, metrics,
  `.gitignore`, and smoke-validation items.
- Separated remaining work from paper-release-blocked items:
  - final DOI/arXiv/PMLR/public URL;
  - finalized `CITATION.cff`;
  - README citation section;
  - figure redistribution review.
- Left license selection, clean install smoke, CI, and final pre-publish audit
  as remaining non-paper-blocked tasks.

## Next Migration Targets

- Finalize citation metadata and public paper link.
