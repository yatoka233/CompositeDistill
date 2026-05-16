from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from compositedistill.base_objectives import MatchedNCCObjective, NCCObjective
from compositedistill.models import RiskMLP
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
    simulate_ncc_survival_data,
)
from compositedistill.transfer_methods import ComponentKL
from compositedistill.utils import write_results
from compositedistill.workflows import (
    evaluate_fit,
    fit_component_kl_with_optuna_selection,
    fit_source_teacher,
    fit_source_teacher_with_optuna,
    fit_target_only_with_optuna_selection,
    make_train_validation_split,
    optuna_fit_to_dict,
)
from compositedistill.workflows.student import StudentTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small simulation training workflow for the "
            "CompositeDistill paper code."
        )
    )
    parser.add_argument(
        "--objective",
        choices=["matched_ncc", "ncc"],
        default="matched_ncc",
        help="Student objective used in the simulation.",
    )
    parser.add_argument(
        "--workflow",
        choices=["component_kl", "target_only"],
        default="component_kl",
        help="Run teacher-guided ComponentKL or the target-only baseline.",
    )
    parser.add_argument(
        "--tuning",
        choices=["optuna", "fixed"],
        default="optuna",
        help="Use Optuna search or fixed neural-network/distillation parameters.",
    )
    parser.add_argument(
        "--n-source",
        type=int,
        default=300,
        help="Source cohort size for the component_kl workflow.",
    )
    parser.add_argument("--n-target", type=int, default=240, help="Target cohort size.")
    parser.add_argument("--n-controls", type=int, default=6, help="NCC controls per case.")
    parser.add_argument("--nn-trials", type=int, default=2)
    parser.add_argument(
        "--distill-trials",
        type=int,
        default=2,
        help="Optuna trials for eta and temperature in the component_kl workflow.",
    )
    parser.add_argument(
        "--teacher-nn-trials",
        type=int,
        default=2,
        help="Optuna NN trials for the source teacher in the component_kl workflow.",
    )
    parser.add_argument("--cv-splits", type=int, default=2)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--teacher-epochs", type=int, default=1)
    parser.add_argument("--student-epochs", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--include-time-metrics",
        action="store_true",
        help="Also report non-stratified MeanAUC and IBS from risk scores.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for the smoke workflow, e.g. cpu or cuda.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for metrics.json. Omit to print only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_columns = [f"X{i + 1}" for i in range(12)]
    match_columns = ["match_age_group", "match_binary"]
    source_seed = args.seed + 1

    # The CLI intentionally uses simulated data only. It mirrors the paper
    # workflow without requiring OPTN data or private preprocessing scripts.
    if args.objective == "matched_ncc":
        target = simulate_matched_ncc_survival_data(args.n_target, seed=args.seed)
        objective = MatchedNCCObjective(
            n_controls=args.n_controls,
            match_columns=match_columns,
        )
        target_match_all = target[match_columns].to_numpy()
        if args.workflow == "component_kl":
            source = simulate_matched_ncc_survival_data(args.n_source, seed=source_seed)
            source_match = source[match_columns].to_numpy()
        else:
            source = None
            source_match = None
    else:
        target = simulate_ncc_survival_data(args.n_target, seed=args.seed)
        objective = NCCObjective(n_controls=args.n_controls)
        target_match_all = None
        if args.workflow == "component_kl":
            source = simulate_ncc_survival_data(args.n_source, seed=source_seed)
        else:
            source = None
        source_match = None

    target_X_all = target[feature_columns].to_numpy()
    target_event_all = target["event"].to_numpy()
    target_time_all = target["duration"].to_numpy()
    fit_idx, test_idx = _make_fit_test_indices(
        len(target),
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    target_fit_X = target_X_all[fit_idx]
    target_fit_event = target_event_all[fit_idx]
    target_fit_time = target_time_all[fit_idx]
    target_fit_match = _take_optional(target_match_all, fit_idx)
    target_test_X = target_X_all[test_idx]
    target_test_event = target_event_all[test_idx]
    target_test_time = target_time_all[test_idx]
    target_test_match = _take_optional(target_match_all, test_idx)
    teacher_tuning_payload = None
    student_summary: dict[str, Any]
    if args.workflow == "component_kl":
        assert source is not None
        source_X = source[feature_columns].to_numpy()
        # Train the teacher on the source cohort, then evaluate the teacher on
        # every target row. ComponentKL only needs these target-row scores.
        if args.tuning == "optuna":
            teacher_fit = fit_source_teacher_with_optuna(
                objective,
                source_X,
                source["event"].to_numpy(),
                source["duration"].to_numpy(),
                match_values_source=source_match,
                validation_fraction=args.validation_fraction,
                n_trials=args.teacher_nn_trials,
                n_cv_splits=args.cv_splits,
                epochs=args.teacher_epochs,
                early_stopping_patience=args.early_stopping_patience,
                seed=source_seed,
                device=args.device,
            )
            teacher = teacher_fit.teacher
            teacher_tuning_payload = {
                "tuning": "optuna",
                "nn_hyperparameters": asdict(teacher_fit.nn_hyperparameters),
                "nn_stage": asdict(teacher_fit.nn_stage),
                "split_sizes": {
                    "train": len(teacher_fit.split_indices.train),
                    "validation": len(teacher_fit.split_indices.validation),
                },
            }
        else:
            teacher = fit_source_teacher(
                objective,
                source_X,
                source["event"].to_numpy(),
                source["duration"].to_numpy(),
                match_values_source=source_match,
                model=_make_risk_mlp(source_X.shape[1], args),
                epochs=args.teacher_epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=source_seed,
                device=args.device,
            )
            teacher_tuning_payload = {
                "tuning": "fixed",
                "nn_hyperparameters": _fixed_nn_hyperparameters(args),
            }
        teacher_score = teacher.predict_risk(target_fit_X)
        if args.tuning == "optuna":
            student_fit = fit_component_kl_with_optuna_selection(
                objective,
                target_fit_X,
                target_fit_event,
                target_fit_time,
                teacher_score=teacher_score,
                match_values=target_fit_match,
                validation_fraction=args.validation_fraction,
                nn_trials=args.nn_trials,
                distill_trials=args.distill_trials,
                n_cv_splits=args.cv_splits,
                epochs=args.student_epochs,
                early_stopping_patience=args.early_stopping_patience,
                seed=args.seed,
                device=args.device,
            )
            test_metrics = evaluate_fit(
                student_fit,
                target_test_X,
                target_test_event,
                target_test_time,
                match_values=target_test_match,
                include_time_metrics=args.include_time_metrics,
            )
            student_summary = optuna_fit_to_dict(student_fit)
        else:
            trainer, student_summary = _fit_fixed_student(
                args,
                objective,
                target_fit_X,
                target_fit_event,
                target_fit_time,
                teacher_score=teacher_score,
                match_values=target_fit_match,
            )
            test_metrics = trainer.evaluate(
                target_test_X,
                target_test_event,
                target_test_time,
                strata=target_test_match,
                include_time_metrics=args.include_time_metrics,
            )
    else:
        if args.tuning == "optuna":
            student_fit = fit_target_only_with_optuna_selection(
                objective,
                target_fit_X,
                target_fit_event,
                target_fit_time,
                match_values=target_fit_match,
                validation_fraction=args.validation_fraction,
                n_trials=args.nn_trials,
                n_cv_splits=args.cv_splits,
                epochs=args.student_epochs,
                early_stopping_patience=args.early_stopping_patience,
                seed=args.seed,
                device=args.device,
            )
            test_metrics = evaluate_fit(
                student_fit,
                target_test_X,
                target_test_event,
                target_test_time,
                match_values=target_test_match,
                include_time_metrics=args.include_time_metrics,
            )
            student_summary = optuna_fit_to_dict(student_fit)
        else:
            trainer, student_summary = _fit_fixed_student(
                args,
                objective,
                target_fit_X,
                target_fit_event,
                target_fit_time,
                teacher_score=None,
                match_values=target_fit_match,
            )
            test_metrics = trainer.evaluate(
                target_test_X,
                target_test_event,
                target_test_time,
                strata=target_test_match,
                include_time_metrics=args.include_time_metrics,
            )

    payload = {
        "objective": args.objective,
        "workflow": args.workflow,
        "tuning": args.tuning,
        "n_source": args.n_source if args.workflow == "component_kl" else None,
        "n_target": args.n_target,
        "n_target_fit": len(fit_idx),
        "n_target_test": len(test_idx),
        "n_controls": args.n_controls,
        "teacher_tuning": teacher_tuning_payload,
        "test_metrics": test_metrics,
        **student_summary,
    }

    _print_summary(payload)
    if args.output_dir is not None:
        written = write_results(
            args.output_dir,
            metrics=test_metrics,
            config=_run_config(args, payload),
            summary={key: value for key, value in payload.items() if key != "test_metrics"},
        )
        written_files = ", ".join(str(path) for path in written.values())
        print(f"Wrote results to {written_files}")


def _print_summary(payload: dict[str, Any]) -> None:
    summary_parts = [
        f"Objective={payload['objective']}",
        f"workflow={payload['workflow']}",
        f"tuning={payload['tuning']}",
    ]
    if payload["n_source"] is not None:
        summary_parts.append(f"source_n={payload['n_source']}")
    summary_parts.extend([
        f"target_fit_n={payload['n_target_fit']}",
        f"target_test_n={payload['n_target_test']}",
        f"n_controls={payload['n_controls']}",
    ])
    print(" ".join(summary_parts))
    nn_params = payload["nn_hyperparameters"]
    print(f"Best NN params: {nn_params}")
    if "distillation_hyperparameters" in payload:
        distill_params = payload["distillation_hyperparameters"]
        print(f"Best distillation params: {distill_params}")

    metric_parts = [
        f"{name}={value:.4f}"
        for name, value in payload["test_metrics"].items()
        if isinstance(value, float)
    ]
    print("Held-out test: " + ", ".join(metric_parts))


def _fit_fixed_student(
    args: argparse.Namespace,
    objective,
    X: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    *,
    teacher_score: np.ndarray | None,
    match_values: np.ndarray | None,
) -> tuple[StudentTrainer, dict[str, Any]]:
    split = make_train_validation_split(
        X.shape[0],
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    transfer_method = (
        ComponentKL(eta=args.eta, temperature=args.temperature)
        if teacher_score is not None
        else None
    )
    trainer = StudentTrainer(
        base_objective=objective,
        transfer_method=transfer_method,
        device=args.device,
    )
    trainer.fit(
        X[split.train],
        event[split.train],
        time[split.train],
        teacher_score=_take_optional(teacher_score, split.train),
        match_values=_take_optional(match_values, split.train),
        validation_data=(X[split.validation], event[split.validation], time[split.validation]),
        teacher_score_validation=_take_optional(teacher_score, split.validation),
        match_values_validation=_take_optional(match_values, split.validation),
        early_stopping_patience=args.early_stopping_patience,
        model=_make_risk_mlp(X.shape[1], args),
        epochs=args.student_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    summary: dict[str, Any] = {
        "split_indices": _split_summary(split.train, split.validation),
        "nn_hyperparameters": _fixed_nn_hyperparameters(args),
        "history": trainer.history_,
    }
    if teacher_score is not None:
        summary["distillation_hyperparameters"] = {
            "eta": args.eta,
            "temperature": args.temperature,
        }
    return trainer, summary


def _make_risk_mlp(input_dim: int, args: argparse.Namespace) -> RiskMLP:
    return RiskMLP(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )


def _fixed_nn_hyperparameters(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
    }


def _run_config(args: argparse.Namespace, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "objective": args.objective,
        "workflow": args.workflow,
        "tuning": args.tuning,
        "n_source": payload["n_source"],
        "n_target": args.n_target,
        "n_controls": args.n_controls,
        "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
        "teacher_epochs": args.teacher_epochs,
        "student_epochs": args.student_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "seed": args.seed,
        "include_time_metrics": args.include_time_metrics,
    }


def _split_summary(train: np.ndarray, validation: np.ndarray) -> dict[str, list[int]]:
    return {
        "train": train.tolist(),
        "validation": validation.tolist(),
    }


def _make_fit_test_indices(
    n_samples: int,
    *,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    n_test = max(1, int(round(n_samples * test_fraction)))
    n_fit = n_samples - n_test
    if n_fit < 1:
        raise ValueError("test_fraction leaves no fit rows.")
    return np.sort(indices[:n_fit]), np.sort(indices[n_fit:])


def _take_optional(values: np.ndarray | None, indices: np.ndarray) -> np.ndarray | None:
    if values is None:
        return None
    return values[indices]


if __name__ == "__main__":
    main()
