from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from compositedistill.base_objectives import MatchedNCCObjective, NCCObjective
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
    simulate_ncc_survival_data,
)
from compositedistill.workflows import (
    evaluate_fit_on_split,
    fit_component_kl_with_optuna_selection,
    fit_source_teacher_with_optuna,
    fit_target_only_with_optuna_selection,
    optuna_fit_to_dict,
)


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
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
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
        target_match = target[match_columns].to_numpy()
        if args.workflow == "component_kl":
            source = simulate_matched_ncc_survival_data(args.n_source, seed=source_seed)
            source_match = source[match_columns].to_numpy()
        else:
            source = None
            source_match = None
    else:
        target = simulate_ncc_survival_data(args.n_target, seed=args.seed)
        objective = NCCObjective(n_controls=args.n_controls)
        target_match = None
        if args.workflow == "component_kl":
            source = simulate_ncc_survival_data(args.n_source, seed=source_seed)
        else:
            source = None
        source_match = None

    target_X = target[feature_columns].to_numpy()
    target_event = target["event"].to_numpy()
    target_time = target["duration"].to_numpy()
    teacher_tuning_payload = None
    if args.workflow == "component_kl":
        assert source is not None
        source_X = source[feature_columns].to_numpy()
        # Train the teacher on the source cohort, then evaluate the teacher on
        # every target row. ComponentKL only needs these target-row scores.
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
            "nn_hyperparameters": asdict(teacher_fit.nn_hyperparameters),
            "nn_stage": asdict(teacher_fit.nn_stage),
            "split_sizes": {
                "train": len(teacher_fit.split_indices.train),
                "validation": len(teacher_fit.split_indices.validation),
            },
        }
        teacher_score = teacher.predict_risk(target_X)
        student_fit = fit_component_kl_with_optuna_selection(
            objective,
            target_X,
            target_event,
            target_time,
            teacher_score=teacher_score,
            match_values=target_match,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            nn_trials=args.nn_trials,
            distill_trials=args.distill_trials,
            n_cv_splits=args.cv_splits,
            epochs=args.student_epochs,
            early_stopping_patience=args.early_stopping_patience,
            seed=args.seed,
            device=args.device,
        )
    else:
        student_fit = fit_target_only_with_optuna_selection(
            objective,
            target_X,
            target_event,
            target_time,
            match_values=target_match,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            n_trials=args.nn_trials,
            n_cv_splits=args.cv_splits,
            epochs=args.student_epochs,
            early_stopping_patience=args.early_stopping_patience,
            seed=args.seed,
            device=args.device,
        )

    test_metrics = evaluate_fit_on_split(
        student_fit,
        target_X,
        target_event,
        target_time,
        match_values=target_match,
    )
    payload = {
        "objective": args.objective,
        "workflow": args.workflow,
        "tuning": "optuna",
        "n_source": args.n_source if args.workflow == "component_kl" else None,
        "n_target": args.n_target,
        "n_controls": args.n_controls,
        "teacher_tuning": teacher_tuning_payload,
        "test_metrics": test_metrics,
        **optuna_fit_to_dict(student_fit),
    }

    _print_summary(payload)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / "metrics.json"
        output_path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n")
        print(f"Wrote metrics to {output_path}")


def _print_summary(payload: dict[str, Any]) -> None:
    summary_parts = [
        f"Objective={payload['objective']}",
        f"workflow={payload['workflow']}",
        f"tuning={payload['tuning']}",
    ]
    if payload["n_source"] is not None:
        summary_parts.append(f"source_n={payload['n_source']}")
    summary_parts.extend([
        f"target_n={payload['n_target']}",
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


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    main()
