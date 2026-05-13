from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compositedistill.base_objectives import MatchedNCCObjective, NCCObjective
from compositedistill.simulation import (
    simulate_matched_ncc_survival_data,
    simulate_ncc_survival_data,
)
from compositedistill.workflows import (
    fit_component_kl_with_eta_selection,
    fit_source_teacher,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small simulation teacher-student workflow for the "
            "CompositeDistill paper code."
        )
    )
    parser.add_argument(
        "--objective",
        choices=["matched_ncc", "ncc"],
        default="matched_ncc",
        help="Student objective used in the simulation.",
    )
    parser.add_argument("--n-source", type=int, default=300, help="Source cohort size.")
    parser.add_argument("--n-target", type=int, default=240, help="Target cohort size.")
    parser.add_argument("--n-controls", type=int, default=6, help="NCC controls per case.")
    parser.add_argument(
        "--eta-values",
        default="0,0.5,1,2",
        help="Comma-separated eta grid selected on target validation data.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--teacher-epochs", type=int, default=1)
    parser.add_argument("--student-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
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
    eta_values = _parse_eta_values(args.eta_values)
    feature_columns = [f"X{i + 1}" for i in range(12)]
    match_columns = ["match_age_group", "match_binary"]
    source_seed = args.seed + 1

    # The CLI intentionally uses simulated data only. It mirrors the paper
    # workflow without requiring OPTN data or private preprocessing scripts.
    if args.objective == "matched_ncc":
        source = simulate_matched_ncc_survival_data(args.n_source, seed=source_seed)
        target = simulate_matched_ncc_survival_data(args.n_target, seed=args.seed)
        objective = MatchedNCCObjective(
            n_controls=args.n_controls,
            match_columns=match_columns,
        )
        source_match = source[match_columns].to_numpy()
        target_match = target[match_columns].to_numpy()
    else:
        source = simulate_ncc_survival_data(args.n_source, seed=source_seed)
        target = simulate_ncc_survival_data(args.n_target, seed=args.seed)
        objective = NCCObjective(n_controls=args.n_controls)
        source_match = None
        target_match = None

    source_X = source[feature_columns].to_numpy()
    target_X = target[feature_columns].to_numpy()
    # Train the teacher on the source cohort, then evaluate the teacher on every
    # target row. ComponentKL only needs these target-row teacher scores.
    teacher = fit_source_teacher(
        objective,
        source_X,
        source["event"].to_numpy(),
        source["duration"].to_numpy(),
        match_values_source=source_match,
        epochs=args.teacher_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=source_seed,
        device=args.device,
    )
    teacher_score = teacher.predict_risk(target_X)

    # The helper handles target train/validation/test splitting, eta selection,
    # final train+validation refit, and held-out test evaluation.
    result = fit_component_kl_with_eta_selection(
        objective,
        target_X,
        target["event"].to_numpy(),
        target["duration"].to_numpy(),
        teacher_score=teacher_score,
        match_values=target_match,
        eta_values=eta_values,
        temperature=args.temperature,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        epochs=args.student_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
    )

    payload = {
        "objective": args.objective,
        "n_source": args.n_source,
        "n_target": args.n_target,
        "n_controls": args.n_controls,
        "eta_values": eta_values,
        "temperature": args.temperature,
        "validation_metric": result.selection.validation_metric,
        "best_eta": result.selection.best_eta,
        "validation_metrics": result.selection.validation_metrics,
        "test_metrics": result.test_metrics,
        "split_sizes": {
            "train": len(result.split_indices.train),
            "validation": len(result.split_indices.validation),
            "test": len(result.split_indices.test),
        },
    }

    _print_summary(payload)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / "metrics.json"
        output_path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n")
        print(f"Wrote metrics to {output_path}")


def _parse_eta_values(value: str) -> tuple[float, ...]:
    eta_values = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not eta_values:
        raise ValueError("--eta-values must include at least one number.")
    if any(eta < 0 for eta in eta_values):
        raise ValueError("--eta-values must be non-negative.")
    return eta_values


def _print_summary(payload: dict[str, Any]) -> None:
    print(
        f"Objective={payload['objective']} "
        f"source_n={payload['n_source']} target_n={payload['n_target']} "
        f"n_controls={payload['n_controls']}"
    )
    print(
        f"Selected eta={payload['best_eta']:.4g} "
        f"by {payload['validation_metric']}"
    )
    for eta, metrics in payload["validation_metrics"].items():
        metric = metrics[payload["validation_metric"]]
        print(f"eta={eta:.4g}: validation {payload['validation_metric']}={metric:.4f}")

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
