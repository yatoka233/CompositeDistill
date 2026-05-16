from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from compositedistill.base_objectives import MatchedNCCObjective, NCCObjective
from compositedistill.base_objectives._base import BaseObjective
from compositedistill.base_objectives.cox import CoxObjective
from compositedistill.base_objectives.losses import component_partial_likelihood_loss
from compositedistill.datasets import StratumDataset, SurvivalDataset, stratum_collate
from compositedistill.evaluation import (
    concordance_index,
    integrated_brier_score_from_risk,
    mean_auc,
    predictive_deviance,
    stratified_concordance_index,
    stratified_predictive_deviance,
)
from compositedistill.models import RiskMLP
from compositedistill.sampling import sample_matched_ncc_strata, sample_ncc_strata
from compositedistill.transfer_methods import ComponentKL, FineTune, MSEDistill
from compositedistill.transfer_methods._base import TransferMethod
from compositedistill.transfer_methods.coxkl import CoxKL
from compositedistill.transfer_methods.losses import (
    component_kl_breslow_loss,
    mse_distill_breslow_loss,
)


@dataclass
class StudentTrainer:
    """Fit a student under a base objective, optionally with teacher transfer.

    The base objective decides which comparability sets are used:
    full cohort risk sets for Cox, sampled risk sets for NCC, or matched sampled
    risk sets for matched NCC. Transfer methods are layered on top of that base
    objective. ComponentKL and MSEDistill use ``teacher_score``; FineTune uses a
    ``teacher_model`` only for parameter initialization.
    """

    base_objective: BaseObjective
    transfer_method: TransferMethod | None = None
    device: str | torch.device | None = None
    model: nn.Module | None = field(default=None, init=False)
    history_: dict[str, list[float]] = field(default_factory=dict, init=False)
    transferred_parameters_: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if isinstance(self.transfer_method, CoxKL) and not isinstance(
            self.base_objective, CoxObjective
        ):
            raise ValueError("CoxKL is only valid with a Cox-compatible base objective.")
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device)

    @property
    def is_distilled(self) -> bool:
        return self.transfer_method is not None

    def fit(
        self,
        X: np.ndarray,
        event: np.ndarray,
        time: np.ndarray,
        *,
        teacher_score: np.ndarray | None = None,
        teacher_model: nn.Module | None = None,
        match_values: np.ndarray | None = None,
        strata_indices: list[list[int]] | None = None,
        validation_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        teacher_score_validation: np.ndarray | None = None,
        match_values_validation: np.ndarray | None = None,
        strata_indices_validation: list[list[int]] | None = None,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
        model: nn.Module | None = None,
        epochs: int = 8,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        seed: int = 42,
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        """Fit the configured student.

        Parameters
        ----------
        X, event, time:
            Target-cohort features and survival outcome. ``event`` should use
            the objective's event code, usually 1 for failure and 0 for censored.
        teacher_score:
            One teacher risk score per target row, required for ComponentKL,
            MSEDistill, and CoxKL. Scores are consumed only inside the target
            comparability sets.
        teacher_model:
            Source model used by FineTune to copy compatible shared parameters.
        match_values:
            Matching variables for MatchedNCCObjective. Rows must align with X.
        strata_indices:
            Optional precomputed comparability sets. If omitted, they are built
            from ``event``, ``time``, and possibly ``match_values``.
        validation_data:
            Optional ``(X_validation, event_validation, time_validation)`` tuple
            used only for validation-loss monitoring and early stopping. It is
            not merged into the training data.
        teacher_score_validation, match_values_validation:
            Validation-side teacher scores and matching variables. These are
            required when the validation objective needs them.
        early_stopping_patience:
            Number of epochs without validation-loss improvement before
            restoring the best validation checkpoint. If ``None``, all epochs
            are run.
        model:
            Optional student model. If omitted, a small RiskMLP is created.
        """

        if epochs < 1:
            raise ValueError("epochs must be at least 1.")

        _set_seed(seed)
        X = np.asarray(X, dtype=np.float32)
        event = np.asarray(event)
        time = np.asarray(time)
        if X.shape[0] != event.shape[0] or X.shape[0] != time.shape[0]:
            raise ValueError("X, event, and time must have the same number of rows.")
        if teacher_score is not None:
            teacher_score = np.asarray(teacher_score, dtype=np.float32)
            if teacher_score.shape[0] != X.shape[0]:
                raise ValueError("teacher_score must have the same number of rows as X.")
        is_finetune = isinstance(self.transfer_method, FineTune)
        if is_finetune and teacher_model is None:
            raise ValueError("teacher_model is required when transfer_method is FineTune.")
        if self.transfer_method is not None and not is_finetune and teacher_score is None:
            raise ValueError("teacher_score is required when transfer_method is set.")

        # Build the base-objective data representation before considering the
        # transfer loss. For NCC variants this creates one item per component.
        dataset = self._build_dataset(
            X,
            event,
            time,
            teacher_score,
            match_values,
            strata_indices,
            seed,
        )
        loader = self._build_loader(dataset, batch_size, allow_empty=False, shuffle=True)
        validation_loader = None
        if validation_data is not None:
            X_validation, event_validation, time_validation = validation_data
            if self.transfer_method is not None and not is_finetune:
                if teacher_score_validation is None:
                    raise ValueError(
                        "teacher_score_validation is required when validating "
                        "teacher-guided training."
                    )
            validation_dataset = self._build_dataset(
                X_validation,
                event_validation,
                time_validation,
                teacher_score_validation,
                match_values_validation,
                strata_indices_validation,
                seed + 10_000,
            )
            validation_loader = self._build_loader(
                validation_dataset,
                batch_size,
                allow_empty=True,
                shuffle=False,
            )

        self.model = model if model is not None else RiskMLP(input_dim=X.shape[1])
        if is_finetune:
            # Fine-tuning is an initialization baseline, not an additional loss.
            # We skip the input layer by default because teacher/student feature
            # dimensions often differ.
            self.transferred_parameters_ = _copy_compatible_parameters(
                teacher_model,
                self.model,
                skip_input_layer=self.transfer_method.transfer_hidden_layers_only,
            )
        else:
            self.transferred_parameters_ = []
        self.model.to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        losses: list[float] = []
        validation_losses: list[float] = []
        best_validation_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience_counter = 0
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            n_batches = 0
            for batch in loader:
                optimizer.zero_grad()
                loss = self._batch_loss(batch)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach().cpu())
                n_batches += 1

            epoch_loss = running_loss / max(n_batches, 1)
            losses.append(epoch_loss)
            validation_loss = None
            if validation_loader is not None:
                validation_loss = self._loader_loss(validation_loader)
                validation_losses.append(validation_loss)
                improved = validation_loss < (best_validation_loss - early_stopping_min_delta)
                if improved:
                    best_validation_loss = validation_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.model.state_dict().items()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1

            if verbose:
                message = f"epoch={epoch + 1} loss={epoch_loss:.4f}"
                if validation_loss is not None:
                    message += f" val_loss={validation_loss:.4f}"
                print(message)

            if (
                early_stopping_patience is not None
                and validation_loader is not None
                and patience_counter >= early_stopping_patience
            ):
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.history_ = {"loss": losses}
        if validation_losses:
            self.history_["val_loss"] = validation_losses
        return self.history_

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit before predict_risk.")
        self.model.eval()
        with torch.no_grad():
            inputs = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
            return self.model(inputs).detach().cpu().numpy()

    def evaluate(
        self,
        X: np.ndarray,
        event: np.ndarray,
        time: np.ndarray,
        *,
        strata: np.ndarray | None = None,
        include_time_metrics: bool = False,
    ) -> dict[str, float]:
        """Evaluate fitted risk scores with lightweight survival metrics.

        Passing ``strata`` activates matched/stratified metrics. For matched NCC
        examples this is typically the same matching matrix used to build the
        comparability sets.
        """

        risk = self.predict_risk(X)
        metrics = {
            "c_index": concordance_index(event, time, risk),
            "predictive_deviance": predictive_deviance(event, time, risk),
        }
        if strata is not None:
            metrics["stratified_c_index"] = stratified_concordance_index(
                event,
                time,
                risk,
                strata,
            )
            metrics["stratified_predictive_deviance"] = stratified_predictive_deviance(
                event,
                time,
                risk,
                strata,
            )
        if include_time_metrics:
            metrics["mean_auc"] = _safe_metric(mean_auc, event, time, risk)
            metrics["integrated_brier_score"] = _safe_metric(
                integrated_brier_score_from_risk,
                event,
                time,
                risk,
            )
        return metrics

    def _build_dataset(
        self,
        X: np.ndarray,
        event: np.ndarray,
        time: np.ndarray,
        teacher_score: np.ndarray | None,
        match_values: np.ndarray | None,
        strata_indices: list[list[int]] | None,
        seed: int,
    ):
        """Create the dataset object implied by the base objective.

        Cox uses the full target cohort. NCC and matched NCC use StratumDataset,
        where each item is one local component containing the case and sampled
        controls.
        """
        if isinstance(self.base_objective, CoxObjective):
            return SurvivalDataset(X, event, time, teacher_score=teacher_score)

        if isinstance(self.base_objective, NCCObjective):
            if strata_indices is None:
                strata_indices = sample_ncc_strata(
                    event,
                    time,
                    self.base_objective.n_controls,
                    seed=seed,
                    event_code=self.base_objective.event_code,
                    exclude_failures_at_same_time=self.base_objective.exclude_failures_at_same_time,
                    use_ge_riskset=self.base_objective.use_ge_riskset,
                )
            return StratumDataset(X, event, time, strata_indices, teacher_score=teacher_score)

        if isinstance(self.base_objective, MatchedNCCObjective):
            if strata_indices is None:
                if match_values is None:
                    raise ValueError("match_values are required for MatchedNCCObjective.")
                strata_indices = sample_matched_ncc_strata(
                    event,
                    time,
                    match_values,
                    self.base_objective.n_controls,
                    seed=seed,
                    event_code=self.base_objective.event_code,
                    exclude_failures_at_same_time=self.base_objective.exclude_failures_at_same_time,
                    use_ge_riskset=self.base_objective.use_ge_riskset,
                )
            return StratumDataset(X, event, time, strata_indices, teacher_score=teacher_score)

        raise TypeError(f"Unsupported base objective: {self.base_objective!r}")

    def _build_loader(
        self,
        dataset,
        batch_size: int,
        *,
        allow_empty: bool = False,
        shuffle: bool = True,
    ):
        if len(dataset) == 0 and not allow_empty:
            raise ValueError("The objective produced no comparable training components.")
        if isinstance(dataset, StratumDataset):
            return DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle and len(dataset) > 0,
                collate_fn=stratum_collate,
            )
        return DataLoader(dataset, batch_size=max(len(dataset), 1), shuffle=False)

    def _batch_loss(self, batch) -> torch.Tensor:
        if isinstance(batch[0], list):
            # Variable-length NCC strata cannot be stacked into one tensor.
            # Compute each component loss separately and average over the batch
            # of sampled components.
            xs_list, ys_list, scores_list = batch
            losses = []
            for xs, ys, teacher_score in zip(xs_list, ys_list, scores_list):
                xs = xs.to(self.device)
                ys = ys.to(self.device)
                if teacher_score is not None:
                    teacher_score = teacher_score.to(self.device)
                log_risk = self.model(xs)
                losses.append(self._objective_loss(log_risk, ys[:, 1], ys[:, 0], teacher_score))
            return torch.stack(losses).mean()

        inputs, target = batch[:2]
        teacher_score = batch[2] if len(batch) > 2 else None
        inputs = inputs.to(self.device)
        target = target.to(self.device)
        if teacher_score is not None:
            teacher_score = teacher_score.to(self.device)
        log_risk = self.model(inputs)
        return self._objective_loss(log_risk, target[:, 1], target[:, 0], teacher_score)

    def _loader_loss(self, loader) -> float:
        if self.model is None:
            raise RuntimeError("Call fit before evaluating validation loss.")

        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in loader:
                losses.append(float(self._batch_loss(batch).detach().cpu()))
        self.model.train()
        return float(np.mean(losses)) if losses else float("inf")

    def _objective_loss(
        self,
        log_risk: torch.Tensor,
        time: torch.Tensor,
        event: torch.Tensor,
        teacher_score: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.transfer_method is None:
            return component_partial_likelihood_loss(log_risk, time, event)

        if isinstance(self.transfer_method, FineTune):
            return component_partial_likelihood_loss(log_risk, time, event)

        if teacher_score is None:
            raise ValueError("teacher_score is required for teacher-guided training.")

        if isinstance(self.transfer_method, ComponentKL):
            return component_kl_breslow_loss(
                log_risk,
                time,
                event,
                teacher_score,
                eta=self.transfer_method.eta,
                temperature=self.transfer_method.temperature,
            )

        if isinstance(self.transfer_method, CoxKL):
            return component_kl_breslow_loss(
                log_risk,
                time,
                event,
                teacher_score,
                eta=self.transfer_method.eta,
            )

        if isinstance(self.transfer_method, MSEDistill):
            return mse_distill_breslow_loss(
                log_risk,
                time,
                event,
                teacher_score,
                eta=self.transfer_method.eta,
            )

        raise TypeError(f"Unsupported transfer method: {self.transfer_method!r}")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _safe_metric(metric_fn, *args) -> float:
    try:
        return float(metric_fn(*args))
    except ValueError:
        return float("nan")


def _copy_compatible_parameters(
    teacher_model: nn.Module | None,
    student_model: nn.Module,
    *,
    skip_input_layer: bool = True,
) -> list[str]:
    """Copy shared teacher parameters into a student for FineTune.

    Parameters are copied only when the state-dict key exists in both models and
    the tensor shapes match. This mirrors the paper baseline where hidden layers
    can transfer even when the input layer changes because teacher and student
    use different feature sets.
    """
    if teacher_model is None:
        raise ValueError("teacher_model is required for fine-tuning.")

    teacher_state = teacher_model.state_dict()
    student_state = student_model.state_dict()
    input_prefix = _first_parameter_prefix(student_model) if skip_input_layer else None
    copied: list[str] = []

    with torch.no_grad():
        for name, student_value in student_state.items():
            if input_prefix is not None and name.startswith(input_prefix):
                continue
            teacher_value = teacher_state.get(name)
            if teacher_value is None or teacher_value.shape != student_value.shape:
                continue
            student_value.copy_(
                teacher_value.detach().to(
                    device=student_value.device,
                    dtype=student_value.dtype,
                )
            )
            copied.append(name)

    if not copied:
        raise ValueError(
            "FineTune could not find shape-compatible shared parameters to copy "
            "from teacher_model."
        )
    student_model.load_state_dict(student_state)
    return copied


def _first_parameter_prefix(model: nn.Module) -> str | None:
    for name, _ in model.named_parameters():
        parts = name.split(".")
        return ".".join(parts[:-1]) + "." if len(parts) > 1 else name
    return None
