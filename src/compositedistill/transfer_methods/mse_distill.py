from __future__ import annotations

from dataclasses import dataclass

from compositedistill.transfer_methods._base import TransferMethod


@dataclass(frozen=True)
class MSEDistill(TransferMethod):
    """MSE risk-score distillation baseline."""

    eta: float = 1.0
    name: str = "mse_distill"

    def __post_init__(self) -> None:
        if self.eta < 0:
            raise ValueError("eta must be non-negative.")

