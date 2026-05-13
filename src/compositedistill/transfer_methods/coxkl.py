from __future__ import annotations

from dataclasses import dataclass

from compositedistill.transfer_methods._base import TransferMethod


@dataclass(frozen=True)
class CoxKL(TransferMethod):
    """Cox-compatible KL comparison method.

    CoxKL is conceptually covered by the component-wise KL perspective for Cox
    partial-likelihood objects, but it remains a named comparison method.
    """

    eta: float = 1.0
    name: str = "coxkl"

    def __post_init__(self) -> None:
        if self.eta < 0:
            raise ValueError("eta must be non-negative.")

