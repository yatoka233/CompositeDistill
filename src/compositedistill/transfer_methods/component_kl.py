from __future__ import annotations

from dataclasses import dataclass

from compositedistill.transfer_methods._base import TransferMethod


@dataclass(frozen=True)
class ComponentKL(TransferMethod):
    """Proposed component-wise KL transfer method."""

    eta: float = 1.0
    temperature: float = 1.0
    name: str = "component_kl"

    def __post_init__(self) -> None:
        if self.eta < 0:
            raise ValueError("eta must be non-negative.")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")

