from __future__ import annotations

from dataclasses import dataclass

from compositedistill.transfer_methods._base import TransferMethod


@dataclass(frozen=True)
class FineTune(TransferMethod):
    """Parameter-transfer baseline."""

    transfer_hidden_layers_only: bool = True
    name: str = "fine_tune"

