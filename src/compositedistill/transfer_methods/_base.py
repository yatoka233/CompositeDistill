from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TransferName = Literal["component_kl", "mse_distill", "fine_tune", "coxkl"]


@dataclass(frozen=True)
class TransferMethod:
    """Configuration for teacher information transfer."""

    name: TransferName

