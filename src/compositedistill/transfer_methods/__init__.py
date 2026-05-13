"""Teacher-transfer methods layered on top of a base student objective."""

from compositedistill.transfer_methods.component_kl import ComponentKL
from compositedistill.transfer_methods.coxkl import CoxKL
from compositedistill.transfer_methods.fine_tune import FineTune
from compositedistill.transfer_methods.losses import (
    component_kl_breslow_loss,
    mse_distill_breslow_loss,
)
from compositedistill.transfer_methods.mse_distill import MSEDistill

__all__ = [
    "ComponentKL",
    "MSEDistill",
    "FineTune",
    "CoxKL",
    "component_kl_breslow_loss",
    "mse_distill_breslow_loss",
]
