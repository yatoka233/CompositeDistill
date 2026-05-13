"""Simulation data generators and teacher-score helpers for public examples."""

from compositedistill.simulation.matched_ncc_data import simulate_matched_ncc_survival_data
from compositedistill.simulation.ncc_data import simulate_ncc_survival_data
from compositedistill.simulation.teacher_scores import simulated_teacher_risk_score

__all__ = [
    "simulate_ncc_survival_data",
    "simulate_matched_ncc_survival_data",
    "simulated_teacher_risk_score",
]
