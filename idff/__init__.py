"""Implicit Dynamical Flow Fusion (IDFF): reference implementation of the TMLR paper."""
from .core import (gamma_schedule, idff_loss, ot_coupling, sample_conditional_path, sequence_training_pairs,
                   sigma_t)
from .models import JointHeadMLP
from .sampling import contracted_score_derivative, sample, sample_next, sample_sequence

__version__ = "1.0.0"

__all__ = [
    "gamma_schedule",
    "idff_loss",
    "ot_coupling",
    "sample_conditional_path",
    "sequence_training_pairs",
    "sigma_t",
    "JointHeadMLP",
    "contracted_score_derivative",
    "sample",
    "sample_next",
    "sample_sequence",
]
