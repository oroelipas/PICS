"""Compatibility imports for the PICS compressor and its teacher."""

from tfm_cc.pics.compressor import PICSCompressor as PICSCompressor
from tfm_cc.pics.teacher import (
    TABPFN_TEACHER_ESTIMATORS as TABPFN_TEACHER_ESTIMATORS,
    five_fold_targets as five_fold_targets,
    prepare_teacher_probabilities as prepare_teacher_probabilities,
    validate_tabpfn_teacher_estimators as validate_tabpfn_teacher_estimators,
)
