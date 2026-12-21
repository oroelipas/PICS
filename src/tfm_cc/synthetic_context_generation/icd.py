"""Compatibility module for icd baseline code."""

import sys
from tfm_cc.baselines import icd

sys.modules[__name__] = icd
