"""Compatibility module for retrieval baseline code."""

import sys
from tfm_cc.baselines import retrieval

sys.modules[__name__] = retrieval
