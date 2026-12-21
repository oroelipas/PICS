"""Compatibility module for heuristics baseline code."""

import sys
from tfm_cc.baselines import heuristics

sys.modules[__name__] = heuristics
