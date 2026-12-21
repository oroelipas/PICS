"""Compatibility module for lsir baseline code."""

import sys
from tfm_cc.baselines import lsir

sys.modules[__name__] = lsir
