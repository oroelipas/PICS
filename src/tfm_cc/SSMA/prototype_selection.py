"""Compatibility module for the SSMA prototype_selection implementation."""

import sys
from tfm_cc.baselines.ssma import prototype_selection

sys.modules[__name__] = prototype_selection
