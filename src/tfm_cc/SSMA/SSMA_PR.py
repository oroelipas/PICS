"""Compatibility module for the SSMA SSMA_PR implementation."""

import sys
from tfm_cc.baselines.ssma import SSMA_PR

sys.modules[__name__] = SSMA_PR
