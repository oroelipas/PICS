"""Compatibility module for the SSMA SSMA implementation."""

import sys
from tfm_cc.baselines.ssma import SSMA

sys.modules[__name__] = SSMA
