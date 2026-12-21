"""Compatibility module for the SSMA ssma_utils implementation."""

import sys
from tfm_cc.baselines.ssma import ssma_utils

sys.modules[__name__] = ssma_utils
