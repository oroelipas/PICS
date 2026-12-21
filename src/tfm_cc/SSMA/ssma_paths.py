"""Compatibility module for the SSMA ssma_paths implementation."""

import sys
from tfm_cc.baselines.ssma import ssma_paths

sys.modules[__name__] = ssma_paths
