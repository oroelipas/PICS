"""Compatibility module for model stage_timing."""

import sys
from tfm_cc.models import stage_timing

sys.modules[__name__] = stage_timing
