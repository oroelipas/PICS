"""Compatibility module for synthetic context tracking."""

import sys
from tfm_cc.optimizers import tracking

sys.modules[__name__] = tracking
