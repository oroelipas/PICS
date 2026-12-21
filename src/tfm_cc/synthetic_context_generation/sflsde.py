"""Compatibility module for synthetic context sflsde."""

import sys
from tfm_cc.optimizers import sflsde

sys.modules[__name__] = sflsde
