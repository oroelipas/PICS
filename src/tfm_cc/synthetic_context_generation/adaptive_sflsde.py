"""Compatibility module for synthetic context adaptive_sflsde."""

import sys
from tfm_cc.optimizers import adaptive_sflsde

sys.modules[__name__] = adaptive_sflsde
