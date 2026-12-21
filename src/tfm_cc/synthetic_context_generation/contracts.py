"""Compatibility module for synthetic context contracts."""

import sys
from tfm_cc.optimizers import contracts

sys.modules[__name__] = contracts
