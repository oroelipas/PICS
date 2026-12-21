"""Compatibility module for model tabpfn_model_reuse."""

import sys
from tfm_cc.models import tabpfn_model_reuse

sys.modules[__name__] = tabpfn_model_reuse
