"""Compatibility module for model tabpfn_native_kv."""

import sys
from tfm_cc.models import tabpfn_native_kv

sys.modules[__name__] = tabpfn_native_kv
