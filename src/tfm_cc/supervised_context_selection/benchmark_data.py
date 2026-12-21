"""Compatibility module for benchmark data preparation."""

import sys
from tfm_cc.data import benchmark

sys.modules[__name__] = benchmark
