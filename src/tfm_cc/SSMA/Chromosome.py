"""Compatibility module for the SSMA Chromosome implementation."""

import sys
from tfm_cc.baselines.ssma import Chromosome

sys.modules[__name__] = Chromosome
