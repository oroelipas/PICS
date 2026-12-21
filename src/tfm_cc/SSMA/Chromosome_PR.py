"""Compatibility module for the SSMA Chromosome_PR implementation."""

import sys
from tfm_cc.baselines.ssma import Chromosome_PR

sys.modules[__name__] = Chromosome_PR
