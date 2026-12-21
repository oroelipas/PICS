"""Compatibility module for model evaluators."""

import sys
from tfm_cc.models import evaluators

sys.modules[__name__] = evaluators
