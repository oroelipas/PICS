"""Compatibility module for model context_model."""

import sys
from tfm_cc.models import context_model

sys.modules[__name__] = context_model
