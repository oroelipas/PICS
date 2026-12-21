"""Compatibility module for model adaptive_inference."""

import sys
from tfm_cc.models import adaptive_inference

sys.modules[__name__] = adaptive_inference
