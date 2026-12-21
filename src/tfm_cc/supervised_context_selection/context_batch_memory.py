"""Compatibility module for model context_batch_memory."""

import sys
from tfm_cc.models import context_batch_memory

sys.modules[__name__] = context_batch_memory
