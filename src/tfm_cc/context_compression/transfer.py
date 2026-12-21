"""Compatibility imports; use tfm_cc.context_compression.evaluation for new code."""
from .evaluation import (
    ContextSource, array_fingerprint, create_contexts, evaluate_context,
    evaluate_contexts, load_context, save_context,
)

# Historical name; the same engine also handles model-free and same-model sources.
evaluate_transfer = evaluate_contexts
