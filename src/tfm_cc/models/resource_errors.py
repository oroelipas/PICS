"""Classify runtime failures without importing telemetry code."""

import errno


def classify_resource_failure(error):
    """Return a specific, evidence-backed resource failure category or None."""
    message = str(error).lower()
    name = type(error).__name__.lower()
    if "outofmemory" in name and ("cuda" in name or "gpu" in message):
        return "gpu_out_of_memory"
    if ("out of memory" in message and ("cuda" in message or "gpu" in message)) or "cuda_error_out_of_memory" in message:
        return "gpu_out_of_memory"
    if "cublas_status_alloc_failed" in message or "cudnn_status_alloc_failed" in message:
        return "gpu_allocation_failed"
    if isinstance(error, MemoryError) or (isinstance(error, OSError) and error.errno == errno.ENOMEM):
        return "host_out_of_memory"
    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return "storage_full"
    if isinstance(error, OSError) and error.errno == errno.EAGAIN:
        return "process_or_thread_limit"
    return None
