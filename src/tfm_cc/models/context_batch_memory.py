"""Online context-batch sizing from measured memory, independent of model backend."""
from dataclasses import dataclass, field
import gc
import math

import torch
from .resource_errors import classify_resource_failure

MIB = 1024 ** 2


def is_cuda_oom(error):
    return (isinstance(error, torch.cuda.OutOfMemoryError) or
            classify_resource_failure(error) in {"gpu_out_of_memory", "gpu_allocation_failed"})


@dataclass
class MemoryProfile:
    """Conservative upper-envelope fit: transient bytes = fixed + B * slope.

    Profiles are local to a model owner/workload, never a global dataset lookup.
    Real successful work supplies measurements; there are no discarded probes.
    """
    observations: list = field(default_factory=list)
    proven_width: int = 0
    failed_width: int | None = None
    failed_headroom: int = 0

    def estimate(self):
        if not self.observations:
            return 0, MIB
        points = {}
        for width, peak in self.observations:
            points[width] = max(points.get(width, 0), peak)
        if len(points) == 1:
            width, peak = next(iter(points.items()))
            return 0, max(MIB, math.ceil(peak / width))
        ordered = sorted(points.items())
        slope = max(MIB, max(math.ceil((pb - pa) / (b - a))
                             for (a, pa), (b, pb) in zip(ordered, ordered[1:])))
        fixed = max(0, max(peak - slope * width for width, peak in ordered))
        return fixed, slope

    def choose(self, remaining, snapshot, *, fraction=.85, reserve_bytes=512 * MIB):
        # Driver-free bytes plus our own unused allocator reservation can be used.
        # Other processes' reservations must never be counted as available.
        reclaimable = max(0, snapshot["reserved_bytes"] - snapshot["allocated_bytes"])
        available = snapshot["free_bytes"] + reclaimable
        headroom = max(0, int(available * fraction) - reserve_bytes)
        fixed, per_context = self.estimate()
        capacity = max(1, int((headroom - fixed) // per_context))
        if self.failed_width is not None:
            if headroom > self.failed_headroom * 1.25:
                self.failed_width = None
            else:
                capacity = min(capacity, max(1, self.failed_width // 2))
        # Discover nonlinearity progressively, even when a single-context estimate
        # suggests that the whole round would fit. Keep the maximum proven width:
        # a final short tail must not reset the next round's growth to one.
        growth_limit = max(1, 2 * self.proven_width)
        width = max(1, min(remaining, capacity, growth_limit))
        return width, dict(available_bytes=int(available), usable_bytes=headroom,
            estimated_fixed_bytes=int(fixed), estimated_bytes_per_coalition=int(per_context),
            estimated_capacity=int(capacity), safety_fraction=fraction,
            reserve_bytes=reserve_bytes,
            reserve_satisfied_by_estimate=bool(headroom >= fixed + width * per_context), **snapshot)

    def observe(self, width, transient_peak):
        self.proven_width = max(self.proven_width, int(width))
        self.observations.append((int(width), max(0, int(transient_peak))))
        # Keep the worst sample at each width, avoiding per-round history growth.
        worst = {}
        for size, peak in self.observations:
            worst[size] = max(worst.get(size, 0), peak)
        self.observations = sorted(worst.items())

    def oom(self, width, headroom):
        self.failed_width = min(width, self.failed_width or width)
        self.failed_headroom = int(headroom)


class CudaMemory:
    """Measure a whole context operation: preprocessing, all KV and query blocks."""
    def __init__(self, device):
        self.device = torch.device(device)

    def snapshot(self):
        torch.cuda.synchronize(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        return dict(free_bytes=int(free), total_bytes=int(total),
            allocated_bytes=int(torch.cuda.memory_allocated(self.device)),
            reserved_bytes=int(torch.cuda.memory_reserved(self.device)))

    def begin(self):
        before = self.snapshot()
        torch.cuda.reset_peak_memory_stats(self.device)
        return before

    def finish(self, before):
        after = self.snapshot()
        peak = int(torch.cuda.max_memory_allocated(self.device))
        # Exclude persistent weights loaded during the first actual coalition.
        baseline = max(before["allocated_bytes"], after["allocated_bytes"])
        return max(0, peak - baseline), peak, after

    def recover(self):
        # Called after leaving the exception handler so the failed block's
        # traceback no longer retains context tensors/caches.
        gc.collect()
        torch.cuda.empty_cache()


def cuda_memory(device):
    return CudaMemory(device) if torch.device(device).type == "cuda" else None
