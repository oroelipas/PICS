"""Synchronized inference-stage wall/CPU timing, separate from resource sampling."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import psutil
import torch

from tfm_cc.supervised_context_selection.evaluators import TabDPTClassifierAdapter


class InferenceStageRecorder:
    """Record inclusive and exclusive spans without double-counting model load.

    GPU utilization is sampled by ResourceMonitor. CUDA memory here is an
    allocator snapshot, not total process VRAM. CPU time includes all threads of
    this process; wall time is synchronized before and after each CUDA span.
    """
    def __init__(self, path, *, device="cpu"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.device = torch.device(device)
        self.totals = {}
        self._stack = []
        self._started = time.perf_counter()
        self._process = psutil.Process()

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, stage):
        self._synchronize()
        frame = dict(start=time.perf_counter(), cpu=time.process_time(), child_wall=0.0, child_cpu=0.0)
        self._stack.append(frame)
        success = False
        try:
            yield
            success = True
        finally:
            self._synchronize()
            wall, cpu = time.perf_counter() - frame['start'], time.process_time() - frame['cpu']
            self._stack.pop()
            if self._stack:
                self._stack[-1]['child_wall'] += wall
                self._stack[-1]['child_cpu'] += cpu
            exclusive = max(0.0, wall - frame['child_wall'])
            exclusive_cpu = max(0.0, cpu - frame['child_cpu'])
            total = self.totals.setdefault(stage, dict(calls=0, wall_seconds=0., cpu_seconds=0.,
                                                     exclusive_wall_seconds=0., exclusive_cpu_seconds=0.))
            total['calls'] += 1
            total['wall_seconds'] += wall
            total['cpu_seconds'] += cpu
            total['exclusive_wall_seconds'] += exclusive
            total['exclusive_cpu_seconds'] += exclusive_cpu
            record = dict(stage=stage, success=success, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=frame['start'] - self._started, wall_seconds=wall, cpu_seconds=cpu,
                exclusive_wall_seconds=exclusive, exclusive_cpu_seconds=exclusive_cpu,
                cpu_percent_one_core_100=100 * cpu / wall if wall else None,
                process_rss_bytes=self._process.memory_info().rss)
            if self.device.type == 'cuda':
                record.update(cuda_allocated_bytes=torch.cuda.memory_allocated(self.device),
                              cuda_reserved_bytes=torch.cuda.memory_reserved(self.device))
            with self.path.open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')

    def summary(self):
        return dict(stages=self.totals, file=str(self.path),
                    scope='synchronized wall and process CPU; use exclusive spans for nonoverlapping totals')


class ProfiledTabDPTClassifierAdapter(TabDPTClassifierAdapter):
    """Same backend/data/cache behavior, with separate load/fit/predict spans."""
    def __init__(self, recorder, **kwargs):
        self.recorder = recorder
        super().__init__(**kwargs)

    def _create_model(self):
        with self.recorder.measure('model_load'):
            return super()._create_model()

    def fit(self, X, y):
        with self.recorder.measure('fit'):
            return super().fit(X, y)

    def predict_proba(self, X):
        with self.recorder.measure('predict'):
            return super().predict_proba(X)
