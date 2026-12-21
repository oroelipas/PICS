"""Best-effort process and GPU telemetry for one experiment execution.

Samples are flushed as JSON lines so a Slurm kill still leaves evidence. GPU
utilization is device-wide; VRAM attributed to this process tree is separate.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import threading
import time
import uuid

import psutil
from tfm_cc.models.resource_errors import classify_resource_failure


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


class ResourceMonitor:
    """Sample the current process tree and its GPU processes every few seconds."""

    def __init__(self, root, coordinate, *, interval_seconds=2.0):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        attempt = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        self.directory = Path(root) / attempt
        self.coordinate = dict(coordinate)
        self.interval_seconds = float(interval_seconds)
        self.phase = "preparation"
        self._process = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread = None
        self._stream = None
        self._nvml = None
        self._devices = []
        self._warnings = set()
        self._sample_count = 0
        self._peak_rss = None
        self._last_cpu_seconds = None
        self._cpu_sum = 0.0
        self._cpu_count = 0
        self._peak_cpu_percent = None
        self._minimum_available = None
        self._gpu_aggregates = {}
        self._started = None
        self._previous_cpu = None
        self._cpu_by_process = {}
        self._metadata = None

    def set_phase(self, phase):
        self.phase = str(phase)

    def _warn(self, message):
        self._warnings.add(str(message))

    def record_warning(self, message):
        self._warn(message)

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        self._started = time.monotonic()
        self._metadata = {
            "status": "running",
            "coordinate": self.coordinate,
            "started_utc": _utc_now(),
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "slurm_mem_per_node_mb": os.environ.get("SLURM_MEM_PER_NODE"),
            "slurm_mem_per_cpu_mb": os.environ.get("SLURM_MEM_PER_CPU"),
            "slurm_job_gpus": os.environ.get("SLURM_JOB_GPUS"),
            "slurm_gpus_on_node": os.environ.get("SLURM_GPUS_ON_NODE"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "sample_interval_seconds": self.interval_seconds,
        }
        _atomic_json(self.directory / "status.json", self._metadata)
        self._stream = (self.directory / "samples.jsonl").open("a", buffering=1)
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._devices = [pynvml.nvmlDeviceGetHandleByIndex(i)
                             for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception as error:
            self._warn(f"NVML unavailable: {type(error).__name__}: {error}")
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="exp8-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def _process_totals(self):
        processes = [self._process]
        try:
            processes.extend(self._process.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        pids, rss_bytes = set(), 0
        for process in processes:
            try:
                with process.oneshot():
                    pids.add(process.pid)
                    rss_bytes += process.memory_info().rss
                    times = process.cpu_times()
                    key = (process.pid, process.create_time())
                    self._cpu_by_process[key] = max(
                        self._cpu_by_process.get(key, 0.0), times.user + times.system
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return pids, rss_bytes, sum(self._cpu_by_process.values())

    def _gpu_samples(self, pids):
        if self._nvml is None:
            return []
        result = []
        for index, handle in enumerate(self._devices):
            try:
                processes = self._nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                own_vram = sum(int(item.usedGpuMemory) for item in processes
                               if item.pid in pids and item.usedGpuMemory is not None
                               and item.usedGpuMemory < 2**63)
                if not any(item.pid in pids for item in processes):
                    continue
                memory = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                utilization = self._nvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_uuid = self._nvml.nvmlDeviceGetUUID(handle)
                if isinstance(gpu_uuid, bytes):
                    gpu_uuid = gpu_uuid.decode()
                result.append({
                    "index": index,
                    "uuid": gpu_uuid,
                    "process_vram_bytes": own_vram,
                    "device_vram_used_bytes": int(memory.used),
                    "device_vram_total_bytes": int(memory.total),
                    "device_gpu_utilization_percent": int(utilization.gpu),
                    "device_memory_utilization_percent": int(utilization.memory),
                    "device_process_count": len(processes),
                })
            except Exception as error:
                self._warn(f"NVML sampling error on GPU {index}: {type(error).__name__}: {error}")
        return result

    def _sample(self):
        try:
            now = time.monotonic()
            pids, rss_bytes, cpu_seconds = self._process_totals()
            cpu_percent = None
            if self._previous_cpu is not None:
                previous_time, previous_seconds = self._previous_cpu
                interval = now - previous_time
                if interval > 0:
                    cpu_percent = max(0.0, 100.0 * (cpu_seconds - previous_seconds) / interval)
            self._previous_cpu = (now, cpu_seconds)
            sample = {
                "timestamp_utc": _utc_now(),
                "elapsed_seconds": now - self._started,
                "phase": self.phase,
                "process_count": len(pids),
                "process_tree_rss_bytes": rss_bytes,
                "process_tree_cpu_seconds": cpu_seconds,
                "process_tree_cpu_percent_one_core_100": cpu_percent,
                "node_memory_available_bytes": psutil.virtual_memory().available,
                "gpus": self._gpu_samples(pids),
            }
            self._stream.write(json.dumps(sample, allow_nan=False) + "\n")
            self._stream.flush()
            self._sample_count += 1
            self._peak_rss = max(self._peak_rss or 0, rss_bytes)
            self._last_cpu_seconds = cpu_seconds
            available = sample["node_memory_available_bytes"]
            self._minimum_available = min(self._minimum_available, available) if self._minimum_available is not None else available
            if cpu_percent is not None:
                self._cpu_sum += cpu_percent
                self._cpu_count += 1
                self._peak_cpu_percent = max(self._peak_cpu_percent or 0.0, cpu_percent)
            for gpu in sample["gpus"]:
                aggregate = self._gpu_aggregates.setdefault(gpu["uuid"], {
                    "uuid": gpu["uuid"], "index": gpu["index"], "samples": 0,
                    "process_peak_vram_bytes": 0,
                    "device_peak_vram_used_bytes": 0,
                    "device_vram_total_bytes": gpu["device_vram_total_bytes"],
                    "gpu_utilization_sum": 0,
                    "device_peak_gpu_utilization_percent": 0,
                    "peak_device_process_count": 0,
                })
                aggregate["samples"] += 1
                aggregate["process_peak_vram_bytes"] = max(aggregate["process_peak_vram_bytes"], gpu["process_vram_bytes"])
                aggregate["device_peak_vram_used_bytes"] = max(aggregate["device_peak_vram_used_bytes"], gpu["device_vram_used_bytes"])
                aggregate["gpu_utilization_sum"] += gpu["device_gpu_utilization_percent"]
                aggregate["device_peak_gpu_utilization_percent"] = max(aggregate["device_peak_gpu_utilization_percent"], gpu["device_gpu_utilization_percent"])
                aggregate["peak_device_process_count"] = max(aggregate["peak_device_process_count"], gpu["device_process_count"])
        except Exception as error:
            self._warn(f"Resource sample failed: {type(error).__name__}: {error}")

    def _loop(self):
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def finish(self, *, status, error=None):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds + 2.0)
        self._sample()
        if self._stream is not None:
            self._stream.close()
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception as shutdown_error:
                self._warn(f"NVML shutdown failed: {type(shutdown_error).__name__}: {shutdown_error}")
        gpu_summary = []
        for _, aggregate in sorted(self._gpu_aggregates.items()):
            row = dict(aggregate)
            row["device_mean_gpu_utilization_percent"] = row.pop("gpu_utilization_sum") / row["samples"]
            gpu_summary.append(row)
        if self._nvml is not None and not gpu_summary and os.environ.get("CUDA_VISIBLE_DEVICES"):
            self._warn("No GPU process from this process tree was observed; GPU usage is unavailable.")
        result = {
            **self._metadata,
            "status": status,
            "coordinate": self.coordinate,
            "finished_utc": _utc_now(),
            "duration_seconds": time.monotonic() - self._started,
            "sample_count": self._sample_count,
            "process_tree_peak_rss_bytes": self._peak_rss,
            "process_tree_cpu_seconds": self._last_cpu_seconds,
            "process_tree_mean_cpu_percent_one_core_100": self._cpu_sum / self._cpu_count if self._cpu_count else None,
            "process_tree_peak_cpu_percent_one_core_100": self._peak_cpu_percent,
            "node_minimum_memory_available_bytes": self._minimum_available,
            "gpus": gpu_summary,
            "warnings": sorted(self._warnings),
            "failure": None if error is None else {
                "type": type(error).__name__,
                "message": str(error),
                "resource_category": classify_resource_failure(error),
            },
            "samples_file": "samples.jsonl",
        }
        _atomic_json(self.directory / "summary.json", result)
        _atomic_json(self.directory / "status.json", result)
        return result
