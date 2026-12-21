"""VRAM-aware independent SFLSDE budget processes (execution policy only)."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time
import uuid

GIB = 1024 ** 3


def install_campaign_overlay(source):
    """Preserve frozen model/OOF code while using the reviewed budget executor."""
    name = 'tfm_cc.supervised_context_selection.synthetic_campaign'
    source = Path(source).resolve()
    existing = sys.modules.get(name)
    if existing is not None and Path(existing.__file__).resolve() == source:
        return existing
    search_source = source.with_name("search.py")
    if search_source.is_file():
        # A packaged execution overlay carries its helper alongside the campaign.
        search_name = "tfm_cc.pics.search"
        search_spec = importlib.util.spec_from_file_location(search_name, search_source)
        search_module = importlib.util.module_from_spec(search_spec)
        sys.modules[search_name] = search_module
        search_spec.loader.exec_module(search_module)
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    setattr(sys.modules["tfm_cc.supervised_context_selection"], "synthetic_campaign", module)
    spec.loader.exec_module(module)
    return module


def release_cuda_cache():
    gc.collect()
    # Never create a parent CUDA context for CPU-only tests/custom evaluators.
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def memory_capacity():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Budget GPU profiling requires CUDA')
    free, total = torch.cuda.mem_get_info()
    return int(free), int(total)


def admit(pending, active_costs, costs, *, free_bytes, total_bytes, max_workers,
          headroom=0.15, factor=1.25):
    """Conservative, deterministic bin packing of measured per-process peaks."""
    if max_workers < 1 or not 0 <= headroom < 1 or factor < 1:
        raise ValueError('Invalid budget admission policy')
    available = max(0, free_bytes - total_bytes * headroom - sum(active_costs))
    chosen = []
    ordered = sorted(pending, key=lambda label: costs[label])
    for label in ordered:
        cost = int(math.ceil(costs[label] * factor))
        if len(active_costs) + len(chosen) < max_workers and cost <= available:
            chosen.append(label)
            available -= cost
    # A successful standalone probe is stronger evidence than the multiplicative
    # concurrency margin. Permit one alone when the measured peak + reserve fits.
    if not chosen and not active_costs and pending:
        label = ordered[0]
        if costs[label] <= free_bytes - total_bytes * headroom:
            chosen = [label]
    return chosen


def _owned_unlock(path, pid, owner_token=None):
    try:
        content = json.loads(Path(path).read_text())
        owned = isinstance(content, dict) and (
            content.get('owner_token') == owner_token if owner_token and content.get('owner_token')
            else content.get('pid') == pid)
        if owned:
            Path(path).unlink()
    except (OSError, ValueError):
        pass


def schedule(labels, costs, directory, launch, *, free_bytes, total_bytes,
             max_workers=4, headroom=0.15, factor=1.25, poll_seconds=0.1,
             lock_directory=None):
    """Run admitted children; only GPU OOM triggers bounded concurrency recovery.

    launch(label, attempt) returns (Popen, report_path, log_stream). Reports use
    status=complete/failed and resource_failure=gpu_out_of_memory/allocation_failed.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    events, completed, active, pending = [], set(), {}, list(labels)
    attempts = {label: 0 for label in labels}
    cap = max_workers
    interrupted = False
    def stop(*_):
        nonlocal interrupted
        interrupted = True
    handlers = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    def persist():
        (directory / 'scheduler.json').write_text(json.dumps(dict(
            requested_workers=max_workers, effective_cap=cap, free_bytes=free_bytes,
            total_bytes=total_bytes, headroom=headroom, safety_factor=factor,
            measured_peak_bytes=costs, completed=sorted(completed), events=events), indent=2)+'\n')
    def terminate():
        for child, _, stream in active.values():
            if child.poll() is None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
        for label, (child, _, stream) in active.items():
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            stream.close()
            if lock_directory is not None:
                _owned_unlock(Path(lock_directory) / f'{label}.running', child.pid,
                              owner_token=f'{directory.name}:{label}:{attempts[label]}')
        active.clear()
    try:
        while pending or active:
            if interrupted:
                raise KeyboardInterrupt('Budget execution interrupted')
            chosen = admit(pending, [math.ceil(costs[x]*factor) for x in active], costs,
                           free_bytes=free_bytes, total_bytes=total_bytes, max_workers=cap,
                           headroom=headroom, factor=factor)
            for label in chosen:
                attempts[label] += 1
                active[label] = launch(label, attempts[label])
                pending.remove(label)
                events.append(dict(event='start', label=label, attempt=attempts[label],
                                   pid=active[label][0].pid, time=time.time(), active=len(active)))
                persist()
            if pending and not active:
                raise RuntimeError(f'No budget fits measured VRAM with reserved headroom: {pending}')
            recovering = False
            changed = False
            for label, (child, report_path, stream) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                stream.close()
                changed = True
                report = json.loads(Path(report_path).read_text()) if Path(report_path).is_file() else {}
                events.append(dict(event='exit', label=label, returncode=code,
                                   time=time.time(), report=report))
                if code == 0 and report.get('status') == 'complete':
                    completed.add(label)
                    del active[label]
                    continue
                reason = report.get('resource_failure')
                if reason in {'gpu_out_of_memory', 'gpu_allocation_failed'} and cap > 1 and len(active) > 1:
                    # Every in-flight search is restarted from its original seed;
                    # completed contexts remain committed and are not recomputed.
                    cap -= 1
                    retry = [x for x in labels if x not in completed]
                    terminate()
                    pending = retry
                    events.append(dict(event='oom_reduce', failed_budget=label, effective_cap=cap,
                                       time=time.time()))
                    persist()
                    recovering = True
                    break
                raise RuntimeError(f'Budget {label} failed (exit {code}): {report}')
            if not recovering:
                if changed:
                    persist()
                time.sleep(poll_seconds)
    finally:
        terminate()
        persist()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return completed


def _worker_memory_peak():
    import torch
    if not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    reserved = torch.cuda.memory_reserved()
    peak = torch.cuda.max_memory_reserved()
    # NVML includes CUDA context/library overhead omitted by the Torch allocator.
    process_bytes = None
    try:
        import pynvml
        pynvml.nvmlInit()
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if process.pid == os.getpid():
                    if not 0 < int(process.usedGpuMemory) < 2*torch.cuda.get_device_properties(0).total_memory:
                        continue
                    process_bytes = max(process_bytes or 0, int(process.usedGpuMemory))
        pynvml.nvmlShutdown()
    except Exception:
        pass
    overhead = max(0, process_bytes-reserved) if process_bytes is not None else GIB
    return int(peak + overhead)


def run_budget_searches(shared, budgets, *, resource_monitor=None):
    if not budgets:
        return []
    from .synthetic_campaign import _run_budget_search, _load_completed_search
    requested = os.environ.get('SFLSDE_BUDGET_WORKERS', 'auto')
    maximum = int(os.environ.get('SFLSDE_BUDGET_MAX_WORKERS', '4'))
    cpus = int(os.environ.get('SFLSDE_BUDGET_CPUS', '2'))
    if maximum < 1 or cpus < 1 or (requested != 'auto' and not requested.isdigit()):
        raise ValueError('Invalid budget worker configuration')
    maximum = min(maximum, len(budgets), int(requested) if requested != 'auto' else maximum)
    if maximum < 1:
        raise ValueError('Budget concurrency must be positive')
    device = str(shared['search_model'].get('device', 'cuda'))
    # Custom factories are predominantly CPU fixtures and need not be picklable.
    if not device.startswith('cuda') or (shared['search_evaluator_factory'] is not None and requested == 'auto'):
        maximum = 1
    allocated = int(os.environ.get('SLURM_CPUS_PER_TASK', maximum * cpus))
    maximum = min(maximum, allocated // cpus)
    if maximum < 1:
        raise ValueError('Insufficient CPUs for even one budget worker')
    if maximum == 1:
        rows = []
        for budget in budgets:
            if resource_monitor is not None:
                resource_monitor.set_phase(f'search:{budget.label}')
            rows.append(_run_budget_search(dict(shared, budget=budget)))
        return rows
    pending, existing = [], {}
    for budget in budgets:
        unit = _load_completed_search(shared['search_dir']/f'{budget.label}.json',
                                      shared['context_dir']/f'{budget.label}.npz')
        if unit is not None:
            if not shared['resume']:
                raise FileExistsError(f'Completed budget {budget.label}; use resume')
            existing[budget.label] = unit
        else:
            if (shared['search_dir']/f'{budget.label}.running').exists():
                raise FileExistsError(f'Budget {budget.label} already has a running lock')
            pending.append(budget)
    if not pending:
        return [existing[b.label] for b in budgets]
    directory = shared['directory']/'budget_execution'/uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).with_name('synthetic_campaign.py')
    payload = directory/'shared.pkl'
    with payload.open('wb') as stream:
        pickle.dump(dict(shared=shared, budgets={b.label: b for b in pending}), stream,
                    protocol=pickle.HIGHEST_PROTOCOL)
    uv = os.environ.get('UV_BIN', str(Path.home()/'.local/bin/uv'))
    project = os.environ.get('LUCOS_UV_PROJECT', str(Path(__file__).resolve().parents[3]))
    base = [uv, 'run', '--project', project, '--frozen', '--no-sync', 'python',
            str(Path(__file__).resolve()), '--payload', str(payload), '--campaign-source', str(source)]
    env = dict(os.environ)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[key] = str(cpus)
    costs = {}
    def interrupt(*_):
        raise KeyboardInterrupt("Budget execution interrupted")
    handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        # Profile the complete initial population in disposable processes. Search
        # starts fresh, so this never advances a scientific optimizer/model RNG.
        for budget in pending:
            if resource_monitor is not None:
                resource_monitor.set_phase(f'budget_memory_probe:{budget.label}')
            report = directory/f'{budget.label}.probe.json'
            with (directory/f'{budget.label}.probe.log').open('w') as log:
                child = subprocess.Popen(base + ['--budget', budget.label, '--mode', 'probe',
                                                 '--report', str(report)], env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = child.wait()
                except BaseException:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait()
                    raise
            result = json.loads(report.read_text()) if report.is_file() else {}
            if code or result.get('status') != 'complete' or result.get('peak_bytes', 0) <= 0:
                raise RuntimeError(f'Memory probe failed for {budget.label}: {result}')
            costs[budget.label] = int(result['peak_bytes'])
        release_cuda_cache()
        free, total = memory_capacity()
        if resource_monitor is not None:
            resource_monitor.set_phase('search:parallel_budgets')
        def launch(label, attempt):
            report = directory/f'{label}.attempt_{attempt}.json'
            stream = (directory/f'{label}.attempt_{attempt}.log').open('w')
            child_env = dict(env, SFLSDE_BUDGET_OWNER_TOKEN=f'{directory.name}:{label}:{attempt}')
            try:
                child = subprocess.Popen(base + ['--budget', label, '--mode', 'search',
                                                 '--report', str(report), *( ['--retry'] if attempt > 1 else [])], env=child_env, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            except BaseException:
                stream.close()
                raise
            return child, report, stream
        schedule([b.label for b in pending], costs, directory, launch, free_bytes=free,
                 total_bytes=total, max_workers=maximum,
                 headroom=float(os.environ.get('SFLSDE_BUDGET_HEADROOM', '0.15')),
                 factor=float(os.environ.get('SFLSDE_BUDGET_MEMORY_FACTOR', '1.25')),
                 lock_directory=shared['search_dir'])
        for budget in pending:
            unit = _load_completed_search(shared['search_dir']/f'{budget.label}.json',
                                          shared['context_dir']/f'{budget.label}.npz')
            if unit is None:
                raise RuntimeError(f'Budget {budget.label} did not commit a valid context')
            existing[budget.label] = unit
        return [existing[b.label] for b in budgets]
    finally:
        # This is a transport file, not a checkpoint: retain measurements, logs,
        # contexts and identities, but do not accumulate duplicate raw datasets.
        payload.unlink(missing_ok=True)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def worker_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--campaign-source', type=Path, required=True)
    parser.add_argument('--budget', required=True)
    parser.add_argument('--mode', choices=('probe', 'search'), required=True)
    parser.add_argument('--retry', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    # Register this runtime under its package name before importing an overlay
    # into an older, frozen scientific checkout. Never modify that checkout.
    import tfm_cc.supervised_context_selection
    sys.modules['tfm_cc.supervised_context_selection.parallel_budgets'] = sys.modules[__name__]
    campaign = install_campaign_overlay(args.campaign_source)
    from tfm_cc.supervised_context_selection.resource_monitor import ResourceMonitor, classify_resource_failure
    monitor = ResourceMonitor(args.report.parent/'telemetry',
                              dict(budget=args.budget, mode=args.mode), interval_seconds=0.25).start()
    status, error, result = 'failed', None, {}
    try:
        # Internal, invocation-owned pickle; never load user/external payloads.
        with args.payload.open('rb') as stream:
            payload = pickle.load(stream)
        shared = dict(payload['shared'])
        if args.retry:
            shared['resume'] = True
        budget = payload['budgets'][args.budget]
        monitor.set_phase(f'{args.mode}:{args.budget}')
        campaign._run_budget_search(dict(shared, budget=budget), profile=args.mode == 'probe')
        result = dict(status='complete', peak_bytes=_worker_memory_peak())
        status = 'complete'
    except BaseException as exc:
        error = exc
        result = dict(status='failed', type=type(exc).__name__, message=str(exc),
                      resource_failure=classify_resource_failure(exc))
    finally:
        monitor.finish(status=status, error=error)
        args.report.write_text(json.dumps(result, indent=2)+'\n')
    return int(status != 'complete')


if __name__ == '__main__':
    raise SystemExit(worker_main())
