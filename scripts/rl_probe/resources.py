"""Bounded resource sampling with exact streaming mean/max and sampled quantiles."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'rl'))
from banana_residual.storage import RotatingJsonl, StorageBudgetError

METRICS = ('gpu_used_mib','owned_rss_sum_mib','gpu_temp_c','gpu_util_pct','gpu_power_w')


class StreamingStats:
    def __init__(self, capacity=512):
        self.capacity, self.n, self.mean, self.maximum = capacity, 0, 0., -math.inf
        self.sample = []
        self.rng = random.Random(0)

    def add(self, value):
        if not math.isfinite(value): return
        self.n += 1
        self.mean += (value-self.mean)/self.n
        self.maximum = max(self.maximum, value)
        if len(self.sample) < self.capacity: self.sample.append(value)
        else:
            index = self.rng.randrange(self.n)
            if index < self.capacity: self.sample[index] = value

    def summary(self):
        if not self.n: return None
        ordered = sorted(self.sample)
        def percentile(p):
            index = (len(ordered)-1)*p
            lo = int(index)
            return ordered[lo]+(ordered[min(lo+1,len(ordered)-1)]-ordered[lo])*(index-lo)
        return dict(n=self.n, mean=self.mean, max=self.maximum,
                    p50=percentile(.5), p95=percentile(.95),
                    quantiles=dict(method='deterministic_reservoir', approximate=self.n>self.capacity,
                                   sample_count=len(ordered), capacity=self.capacity, seed=0))


def stats(values):
    accumulator = StreamingStats()
    for value in values: accumulator.add(value)
    return accumulator.summary()


class ResourceMonitor:
    def __init__(self, output, reservoir_size=512, max_phases=32,
                 log_max_bytes=8*1024**2, log_backups=3):
        if reservoir_size < 1 or max_phases < 1: raise ValueError('invalid monitor bounds')
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if not (self.output/'phase.txt').exists(): self.phase = 'idle'
        self.collector = None
        self.exit_reason = "not_started"
        self.exit_error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.processes = {}
        self.aggregates = {}
        self.reservoir_size, self.max_phases = reservoir_size, max_phases
        self.log_max_bytes, self.log_backups = log_max_bytes, log_backups

    @property
    def phase(self):
        return (self.output/'phase.txt').read_text().strip()

    @phase.setter
    def phase(self, value):
        temporary = self.output/'phase.tmp'
        temporary.write_text(value)
        temporary.replace(self.output/'phase.txt')

    def start(self):
        (self.output/'monitor.stop').unlink(missing_ok=True)
        self.collector = subprocess.Popen([
            sys.executable, __file__, str(self.output), str(os.getpid()),
            str(psutil.Process().create_time()), str(self.reservoir_size),
            str(self.max_phases), str(self.log_max_bytes), str(self.log_backups)])

    def record(self, row):
        phase = row['phase']
        if phase not in self.aggregates and len(self.aggregates) >= self.max_phases-1:
            phase = '__other__'
        aggregate = self.aggregates.setdefault(phase, {k:StreamingStats(self.reservoir_size) for k in METRICS})
        for key in METRICS:
            if isinstance(row.get(key), (int,float)): aggregate[key].add(row[key])

    def run(self, parent_pid=None, parent_create_time=None):
        self.exit_reason = "stop"
        try:
            self._run(parent_pid, parent_create_time)
        except Exception as exc:
            self.exit_reason = "internal_error"
            self.exit_error = repr(exc)
            raise
        finally:
            (self.output/"monitor-status.json").write_text(json.dumps(dict(exit_reason=self.exit_reason,error=self.exit_error,wall_unix_s=time.time())))

    def _run(self, parent_pid=None, parent_create_time=None):
        try:
            root = psutil.Process(parent_pid or os.getpid())
            identity = root.create_time() if parent_create_time is None else parent_create_time
        except psutil.Error:
            self.exit_reason = "parent_gone"
            return
        with RotatingJsonl(self.output/'resources.jsonl', self.log_max_bytes, self.log_backups) as stream:
            while not self.stop.is_set() and not (self.output/'monitor.stop').exists():
                try:
                    if not root.is_running() or root.create_time() != identity or root.status() == psutil.STATUS_ZOMBIE:
                        self.exit_reason = "parent_gone"
                        break
                except psutil.Error:
                    self.exit_reason = "parent_gone"
                    break
                row = dict(wall_unix_s=time.time(), monotonic_s=time.monotonic(), phase=self.phase)
                try:
                    result = subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw',
                                             '--format=csv,noheader,nounits'], capture_output=True,text=True,timeout=3,check=True)
                    for key, value in zip(('gpu_used_mib','gpu_total_mib','gpu_util_pct','gpu_temp_c','gpu_power_w'),result.stdout.strip().splitlines()[0].split(',')):
                        try: row[key] = float(value)
                        except ValueError: row[key] = None
                except Exception as exc: row['gpu_error'] = repr(exc)
                try:
                    owned, live = [], {}
                    for process in [root]+root.children(recursive=True):
                        try:
                            if process.name() == 'nvidia-smi': continue
                            key = (process.pid,process.create_time())
                            tracked = self.processes.get(key,process)
                            owned.append(dict(pid=process.pid,rss_mib=tracked.memory_info().rss/2**20,cpu_pct=tracked.cpu_percent(None)))
                            live[key] = tracked
                        except psutil.Error: pass
                    self.processes = live
                    row.update(processes=owned,owned_rss_sum_mib=sum(p['rss_mib'] for p in owned),
                               host_available_mib=psutil.virtual_memory().available/2**20,
                               host_swap_used_mib=psutil.swap_memory().used/2**20)
                except psutil.Error as exc: row['error'] = repr(exc)
                self.record(row)
                try:
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()
                except StorageBudgetError as exc:
                    self.exit_reason = "disk_budget"
                    self.exit_error = str(exc)
                    break
                self.stop.wait(.5)

    def close(self):
        if self.collector is not None:
            (self.output/'monitor.stop').touch()
            try: self.collector.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.collector.terminate()
                try: self.collector.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.collector.kill()
                    self.collector.wait(timeout=2)
            path = self.output/'resource_summary.json'
            return json.loads(path.read_text()) if path.exists() else {}
        self.stop.set()
        if self.thread.is_alive(): self.thread.join(timeout=5)
        summary = {phase:{key:value.summary() for key,value in metrics.items()}
                   for phase,metrics in self.aggregates.items()}
        (self.output/'resource_summary.json').write_text(json.dumps(summary,indent=2))
        return summary


if __name__ == '__main__':
    monitor = ResourceMonitor(sys.argv[1], *map(int,sys.argv[4:]))
    try: monitor.run(int(sys.argv[2]), float(sys.argv[3]))
    finally: monitor.close()
