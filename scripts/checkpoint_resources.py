"""Run one owned GPU phase with externally sampled resource/error limits.

Allocator budgets and sampled limits are not a global hard VRAM reservation.
This monitor never resets a GPU, changes power settings, or kills other jobs.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
POWER = Path('/sys/bus/pci/devices/0000:01:00.0/power/control')


def bounded_command(argv, timeout=3):
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
    try:
        out, err = child.communicate(timeout=timeout)
    except BaseException as exc:
        try: child.kill()
        except ProcessLookupError: pass
        try: child.communicate(timeout=1)
        except subprocess.TimeoutExpired: pass
        if isinstance(exc, subprocess.TimeoutExpired):
            raise RuntimeError('Resource probe timed out: ' + argv[0]) from exc
        raise
    if child.returncode:
        raise RuntimeError('Resource probe failed: ' + err.strip())
    return out


def resource_snapshot(output):
    raw = bounded_command(['nvidia-smi', '-i', '0000:01:00.0',
                           '--query-gpu=memory.used,memory.total,memory.free',
                           '--format=csv,noheader,nounits'])
    used, total, free = [float(v.strip()) for v in raw.strip().split(',')]
    apps = bounded_command(['nvidia-smi', '-i', '0000:01:00.0',
                            '--query-compute-apps=pid', '--format=csv,noheader,nounits'])
    memory = {line.split(':')[0]: float(line.split()[1])
              for line in Path('/proc/meminfo').read_text().splitlines()}
    filesystem = os.statvfs(output)
    journal = bounded_command(['journalctl', '-b', '0', '-k', '--no-pager', '-o', 'cat'])
    return {'time': datetime.now().astimezone().isoformat(),
            'gpu_used_mib': used, 'gpu_total_mib': total, 'gpu_free_mib': free,
            'compute_pids': [int(s) for s in apps.splitlines() if s.strip()],
            'ram_available_mib': memory['MemAvailable'] / 1024,
            'disk_free_gib': filesystem.f_bavail * filesystem.f_frsize / 1024**3,
            'runtime_power_control': POWER.read_text().strip(),
            'xids': [s for s in journal.splitlines() if 'NVRM: Xid' in s]}


def check_resources(sample, *, startup=False, gpu_limit_mib=6144):
    for key in ['gpu_used_mib', 'gpu_total_mib', 'gpu_free_mib',
                'ram_available_mib', 'disk_free_gib']:
        if not math.isfinite(sample[key]) or sample[key] < 0:
            raise RuntimeError('Unknown/nonfinite resource measurement: ' + key)
    if sample['gpu_used_mib'] > gpu_limit_mib:
        raise RuntimeError('Total GPU usage exceeded sampled budget')
    if sample['ram_available_mib'] < 4096 or sample['disk_free_gib'] < 12:
        raise RuntimeError('Insufficient system RAM or disk reserve')
    if sample['runtime_power_control'] != 'on':
        raise RuntimeError('Runtime D3 must be temporarily disabled before this recovery experiment')
    if sample['xids']:
        raise RuntimeError('Current boot contains a GPU Xid; do not continue GPU phases')
    if startup and (sample['compute_pids'] or sample['gpu_free_mib'] < gpu_limit_mib):
        raise RuntimeError('GPU is not idle or has insufficient free memory')


def enable_subreaper():
    # Adopt and reap orphaned descendants of our worker, including a leader
    # that exited before its TERM-ignoring descendant. Linux PR_SET_CHILD_SUBREAPER.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot enable owned-descendant reaping')


def launch_owned(argv, **kwargs):
    child = subprocess.Popen(argv, start_new_session=True, **kwargs)
    child._checkpoint_owned_group = child.pid
    return child


def group_gone(pgid):
    try: os.killpg(pgid, 0)
    except ProcessLookupError: return True
    return False


def stop_owned_process(child, grace=12):
    if not isinstance(child, subprocess.Popen) or type(child.pid) is not int or child.pid <= 1:
        raise ValueError('Only an actual privately started Popen process can be stopped')
    if child.pid == os.getpgrp():
        raise ValueError('Refuse to signal the resource guard process group')
    child.poll()
    if getattr(child, '_checkpoint_owned_group', None) != child.pid:
        if child.returncode is not None:
            if group_gone(child.pid): return
            raise ValueError('Exited leader has no recorded private-group ownership')
        if os.getpgid(child.pid) != child.pid:
            raise ValueError('Refuse to signal a process without its own session/group')
        child._checkpoint_owned_group = child.pid
    def reap():
        child.poll()  # Reap the leader first, preserving its Popen return code.
        if child.returncode is not None:
            while True:
                try: adopted, _ = os.waitpid(-child.pid, os.WNOHANG)
                except ChildProcessError: break
                if adopted == 0: break
    interruptions = []
    for sig, duration in [(signal.SIGTERM, grace), (signal.SIGKILL, 3)]:
        end = time.monotonic() + duration
        sent = False
        while True:
            try:
                reap()
                if group_gone(child.pid): return interruptions
                if not sent:
                    try: os.killpg(child.pid, sig)
                    except ProcessLookupError: pass
                    sent = True
                if time.monotonic() < end:
                    time.sleep(min(.02, max(0, end-time.monotonic())))
            except KeyboardInterrupt as exc:
                interruptions.append('cleanup: ' + repr(exc))
            if time.monotonic() >= end: break
    reap()
    if group_gone(child.pid): return interruptions
    raise RuntimeError('Owned process group survived bounded cleanup')


def reap_adopted_children(child):
    # This standalone guard starts only its worker and synchronous probes.
    # Once the worker has exited, any remaining direct children are its
    # adopted descendants. Reap those that exited, including separate sessions.
    child.poll()
    path = Path(f'/proc/{os.getpid()}/task/{os.getpid()}/children')
    for pid in map(int, path.read_text().split()):
        if pid == child.pid: continue
        try: os.waitpid(pid, os.WNOHANG)
        except ChildProcessError: pass
    return [pid for pid in map(int,path.read_text().split()) if pid != child.pid]


def finish_owned_worker(child, snapshot, record, *, seconds=60):
    errors = []
    try: errors.extend(stop_owned_process(child) or [])
    except BaseException as exc:
        errors.append('cleanup: ' + repr(exc))
        # If interruption occurred before the protected cleanup loop, still
        # perform an immediate bounded KILL before starting exit observation.
        try: errors.extend(stop_owned_process(child, grace=0) or [])
        except BaseException as retry: errors.append('cleanup retry: ' + repr(retry))
    # The historical Xid occurred after exit. Observe failed and interrupted
    # workers too, continuing observation even if an individual probe fails.
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        try:
            reap_adopted_children(child)
            record(snapshot())
        except BaseException as exc: errors.append(repr(exc))
        try: time.sleep(min(1, max(0, seconds - (time.monotonic()-start))))
        except BaseException as exc: errors.append(repr(exc))
    elapsed = time.monotonic() - start
    remaining = reap_adopted_children(child)
    return {'post_worker_exit_observation_s': elapsed,
            'post_worker_exit_observation_complete': elapsed >= seconds,
            'post_worker_exit_observation_errors': errors,
            'owned_process_group_gone': group_gone(child.pid),
            'remaining_owned_descendant_pids':remaining,
            'owned_descendants_gone':not remaining}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-limit-mib', type=int, default=6144)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not argv or not 2048 <= args.gpu_limit_mib <= 6144:
        raise ValueError('Command and GPU budget between 2048 and 6144 MiB required')
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    child = None
    samples = []
    error = None
    caught = None
    observation = {'post_worker_exit_observation_s':0,
                   'post_worker_exit_observation_complete':False,
                   'post_worker_exit_observation_errors':[],
                   'owned_process_group_gone':None, 'owned_descendants_gone':None,
                   'remaining_owned_descendant_pids':[]}
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Owned resource guard interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    with (args.output/'worker.log').open('w') as log, (args.output/'resources.jsonl').open('w') as trace:
        def record(sample):
            trace.write(json.dumps(sample)+'\n'); trace.flush(); samples.append(sample)
        def post_exit_snapshot():
            sample = resource_snapshot(args.output)
            record(sample)
            check_resources(sample, gpu_limit_mib=args.gpu_limit_mib)
            if sample['compute_pids']:
                raise RuntimeError('Compute clients remain after worker cleanup')
            return sample
        try:
            enable_subreaper()
            initial = resource_snapshot(args.output)
            record(initial)
            check_resources(initial, startup=True, gpu_limit_mib=args.gpu_limit_mib)
            (args.output/'launch.json').write_text(json.dumps(
                {'argv': argv, 'gpu_limit_mib': args.gpu_limit_mib,
                 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                 'limits_are_sampled_not_a_global_allocator_cap': True,
                 'initial': initial}, indent=2)+'\n')
            child = launch_owned(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, 'OMP_NUM_THREADS':'1',
                                      'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            (args.output/'owned-process.json').write_text(json.dumps({'pid':child.pid,'pgid':child.pid})+'\n')
            while child.poll() is None:
                sample = resource_snapshot(args.output)
                record(sample)
                check_resources(sample, gpu_limit_mib=args.gpu_limit_mib)
                time.sleep(1)
            if child.returncode != 0:
                raise RuntimeError('GPU phase returned ' + str(child.returncode))
        except BaseException as exc:
            error, caught = repr(exc), exc
        finally:
            if child is not None:
                # post_exit_snapshot records even samples that fail the limit
                # check. Avoid double recording by using a no-op sink here.
                observation = finish_owned_worker(child, post_exit_snapshot, lambda sample: None)
        passed = (error is None and child is not None and child.returncode == 0
                  and observation['post_worker_exit_observation_complete']
                  and not observation['post_worker_exit_observation_errors']
                  and observation['owned_process_group_gone'] is True
                  and observation['owned_descendants_gone'] is True)
        (args.output/'result.json').write_text(json.dumps(
            {'status':'passed' if passed else 'failed', 'error':error,
             'owned_pid':None if child is None else child.pid,
             'returncode':None if child is None else child.returncode,
             'gpu_peak_sampled_mib': max((s['gpu_used_mib'] for s in samples),default=None),
             'minimum_ram_available_mib':min((s['ram_available_mib'] for s in samples),default=None),
             'samples':len(samples), **observation},indent=2)+'\n')
    if not passed:
        raise RuntimeError(error or 'Post-exit resource observation or cleanup failed') from caught


if __name__ == '__main__': main()
