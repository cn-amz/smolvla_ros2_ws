import json
from pathlib import Path
import pytest
from banana_residual import checkpoint


def test_rotation_and_disk_guard(tmp_path):
    from banana_residual.storage import RotatingJsonl, StorageBudgetError
    with RotatingJsonl(tmp_path/'events.jsonl', max_bytes=64, backup_count=2, min_free_bytes=0) as out:
        for i in range(100): out.write(json.dumps({'i':i})+'\n')
    files=list(tmp_path.glob('events.jsonl*'))
    assert len(files)==3 and all(p.stat().st_size<=64 for p in files)
    with pytest.raises(StorageBudgetError):
        with RotatingJsonl(tmp_path/'blocked', min_free_bytes=10**30) as out: out.write('x')
    with RotatingJsonl(tmp_path/'tiny', max_bytes=2,min_free_bytes=0) as out:
        with pytest.raises(StorageBudgetError): out.write('too large')


def test_retention_preserves_failure_groups_and_unregistered(tmp_path):
    from banana_residual.storage import ArtifactRetention
    historic=tmp_path/'historical'; historic.write_text('safe')
    retention=ArtifactRetention(tmp_path,keep_recent=2,keep_failures=1)
    for i in range(10):
        paths=[tmp_path/f'{i}.{suffix}' for suffix in ['json','npz']]
        for p in paths:p.write_text('data')
        retention.register(paths,failed=i in [1,5])
    assert {p.name for p in tmp_path.iterdir()}=={'historical','5.json','5.npz','8.json','8.npz','9.json','9.npz'}


def test_monitor_streams_bounded_exact_mean_and_approximate_quantiles(tmp_path):
    from scripts.rl_probe.resources import ResourceMonitor
    monitor=ResourceMonitor(tmp_path,reservoir_size=32,max_phases=3)
    for i in range(10000): monitor.record({'phase':f'p{i%10}','gpu_used_mib':i})
    summary=monitor.close()
    assert len(summary)<=3
    metrics=[v['gpu_used_mib'] for v in summary.values()]
    assert sum(m['n'] for m in metrics)==10000
    assert sum(m['mean']*m['n'] for m in metrics)==pytest.approx(49995000)
    assert max(m['max'] for m in metrics)==9999
    assert all(m['quantiles']['sample_count']<=32 and m['quantiles']['method']=='deterministic_reservoir' for m in metrics)


def test_monitor_constructor_preserves_existing_phase_and_log(tmp_path):
    from scripts.rl_probe.resources import ResourceMonitor
    (tmp_path/'phase.txt').write_text('training')
    (tmp_path/'resources.jsonl').write_text('historic\n')
    monitor=ResourceMonitor(tmp_path)
    assert monitor.phase=='training'
    monitor.run(parent_pid=999999999)
    assert (tmp_path/'resources.jsonl').read_text()=='historic\n'


def test_checkpoint_only_prunes_complete_pairs(tmp_path):
    class Policy:
        def parameters(self): return []
    class Model:
        policy=Policy(); _n_updates=0; num_timesteps=0
        def save(self,path):Path(path).write_bytes(b'model')
    class Normalizer:
        def save(self,path):Path(path).write_bytes(b'stats')
    model=Model()
    (tmp_path/'update_00000000.zip').write_bytes(b'orphan')
    (tmp_path/'final.zip').write_bytes(b'final')
    for i in range(1,6):
        model.num_timesteps=i
        checkpoint.save_bundle(model,Normalizer(),tmp_path,keep_last=2,min_free_bytes=0)
    assert {p.name for p in tmp_path.glob('*.zip')}=={'update_00000000.zip','update_00000004.zip','update_00000005.zip','final.zip'}
    latest=json.loads((tmp_path/'checkpoint_latest.json').read_text())
    assert Path(latest['model']).exists() and Path(latest['normalization']).exists()


def test_monitor_parent_identity_and_death_stop_collection(tmp_path):
    import os
    import subprocess
    import sys
    import time
    import psutil
    from scripts.rl_probe.resources import ResourceMonitor
    monitor=ResourceMonitor(tmp_path/'identity')
    monitor.run(os.getpid(), psutil.Process().create_time()-1)
    assert not monitor.aggregates
    parent=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
    output=tmp_path/'death'
    output.mkdir()
    collector=subprocess.Popen([sys.executable, 'scripts/rl_probe/resources.py', str(output), str(parent.pid), str(psutil.Process(parent.pid).create_time())])
    try:
        time.sleep(.3)
        parent.terminate()
        parent.wait(timeout=3)
        collector.wait(timeout=6)
        assert collector.returncode==0
        assert (output/'resource_summary.json').exists()
    finally:
        for process in (parent,collector):
            if process.poll() is None: process.kill(); process.wait()


def test_failed_checkpoint_commit_preserves_old_bundles(tmp_path, monkeypatch):
    class Policy:
        def parameters(self): return []
    class Model:
        policy=Policy(); _n_updates=0; num_timesteps=1
        def save(self,path):Path(path).write_bytes(b'model')
    class Normalizer:
        def save(self,path):Path(path).write_bytes(b'stats')
    model=Model()
    checkpoint.save_bundle(model,Normalizer(),tmp_path,keep_last=1,min_free_bytes=0)
    original=Path.replace
    def fail_pointer(self,target):
        if self.name=='checkpoint_latest.tmp': raise OSError('commit failed')
        return original(self,target)
    monkeypatch.setattr(Path,'replace',fail_pointer)
    model.num_timesteps=2
    with pytest.raises(OSError): checkpoint.save_bundle(model,Normalizer(),tmp_path,keep_last=1,min_free_bytes=0)
    assert (tmp_path/'update_00000001.zip').exists()
    assert (tmp_path/'update_00000001_vecnormalize.pkl').exists()
    assert json.loads((tmp_path/'checkpoint_latest.json').read_text())['num_timesteps']==1


def test_failure_evidence_preserved_by_default(tmp_path):
    from banana_residual.storage import ArtifactRetention
    retention=ArtifactRetention(tmp_path,keep_recent=1)
    for i in range(20):
        path=tmp_path/f'failure-{i}.json'
        path.write_text('{}')
        retention.register([path],failed=True)
    assert len(list(tmp_path.iterdir()))==20
    assert len(retention._failures)==0


def test_monitor_sampling_memory_is_bounded_and_repeatable(tmp_path):
    from scripts.rl_probe.resources import ResourceMonitor
    monitors=[ResourceMonitor(tmp_path/str(i),reservoir_size=16,max_phases=4) for i in range(2)]
    for monitor in monitors:
        for i in range(50000): monitor.record({'phase':str(i),'gpu_used_mib':i})
        assert sum(len(stat.sample) for phase in monitor.aggregates.values() for stat in phase.values())<=4*5*16
        assert not hasattr(monitor,'rows')
    assert monitors[0].close()==monitors[1].close()


def test_pipe_log_rotates_without_line_buffer_and_seals_eof(tmp_path):
    import subprocess
    import sys
    from banana_residual.storage import RotatingPipeLog
    log=RotatingPipeLog(tmp_path/'child.log',max_bytes=1024,backup_count=2,min_free_bytes=0)
    child=subprocess.Popen([sys.executable,'-c',"import os; os.write(1,b'z'*100000)"],stdout=log)
    log.seal()
    child.wait(timeout=5)
    log.close()
    assert log.error is None
    files=list(tmp_path.glob('child.log*'))
    assert len(files)==3 and all(p.stat().st_size<=1024 for p in files)
    assert sum(p.stat().st_size for p in files)>1024


def test_pipe_log_disk_failure_drains_and_close_is_bounded(tmp_path):
    import subprocess
    import sys
    import time
    from banana_residual.storage import RotatingPipeLog,StorageBudgetError
    log=RotatingPipeLog(tmp_path/'child.log',min_free_bytes=10**30)
    child=subprocess.Popen([sys.executable,'-c',"import os; os.write(1,b'z'*2000000)"],stdout=log)
    log.seal()
    child.wait(timeout=5)
    log.close()
    assert isinstance(log.error,StorageBudgetError)
    idle=RotatingPipeLog(tmp_path/'idle.log',min_free_bytes=0)
    start=time.monotonic();idle.close()
    assert time.monotonic()-start<2


def test_monitor_records_parent_exit_reason(tmp_path):
    from scripts.rl_probe.resources import ResourceMonitor
    monitor=ResourceMonitor(tmp_path)
    monitor.run(parent_pid=999999999)
    monitor.close()
    assert json.loads((tmp_path/'monitor-status.json').read_text())['exit_reason']=='parent_gone'


def test_pipe_log_preserves_utf8_across_chunks(tmp_path):
    import subprocess
    import sys
    from banana_residual.storage import RotatingPipeLog
    path=tmp_path/'unicode.log'
    log=RotatingPipeLog(path,max_bytes=101,min_free_bytes=0)
    child=subprocess.Popen([sys.executable,'-c',"import os; os.write(1,('香蕉'*12).encode())"],stdout=log)
    log.seal();child.wait(timeout=5);log.close()
    assert log.error is None
    assert path.read_text()=='香蕉'*12


def test_monitor_internal_error_is_observable(tmp_path,monkeypatch):
    from scripts.rl_probe.resources import ResourceMonitor
    monitor=ResourceMonitor(tmp_path)
    def fail(*args):raise ValueError('sampling failed')
    monkeypatch.setattr(monitor,'_run',fail)
    with pytest.raises(ValueError):monitor.run()
    status=json.loads((tmp_path/'monitor-status.json').read_text())
    assert status['exit_reason']=='internal_error' and 'sampling failed' in status['error']
