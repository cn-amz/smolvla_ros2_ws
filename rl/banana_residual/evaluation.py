"""Durable per-case evaluation journal; errors are not policy failures."""
import json,os,time,traceback
from pathlib import Path
from .storage import ensure_disk_space


class CaseStore:
    def __init__(self,folder):
        self.folder=Path(folder)/'cases';self.folder.mkdir(parents=True,exist_ok=True)
    def load(self):
        rows=[json.loads(p.read_text()) for p in sorted(self.folder.glob('*.json'))]
        keys=[(r['base_seed'],r['method']) for r in rows]
        if len(keys)!=len(set(keys)):raise RuntimeError('duplicate committed evaluation cases')
        return rows
    def commit(self,row):
        seed=row['base_seed'];method=row['method']
        if method not in ('original','reinforced') or not isinstance(seed,int) or seed<0:raise ValueError('invalid case key')
        path=self.folder/f'{seed:010d}-{method}.json'
        if path.exists():raise FileExistsError(path)
        ensure_disk_space(self.folder,required_bytes=1024*1024)
        tmp=path.with_suffix('.tmp')
        with tmp.open('w') as f:
            json.dump(row,f,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        tmp.replace(path)
        fd=os.open(self.folder,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    def export(self):
        target=self.folder.parent/'episodes.jsonl';tmp=target.with_suffix('.tmp')
        with tmp.open('w') as f:
            for row in self.load():f.write(json.dumps(row)+'\n')
        tmp.replace(target)


def run_cases(cases,store,factory,*,recoverable,physics_errors=(),on_event=lambda *a:None,max_consecutive_errors=3):
    done={(r['base_seed'],r['method']) for r in store.load()};runner=None;errors=0
    try:
        for seed,method in cases:
            if (seed,method) in done:continue
            on_event('starting',dict(base_seed=seed,method=method));start=time.monotonic()
            try:
                if runner is None:runner=factory()
                row=runner.run(seed,method);errors=0
            except recoverable as error:
                errors+=1
                row=dict(base_seed=seed,method=method,outcome='physics_error' if isinstance(error,physics_errors) else 'infrastructure_error',
                         error_type=type(error).__name__,error=traceback.format_exc(),wall_s=time.monotonic()-start,
                         worker_directory=str(getattr(runner,'directory','initialization_failed')))
                if runner is not None:runner.close();runner=None
            store.commit(row);store.export();done.add((seed,method));on_event('finished',row)
            if errors>=max_consecutive_errors:raise RuntimeError(f'{errors} consecutive infrastructure/physics errors; stopped to avoid an endless restart loop')
    finally:
        if runner is not None:runner.close()
