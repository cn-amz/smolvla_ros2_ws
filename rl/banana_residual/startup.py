"""Measured startup and metadata-invalidated local checksum cache.

The cache is an optimization for trusted local files, not an authenticity proof.
SMOLVLA_STRICT_MODEL_HASH=1 forces a full streaming verification every startup.
"""
import hashlib,json,os,threading,time
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def identity(path):
    s=Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def verified_hashes(folder,expected,cache_path=None):
    folder=Path(folder).resolve()
    cache_path=Path(cache_path or Path.home()/'.cache/smolvla_ros2/verified-models-v1.json')
    strict=os.environ.get('SMOLVLA_STRICT_MODEL_HASH')=='1'
    try:cache=json.loads(cache_path.read_text())
    except (OSError,ValueError):cache={}
    if not isinstance(cache,dict):cache={}
    report=dict(cache_hits=0,hashed_files=0,hashed_bytes=0,strict=strict)
    verified={};new={}
    for name,want in expected.items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder):raise ValueError('model checksum path escapes model directory')
        key=str(path);before=identity(path);previous=cache.get(key,{})
        if not strict and isinstance(previous,dict) and previous.get('identity')==before and previous.get('sha256')==want:
            actual=want;report['cache_hits']+=1
        else:
            actual=digest(path);report['hashed_files']+=1;report['hashed_bytes']+=before[2]
        if identity(path)!=before:raise RuntimeError('model changed during checksum verification: '+name)
        if actual!=want:raise RuntimeError('base model checksum mismatch: '+name)
        verified[name]=actual;new[key]=dict(identity=before,sha256=actual)
    # Keep only this model's files: cache size is bounded and always recomputable.
    try:
        cache_path.parent.mkdir(parents=True,exist_ok=True)
        tmp=cache_path.with_name(cache_path.name+f'.{os.getpid()}.tmp')
        with tmp.open('w') as f:json.dump(new,f)
        tmp.chmod(0o600);tmp.replace(cache_path)
    except OSError as error:report['cache_write_error']=str(error)
    return verified,report


class StartupProgress:
    def __init__(self,output):
        self.output=Path(output);self.start=time.monotonic();self.entered=self.start
        self.stage='imports';self.history=[];self.stop=threading.Event();self.lock=threading.Lock()
        self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()
    def set(self,stage,**details):
        with self.lock:
            now=time.monotonic();self.history.append(dict(stage=self.stage,wall_s=now-self.entered))
            self.stage=stage;self.entered=now;self.details=details
    def _run(self):
        while not self.stop.is_set():
            self._write();self.stop.wait(1.)
    def _write(self):
        with self.lock:
            row=dict(pid=os.getpid(),stage=self.stage,elapsed_s=time.monotonic()-self.start,
                     stage_elapsed_s=time.monotonic()-self.entered,history=list(self.history),
                     details=getattr(self,'details',{}),heartbeat_unix=time.time())
        try:
            row['io']=dict(line.split(': ',1) for line in Path('/proc/self/io').read_text().splitlines())
            row['wait_channel']=Path('/proc/self/wchan').read_text().strip()
            temp=self.output/'startup_status.tmp';temp.write_text(json.dumps(row,indent=2));temp.replace(self.output/'startup_status.json')
        except OSError:pass  # Diagnostic failure must not hide the original startup failure.
    def close(self,stage='ready'):
        self.set(stage);self.stop.set();self.thread.join(timeout=2)
        if not self.thread.is_alive():self._write()
