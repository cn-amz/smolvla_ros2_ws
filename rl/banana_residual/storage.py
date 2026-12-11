"""Bound current-run diagnostics without deleting unrelated run evidence."""
from collections import deque
from pathlib import Path
import shutil

DEFAULT_MIN_FREE_BYTES = 256 * 1024**2


class StorageBudgetError(RuntimeError):
    """Stop collection/training before exhausting the configured disk reserve."""


def ensure_disk_space(path, min_free_bytes=DEFAULT_MIN_FREE_BYTES, required_bytes=0):
    directory = Path(path)
    while not directory.is_dir():
        directory = directory.parent
    free = shutil.disk_usage(directory).free
    if free < min_free_bytes + required_bytes:
        raise StorageBudgetError(f'disk reserve exhausted: free={free}, reserve={min_free_bytes}, required={required_bytes}')


class RotatingJsonl:
    """Append-only text stream with bounded numbered backups; never split a record."""
    def __init__(self, path, max_bytes=8*1024**2, backup_count=3,
                 min_free_bytes=DEFAULT_MIN_FREE_BYTES):
        if max_bytes < 1 or backup_count < 0:
            raise ValueError('invalid log bounds')
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes, self.backup_count = max_bytes, backup_count
        self.min_free_bytes = min_free_bytes
        self._file = self.path.open('a', encoding='utf-8')
        self._size = self.path.stat().st_size

    def _rotate(self):
        self._file.close()
        if self.backup_count:
            self.path.with_name(self.path.name+f'.{self.backup_count}').unlink(missing_ok=True)
            for i in range(self.backup_count-1, 0, -1):
                source = self.path.with_name(self.path.name+f'.{i}')
                if source.exists(): source.replace(self.path.with_name(self.path.name+f'.{i+1}'))
            self.path.replace(self.path.with_name(self.path.name+'.1'))
        else:
            self.path.unlink(missing_ok=True)
        self._file = self.path.open('a', encoding='utf-8')
        self._size = 0

    def write(self, text):
        size = len(text.encode('utf-8'))
        if size > self.max_bytes:
            raise StorageBudgetError(f'log record ({size} bytes) exceeds segment budget ({self.max_bytes})')
        ensure_disk_space(self.path.parent, self.min_free_bytes, size)
        if self._size + size > self.max_bytes: self._rotate()
        count = self._file.write(text)
        self._size += size
        return count

    def flush(self): self._file.flush()
    def close(self): self._file.close()
    def __enter__(self): return self
    def __exit__(self, *args): self.close()


class ArtifactRetention:
    """Retain explicitly registered current-session groups. Historical files are untouched.

    Failures are preserved by default. A finite keep_failures explicitly opts into
    bounded failure retention; disk reserve guards should stop writers otherwise.
    """
    def __init__(self, folder, keep_recent=8, keep_failures=None):
        if keep_recent < 0 or (keep_failures is not None and keep_failures < 0):
            raise ValueError('invalid retention bounds')
        self.folder = Path(folder).resolve()
        self.keep_recent, self.keep_failures = keep_recent, keep_failures
        self._recent, self._failures = deque(), deque()

    def register(self, paths, failed=False):
        paths = tuple(Path(p).resolve() for p in paths)
        if any(p.parent != self.folder for p in paths):
            raise ValueError('retention only accepts files directly in its owned directory')
        if failed and self.keep_failures is None: return
        groups = self._failures if failed else self._recent
        limit = self.keep_failures if failed else self.keep_recent
        groups.append(paths)
        while len(groups) > limit:
            for path in groups.popleft(): path.unlink(missing_ok=True)


class RotatingPipeLog:
    """Popen stdout sink drained by a bounded daemon, with observable write errors.

    Call seal immediately after spawning to close the parent's pipe write end.
    The reader exclusively owns the read descriptor, preventing close/read FD reuse
    races. A failed sink still drains and discards to avoid blocking its child.
    """
    def __init__(self, path, max_bytes=8*1024**2, backup_count=3,
                 min_free_bytes=DEFAULT_MIN_FREE_BYTES):
        import os
        import threading
        self._sink = RotatingJsonl(path, max_bytes, backup_count, min_free_bytes)
        self._read_fd, self._write_fd = os.pipe()
        self._chunk_size = min(65536, max(1, max_bytes//4))
        self._stop = threading.Event()
        self.error = None
        self._thread = threading.Thread(target=self._drain, daemon=True,
                                        name='rotating-stdout-drain')
        self._thread.start()

    def fileno(self):
        if self._write_fd is None: raise ValueError('stdout pipe already sealed')
        return self._write_fd

    def seal(self):
        import os
        if self._write_fd is not None:
            os.close(self._write_fd)
            self._write_fd = None

    def _write(self, text):
        if self.error is not None or not text: return
        try:
            self._sink.write(text)
            self._sink.flush()
        except Exception as exc:
            self.error = exc if isinstance(exc,StorageBudgetError) else StorageBudgetError(f'log sink failed: {exc}')

    def _drain(self):
        import codecs
        import os
        import select
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([self._read_fd], [], [], .1)
                if not ready: continue
                block = os.read(self._read_fd, self._chunk_size)
                if not block:
                    self._write(decoder.decode(b'',final=True))
                    break
                if self.error is None: self._write(decoder.decode(block))
        except Exception as exc:
            if self.error is None: self.error = StorageBudgetError(f'log drain failed: {exc}')
        finally:
            os.close(self._read_fd)
            try: self._sink.close()
            except Exception as exc:
                if self.error is None: self.error = StorageBudgetError(f'log close failed: {exc}')

    def close(self):
        self.seal()
        self._thread.join(timeout=.75)
        if self._thread.is_alive():
            self._stop.set()
            self._thread.join(timeout=.25)
