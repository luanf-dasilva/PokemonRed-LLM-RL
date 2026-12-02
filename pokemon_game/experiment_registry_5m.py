"""Atomic central status registry for a sequential experiment suite."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import time


@contextlib.contextmanager
def locked(root):
    root=Path(root)
    with (root/'.registry.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(stream,fcntl.LOCK_UN)


def write(root, data):
    path=Path(root)/'registry.json'; temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(temporary,path)


def update(root, run_id=None, **changes):
    root=Path(root)
    with locked(root):
        data=json.loads((root/'registry.json').read_text())
        target=data['runs'][run_id] if run_id is not None else data['queue']
        target.update(changes); target['updated_unix']=time.time()
        write(root,data)
        return dict(target)
