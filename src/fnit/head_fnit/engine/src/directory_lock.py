"""Private run-directory mutex for shared storage where lockd may be unavailable."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time
import uuid


@contextmanager
def directory_lock(path, *, wait=0.0):
    """Serialize a writer by atomic mkdir. Never reclaim a possibly live lock."""
    path = Path(path)
    deadline = time.monotonic() + wait
    while True:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError as exc:
            if time.monotonic() >= deadline:
                raise BlockingIOError(f"Run already in use. Check owner before recovery: {path}") from exc
            time.sleep(0.1)
        else:
            break
    token = uuid.uuid4().hex
    owner = path / ("owner-" + token + ".json")
    try:
        with owner.open("x", encoding="utf-8") as stream:
            json.dump(dict(host=socket.gethostname(), pid=os.getpid(), started=time.time()), stream)
        yield
    finally:
        # Only the process that created this exact token may remove it.
        if owner.is_file():
            owner.unlink()
            path.rmdir()
