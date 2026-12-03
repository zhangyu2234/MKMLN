"""Atomic metadata, hashes, and a single-writer experiment lock."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import torch
from utils.storage import atomic_output


def save_json(path, value):
    with atomic_output(path) as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))


def atomic_torch_save(payload, path):
    with atomic_output(path) as handle:
        torch.save(payload, handle)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def single_writer(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.run.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise RuntimeError(f'Another process is using this output directory: {root}') from err
        yield  # Closing the handle also releases the lock after an interruption.
