"""Atomic result publication and rolling checkpoints for the reviewer notebooks.

These helpers are extracted from the project's pooled and recent storage modules.
They have no imports from experiment-specific directories. Callers must hold their
experiment writer lock while publishing or pruning rolling checkpoints.
"""

from contextlib import contextmanager, suppress
import os
from pathlib import Path
import re
import tempfile
import time

import torch


_REPLACE_TIMEOUT = 8.0
_DIGITS = 12
_report_paths = {}


def _windows_lock(error):
    """Recognize transient Windows access and sharing violations."""
    if os.name != "nt":
        return False
    code = getattr(error, "winerror", None)
    return code in (5, 32, 33) or (code is None and isinstance(error, PermissionError))


def replace_file(src, dst):
    """Retry sharing violations without removing an existing destination first."""
    deadline = time.monotonic() + _REPLACE_TIMEOUT
    delay = 0.05
    while True:
        try:
            os.replace(src, dst)
            return
        except OSError as error:
            remaining = deadline - time.monotonic()
            if not _windows_lock(error) or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.8)


@contextmanager
def atomic_output(path):
    """Flush a complete local file before atomically publishing its requested name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, staging = tempfile.mkstemp(dir=path.parent, prefix=".writing-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(staging, path)
    finally:
        # Cleanup must not hide an exception raised while writing or publishing.
        with suppress(OSError):
            Path(staging).unlink(missing_ok=True)


def _generations(base):
    """Return committed files in this checkpoint series, oldest first."""
    if not base.parent.is_dir():
        return []
    pattern = re.compile(
        re.escape(base.stem) + r"\.g([0-9]{" + str(_DIGITS) + r"})" + re.escape(base.suffix)
    )
    generations = []
    for file in base.parent.iterdir():
        match = pattern.fullmatch(file.name)
        if match is not None and file.is_file():
            generations.append((int(match.group(1)), file))
    return sorted(generations)


def latest_checkpoint(base):
    """Find the newest committed generation, or return the legacy/base path."""
    base = Path(base)
    generations = _generations(base)
    return generations[-1][1] if generations else base


def next_checkpoint(base):
    """Choose an unused generation name while the caller holds the writer lock."""
    base = Path(base)
    generations = _generations(base)
    generation = generations[-1][0] + 1 if generations else 1
    if generation >= 10 ** _DIGITS:
        raise OverflowError(f"Checkpoint generation number exhausted for {base}")
    return base.with_name(f"{base.stem}.g{generation:0{_DIGITS}d}{base.suffix}")


def _unlink_checkpoint(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        if not _windows_lock(error):
            raise


def prune_checkpoints(base, keep=2):
    """Keep recent generations and preserve any legacy checkpoint at the base path."""
    if keep < 1:
        raise ValueError("At least one checkpoint generation must be kept.")
    for _, path in _generations(Path(base))[:-keep]:
        _unlink_checkpoint(path)


def clear_generated_checkpoints(base):
    """Remove this progress series only after its final result has been committed."""
    base = Path(base)
    for _, path in _generations(base):
        _unlink_checkpoint(path)
    _unlink_checkpoint(base)


def save_rolling(base, payload):
    """Publish a new generation successfully before retiring older checkpoints."""
    with atomic_output(next_checkpoint(base)) as handle:
        torch.save(payload, handle)
    prune_checkpoints(base)


def report_path(path):
    """Return the path actually published by the most recent write in this session."""
    path = Path(path)
    return _report_paths.get(path.resolve(), path)


def write_report_csv(path, frame):
    """Publish a complete CSV, using a sibling when a reader locks the report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.stem}.pending{path.suffix}")
    fd, staging = tempfile.mkstemp(dir=path.parent, prefix=".table-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        # Try each existing report name once so a reader cannot stall training.
        for destination in (path, pending):
            try:
                os.replace(staging, destination)
            except OSError as error:
                if not _windows_lock(error):
                    raise
            else:
                if destination == path:
                    clear_generated_checkpoints(pending)
                else:
                    prune_checkpoints(pending, keep=1)
                break
        else:
            destination = next_checkpoint(pending)
            replace_file(staging, destination)
            prune_checkpoints(pending, keep=1)
        if destination != path and destination != report_path(path):
            print(f"The report is locked; the latest results were saved to {destination}", flush=True)
        _report_paths[path.resolve()] = destination
        return destination
    finally:
        with suppress(OSError):
            Path(staging).unlink(missing_ok=True)
