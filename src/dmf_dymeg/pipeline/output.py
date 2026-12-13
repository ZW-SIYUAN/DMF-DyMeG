"""Single-writer publication and recovery for experiment output directories."""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


@contextmanager
def output_lock(output: Path) -> Iterator[None]:
    """Hold the OS lock from the first resume check through report publication."""
    output.mkdir(parents=True, exist_ok=True)
    # Never unlink the file. Another opener must always lock the same file,
    # even after a crash. The OS drops the lock when the handle closes.
    with (output / ".report.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise ValueError(
                f"Another run is writing to {output}. Wait for it to finish or choose a different --output."
            ) from exc
        yield


def clear_failure(unit: Path) -> None:
    """Remove stale failure files only for a newly published or verified unit."""
    for extension in ("json", "log"):
        with suppress(OSError):
            (unit.parent / "failures" / f"{unit.name}.{extension}").unlink(missing_ok=True)
