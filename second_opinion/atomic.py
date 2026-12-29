"""Atomic file writes: write a temporary file beside the target, then ``os.replace`` it.

A reader sees the old file or the new one, never half of either. The 02:00 data run reads
``latest.json`` while the evening job may still be finishing, which is why every write of a
file another process reads goes through here.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

# On Windows ``os.replace`` is refused while another process holds the target open without
# delete sharing (a reader mid-read). The replace is tried again for this long before giving up.
_REPLACE_TRIES = 500
_REPLACE_GAP_S = 0.01


def _tmp_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def write_text_atomic(path, text: str, encoding: str = "utf-8") -> Path:
    """Write ``text`` to ``path`` so that no reader ever sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with open(tmp, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(_REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == _REPLACE_TRIES - 1:
                    raise
                time.sleep(_REPLACE_GAP_S)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def write_json_atomic(path, obj, *, indent=2) -> Path:
    """Serialise ``obj`` and write it atomically. Keys keep their order; text is UTF-8."""
    return write_text_atomic(path, json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")


def sha256_file(path) -> str:
    """Hex sha256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
