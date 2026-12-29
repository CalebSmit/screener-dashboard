"""Atomic writes: a reader sees the old file or the new one, never half of either."""

import hashlib
import json
import threading

from second_opinion import atomic


def test_write_json_atomic_leaves_no_tmp_and_is_never_seen_half_written(tmp_path):
    path = tmp_path / "nested" / "latest.json"
    payloads = [{"run": i, "rows": [f"row-{i}-{j}" for j in range(4000)]} for i in range(2)]
    texts = {json.dumps(p, indent=2, ensure_ascii=False) + "\n" for p in payloads}
    atomic.write_json_atomic(path, payloads[0])            # also creates the folder
    stop = threading.Event()
    seen, bad = [], []

    def reader():
        while not stop.is_set():
            try:
                text = path.read_text(encoding="utf-8")
            except PermissionError:                        # Windows: the replace itself is in flight
                continue
            seen.append(1)
            if text not in texts:
                bad.append(text[:80])

    t = threading.Thread(target=reader)
    t.start()
    try:
        for i in range(120):
            atomic.write_json_atomic(path, payloads[i % 2])
    finally:
        stop.set()
        t.join()
    assert not bad, f"a reader saw a partial file: {bad[:1]}"
    assert seen, "the reader never read the file"
    assert json.loads(path.read_text(encoding="utf-8")) == payloads[1]
    assert [p.name for p in path.parent.iterdir()] == ["latest.json"]      # no .tmp left behind


def test_write_text_atomic_and_sha256(tmp_path):
    path = tmp_path / "note.txt"
    assert atomic.write_text_atomic(path, "caf\u00e9\n") == path
    assert path.read_bytes() == "caf\u00e9\n".encode("utf-8")              # UTF-8, no newline translation
    atomic.write_text_atomic(path, "second\n")
    assert path.read_text(encoding="utf-8") == "second\n"
    assert atomic.sha256_file(path) == hashlib.sha256(b"second\n").hexdigest()
    assert not list(tmp_path.glob("*.tmp"))
