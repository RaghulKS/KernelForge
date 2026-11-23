"""JSONL result I/O: benchmarks/results/<suite>/<gpu-slug>-<run_id>.jsonl (one JSON object per line)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from .metadata import results_root, scrub


class ResultWriter:
    def __init__(self, suite: str, gpu_slug: str, run_id: str, root: Path | None = None, tag: str = ""):
        self.path = Path(root or results_root()) / suite / f"{gpu_slug}-{run_id}{tag}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8")
        self.n = 0

    def write(self, row: dict) -> None:
        for k in ("message", "traceback_tail"):  # messages may embed absolute paths (user names, cluster layout)
            v = row.get(k)
            if isinstance(v, str):
                row[k] = scrub(v)
            elif isinstance(v, list):
                row[k] = [scrub(x) if isinstance(x, str) else x for x in v]
        self._f.write(json.dumps(row, default=_default) + "\n")
        self._f.flush()
        self.n += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _default(o):
    try:
        import torch

        if isinstance(o, torch.dtype):
            return str(o).replace("torch.", "")
    except Exception:
        pass
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    yield json.loads(ln)
                except ValueError:
                    continue
