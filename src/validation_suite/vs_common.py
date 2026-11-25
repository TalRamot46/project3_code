"""Checkpointed summary.json bookkeeping shared by the two suites: every run is an
entry keyed by a string; entries with status "ok" are skipped on rerun, failures
are logged (error + traceback tail) and never stop the suite."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path


class Summary:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def save(self, S: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(S, indent=1, default=_json_default))
        tmp.replace(self.path)

    def get(self, key, default=None):
        return self.load().get(key, default)

    def put(self, key, value):
        S = self.load()
        S[key] = value
        self.save(S)

    def run(self, key, fn, force=False, log=print):
        old = self.get(key)
        if not force and old and old.get("status") == "ok":
            log(f"[skip] {key}")
            return old
        t0 = time.time()
        try:
            res = fn() or {}
            res.update(status="ok", wall_s=time.time() - t0)
        except Exception as e:   # noqa: BLE001  - the suite must survive any single failure
            res = dict(status="failed", error=repr(e)[:500], trace=traceback.format_exc()[-2500:],
                       wall_s=time.time() - t0)
        self.put(key, res)
        log(f"[{res['status']}] {key} ({res['wall_s']:.1f}s)" + ("" if res["status"] == "ok" else f"  {res['error']}"))
        return res


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
    except ImportError:
        pass
    from fractions import Fraction
    if isinstance(o, Fraction):
        return float(o)
    return str(o)
