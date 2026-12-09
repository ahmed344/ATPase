"""Resource limits and content-addressed locks for blinded visual decisions."""
from contextlib import ExitStack
import fcntl
import os
import json
from pathlib import Path
import signal
import subprocess
from tempfile import gettempdir
import time

import numpy as np
import psutil

from atpase.config import settings
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from .fields import cfg, read_json, root


def resources():
    budget = settings("runtime")
    cores = sorted(os.sched_getaffinity(0))[:budget["cpu_limit"]]
    os.sched_setaffinity(0, cores)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(min(len(cores), max(1, budget["cpu_limit"]//2)))
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    return cores


def run_worker(cmd, log, *, env=None, deadline=None):
    """Stop the complete worker process group on error, elapsed budget or excess RSS."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stream = stack.enter_context(log.open("ab"))
        ready = identity = None
        if len(cmd) >= 3 and Path(cmd[1]).name == "stardist_worker.py":
            # CSBDeep extracts the shared weights on every from_pretrained()
            # call. Serialize loading only, then let tile predictions overlap.
            lock_path = Path(gettempdir()) / f"atpase-stardist-load-{os.getuid()}.lock"
            model_lock = stack.enter_context(lock_path.open("a"))
            fcntl.flock(model_lock, fcntl.LOCK_EX)
            identity = Path(read_json(Path(cmd[-1]))["identity"])
            ready = identity
            previous = ready.stat().st_mtime_ns if ready.exists() else None
        process = subprocess.Popen([str(v) for v in cmd], stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env)
        try:
            while process.poll() is None:
                if ready is not None and ready.exists() and ready.stat().st_mtime_ns != previous:
                    fcntl.flock(model_lock, fcntl.LOCK_UN)
                    ready = None
                if deadline and time.monotonic() >= deadline:
                    raise TimeoutError("Search block expired; completed checkpoints are preserved")
                parent = psutil.Process()
                total = parent.memory_info().rss
                for child in parent.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                if total > settings("runtime")["memory_gb"] * 1e9:
                    raise MemoryError("Experiment exceeded the configured memory budget")
                time.sleep(0.25)
            if process.returncode:
                raise RuntimeError(f"Worker exited with status {process.returncode}; see {log}")
            frozen_model = root()/"frozen/stardist.json"
            if identity is not None and frozen_model.is_file():
                actual = read_json(identity)
                expected = read_json(frozen_model)["software"]
                if any(expected.get(key) != value for key,value in actual.items()):
                    raise ValueError("StarDist worker weights or software differ from the frozen model")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def load_marks(path, fields):
    results = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = {r["id"]:r for r in results}
    if len(records) != len(results) or set(records) != {f["id"] for f in fields}:
        raise ValueError("Require one explicit visual decision per field, including empty fields")
    for f in fields:
        r = records[f["id"]]
        if (r["image_sha256"] != f["sha256"] or r["empty"] != (len(r["marks"]) == 0)
                or r["reader"] != "AI visual annotation"):
            raise ValueError(f"Unregistered or incomplete visual record: {f['id']}")
        w,h = f["w"]+2*f["gx"],f["h"]+2*f["gy"]
        seen = set()
        for mark in r["marks"]:
            x,y = mark["x"],mark["y"]
            if (not 0 <= x < w or not 0 <= y < h or (x,y) in seen or mark["status"] not in ("D","U")):
                raise ValueError(f"Invalid visual mark: {f['id']} {(x,y)}")
            seen.add((x,y))
            if mark.get("axis_xy"):
                axis = np.asarray(mark["axis_xy"])
                if (axis.shape != (2,2) or not np.isfinite(axis).all() or np.allclose(*axis)
                        or np.any(axis < 0) or np.any(axis >= (w,h)) or mark["status"] != "D"):
                    raise ValueError(f"Invalid visual short-axis endpoints: {f['id']}")
    return records


def lock_reference(fields, source=None):
    source = source or root()/cfg()["visual_marks"]
    records = load_marks(source,fields)
    dest = root()/"reference"
    with populate(dest) as stage:
        if stage:
            files = {}
            for fid,r in records.items():
                path = stage/(fid+".json")
                write_json(path,r)
                files[path.name] = digest(path)
            write_json(stage/"lock.json", dict(manifest=digest(root()/"fields/manifest.json"),
                       annotations_sha256=digest(source),files=files,source="AI visual annotation"))
    if read_json(dest/"lock.json")["annotations_sha256"] != digest(source):
        raise ValueError("The supplied visual marks differ from the frozen reference")
    return checked_reference(fields)


def checked_reference(fields):
    dest = root()/"reference"
    lock = read_json(dest/"lock.json")
    if (lock["manifest"] != digest(root()/"fields/manifest.json")
            or set(lock["files"]) != {f["id"]+".json" for f in fields}):
        raise ValueError("Annotation lock differs from the prepared study")
    for name,sha in lock["files"].items():
        verify_hash(dest/name,sha)
    return digest(dest/"lock.json")


