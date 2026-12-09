"""Invoke isolated detectors and measure centers on the native pixel grid."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from atpase.config import settings
from atpase.storage import digest, write_json
from .fields import cfg, read_json, root, tool_path
from .reference import run_worker

METHODS = ("watershed","stardist")
HERE = Path(__file__).parent
STEPS = {"watershed":"watershed.groovy", "stardist":"stardist_worker.py"}


def environment():
    env = os.environ.copy()
    cores = min(len(os.sched_getaffinity(0)), settings("runtime")["cpu_limit"])
    env.update(TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="2",
               JAVA_TOOL_OPTIONS=f"-XX:ActiveProcessorCount={cores} -Xmx{max(1,int(settings('runtime')['memory_gb']*.45))}g")
    return env


def run(method, params, tiles, work, deadline=None):
    work.mkdir(parents=True,exist_ok=True)
    job = work/"job.json"
    ident = work/"identity.json"
    script = HERE/STEPS[method]
    write_json(job, dict(params=params, tiles=tiles, identity=str(ident),
                         prob_floor=cfg()["stardist"]["bounds"]["probability"][0]))
    start = time.monotonic()
    if method == "watershed":
        command = [tool_path("qupath"), "script","--args",job,script]
    else:
        command = [tool_path("stardist_python"),script,job]
    run_worker(command, root()/"logs"/(method+".log"), env=environment(), deadline=deadline)
    elapsed = time.monotonic()-start
    for tile in tiles:
        with Image.open(tile["output"]) as mask, Image.open(tile["image"]) as image:
            if mask.size != image.size:
                raise ValueError(f"Unregistered detector output {tile['output']}")
    return elapsed


def identity(method):
    record = {"method":method, "script":digest(HERE/STEPS[method])}
    if method == "watershed":
        qp = tool_path("qupath")
        record["version"] = subprocess.check_output([qp,"--version"],text=True,stderr=subprocess.DEVNULL).strip()
        jar = next((qp.parents[1]/"lib/app").glob("qupath-core-processing-*.jar"))
        record["plugin_sha256"] = digest(jar)
    else:
        with TemporaryDirectory() as temp:
            path = Path(temp)
            run(method,cfg()[method]["baseline"],[],path)
            record.update(read_json(path/"identity.json"))
    return record


def measurements(mask):
    rows = []
    for label, box in enumerate(ndi.find_objects(mask), 1):
        if box is None:
            continue
        yy,xx = np.nonzero(mask[box] == label)
        rows.append((label, float(xx.mean()+box[1].start+.5),float(yy.mean()+box[0].start+.5),len(xx)))
    return pd.DataFrame(rows,columns=["label","x","y","pixels"])
