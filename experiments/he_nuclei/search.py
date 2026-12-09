"""Participant-balanced, resumable development search and immutable settings freeze."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image

from atpase.storage import digest, populate, write_json
from .benchmark import cases, event_frame, field_events, with_eligibility
from .detectors import HERE, identity, measurements, run
from .fields import cfg, fingerprint, read_json, root
from .scoring import XY, summary


def grid(method):
    settings = cfg()[method]
    for values in product(*settings["grid"].values()):
        yield dict(settings["baseline"], **dict(zip(settings["grid"],values)))


def nearby(method, center, native):
    settings = cfg()[method]
    keys = list(settings["steps"])
    for steps in sorted(product((-1,0,1),repeat=len(keys)), key=lambda a:sum(abs(v) for v in a)):
        if not any(steps) or sum(abs(v) for v in steps) > 2:
            continue
        p = dict(center)
        for k,d in zip(keys,steps):
            v = native if k == "pitch" and center[k] == 0 else center[k]
            p[k] = round(float(np.clip(v+d*settings["steps"][k],*settings["bounds"][k])),6)
        yield p


def rank(row):
    return (-row["mean_f1"], -row["mean_recall"], row["runtime_seconds"])


def binding(method, lock, software):
    return fingerprint([lock, software, cfg(), {f:digest(HERE/f) for f in
                        ("fields.py","benchmark.py","scoring.py","search.py","detectors.py")}])


def tune(method, data, fields, lock):
    deadline = time.monotonic()+cfg()["budget_hours"]*3600
    software = identity(method)
    signature = binding(method,lock,software)
    base = root()/"search"/method/signature
    development = [f for f in fields if data[f["section"]]["split"] == "development"]
    samples = cases(data, development)
    native = float(np.mean([np.mean(c["pitch"]) for c in samples]))
    tested = {}
    def trial(params, phase):
        key = fingerprint(params)
        if key in tested:
            return
        dest = base/"trials"/key
        if time.monotonic() >= deadline:
            raise TimeoutError("Search block expired; rerun tune to resume")
        with populate(dest) as stage:
            if stage:
                with TemporaryDirectory(dir=stage) as tmp:
                    work = Path(tmp)
                    tiles = []
                    for case in samples:
                        fid = case["field"]["id"]
                        tile = dict(image=str(root()/"fields/blind"/(fid+".png")),
                                    output=str(work/(fid+".png")),pitch=case["pitch"])
                        if method == "stardist":
                            tile["cache"] = str(base/"predictions"/str(params["pitch"])/(fid+".npz"))
                        tiles.append(tile)
                    elapsed = run(method,params,tiles,work,deadline)
                    rows = []
                    for c,tile in zip(samples,tiles):
                        with Image.open(tile["output"]) as image:
                            centers = measurements(np.asarray(image))
                        centers[XY] += c["bounds"][:2]
                        rows.extend(field_events(c,with_eligibility(centers,c),cfg()["match_um"]))
                    events = event_frame(rows)
                    stats = {person:summary(events[events.person == person]) for person in cfg()["development"]}
                    runtime = (sum(float(Path(t["output"]+".time").read_text()) for t in tiles)
                               if method == "stardist" else elapsed)
                    result = dict(params=params,phase=phase,people=stats,
                                  mean_f1=float(np.mean([r["f1"] for r in stats.values()])),
                                  mean_recall=float(np.mean([r["recall"] for r in stats.values()])),
                                  runtime_seconds=runtime,wall_seconds=elapsed)
                    write_json(stage/"score.json",result)
                    print(method,phase,params,round(result["mean_f1"],4),flush=True)
        tested[key] = read_json(dest/"score.json")
    trial(cfg()[method]["baseline"],"baseline")
    for p in grid(method):
        trial(p,"coarse")
    winner = min(tested.values(),key=rank)
    for p in nearby(method,winner["params"],native):
        trial(p,"refine")
    # At physical limits clipping may collapse the grid. Add half-step refinements.
    if sum(r["phase"] == "refine" for r in tested.values()) < 18:
        best = winner["params"]
        for p in nearby(method,best,native):
            trial({k:round((v+(native if k=="pitch" and best[k]==0 else best[k]))/2,6)
                   for k,v in p.items()},"refine")
    if sum(r["phase"] == "refine" for r in tested.values()) < 18:
        raise ValueError("Too few unique refinements")
    # Extend improving boundaries one step at a time; each challenger differs from
    # the current leader along exactly one coordinate. Stop at physical bounds.
    while True:
        best = min(tested.values(),key=rank)
        before = len(tested)
        for k,step in cfg()[method]["steps"].items():
            value = best["params"][k]
            if k == "pitch" and value == 0:
                value = native
            values = [native if k=="pitch" and r["params"][k]==0 else r["params"][k] for r in tested.values()]
            for sign,edge in ((-1,min(values)),(1,max(values))):
                if not np.isclose(value,edge):
                    continue
                new = round(float(np.clip(value+sign*step,*cfg()[method]["bounds"][k])),6)
                trial(dict(best["params"],**{k:new}),"extension")
        if len(tested)==before or min(tested.values(),key=rank)["mean_f1"] <= best["mean_f1"]:
            break
    best = min(tested.values(),key=rank)
    freeze = dict(signature=signature,reference_lock=lock,software=software,selected=best,
                  configurations=len(tested),scores={k:digest(base/"trials"/k/"score.json") for k in tested})
    path = root()/"frozen"/(method+".json")
    if path.exists() and read_json(path) != freeze:
        raise ValueError(f"Existing frozen search differs: {method}")
    write_json(path,freeze)


def frozen(method,lock):
    record = read_json(root()/"frozen"/(method+".json"))
    if record["signature"] != binding(method,lock,identity(method)):
        raise ValueError(f"Frozen software, inputs or search settings differ: {method}")
    for key,sha in record["scores"].items():
        if digest(root()/"search"/method/record["signature"]/"trials"/key/"score.json") != sha:
            raise ValueError("Frozen search scores differ")
    return record
