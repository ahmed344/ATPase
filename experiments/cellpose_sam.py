"""Search development fields and score frozen SAM masks on held-out raw-stain marks."""
import argparse
import fcntl
import hashlib
import itertools
import json
import time

import cv2
import numpy as np
import pandas as pd
import tifffile

from atpase.config import parse_args, settings, study_path
from atpase.images import image_id, read_level, read_mask, read_window, sections, slug, spec
from atpase.sam import COLUMNS, geometry, load_model, model_record, predict, tiled
from atpase.storage import digest, populate, write_json
from atpase.sam_analysis import folder, frozen_record, matches_signature, signature
from experiments.cellpose_scoring import blinded_fields, evaluate_field, fast_fields, field_box, rates


def search_grid(root, stain, model, deadline, *, refine):
    cfg = settings("cellpose_sam")
    grid = {k: cfg[k] for k in ("pitch_um", "cellprob", "flow")}
    fields = (fast_fields("development") if stain == "Fast Myo" else
              [f for f in blinded_fields() if f["role"] == "development" and f["stain"] == stain])
    path = next(p for s, p in sections() if s == stain and image_id(p) == fields[0]["image_id"])
    shape, scales = spec(path)
    crops = []
    with tifffile.TiffFile(path) as tif, path.open("rb") as stream:
        for f in fields:
            box = field_box(f, shape, scales)
            crops.append((f, box, read_window(tif.pages[0], stream, *box)))
    signature = {"settings": cfg, "eligibility": settings("measurement"), "model": model_record(model),
                 "source": digest(path), "references": hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()}
    screening = list(itertools.product(*grid.values()))
    trials = screening.copy()
    if refine:
        screen = json.loads((root / "screen.json").read_text())
        local = []
        for key, values in grid.items():
            best = screen["parameters"][key]
            if len(set(values)) == 1:
                local.append([best])
                continue
            step = min(np.diff(sorted(values))) / 2
            local.append(
                [
                    round(best + d * step, 6)
                    for d in (-1, 0, 1)
                    if key == "cellprob" or best + d * step > 0
                ]
            )
        trials.extend(v for v in itertools.product(*local) if v not in trials)
    board = []
    for values in trials:
        params = dict(zip(grid, values))
        trial = root / ("_".join(format(v, "g") for v in values))
        marker = trial / "trial.json"
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["signature"] != signature:
                raise ValueError(f"Incompatible trial checkpoint {marker}")
            board.append(saved["metrics"])
            continue
        start = time.monotonic()
        totals, outlines = [], []
        for f, box, rgb in crops:
            if time.monotonic() >= deadline:
                raise TimeoutError("SAM search exceeded its configured time budget")
            mask = predict(rgb, scales, params, model)
            table = geometry(mask, scales, rgb)
            score, traces, _ = evaluate_field(f, mask, table, scales, box[:2], "cellpose")
            totals.append(score)
            outlines.extend(traces)
        t, o = pd.DataFrame(totals), pd.DataFrame(outlines)
        metrics = dict(
            **params,
            **{k: float(v) if np.isfinite(v) else None for k, v in rates(t).items()},
            median_iou=float(o.iou.median()),
            median_abs_area=float(o.abs_area_error_um2.median()) if o.paired.sum() else None,
            reference_fibers=int(t.reference_fibers.sum()),
            seconds=time.monotonic() - start,
        )
        trial.mkdir(exist_ok=True)
        t.to_csv(trial / "fields.csv", index=False)
        o.to_csv(trial / "outlines.csv", index=False)
        write_json(marker, {"signature": signature, "metrics": metrics})
        board.append(metrics)
    ranking = pd.DataFrame(board).sort_values(
        ["f1", "median_iou", "median_abs_area"], ascending=[False, False, True], kind="stable"
    )
    ranking.to_csv(root / ("trials.csv" if refine else "screening_trials.csv"), index=False)
    best = {k: float(ranking.iloc[0][k]) for k in grid}
    frozen = {"parameters": best, "signature": signature, "development_trials": len(board)}
    path = root / ("frozen.json" if refine else "screen.json")
    if path.exists():
        if json.loads(path.read_text()) != frozen:
            raise ValueError(f"Frozen settings differ: {path}")
    else:
        write_json(path, frozen)
    return frozen


def evaluate(root, stain, frozen, model, published):
    """Use final whole-section masks so edges and full object sizes enter held-out scoring."""
    fields = [f for f in blinded_fields() if f["stain"] == stain and f["role"] in ("reserved", "audit")]
    if stain == "Fast Myo":
        fields.extend(fast_fields("reserved"))
    if not published:
        development = frozen["signature"]
        if (model_record(model) != development["model"] or settings("cellpose_sam") != development["settings"]
                or settings("measurement") != development["eligibility"]):
            raise ValueError("Evaluation settings or model differ from the frozen development run")
    totals, outlines, landmarks = [], [], []
    for s, path in sections():
        if s != stain:
            continue
        selected = [f for f in fields if f["image_id"] == image_id(path)]
        if not selected:
            raise ValueError(f"No locked evaluation fields for {path}")
        shape, scales = spec(path)
        key = {"frozen": frozen, "source_sha256": digest(path), "measurement": settings("measurement"),
               "tiling": settings("cellpose_sam"), "fields": selected}
        dest = folder(root, stain, path)
        if published:
            primary = folder(study_path("cellpose_analysis"), stain, path)
            record = json.loads((primary / "section.json").read_text())
            if not matches_signature(record["signature"], signature(stain, path, frozen), "eligibility"):
                raise ValueError(f"Published mask differs from frozen inference: {path}")
            key["published"] = {name: digest(primary / name) for name in ("fibers.ome.tif", "measurements.csv")}
            if any(val != record["sha256"][name] for name, val in key["published"].items()):
                raise ValueError(f"Published mask or measurement checksum differs: {path}")
        with populate(dest) as stage:
            if stage is None:
                if json.loads((dest / "signature.json").read_text()) != key:
                    raise ValueError(f"Evaluation inputs changed for {dest}")
            else:
                if published:
                    mask = read_mask(primary / "fibers.ome.tif")
                    table = pd.read_csv(primary / "measurements.csv")
                else:
                    rgb, scales, _ = read_level(path, 0)
                    mask = tiled(rgb, scales, lambda tile: predict(tile, scales, frozen["parameters"], model))
                    table = geometry(mask, scales, rgb)
                    del rgb
                rows, traces, marks = [], [], []
                for f in selected:
                    x, y, w, h = field_box(f, shape, scales)
                    local = table[COLUMNS].copy()
                    local.loc[:, COLUMNS[1:3]] -= np.array([x, y])
                    row, polygons, detail = evaluate_field(f, mask[y:y+h, x:x+w], local, scales, [x, y], "cellpose")
                    rows.append(row)
                    traces.extend(polygons)
                    marks.extend(detail)
                del mask
                for name, records in (("fields", rows), ("outlines", traces), ("landmarks", marks)):
                    pd.DataFrame(records).to_csv(stage / (name + ".csv"), index=False)
                write_json(stage / "signature.json", key)
        for name, tables in (("fields", totals), ("outlines", outlines), ("landmarks", landmarks)):
            try:
                tables.append(pd.read_csv(dest / (name + ".csv")))
            except pd.errors.EmptyDataError:
                pass  # Some fields have no traced outlines or eligible centers.
    for name, tables in (("fields", totals), ("outlines", outlines), ("landmarks", landmarks)):
        summary = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        summary.to_csv(root / f"{slug(stain)}_{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("search", "evaluate", "run"), default="run", nargs="?")
    parser.add_argument("--stain", choices=("Fast Myo", "H&E"))
    parser.add_argument("--published", action="store_true", help="evaluate the published automatic masks")
    args = parse_args(parser)
    if args.published and args.action != "evaluate":
        parser.error("--published requires evaluate")
    root = study_path("sam_experiment").resolve()
    for key in ("sam_comparison_archive", "sam_reference", "fast_myo_marks", "fast_myo_outlines", "cellpose_analysis"):
        if root.is_relative_to(study_path(key).resolve()):
            raise ValueError("Choose a separate experiment output directory")
    root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    model = None if args.published else load_model()
    deadline = time.monotonic() + 3600 * settings("cellpose_sam")["budget_hours"]
    with (root / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stain in ([args.stain] if args.stain else ["Fast Myo", "H&E"]):
            search = root / "search" / slug(stain)
            if args.action in ("search", "run"):
                search.mkdir(parents=True, exist_ok=True)
                for refine in (False, True):
                    search_grid(search, stain, model, deadline, refine=refine)
            if args.action in ("evaluate", "run"):
                frozen = frozen_record(stain) if args.published else json.loads((search / "frozen.json").read_text())
                evaluate(root / ("published" if args.published else "evaluation"), stain, frozen, model, args.published)


if __name__ == "__main__":
    main()
