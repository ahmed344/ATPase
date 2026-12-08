"""C1 development, frozen section inference and paired within-stain evaluation."""

import argparse
import fcntl
import hashlib
import itertools
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import tifffile

from atpase.analysis import image_id, read_level
from atpase.config import config, parse_args, pool_config, settings, study_path
from atpase.native import populate
from atpase.native_geometry import save_mask
from atpase.sam_comparison import COLUMNS, geometry, load_model, predict, tiled
from experiments.cellpose_fields import (
    digest,
    import_references,
    lock_annotations,
    prepare,
    raw_window,
    sections,
    write_json,
)
from experiments.cellpose_scoring import blinded_fields, evaluate_field, fast_fields, field_box, rates


def spec(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        px = ET.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        units = {"µm": 1, "um": 1, "nm": 0.001, "mm": 1000}
        scales = [
            float(px.attrib["PhysicalSize" + a]) * units[px.get("PhysicalSize" + a + "Unit", "µm")]
            for a in "XY"
        ]
        if not np.all(np.isfinite(scales)) or min(scales) <= 0:
            raise ValueError(f"Invalid calibration: {path}")
        return (page.imagelength, page.imagewidth), scales


def check_time():
    epoch = json.loads((study_path("cellpose_pilot") / "start.json").read_text())["epoch"]
    if time.time() >= epoch + settings("cellpose_sam")["budget_hours"] * 3600:
        raise TimeoutError("Study wall-clock budget exhausted")


def slug(stain):
    return "Fast_Myo" if stain == "Fast Myo" else "HE"


@lru_cache(maxsize=1)
def model_record(model):
    import torch

    return {
        "model": Path(model.pretrained_model).name,
        "sha256": digest(Path(model.pretrained_model)),
        "cellpose": version("cellpose"),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(model.device),
    }


def run_key():
    cfg = config()
    groups = ["cellpose_sam", "measurement", "segmentation", "native", "cropping", "paths", "pilot"]
    values = {k: cfg.values[k] for k in groups}
    # The independent morphology publication was added after the comparison was frozen.
    paths = values["paths"]
    values["paths"] = {**paths, "main": {k: v for k, v in paths["main"].items() if k != "cellpose_analysis"}}
    return hashlib.sha256(json.dumps([str(cfg.path("study")), values], sort_keys=True).encode()).hexdigest()


def search(stain, method, model=None, *, refine=False):
    pilot = study_path("cellpose_pilot")
    root = pilot / "search" / slug(stain) / method
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return search_grid(root, stain, method, model, refine)


def search_grid(root, stain, method, model, refine):
    pilot = study_path("cellpose_pilot")
    cfg = settings("cellpose_sam")
    if method == "cellpose":
        grid = {"pitch_um": cfg["pitch_um"], "cellprob": cfg["cellprob"], "flow": cfg["flow"]}
        provenance = model_record(model)
    else:
        grid = {"seed_um": cfg["he_seed_um"], "boundary": cfg["he_boundary"]}
        provenance = {"method": "Native marker-controlled watershed with eosin and septum evidence"}
    if stain == "Fast Myo":
        fields = fast_fields("development")
    else:
        fields = [f for f in blinded_fields() if f["role"] == "development"]
    path = next(p for s, p in sections() if s == stain and image_id(p) == fields[0]["image_id"])
    shape, scales = spec(path)
    crops = []
    for f in fields:
        box = field_box(f, shape, scales)
        crops.append((f, box, raw_window(path, box)))
    signature = {
        "config": run_key(),
        "model": provenance,
        "source": [str(path), path.stat().st_mtime_ns],
        "references": hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest(),
    }
    screening = list(itertools.product(*grid.values()))
    trials = screening.copy()
    if refine:
        screen = json.loads((root / "screen.json").read_text())
        budget = json.loads((pilot / "budget.json").read_text())
        if budget["extend"]:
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
        if refine and values not in screening:
            deadline = json.loads((pilot / "start.json").read_text())["epoch"] + cfg["budget_hours"] * 3600
            if time.time() + budget["reserve_seconds"] >= deadline:
                break
        start = time.monotonic()
        totals, outlines = [], []
        for f, box, rgb in crops:
            check_time()
            mask = predict(rgb, scales, params, model)
            table = geometry(mask, scales, rgb)
            score, traces, _ = evaluate_field(f, mask, table, scales, box[:2], method)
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


def verify_mask(path, source, table):
    shape, scales = spec(source)
    out_shape, out_scales = spec(path)
    if shape != out_shape or not np.allclose(scales, out_scales, rtol=0, atol=1e-12):
        raise ValueError(f"Output geometry differs: {path}")
    with tifffile.TiffFile(path) as tif:
        mask = tif.asarray(maxworkers=settings("runtime")["mask_workers"])
    measured = geometry(mask, scales).sort_values("label")
    saved = table.sort_values("label")
    np.testing.assert_array_equal(measured.label, saved.label)
    np.testing.assert_allclose(measured[COLUMNS[1:]], saved[COLUMNS[1:]], rtol=0, atol=1e-5)
    return mask


def run_section(stain, source, method, model=None, *, benchmark=False):
    base = study_path("cellpose_pilot") / "benchmarks" if benchmark else study_path("cellpose") / "images"
    dest = base / slug(stain) / image_id(source) / method
    native = study_path("native") / "images" / image_id(source)
    if stain == "Fast Myo" and method == "watershed":
        frozen = {
            "published": True,
            "sha256": digest(native / "fibers.ome.tif"),
            "table_sha256": digest(native / "measurements.csv"),
        }
    else:
        name = "screen.json" if benchmark else "frozen.json"
        frozen = json.loads(
            (study_path("cellpose_pilot") / "search" / slug(stain) / method / name).read_text()
        )
        if frozen["signature"]["config"] != run_key():
            raise ValueError("Frozen search configuration differs")
        if method == "cellpose" and model_record(model) != frozen["signature"]["model"]:
            raise ValueError("Inference environment differs from the frozen model")
    signature = {
        "frozen": frozen,
        "config": run_key(),
        "input": str(source),
        "mtime_ns": source.stat().st_mtime_ns,
    }
    with populate(dest) as stage:
        if stage is None:
            old = json.loads((dest / "section.json").read_text())
            if old["signature"] != signature or any(
                digest(dest / k) != v for k, v in old["sha256"].items()
            ):
                raise ValueError(f"Section checkpoint differs: {dest}")
            return
        compute_section(stain, source, method, model, stage, native, signature)


def compute_section(stain, source, method, model, dest, native, signature):
    check_time()
    start = time.monotonic()
    frozen = signature["frozen"]
    out_mask = dest / "fibers.ome.tif"
    if frozen.get("published"):
        shutil.copyfile(native / "fibers.ome.tif", out_mask)
        table = pd.read_csv(native / "measurements.csv")[COLUMNS]
    else:
        rgb, scales, _ = read_level(source, 0)
        runtime = settings("runtime")
        workers = min(runtime["native_workers"], runtime["cpu_limit"]) if method == "watershed" else 1
        mask = tiled(
            rgb, scales, lambda p: predict(p, scales, frozen["parameters"], model), check_time, workers
        )
        table = geometry(mask, scales, rgb)
        save_mask(out_mask, mask, scales)
        del rgb, mask
    table.insert(0, "image_id", image_id(source))
    table.to_csv(dest / "measurements.csv", index=False)
    verify_mask(out_mask, source, pd.read_csv(dest / "measurements.csv"))
    shape, scales = spec(source)
    write_json(
        dest / "section.json",
        {
            "signature": signature,
            "seconds": time.monotonic() - start,
            "n_fibers": len(table),
            "shape_yx": shape,
            "pixel_size_xy_um": scales,
            "verified": True,
            "sha256": {k: digest(dest / k) for k in ["fibers.ome.tif", "measurements.csv"]},
        },
    )
    print(f"Verified {stain} {image_id(source)} {method}", flush=True)


def ordered_sections(stain):
    return sorted(
        [p for s, p in sections() if s == stain], key=lambda p: (p.parent.name.split()[0] != "C1", p)
    )


def reserve():
    pilot = study_path("cellpose_pilot")
    path = pilot / "budget.json"
    if path.exists():
        return
    records = []
    search_seconds = 0
    for stain in ("Fast Myo", "H&E"):
        sources = ordered_sections(stain)
        total_px = sum(np.prod(spec(p)[0]) for p in sources)
        for m in ("watershed", "cellpose"):
            result = pilot / "benchmarks" / slug(stain) / image_id(sources[0]) / m / "section.json"
            run = json.loads(result.read_text())
            projection = float(run["seconds"] * total_px / np.prod(run["shape_yx"]))
            records.append(
                {
                    "stain": stain,
                    "method": m,
                    "section": image_id(sources[0]),
                    "seconds": run["seconds"],
                    "projected_cohort_seconds": projection,
                }
            )
            board = pilot / "search" / slug(stain) / m / "screening_trials.csv"
            if board.exists():
                search_seconds += pd.read_csv(board).seconds.max() * (26 if m == "cellpose" else 8)
    # Allow for variation in tissue density and working resolution, plus a
    # separate verification/reporting window from the study runtime budget.
    reserve_seconds = (
        2 * sum(r["projected_cohort_seconds"] for r in records)
        + settings("runtime")["shutdown_reserve_seconds"]
    )
    start = json.loads((pilot / "start.json").read_text())["epoch"]
    remaining = start + settings("cellpose_sam")["budget_hours"] * 3600 - time.time()
    write_json(
        path,
        {
            "c1_benchmarks": records,
            "reserve_seconds": reserve_seconds,
            "remaining_seconds": remaining,
            "projected_refinement_seconds": search_seconds,
            "extend": bool(remaining > reserve_seconds + 2 * search_seconds),
        },
    )


def infer_cpu(job):
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    stain, path = job
    run_section(stain, path, "watershed")


def infer_cohort(stains, methods, model):
    runtime = settings("runtime")
    workers = min(
        runtime["native_jobs"],
        max(1, runtime["cpu_limit"] // runtime["native_workers"]),
        max(1, int(runtime["memory_gb"] // runtime["trial_memory_gb"])),
    )
    paths = [(s, p) for s in stains for p in ordered_sections(s)]
    for c1 in (True, False):
        phase = [(s, p) for s, p in paths if (p.parent.name.split()[0] == "C1") == c1]
        if "watershed" in methods and phase:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"), **pool_config()
            ) as pool:
                list(pool.map(infer_cpu, phase))
        if "cellpose" in methods:
            for s, p in phase:
                run_section(s, p, "cellpose", model)


def verify_cohort():
    """Reopen the published files and connect every cohort row to its source outline."""
    from experiments.cellpose_report import replay_scores
    from native_myo_cohort import verify_links

    root = study_path("cellpose")
    manifest = pd.read_csv(root / "sections.csv").set_index(["stain", "image_id", "method"])
    if not manifest.index.is_unique:
        raise ValueError("Duplicate section or method in the published manifest")
    measurements = pd.read_csv(root / "fibers.csv")
    keys = ["stain", "image_id", "method", "label"]
    if measurements.duplicated(keys).any():
        raise ValueError("Duplicate fiber identity in published cohort measurements")
    paths = {(s, image_id(p), m): p for s, p in sections() for m in ("watershed", "cellpose")}
    references = blinded_fields()
    marked = {(f["stain"], f["image_id"]) for f in references if f["role"] == "audit"}
    if marked != {key[:2] for key in paths}:
        raise ValueError("Mounted sections differ from the frozen cohort audit inventory")
    if set(paths) != set(manifest.index):
        raise ValueError("Section manifest differs from the mounted source sections")
    grouped = measurements.groupby(keys[:3], sort=False)
    if set(grouped.groups) - set(paths):
        raise ValueError("Published measurements include an unknown section or method")
    for key, source in paths.items():
        entry = manifest.loc[key]
        mask_path = root / entry["mask"]
        if digest(mask_path) != entry.mask_sha256:
            raise ValueError(f"Mask checksum differs: {mask_path}")
        local = pd.read_csv(root / entry.measurements)
        if len(local) != entry.n_fibers or not local.image_id.eq(key[1]).all():
            raise ValueError(f"Measurement count or image identity differs: {key}")
        if (local.area_um2 < settings("measurement")["min_area_um2"]).any():
            raise ValueError(f"Published outline falls below the minimum physical area: {key}")
        joined = grouped.get_group(key) if key in grouped.groups else measurements.iloc[:0]
        pd.testing.assert_frame_equal(
            local[COLUMNS].reset_index(drop=True),
            joined[COLUMNS].reset_index(drop=True),
            check_dtype=False,
            rtol=1e-12,
            atol=1e-9,
        )
        verify_mask(mask_path, source, local)
    audit = pd.read_csv(root / "field_scores.csv").query("role == 'audit'")
    if not audit.groupby(keys[:3]).field.nunique().reindex(manifest.index).eq(2).all():
        raise ValueError("Each method requires two raw audit fields per cropped section")
    replay_scores()
    verify_links(root / "report.html")
    print(f"Verified {len(manifest)} masks and {len(measurements):,} measurement rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=["prepare", "lock", "search", "benchmark", "refine", "infer", "report", "verify", "run"],
    )
    parser.add_argument("--stain", choices=["Fast Myo", "H&E"])
    parser.add_argument("--method", choices=["cellpose", "watershed"])
    parser.add_argument(
        "--references", type=Path, help="reuse locked blinded fields from an earlier pilot in a fresh run"
    )
    args = parse_args(parser)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: settings("runtime")["cpu_limit"]])
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    try:
        execute(args)
    except (TimeoutError, MemoryError, RuntimeError, ImportError, OSError) as exc:
        if args.action in ("run", "infer"):
            from experiments.cellpose_report import publish

            publish(failure=f"{type(exc).__name__}: {exc}")
        raise


def execute(args):
    action = args.action
    if args.references is not None:
        import_references(args.references)
    if action == "prepare":
        prepare()
        return
    if action == "lock":
        lock_annotations()
        return
    if action == "report":
        from experiments.cellpose_report import publish

        publish()
        return
    if action == "verify":
        verify_cohort()
        return
    if action == "run" and not (study_path("cellpose_pilot") / "annotation_lock.json").exists():
        if not (study_path("cellpose_pilot") / "fields.json").exists():
            prepare()
        lock_annotations()
    stains = [args.stain] if args.stain else ["Fast Myo", "H&E"]
    methods = [args.method] if args.method else ["cellpose", "watershed"]
    model = load_model() if "cellpose" in methods else None
    for stain in stains:
        for method in methods:
            if action in ("run", "search") and (stain, method) != ("Fast Myo", "watershed"):
                search(stain, method, model)
    if action in ("run", "benchmark"):
        for stain in stains:
            for m in methods:
                run_section(stain, ordered_sections(stain)[0], m, model, benchmark=True)
                if (stain, m) == ("Fast Myo", "watershed"):
                    from experiments.search_native_fast_myo import reproduce_baseline

                    reproduce_baseline(
                        study_path("study"), study_path("cellpose_pilot") / "watershed_replay"
                    )
    if action in ("run", "refine"):
        reserve()
        for stain in stains:
            for m in methods:
                if (stain, m) != ("Fast Myo", "watershed"):
                    search(stain, m, model, refine=True)
    if action in ("run", "infer"):
        infer_cohort(stains, methods, model)
    if action == "run":
        from experiments.cellpose_report import publish

        publish()


if __name__ == "__main__":
    main()
