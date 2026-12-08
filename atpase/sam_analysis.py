"""Section checkpoints for the independent, automatic Cellpose-SAM morphology run."""

import json
import time
from collections import Counter

import numpy as np

from atpase.images import image_id, read_level, save_mask, sections, slug, spec
from atpase.sam import geometry, load_model, model_record, predict, tiled
from atpase.storage import digest, populate, write_json
from atpase.config import settings, study_path


FILES = ("fibers.ome.tif", "measurements.csv", "excluded.ome.tif", "exclusions.csv")


def inventory():
    crops = sections()
    expected = settings("sam_publication")["reference_sections"]
    if Counter(s for s, _ in crops) != expected:
        raise ValueError(f"Mounted crop counts differ from {expected}")
    keys = [(s, image_id(p)) for s, p in crops]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate section identity")
    for stain in expected:
        if {p.parent.name.split()[0] for s, p in crops if s == stain} != set(settings("specimens")):
            raise ValueError(f"Specimen inventory differs for {stain}")
    return crops


def folder(root, stain, path):
    return root / "images" / slug(stain) / image_id(path)


def frozen_record(stain):
    path = study_path("sam_reference") / "search" / slug(stain) / "cellpose" / "frozen.json"
    record = json.loads(path.read_text())
    if (record["parameters"] != settings("sam_publication")["frozen_parameters"][stain]
            or record["signature"]["model"]["model"] != settings("cellpose_sam")["model"]):
        raise ValueError(f"Configured {stain} inference settings differ from the frozen search: {path}")
    return record


def signature(stain, path, frozen):
    shape, scales = spec(path)
    cfg = settings("cellpose_sam")
    return {
        "input": str(path), "source_sha256": digest(path), "shape_yx": list(shape),
        "pixel_size_xy_um": scales, "parameters": frozen["parameters"],
        "model": frozen["signature"]["model"], "eligibility": settings("measurement"),
        "tiling": {k: cfg[k] for k in ("batch_size", "core_um", "duplicate_iou", "glass_green")},
        "halo_um": cfg["halo_um"],
        "stain": stain, "specimen": path.parent.name.split()[0],
        "group": settings("specimens")[path.parent.name.split()[0]][0], "image_id": image_id(path),
    }


def matches_signature(saved, expected, group):
    """Old checkpoints also record settings used only by the retired workflows."""
    active = {k: saved.get(group, {}).get(k) for k in expected[group]}
    return {**saved, group: active} == expected


def check_files(dest, record):
    for name in FILES:
        if digest(dest / name) != record["sha256"][name]:
            raise ValueError(f"Section checkpoint checksum differs: {dest / name}")


def infer(root, crops):
    model = None
    for stain, path in crops:
        dest = folder(root, stain, path)
        frozen = frozen_record(stain)
        inputs = signature(stain, path, frozen)
        with populate(dest) as stage:
            if stage is None:
                record = json.loads((dest / "section.json").read_text())
                if not matches_signature(record["signature"], inputs, "eligibility"):
                    raise ValueError(f"Incompatible inference checkpoint: {dest}")
                check_files(dest, record)
                continue
            if model is None:
                model = load_model()
            if model_record(model) != frozen["signature"]["model"]:
                raise ValueError(f"Inference environment differs from the frozen {stain} model")
            start = time.monotonic()
            rgb, scales, _ = read_level(path, 0)
            mask = tiled(rgb, scales, lambda tile: predict(tile, scales, inputs["parameters"], model))
            excluded = np.empty_like(mask)
            table, reasons = geometry(mask, scales, rgb, exclusions=excluded)
            for key in ("image_id", "group", "specimen", "stain"):
                table.insert(0, key, inputs[key])
            table.to_csv(stage / "measurements.csv", index=False)
            reasons.to_csv(stage / "exclusions.csv", index=False)
            save_mask(stage / "fibers.ome.tif", mask, scales)
            save_mask(stage / "excluded.ome.tif", excluded, scales)
            del mask, rgb, excluded
            record = {"signature": inputs, "n_fibers": len(table), "n_excluded": len(reasons),
                      "seconds": time.monotonic() - start, "sha256": {f: digest(stage / f) for f in FILES}}
            write_json(stage / "section.json", record)
        print(f"{stain} {image_id(path)}: {len(table):,} automatic profiles", flush=True)
