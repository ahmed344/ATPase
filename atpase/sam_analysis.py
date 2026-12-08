"""Section checkpoints for the independent, automatic Cellpose-SAM morphology run."""

import json
import shutil
import time
from collections import Counter

import numpy as np
import pandas as pd

from atpase.images import image_id, read_level, read_mask, save_mask, sections, slug, spec
from atpase.sam import geometry, load_model, model_record, predict, tiled
from atpase.storage import digest, populate, write_json
from atpase.config import settings, study_path
from atpase.he_cleanup import filter_section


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
        **({"he_cleanup": settings("he_cleanup")} if stain == "H&E" else {}),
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


def clean_checkpoint(src, stage, inputs, proof):
    """Reapply H&E eligibility to a verified, pre-cleanup primary checkpoint."""
    for name in (*FILES, "section.json"):
        key = f"images/{slug(inputs['stain'])}/{src.name}/{name}"
        if digest(src / name) != proof[key]:
            raise ValueError(f"Source publication checksum differs: {src / name}")
    record = json.loads((src / "section.json").read_text())
    base = {k: v for k, v in inputs.items() if k != "he_cleanup"}
    if "he_cleanup" in record["signature"] and "he_cleanup" in inputs:
        base["he_cleanup"] = {k: v for k, v in inputs["he_cleanup"].items() if not k.startswith("small_")}
    if not matches_signature(record["signature"], base, "eligibility"):
        raise ValueError(f"Incompatible pre-cleanup checkpoint: {src}")
    check_files(src, record)
    if inputs["stain"] == "Fast Myo":
        shutil.copytree(src, stage, dirs_exist_ok=True)
        return
    mask = read_mask(src / "fibers.ome.tif")
    excluded = read_mask(src / "excluded.ome.tif")
    table = pd.read_csv(src / "measurements.csv", float_precision="round_trip")
    reasons = pd.read_csv(src / "exclusions.csv")
    kept, reasons = filter_section(inputs["input"], mask, excluded, table, reasons)
    if len(kept) + len(reasons) != record["n_fibers"] + record["n_excluded"]:
        raise ValueError(f"H&E inventory changed during cleanup: {src}")
    save_mask(stage / "fibers.ome.tif", mask, inputs["pixel_size_xy_um"])
    save_mask(stage / "excluded.ome.tif", excluded, inputs["pixel_size_xy_um"])
    kept.to_csv(stage / "measurements.csv", index=False)
    reasons.to_csv(stage / "exclusions.csv", index=False)
    write_json(stage / "section.json", {**record, "signature": inputs, "parent_sha256": record["sha256"],
               "n_fibers": len(kept), "n_excluded": len(reasons), "sha256": {k: digest(stage/k) for k in FILES}})


def infer(root, crops, source=None):
    model = None
    proof = None
    if source is not None:
        if root.resolve() == source.resolve():
            raise ValueError("Choose a separate output directory for reprocessing")
        proof = json.loads((source / "verification.json").read_text())["primary_sha256"]
    for stain, path in crops:
        dest = folder(root, stain, path)
        frozen = frozen_record(stain)
        inputs = signature(stain, path, frozen)
        with populate(dest) as stage:
            if stage is None:
                record = json.loads((dest / "section.json").read_text())
                if not matches_signature(record["signature"], inputs, "eligibility"):
                    raise ValueError(f"Incompatible inference checkpoint: {dest}")
                if proof is not None:
                    prefix = dest.relative_to(root)
                    parent = {k: proof[str(prefix / k)] for k in FILES}
                    bound = record.get("parent_sha256") if stain == "H&E" else record["sha256"]
                    if bound != parent:
                        raise ValueError(f"Checkpoint belongs to another source publication: {dest}")
                check_files(dest, record)
                continue
            if source is not None:
                clean_checkpoint(folder(source, stain, path), stage, inputs, proof)
                print(f"Prepared {stain} {dest.name}", flush=True)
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
            del rgb
            if stain == "H&E":
                table, reasons = filter_section(path, mask, excluded, table, reasons)
            for key in ("image_id", "group", "specimen", "stain"):
                table.insert(0, key, inputs[key])
            table.to_csv(stage / "measurements.csv", index=False)
            reasons.to_csv(stage / "exclusions.csv", index=False)
            save_mask(stage / "fibers.ome.tif", mask, scales)
            save_mask(stage / "excluded.ome.tif", excluded, scales)
            del mask, excluded
            record = {"signature": inputs, "n_fibers": len(table), "n_excluded": len(reasons),
                      "seconds": time.monotonic() - start, "sha256": {f: digest(stage / f) for f in FILES}}
            write_json(stage / "section.json", record)
        print(f"{stain} {image_id(path)}: {len(table):,} automatic profiles", flush=True)
