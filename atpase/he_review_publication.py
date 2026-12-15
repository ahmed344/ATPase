"""Reconcile the frozen visual review with both generations of native H&E masks."""

import json

import numpy as np
import pandas as pd
from PIL import Image
import tifffile

from atpase.config import config, pool_config, settings, study_path
from atpase.he_cleanup import screen_section
from atpase.he_visual_review import OUTCOMES, sources, visual_decisions
from atpase.images import image_views, read_level, read_mask, read_window, save_mask, spec
from atpase.sam_analysis import FILES, folder
from atpase.sam_inputs import verified_csv, verify_hash
from atpase.sam_review import adjudicate, notes_path
from atpase.sam_verify import verify_preview
from atpase.storage import digest, populate, write_json
from experiments.cellpose_scoring import CENTROIDS, blinded_fields, evaluate_field, field_box


def csv(path):
    return pd.read_csv(path, float_precision="round_trip",
                       dtype={"image_sha256": str, "mask_sha256": str, "sheet_sha256": str,
                              "automatic_mask_sha256": str})


def same(actual, expected):
    # Empty sections and review-only columns can lose their dtype in a CSV
    # round trip. Compare each populated value exactly, including sparse IDs.
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_exact=True, check_dtype=not actual.empty and "extension" not in config().values)


def decisions_for_section(path, src, auto, signed, baseline):
    original = csv(src/"measurements.csv")
    current = csv(auto/"measurements.csv")
    previous = folder(baseline/"reviewed", "H&E", path)
    old = json.loads((previous/"review.json").read_text())
    record = json.loads((src/"section.json").read_text())
    prior_note = notes_path(baseline, "H&E", path)
    verify_hash(prior_note, old["inputs"]["notes_sha256"])
    note = json.loads(prior_note.read_text())
    verify_hash(src/"panels/panels.json", note["panels_sha256"])
    panels = json.loads((src/"panels/panels.json").read_text())
    targets = verified_csv(src/"panels/review_targets.csv", panels["sha256"]["review_targets.csv"])
    prior, _ = adjudicate(record, note, targets, panels, original)
    historical = verified_csv(previous/"decisions.csv", old["sha256"]["decisions.csv"])
    pd.testing.assert_frame_equal(prior, historical, rtol=1e-14, check_dtype=not prior.empty)
    frozen = original[original.area_um2 < settings("he_cleanup")["small_area_um2"]]
    same(signed[original.columns], frozen)
    if (not signed.mask_sha256.eq(record["sha256"]["fibers.ome.tif"]).all()
            or not signed.image_sha256.eq(record["signature"]["source_sha256"]).all()):
        raise ValueError(f"Frozen source hashes differ for {src.name}")
    prior = historical[~historical.label.isin(signed.label)].copy()
    prior["reviewer"] = note["reviewer"]
    prior["image_sha256"] = record["signature"]["source_sha256"]
    fresh = signed.copy()
    fresh["decision"] = fresh.visual_code.map(lambda c: OUTCOMES[c][0])
    fresh["reason"] = fresh.visual_code.map(lambda c: OUTCOMES[c][1])
    fresh["selection"] = "blinded native small-profile review"
    fresh["automatic_mask_sha256"] = fresh.mask_sha256
    decisions = pd.concat([prior, fresh], ignore_index=True).sort_values("label", ignore_index=True)
    decisions["automatic_decision"] = np.where(decisions.label.isin(current.label), "keep", "exclude")
    kept = original[~original.label.isin(decisions.loc[decisions.decision == "exclude", "label"])]
    return original, current, kept, decisions, note


def score_fields(fields, masks, scales):
    rows, marks = [], []
    for field in fields:
        identity = {k: field[k] for k in ("image_id", "field", "role")}
        row = identity.copy()
        by_mark = {}
        for name, (path, table) in masks.items():
            with tifffile.TiffFile(path) as tif, path.open("rb") as stream:
                page = tif.pages[0]
                x, y, w, h = field_box(field, page.shape, scales)
                patch = read_window(page, stream, x, y, w, h)
            local = table.copy()
            local[CENTROIDS] -= [x, y]
            counts, _, detail = evaluate_field(field, patch, local, scales, (x, y), name)
            row.update({name+"_"+k: counts[k] for k in ("fp", "single", "reference_fibers")})
            for d in detail:
                mark = by_mark.setdefault(d["mark"], {**identity, "mark": d["mark"]})
                mark[name] = d["detection"]
                mark[name+"_labels"] = d["labels"]
        rows.append(row)
        marks.extend(by_mark.values())
    return rows, marks


def verify_pair(directory, path, original, excluded, removed):
    geometry = spec(path)
    drop = np.zeros(int(original.max())+1, bool)
    drop[removed.to_numpy(int)] = True
    for name in ("fibers.ome.tif", "excluded.ome.tif"):
        if spec(directory/name) != geometry:
            raise ValueError(f"Native mask shape or calibration differs: {directory/name}")
        mask = read_mask(directory/name)
        for y in range(0, len(original), 256):
            part = np.s_[y:y+256]
            section = original[part]
            expected = (np.where(drop[section], 0, section) if name == "fibers.ome.tif"
                        else np.where(drop[section], section, excluded[part]))
            np.testing.assert_array_equal(mask[part], expected)
        del mask


def reconcile_section(root, path, src, signed, fields, proof, verify_only):
    baseline = study_path("sam_before_he_small_review")
    auto = folder(root, "H&E", path)
    previous = folder(baseline/"reviewed", "H&E", path)
    dest = folder(root/"reviewed", "H&E", path)
    for name in (*FILES, "section.json"):
        verify_hash(src/name, proof[str((src/name).relative_to(baseline))])
    original, current, kept, decisions, note = decisions_for_section(path, src, auto, signed, baseline)
    if digest(notes_path(root, "H&E", path)) != digest(notes_path(baseline, "H&E", path)):
        raise ValueError(f"Historical review notes differ: {src.name}")
    native = read_mask(src/"fibers.ome.tif")
    excluded = read_mask(src/"excluded.ome.tif")
    original_reasons = csv(src/"exclusions.csv")
    replay = screen_section(path, native, original)
    if not replay.label.isin(signed.label).all():
        raise ValueError(f"Automatic reclassification outside the frozen cohort: {src.name}")
    same(current, original[~original.label.isin(replay.label)])
    same(csv(auto/"exclusions.csv"), pd.concat([original_reasons, replay]).sort_values("label"))
    verify_pair(auto, path, native, excluded, replay.label)

    removed = decisions[decisions.decision == "exclude"]
    reasons = pd.concat([original_reasons, removed[["label", "reason"]]]).sort_values("label")
    scales = spec(path)[1]
    rgb, display_scales, (rx, ry) = read_level(path, settings("sam_publication")["display_level"])
    if verify_only and not (dest/"review.json").is_file():
        raise ValueError(f"Missing reviewed H&E publication: {dest}")
    with populate(dest) as stage:
        if stage is not None:
            reject = np.zeros(int(native.max())+1, bool)
            reject[removed.label.to_numpy(int)] = True
            for y in range(0, len(native), 256):
                block = native[y:y+256]
                hit = reject[block]
                excluded[y:y+256][hit] = block[hit]
                block[hit] = 0
            save_mask(stage/"fibers.ome.tif", native, scales)
            save_mask(stage/"excluded.ome.tif", excluded, scales)
            kept.to_csv(stage/"measurements.csv", index=False)
            reasons.to_csv(stage/"exclusions.csv", index=False)
            decisions.to_csv(stage/"decisions.csv", index=False)
            windows = image_views(rgb, native[::ry, ::rx], excluded[::ry, ::rx], display_scales, path, stage)
            with Image.open(stage/"overview_full.jpg") as preview:
                size = preview.size
            write_json(stage/"review.json", {
                "baseline_review_sha256": digest(previous/"review.json"),
                "source_sha256": note["mask_sha256"], "image_sha256": digest(path),
                "display_stride_xy": [rx, ry], "preview_size_wh": size,
                "windows_xywh_level0": [[x*rx, y*ry, side*rx, side*ry] for x, y, side in windows],
                "sha256": {p.name: digest(p) for p in stage.iterdir() if p.is_file()},
            })
            del native, excluded
            native, excluded = (read_mask(src/k) for k in ("fibers.ome.tif", "excluded.ome.tif"))
    del rgb
    record = json.loads((dest/"review.json").read_text())
    if (record["source_sha256"] != note["mask_sha256"] or record["image_sha256"] != digest(path)
            or record["baseline_review_sha256"] != digest(previous/"review.json")):
        raise ValueError(f"Review binding differs: {dest}")
    for name, checksum in record["sha256"].items():
        verify_hash(dest/name, checksum)
    same(csv(dest/"decisions.csv"), decisions)
    same(csv(dest/"measurements.csv"), kept)
    same(csv(dest/"exclusions.csv"), reasons)
    verify_pair(dest, path, native, excluded, removed.label)
    del native, excluded
    verify_preview(path, dest, record, read_mask(dest/"fibers.ome.tif"), read_mask(dest/"excluded.ome.tif"))
    old = json.loads((previous/"review.json").read_text())
    verify_hash(previous/"fibers.ome.tif", old["sha256"]["fibers.ome.tif"])
    prior = verified_csv(previous/"measurements.csv", old["sha256"]["measurements.csv"])
    scores, marks = score_fields(fields, {
        "baseline_auto": (src/"fibers.ome.tif", original), "new_auto": (auto/"fibers.ome.tif", current),
        "prior_review": (previous/"fibers.ome.tif", prior), "new_review": (dest/"fibers.ome.tif", kept)}, scales)
    fresh = decisions[decisions.label.isin(signed.label)]
    counts = dict(source_slide=path.parent.name, image_id=src.name, before_automatic=len(original),
                  after_automatic=len(current), before_reviewed=len(prior), after_reviewed=len(kept),
                  candidates=len(fresh), automatic_flags=len(replay), confirmed_artifacts=int((fresh.decision == "exclude").sum()),
                  ambiguous_retained=int((fresh.visual_code == "a").sum()),
                  restored=int(((fresh.decision == "keep") & (fresh.automatic_decision == "exclude")).sum()),
                  extra_exclusions=int(((fresh.decision == "exclude") & (fresh.automatic_decision == "keep")).sum()))
    counts["disagreements"] = counts["restored"]+counts["extra_exclusions"]
    return (kept, decisions, note), counts, scores, marks


def _reconcile_one(args):
    return reconcile_section(*args)


def reconcile(root, verify_only):
    if "extension" in config().values:
        from atpase.expanded_review import reconcile_extension
        return reconcile_extension(root,verify_only)

    signed = visual_decisions(root)
    fields = [f for f in blinded_fields() if f["stain"] == "H&E"]
    sections, counts, scores, marks = {}, [], [], []
    baseline = study_path("sam_before_he_small_review")
    proof = json.loads((baseline/"verification.json").read_text())["primary_sha256"]
    from concurrent.futures import ProcessPoolExecutor
    items = [(root,path,src,signed[signed.image_id == src.name],
              [f for f in fields if f["image_id"] == src.name],proof,verify_only) for path,src in sources()]
    with ProcessPoolExecutor(max_workers=min(3,settings("runtime")["jobs"]), **pool_config()) as pool:
        for (_,_,src,*_), (result,count,rows,details) in zip(items,pool.map(_reconcile_one,items)):
            sections[src.name] = result
            counts.append(count)
            scores.extend(rows)
            marks.extend(details)
            print(f"Reconciled reviewed H&E {src.name}", flush=True)
    counts, scores, marks = map(pd.DataFrame, (counts, scores, marks))
    slides = counts.drop(columns="image_id").groupby("source_slide", sort=False).sum().reset_index()
    held = scores[scores.role.isin(["audit", "reserved"])]
    if (len(scores) != len(fields) or len(held) != 36 or len(scores) != 44 or
            tuple(held[["baseline_auto_fp","new_auto_fp","baseline_auto_single","new_auto_single"]].sum())
            != (36, 32, 150, 150) or counts.automatic_flags.sum() != 3731
            or counts.loc[counts.source_slide.str.startswith("P1 "), "automatic_flags"].sum() != 9):
        raise ValueError("Reference field replay or automatic dry-run inventory differs")
    products = {"he_cleanup_counts.csv": counts, "he_cleanup_by_slide.csv": slides,
                "he_cleanup_validation.csv": scores, "he_reference_marks.csv": marks}
    for name, table in products.items():
        if verify_only:
            same(pd.read_csv(root/name, keep_default_na=False), table)
        else:
            table.to_csv(root/name, index=False)
    lost_label = [bool(set(before.split()) - set(after.split()))
                  for before, after in zip(marks.prior_review_labels, marks.new_review_labels)]
    lost = marks[np.asarray(lost_label) | ((marks.prior_review == "single") & (marks.new_review != "single"))]
    if len(lost):
        raise ValueError("Reviewed reference fibers require investigation:\n"+lost.to_string(index=False))
    return sections
