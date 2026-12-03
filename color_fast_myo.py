"""Segment and type every Fast Myo section using the approved C1 color workflow."""


import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import tifffile

from atpase.config import parse_args, pool_config, settings, study_path
from atpase.analysis import fast_myo_images, image_id, mask_digest, read_level, short_id
from atpase.measurement import apply_decisions, measure, recover_reviewed_outlines
from atpase.segmentation import segment
from atpase.color_review import GEOMETRY, candidate_panels, match_exclusions, review_candidates
from atpase.figures import result_figures, section_overviews, type_codes
from atpase.typing import CENTROIDS, color_calls, review_panel, summarize, verify_mask, write_report


def publish(stage, target, kind):
    """Expose complete generations. Retain the previous generation on a rerun."""
    (stage / "run.json").write_text(json.dumps({"workflow": "fast_myo_color", "product": kind})+"\n")
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        backup = None
        if target.exists():
            marker = target / "run.json"
            if not marker.is_file() or json.loads(marker.read_text()) != {"workflow":"fast_myo_color","product":kind}:
                raise ValueError(f"Destination already contains other data: {target}")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = target.with_name(f"{target.name}_previous_{stamp}")
            target.rename(backup)
        try:
            stage.rename(target)
        except OSError:
            if backup is not None:
                backup.rename(target)
            raise
    finally:
        os.close(directory)


def section_job(item, *, analysis, stage, prepare, pilot_id):
    crop, section, prior, decisions = item
    ident = image_id(crop)
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    original = analysis / "images" / ident
    dest = stage / "images" / ident
    dest.mkdir(parents=True)
    info = json.loads((original/"section.json").read_text())
    if (info["image_id"] != ident or info["stain"] != "Fast Myo"
            or mask_digest(original,info) != section["mask_digest"]):
        raise ValueError(f"{ident}: invalid reviewed baseline")
    rgb, scales, factors = read_level(crop, info["level"])
    old = tifffile.imread(original/"fibers.ome.tif",maxworkers=settings("runtime")["mask_workers"])
    old_ex = tifffile.imread(original/"exclusions.ome.tif",maxworkers=settings("runtime")["mask_workers"])
    if (list(old.shape) != info["shape_yx"] or old.shape != rgb.shape[:2] or old.shape != old_ex.shape
            or factors != info["downsample_xy"] or not np.allclose(scales,info["pixel_size_xy_um"])):
        raise ValueError(f"{ident}: calibration or geometry mismatch")
    baseline = pd.read_csv(original/"measurements.csv").sort_values("label")
    if not baseline.image_id.eq(ident).all():
        raise ValueError(f"{ident}: baseline table belongs to a different crop")
    verify_mask(old,baseline,section["n_fibers"],scales)
    print(f"Segmenting {short_id(ident)}",flush=True)
    labels, evidence, dark = segment(rgb,scales,color_boundaries=True)
    mask, excluded, candidates, _ = measure(labels,evidence,dark,scales,factors,ident,rgb)
    del labels,evidence,dark
    mask, excluded, candidates = recover_reviewed_outlines(rgb,old,baseline,mask,excluded,candidates,scales,factors)
    del old
    if ident == pilot_id:
        # The pilot already has explicit, geometry-checked decisions for this exact crop.
        pending = candidates.iloc[:0][["label",*GEOMETRY]].copy()
        auto_drop = decisions.iloc[:0].copy()
    else:
        matches = match_exclusions(prior,rgb,old_ex,mask,candidates,scales,factors,ident)
        matches.to_csv(dest/"prior_matches.csv",index=False)
        found = review_candidates(matches,candidates)
        pending = found.loc[~found.carry_exclusion].copy()
        auto_drop = found.loc[found.carry_exclusion].copy()
        auto_drop["exclusion_code"] = auto_drop.prior_code
        auto_drop["decision_source"] = f"previous exclusion, IoU >= {settings('review')['carry_iou']:.2f}"
    if prepare:
        proposals = pending.assign(image_id=ident)
        proposals.to_csv(dest/"review_candidates.csv", index=False)
        if len(pending):
            candidate_panels(rgb,mask,old_ex,pending,dest)
        print(f"{short_id(ident)}   {len(pending)} changed candidates to review",flush=True)
        return proposals
    del old_ex
    if (not decisions.empty and not decisions.exclusion_code.isin([0,8,9,10,11,13]).all()):
        raise ValueError(f"{ident}: invalid decision code")
    if ident != pilot_id:
        if set(decisions.label) != set(pending.label) or decisions.label.duplicated().any():
            raise ValueError(f"{ident}: decision labels differ from the current review candidates")
        actual = candidates.set_index("label").loc[decisions.label,GEOMETRY].to_numpy(float)
        if not np.allclose(actual,decisions[GEOMETRY].to_numpy(float),rtol=0,atol=1e-6):
            raise ValueError(f"{ident}: reviewed geometry changed")
    adjudicated = pd.concat([auto_drop,decisions],ignore_index=True) if len(auto_drop) else decisions.copy()
    drop = adjudicated[adjudicated.exclusion_code != 0]
    mask,excluded,table = apply_decisions(mask,excluded,candidates,drop)
    verify_mask(mask,table,len(table),scales)
    if np.any((mask > 0) & (excluded > 0)):
        raise ValueError(f"{ident}: a pixel belongs to both an accepted and an excluded profile")
    typed = color_calls(rgb,mask,table,scales,factors)
    windows = info["review_windows_xy_size"]
    codes = type_codes(typed)
    centers = typed[CENTROIDS].to_numpy(float)/factors
    panel, displayed = review_panel(rgb,mask,typed,codes,centers,windows,scales[0])
    section_overviews(rgb,mask,excluded,codes,displayed,len(windows),ident,dest)
    meta = dict(axes="YX",PhysicalSizeX=scales[0],PhysicalSizeY=scales[1],PhysicalSizeXUnit="µm",PhysicalSizeYUnit="µm")
    for name,array in [("fibers",mask),("exclusions",excluded)]:
        tifffile.imwrite(dest/(name+".ome.tif"),array,ome=True,tile=(256,256),compression="zlib",metadata=meta,maxworkers=settings("runtime")["mask_workers"])
    table.to_csv(dest/"measurements.csv",index=False)
    metadata = {k:info[k] for k in ("image_id","stain","level","pixel_size_xy_um","downsample_xy","shape_yx","review_windows_xy_size")}
    metadata.update(input=str(crop),typing_signal="blue_minus_red",baseline_mask_digest=section["mask_digest"])
    (dest/"section.json").write_text(json.dumps(metadata,indent=2)+"\n")
    status = "C1 pilot audit" if ident == pilot_id else "targeted exclusion review"
    note = ("Reproduced from the approved single-crop review." if ident == pilot_id else
            f"{len(auto_drop)} previous exclusions matched at IoU ≥ {settings('review')['carry_iou']:.2f}. "
            f"{len(decisions)} changed candidates checked on the stain.")
    row = dict(image_id=ident,source_slide=crop.parent.name,crop=crop.name,n_fibers=len(table),
               mask_digest=mask_digest(dest,metadata),status=status,review_notes=note,
               previous_n_fibers=section["n_fibers"],prior_review_notes=section["review_notes"])
    print(f"{short_id(ident)}   {len(table):,} profiles   {sum(typed.fiber_type=='unresolved'):,} unresolved",flush=True)
    return typed,summarize(typed,row),row,panel,adjudicated.assign(image_id=ident)


def run(root, output, review_dir, jobs=1, prepare=False):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    processed,analysis = study_path("processed", root),study_path("analysis", root)
    pilot_review = study_path("pilot", root)/"review"
    pilot_id = json.loads((pilot_review/"reference.json").read_text())["image_id"] if pilot_review.is_dir() else None
    crops = fast_myo_images(processed)
    manifest = pd.read_csv(analysis/"sections.csv",keep_default_na=False).set_index("image_id",drop=False)
    if not manifest.index.is_unique or set(map(image_id,crops)) != set(manifest.index):
        raise ValueError("Processed Fast Myo crops and reviewed segmentation manifest differ")
    prior = pd.read_csv(analysis/"adjudications.csv")
    columns = ["image_id","label",*GEOMETRY,"exclusion_code","decision_source"]
    reviewed = pd.DataFrame(columns=columns)
    if not prepare and (review_dir/"decisions.csv").is_file():
        reviewed = pd.read_csv(review_dir/"decisions.csv")
        if not reviewed.image_id.isin(manifest.index).all() or reviewed.image_id.eq(pilot_id).any():
            raise ValueError("Review contains an unknown section or duplicates the pilot exclusions")
    items = []
    for path in crops:
        ident = image_id(path)
        decisions = reviewed.loc[reviewed.image_id == ident]
        if ident == pilot_id:
            decisions = pd.read_csv(pilot_review/"exclusions.csv").assign(decision_source="C1 pilot")
        items.append((path,manifest.loc[ident].to_dict(),prior[prior.image_id==ident],decisions))
    target = review_dir/"proposals" if prepare else output
    protected = [processed,analysis,study_path("raw", root),study_path("analysis_original", root),study_path("typing", root),study_path("pilot", root)]
    if target.resolve() in (root.resolve(), *root.resolve().parents) or any(
            target.resolve().is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Choose a separate output directory")
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent,prefix=".fast-myo-") as temp:
        stage = Path(temp)/"results"
        stage.mkdir()
        worker = partial(section_job,analysis=analysis,stage=stage,prepare=prepare,pilot_id=pilot_id)
        if jobs == 1:
            results = list(map(worker,items))
        else:
            with ProcessPoolExecutor(max_workers=jobs, **pool_config()) as pool:
                results = list(pool.map(worker,items))
        if prepare:
            pd.concat(results,ignore_index=True).to_csv(stage/"review_candidates.csv",index=False)
        else:
            tables,groups,rows,panels,decisions = zip(*results)
            fibers = pd.concat(tables,ignore_index=True)
            summary = pd.DataFrame([row for group in groups for row in group])
            sections = pd.DataFrame(rows)
            fibers.to_csv(stage/"typed_fibers.csv",index=False)
            summary.to_csv(stage/"image_type_summary.csv",index=False)
            sections.to_csv(stage/"sections.csv",index=False)
            pd.concat(decisions,ignore_index=True).to_csv(stage/"adjudications.csv",index=False)
            previous = pd.read_csv(study_path("typing", root)/"image_type_summary.csv")
            comparison = comparison_table(summary,previous)
            aligned = comparison.set_index("image_id").reindex(sections.image_id)
            if (not np.array_equal(aligned.previous_accepted, sections.previous_n_fibers)
                    or not np.array_equal(aligned.accepted, sections.n_fibers)):
                raise ValueError("Typing counts and segmentation manifest disagree")
            comparison.to_csv(stage/"section_comparison.csv",index=False)
            result_figures(summary,fibers,stage)
            write_report(summary,dict(zip(sections.image_id,panels)),stage/"report.html",
                         color=True,comparison=comparison)
        publish(stage,target,"review proposals" if prepare else "cohort results")


def comparison_table(summary, previous):
    counts = summary.pivot(index="image_id",columns="fiber_type",values="n")
    old = previous.pivot(index="image_id",columns="fiber_type",values="n")
    if set(counts.index) != set(old.index):
        raise ValueError("Previous and current typing sections differ")
    result = old.add_prefix("previous_").join(counts)
    result["specimen"] = result.index.str.split().str[0]
    result["cohort"] = result.specimen.map(lambda s: settings("specimens").get(s,("Unknown",))[0])
    for prefix in ("previous_", ""):
        result[prefix+"accepted"] = result[[prefix+k for k in ("type_1","type_2","unresolved")]].sum(axis=1)
        result[prefix+"unresolved_pct"] = 100*result[prefix+"unresolved"]/result[prefix+"accepted"].replace(0,np.nan)
    return result.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path,help="study directory containing Processed and the reviewed baseline")
    parser.add_argument("output", nargs="?", type=Path,help="separate cohort output directory")
    parser.add_argument("--review-dir",type=Path,help="location of cross-section review decisions and proposals")
    parser.add_argument("--prepare-review",action="store_true",help="render new outlines overlapping previously excluded profiles")
    parser.add_argument("--jobs",type=int)
    args = parse_args(parser)
    root = args.root or study_path("study")
    run(root, args.output or study_path("color", root), args.review_dir or study_path("color_review", root),
        settings("runtime")["jobs"] if args.jobs is None else args.jobs, args.prepare_review)
