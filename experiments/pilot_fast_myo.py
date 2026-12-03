"""Run a color-aware Fast Myo pilot on one processed crop with saved baseline results."""


import argparse
import json
from shutil import copyfile
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import tifffile

from atpase.config import parse_args, pilot_crop, settings, study_path
from atpase.measurement import FIBER_COLUMNS, apply_decisions, measure, recover_reviewed_outlines
from atpase.analysis import image_id, mask_digest, read_level
from atpase.segmentation import segment
from atpase.figures import inner_edges, section_overviews, type_codes
from atpase.typing import color_calls, summarize, verify_mask
from experiments.pilot_review import field_comparisons, score_reference, write_report


def prior_reviews(prior, old_mask, old_excluded, rgb, labels, table, scales, factors, dest):
    """Reconstruct reviewed geometries from the saved pixel masks and compare by overlap."""
    lookup = table.set_index('label')
    records = []
    panels = []
    for row in prior.itertuples():
        cx, cy = np.array([row.centroid_x_level0_px, row.centroid_y_level0_px]) / factors
        radius = int(np.ceil(settings("review")["match_radius_scale"] * np.sqrt(row.area_um2 / np.prod(scales)))) + settings("review")["match_padding_px"]
        y, x = max(0, int(cy) - radius), max(0, int(cx) - radius)
        box = np.s_[y:int(cy)+radius+1, x:int(cx)+radius+1]
        if row.exclusion_code:
            _, comp = cv2.connectedComponents((old_excluded[box] == row.exclusion_code).astype(np.uint8))
        else:
            comp = old_mask[box]
        key = comp[int(cy)-y, int(cx)-x]
        old = comp == key
        if key == 0 or not np.isclose(old.sum() * np.prod(scales), row.area_um2):
            raise ValueError(f'Cannot verify reviewed geometry of automatic label {row.label}')
        local = labels[box]
        ids, counts = np.unique(local[old], return_counts=True)
        overlaps = []
        for new_id, count in zip(ids, counts):
            if new_id:
                area_px = lookup.at[new_id, 'area_um2'] / np.prod(scales)
                iou = count / (old.sum() + area_px - count)
                overlaps.append((int(new_id), float(iou)))
        overlaps.sort(key=lambda t: -t[1])
        records.append(dict(prior_label=row.label, previous_code=row.exclusion_code,
                            previous_decision=row.review_decision,
                            overlapping_candidates=' '.join(f'{k}={v:.3f}' for k,v in overlaps)))
        ys, xs = np.nonzero(old)
        pad = 16
        crop = np.s_[max(0,ys.min()-pad):ys.max()+pad+1,max(0,xs.min()-pad):xs.max()+pad+1]
        raw = rgb[box][crop]
        before = raw.copy()
        after = raw.copy()
        before[inner_edges(old[crop])] = (255,190,20)
        after[inner_edges(local[crop])] = (30,240,217)
        images = [Image.fromarray(a) for a in (raw,before,after)]
        draw = ImageDraw.Draw(images[-1])
        for k, _ in overlaps:
            yy, xx = np.nonzero(local[crop] == k)
            mid = np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2)
            draw.text((xx[mid], yy[mid]), str(k), anchor='mm', fill='white', stroke_width=1, stroke_fill='black')
        tile = Image.new('RGB',(480,180),'white')
        ImageDraw.Draw(tile).text((3,1), f'{row.label}   {row.review_decision}',fill='black')
        for j,im in enumerate(images):
            im.thumbnail((158,155))
            tile.paste(im,(j*160+(160-im.width)//2,21+(155-im.height)//2))
        panels.append(tile)
    frame = pd.DataFrame(records)
    frame.to_csv(dest/'prior_review_overlap.csv',index=False)
    if panels:
        sheet = Image.new('RGB',(960,180*((len(panels)+1)//2)), 'white')
        for j,tile in enumerate(panels):
            sheet.paste(tile,(j%2*480,j//2*180))
        sheet.save(dest/'prior_review.jpg',quality=95)
    return frame


def run(crop, output=None, prepare=False, review=None):
    ident = image_id(crop)
    root = study_path("study")
    if not crop.resolve().is_relative_to(study_path("processed")):
        root = crop.resolve().parents[3]
    output = output or study_path("pilot", root)
    review = review or study_path("pilot", root)/"review"
    if output.resolve().is_relative_to(review.resolve()):
        raise ValueError("Choose a pilot output outside the saved review inputs")
    analysis = study_path("analysis", root)
    typing = study_path("typing", root)
    if (crop.resolve().parents[2] != study_path('processed', root).resolve() or not crop.parents[1].name.casefold().endswith('fast myo')
            or any(output.resolve().is_relative_to(p.resolve())
                   for p in (study_path('processed', root), study_path('raw', root), analysis, typing))
            or output.resolve() in (root.resolve(), *root.resolve().parents)):
        raise ValueError('Choose a processed Fast Myo crop and a separate pilot output directory')
    section = pd.read_csv(analysis/'sections.csv').set_index('image_id').loc[ident].to_dict()
    section['image_id'] = ident
    dest = analysis/'images'/ident
    info = json.loads((dest/'section.json').read_text())
    if (info['image_id'] != ident or info['stain'] != 'Fast Myo' or
            mask_digest(dest,info) != section['mask_digest']):
        raise ValueError('Baseline reviewed mask digest or stain differs')
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    rgb, scales, factors = read_level(crop, info['level'])
    baseline = pd.read_csv(typing/'typed_fibers.csv')
    baseline = baseline.loc[baseline.image_id == ident].reset_index(drop=True)
    table = pd.read_csv(dest/'measurements.csv').sort_values('label').reset_index(drop=True)
    baseline = baseline.sort_values('label').reset_index(drop=True)
    pd.testing.assert_frame_equal(table[FIBER_COLUMNS],baseline[FIBER_COLUMNS],check_exact=True)
    old = tifffile.imread(dest/'fibers.ome.tif')
    old_ex = tifffile.imread(dest/'exclusions.ome.tif')
    if (old.shape != rgb.shape[:2] or old.shape != old_ex.shape or list(old.shape) != info['shape_yx']
            or not np.allclose(scales,info['pixel_size_xy_um']) or factors != info['downsample_xy']):
        raise ValueError('Source and reviewed masks differ in dimensions or calibration')
    verify_mask(old, table, section['n_fibers'], scales)
    output.mkdir(parents=True,exist_ok=True)
    manifest = review/'reference.json'
    reference = json.loads(manifest.read_text())
    if reference['image_id'] != ident or reference['level'] != info['level']:
        raise ValueError('Review marks belong to another section or pyramid level')
    development = [(f'Field {n}',*win) for n,win in enumerate(info['review_windows_xy_size'],1)]
    # The additional review field comes from the saved baseline report.
    development += [('High unresolved',*reference['baseline_unresolved_window'])]
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        print('Typing the existing masks',flush=True)
        fixed = color_calls(rgb,old,table,scales,factors)
        fixed['baseline_type'] = baseline.fiber_type
        fixed['baseline_unresolved_reason'] = baseline.unresolved_reason
        print('Segmenting the single crop',flush=True)
        labels, evidence, dark = segment(rgb,scales,color_boundaries=True)
        mask, ex, candidates, _ = measure(labels,evidence,dark,scales,factors,ident,rgb)
        del labels, evidence, dark
        mask, ex, candidates = recover_reviewed_outlines(rgb,old,table,mask,ex,candidates,scales,factors)
        prior = pd.read_csv(analysis/'adjudications.csv')
        overlaps = prior_reviews(prior[prior.image_id == ident],old,old_ex,rgb,mask,candidates,scales,factors,stage)
        if prepare:
            candidates.to_csv(stage/'automatic_candidates.csv',index=False)
            field_comparisons(rgb,old,old_ex,baseline,mask,ex,None,development,stage,factors)
            publish = output/'development'
        else:
            decisions = pd.read_csv(review/'exclusions.csv')
            notes = pd.read_csv(review/'prior_decisions.csv')
            if sorted(notes.prior_label) != sorted(overlaps.prior_label) or notes.disposition.isna().any():
                raise ValueError('Expected a disposition for every prior reviewed profile')
            mask, ex, candidates = apply_decisions(mask,ex,candidates,decisions)
            verify_mask(mask,candidates,len(candidates),scales)
            pilot = color_calls(rgb,mask,candidates,scales,factors)
            fixed.to_csv(stage/'fixed_mask_typing.csv',index=False)
            pilot.to_csv(stage/'typed_fibers.csv',index=False)
            info_new = dict(section,status='pilot',review_notes='Single-crop visual audit')
            summary = pd.DataFrame(summarize(pilot,info_new))
            summary.to_csv(stage/'image_type_summary.csv',index=False)
            metadata = dict(axes='YX', PhysicalSizeX=scales[0], PhysicalSizeY=scales[1],
                            PhysicalSizeXUnit='µm', PhysicalSizeYUnit='µm')
            for name,array in [('fibers',mask),('exclusions',ex)]:
                tifffile.imwrite(stage/(name+'.ome.tif'),array,ome=True,tile=(256,256),compression='zlib',metadata=metadata)
            runs = {'Current':(old,baseline),'Color on current masks':(old,fixed),'Pilot':(mask,pilot)}
            metrics = score_reference(reference,runs,factors,stage)
            held = [(key,*field['origin'],reference['side']) for key,field in reference['fields'].items()]
            fields = field_comparisons(rgb,old,old_ex,baseline,mask,ex,pilot,development+held,stage,factors)
            section_overviews(rgb,mask,ex,type_codes(pilot),[w[1:] for w in development],
                              len(development)-1,ident,stage)
            for name in ('reference.json','exclusions.csv','prior_decisions.csv'):
                copyfile(review/name, stage/name)
            write_report(ident,runs,summary,metrics,fields,reference,rgb,notes,stage)
            publish = output
        publish.mkdir(parents=True,exist_ok=True)
        for file in sorted(stage.iterdir(),key=lambda f:f.name=='report.html'):
            os.replace(file,publish/file.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('crop', nargs="?", type=Path)
    parser.add_argument('output', nargs="?", type=Path)
    parser.add_argument('--review-dir',type=Path,help='directory containing the single-crop visual reference and review decisions')
    parser.add_argument('--prepare-review',action='store_true',help='show automatic candidates and development fields before adjudication')
    args = parse_args(parser)
    run(args.crop or pilot_crop(), args.output, args.prepare_review, args.review_dir)
