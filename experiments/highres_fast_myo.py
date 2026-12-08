"""Compare native-resolution segmentation with the reviewed C1 Fast Myo pilot."""


import argparse
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import tifffile

from atpase.config import bind_run, parse_args, pilot_crop, pilot_id, settings, study_path
from atpase.segmentation import green_support_limit, segment
from atpase.measurement import REVIEW_REASONS, apply_decisions, measure, recover_reviewed_outlines
from atpase.analysis import image_id, read_level
from atpase.color_review import GEOMETRY
from experiments.pilot_review import score_reference
from atpase.typing import verify_mask


from atpase.native_geometry import check_geometry, guided_candidates, overlay, refine_unclaimed, save_mask


def review_regions(root, rgb, mask, candidates, ratio, folder, ident=None):
    """Locate native candidates touching the earlier visually excluded regions."""
    ident = ident or pilot_id()
    sampled = mask[::ratio,::ratio]
    sizes = np.bincount(sampled.ravel(),minlength=len(candidates)+1)
    previous = np.zeros(sampled.shape,np.uint8)
    records = []
    sources = [('original',study_path("analysis", root)/'images'/ident),
               ('color',study_path("color", root)/'images'/ident)]
    for name,src in sources:
        old = tifffile.imread(src/'exclusions.ome.tif')
        for code in REVIEW_REASONS:
            n,cc,stats,_ = cv2.connectedComponentsWithStats((old == code).astype(np.uint8))
            for idx in range(1,n):
                x,y,w,h,area = stats[idx]
                box = np.s_[y:y+h,x:x+w]
                pixels = cc[box] == idx
                previous[box][pixels] = code
                ids,counts = np.unique(sampled[box][pixels],return_counts=True)
                found = False
                for label,count in zip(ids,counts):
                    if label and max(count/area,count/sizes[label]) >= settings("review")["overlap_fraction"]:
                        records.append((name,code,idx,x,y,label,count/area,count/sizes[label]))
                        found = True
                if not found:
                    records.append((name,code,idx,x,y,0,0.,0.))
    matched = pd.DataFrame(records,columns=['source','previous_code','component','x_level2',
                                            'y_level2','label','fraction_prior','fraction_native'])
    matched.to_csv(folder/'prior_regions.csv',index=False)
    pending = candidates[candidates.label.isin(matched.label)].sort_values('label')
    pending[['label',*GEOMETRY]].to_csv(folder/'to_review.csv',index=False)
    boxes = ndi.find_objects(mask)
    side,header = 180,23
    for start in range(0,len(pending),8):
        group = pending.iloc[start:start+8]
        sheet = Image.new('RGB',(6*side,int(np.ceil(len(group)/2))*(side+header)),'white')
        draw = ImageDraw.Draw(sheet)
        for i,row in enumerate(group.itertuples()):
            ys,xs = boxes[row.label-1]
            margin = max(35,round(.23*max(ys.stop-ys.start,xs.stop-xs.start)))
            x,y = max(0,(xs.start-margin)//ratio),max(0,(ys.start-margin)//ratio)
            right,bottom = (xs.stop+margin)//ratio+1,(ys.stop+margin)//ratio+1
            box = np.s_[y*ratio:bottom*ratio,x*ratio:right*ratio]
            raw = rgb[box]
            prior = cv2.resize(previous[y:bottom,x:right],(raw.shape[1],raw.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
            col,line = i%2*3*side,i//2*(side+header)
            draw.text((col+4,line+3),f'Native {row.label}     Stain / previous exclusion / candidate',
                      fill='black')
            for j,im in enumerate((raw,overlay(raw,prior,(255,196,40),4),
                                   overlay(raw,(mask[box]==row.label).astype(np.uint8),width=4))):
                thumb = Image.fromarray(im)
                thumb.thumbnail((side,side),Image.Resampling.LANCZOS)
                sheet.paste(thumb,(col+j*side+(side-thumb.width)//2,line+header+(side-thumb.height)//2))
        sheet.save(folder/f'prior_{start//8+1:02d}.jpg',quality=96,subsampling=0)
    print(f'{len(pending)} native candidates overlap previously excluded regions',flush=True)


def prepare(crop, info, folder, workers, fine_septa=False):
    rgb, scales, factors = read_level(crop, 0)
    if rgb.shape[:2] != tuple(np.array(info['shape_yx']) * info['downsample_xy'][::-1]):
        raise ValueError('The native image does not align with the C1 review grid')
    ratio = info['downsample_xy'][0]
    np.testing.assert_allclose(np.array(scales)*ratio, info['pixel_size_xy_um'])
    pitch = np.sqrt(np.prod(info['pixel_size_xy_um']))
    # Sample the same physical positions for the green support threshold at both levels.
    green_limit = green_support_limit(rgb, ratio)
    print(f'Building native boundaries and flooding the whole {rgb.shape[:2]} crop', flush=True)
    labels, evidence, dark = segment(rgb, scales, tile_size=settings("segmentation")["native_tile_px"], green_limit=green_limit,
                                     color_boundaries=True, workers=workers, reference_pitch=pitch,
                                     fine_septa=fine_septa)
    print('Measuring native watershed candidates', flush=True)
    mask, excluded, table, _ = measure(labels, evidence, dark, scales, factors, pilot_id(), rgb)
    del labels, evidence, dark
    verify_mask(mask, table, len(table), scales)
    folder.mkdir(parents=True, exist_ok=True)
    save_mask(folder/'candidates.ome.tif',mask,scales)
    save_mask(folder/'exclusions.ome.tif',excluded,scales)
    table.to_csv(folder/'candidates.csv',index=False)
    print(f'Saved {len(table)} native candidates', flush=True)


def prepare_review(root, crop, info, folder):
    rgb,scales,_ = read_level(crop,0)
    fine = folder/'fine'
    mask = tifffile.imread(fine/'candidates.ome.tif')
    ex = tifffile.imread(fine/'exclusions.ome.tif')
    table = pd.read_csv(fine/'candidates.csv')
    src = study_path("color", root)/'images'/pilot_id()
    ratio = info['downsample_xy'][0]
    old = tifffile.imread(src/'fibers.ome.tif')
    baseline = pd.read_csv(src/'measurements.csv')
    verify_mask(old,baseline,len(baseline),info['pixel_size_xy_um'])
    table = refine_unclaimed(rgb,scales,ratio,old,baseline,mask,ex,table)
    original_native = tifffile.imread(folder/'candidates.ome.tif')
    original_table = pd.read_csv(folder/'candidates.csv')
    mask,ex,table = recover_reviewed_outlines(rgb,original_native,original_table,mask,ex,table,
                                               scales,(1,1),source='original native watershed')
    del original_native
    verify_mask(mask,table,len(table),scales)
    folder = folder/'combined'
    folder.mkdir(exist_ok=True)
    save_mask(folder/'candidates.ome.tif',mask,scales)
    save_mask(folder/'exclusions.ome.tif',ex,scales)
    table.to_csv(folder/'candidates.csv',index=False)
    review_regions(root,rgb,mask,table,ratio,folder)


def prepare_guided(root,crop,info,out):
    rgb,scales,_ = read_level(crop,0)
    ratio = info['downsample_xy'][0]
    src = study_path("color", root)/'images'/pilot_id()
    native = tifffile.imread(out/'fibers.ome.tif')
    ex = tifffile.imread(out/'exclusions.ome.tif')
    table = pd.read_csv(out/'measurements.csv')
    old = tifffile.imread(src/'fibers.ome.tif')
    baseline = pd.read_csv(src/'measurements.csv')
    mask,ex,candidates = guided_candidates(rgb,scales,ratio,old,baseline,native,table,ex)
    del native
    check_geometry(mask,ex,candidates,scales)
    folder = out/'review'/'guided'
    folder.mkdir(exist_ok=True)
    save_mask(folder/'candidates.ome.tif',mask,scales)
    save_mask(folder/'exclusions.ome.tif',ex,scales)
    candidates.to_csv(folder/'candidates.csv',index=False)
    review_regions(root,rgb,mask,candidates,ratio,folder)
    dev = [*info['review_windows_xy_size'],
           json.loads((study_path("pilot", root)/'reference.json').read_text())['baseline_unresolved_window']]
    field_panels(rgb,old,mask,ratio,[(f'D{i}',*win) for i,win in enumerate(dev,1)],folder,
                 f"Reviewed level {info['level']}")


def field_panels(rgb, old, mask, ratio, windows, destination, reviewed_name):
    files = []
    for name,x,y,side in windows:
        box = np.s_[y*ratio:(y+side)*ratio,x*ratio:(x+side)*ratio]
        raw = rgb[box]
        coarse = cv2.resize(old[y:y+side,x:x+side].astype(np.int32),(side*ratio,side*ratio),
                            interpolation=cv2.INTER_NEAREST)
        views = (raw, overlay(raw,coarse), overlay(raw,mask[box]))
        width = raw.shape[1]
        sheet = Image.new('RGB',(3*width,width+30),'white')
        draw = ImageDraw.Draw(sheet)
        for i,(title,arr) in enumerate(zip(('Original Fast Myo',reviewed_name,'Native pilot'),views)):
            sheet.paste(Image.fromarray(arr),(i*width,30))
            draw.text((i*width+6,7),f'{name}    {title}',fill='black')
        file = f'field_{name}.jpg'
        sheet.save(destination/file,quality=95,subsampling=0)
        files.append((name,file))
    return files


def mark_field_f(stage,reference,detail,new_name,ratio):
    """Mark the scored interiors at identical positions on the two field F overlays."""
    sheet = Image.open(stage/'field_F.jpg').convert('RGB')
    width = sheet.width//3
    origin = np.array(reference['fields']['F']['origin'])
    draw = ImageDraw.Draw(sheet)
    colors = {'single':'#00e7c4','missed':'#ff507b','partial':'white','split':'#967aff',
              'merge':'#ffcf37','split+merge':'#ffcf37'}
    for column,run in enumerate((f"Reviewed level {reference['level']}",new_name),1):
        subset = detail[(detail.field=='F') & (detail.run==run)]
        for row in subset.itertuples():
            x,y = (np.array([row.x,row.y])-origin)*ratio+[column*width,30]
            color = colors[row.detection]
            if row.detection=='missed':
                draw.line((x-7,y-7,x+7,y+7),fill=color,width=3)
                draw.line((x-7,y+7,x+7,y-7),fill=color,width=3)
            else:
                draw.ellipse((x-7,y-7,x+7,y+7),outline='black',width=4)
                draw.ellipse((x-7,y-7,x+7,y+7),outline=color,width=2)
    sheet.save(stage/'field_F_audit.jpg',quality=96,subsampling=0)


def report(out, stats, files, table, decisions, guided, totals, detail, related, metadata):
    pitch = np.sqrt(np.prod(metadata["pixel_size_xy_um"]))
    coarse_pitch = pitch * metadata["reference_downsample_xy"][0]
    n_fields = totals.field.nunique()
    columns = dict(run='Segmentation',single='Single',missed='Missed',partial='Partial',
                   split='Split',merged_profiles='Fibers in merges',extra='Extra')
    numbers = stats[list(columns)].rename(columns=columns).to_html(index=False,border=0)
    source_links = [('fibers.ome.tif','Native fiber mask'),('exclusions.ome.tif','Exclusion mask'),
                    ('measurements.csv','Native measurements'),('detection_by_field.csv','Field scores'),
                    ('visual_audit.csv','Scores for individual marks'),('adjudications.csv','Visual decisions')]
    links = ' · '.join(f'<a href="{url}">{label}</a>' for url,label in source_links)
    panels = ''.join(f'<h3>{name}</h3><a href="{file}"><img loading="lazy" src="{file}" alt="{name} comparison"></a>' for name,file in files)
    if guided:
        method = f"""The prior-guided follow-up retains concordant native outlines and tests competing
native splits for a bright septum or a persistent color boundary. It retraces conflicting or missing
profiles within a {settings("pilot")["retrace_band_um"]:g} µm band around each prior outline using the native stain.
{table.outline_source.eq('native retrace of prior outline').sum()} accepted outlines used this retracing step.
Additional native detections occupy areas left open by the prior segmentation. Exclusion value 14
indicates pixels of a competing outline discarded by the follow-up. This exploratory follow-up was
chosen after seeing the aggregate first-pass scores and evaluated on the same {n_fields} fields."""
    else:
        method = f"""Fiber seeds use spatially smoothed ridge strength to suppress stain grain.
{table.prior_label.notna().sum()} accepted profiles came from retracing previously accepted outlines
on native pixels and {table.outline_source.eq('original native watershed').sum()} from complementary detections by
the original native watershed. Both recovery steps require an unclaimed area with a supported bright rim."""
    name = 'Prior-guided native segmentation' if guided else 'Native-resolution segmentation'
    selected = 'Prior-guided native' if guided else 'Reviewed native'
    paired = detail.pivot(index=['field','mark'],columns='run',values='detection')
    reviewed_name = f"Reviewed level {metadata['reference_level']}"
    old_single = paired[reviewed_name].eq('single')
    new_single = paired[selected].eq('single')
    counts_f = totals[totals.field=='F'].set_index('run')
    before,after = counts_f.loc[reviewed_name],counts_f.loc[selected]
    (out/'report.html').write_text(f'''<!doctype html><meta charset="utf-8">
<title>C1 native-resolution segmentation</title>
<style>body{{font:16px/1.5 system-ui;color:#172734;max-width:1180px;margin:32px auto;padding:0 18px}}
img{{width:100%}}td,th{{padding:5px 12px;text-align:right;border-bottom:1px solid #ddd}}
td:first-child,th:first-child{{text-align:left}}a{{color:#165b78}}p{{max-width:94ch}}</style>
<h1>C1 {name.lower()}</h1><p>{escape(pilot_id())} · Fast Myo</p>
<p>The final native mask contains {len(table):,} accepted profiles at {pitch:.3f} µm/pixel.
The watershed traces thin pale septa in the native green channel and abrupt blue–red transitions.
{method} All measurements use the final native pixels.</p>
<h2>Detection in {n_fields} fixed fields</h2>{numbers}
<p>The reference contains {int(totals.loc[totals.run==selected, "reference_fibers"].sum())} fibers with premarked interior points. A single detection covers
all points of one fiber and shares its label with no other marked profile. Splits and merges can
coincide. An extra is an object centered in the scoring box that covers no eligible reference mark.
These counts measure detection on the selected fields. Boundary placement can be judged against the stain below.</p>
<p>The two original-watershed automatic rows compare resolution with the same physical parameters,
before any prior-outline recovery or visual review. The reviewed comparison uses the approved
level-{metadata["reference_level"]} pilot ({coarse_pitch:.3f} µm/pixel) and the final native pilot. Settings were chosen in five development
fields before scoring. {len(decisions)} candidates overlapping previously excluded regions received
a visual decision in this pass, including {(decisions.exclusion_code>0).sum()} exclusions. Fiber typing was outside this run.</p>
<p>Of the {old_single.sum()} previous single detections, {(old_single & new_single).sum()} also scored
as single in this run. Another {(~old_single & new_single).sum()} marked fibers became single detections.</p>
<h3>Field F</h3><p>Among {before.reference_fibers} marked fibers, single detections changed from
{before.single} to {after.single}, complete misses from {before.missed} to {after.missed}, and
profiles involved in merges from {before.merged_profiles} to {after.merged_profiles}.
A pink cross marks a miss, a gold ring a merge, a white ring a partial detection, and a turquoise
ring a single detection. The first panel shows the original stain.</p>
<a href="field_F_audit.jpg"><img src="field_F_audit.jpg" alt="Field F with marked segmentation outcomes"></a>
{related}
<p>{links}</p><p><a href="overview.jpg">Whole-section native outlines</a></p>
<h2>Field comparisons</h2><p>Each panel shows the same native stain with the approved or new
accepted outlines in turquoise. Open a panel for the original pixel dimensions. Fields A–H
carry the reference marks. D1–D5 are the development fields.</p>{panels}''')


def finish(root, crop, info, out, *, guided=False):
    folder = out/'review'
    combined = folder/('guided' if guided else 'combined')
    destination = out/'guided' if guided else out
    destination.mkdir(exist_ok=True)
    src = study_path("color", root)/'images'/pilot_id()
    pilot = study_path("pilot", root)
    ref = json.loads((pilot/'review'/'reference.json').read_text())
    if ref['image_id'] != pilot_id() or ref['level'] != info['level']:
        raise ValueError('Reference belongs to a different crop or resolution')
    rgb,scales,_ = read_level(crop,0)
    ratio = info['downsample_xy'][0]
    mask = tifffile.imread(combined/'candidates.ome.tif')
    ex = tifffile.imread(combined/'exclusions.ome.tif')
    table = pd.read_csv(combined/'candidates.csv')
    decisions = pd.read_csv((combined if guided else folder)/'decisions.csv')
    pending = pd.read_csv(combined/'to_review.csv')
    if (decisions.label.duplicated().any() or set(decisions.label) != set(pending.label)
            or not decisions.exclusion_code.isin([0,*REVIEW_REASONS]).all()
            or decisions.decision.isna().any()):
        raise ValueError('Expected a visual decision for each current review candidate')
    pd.testing.assert_frame_equal(decisions.set_index('label')[GEOMETRY].sort_index(),
                                  pending.set_index('label')[GEOMETRY].sort_index(),check_exact=False,
                                  rtol=0,atol=1e-6)
    mask,ex,table = apply_decisions(mask,ex,table,decisions[decisions.exclusion_code>0])
    check_geometry(mask,ex,table,scales)
    coarse,coarse_scales,factors = read_level(crop,info['level'])
    labels,evidence,dark = segment(coarse,coarse_scales,color_boundaries=True)
    coarse_auto,_,automatic,_ = measure(labels,evidence,dark,coarse_scales,factors,pilot_id(),coarse)
    del labels,evidence,dark
    old = tifffile.imread(src/'fibers.ome.tif')
    baseline = pd.read_csv(src/'measurements.csv')
    reviewed_name = f"Reviewed level {info['level']}"
    runs = {reviewed_name:(old,baseline), f"Level {info['level']} original watershed (automatic)":(coarse_auto,automatic)}
    for name,directory in [('Native original watershed (automatic)',folder),
                           ('Native thin septa (automatic)',folder/'fine')]:
        # The crop writer subsampled the pyramid at exactly these pixel indices.
        sampled = tifffile.imread(directory/'candidates.ome.tif')[::ratio,::ratio].copy()
        runs[name] = (sampled,pd.read_csv(directory/'candidates.csv'))
    if guided:
        sampled = tifffile.imread(out/'fibers.ome.tif')[::ratio,::ratio].copy()
        runs['Reviewed native'] = (sampled,pd.read_csv(out/'measurements.csv'))
    runs['Prior-guided native' if guided else 'Reviewed native'] = (mask[::ratio,::ratio],table)
    with TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)
        totals,detail = score_reference(ref,runs,factors,stage)
        saved = pd.read_csv(pilot/'detection_by_field.csv')
        fields = totals[totals.run==reviewed_name].drop(columns='run').reset_index(drop=True)
        pd.testing.assert_frame_equal(fields,saved[saved.run=='Pilot'].drop(columns='run').reset_index(drop=True))
        stats = totals.drop(columns='field').groupby('run',sort=False).sum().reset_index()
        stats.to_csv(stage/'detection_summary.csv',index=False)
        print(stats.to_string(index=False),flush=True)
        audit = [(name,*field['origin'],ref['side']) for name,field in ref['fields'].items()]
        dev = [*info['review_windows_xy_size'],ref['baseline_unresolved_window']]
        windows = audit+[(f'D{i}',*win) for i,win in enumerate(dev,1)]
        files = field_panels(rgb,old,mask,ratio,windows,stage,reviewed_name)
        mark_field_f(stage,ref,detail,'Prior-guided native' if guided else 'Reviewed native',ratio)
        preview = overlay(coarse,mask[::ratio,::ratio],width=2)
        overview = Image.fromarray(preview)
        overview.thumbnail((2200,2200),Image.Resampling.LANCZOS)
        overview.save(stage/'overview.jpg',quality=94)
        table.to_csv(stage/'measurements.csv',index=False)
        decisions.to_csv(stage/'adjudications.csv',index=False)
        save_mask(stage/'fibers.ome.tif',mask,scales)
        save_mask(stage/'exclusions.ome.tif',ex,scales)
        metadata = dict(image_id=pilot_id(),input=str(crop),stain='Fast Myo',level=0,
                        shape_yx=list(mask.shape),pixel_size_xy_um=scales,downsample_xy=[1,1],
                        reference_level=info["level"],reference_downsample_xy=factors,accepted_profiles=len(table))
        metadata['segmentation'] = 'prior-guided native' if guided else 'native'
        (stage/'section.json').write_text(json.dumps(metadata,indent=2)+'\n')
        related = ''
        if guided:
            related = '<p><a href="../report.html">First native pilot</a></p>'
        elif (out/'guided'/'report.html').is_file():
            related = '<p><a href="guided/report.html">Prior-guided native follow-up</a></p>'
        report(stage,stats,files,table,decisions,guided,totals,detail,related,metadata)
        for file in sorted(stage.iterdir(),key=lambda p:p.name=='report.html'):
            os.replace(file,destination/file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs="?", type=Path,help='ASCC3_patients dataset directory')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare',action='store_true',help='compute original watershed at native resolution')
    group.add_argument('--fine-septa',action='store_true',help='compute the thin-septum native watershed')
    group.add_argument('--prepare-review',action='store_true',help='retrace unclaimed profiles and prepare visual review')
    group.add_argument('--prepare-guided',action='store_true',help='resolve conflicting native and reviewed outlines')
    group.add_argument('--guided',action='store_true',help='score and publish the reviewed prior-guided follow-up')
    parser.add_argument('--workers',type=int,help='threads computing tile features')
    args = parse_args(parser)
    if args.workers is None:
        args.workers = settings("runtime")["highres_workers"]
    if args.workers < 1:
        parser.error('workers must be positive')
    root = args.root or study_path('study')
    crop = pilot_crop(root)
    original = study_path("color", root)/'images'/pilot_id()
    info = json.loads((original/'section.json').read_text())
    if image_id(crop) != pilot_id() or info['image_id'] != pilot_id() or info['level'] != settings('segmentation')['level']:
        raise ValueError('Expected the reviewed level-2 C1 pilot')
    out = study_path("highres", root)
    bind_run(out, "highres", root)
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    if args.prepare:
        prepare(crop, info, out/'review', args.workers)
    elif args.fine_septa:
        prepare(crop, info, out/'review'/'fine', args.workers, fine_septa=True)
    elif args.prepare_review:
        prepare_review(root,crop,info,out/'review')
    elif args.prepare_guided:
        prepare_guided(root,crop,info,out)
    else:
        finish(root,crop,info,out,guided=args.guided)


if __name__ == '__main__':
    main()
