"""Review changed C1 or cohort candidates and evaluate locked native masks."""

import hashlib
from html import escape
import json
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import tifffile

from atpase.config import pilot_id, section_crop, study_path
from atpase.analysis import mask_digest, read_level
from atpase.native_geometry import overlay
from atpase.native import Settings, read_masks, read_window, write_json
from experiments.pilot_review import score_reference
from experiments.search_native_fast_myo import COUNTS, ERRORS, active_seconds, ranked, save_qualifiers


# Keep the study's outer-tissue-layer code when native review identifies an exposed fiber.


def candidate_groups(out,good,root=None):
    """Group qualifying settings with identical native accepted and excluded mask tiles."""
    dest=out/'candidate_mask_groups.csv'
    stored=pd.read_csv(dest).set_index('trial').mask_digest.to_dict() if dest.exists() else {}
    prior=study_path('color', root)/'images'/pilot_id()/'section.json'
    windows=json.loads(prior.read_text())['review_windows_xy_size']
    for trial in good.trial:
        if trial not in stored:
            folder=out/'trials'/trial
            info=json.loads((folder/'section.json').read_text())
            info['review_windows_xy_size']=windows
            stored[trial]=mask_digest(folder,info)
    groups=good[['trial']].copy()
    groups['mask_digest']=groups.trial.map(stored)
    matching=groups.groupby('mask_digest').trial
    groups['highest_ranked_setting']=matching.transform('first')
    groups['settings_with_same_masks']=matching.transform('size')
    groups.to_csv(dest,index=False)
    return groups


def candidate_previews(out,good,root=None):
    """Provide directly comparable development fields for every qualifying configuration."""
    if good.empty:return
    baseline=out/'baseline'/'guided'
    metadata = json.loads((baseline/"section.json").read_text())
    crop = section_crop(metadata, root)
    ratio = metadata["reference_downsample_xy"][0]
    reference=json.loads((study_path('pilot', root)/'review'/'reference.json').read_text())
    extent=reference['side']*ratio
    width=360
    views=[]
    basepath=baseline/'fibers.ome.tif'
    with tifffile.TiffFile(crop) as ti,crop.open('rb') as raw_stream,tifffile.TiffFile(basepath) as bt,basepath.open('rb') as bs:
        for name in ('E','F','G'):
            x,y=[ratio*v for v in reference['fields'][name]['origin']]
            raw=read_window(ti.pages[0],raw_stream,x,y,extent,extent)
            previous=read_window(bt.pages[0],bs,x,y,extent,extent)
            views.append((name,x,y,raw,overlay(raw,previous,width=4)))
    for trial in good.trial:
        folder=out/'trials'/trial
        target=folder/'development_fields.jpg'
        if target.is_file():continue
        path=folder/'fibers.ome.tif'
        sheet=Image.new('RGB',(3*width,3*(width+22)),'white')
        draw=ImageDraw.Draw(sheet)
        with tifffile.TiffFile(path) as tif,path.open('rb') as stream:
            for i,(name,x,y,raw,previous) in enumerate(views):
                candidate=read_window(tif.pages[0],stream,x,y,extent,extent)
                for j,(title,im) in enumerate([('Raw stain',raw),('Current native',previous),('Candidate',overlay(raw,candidate,width=4))]):
                    top=i*(width+22)
                    sheet.paste(Image.fromarray(im).resize((width,width),Image.Resampling.LANCZOS),(j*width,top+22))
                    draw.text((j*width+6,top+3),f'Field {name}   {title}',fill='black')
        sheet.save(target,quality=93,subsampling=0)


def development_contours(out,board,*,sampled=False):
    """Measure individual native outlines on the selected development reference."""
    folder=out/('sampled_development' if sampled else 'development_contours')
    reference=folder/'outlines.json'
    if sampled and hashlib.sha256(reference.read_bytes()).hexdigest()!=json.loads((folder/'locked.json').read_text())['sha256']:
        raise ValueError('Sampled development outlines changed')
    ref=json.loads(reference.read_text())['polygons']
    dest=out/('sampled_development_overlap.csv' if sampled else 'development_outline_overlap.csv')
    existing=pd.read_csv(dest) if dest.is_file() else pd.DataFrame()
    done=set(existing.trial) if len(existing) else set()
    rows=[]
    for trial in board.trial:
        if trial in done:continue
        folder=out/'trials'/trial
        info=json.loads((folder/'section.json').read_text())
        table=pd.read_csv(folder/'measurements.csv',usecols=['label','area_um2']).set_index('label')
        counts=(table.area_um2/np.prod(info['pixel_size_xy_um'])).round().astype(int)
        path=folder/'fibers.ome.tif'
        with tifffile.TiffFile(path) as tif,path.open('rb') as stream:
            for r in ref:
                polygon=np.array(r['xy_native'],np.int32)
                x,y,w,h=cv2.boundingRect(polygon)
                labels=read_window(tif.pages[0],stream,x,y,w,h)
                q=np.zeros((h,w),np.uint8)
                cv2.fillPoly(q,[polygon-[x,y]],1)
                ids,n=np.unique(labels[q>0],return_counts=True)
                present=ids>0;ids,n=ids[present],n[present]
                area=q.sum()
                sizes=counts.reindex(ids).to_numpy()
                ious=n/(area+sizes-n)
                best=int(ious.argmax()) if len(ids) else None
                rows.append(dict(trial=trial,field=r['field'],mark=r['mark'],
                    label=int(ids[best]) if best is not None else 0,
                    iou=float(ious[best]) if best is not None else 0.,
                    reference_covered=float(n[best]/area) if best is not None else 0.,
                    fraction_of_mask_outside=float(1-n[best]/sizes[best]) if best is not None else np.nan))
    if rows:
        result=pd.concat([existing,pd.DataFrame(rows)],ignore_index=True) if len(existing) else pd.DataFrame(rows)
        result.to_csv(dest.with_suffix('.tmp'),index=False)
        dest.with_suffix('.tmp').replace(dest)
        return result
    return existing


def score_outlines(mask,polygons,counts=None):
    if counts is None:
        counts=np.zeros(int(mask.max())+1,np.int64)
        for y in range(0,len(mask),256):
            counts+=np.bincount(mask[y:y+256].ravel(),minlength=len(counts))
    rows=[]
    for p in polygons:
        poly=np.array(p['xy_native'],np.int32)
        x,y,w,h=cv2.boundingRect(poly)
        reference=np.zeros((h,w),np.uint8)
        cv2.fillPoly(reference,[poly-[x,y]],1)
        ids,shared=np.unique(mask[y:y+h,x:x+w][reference>0],return_counts=True)
        found=ids!=0
        ids,shared=ids[found],shared[found]
        ious=shared/(reference.sum()+counts[ids]-shared)
        k=int(np.argmax(ious)) if len(ious) else None
        rows.append(dict(field=p['field'],mark=p['mark'],label=int(ids[k]) if k is not None else 0,
                         iou=float(ious[k]) if k is not None else 0))
    return pd.DataFrame(rows)


def changes_table(detail,dest):
    old=detail[detail.run=='Current native'][['field','mark','x','y','detection']]
    new=detail[detail.run=='Frozen finalist'][['field','mark','detection']]
    paired=old.merge(new,on=['field','mark'],suffixes=('_before','_after'),validate='one_to_one')
    changed=paired[paired.detection_before!=paired.detection_after].copy()
    changed['change']=np.select([changed.detection_after=='single',changed.detection_before=='single'],
                                ['recovered single','lost single'],default='other change')
    changed.to_csv(dest/'changed_landmarks.csv',index=False)
    return changed


def panels(rgb,runs,ref,dest,ratio,changes):
    files=[]
    for name,f in ref['fields'].items():
        x,y=np.array(f['origin'])*ratio
        side=ref['side']*ratio
        box=np.s_[y:y+side,x:x+side]
        raw=rgb[box]
        width=min(640,side);height=width
        sheet=Image.new('RGB',(3*width,height+46),'white')
        draw=ImageDraw.Draw(sheet)
        for i,(title,view) in enumerate([('Raw Fast Myo',raw)]+[(s,overlay(raw,m[box],width=3)) for s,(m,_) in runs.items()]):
            sheet.paste(Image.fromarray(view).resize((width,height),Image.Resampling.LANCZOS),(i*width,24))
            draw.text((i*width+5,4),title,fill='black')
        for r in changes[changes.field==name].itertuples():
            cx=(r.x*ratio-x)*width/side
            cy=24+(r.y*ratio-y)*height/side
            color={'recovered single':'#4cf75a','lost single':'#ff3e80','other change':'#ffc83a'}[r.change]
            for i in (1,2):
                at=i*width+cx
                draw.ellipse((at-9,cy-9,at+9,cy+9),outline=color,width=3)
                draw.text((at+9,cy-13),str(r.mark),fill=color,stroke_width=1,stroke_fill='black')
        draw.text((5,height+28),'Green: recovered single     Pink: lost single     Gold: other changed detection     Numbers: reference marks',fill='black')
        filename=f'field_{name}.jpg'
        sheet.save(dest/filename,quality=94)
        files.append(filename)
    return files


def development_examples(rgb,runs,root,dest):
    """Show the individual candidate against the reference contour in the observed problem areas."""
    polygons=json.loads((root/'development_contours'/'outlines.json').read_text())['polygons']
    scores={name:score_outlines(mask,polygons) for name,(mask,_) in runs.items()}
    width=300
    sheet=Image.new('RGB',(3*width,len(polygons)*(width+22)),'white')
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(polygons):
        x,y=r['origin']
        side=640
        box=np.s_[y:y+side,x:x+side]
        raw=rgb[box]
        poly=np.array(r['xy_native'],np.int32)-np.array([x,y],np.int32)
        views=[('Raw stain and reference',raw.copy())]
        for name,(mask,_) in runs.items():
            row=scores[name].iloc[i]
            view=raw.copy()
            if row.iou>=.10:
                view=overlay(view,(mask[box]==row.label).astype(np.uint8),width=4)
            views.append((f'{name}   IoU {row.iou:.2f}',view))
        for j,(title,view) in enumerate(views):
            cv2.polylines(view,[poly],True,(255,183,48),2)
            im=Image.fromarray(view).resize((width,width),Image.Resampling.LANCZOS)
            top=i*(width+22)
            sheet.paste(im,(j*width,top+22))
            draw.text((j*width+4,top+3),f"{r['field']} {r['mark']}   {title}",fill='black')
    sheet.save(dest/'development_examples.jpg',quality=96,subsampling=0)


def field_stability(out,board):
    base=pd.read_csv(out/'trials'/Settings().key()/'detection_by_field.csv').set_index('field')
    folds=[]
    for row in board.itertuples():
        current=pd.read_csv(out/'trials'/row.trial/'detection_by_field.csv').set_index('field')
        for field in base.index:
            a=current.drop(field)[COUNTS].sum()
            b=base.drop(field)[COUNTS].sum()
            qualifies=bool(a.single>b.single and (a[ERRORS]<=b[ERRORS]).all())
            folds.append(dict(trial=row.trial,omitted_field=field,single_delta=int(a.single-b.single),
                              qualifies=qualifies,omitted_field_gain=int(current.loc[field,'single']-base.loc[field,'single'])))
    pd.DataFrame(folds).to_csv(out/'leave_one_field_out.csv',index=False)


def select(root):
    out=study_path("search", root)
    frozen=json.loads((out/'finalist.json').read_text())
    board=ranked(out, root=root)
    active_hours=active_seconds(out,board)/3600
    reserved=out/'reserved'
    locked=json.loads((reserved/'locked.json').read_text())
    for name,digest in locked['sha256'].items():
        if hashlib.sha256((reserved/name).read_bytes()).hexdigest()!=digest:raise ValueError('Reserved reference changed')
    baseline=out/'baseline'/'guided'
    candidate=out/'finalist_reviewed'
    test=out/'validation'
    test.mkdir(exist_ok=True)
    info=json.loads((candidate/'section.json').read_text())
    runs={}
    for name,folder in [('Current native',baseline),('Frozen finalist',candidate)]:
        mask,=read_masks(folder,('fibers',))
        runs[name]=(mask,pd.read_csv(folder/'measurements.csv'))
    ref=json.loads((reserved/'reference.json').read_text())
    outlines=json.loads((reserved/'outlines.json').read_text())
    training=json.loads((study_path("pilot", root)/'review'/'reference.json').read_text())
    dev=test/'development';dev.mkdir(exist_ok=True)
    baseline_info = json.loads((baseline/'section.json').read_text())
    ratio = baseline_info['reference_downsample_xy'][0]
    if training['level'] != baseline_info['reference_level']:
        raise ValueError('Pilot landmarks and baseline review grid differ')
    training_runs={k:(mask[::ratio,::ratio],table) for k,(mask,table) in runs.items()}
    development,train_detail=score_reference(training,training_runs,ratio,dev)
    measured,audit_detail=score_reference(ref,runs,1,test)
    wide_dir=test/'wider';wide_dir.mkdir(exist_ok=True)
    wider=reserved/'wider_reference.json'
    if hashlib.sha256(wider.read_bytes()).hexdigest()!=json.loads((reserved/'wider_locked.json').read_text())['sha256']:
        raise ValueError('Supplementary reference changed')
    wider_counts,_=score_reference(json.loads(wider.read_text()),runs,1,wide_dir)
    boundary=pd.concat([score_outlines(m,outlines).assign(run=name) for name,(m,_) in runs.items()])
    boundary.to_csv(test/'outline_overlap.csv',index=False)
    def paired(t):
        both=t.groupby('run')[COUNTS].sum()
        a,b=both.loc['Frozen finalist'],both.loc['Current native']
        return bool(a.single>b.single and (a[ERRORS]<=b[ERRORS]).all()),both
    train_ok,train_summary=paired(development)
    validation_ok,summary=paired(measured)
    medians=boundary.groupby('run').iou.median()
    better=bool(train_ok and validation_ok and medians['Frozen finalist']>=medians['Current native'])
    chosen=frozen['trial'] if better else Settings().key()
    entry=dict(selected=chosen,source=str((candidate if better else baseline).relative_to(out)),finalist=frozen['trial'],
               active_testing_hours=active_hours,finalist_promoted=better,development=train_summary.to_dict('index'),
               validation=summary.to_dict('index'),wider_validation=wider_counts.groupby('run')[COUNTS].sum().to_dict('index'),
               median_iou=medians.to_dict(),
               evaluated_epoch=time.time(),elapsed_hours=(time.time()-json.loads((out/'start.json').read_text())['started_epoch'])/3600)
    rgb,_,_=read_level(section_crop(info, root),0)
    linked=panels(rgb,runs,ref,test,1,changes_table(audit_detail,test))
    panels(rgb,runs,training,dev,ratio,changes_table(train_detail,dev))
    development_examples(rgb,runs,out,test)
    good=save_qualifiers(out,board,root)
    mask_groups=candidate_groups(out,good,root)
    entry['qualifying_mask_pairs']=int(mask_groups.mask_digest.nunique())
    candidate_previews(out,good,root)
    representatives=good.drop_duplicates('single',keep='first')
    representatives.to_csv(out/'candidate_shortlist.csv',index=False)
    short_links=[]
    for row in representatives.itertuples():
        short_links.append(f'<tr><td><a href="trials/{row.trial}/development_fields.jpg">{escape(row.trial)}</a></td>'
            +''.join(f'<td>{getattr(row,c)}</td>' for c in ('single','missed','split','merged_profiles','extra'))+'</tr>')
    links=[]
    for row in good.itertuples():
        folder='trials/'+row.trial+'/'
        links.append('<tr><td>'+escape(row.trial)+'</td>'+''.join(f'<td>{getattr(row,c)}</td>' for c in ('single','missed','split','merged_profiles','extra'))+
                     '<td>'+ ' · '.join(f'<a href="{folder}{file}">{label}</a>' for file,label in
                                     [('development_fields.jpg','preview'),('fibers.ome.tif','mask'),('exclusions.ome.tif','exclusions'),('measurements.csv','measurements'),
                                      ('detection_by_field.csv','fields'),('result.json','settings')])+'</td></tr>')
    (out/'candidates.html').write_text('<!doctype html><meta charset="utf-8"><title>Qualifying C1 settings</title><h1>Qualifying development settings</h1>'
        '<p>Settings are listed in the order of seed prominence, septum threshold, merge support, minimum solidity, split support and perimeter closing radius. Extended settings append the green tissue threshold offset and hue gradient threshold. A ninth value gives minimum coverage of an earlier outline for a single native match. Settings with eleven values add minimum solidity and median green-channel rim contrast for recovery from a denser native watershed. A twelfth value sets the minimum intersection-over-union after perturbing the tissue support threshold.</p>'
        f'<p>{len(good)} qualifying settings produced {entry["qualifying_mask_pairs"]} distinct pairs of accepted and excluded native masks. <a href="candidate_mask_groups.csv">Settings with identical mask tiles</a>.</p>'
        '<h2>Representative candidates</h2><p>The highest-ranked qualifying setting at each distinct single-fiber count. Select a setting to inspect its development fields. <a href="candidate_shortlist.csv">Download the shortlist</a>.</p>'
        '<table><tr><th>Settings and preview</th><th>Single</th><th>Missed</th><th>Split</th><th>Merged fibers</th><th>Extra</th></tr>'
        +''.join(short_links)+'</table><h2>All qualifying settings</h2>'+
        '<table><tr><th>Settings</th><th>Single</th><th>Missed</th><th>Split</th><th>Merged fibers</th><th>Extra</th><th>Outputs</th></tr>'+
        ''.join(links)+'</table>')
    field_stability(out,board)
    development_contours(out,board)
    sampled_refs=json.loads((out/'sampled_development'/'outlines.json').read_text())['polygons']
    development_contours(out,board,sampled=True)
    sampled_pair=pd.concat([score_outlines(m,sampled_refs).assign(run=name) for name,(m,_) in runs.items()])
    sampled_pair.to_csv(test/'sampled_development_pair.csv',index=False)
    entry['median_development_iou']=sampled_pair.groupby('run').iou.median().to_dict()
    summary=summary.join(medians.rename('median_outline_IoU'))
    content=['<!doctype html><meta charset="utf-8"><title>C1 native segmentation experiments</title>',
             '<style>body{font:16px/1.5 system-ui;max-width:1250px;margin:2em auto}img{width:100%}td,th{padding:.35em}</style>',
             '<h1>C1 native segmentation experiment</h1>',
             f"<p>{active_hours:.2f} hours of active full-resolution testing. {len(board)} configurations completed. {len(good)} improved development counts within the error limits. The cohort uses {escape(chosen)}.</p>",
             '<p>Ties in detection and error counts favor retained baseline singles, followed by fewer and smaller parameter changes.</p>',
             '<h2>Independent fields</h2><p>Assistant-marked native stain on this C1 section. The 24 hand-traced polygons include profiles outside the inner landmark scoring boxes. An unmatched outline receives zero overlap.</p>',
             summary.to_html(),'<h2>Wider scoring boxes in the same 12 fields</h2><p>This supplementary comparison uses more eligible centers and does not enter selection.</p>',wider_counts.groupby('run')[COUNTS].sum().to_html(),'<h2>Development fields</h2>',train_summary.to_html(),
             '<p><a href="ranking.csv">All settings and counts</a> · <a href="candidates.html">Browse qualifying masks</a> · <a href="good_candidates.csv">Qualifying settings and replay commands</a> · <a href="leave_one_field_out.csv">Field sensitivity</a> · <a href="sampled_development_overlap.csv">Sixteen stratified development outlines across trials</a> · <a href="development_outline_overlap.csv">Four development error examples</a> · <a href="validation/outline_overlap.csv">Individual contour overlaps</a> · <a href="validation/development/changed_landmarks.csv">Gains and regressions on development fields</a> · <a href="validation/changed_landmarks.csv">Gains and regressions on reserved fields</a></p>']
    for name in linked:content.append(f'<h3>{name[6:-4]}</h3><img loading="lazy" src="validation/{name}">')
    content.append('<h2>Four inspected development fibers</h2><p>Gold follows the visually traced outline. Teal shows the individual candidate with highest overlap when IoU is at least 0.10. These contours were traced after the initial parameter tests.</p><img src="validation/development_examples.jpg">')
    content.append('<h2>Development field F</h2><img src="validation/development/field_F.jpg">')
    content+=['<h2>Boundary check across development fields</h2><p>Two reference fibers were sampled from each of the eight original fields and traced on raw stain. This descriptive comparison is separate from the independent contour check.</p>',
              sampled_pair.groupby('run').iou.median().rename('Median IoU on 16 sampled development fibers').to_frame().to_html()]
    (out/'report.html').write_text('\n'.join(content))
    write_json(out/'selection.json',entry)
    return entry
