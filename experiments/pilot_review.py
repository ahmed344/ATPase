"""Field comparisons and landmark-based visual audit for the single-crop pilot."""


from html import escape

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from atpase.config import settings
from atpase.figures import TYPES, inner_edges, type_codes, type_outlines
from atpase.typing import CENTROIDS, model_description


def field_comparisons(rgb, old, old_ex, baseline, mask, excluded, pilot, windows, dest, factors):
    original_codes = type_codes(baseline)
    updated_codes = type_codes(pilot) if pilot is not None else None
    records = []
    for n,(name,x,y,side) in enumerate(windows,1):
        region = np.s_[y:y+side,x:x+side]
        raw = rgb[region]
        before = type_outlines(raw,old[region],original_codes,old_ex[region])
        if pilot is not None:
            after = type_outlines(raw,mask[region],updated_codes,excluded[region])
        else:
            after = raw.copy()
            after[inner_edges(excluded[region])] = (140,140,140)
            after[inner_edges(mask[region])] = (0,230,200)
        size = 400
        panel = Image.new('RGB',(3*size, size+25),'white')
        draw = ImageDraw.Draw(panel)
        for col,(title,arr) in enumerate(zip(('Original Fast Myo','Current','Pilot'),(raw,before,after))):
            panel.paste(Image.fromarray(arr).resize((size,size),Image.Resampling.BILINEAR),(col*size,25))
            if col == 2 and pilot is None:
                for k in np.unique(mask[region]):
                    if k == 0:
                        continue
                    yy,xx = np.nonzero(mask[region] == k)
                    if len(xx) < 70:
                        continue
                    mid = np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2)
                    draw.text((col*size+xx[mid]*size/side,25+yy[mid]*size/side),str(k),
                              anchor='mm', fill='white',stroke_width=1,stroke_fill='black')
            draw.text((col*size+4,4),title,fill='#232e35')
        file = f'field_{n:02d}.jpg'
        panel.save(dest/file,quality=96,subsampling=0)
        record = dict(field=name, x=x,y=y,side=side,file=file)
        for key,table in [('current',baseline),('pilot',pilot)]:
            if table is None:
                continue
            cx,cy = (table[CENTROIDS].to_numpy()/factors).T
            types = table.loc[(cx>=x)&(cx<x+side)&(cy>=y)&(cy<y+side),'fiber_type']
            for call in TYPES:
                record[f'{key}_{call}'] = int((types==call).sum())
        records.append(record)
    result = pd.DataFrame(records)
    result.to_csv(dest/'field_counts.csv',index=False)
    return result


def score_reference(reference, runs, factors, dest):
    """Match the premarked interiors to all labels at those points, including guard profiles."""
    left,top,right,bottom = reference['scoring_box']
    details, errors, totals = [], [], []
    for name,(mask,table) in runs.items():
        by_id = table.set_index('label')
        centers = table[CENTROIDS].to_numpy()/factors
        for field,spec in reference['fields'].items():
            x,y = spec['origin']
            points = spec['marks']
            owners = {}
            ineligible_ids = set()
            matches = []
            for n,(kind,*marks) in enumerate(points):
                xx,yy = np.array(marks).T
                hits = mask[y+yy,x+xx]
                ids = set(map(int,hits)) - {0}
                matches.append((int(hits[0]),ids,bool((hits == 0).any())))
                if kind in ('type_1','type_2','ambiguous'):
                    for k in ids:
                        owners.setdefault(k,set()).add(n)
                else:
                    ineligible_ids.update(ids)
            inside = ((centers[:,0]>=x+left)&(centers[:,0]<x+right)&
                      (centers[:,1]>=y+top)&(centers[:,1]<y+bottom))
            extra = sorted(set(table.label[inside]).difference(owners))
            for k in extra:
                errors.append(dict(run=name,field=field,issue='extra',label=k))
            merged = set()
            count = dict(reference_fibers=0,single=0,missed=0,partial=0,split=0,merged_profiles=0,
                         extra=len(extra),merged_objects=0)
            for n,((kind,(cx,cy),*_), (center_label,ids,part_missing)) in enumerate(zip(points,matches)):
                if not (left<=cx<right and top<=cy<bottom) or kind not in ('type_1','type_2','ambiguous'):
                    continue
                count['reference_fibers'] += 1
                shared = {k for k in ids if len(owners[k])>1 or k in ineligible_ids}
                merged.update(shared)
                if shared:
                    count['merged_profiles'] += 1
                if len(ids)>1:
                    count['split'] += 1
                if not ids:
                    detection = 'missed'
                elif len(ids)>1 or shared:
                    detection = '+'.join(s for s, yes in [('split',len(ids)>1),('merge',bool(shared))] if yes)
                elif part_missing:
                    detection = 'partial'
                else:
                    detection = 'single'
                if detection in ('missed','partial','single'):
                    count[detection] += 1
                typing = 'fiber_type' in by_id.columns
                call = by_id.at[center_label,'fiber_type'] if typing and detection=='single' else ''
                outcome = (detection if not typing else 'detection_error' if detection!='single' else
                           'ambiguous_reference' if kind=='ambiguous' else
                           'unresolved' if call=='unresolved' else 'correct' if call==kind else 'wrong')
                details.append(dict(run=name,field=field,mark=n+1,x=x+cx,y=y+cy,reference_type=kind,
                                    labels=' '.join(map(str,sorted(ids))),detection=detection,call=call,outcome=outcome))
            count['merged_objects'] = len(merged)
            totals.append(dict(run=name,field=field,**count))
    pd.DataFrame(errors,columns=['run','field','issue','label']).to_csv(dest/'extra_detections.csv',index=False)
    detail = pd.DataFrame(details)
    detail.to_csv(dest/'visual_audit.csv',index=False)
    totals = pd.DataFrame(totals)
    totals.to_csv(dest/'detection_by_field.csv',index=False)
    return totals,detail


def write_report(ident,runs,summary,metrics,fields,reference,rgb,notes,dest):
    totals,detail = metrics
    detection = totals.drop(columns='field').groupby('run',sort=False).sum().reset_index()
    clear = detail[detail.reference_type.isin(TYPES[:2])]
    typing = clear.groupby(['run','reference_type','outcome'],sort=False).size().unstack(fill_value=0)
    audit_types = pd.MultiIndex.from_product([runs,TYPES[:2]], names=['run','reference_type'])
    typing = typing.reindex(index=audit_types,columns=['correct','wrong','unresolved','detection_error'],fill_value=0)
    typing['total'] = typing.sum(axis=1)
    typing.reset_index().to_csv(dest/'audit_type_counts.csv',index=False)
    whole = pd.DataFrame({name:table.fiber_type.value_counts().reindex(TYPES,fill_value=0)
                          for name,(_,table) in runs.items()}).T
    whole['total'] = whole.sum(axis=1)
    whole.index.name = 'Run'
    orig = whole.loc['Current']
    fixed = whole.loc['Color on current masks']
    final = whole.loc['Pilot']
    one = detection.set_index('run')
    n_eval = one.at['Pilot','reference_fibers']
    dark_before = typing.at[('Current','type_2'),'correct']
    dark_after = typing.at[('Pilot','type_2'),'correct']
    n_dark = typing.at[('Pilot','type_2'),'total']
    light_before = typing.at[('Current','type_1'),'correct']
    light_after = typing.at[('Pilot','type_1'),'correct']
    n_light = typing.at[('Pilot','type_1'),'total']

    def table(frame):
        return frame.rename(columns=lambda c:str(c).replace('_',' ')).to_html(index=False,border=0)
    def link(file,label):
        return f'<a href="{file}">{escape(label)}</a>'

    content = [f'<h1>Fast Myo pilot · {escape(ident)}</h1>',
               '<p>One control section. Cyan outlines mark light type 1, orange marks dark type 2, violet marks unresolved and gray marks excluded candidates.</p>',
               '<h2>What changed on this crop</h2>',
               f'<p>On the original {orig.total:,} profiles, color-based typing reduced unresolved calls from {orig.unresolved:,} '
               f'to {fixed.unresolved:,}. With revised detection, {final.unresolved:,} of {final.total:,} profiles remain unresolved.</p>',
               f'<p>In the reserved fields, correctly detected and typed dark fibers rose from {dark_before} to {dark_after} of {n_dark}. '
               f'Light fibers rose from {light_before} to {light_after} of {n_light}. The pilot detected '
               f'{one.at["Pilot","single"]} of {n_eval} marked fibers as single profiles and missed {one.at["Pilot","missed"]} entirely. '
               'Section-wide type counts therefore cover only accepted profiles.</p>',
               '<h2>Section counts</h2>',table(whole.reset_index()),
               '<p>The middle run isolates the effect of typing on exactly the original profiles. The pilot also revises the outlines.</p>',
               f'<h2>Visual audit</h2><p>{len(reference["fields"])} fixed fields were marked on the original stain before inspecting predictions there. '
               'The reference is a visual assessment by the analysis assistant. Clear light and dark fibers are scored separately. '
               'Ambiguous types contribute to detection only. The counts apply to these fields.</p>',
               table(typing.reset_index()),table(detection),
               '<p>A reference fiber counts as single when its center and all interior landmarks map to one unique object. '
               'Partial coverage means some landmarks fall outside all accepted masks. Multiple detected labels at the landmarks indicate a split. '
               'A label shared by fibers indicates a merge. Unmatched detections with centers in the scoring box are extras. '
               'Marks outside the box identify neighboring profiles. Split and merge counts can overlap. '
               'Small boundary and area errors can fall between the interior landmarks.</p>',
               '<h2>Full section and measurements</h2>',
               '<a href="overview_full.jpg"><img style="max-width:780px" src="overview.jpg" alt="Full section pilot type map"></a>',
               '<p>'+link('overview_full.jpg','Full-resolution outlines')+' · '+link('typed_fibers.csv','Pilot fiber measurements and local fits')+
               ' · '+link('fixed_mask_typing.csv','Paired calls on the original masks')+' · '+link('image_type_summary.csv','Type-specific morphology')+'</p>',
               '<p>Each score is the median signed blue minus red in the eroded fiber interior.</p>'
               f'{model_description()} '
               '<p>Area and minimum Feret diameter use the final calibrated masks.</p>',
               '<p>The revised watershed uses persistent color and brightness edges and suppresses shallow interior seeds. '
               f'A previously accepted outline can be retained when its bright rim is traceable and at least {1-settings("review")["recovery_max_occupied"]:.1%} of its '
               'area is free of revised detections. Small boundary overlaps are trimmed and the geometry is remeasured. '
               'The outer-layer exclusion and the listed visual decisions are applied to the pilot masks.</p>',
               table(summary[['fiber_type','n','percent_of_accepted','area_um2_median','min_feret_um_median']].round(2)),
               '<h2>Matched fields</h2><p>All three panels use identical coordinates in the level-2 crop. The first four fields and the baseline high-unresolved field are development examples.</p>']
    field_performance = totals.pivot(index='field', columns='run', values='single')
    field_performance = field_performance[['Current','Pilot']].copy()
    field_performance['marked'] = totals[totals.run=='Pilot'].set_index('field').reference_fibers
    for row in fields.itertuples():
        content.append(f'<h3>{escape(row.field)} · ({row.x}, {row.y})</h3><img src="{row.file}" alt="Original, current, and pilot overlays">'
                       f'<p>Unresolved profiles by center: current {row.current_unresolved}, pilot {row.pilot_unresolved}.</p>')
    content += ['<h2>Reference marks</h2><p>Numbers identify the centers, and dots sample the interiors. '
                'Yellow denotes an ineligible profile or exposed outer layer. Pink denotes an ambiguous type. The rectangle bounds the scored centers.</p>']
    content.append('<p>Single detections in each reserved field</p>'+table(field_performance.reset_index()))
    for name,field in reference['fields'].items():
        x,y = field['origin']
        side = reference['side']
        im = Image.fromarray(rgb[y:y+side,x:x+side]).resize((2*side,2*side))
        d = ImageDraw.Draw(im)
        d.rectangle(tuple(2*v for v in reference['scoring_box']),outline='white')
        for n,(kind,center,*pts) in enumerate(field['marks'],1):
            color={'type_1':'cyan','type_2':'orange','ambiguous':'#e98cf2'}.get(kind,'yellow')
            for px,py in pts:
                d.ellipse((2*px-1,2*py-1,2*px+1,2*py+1),fill=color)
            d.text((2*center[0],2*center[1]),str(n),anchor='mm',fill=color,stroke_width=1,stroke_fill='black')
        filename=f'reference_{name}.jpg'
        im.save(dest/filename,quality=95)
        content.append(f'<figure><img style="width:330px" src="{filename}" alt="Field {name}"><figcaption>Field {name}</figcaption></figure>')
    content += ['<p>'+link('visual_audit.csv','Individual reference marks and matches')+' · '+
                link('detection_by_field.csv','Detection counts by field')+' · '+link('extra_detections.csv','Unmatched detections')+'</p>',
                f'<h2>Prior segmentation decisions</h2><p>Each of the {len(notes)} prior candidates was located by its original geometry. '
                'The panel shows the stain, previous candidate, and revised automatic outlines before re-review.</p>',
                link('prior_review.jpg','Open the candidate comparisons'),table(notes),
                '<p>'+link('prior_review_overlap.csv','Candidate overlap fractions (intersection over union)')+' · '+
                link('exclusions.csv','Pilot visual exclusions and reasons')+' · '+link('reference.json','Source reference marks')+'</p>']
    (dest/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Fast Myo C1 pilot</title>'
         '<style>body{font:16px/1.5 system-ui;color:#162a34;max-width:1200px;margin:2em auto;padding:0 1em}img{max-width:100%;height:auto}'
         'th,td{padding:.35em .6em;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse}figure{display:inline-block;margin:.4em}</style>'
         +'\n'.join(content),encoding='utf-8')
