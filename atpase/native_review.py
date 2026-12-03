"""Prepare geometry-bound native reviews and publish reviewed cohort masks."""
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import tifffile

from atpase.analysis import read_level
from atpase.color_review import GEOMETRY
from atpase.config import section_crop
from atpase.measurement import REVIEW_REASONS, apply_decisions
from atpase.native import read_masks, read_window, write_json
from atpase.native_geometry import check_geometry, overlay, save_mask


NATIVE_REVIEW_CODES = {*REVIEW_REASONS, 12}


def review_sheets(folder, dest, catalog=None, root=None):
    """Show changed prior exclusions and each new outline from dense native recovery."""
    dest.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((folder/'section.json').read_text())
    matches=pd.read_csv(folder/'prior_matches.csv')
    pending=matches[matches.current_label.notna()].copy()
    pending['label']=pending.current_label.astype(int)
    table=pd.read_csv(folder/'measurements.csv')
    recovered=table[table.outline_source.eq('dense native watershed recovery') & ~table.label.isin(pending.label)].copy()
    if not recovered.empty:
        recovered['prior_source']='dense native watershed recovery'
        recovered['exclusion_code']=0
        recovered['iou']=np.nan
        pending=pd.concat([pending,recovered],ignore_index=True)
    pending=pending.sort_values('label')
    pending['image_id']=metadata['image_id']
    pending=pending[['image_id','label',*GEOMETRY,'iou','exclusion_code','prior_source']]
    if pending.empty:
        pending.assign(geometry_signature=pd.Series(dtype=str)).to_csv(dest/'pending.csv',index=False)
        return
    rgb,_,_=read_level(section_crop(metadata, root),0)
    mask,=read_masks(folder,('fibers',))
    boxes=ndi.find_objects(mask)
    signatures=[]
    for r in pending.itertuples():
        yy,xx=boxes[r.label-1]
        digest=hashlib.sha256(np.array([xx.start,yy.start,xx.stop,yy.stop],dtype='<i8').tobytes())
        digest.update(np.packbits(mask[yy,xx]==r.label).tobytes())
        signatures.append(digest.hexdigest())
    pending['geometry_signature']=signatures
    pending.to_csv(dest/'pending.csv',index=False)
    if catalog is not None:
        reused={}
        for saved in sorted(catalog.glob('*')):
            path=saved/'decisions.csv'
            if not path.is_file():path=saved/'in_progress.csv'
            if not path.is_file():continue
            history=pd.read_csv(path)
            if 'geometry_signature' not in history:continue
            for r in history[history.image_id==metadata['image_id']].itertuples():
                if r.geometry_signature in reused and reused[r.geometry_signature][0]!=r.decision:
                    raise ValueError('Conflicting visual reviews for identical native pixels')
                reused[r.geometry_signature]=(r.decision,r.reason)
        decisions={r.label:reused[r.geometry_signature] for r in pending.itertuples() if r.geometry_signature in reused}
        if decisions:record_decisions(dest,decisions)
    side=145
    for start in range(0,len(pending),9):
        sheet=Image.new('RGB',(6*side,3*(side+20)),'white')
        draw=ImageDraw.Draw(sheet)
        for k,r in enumerate(pending.iloc[start:start+9].itertuples()):
            yy,xx=boxes[r.label-1]
            margin=max(35,round(.23*max(yy.stop-yy.start,xx.stop-xx.start)))
            box=np.s_[max(0,yy.start-margin):yy.stop+margin,max(0,xx.start-margin):xx.stop+margin]
            raw=rgb[box]
            x,y=(k%3)*2*side,(k//3)*(side+20)
            title=(f'{r.label}   newly recovered' if pd.isna(r.iou)
                   else f'{r.label}   prior {r.exclusion_code}   IoU {r.iou:.2f}')
            draw.text((x+3,y+1),title,fill='black')
            for j,view in enumerate((raw,overlay(raw,(mask[box]==r.label).astype('uint8'),width=3))):
                im=Image.fromarray(view)
                im.thumbnail((side,side),Image.Resampling.LANCZOS)
                sheet.paste(im,(x+j*side+(side-im.width)//2,y+20+(side-im.height)//2))
        sheet.save(dest/f'changed_{start//9+1:02d}.jpg',quality=95,subsampling=0)


def record_decisions(review, records):
    """Checkpoint stain-based decisions and publish only a complete geometry-bound table."""
    pending=pd.read_csv(review/'pending.csv')
    if pending.label.duplicated().any():raise ValueError('Duplicate review candidate')
    supplied=pd.DataFrame([dict(label=int(k),decision=int(v[0]),reason=v[1]) for k,v in records.items()],
                          columns=['label','decision','reason'])
    if (not supplied.label.isin(pending.label).all() or supplied.label.duplicated().any()
            or not supplied.decision.isin([0,*NATIVE_REVIEW_CODES]).all()
            or not supplied.reason.map(lambda note:isinstance(note,str) and bool(note.strip())).all()):
        raise ValueError('Each decision needs a current label, valid reason code and visual observation')
    previous=review/'in_progress.csv'
    if previous.is_file():
        saved=pd.read_csv(previous)[['label','decision','reason']]
        supplied=pd.concat([saved[~saved.label.isin(supplied.label)],supplied],ignore_index=True)
    table=pending[['image_id','label',*GEOMETRY,'geometry_signature']].merge(supplied,on='label',validate='one_to_one')
    tmp=review/'save.tmp'
    table.to_csv(tmp,index=False)
    tmp.replace(previous)
    if len(table)==len(pending):
        table.to_csv(tmp,index=False)
        tmp.replace(review/'decisions.csv')
    return len(table),len(pending)


def reviewed(folder, review, dest):
    """Apply decisions only to the same section and current native geometry."""
    dest.mkdir(parents=True,exist_ok=True)
    info=json.loads((folder/'section.json').read_text())
    table=pd.read_csv(folder/'measurements.csv')
    pending=pd.read_csv(review/'pending.csv')
    columns=['image_id','label',*GEOMETRY,'decision','reason']
    decisions=pd.read_csv(review/'decisions.csv') if len(pending) else pd.DataFrame(columns=columns)
    if (set(decisions.label)!=set(pending.label) or decisions.label.duplicated().any()
            or not decisions.image_id.eq(info['image_id']).all() or decisions.reason.isna().any()
            or not decisions.decision.isin([0,*NATIVE_REVIEW_CODES]).all()):
        raise ValueError(f"{info['image_id']}: expected a decision for each changed overlap")
    if len(decisions):
        np.testing.assert_allclose(decisions.set_index('label').loc[pending.label,GEOMETRY],pending[GEOMETRY],rtol=0,atol=1e-6)
    mask,ex=read_masks(folder,('fibers','exclusions'))
    drops=decisions[decisions.decision!=0].rename(columns={'decision':'exclusion_code'})
    mask,ex,table=apply_decisions(mask,ex,table,drops,allowed_codes=NATIVE_REVIEW_CODES)
    check_geometry(mask,ex,table,info['pixel_size_xy_um'])
    for name,array in [('fibers',mask),('exclusions',ex)]:
        save_mask(dest/(name+'.ome.tif'),array,info['pixel_size_xy_um'])
    table.to_csv(dest/'measurements.csv',index=False)
    published=decisions.rename(columns={'decision':'exclusion_code','reason':'decision'})
    published['decision_source']='visual native review'
    published['label_stage']='before final visual review'
    published.to_csv(dest/'adjudications.csv',index=False)
    info['accepted_profiles']=len(table)
    write_json(dest/'section.json',info)


def cohort_fields(crop,mask,prior,windows,ratio,dest):
    """Compare native stain and both sets of outlines at identical physical positions."""
    previous,=read_masks(prior,('fibers',))
    positions=[windows[0]]
    if len(windows)>1:positions.append(windows[min(2,len(windows)-1)])
    width=450
    sheet=Image.new('RGB',(3*width,len(positions)*(width+22)),'white')
    draw=ImageDraw.Draw(sheet)
    with tifffile.TiffFile(crop) as tif,crop.open('rb') as stream:
        for i,(x,y,side) in enumerate(positions):
            extent=side*ratio
            u,v=x*ratio,y*ratio
            raw=read_window(tif.pages[0],stream,u,v,extent,extent)
            old=previous[y:y+side,x:x+side].repeat(ratio,0).repeat(ratio,1)
            native=mask[v:v+extent,u:u+extent]
            for j,(name,view) in enumerate([('Raw Fast Myo',raw),('Previous outlines',overlay(raw,old,width=3)),
                                             ('Native outlines',overlay(raw,native,width=3))]):
                top=i*(width+22)
                sheet.paste(Image.fromarray(view).resize((width,width),Image.Resampling.LANCZOS),(j*width,top+22))
                draw.text((j*width+5,top+4),f'{name}   level-0 position ({u}, {v})',fill='black')
    sheet.save(dest/'native_segmentation_fields.jpg',quality=95,subsampling=0)
