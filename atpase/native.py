"""Reproducible, section-specific native Fast Myo segmentation and exclusion matching."""

from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass, field, replace
import fcntl
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import tifffile

from atpase.config import pilot_id, settings as config_settings, study_path
from atpase.segmentation import green_support_limit, merge_weak_interfaces, segment
from atpase.measurement import REVIEW_REASONS, apply_decisions, measure, recover_reviewed_outlines
from atpase.analysis import image_id, read_level
from atpase.color_review import GEOMETRY
from atpase.native_geometry import ( check_geometry, guided_candidates, refine_unclaimed,
                              save_mask)


@dataclass(frozen=True)
class Settings:
    seed_prominence: float = field(default_factory=lambda: config_settings("native")["seed_prominence"])
    septum_threshold: float = field(default_factory=lambda: config_settings("native")["septum_threshold"])
    merge_support: float = field(default_factory=lambda: config_settings("native")["merge_support"])
    min_solidity: float = field(default_factory=lambda: config_settings("native")["min_solidity"])
    split_support: float = field(default_factory=lambda: config_settings("native")["split_support"])
    closing_um: float = field(default_factory=lambda: config_settings("native")["closing_um"])
    green_offset: float = field(default_factory=lambda: config_settings("native")["green_offset"])
    hue_threshold: float = field(default_factory=lambda: config_settings("native")["hue_threshold"])
    prior_coverage: float = field(default_factory=lambda: config_settings("native")["prior_coverage"])
    recovery_solidity: float = field(default_factory=lambda: config_settings("native")["recovery_solidity"])
    recovery_contrast: float = field(default_factory=lambda: config_settings("native")["recovery_contrast"])
    recovery_agreement: float = field(default_factory=lambda: config_settings("native")["recovery_agreement"])

    @classmethod
    def from_key(cls, key):
        values = list(map(float, key.split("_")))
        if len(values) not in (6, 8, 9, 11, 12):
            raise ValueError(f"Invalid native trial identifier: {key}")
        # Values omitted from abbreviated archived IDs are part of the on-disk format.
        extensions = [0, 5, .70, 0, 35, 0]
        return cls(*values, *extensions[len(values) - 6:])

    def key(self, fields=None):
        values = asdict(self)
        columns=list(fields) if fields else list(values)[:6]
        if self.green_offset!=0 or self.hue_threshold!=5 or (fields is None and (self.prior_coverage!=.70 or self.recovery_solidity)):
            columns+=['green_offset','hue_threshold']
        if fields is None and (self.prior_coverage!=.70 or self.recovery_solidity):
            columns.append('prior_coverage')
        if fields is None and self.recovery_solidity:
            columns+=['recovery_solidity','recovery_contrast']
            if self.recovery_agreement:columns.append('recovery_agreement')
        return '_'.join(format(values[k], '.6g') for k in columns)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


@contextmanager
def populate(target):
    """Build each shared cache entry once and expose it only after successful completion."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent/(target.name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_dir():
            yield None
        else:
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                stage = Path(temp)/'entry'
                stage.mkdir()
                yield stage
                os.replace(stage, target)


def native_inputs(root, crop):
    ident = image_id(crop)
    src = study_path("color", root)/'images'/ident
    info = json.loads((src/'section.json').read_text())
    rgb, scales, factors = read_level(crop, 0)
    ratio = info['downsample_xy'][0]
    if (info['image_id'] != ident or info['stain'] != 'Fast Myo' or factors != [1,1]
            or info['downsample_xy'] != [ratio,ratio]
            or list(rgb[::ratio,::ratio].shape[:2]) != info['shape_yx']):
        raise ValueError(f'Native geometry mismatch for {ident}')
    np.testing.assert_allclose(np.array(scales)*ratio, info['pixel_size_xy_um'])
    old = tifffile.imread(src/'fibers.ome.tif', maxworkers=config_settings("runtime")["mask_workers"])
    baseline = pd.read_csv(src/'measurements.csv')
    return rgb, scales, ratio, old, baseline


def cached_flood(cache, rgb, scales, ratio, settings, workers, fine=True):
    settings_for_segmentation = config_settings("segmentation")
    key = settings.key(('seed_prominence','septum_threshold','merge_support')) if fine else 'original'
    target = cache/'flood'/key
    with populate(target) as stage:
        if stage:
            raw_key=settings.key(('seed_prominence','septum_threshold')) if fine else 'original'
            raw=cache/'watershed'/raw_key
            with populate(raw) as working:
                if working:
                    green_limit = green_support_limit(rgb, ratio)
                    if fine:green_limit+=settings.green_offset
                    arrays=segment(rgb,scales,tile_size=settings_for_segmentation["native_tile_px"],green_limit=green_limit,color_boundaries=True,
                                   workers=workers,reference_pitch=np.sqrt(np.prod(scales))*ratio,
                                   fine_septa=fine,seed_prominence=settings.seed_prominence if fine else None,
                                   septum_threshold=settings.septum_threshold,merge_basins=False,
                                   hue_threshold=settings.hue_threshold)
                    for name,array in zip(('labels','evidence','dark'),arrays):
                        save_mask(working/(name+'.ome.tif'),array,scales)
                    del array,arrays
            labels,evidence=read_masks(raw,('labels','evidence'))
            pitch=np.sqrt(np.prod(scales))
            merged=merge_weak_interfaces(labels,evidence,rgb,min_contact=settings_for_segmentation["min_contact_px"]*ratio,
                                         merge_support=settings.merge_support if fine else settings_for_segmentation["merge_support"])
            save_mask(stage/'labels.ome.tif',merged,scales)
            for name in ('evidence.ome.tif','dark.ome.tif'):
                os.link(raw/name,stage/name)
    return target


def read_masks(folder, names):
    return [tifffile.imread(folder/(name+'.ome.tif'),maxworkers=config_settings("runtime")["mask_workers"]) for name in names]


def measure_flood(flood, rgb, scales, ident, settings):
    labels, evidence, dark = read_masks(flood, ('labels','evidence','dark'))
    mask, ex, table, _ = measure(labels,evidence,dark,scales,(1,1),ident,rgb,
                                 min_solidity=settings.min_solidity,closing_um=settings.closing_um)
    return mask, ex, table


def reference_regions(root, ident, cache):
    """Keep distinct reviewed native outlines and earlier level-2 exclusion components."""
    target = cache/'review_reference'
    with populate(target) as stage:
        if stage:
            records=[]
            def store(mask, x, y, ratio, code, source):
                number=len(records)
                np.savez_compressed(stage/f'{number}.npz', pixels=mask)
                records.append(dict(number=number,x=x,y=y,ratio=ratio,code=int(code),source=source))
            if ident == pilot_id():
                prior=study_path("highres", root)/'review'
                for kind,decdir in [('combined',prior),('guided',prior/'guided')]:
                    mask,=read_masks(prior/kind,('candidates',))
                    boxes=ndi.find_objects(mask)
                    for r in pd.read_csv(decdir/'decisions.csv').itertuples():
                        if r.exclusion_code:
                            yy,xx=boxes[r.label-1]
                            store(mask[yy,xx]==r.label,xx.start,yy.start,1,r.exclusion_code,kind)
                    del mask
            for source in ('Fast_Myo_analysis_v2','Fast_Myo_color'):
                key = 'analysis' if source == 'Fast_Myo_analysis_v2' else 'color'
                directory = study_path(key, root)/'images'/ident
                ratio=json.loads((directory/'section.json').read_text())['downsample_xy'][0]
                ex,=read_masks(directory,('exclusions',))
                for code in sorted(REVIEW_REASONS):
                    n,labels,stats,_=cv2.connectedComponentsWithStats((ex==code).astype('uint8'),connectivity=8)
                    for label in range(1,n):
                        x,y,w,h,_=map(int,stats[label])
                        store(labels[y:y+h,x:x+w]==label,x,y,ratio,code,source)
                    del labels
                del ex
            write_json(stage/'regions.json',records)
    return target


def match_regions(mask, table, references, sources):
    """Match actual mask overlap on the reference grid. No dependence on trial label numbers."""
    records=json.loads((references/'regions.json').read_text())
    sizes={}
    matches=[]
    for r in records:
        if r['source'] not in sources: continue
        ratio=r['ratio']
        sampled=mask[::ratio,::ratio]
        if ratio not in sizes:
            counts=np.zeros(len(table)+1,np.int64)
            for start in range(0,len(sampled),256):
                counts+=np.bincount(sampled[start:start+256].ravel(),minlength=len(counts))
            sizes[ratio]=counts
        with np.load(references/f"{r['number']}.npz") as array:
            region=array['pixels']
        h,w=region.shape
        y,x=r['y'],r['x']
        ids,counts=np.unique(sampled[y:y+h,x:x+w][region],return_counts=True)
        for label,count in zip(ids,counts):
            if not label: continue
            a,b=region.sum(),sizes[ratio][label]
            if max(count/a,count/b)>=config_settings("review")["overlap_fraction"]:
                matches.append((int(label),r['code'],count/(a+b-count),r['source'],r['number']))
    columns=['label','exclusion_code','iou','prior_source','prior_region']
    found=pd.DataFrame(matches,columns=columns)
    return found.sort_values('iou',ascending=False).drop_duplicates('label').merge(
        table[['label',*GEOMETRY]],on='label').sort_values('label').reset_index(drop=True)


def apply_previous(mask, ex, table, references, sources):
    matches=match_regions(mask,table,references,sources)
    return (*apply_decisions(mask,ex,table,matches[matches.iou>=config_settings("review")["carry_iou"]]),matches)


def read_window(page,stream,x,y,w,h):
    """Read intersecting tiles of a contiguous source RGB or single-channel label TIFF."""
    th,tw=page.tilelength,page.tilewidth
    per_row=(page.imagewidth+tw-1)//tw
    channels=page.samplesperpixel
    result=np.zeros((h,w) if channels==1 else (h,w,channels),page.dtype)
    for ty in range(y//th,(y+h-1)//th+1):
        for tx in range(x//tw,(x+w-1)//tw+1):
            idx=ty*per_row+tx
            stream.seek(page.dataoffsets[idx])
            pixels,_,_=page.decode(stream.read(page.databytecounts[idx]),idx,jpegtables=page.jpegtables)
            y0,x0=max(y,ty*th),max(x,tx*tw)
            y1,x1=min(y+h,(ty+1)*th),min(x+w,(tx+1)*tw)
            tile=pixels[0,y0-ty*th:y1-ty*th,x0-tx*tw:x1-tx*tw]
            result[y0-y:y1-y,x0-x:x1-x]=tile[:,:,0] if channels==1 else tile
    return result


def guided_source(root,crop,cache,settings,workers):
    folder=cache.parent/'trials'/settings.key()
    if image_id(crop)==pilot_id() and (folder/'result.json').is_file():return folder
    folder=cache/'guided'/settings.key()
    with populate(folder) as stage:
        if stage:section_candidate(root,crop,cache,settings,workers,stage)
    return folder


def dense_recovery(rgb,mask,ex,table,scales,settings,dense,confirmation):
    dense_mask,=read_masks(dense,('fibers',))
    donor=pd.read_csv(dense/'measurements.csv')
    with ExitStack() as stack:
        confirm=None
        if confirmation:
            path=confirmation/'fibers.ome.tif'
            tif=stack.enter_context(tifffile.TiffFile(path))
            stream=stack.enter_context(path.open('rb'))
            confirm_table=pd.read_csv(confirmation/'measurements.csv')
            pixel_counts=np.zeros(len(confirm_table)+1,np.int64)
            pixel_counts[confirm_table.label]=np.rint(confirm_table.area_um2/np.prod(scales)).astype(np.int64)
            def confirm(box,region):
                ys,xs=box
                labels=read_window(tif.pages[0],stream,xs.start,ys.start,xs.stop-xs.start,ys.stop-ys.start)
                ids,n=np.unique(labels[region>0],return_counts=True)
                present=ids>0
                iou=n[present]/(cv2.countNonZero(region)+pixel_counts[ids[present]]-n[present])
                return bool((iou>=settings.recovery_agreement).any())
        return recover_reviewed_outlines(rgb,dense_mask,donor,mask,ex,table,scales,(1,1),
            source='dense native watershed recovery',recovery_solidity=settings.recovery_solidity,
            recovery_contrast=settings.recovery_contrast,confirm_outline=confirm)


def section_candidate(root,crop,cache,settings,workers,dest):
    if settings.recovery_solidity:
        # The second pass can add only an unclaimed, individually supported native outline.
        donor = Settings(*config_settings("pilot")["dense_donor"], 0, 35, 0)
        dense_folder = guided_source(root, crop, cache, donor, workers)
        confirmation=None
        if settings.recovery_agreement:
            second = replace(donor, green_offset=config_settings("pilot")["confirmation_green_offset"])
            confirmation = guided_source(root, crop, cache, second, workers)
    rgb,scales,ratio,old,baseline=native_inputs(root,crop)
    ident=image_id(crop)
    references=reference_regions(root,ident,cache)
    original=cache/'original_candidates'
    with populate(original) as stage:
        if stage:
            if ident==pilot_id():
                # The original native watershed is invariant across all experiments.
                stored=study_path("highres", root)/'review'
                for name in ('candidates.ome.tif','candidates.csv'):
                    os.link(stored/name,stage/name)
            else:
                flood=cached_flood(cache,rgb,scales,ratio,Settings(),workers,False)
                mask,ex,table=measure_flood(flood,rgb,scales,ident,Settings())
                save_mask(stage/'candidates.ome.tif',mask,scales)
                table.to_csv(stage/'candidates.csv',index=False)
                del mask,ex,table
    fields=('seed_prominence','septum_threshold','merge_support','min_solidity','closing_um')
    combined=cache/'combined'/settings.key(fields)
    with populate(combined) as stage:
        if stage:
            flood=cached_flood(cache,rgb,scales,ratio,settings,workers)
            mask,ex,table=measure_flood(flood,rgb,scales,ident,settings)
            table=refine_unclaimed(rgb,scales,ratio,old,baseline,mask,ex,table,min_solidity=settings.min_solidity)
            original_mask,=read_masks(original,('candidates',))
            mask,ex,table=recover_reviewed_outlines(rgb,original_mask,pd.read_csv(original/'candidates.csv'),
                                                    mask,ex,table,scales,(1,1),source='original native watershed')
            del original_mask
            sources={'combined'} if ident==pilot_id() else {'Fast_Myo_color','Fast_Myo_analysis_v2'}
            mask,ex,table,matches=apply_previous(mask,ex,table,references,sources)
            matches.to_csv(stage/'prior_matches.csv',index=False)
            save_mask(stage/'fibers.ome.tif',mask,scales)
            save_mask(stage/'exclusions.ome.tif',ex,scales)
            table.to_csv(stage/'measurements.csv',index=False)
            del mask,ex,table
    native,ex=read_masks(combined,('fibers','exclusions'))
    table=pd.read_csv(combined/'measurements.csv')
    mask,ex,table=guided_candidates(rgb,scales,ratio,old,baseline,native,table,ex,
                                    split_support=settings.split_support,min_solidity=settings.min_solidity,
                                    prior_coverage=settings.prior_coverage)
    del native
    if settings.recovery_solidity:
        mask,ex,table=dense_recovery(rgb,mask,ex,table,scales,settings,dense_folder,confirmation)
    sources={'combined','guided','Fast_Myo_color','Fast_Myo_analysis_v2'}
    # Pilot/cohort comparisons transfer only near-identical adjudicated geometry.
    # Genuinely changed overlap is kept for a stain-based review on the finalist.
    mask,ex,table,matches=apply_previous(mask,ex,table,references,sources)
    remap=table.set_index('automatic_label').label
    matches['current_label']=matches.label.map(remap).astype('Int64')
    matches.to_csv(dest/'prior_matches.csv',index=False)
    check_geometry(mask,ex,table,scales)
    save_mask(dest/'fibers.ome.tif',mask,scales)
    save_mask(dest/'exclusions.ome.tif',ex,scales)
    table.to_csv(dest/'measurements.csv',index=False)
    write_json(dest/'section.json',dict(image_id=ident,input=str(crop),stain='Fast Myo',level=0,
               shape_yx=list(mask.shape),pixel_size_xy_um=scales,downsample_xy=[1,1],
               settings=asdict(settings),accepted_profiles=len(table)))
    return mask,table,ratio
