"""Native-resolution retracing and geometry checks shared by the cohort and C1 pilot."""
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile

from atpase.measurement import FIBER_COLUMNS, physical_geometry
from atpase.analysis import boundaries
from atpase.segmentation import ellipse, hue_gradient
from atpase.typing import verify_mask
from atpase.config import pilot_id, settings

def rim_evidence(rgb, pitch):
    """Local bright septa or a sustained change in stain hue within 1 µm of an edge."""
    cfg = settings("pilot")
    green = cv2.GaussianBlur(rgb[:,:,1].astype(np.float32),(0,0),settings("segmentation")["fine_green_sigma_um"]/pitch)
    ridge = green - cv2.GaussianBlur(green,(0,0),cfg["rim_background_um"]/pitch)
    rims = ((ridge>cfg["rim_ridge_threshold"]) | (hue_gradient(rgb,pitch)>cfg["rim_hue_threshold"])).astype(np.uint8)
    return cv2.dilate(rims,ellipse(max(1,round(cfg["rim_width_um"]/pitch))))

def refine_unclaimed(rgb, scales, ratio, old, baseline, mask, excluded, candidates,
                     *, guided=False, min_solidity=None):
    """Use an unclaimed reviewed profile as a seed and retrace its rim on native pixels."""
    cfg = settings("pilot")
    measurement = settings("measurement")
    review = settings("review")
    min_solidity = settings("native")["min_solidity"] if min_solidity is None else min_solidity
    pitch = np.sqrt(np.prod(scales))
    radius = max(1, round(cfg["retrace_band_um"] / pitch))
    band = ellipse(radius)
    core_kernel = ellipse(max(1, round(measurement["interior_um"] / pitch)))
    rim_kernel = ellipse(max(1, round(measurement["bright_rim_um"] / pitch)))
    boxes = ndi.find_objects(old)
    records = []
    for row in baseline.itertuples(index=False):
        ys, xs = boxes[row.label-1]
        # Include background on all sides for both markers and Gaussian smoothing.
        pad = int(np.ceil(cfg["retrace_pad_um"]/(ratio*pitch)))
        y, x = max(0,ys.start-pad), max(0,xs.start-pad)
        stop_y, stop_x = min(old.shape[0],ys.stop+pad), min(old.shape[1],xs.stop+pad)
        box = np.s_[y*ratio:stop_y*ratio,x*ratio:stop_x*ratio]
        coarse = (old[y:stop_y,x:stop_x] == row.label).astype(np.uint8)
        region = cv2.resize(coarse, (coarse.shape[1]*ratio,coarse.shape[0]*ratio),
                            interpolation=cv2.INTER_NEAREST)
        blocked = (mask[box] != 0) | np.isin(excluded[box], [1,12])
        limit = cfg["guided_max_occupied"] if guided else review["recovery_max_occupied"]
        if np.count_nonzero(blocked & (region != 0)) > limit*region.sum():
            continue
        inside = cv2.erode(region,band,borderType=cv2.BORDER_CONSTANT,borderValue=0) > 0
        if guided:
            inside &= ~blocked
        if not inside.any() or np.any(inside & blocked):
            continue
        markers = (cv2.dilate(region,band) == 0).astype(np.int32)
        markers[blocked] = 1
        markers[inside] = 2
        raw_green = rgb[box][:,:,1]
        fine = cv2.GaussianBlur(raw_green.astype(np.float32),(0,0),settings("segmentation")["fine_green_sigma_um"]/pitch)
        energy = fine - cv2.GaussianBlur(fine,(0,0),cfg["retrace_background_um"]/pitch)
        traced = (watershed(energy,markers) == 2).astype(np.uint8)
        traced[blocked] = 0
        if cv2.connectedComponents(traced,connectivity=4)[0] != 2:
            continue
        core = cv2.erode(traced,core_kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        if not core.any():
            continue
        green = cv2.GaussianBlur(raw_green,(0,0),measurement["smoothing_um"]/pitch)
        center = float(np.median(green[core>0]))
        border = traced - cv2.erode(traced,np.ones((3,3),np.uint8),
                                     borderType=cv2.BORDER_CONSTANT,borderValue=0)
        contrast = cv2.dilate(green,rim_kernel)[border>0].astype(float) - center
        if np.median(contrast) < review["recovery_min_contrast"] or np.mean(contrast > measurement["rim_pixel_contrast"]) < review["recovery_rim_fraction"]:
            if not guided or np.mean(rim_evidence(rgb[box],pitch)[border>0]) < cfg["guided_rim_fraction"]:
                continue
        yy,xx = np.nonzero(traced)
        area = len(xx)*np.prod(scales)
        # Use the same tight bounding box as the measurements written by measure().
        # Translating float32 hull coordinates can slightly change the reported width.
        tight = traced[yy.min():yy.max()+1,xx.min():xx.max()+1]
        feret,hull_area,_ = physical_geometry(tight,*scales)
        if area < measurement["min_area_um2"] or area/hull_area < min_solidity:
            continue
        label = len(candidates)+len(records)+1
        mask[box][traced>0] = label
        excluded[box][traced>0] = 0
        records.append([getattr(row, "image_id", pilot_id()),label,x*ratio+xx.mean()+.5,y*ratio+yy.mean()+.5,
                        area,feret,center,False,'native retrace of prior outline',row.label])
    if 'outline_source' not in candidates:
        candidates = candidates.assign(outline_source='native watershed',prior_label=pd.NA)
    restored = pd.DataFrame(records,columns=[*FIBER_COLUMNS,'outline_source','prior_label'])
    if not restored.empty:
        candidates = pd.concat([candidates,restored],ignore_index=True)
    return candidates

def overlay(rgb, labels, color=(0,235,204), width=3):
    view = rgb.copy()
    edge = boundaries(labels)
    if width>1:
        edge = cv2.dilate(edge,np.ones((width,width),np.uint8))
    view[edge>0] = color
    return view

def save_mask(path, array, scales):
    metadata = dict(axes='YX', PhysicalSizeX=scales[0], PhysicalSizeY=scales[1],
                    PhysicalSizeXUnit='µm', PhysicalSizeYUnit='µm')
    tifffile.imwrite(path, array, ome=True, tile=(512,512), compression='zlib',
                     compressionargs={'level': 1}, maxworkers=settings("runtime")["native_write_workers"], metadata=metadata)

def guided_candidates(rgb,scales,ratio,old,baseline,native,table,ex, *,
                      split_support=None, min_solidity=None, prior_coverage=None):
    """Keep concordant detections and use native image evidence to resolve competing outlines."""
    cfg = settings("pilot")
    native_defaults = settings("native")
    split_support = native_defaults["split_support"] if split_support is None else split_support
    prior_coverage = native_defaults["prior_coverage"] if prior_coverage is None else prior_coverage
    sampled = native[::ratio,::ratio]
    stride = len(table)+1
    sizes_old = np.bincount(old.ravel(),minlength=len(baseline)+1)
    sizes_new = np.bincount(sampled.ravel(),minlength=stride)
    keys,counts = np.unique(old.astype(np.int64)*stride+sampled,return_counts=True)
    by_old = [[] for _ in sizes_old]
    by_new = [[] for _ in sizes_new]
    for key,count in zip(keys,counts):
        a,b = divmod(int(key),stride)
        if a and b:
            p,q = count/sizes_old[a],count/sizes_new[b]
            by_old[a].append((b,p,q))
            by_new[b].append((a,p,q))
    selected = {}
    resolved = set()
    pitch = np.sqrt(np.prod(scales))
    kernel = ellipse(max(1,round(settings("measurement")["interior_um"]/pitch)))
    boxes = ndi.find_objects(old)
    for a,items in enumerate(by_old):
        members = [(b,p,q) for b,p,q in items if q>=cfg["candidate_coverage"] and p>=cfg["prior_min_share"]
                   and not any(i!=a and other_p>cfg["competing_prior_share"] and other_q>cfg["competing_native_share"] for i,other_p,other_q in by_new[b])]
        if len(members)==1 and members[0][1]>=prior_coverage:
            selected[members[0][0]] = ('concordant native outline',a)
            resolved.add(a)
        elif len(members)>1 and sum(p for _,p,_ in members)>=cfg["combined_coverage"]:
            ys,xs = boxes[a-1]
            top,left = max(0,ys.start-4),max(0,xs.start-4)
            box = np.s_[top*ratio:(ys.stop+4)*ratio,left*ratio:(xs.stop+4)*ratio]
            coarse = (old[top:ys.stop+4,left:xs.stop+4] == a).astype(np.uint8)
            inside = cv2.erode(coarse.repeat(ratio,0).repeat(ratio,1),kernel)>0
            evidence = rim_evidence(rgb[box],pitch)
            local = native[box]
            credible = True
            for b,_,_ in members:
                outline = (boundaries((local==b).astype(np.uint8))>0) & inside
                if outline.sum()*pitch < cfg["split_min_length_um"] or evidence[outline].mean()<split_support:
                    credible = False
                    break
            if credible:
                selected.update({b:('native split with supported septum',a) for b,_,_ in members})
                resolved.add(a)
    for b in table.label:
        overlaps = by_new[b]
        if sum(q for _,_,q in overlaps)<cfg["additional_native_share"] and all(p<cfg["additional_prior_share"] for _,p,_ in overlaps):
            selected[b] = ('additional native outline',pd.NA)
    chosen = table[table.label.isin(selected)].copy()
    chosen['outline_source'] = [selected[b][0] for b in chosen.label]
    chosen['prior_label'] = [selected[b][1] for b in chosen.label]
    lookup = np.zeros(stride,np.uint32)
    lookup[chosen.label] = np.arange(1,len(chosen)+1)
    mask = lookup[native]
    for y in range(0,len(ex),256):
        box = slice(y,y+256)
        ex[box][(native[box]>0) & (mask[box]==0)] = 14
    chosen['label'] = np.arange(1,len(chosen)+1)
    chosen = chosen[[*FIBER_COLUMNS,'outline_source','prior_label']]
    unresolved = baseline[~baseline.label.isin(resolved)]
    final = refine_unclaimed(rgb,scales,ratio,old,unresolved,mask,ex,chosen,guided=True,
                             min_solidity=min_solidity)
    return mask,ex,final

def check_geometry(mask, excluded, table, scales):
    verify_mask(mask,table,len(table),scales)
    for start in range(0,len(mask),256):
        if np.any((mask[start:start+256]>0) & (excluded[start:start+256]>0)):
            raise ValueError('Accepted and excluded native masks overlap')
    boxes = ndi.find_objects(mask)
    for row in table.itertuples(index=False):
        ys,xs = boxes[row.label-1]
        region = (mask[ys,xs] == row.label).astype(np.uint8)
        yy,xx = np.nonzero(region)
        observed = [xs.start+xx.mean()+.5,ys.start+yy.mean()+.5,physical_geometry(region,*scales)[0]]
        expected = [row.centroid_x_level0_px,row.centroid_y_level0_px,row.min_feret_um]
        if not np.allclose(observed,expected,rtol=0,atol=1e-5):
            raise ValueError(f'Native mask and measurements differ for label {row.label}: '
                             f'{observed} vs {expected}')
