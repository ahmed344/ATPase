"""MyoQuant radial nuclear position on registered, native H&E instance masks."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.draw import line

from atpase.config import parse_args, settings
from atpase.he_position_review import detector, freeze, prepare, root
from atpase.images import read_mask, spec
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei.fields import fingerprint, inventory, read_json


PAIR_COLUMNS = ["fiber_label","nucleus_label","overlap_pixels","nucleus_x_px","nucleus_y_px",
                "center_distance_um","boundary_distance_um","boundary_x_px","boundary_y_px",
                "ratio","position","reason"]
COUNTS = ["internalized","peripheral","unresolved","excluded"]


def radial_position(mask, center, nucleus, pitch, threshold):
    """Local coordinates index pixel centers. Sample the forward ray to the first outside pixel."""
    x,y = center
    u,v = nucleus
    dx,dy = u-x,v-y
    distance = np.hypot(dx*pitch[0], dy*pitch[1])
    missing = (np.nan, np.nan, np.nan, np.nan)
    if not mask[int(y),int(x)]:
        return (distance,*missing,"unresolved","fiber centroid outside mask")
    if distance==0:
        return (0.,np.nan,np.nan,np.nan,0.,"internalized","coincident centroids")
    if not mask[int(np.floor(v+.5)),int(np.floor(u+.5))]:
        return (distance,*missing,"unresolved","clipped nuclear centroid outside fiber")
    h,w = mask.shape
    limits = []
    if dx:
        limits.append(((w if dx>0 else 0)-x)/dx)
    if dy:
        limits.append(((h if dy>0 else 0)-y)/dy)
    t = min(limits)
    # Match MyoQuant's rasterization to the native bounding-box face.
    ex,ey = x+t*dx,y+t*dy
    if dx and limits[0]==t:
        ex = w if dx>0 else 0
    if dy and limits[-1]==t:
        ey = h if dy>0 else 0
    yy,xx = line(int(y),int(x),int(ey),int(ex))
    inside = (yy>=0)&(xx>=0)&(yy<h)&(xx<w)
    inside[inside] = mask[yy[inside],xx[inside]]
    outside = np.flatnonzero(~inside)
    if not len(outside):
        # A tight left or top face can itself be foreground. Continue the
        # same ray to the first outside pixel instead of dropping the row.
        edge_x,edge_y = (w if dx>0 else -1),(h if dy>0 else -1)
        ext_x = (edge_x-x)/dx if dx else np.inf
        ext_y = (edge_y-y)/dy if dy else np.inf
        extension = min(ext_x,ext_y)
        end_x = edge_x if ext_x==extension else int(x+extension*dx)
        end_y = edge_y if ext_y==extension else int(y+extension*dy)
        yy,xx = line(yy[-1],xx[-1],end_y,end_x)
        inside = (yy>=0)&(xx>=0)&(yy<h)&(xx<w)
        inside[inside] = mask[yy[inside],xx[inside]]
        outside = np.flatnonzero(~inside)
    j = outside[0]
    bx,by = xx[j],yy[j]
    radius = np.hypot((bx-x)*pitch[0],(by-y)*pitch[1])
    ratio = distance/radius if radius else np.nan
    if not np.isfinite(ratio) or ratio>1 or inside[j+1:].any():
        return (distance,radius,bx,by,np.nan,"unresolved","ambiguous first boundary")
    if abs(ratio-threshold)<=2*np.finfo(float).eps:
        ratio = threshold
    return (distance,radius,bx,by,ratio,"internalized" if ratio<=threshold else "peripheral","")


def analyze(fibers, nuclei, benchmark, exclusions, pitch, threshold):
    """Emit every nonempty intersection, including shared and vetoed instances."""
    if fibers.shape!=nuclei.shape or len(pitch)!=2 or min(pitch)<=0 or not 0<threshold<1:
        raise ValueError("Invalid registration or position settings")
    boxes = ndimage.find_objects(fibers)
    veto = {kind: frame.groupby("label").reason.agg(lambda x:" | ".join(sorted(set(x)))).to_dict()
            for kind,frame in exclusions.groupby("kind")}
    fiber_veto, nuclear_veto = (veto.get(k,{}) for k in ("fiber","nucleus"))
    pairs, counts = [], []
    for row in benchmark.itertuples():
        label = row.label
        sy,sx = boxes[label-1]
        mask = fibers[sy,sx]==label
        moments = cv2.moments(mask.astype("uint8"),binaryImage=True)
        x,y = moments["m10"]/moments["m00"], moments["m01"]/moments["m00"]
        if (abs(x+sx.start+.5-row.centroid_x_level0_px)>1e-7 or abs(y+sy.start+.5-row.centroid_y_level0_px)>1e-7
                or not np.isclose(moments["m00"]*np.prod(pitch),row.area_um2,rtol=1e-10)):
            raise ValueError(f"Benchmark fiber geometry differs for label {label}")
        local = nuclei[sy,sx]
        yy,xx = np.nonzero(mask & (local!=0))
        ids,idx,areas = np.unique(local[yy,xx],return_inverse=True,return_counts=True)
        xc = np.bincount(idx,weights=xx)/areas
        yc = np.bincount(idx,weights=yy)/areas
        count = dict.fromkeys(COUNTS,0)
        reason = fiber_veto.get(label,"")
        for n,u,v,area in zip(ids,xc,yc,areas):
            rejected = nuclear_veto.get(n,"")
            if reason or rejected:
                status = "excluded"
                if not reason and rejected=="defect overlap":
                    status = "unresolved"
                why = " | ".join(filter(None,("excluded fiber" if reason else "", rejected)))
                result = (np.nan,)*5+(status,why)
            else:
                result = radial_position(mask,(x,y),(u,v),pitch,threshold)
            dist,radius,bx,by,ratio,position,why = result
            pairs.append((label,n,area,u+sx.start+.5,v+sy.start+.5,dist,radius,bx+sx.start+.5,
                          by+sy.start+.5,ratio,position,why))
            count[position]+=1
        status = ("excluded" if reason else "positive" if count["internalized"] else
                  "indeterminate" if count["unresolved"] else "negative")
        counts.append((status,reason,*count.values()))
    fibers_out = benchmark[["label","area_um2","centroid_x_level0_px","centroid_y_level0_px"]].reset_index(drop=True)
    return fibers_out.join(pd.DataFrame(counts,columns=["status","reason",*COUNTS])), pd.DataFrame(pairs,columns=PAIR_COLUMNS)


def summary(fibers, pairs):
    counts = fibers.status.value_counts()
    positive = int(counts.get("positive",0))
    negative = int(counts.get("negative",0))
    positions = pairs.position.value_counts()
    internal = int(positions.get("internalized",0))
    peripheral = int(positions.get("peripheral",0))
    return dict(benchmark=len(fibers), excluded=int(counts.get("excluded",0)),
                indeterminate=int(counts.get("indeterminate",0)), evaluable=positive+negative,
                positive=positive, negative=negative,
                zero_retained_nuclei=int(((fibers.status=="negative")&(fibers.peripheral==0)).sum()),
                classified_overlaps=internal+peripheral,internalized=internal,peripheral=peripheral,
                unresolved_overlaps=int(positions.get("unresolved",0)),excluded_overlaps=int(positions.get("excluded",0)),
                unique_classified_nuclei=pairs.loc[pairs.position.isin(["peripheral","internalized"]),"nucleus_label"].nunique())


def section(data, ident, qc, verify=False):
    from atpase.he_position_examples import make_examples
    s = data[ident]
    target, decision = root()/"sections"/ident, root()/"qc"/ident
    for name,sha in qc["sections"][ident].items():
        verify_hash(decision/name,sha)
    inputs = read_json(decision/"decision.json")
    threshold = settings("he_nuclear_internalization")["threshold"]
    binding = fingerprint([qc["sections"][ident],threshold,settings("he_nuclear_internalization")["seed"],
                           digest(Path(__file__)),digest(Path(__file__).with_name("he_position_examples.py"))])
    def measure():
        nuclear = detector()/"sections"/ident
        verify_hash(s["path"],s["source_hash"])
        verify_hash(s["mask"],s["mask_hash"])
        for name, sha in inputs["nuclear_sha256"].items():
            verify_hash(nuclear/name,sha)
        if spec(nuclear/"nuclei.ome.tif")!=(s["shape"],s["pitch"]):
            raise ValueError("Nuclear mask registration differs")
        nmask = read_mask(nuclear/"nuclei.ome.tif")
        nt = pd.read_csv(nuclear/"nuclei.csv")
        pixels = np.zeros(int(nmask.max())+1,np.int64)
        for i in range(0,len(nmask),128):
            pixels += np.bincount(nmask[i:i+128].ravel(),minlength=len(pixels))
        np.testing.assert_array_equal(np.flatnonzero(pixels[1:])+1, nt.label)
        np.testing.assert_array_equal(pixels[nt.label], nt.pixels)
        fmask = read_mask(s["mask"])
        f,p = analyze(fmask,nmask,s["fibers"],pd.read_csv(decision/"exclusions.csv"),s["pitch"],threshold)
        for frame in (f,p):
            frame.insert(0,"section",ident)
            frame.insert(0,"participant",s["person"])
        return f,p
    if not verify:
        with populate(target) as stage:
            if stage:
                f,p = measure()
                f.to_csv(stage/"fibers.csv",index=False)
                p.to_csv(stage/"overlaps.csv",index=False)
                make_examples(stage,ident,s,f,p,threshold)
                files = {str(path.relative_to(stage)):digest(path) for path in stage.rglob("*") if path.is_file()}
                write_json(stage/"section.json",dict(binding=binding,sha256=files,counts=summary(f,p)))
    meta = read_json(target/"section.json")
    if meta["binding"]!=binding:
        raise ValueError(f"Incompatible position checkpoint for {ident}")
    for name,sha in meta["sha256"].items():
        verify_hash(target/name,sha)
    if verify:
        f,p = measure()
        for key, frame in (("fibers",f),("overlaps",p)):
            saved = pd.read_csv(target/(key+".csv"),float_precision="round_trip",keep_default_na=False,
                                na_values={c:[""] for c in PAIR_COLUMNS[5:10]})
            pd.testing.assert_frame_equal(saved,frame,check_dtype=False,check_exact=False,atol=1e-10,rtol=1e-12)
        if summary(f,p)!=meta["counts"]:
            raise ValueError("Section counts do not reproduce")
    print("Verified" if verify else "Measured",ident,flush=True)
    return meta["counts"]


def main():
    from atpase.he_position_report import audit, publish
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare-review","freeze","prepare-audit","run","verify"))
    args = parse_args(parser)
    data = inventory()
    if args.action=="prepare-review":
        prepare(data)
        return
    qc = freeze(data)
    if args.action=="freeze":
        return
    if args.action=="verify":
        with TemporaryDirectory(dir=root()) as temp:
            replay = Path(temp)/"qc"
            rebuilt = freeze(data,target=replay)
            for ident,files in rebuilt["sections"].items():
                for name in ("exclusions.csv","decision.json","overview.jpg"):
                    verify_hash(replay/ident/name,qc["sections"][ident][name])
                # OME headers contain a new UUID at each write. Compare actual pixels.
                new = read_mask(replay/ident/"defect.ome.tif")
                saved = read_mask(root()/"qc"/ident/"defect.ome.tif")
                if spec(replay/ident/"defect.ome.tif")!=spec(root()/"qc"/ident/"defect.ome.tif"):
                    raise ValueError(f"QC calibration differs for {ident}")
                for y in range(0,len(new),256):
                    np.testing.assert_array_equal(new[y:y+256],saved[y:y+256])
                del new,saved
    counts = {i:section(data,i,qc,args.action=="verify") for i in data}
    if args.action=="prepare-audit":
        audit(data,prepare_only=True)
        return
    publish(data,counts,verify=args.action=="verify")


if __name__=="__main__":
    main()
