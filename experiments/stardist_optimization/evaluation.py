"""Three-arm, participant-balanced comparison against the same adjudicated marks."""
from collections import defaultdict
from html import escape
from urllib.parse import quote

import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw

from atpase.images import read_mask, spec
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, verify_links, write_json
from experiments.he_nuclei import fields as original
from experiments.he_nuclei.benchmark import event_frame
from experiments.he_nuclei.detectors import measurements
from experiments.he_nuclei.scoring import XY, assign_fibers, score, summary
from .adjudication import ARMS, arm_points, evaluation_cases, reconcile, review_binding, section_tables
from .defects import center_values, native_grid, options, root
from .detection import binding, development_counts, grid, rank, reference, refine
from .fields import bounds, make_case, window


def core_points(frame,core):
    x,y,w,h = core
    return frame[(frame.region!="outside") & frame.x.between(x,x+w,inclusive="left")
                 & frame.y.between(y,y+h,inclusive="left")]


def category(row,kind,old,matched,pitch,tol,related_fp=(),repeat_fp=False):
    if row["call"]=="unresolved":
        return "unresolved"
    if kind=="FN":
        if row["call"]=="absent":
            return "spurious reference"
        moved = np.linalg.norm((np.array([row["read_x"],row["read_y"]])-[row["x"],row["y"]])*pitch)
        xy = np.array([row["read_x"],row["read_y"]])
        nearby = np.linalg.norm((np.asarray(related_fp).reshape(-1,2)-xy)*pitch,axis=1)
        if moved>tol or np.any(nearby<=options()["repeat_center_um"]):
            return "localization error"
        return "confirmed missed nucleus"
    if row["call"]=="absent":
        return "spurious object"
    xy = np.array([row["read_x"],row["read_y"]])
    if np.linalg.norm((xy-[row["x"],row["y"]])*pitch)>tol:
        return "localization error"
    if repeat_fp:
        return "duplicate detection"
    if len(old)==0 or np.min(np.linalg.norm((old-xy)*pitch,axis=1))>options()["repeat_center_um"]:
        return "overlooked reference nucleus"
    if len(matched) and np.min(np.linalg.norm((matched-xy)*pitch,axis=1))<=options()["repeat_center_um"]:
        return "duplicate detection"
    return "localization error"


def extra_sightings(reads, reference_centers, pitch):
    """Keep the closest prediction when multiple rereads identify one shared nucleus."""
    candidates = defaultdict(list)
    centers = np.asarray(reference_centers,dtype=float).reshape(-1,2)
    if not len(centers):
        return set()
    for r in reads:
        observed = np.array([r["read_x"],r["read_y"]])
        distances = np.linalg.norm((centers-observed)*pitch,axis=1)
        i = distances.argmin()
        if distances[i]<=options()["repeat_center_um"]:
            displacement = np.linalg.norm((centers[i]-[r["x"],r["y"]])*pitch)
            candidates[i].append((displacement,r["id"]))
    return {ident for probes in candidates.values() for _,ident in sorted(probes)[1:]}


def results(data, old, fresh, stage=None, load_tables=section_tables):
    raw = root()/"rereads/manifest.json"
    manifest = original.read_json(raw)
    if manifest["binding"]!=review_binding(old,fresh):
        raise ValueError("Reread probes differ from the frozen detector and reference")
    lock = original.read_json(root()/"adjudication/lock.json")
    verify_hash(raw,lock["manifest"])
    path = root()/"adjudication/decisions.json"
    verify_hash(path,lock["decisions"])
    decisions = original.read_json(path)
    items = defaultdict(list)
    for k,item in manifest["items"].items():
        items[item["field"]].append((k,item))
    scores,all_events,all_marks,classified,probe_rows = [],[],[],[],[]
    primary = original.cfg()["match_um"]
    example_fields = {}
    for f in sorted(fresh,key=lambda f:(not f["defect_intersects"],f["id"])):
        example_fields.setdefault(data[f["section"]]["person"],f["id"])
    for group,c,pred in evaluation_cases(data,old,fresh,load_tables):
        initial = c["ref"]
        c["ref"],audits = reconcile(c,items[c["field"]["id"]],decisions)
        fid = c["field"]["id"]
        all_marks.append(c["ref"].assign(field=fid,set=group,section=c["ident"]))
        for r in audits:
            reasons = r["reasons"]
            probe_rows.append(dict(probe=r["id"],set=group,participant=c["person"],section=c["ident"],
                                   field=fid,x=r["x"],y=r["y"],call=r["call"],read_x=r["read_x"],
                                   read_y=r["read_y"],prior=r["prior"],matched_control=["matched"] in reasons,
                                   random_control=["random"] in reasons,disputed=any(len(v)==3 for v in reasons)))
        panel_events = {}
        for arm in ARMS:
            ref,pts = arm_points(c,pred,arm)
            initial_ref,initial_pred = arm_points(dict(c,ref=initial),pred,arm)
            corrections = {(r["x"],r["y"]):r for r in audits if r["prior"] is not None}
            def corrected(positions):
                result = []
                for pos in positions:
                    prior = corrections.get(tuple(pos))
                    if prior is None:
                        result.append(pos)
                    elif prior["call"]=="nucleus":
                        result.append((prior["read_x"],prior["read_y"]))
                return np.asarray(result).reshape(-1,2)
            old_centers = corrected(initial_ref.loc[(initial_ref.status=="D")&(initial_ref.region!="outside"),XY].to_numpy())
            core_ref = core_points(c["ref"],c["core"])
            elig = core_points(pred[arm.split("_")[0]],c["core"])
            excluded = core_ref[center_values(c["defect"],core_ref[XY],c["bounds"][:2])]
            xp = int(center_values(c["defect"],elig[XY],c["bounds"][:2]).sum())
            masked = arm!="current_original"
            for tol in (primary,*original.cfg()["sensitivity_um"]):
                key = dict(set=group,arm=arm,tolerance_um=tol,participant=c["person"],section=c["ident"],field=fid)
                frame = event_frame(score(ref,pts,c["pitch"],tol,c["core"]))
                prior_events = event_frame(score(initial_ref,initial_pred,c["pitch"],tol,c["core"]))
                matched = corrected(prior_events.loc[prior_events.outcome=="TP",XY].to_numpy())
                initial_disputes = {(r.x,r.y,r.outcome) for r in prior_events.itertuples() if r.outcome in ("FP","FN")}
                reread_disputes = {(r["x"],r["y"],v[2]) for r in audits for v in r["reasons"]
                                   if len(v)==3 and v[:2]==[arm,tol]}
                if initial_disputes!=reread_disputes:
                    raise ValueError(f"Incomplete disputed-location reread for {fid} at {tol} µm")
                fp_reads = [r for r in audits if r["call"]=="nucleus" and [arm,tol,"FP"] in r["reasons"]]
                related_fp = [(r["read_x"],r["read_y"]) for r in fp_reads]
                repeats = extra_sightings(fp_reads,ref.loc[ref.status=="D",XY].to_numpy(),c["pitch"])
                all_events.append(frame.drop(columns="person").assign(**key))
                scores.append(dict(**key,**summary(frame),area_mm2=c["readable_mm2"] if masked else c["area_mm2"],
                                   excluded_mm2=c["area_mm2"]-c["readable_mm2"] if masked else 0,
                                   excluded_ref=int(sum(excluded.status=="D")) if masked else 0,
                                   excluded_uncertain=int(sum(excluded.status=="U")) if masked else 0,
                                   excluded_pred=xp if masked else 0))
                for row in audits:
                    for reason in row["reasons"]:
                        if len(reason)!=3 or reason[:2]!=[arm,tol]:
                            continue
                        outcome = category(row,reason[2],old_centers,matched,c["pitch"],tol,related_fp,row["id"] in repeats)
                        classified.append(dict(**key,probe=row["id"],apparent=reason[2],finding=outcome,
                                               x=row["x"],y=row["y"],read_x=row["read_x"],read_y=row["read_y"]))
                if tol==primary:
                    panel_events[arm] = frame
        if stage and group=="fresh" and fid==example_fields[c["person"]]:
            example(stage,c,panel_events,data[c["ident"]]["path"])
    fields = pd.DataFrame(scores)
    counts = ["tp","fp","fn","uncertain","exempt","area_mm2","excluded_mm2","excluded_ref","excluded_uncertain","excluded_pred"]
    def aggregate(by):
        frame = fields.groupby(by)[counts].sum().reset_index()
        for name,n,d in (("precision",frame.tp,frame.tp+frame.fp),("recall",frame.tp,frame.tp+frame.fn),
                         ("f1",2*frame.tp,2*frame.tp+frame.fp+frame.fn),("fp_per_mm2",frame.fp,frame.area_mm2)):
            frame[name] = n/d.replace(0,np.nan)
        return frame
    by = ["set","tolerance_um","arm"]
    people = aggregate(by+["participant"])
    totals = aggregate(by)
    totals = totals.merge(people.groupby(by).f1.mean().rename("mean_participant_f1").reset_index(),on=by)
    return {"field_scores":fields,"participants":people,"summary":totals,"events":pd.concat(all_events),
            "adjudicated_reference":pd.concat(all_marks),"error_audit":pd.DataFrame(classified),
            "blind_rereads":pd.DataFrame(probe_rows)}


def example(stage,c,events,path):
    rgb = window(path,c["bounds"])
    dark = c["defect"]
    rgb[dark] = np.rint(.55*rgb[dark]+.45*np.array([255,176,35])).astype(np.uint8)
    l,t,w,h = c["bounds"]
    views = []
    for arm in ("current_readable","optimized_readable"):
        view = Image.fromarray(rgb)
        draw = ImageDraw.Draw(view)
        for e in events[arm].itertuples():
            if e.outcome not in ("TP","FP","FN"):
                continue
            x,y = (e.prediction_x,e.prediction_y) if e.outcome=="TP" else (e.x,e.y)
            x,y=x-l,y-t
            draw.ellipse((x-5,y-5,x+5,y+5),outline={"TP":"cyan","FP":"lime","FN":"yellow"}[e.outcome],width=2)
        draw.rectangle((c["field"]["gx"],c["field"]["gy"],w-1-c["field"]["gx"],h-1-c["field"]["gy"]),outline="white")
        views.append(view)
    pair = Image.new("RGB",(2*w,h))
    for j,v in enumerate(views):
        pair.paste(v,(j*w,0))
    pair.save(stage/(c["person"]+".jpg"),quality=94)


def whole_section_tables(data, load_tables=section_tables):
    rows,excluded_objects = [],[]
    for ident,s in data.items():
        decision = original.read_json(root()/"defects"/ident/"decision.json")
        defect = read_mask(root()/"defects"/ident/"defect.ome.tif")
        row = dict(section=ident,participant=s["person"],split=s["split"],
                   excluded_mm2=decision["excluded_pixels"]*np.prod(s["pitch"])/1e6)
        for method,table in load_tables(ident).items():
            dark = center_values(defect,table[XY]).astype(bool)
            row[method+"_objects"] = len(table)
            row[method+"_excluded"] = int(dark.sum())
            excluded_objects.append(table.loc[dark,["label","x","y","region"]].assign(
                section=ident,participant=s["person"],detector=method,exclusion_reason="dark defect"))
        rows.append(row)
    return {"section_mask_effects":pd.DataFrame(rows),"defect_exclusions":pd.concat(excluded_objects,ignore_index=True)}


def report(stage,tables):
    totals = tables["summary"]
    people = tables["participants"]
    primary = original.cfg()["match_um"]
    endpoint = totals[(totals["set"]=="fresh")&(totals.tolerance_um==primary)].set_index("arm")
    current,masked,optimized = (endpoint.at[arm,"mean_participant_f1"] for arm in ARMS)
    freeze = original.read_json(root()/"detector/freeze.json")
    selected = freeze["selected"]["params"]
    fresh_manifest = original.read_json(root()/"fresh_fields/manifest.json")["fields"]
    n_intersect = sum(f["defect_intersects"] for f in fresh_manifest)
    audit = tables["error_audit"]
    fp = audit[(audit["set"]=="fresh")&(audit.tolerance_um==primary)&(audit.apparent=="FP")]
    probes = tables["blind_rereads"]
    html = ['<!doctype html><html lang="en"><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1"><title>StarDist on readable H&amp;E tissue</title>',
            "<style>body{font:16px system-ui;max-width:1160px;margin:3rem auto}table{border-collapse:collapse;font-size:14px}td,th{padding:.35rem .7rem;border:1px solid #ccc}img{max-width:100%}</style>",
            "<h1>StarDist nuclear detection on readable H&amp;E tissue</h1>",
            f"<p>At {primary:g} µm on 64 fresh fields, mean participant F1 was <b>{current:.4f}</b> for current StarDist on the original tissue, <b>{masked:.4f}</b> after excluding obscured tissue, and <b>{optimized:.4f}</b> for optimized StarDist on the same readable area. Masking changed F1 by {masked-current:+.4f}. Changing the detector on readable tissue changed F1 by {optimized-masked:+.4f}.</p>",
            "<p>C1, P3 and P10 supplied the development fields. The fresh locations come from C2, C3, P1 and P2, who also contributed to the earlier benchmark. These scores assess new locations within those four participants.</p>",
            f"<p>Each of the eight evaluation sections contributed one fresh field in each combination of four stain-intensity strata and two anchor-fiber size strata. Field selection gave priority to locations intersecting the frozen defects, and {n_intersect} fresh cores intersected a defect. The field table reports the readable scoring area for each location.</p>",
            f"<p>The search evaluated {freeze['grid_count']} grid settings and {freeze['total']-freeze['grid_count']} refinements using the pretrained 2D_versatile_he weights. The frozen detector uses {escape(selected['normalization'])} normalization, {selected['pitch']:g} µm/pixel, probability threshold {selected['probability']:g} and nonmaximum suppression threshold {selected['nms']:g}. Its development mean participant F1 was {freeze['selected']['mean_f1']:.4f}.</p>"]
    if selected==dict(normalization="tile",**reference()["selected"]["params"]):
        html.append("<p>The search retained the original frozen detector settings. Whole-section inference was repeated for all 14 crops.</p>")
    arm_labels = dict(zip(ARMS,["Current · original tissue","Current · readable tissue","Optimized · readable tissue"]))
    metric_labels = {"mean_participant_f1":"Mean participant F1","precision":"Precision","recall":"Recall",
                     "tp":"True positives","fp":"False positives","fn":"Misses","f1":"Pooled F1",
                     "uncertain":"Uncertain references","exempt":"Predictions matched to uncertain references",
                     "fp_per_mm2":"False positives per mm²","area_mm2":"Scored area (mm²)",
                     "excluded_mm2":"Excluded eligible area (mm²)","excluded_ref":"Definite references excluded",
                     "excluded_uncertain":"Uncertain references excluded","excluded_pred":"Predictions excluded"}
    for group,title in (("fresh","Fresh fields"),("original","Original evaluation fields")):
        html.append(f"<h2>{title}</h2><p>Macro F1 gives each participant equal weight. Counts and other summary metrics pool the eligible scoring area. Distances are in µm and areas are in mm².</p>")
        for tol in (primary,*original.cfg()["sensitivity_um"]):
            sub = totals[(totals["set"]==group)&(totals.tolerance_um==tol)].set_index("arm").loc[list(ARMS)]
            comparison = sub[list(metric_labels)].T.rename(index=metric_labels,columns=arm_labels).astype(object)
            for name in ("tp","fp","fn","uncertain","exempt","excluded_ref","excluded_uncertain","excluded_pred"):
                label = metric_labels[name]
                comparison.loc[label] = [f"{v:,.0f}" for v in comparison.loc[label]]
            comparison.columns.name = None
            html.append(f"<h3>{tol} µm matching tolerance</h3>"+comparison.to_html(float_format=lambda x:f"{x:.4f}"))
            ps = people[(people["set"]==group)&(people.tolerance_um==tol)].pivot(index="participant",columns="arm",values="f1")[list(ARMS)]
            ps["mask_change"]=ps.current_readable-ps.current_original
            ps["detector_change"]=ps.optimized_readable-ps.current_readable
            ps = ps.rename(columns={**arm_labels,"mask_change":"Change from masking","detector_change":"Change from detector"})
            ps.columns.name = None
            html.append(ps.to_html(float_format=lambda x:f"{x:.4f}"))
    html.append(f"<h2>Blinded error rereads</h2><p>The reread used {len(probes):,} anonymous native crops, including {probes.disputed.sum():,} disputed locations, {probes.matched_control.sum():,} matched controls and {probes.random_control.sum():,} random tissue controls. A crop can serve more than one role. Each arm uses the same adjudicated reference. An uncertain center can exempt one nearby prediction.</p>")
    for arm in ARMS:
        counts = fp[fp.arm==arm].finding.value_counts()
        n = int(counts.sum())
        errors = sum(int(counts.get(k,0)) for k in ("spurious object","duplicate detection","localization error"))
        if n:
            html.append(f"<p><b>{escape(arm.replace('_',' '))}</b> had {n:,} apparent false positives in the fresh fields at {primary:g} µm. Rereading attributed {errors:,} ({100*errors/n:.1f}%) to spurious objects, duplicates or localization errors, {counts.get('overlooked reference nucleus',0):,} to overlooked reference nuclei, and {counts.get('unresolved',0):,} to unresolved locations.</p>")
    if len(audit):
        findings = audit[audit.tolerance_um==primary].groupby(["set","apparent","finding","arm"]).size().unstack(fill_value=0)
        html.append(findings.rename(columns=arm_labels).to_html())
        representative = fp.loc[fp.arm=="optimized_readable"].sort_values("probe").drop_duplicates("finding")
        if len(representative):
            html.append("<h3>Apparent false positives on fresh readable tissue</h3><p>Each image is the first anonymous optimized-detector reread in its category. The target lies at the center.</p><div style='display:flex;flex-wrap:wrap;gap:1em'>")
            for r in representative.itertuples():
                image = f"../rereads/blind/{r.probe}.png"
                html.append(f'<figure style="margin:0"><a href="{image}"><img src="{image}" alt="{escape(r.finding)}"></a><figcaption>{escape(r.finding)}</figcaption></figure>')
            html.append("</div>")
    html.append("<h2>Scoring and area</h2><p>Defect review used each section’s tissue intensity distribution and a 15 µm local median optical-density screen, followed by blinded inspection of native patches. A nucleus was excluded when its center fell in the frozen mask. The scoring area comprises primary fibers larger than 200 µm² and their 3 µm exterior bands. One-to-one matching includes a guard around each scoring core. Distances use native calibration. Reference annotations and subsequent rereads are AI visual judgments.</p>")
    html.append("<h2>Whole-section exclusions</h2>" + tables["section_mask_effects"].to_html(index=False,float_format=lambda x:f"{x:.5f}"))
    html.append("<h2>Paired native fields</h2><p>Each participant contributes the first anonymous fresh field intersecting a defect, or the first fresh field if none intersect. Current StarDist is on the left and optimized StarDist on the right. Amber shading marks excluded tissue. Cyan marks a match, green an extra detection and yellow a miss. The white frame encloses the scoring core.</p>")
    for p in original.cfg()["evaluation"]:
        html.append(f'<figure><figcaption>{escape(p)}</figcaption><a href="{p}.jpg"><img src="{p}.jpg" alt="Paired nuclear centers for {p}"></a></figure>')
    html.append("<h2>Data and review records</h2>")
    for name in tables:
        html.append(f'<p><a href="{name}.csv">{escape(name)}</a></p>')
    for p in ("detector/freeze.json","detector/scores.json","defects/lock.json","fresh_fields/manifest.json",
              "fresh_reference/lock.json","rereads/manifest.json","adjudication/decisions.json"):
        html.append(f'<p><a href="../{p}">{escape(p)}</a></p>')
    html.append("<h3>Section masks and measurements</h3>")
    for section in sorted((root()/"sections").iterdir()):
        if not section.is_dir():
            continue
        i = quote(section.name)
        html.append(f'<p>{escape(section.name)} · <a href="../defects/{i}/overlay.jpg">Defect overlay</a> · <a href="../defects/{i}/defect.ome.tif">Defect mask</a> · <a href="../sections/{i}/nuclei.ome.tif">Nuclear mask</a> · <a href="../sections/{i}/nuclei.csv">Nuclei</a></p>')
    (stage/"report.html").write_text("\n".join(html))


def publish(data,old,fresh):
    dest = root()/"evaluation"
    with populate(dest) as stage:
        if stage:
            tables = results(data,old,fresh,stage)
            tables.update(whole_section_tables(data))
            for k,frame in tables.items():
                frame.to_csv(stage/(k+".csv"),index=False)
            report(stage,tables)
            write_json(stage/"publication.json",dict(adjudication=digest(root()/"adjudication/lock.json"),
                       sha256={p.name:digest(p) for p in stage.iterdir() if p.is_file()}))
    verify_links(dest/"report.html")


def verify_reread_pixels(data,fields):
    directory = root()/"rereads"
    by_field = defaultdict(list)
    for key,item in original.read_json(directory/"manifest.json")["items"].items():
        by_field[item["field"]].append((key,item))
    for field in fields:
        items = by_field.get(field["id"],[])
        if not items:
            continue
        origins = np.array([v["origin"] for _,v in items])
        sizes = np.array([v["wh"] for _,v in items])
        section = data[field["section"]]
        left,top = np.maximum(0,origins.min(axis=0))
        right,bottom = np.minimum(section["shape"][::-1],(origins+sizes).max(axis=0))
        pixels = window(data[field["section"]]["path"],(left,top,right-left,bottom-top))
        for key,item in items:
            x,y = np.array(item["origin"])-[left,top]
            w,h = item["wh"]
            crop = np.full((h,w,3),127,np.uint8)
            yy,xx = max(0,-y),max(0,-x)
            available = pixels[max(0,y):max(0,y+h),max(0,x):max(0,x+w)]
            crop[yy:yy+available.shape[0],xx:xx+available.shape[1]] = available
            path = directory/"blind"/(key+".png")
            verify_hash(path,item["sha256"])
            with Image.open(path) as blinded:
                np.testing.assert_array_equal(np.asarray(blinded),crop)


def verify(data,old,fresh):
    lock = original.read_json(root()/"defects/lock.json")
    review = root()/"defect_review"
    defect_inputs = original.read_json(review/"manifest.json")["sections"]
    verify_reread_pixels(data,old+fresh)
    for field in fresh:
        image = root()/"fresh_fields/blind"/(field["id"]+".png")
        with Image.open(image) as blinded:
            np.testing.assert_array_equal(np.asarray(blinded),window(data[field["section"]]["path"],bounds(field)))
    frozen = original.read_json(root()/"detector/freeze.json")
    verify_hash(root()/"detector/scores.json",frozen["scores_sha256"])
    scores = original.read_json(root()/"detector/scores.json")
    coarse = grid()
    grid_scores = [s for s in scores if s["phase"]=="grid"]
    expected_refinements = [p for p in refine(min(grid_scores,key=rank)["params"]) if p not in coarse]
    def parameter_ids(params):
        return sorted(original.fingerprint(p) for p in params)
    if (frozen["binding"]!=binding() or frozen["selected"]!=min(scores,key=rank)
            or frozen["software"]!=reference()["software"] or frozen["total"]!=len(scores)
            or parameter_ids(s["params"] for s in grid_scores)!=parameter_ids(coarse)
            or parameter_ids(s["params"] for s in scores if s["phase"]=="refinement")!=parameter_ids(expected_refinements)):
        raise ValueError("Frozen search cannot be reproduced")
    baseline = dict(normalization="tile",**reference()["selected"]["params"])
    identical_settings = frozen["selected"]["params"]==baseline
    reconstructed = {}
    for ident,s in data.items():
        reconstructed[ident] = {}
        dest = root()/"defects"/ident
        for k,sha in lock["sections"][ident].items():
            verify_hash(dest/k,sha)
        if spec(dest/"defect.ome.tif")!=(s["shape"],s["pitch"]):
            raise ValueError("Unregistered defect mask")
        decision = original.read_json(dest/"decision.json")
        defect = read_mask(dest/"defect.ome.tif")
        if decision["source"]!=s["source_hash"] or defect.max()>1 or int(defect.sum())!=decision["excluded_pixels"]:
            raise ValueError("Defect area or source differs")
        aid = decision["anonymous_id"]
        info = defect_inputs[aid]
        grid_file = review/(aid+".npz")
        verify_hash(grid_file,info["grid"])
        if info["section"]!=ident or info["source"]!=s["source_hash"]:
            raise ValueError(f"Anonymous review registration differs for {ident}")
        excluded_ids = [int(i) for i,d in decision["review"]["patches"].items() if d["decision"]=="exclude"]
        with np.load(grid_file) as candidates:
            flags = np.isin(candidates["labels"],excluded_ids).astype(np.uint8)
        expected = native_grid(flags,s["shape"],info["stride"])
        for polygon in decision["review"].get("polygons",[]):
            cv2.fillPoly(expected,[np.array(polygon["xy"],dtype=np.int32)],1)
        if not np.array_equal(expected,defect):
            raise ValueError(f"Registered defect pixels differ for {ident}")
        del expected
        widths = s["fibers"].set_index("label").min_feret_um.to_dict()
        fibers = read_mask(s["mask"])
        baseline_mask = None
        for method,path in (("current",original.root()/"sections/stardist"/ident),("optimized",root()/"sections"/ident)):
            meta = original.read_json(path/"section.json")
            for name in ("nuclei.ome.tif","nuclei.csv"):
                verify_hash(path/name,meta["sha256"][name])
            if spec(path/"nuclei.ome.tif")!=(s["shape"],s["pitch"]) or meta["source"]!=s["source_hash"]:
                raise ValueError("Unregistered nuclear mask")
            raster = read_mask(path/"nuclei.ome.tif")
            if identical_settings:
                if method=="current":
                    baseline_mask = raster
                elif not all(np.array_equal(baseline_mask[y:y+512],raster[y:y+512]) for y in range(0,len(raster),512)):
                    raise ValueError(f"Independently regenerated reference settings differ at native pixels in {ident}")
            measured = measurements(raster)
            del raster
            saved = pd.read_csv(path/"nuclei.csv",float_precision="round_trip")
            np.testing.assert_array_equal(measured[["label","pixels"]],saved[["label","pixels"]])
            np.testing.assert_allclose(measured[XY],saved[["x_level0_px","y_level0_px"]],atol=1e-10,rtol=0)
            assigned = assign_fibers(measured[XY],fibers,widths,s["pitch"],original.cfg()["exterior_um"])
            np.testing.assert_array_equal(assigned.region,saved.region)
            np.testing.assert_allclose(assigned.fiber_label.to_numpy(dtype=float,na_value=np.nan),saved.fiber_label,equal_nan=True)
            np.testing.assert_allclose(assigned.min_feret_um,saved.min_feret_um,equal_nan=True)
            np.testing.assert_allclose(measured.pixels*np.prod(s["pitch"]),saved.area_um2,rtol=1e-12)
            reconstructed[ident][method] = measured.join(assigned)
            if method=="optimized":
                excluded = center_values(defect,measured[XY]).astype(bool)
                np.testing.assert_array_equal(excluded,saved.defect_excluded)
                reasons = np.select([excluded,assigned.region=="outside"],["dark defect","outside eligible fibers"],default="")
                np.testing.assert_array_equal(reasons,saved.exclusion_reason.fillna(""))
                if meta["objects"]!=len(measured) or meta["excluded_by_defect"]!=int(excluded.sum()):
                    raise ValueError(f"Published counts differ for {ident}")
        del fibers,defect,baseline_mask
    counts = defaultdict(lambda:np.zeros(3,dtype=int))
    for field in old:
        ident = field["section"]
        if data[ident]["split"]!="development":
            continue
        case = make_case(field,data[ident],original.root()/"reference")
        x,y,w,h = case["bounds"]
        for method,full in reconstructed[ident].items():
            local = full[full.x.between(x,x+w,inclusive="left") & full.y.between(y,y+h,inclusive="left")]
            counts[method,case["person"]] += development_counts(case,local[XY])
    archived = next(r["people"] for r in grid_scores if r["params"]==baseline)
    for (method,person),values in counts.items():
        expected = archived if method=="current" else frozen["selected"]["people"]
        np.testing.assert_array_equal(values,[expected[person][k] for k in ("tp","fp","fn")])
    dest = root()/"evaluation"
    pub = original.read_json(dest/"publication.json")
    verify_hash(root()/"adjudication/lock.json",pub["adjudication"])
    for k,sha in pub["sha256"].items():
        verify_hash(dest/k,sha)
    replay = results(data,old,fresh,load_tables=reconstructed.__getitem__)
    replay.update(whole_section_tables(data,reconstructed.__getitem__))
    for k,frame in replay.items():
        # CSV round-trip normalizes nullable integer columns and missing values.
        from io import StringIO
        rebuilt = pd.read_csv(StringIO(frame.to_csv(index=False)))
        pd.testing.assert_frame_equal(rebuilt,pd.read_csv(dest/(k+".csv")),check_exact=False,atol=1e-12,rtol=1e-12)
    verify_links(dest/"report.html")
    write_json(root()/"verification.json",dict(sections=len(data),original_fields=len(old),fresh_fields=len(fresh),
               identical_reference_rasters=len(data) if identical_settings else None,
               detector=digest(root()/"detector/freeze.json"),publication=digest(dest/"publication.json")))

