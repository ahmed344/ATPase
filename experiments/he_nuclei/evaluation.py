"""Score exported whole-section centroids and publish the paired visual benchmark."""
from html import escape
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from atpase.config import study_path
from atpase.storage import digest, populate, verify_links, write_json
from .benchmark import cases, event_frame, field_events
from .detectors import METHODS
from .fields import cfg, fingerprint, read_json, root
from .inference import product_dir
from .scoring import summary

NAMES = {"watershed":"QuPath watershed","stardist":"StarDist"}


def decide(stats):
    people = cfg()["evaluation"]
    f1 = {m:np.array([stats[m][p]["f1"] for p in people], dtype=float) for m in METHODS}
    delta = f1["watershed"] - f1["stardist"]
    lead = "watershed" if delta.mean() >= 0 else "stardist"
    wins = int(sum(delta > 0) if lead == "watershed" else sum(delta < 0))
    return dict(mean_f1={m:float(v.mean()) for m,v in f1.items()},leading_method=lead,
                difference=float(abs(delta.mean())),wins=wins,
                conclusion=lead if abs(delta.mean()) >= cfg()["winner_delta"] and wins>=cfg()["winner_people"]
                else "inconclusive")


def classify_width(values):
    bins = cfg()["feret_um"]
    names = [f"<{bins[0]}",*(f"{a}–<{b}" for a,b in zip(bins,bins[1:])),f"≥{bins[-1]}"]
    return pd.cut(values,[-np.inf,*bins,np.inf],labels=names,right=False).astype("string").fillna("ambiguous")


def panel(case, events, out):
    f = case["field"]
    l,t,_,_ = case["bounds"]
    with Image.open(root()/"fields/blind"/(f["id"]+".png")) as source:
        w,h = source.size
        canvas = Image.new("RGB",(2*w,h+32),"white")
        for i,m in enumerate(METHODS):
            view = source.copy()
            pen = ImageDraw.Draw(view)
            pen.rectangle((f["gx"],f["gy"],f["gx"]+f["w"]-1,f["gy"]+f["h"]-1),outline="white")
            for r in events[m].itertuples():
                x,y = r.x-l,r.y-t
                if r.crowded:
                    pen.ellipse((x-10,y-10,x+10,y+10),outline="gold",width=2)
                if r.outcome=="TP":
                    px,py = r.prediction_x-l,r.prediction_y-t
                    pen.line((x,y,px,py),fill="white",width=2)
                    pen.ellipse((px-4,py-4,px+4,py+4),outline="cyan",width=2)
                elif r.outcome=="FN":
                    pen.ellipse((x-6,y-6,x+6,y+6),outline="yellow",width=3)
                elif r.outcome=="FP":
                    pen.line((x-5,y-5,x+5,y+5),fill="lime",width=3)
                    pen.line((x-5,y+5,x+5,y-5),fill="lime",width=3)
                elif r.outcome=="uncertain":
                    pen.rectangle((x-4,y-4,x+4,y+4),outline="white",width=1)
            canvas.paste(view,(i*w,32))
            ImageDraw.Draw(canvas).text((i*w+8,8),NAMES[m],fill="black")
        canvas.save(out,quality=92)


def evaluate(data, fields, records):
    result = root()/"evaluation"
    bindings = {}
    for m in METHODS:
        for v in ("baseline","tuned"):
            for ident in data:
                dest = product_dir(m,v,ident)
                meta = read_json(dest/"section.json")
                if digest(dest/"nuclei.csv") != meta["sha256"]["nuclei.csv"]:
                    raise ValueError(f"Detection table differs: {dest}")
                bindings[f"{m}/{v}/{ident}"] = digest(dest/"section.json")
    signature = fingerprint([bindings,{m:records[m]["signature"] for m in METHODS},
                             digest(Path(__file__)),digest(root()/"reference/lock.json")])
    with populate(result) as stage:
        if stage:
            build(stage,data,fields,bindings,signature,records)
    if read_json(result/"results.json")["signature"] != signature:
        raise ValueError("Incompatible evaluation; use a separate output directory")
    publish_html(data,fields,records)


def build(stage,data,fields,bindings,signature,records):
    scores, axes, events, decisions = [], [], [], {}
    tolerances = [cfg()["match_um"],*cfg()["sensitivity_um"]]
    (stage/"panels").mkdir()
    for ident,section in data.items():
        local = cases({ident:section}, [f for f in fields if f["section"]==ident])
        panels = {c["field"]["id"]:{} for c in local}
        for c in local:
            for r in c["ref"].itertuples():
                if isinstance(r.axis_xy,list) and len(r.axis_xy)==2:
                    length = np.linalg.norm(np.diff(r.axis_xy,axis=0)*c["pitch"])
                    axes.append(dict(field=c["field"]["id"],section=ident,person=c["person"],
                                     x=r.x,y=r.y,short_axis_um=length,region=r.region,min_feret_um=r.min_feret_um))
        for m in METHODS:
            for v in ("baseline","tuned"):
                table = pd.read_csv(product_dir(m,v,ident)/"nuclei.csv",float_precision="round_trip").rename(
                    columns={"x_level0_px":"x","y_level0_px":"y"})
                for c in local:
                    x,y,w,h = c["bounds"]
                    sub = table[table.x.between(x,x+w,inclusive="left") & table.y.between(y,y+h,inclusive="left")]
                    for tol in tolerances:
                        frame = event_frame(field_events(c,sub,tol))
                        if v=="tuned" and tol==cfg()["match_um"]:
                            panels[c["field"]["id"]][m] = frame
                        events.append(frame.assign(method=m,variant=v,tolerance_um=tol,split=section["split"]))
        for c in local:
            fid=c["field"]["id"]
            panel(c,panels[fid],stage/"panels"/(fid+".jpg"))
    all_events = pd.concat(events,ignore_index=True)
    all_events["fiber_label"] = all_events.fiber_label.astype("Int64")
    all_events.to_csv(stage/"events.csv.gz",index=False)
    all_events["width"] = classify_width(all_events.min_feret_um)
    for (m,v,tol),group in all_events.groupby(["method","variant","tolerance_um"]):
        def row(kind,key,subset,split):
            ratio = (subset.error_um/subset.min_feret_um).dropna()
            scores.append(dict(method=m,variant=v,tolerance_um=tol,split=split,level=kind,
                               name=key,median_error_pct_width=100*ratio.median() if len(ratio) else None,
                               **summary(subset)))
        for person in cfg()["development"]+cfg()["evaluation"]:
            split = "evaluation" if person in cfg()["evaluation"] else "development"
            row("person",person,group[group.person==person],split)
        for ident,section in data.items():
            row("section",ident,group[group.section==ident],section["split"])
        held = group[group.split=="evaluation"]
        for region in ("inside","exterior"):
            row("region",region,held[held.region==region],"evaluation")
        for band in classify_width(pd.Series([0,*cfg()["feret_um"],np.nan])).values:
            row("width",band,held[held.width==band],"evaluation")
        for person in cfg()["evaluation"]:
            for region in ("inside","exterior"):
                row("person-region",person+" "+region,held[(held.person==person)&(held.region==region)],"evaluation")
    scores = pd.DataFrame(scores)
    scores.to_csv(stage/"scores.csv",index=False)
    for v in ("baseline","tuned"):
        for tol in tolerances:
            subset = scores[(scores.level=="person")&(scores.variant==v)&(scores.tolerance_um==tol)]
            decisions[f"{v}_{tol}"] = decide({m:subset[subset.method==m].set_index("name").to_dict("index")
                                               for m in METHODS})
    axes = pd.DataFrame(axes)
    if axes.empty:
        raise ValueError("Missing blinded nuclear short-axis measurements")
    axes["width_band_um"] = classify_width(axes.min_feret_um)
    axes["axis_pct_width"] = 100*axes.short_axis_um/axes.min_feret_um
    axes.to_csv(stage/"short_axes.csv",index=False)
    trials = []
    for method, record in records.items():
        for key in record["scores"]:
            trial = read_json(root()/"search"/method/record["signature"]/"trials"/key/"score.json")
            for person, stats in trial["people"].items():
                trials.append(dict(method=method, configuration=key, person=person,
                                   **{k:v for k,v in trial.items() if k not in ("people","params")},
                                   **trial["params"], **stats))
    pd.DataFrame(trials).to_csv(stage/"development_search.csv",index=False)
    held = all_events[(all_events.split=="evaluation")&(all_events.variant=="tuned")
                      &(all_events.tolerance_um==cfg()["match_um"])]
    examples = {}
    for title, subset in (("Missed nuclei",held[held.outcome=="FN"]),
                          ("False positives",held[held.outcome=="FP"]),
                          ("Crowded nuclei",held[held.crowded & held.outcome.isin(["TP","FN"])])):
        frequencies = subset.groupby("field").size().drop(index=examples.values(),errors="ignore")
        if len(frequencies):
            examples[title] = frequencies.idxmax()
    write_json(stage/"results.json",dict(signature=signature,sections=bindings,decisions=decisions,
                                          example_fields=examples))


def publish_html(data,fields,records):
    base = root()
    ev = base/"evaluation"
    scores = pd.read_csv(ev/"scores.csv")
    axes = pd.read_csv(ev/"short_axes.csv")
    results = read_json(ev/"results.json")
    primary = results["decisions"][f"tuned_{cfg()['match_um']}"]
    def url(p):
        return escape(quote(os.path.relpath(p,base),safe="/"),quote=True)
    def link(p,title):
        return f'<a href="{url(p)}">{escape(title)}</a>'
    def table(frame):
        display = frame.replace({"method":NAMES,"lead":NAMES}).rename(columns=NAMES)
        return display.to_html(index=False,na_rep="—",float_format=lambda v:f"{v:.3f}",border=0)
    html = ['<!doctype html><meta charset="utf-8"><title>H&amp;E nuclear profile detection</title>',
            '<style>body{font:16px system-ui;margin:2rem;color:#203037}h1,h2,h3{line-height:1.2}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1em}.gallery img,.pair img{width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1em}table{border-collapse:collapse;font-size:.88rem}td,th{padding:.35rem;border-bottom:1px solid #ccc}th{text-align:left}section{margin-block:2rem}</style>',
            '<h1>H&amp;E nuclear profile detection</h1><h2>Reviewed H&amp;E fiber overviews</h2><div class="gallery">']
    for i,ident in enumerate(data):
        p = study_path("cellpose_analysis")/"reviewed/images/HE"/ident/"overview.jpg"
        html.append(f'<a href="#s{i}"><img src="{url(p)}" alt="Reviewed fiber overview">{escape(ident)}</a>')
    eligible = sum(len(s["fibers"]) for s in data.values())
    annotations = [read_json(base/"reference"/(f["id"]+".json")) for f in fields]
    marks = [m for r in annotations for m in r["marks"]]
    uncertain = sum(m["status"]=="U" for m in marks)
    grid_um = 8*np.mean([s["pitch"] for s in data.values()])
    html.extend(['</div><h2>Held-out comparison</h2>',
        f'<p>Pilot conclusion <strong>{NAMES.get(primary["conclusion"],"inconclusive")}</strong>. At 3 µm, '
        f'held-out mean participant F1 was {primary["mean_f1"]["watershed"]:.3f} for QuPath watershed and '
        f'{primary["mean_f1"]["stardist"]:.3f} for StarDist, a difference of {primary["difference"]:.3f}. '
        f'{NAMES[primary["leading_method"]]} led in {primary["wins"]} of four people.</p>',
        f'<p>The reference is AI visual annotation by Codex GPT-6. Across {len(fields)} anonymous native fields '
        f'including guards, the reader marked {len(marks)-uncertain:,} definite and {uncertain:,} uncertain profiles. '
        f'{sum(r["empty"] for r in annotations)} fields were empty. The view blended original RGB with continuous '
        f'stain contrast. The center grid spacing was eight native pixels ({grid_um:.2f} µm). Matched distances '
        'include uncertainty from visual point placement. The four held-out participants contributed equally '
        'to the primary mean. A pilot winner required an absolute lead of 0.02 and wins in three participants.</p>'])
    result_rows = [dict(variant=k.split("_")[0],tolerance_um=k.split("_")[1],**r["mean_f1"],
                        lead=r["leading_method"],wins=r["wins"]) for k,r in results["decisions"].items()]
    html.append(table(pd.DataFrame(result_rows)))
    selected = scores[(scores.variant=="tuned")&(scores.tolerance_um==cfg()["match_um"])&(scores.split=="evaluation")]
    cols = ["method","name","tp","fp","fn","uncertain","exempt","precision","recall","f1","median_error_um","p95_error_um"]
    for level,title in (("person","Participants"),("region","Inside outlines and exterior band"),
                        ("width","Fiber minimum Feret diameter (µm)")):
        html.extend([f"<h3>{title}</h3>",table(selected[selected.level==level][cols])])
    total = selected[selected.level=="person"].groupby("method")[["fp","fn"]].sum()
    html.append(f'<p>Across the four held-out participants, watershed produced {total.at["watershed","fp"]:,} '
                f'extra detections and missed {total.at["watershed","fn"]:,} definite marks. StarDist produced '
                f'{total.at["stardist","fp"]:,} extra detections and missed {total.at["stardist","fn"]:,}.</p>')
    q = axes.short_axis_um.quantile([.25,.5,.75])
    html.append(f'<p>Across {len(axes)} blinded visual short-axis measurements, the median was {q[.5]:.2f} µm '
                f'(IQR {q[.25]:.2f}–{q[.75]:.2f}). The strict 200 µm² cutoff establishes detection eligibility. '
                'Overlapping exterior bands contribute once and have no unique fiber width. Nuclear position classification requires separate validation.</p>')
    size = axes.dropna(subset=["min_feret_um"]).groupby("width_band_um").agg(
        measured_n=("short_axis_um","size"),median_short_axis_um=("short_axis_um","median"),
        median_axis_pct_width=("axis_pct_width","median"))
    errors = selected[selected.level=="width"].pivot(index="name",columns="method",values="median_error_pct_width")
    errors.columns = [m+"_median_error_pct_width" for m in errors.columns]
    html.append(table(size.join(errors,how="outer").rename_axis("width_band_um").reset_index()))
    available = [b for b in classify_width(pd.Series([0,*cfg()["feret_um"]])) if b in size.index]
    if len(available)>=2:
        narrow,wide = available[0],available[-1]
        html.append(f'<p>Among measured profiles, the median nuclear short axis occupied '
                    f'{size.at[narrow,"median_axis_pct_width"]:.0f}% of fiber width in the {escape(narrow)} µm band '
                    f'(n = {size.at[narrow,"measured_n"]}) and {size.at[wide,"median_axis_pct_width"]:.0f}% in '
                    f'the {escape(wide)} µm band (n = {size.at[wide,"measured_n"]}).</p>')
    html.append('<p>Percentages use each associated fiber’s minimum Feret diameter. Visual calipers sampled discernible '
                'short axes by convenience across the blinded fields. Error percentages use held-out matched centers. Blank cells '
                'indicate a missing measurement or an ambiguous fiber assignment.</p>')
    html.append(' · '.join(link(ev/name,title) for name,title in (("scores.csv","All counts and scores"),
                ("short_axes.csv","Blinded short-axis measurements"),("events.csv.gz","Individual matched events"))))
    html.append('<h3>Held-out error fields</h3><p>Each pair shows watershed on the left and StarDist on the right. '
                'Cyan circles mark matched centers, yellow circles mark misses, green crosses mark false positives '
                'and gold rings mark crowded references. The white frame bounds the scored field. Examples maximize '
                'the combined count for each category across both detectors among the remaining fields.</p>')
    for title,fid in results["example_fields"].items():
        target = url(ev/"panels"/(fid+".jpg"))
        ident = next(f["section"] for f in fields if f["id"]==fid)
        html.append(f'<figure><figcaption>{escape(title)} · {escape(ident)}</figcaption>'
                    f'<a href="{target}"><img width="100%" loading="lazy" src="{target}" alt="{escape(title)}"></a></figure>')
    html.append(f'<h2>Search and scoring</h2><p>C1, P3 and P10 supplied development data. C2, C3, P1 and P2 supplied final evaluation data. The primary masks contributed {eligible:,} fibers above 200 µm². Each section supplied eight nonoverlapping 160 µm fields across four stain-intensity strata and two anchor-fiber size strata, with 12 µm guards. Centers qualified inside an eligible fiber or within 3 µm outside its outline. Matching maximized pair count, then minimized distance. A guard-band match was attributed to its reference center. Each uncertain mark could exempt one remaining prediction. Baseline and tuned scores came from stitched whole sections.</p>')
    html.append(link(ev/"development_search.csv","Every development configuration, participant score and runtime"))
    for m in METHODS:
        r = records[m]
        n = sum(read_json(product_dir(m,"tuned",ident)/"section.json")["n"] for ident in data)
        html.append(f'<p>{NAMES[m]} tested {r["configurations"]} configurations. The frozen setting detected '
                    f'{n:,} nuclear profiles across all 14 whole sections, including tissue outside the scoring regions. '
                    +link(base/"frozen"/(m+".json"),"Frozen settings and search hashes")+'</p>')
    for i,(ident,section) in enumerate(data.items()):
        html += [f'<section id="s{i}"><h2>{escape(ident)}</h2><div class="pair">']
        for m in METHODS:
            dest = product_dir(m,"tuned",ident)
            n = read_json(dest/"section.json")["n"]
            html.append(f'<div><h3>{NAMES[m]} · {n:,} profiles</h3><a href="{url(dest/"overlay.jpg")}"><img loading="lazy" src="{url(dest/"preview.jpg")}" alt="{m} nuclear outlines"></a>'
                        +link(dest/"nuclei.ome.tif","Native instance mask")+" · "+link(dest/"nuclei.csv","Nuclear profiles")+"</div>")
        html.append("</div>"+table(scores[(scores.level=="section")&(scores.name==ident)&(scores.variant=="tuned")
                                          &(scores.tolerance_um==cfg()["match_um"])][cols]))
        html.append('<p>Paired fields show matched centers in cyan, misses in yellow and false positives as green crosses. Gold rings indicate crowded references and white squares indicate uncertain marks.</p><ul>')
        for f in (f for f in fields if f["section"]==ident):
            fid=f["id"]
            html.append("<li>"+link(ev/"panels"/(fid+".jpg"),fid)+" · "+link(base/"fields/blind"/(fid+".png"),"Native field")
                        +" · "+link(base/"reference"/(fid+".json"),"Blinded marks")+"</li>")
        html.append("</ul></section>")
    tmp = base/"report.partial.html"
    tmp.write_text("\n".join(html))
    verify_links(tmp)
    tmp.replace(base/"report.html")
