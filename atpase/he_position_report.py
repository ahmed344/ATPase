"""Reconcile study denominators and publish the position audit with its native evidence."""
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from atpase.config import settings
from atpase.he_position_review import root
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, verify_links, write_json
from experiments.he_nuclei.fields import fingerprint, read_json


def rates(frame):
    df = frame.copy()
    df["positive_fibers_pct"] = 100*df.positive/df.evaluable.replace(0,np.nan)
    df["internalized_overlaps_pct"] = 100*df.internalized/df.classified_overlaps.replace(0,np.nan)
    return df


def audit(data,prepare_only=False):
    folder = root()/"audit"
    pieces = []
    for ident in data:
        df = pd.read_csv(root()/"sections"/ident/"audit_sample.csv",dtype={"id":str})
        pieces.append(df.assign(section=ident))
    sample = pd.concat(pieces,ignore_index=True).sort_values("id").reset_index(drop=True)
    if not sample.id.is_unique:
        raise ValueError("Anonymous audit IDs collide")
    binding = fingerprint(sample[["id","sha256"]].to_dict("records"))
    with populate(folder) as stage:
        if stage:
            for r in sample.itertuples():
                image = root()/"sections"/r.section/"examples"/(r.id+".jpg")
                verify_hash(image,r.sha256)
                (stage/(r.id+".jpg")).write_bytes(image.read_bytes())
            write_json(stage/"manifest.json",dict(binding=binding,images=dict(zip(sample.id,sample.sha256))))
    if read_json(folder/"manifest.json")["binding"]!=binding:
        raise ValueError("Score-hidden audit images differ from the measurements")
    for r in sample.itertuples():
        verify_hash(folder/(r.id+".jpg"),r.sha256)
    if prepare_only:
        return
    path = root()/"audit_decisions.json"
    if not path.is_file():
        raise FileNotFoundError(f"Read the anonymous raw/outline pairs in {folder} and record calls in {path}")
    calls = read_json(path)
    if (calls["binding"]!=binding or not calls["reviewer"].strip() or set(calls["calls"])!=set(sample.id)
            or set(calls["calls"].values())-{"internalized","peripheral","zero nuclei","unresolved"}):
        raise ValueError("Incomplete or unbound audit readings")
    sample["visual_call"] = sample.id.map(calls["calls"])
    sample["agreement"] = sample.position.eq(sample.visual_call)
    return sample


def report(stage, sections, people, samples, data):
    threshold = settings("he_nuclear_internalization")["threshold"]
    html = ['<!doctype html><meta charset="utf-8"><title>H&amp;E nuclear internalization</title>',
            '<style>body{font:16px/1.5 system-ui;max-width:1180px;margin:2em auto;padding:0 1em;color:#20242a}'
            'figure{display:inline-block;margin:.4em;vertical-align:top}img{max-width:100%;height:auto}'
            'table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:.35em .6em;border-bottom:1px solid #ddd}'
            'td{text-align:right}figcaption{max-width:250px}</style>',
            '<h1>H&amp;E nuclear internalization</h1><h2>Reviewed sections</h2>',
            '<p>Amber marks tissue excluded from the position analysis. Open an overview to inspect it at full size.</p>']
    for ident,s in data.items():
        src = "../qc/"+quote(ident)+"/overview.jpg"
        html.append(f'<figure><a href="{src}"><img width="245" src="{src}" alt="Reviewed tissue overview"></a>'
                    f'<figcaption>{escape(ident)}</figcaption></figure>')
    total = sections.select_dtypes("integer").sum()
    html += ['<h2>Fiber and nuclear measurements</h2>',
             f'<p>Of {total.benchmark:,} benchmark fibers, {total.excluded:,} were excluded at QC and '
             f'{total.indeterminate:,} had indeterminate position. {total.positive:,} of {total.evaluable:,} evaluable '
             f'fibers ({100*total.positive/total.evaluable:.2f}%) contained at least one internalized nucleus. '
             f'{total.internalized:,} of {total.classified_overlaps:,} classified fiber–nucleus overlaps '
             f'({100*total.internalized/total.classified_overlaps:.2f}%) were internalized.</p>',
             '<p>The starting population contains primary Cellpose-SAM H&amp;E profiles larger than 200 µm². '
             'A whole fiber is excluded when its footprint touches a defect or its outline was rejected. '
             'A nuclear footprint touching a defect is unassessable unless independently rejected as an artifact. '
             'Signed fiber decisions and confirmed spurious or duplicate detections in the previously adjudicated fields '
             'are carried forward. The new QC was an AI visual review of all section overviews, systematic native fields '
             'and suspect areas. Other segmentation and detection errors can remain.</p>',
             f'<p>For each StarDist object touching a fiber we measure the centroid of its within-fiber pixels. '
             f'The center-to-nucleus distance divided by the distance to the first outside pixel on the forward '
             f'ray defines its position. Ratios ≤ {threshold:g} are internalized. The implementation uses calibrated '
             'distances, records coincident centers as zero and flags ambiguous rays. '
             '<a href="https://github.com/lambda-science/MyoQuant/blob/main/src/myoquant/HE_analysis.py">MyoQuant H&amp;E method</a>.</p>',
             '<p>One detection can overlap more than one fiber. Positive fibers contain at least one internalized overlap. '
             'Negative fibers include readable fibers with zero retained nuclei. Fibers with unresolved overlaps and no '
             'confirmed internalized nucleus are indeterminate. Unsegmented fibers fall outside the starting population. '
             'Participant summaries pool counts across that person’s sections.</p>']
    keep = ["benchmark","excluded","indeterminate","evaluable","positive","positive_fibers_pct",
            "classified_overlaps","internalized","internalized_overlaps_pct"]
    headings = dict(positive_fibers_pct="Positive fibers (%)",classified_overlaps="Classified overlaps",
                    internalized_overlaps_pct="Internalized overlaps (%)")
    for label,frame,key in (("Participants",people,"participant"),("Sections",sections,"section")):
        table = frame[[key,*keep]].rename(columns=lambda c:headings.get(c,c.capitalize()))
        html.append(f'<h3>{label}</h3>'+table.to_html(index=False,float_format=lambda x:f"{x:.2f}"))
    reasons = []
    for ident in data:
        pairs = pd.read_csv(root()/"sections"/ident/"overlaps.csv",usecols=["position","reason"])
        reasons.append(pairs.loc[pairs.position.eq("unresolved"),"reason"].value_counts())
    counts = pd.concat(reasons,axis=1).fillna(0).sum(axis=1).astype(int).sort_values(ascending=False)
    html.append('<h3>Unresolved nuclear overlaps</h3>'+counts.rename_axis("Reason").to_frame("Overlaps").to_html())
    comparison = root()/"myoquant_comparison"/"comparison.json"
    if comparison.is_file():
        check = read_json(comparison)
        verify_hash(comparison.with_name("comparison.csv"),check["sample_sha256"])
        for ident in data:
            verify_hash(root()/"sections"/ident/"overlaps.csv",check["source_tables"][ident])
        html.append(f'<h3>Comparison with MyoQuant</h3><p>We ran the upstream position function on '
                    f'{check["overlaps"]} sampled native overlaps. It returned {check["upstream_classified"]} '
                    f'classifications, of which {check["agreements"]} agreed with this analysis. It returned '
                    f'no classification for {check["no_upstream_call"]}. '
                    '<a href="../myoquant_comparison/comparison.csv">Paired results</a> · '
                    '<a href="../myoquant_comparison/comparison.json">Source hashes and sampling method</a>.</p>')
    html += ['<h2>Score-hidden position audit</h2>',
             f'<p>The visual reader agreed with {samples.agreement.sum()} of {len(samples)} sampled calls. '
             'The sample deliberately covers near-threshold positions and zero-nucleus fibers. Its agreement '
             'describes this audit sample. The CSV records each visual and calculated call.</p>',
             '<p>Cyan shows the measured fiber, amber the clipped nuclear outline, and the white and yellow lines '
             'show the boundary radius and nuclear distance. Open an example to see the raw image alongside the '
             'score-hidden outlines.</p>']
    breakdown = samples.groupby("stratum").agg(fields=("agreement","size"),agree=("agreement","sum"),
                                               unresolved_visual=("visual_call",lambda s:s.eq("unresolved").sum()))
    html.append(breakdown.to_html())
    html.append('<p>Visual disagreements included irregular fiber outlines, dark material with uncertain nuclear '
                'identity and positions close to the cutoff. The outcome-blinded QC decisions are preserved. '
                'The audit calls can be inspected alongside the measured rays.</p>')
    for r in samples.itertuples():
        path = "../sections/"+quote(r.section)+"/examples/"+r.id
        score = "" if pd.isna(r.ratio) else f", ratio {r.ratio:.3f}"
        html.append(f'<figure><a href="{path}.jpg"><img width="160" src="{path}-ray.jpg" alt="Native fiber example"></a>'
                    f'<figcaption>{escape(r.section.split()[0])}, fiber {r.fiber_label}, {r.position}{score}. '
                    f'Visual call {r.visual_call}.</figcaption></figure>')
    html.append('<h2>Data and exclusions</h2><p><a href="participants.csv">Participant counts</a> · '
                '<a href="sections.csv">Section counts</a> · <a href="audit.csv">Audit readings</a></p><ul>')
    for ident in data:
        s = "../sections/"+quote(ident)
        q = "../qc/"+quote(ident)
        html.append(f'<li>{escape(ident)} · <a href="{s}/fibers.csv">Fibers</a> · '
                    f'<a href="{s}/overlaps.csv">Overlaps</a> · <a href="{q}/exclusions.csv">Excluded labels</a> · '
                    f'<a href="{q}/decision.json">Review record</a> · <a href="{q}/defect.ome.tif">Defect mask</a></li>')
    (stage/"report.html").write_text("\n".join(html)+"</ul>\n")


def publish(data, counts, verify):
    rows = [dict(participant=data[i]["person"],section=i,**c) for i,c in counts.items()]
    raw = pd.DataFrame(rows)
    if (raw.benchmark.sum()!=settings("he_nuclei")["eligible_count"]
            or not raw.benchmark.eq(raw.excluded+raw.indeterminate+raw.evaluable).all()
            or not raw.evaluable.eq(raw.positive+raw.negative).all()
            or not raw.classified_overlaps.eq(raw.internalized+raw.peripheral).all()):
        raise ValueError("Denominators do not reconcile")
    sections = rates(raw)
    people = rates(raw.drop(columns="section").groupby("participant",as_index=False).sum(numeric_only=True))
    samples = audit(data)
    target = root()/"publication"
    comparison = root()/"myoquant_comparison"/"comparison.json"
    binding = fingerprint([digest(comparison) if comparison.is_file() else None,
                           digest(root()/"qc/lock.json"),digest(root()/"audit_decisions.json"),
                           {i:digest(root()/"sections"/i/"section.json") for i in data},digest(Path(__file__))])
    frames = {"participants":people,"sections":sections,"audit":samples}
    if not verify:
        with populate(target) as stage:
            if stage:
                for name,frame in frames.items():
                    frame.to_csv(stage/(name+".csv"),index=False)
                report(stage,sections,people,samples,data)
                write_json(stage/"manifest.json",dict(binding=binding,sha256={p.name:digest(p) for p in stage.iterdir()}))
    meta = read_json(target/"manifest.json")
    if meta["binding"]!=binding:
        raise ValueError("Publication differs from current measurements or review")
    for name,sha in meta["sha256"].items():
        verify_hash(target/name,sha)
    for name,frame in frames.items():
        saved = pd.read_csv(target/(name+".csv"),dtype={"id":str})
        pd.testing.assert_frame_equal(saved,frame,check_dtype=False,check_exact=False,atol=1e-10,rtol=1e-12)
    verify_links(target/"report.html")
    # A relative redirect keeps all report links valid from the top-level entry point.
    entry = root()/"report.html"
    redirect = '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=publication/report.html"><a href="publication/report.html">Open the H&amp;E nuclear internalization report</a>\n'
    if not verify:
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(mode="w",dir=entry.parent,delete=False) as out:
            out.write(redirect)
        Path(out.name).replace(entry)
    if entry.read_text()!=redirect:
        raise ValueError("Report entry point differs")
    verify_links(entry)
    if verify:
        write_json(root()/"verification.json",dict(publication=digest(target/"manifest.json"),
                   sections=len(sections),participants=len(people),benchmark=int(raw.benchmark.sum()),
                   audit_fields=len(samples),agree=int(samples.agreement.sum())))
