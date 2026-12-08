"""Publish morphology at the section, specimen and person-replicated group levels."""

import fcntl
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atpase.analysis import METRICS, short_id
from atpase.config import settings
from atpase.native import write_json
from atpase.sam_analysis import FILES, folder
from atpase.sam_review import notes_path, review_section
from atpase.sam_verify import verify_automatic
from experiments.cellpose_fields import digest
from experiments.cellpose_sam import slug
from native_myo_cohort import verify_links


KEYS = ["stain", "group", "specimen"]
PRIMARY = ("fibers.csv", "sections.csv", "specimens.csv", "cohort.csv", "comparison.csv", "report.html")


def summaries(fibers, comparison):
    def summary(keys):
        return fibers.groupby(keys, sort=False).agg(
            n_fibers=("label", "size"), area_median_um2=("area_um2", "median"),
            min_feret_median_um=("min_feret_um", "median"),
            area_q25_um2=("area_um2", lambda v: v.quantile(.25)),
            area_q75_um2=("area_um2", lambda v: v.quantile(.75)),
            min_feret_q25_um=("min_feret_um", lambda v: v.quantile(.25)),
            min_feret_q75_um=("min_feret_um", lambda v: v.quantile(.75)),
        ).reset_index()
    keys = [*KEYS, "image_id"]
    sections = comparison[keys].merge(summary(keys), how="left", validate="one_to_one")
    sections["n_fibers"] = sections.n_fibers.fillna(0).astype(int)
    people = sections.groupby(KEYS, sort=False).size().rename("n_sections").reset_index()
    people = people.merge(summary(KEYS), how="left", validate="one_to_one")
    people["n_fibers"] = people.n_fibers.fillna(0).astype(int)
    groups = people.groupby(["stain", "group"], sort=False).agg(
        n_people=("specimen", "size"), n_sections=("n_sections", "sum"), n_fibers=("n_fibers", "sum"),
        median_person_area_um2=("area_median_um2", "median"),
        median_person_min_feret_um=("min_feret_median_um", "median"),
    ).reset_index()
    return sections, people, groups


def person_plot(stain, people, sections, dest):
    order = [k for k in settings("specimens") if k in set(people.specimen)]
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    for ax, col, label in zip(axes, ("area_median_um2", "min_feret_median_um"), METRICS.values()):
        for i, person in enumerate(order):
            part = sections[sections.specimen.eq(person)]
            offsets = np.linspace(-.15, .15, len(part)) if len(part) > 1 else [0]
            color = settings("specimens")[person][1]
            ax.scatter(i + np.array(offsets), part[col], s=34, facecolors="white", edgecolors=color)
            ax.scatter(i, people.loc[people.specimen.eq(person), col], s=63, color=color, edgecolors="#26343b")
        ax.set_xticks(range(len(order)), order)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{stain} · median per person (filled) and per section (open)")
    fig.savefig(dest, dpi=145)
    plt.close(fig)


def link(root, path, title):
    return f'<a href="{quote(os.path.relpath(path, root))}">{escape(title)}</a>'


def document(title, body):
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width, initial-scale=1"><title>' + escape(title) + '</title>'
            '<style>body{font:16px/1.5 system-ui;color:#172e35;max-width:1120px;margin:2em auto;padding:0 1em}'
            'a{color:#075b75}table{border-collapse:collapse;font-variant-numeric:tabular-nums}'
            'td,th{padding:.35em .65em;text-align:left;border-bottom:1px solid #ccd7d9}'
            'figure{margin:.5em 0}img{max-width:100%;height:auto}.crop{display:grid;'
            'grid-template-columns:minmax(160px,28%) 1fr;gap:1.3em;padding:1em 0;border-top:1px solid #ccd7d9}'
            'h2{margin-top:2em}h3{margin:.1em 0}.scroll{overflow-x:auto}</style>'
            f'<main><h1>{escape(title)}</h1>{body}</main></html>')


def write_primary_report(root, crops, comps, groups):
    links = [link(root, root / name, title) for name, title in (
        ("fibers.csv", "Download all automatic fibers"), ("sections.csv", "Section summaries"),
        ("specimens.csv", "Specimen summaries"), ("cohort.csv", "Group summaries"),
        ("comparison.csv", "Previous-run comparison"), ("reviewed/report.html", "Separate AI visual review"))]
    body = ["<p>Primary measurements for statistical testing. Each row represents an automatically accepted "
            "profile in a native section mask. Centroids use level-0 crop pixels. Area and minimum Feret "
            "diameter use the calibrated native pixel footprint.</p>", "<p>" + " · ".join(links) + "</p>",
            "<p>Group summaries give each person one observation, their median across accepted fibers in "
            "all their sections for that stain. Open points show section medians. No fiber types were assigned.</p>"]
    for stain, part in comps.groupby("stain", sort=False):
        count, old = part.automatic.sum(), part.previous.sum()
        details = (f'{part.changed_label_pixels.sum():,} native label pixels differed; '
                   f'{part.labels_added.sum():,} labels added, {part.labels_lost.sum():,} lost, '
                   f'{part.labels_with_changed_measurements.sum():,} shared labels had different measurements.')
        if not (part[["changed_label_pixels", "labels_added", "labels_lost", "labels_with_changed_measurements"]]
                .to_numpy().any()):
            details = "Every native label pixel and every recorded measurement matched the previous run."
        sample = next(path for s, path in crops if s == stain)
        inputs = json.loads((folder(root, stain, sample) / "section.json").read_text())["signature"]
        params = inputs["parameters"]
        body.extend([f"<h2>{escape(stain)}</h2><p>{len(part)} crops · {count:,} accepted profiles · "
                     f"{part.automatic_exclusions.sum():,} automatic exclusions. Previous run {old:,}. {details}</p>",
                     f'<p>{escape(inputs["model"]["model"])} on {escape(inputs["model"]["gpu"])} · '
                     f'{params["pitch_um"]} µm/pixel · cell probability threshold {params["cellprob"]:g} · '
                     f'flow threshold {params["flow"]} · minimum area {inputs["eligibility"]["min_area_um2"]} µm².</p>',
                     '<div class="scroll">' + groups[groups.stain.eq(stain)].drop(columns="stain").rename(columns={
                         "group":"Group", "n_people":"People", "n_sections":"Sections", "n_fibers":"Fibers",
                         "median_person_area_um2":"Median person area (µm²)",
                         "median_person_min_feret_um":"Median person minimum Feret (µm)"}).to_html(
                             index=False, border=0, float_format=lambda x: f"{x:,.1f}") + "</div>",
                     f'<img src="{slug(stain)}_morphology.png" width="850" alt="Section and person medians">'])
        for row in part.itertuples():
            path = root / "images" / slug(stain) / row.image_id
            panels = path / "panels"
            href = quote(str((panels / "overview_full.jpg").relative_to(root)))
            thumb = quote(str((panels / "overview.jpg").relative_to(root)))
            resources = [(panels/"overview_full.jpg", "Full preview"), (path/"fibers.ome.tif", "Native fiber mask"),
                         (path/"measurements.csv", "Measurements"), (path/"excluded.ome.tif", "Excluded labels"),
                         (path/"exclusions.csv", "Exclusion reasons"), (panels/"fields.jpg", "Raw and outlined fields"),
                         (panels/"largest.jpg", "Largest eight"), (panels/"smallest.jpg", "Smallest eight"),
                         (panels/"distributions.png", "Area and diameter distributions"),
                         (path/"section.json", "Calibration and model settings")]
            body.append(f'<section class="crop"><a href="{href}"><img src="{thumb}" alt="Section preview"></a>'
                        f'<div><h3>{escape(short_id(row.image_id))}</h3>{row.group} · {row.automatic:,} accepted · '
                        f'{row.automatic_exclusions:,} excluded · {row.preview_width_px} × {row.preview_height_px} px'
                        '<p>' + ' · '.join(link(root, p, title) for p, title in resources) + '</p></div></section>')
    return document("Cellpose-SAM automatic muscle morphology", "".join(body))


def primary_hashes(root, crops):
    paths = [root / k for k in PRIMARY]
    paths.extend(root / f"{slug(stain)}_morphology.png" for stain in dict.fromkeys(s for s, _ in crops))
    paths.extend(folder(root, s, p) / k for s, p in crops for k in (*FILES, "section.json"))
    return {str(p.relative_to(root)): digest(p) for p in paths}


def apply_reviews(root, crops, comparison, *, verify_only):
    dest = root / "reviewed"
    before = primary_hashes(root, crops)
    tables, decisions, notes = [], [], []
    for stain, path in crops:
        kept, local, note = review_section(root, stain, path, verify_only=verify_only)
        tables.append(kept)
        decisions.append(local)
        notes.append(note)
    fibers = pd.concat(tables, ignore_index=True)
    reviewed = pd.concat(decisions, ignore_index=True)
    sections, people, groups = summaries(fibers, comparison)
    products = {"fibers.csv": fibers, "decisions.csv": reviewed, "sections.csv": sections,
                "specimens.csv": people, "cohort.csv": groups}
    findings = dest / "inputs" / "findings.json"
    if not verify_only:
        body = [f'<p>Secondary morphology after AI inspection of {len(notes)} sections. '
                f'{len(reviewed):,} distinct accepted labels inspected, '
                f'{reviewed.decision.eq("exclude").sum():,} excluded. '
                'Uninspected labels carry their automatic decisions. Missed profiles are described in the notes '
                'and have no imputed measurements.</p><p>' + link(dest, root/"report.html", "Primary automatic report")
                + ' · ' + ' · '.join(link(dest,dest/k,k) for k in products) + '</p>']
        if findings.is_file():
            body.extend(f"<p>{escape(item)}</p>" for item in json.loads(findings.read_text()))
        for (stain, path), table, local, note in zip(crops, tables, decisions, notes):
            sub = folder(dest, stain, path)
            body.append(f'<h2>{escape(stain)} · {escape(short_id(sub.name))}</h2><p>{len(table):,} retained · '
                        f'{local.decision.eq("exclude").sum()} visual exclusions</p><p>' + ' · '.join(
                            link(dest, sub/k, title) for k,title in (("fibers.ome.tif","Reviewed mask"),
                            ("measurements.csv","Measurements"),("decisions.csv","Decisions and label geometry")))
                        + ' · ' + link(dest, notes_path(root, stain, path), "Section notes") + '</p>')
            body.append("<ol>" + "".join(f"<li>{escape(text)}</li>" for text in note["field_notes"]) + "</ol>")
            body.append(f'<p><b>Largest candidates.</b> {escape(note["largest_notes"])}</p>'
                        f'<p><b>Smallest candidates.</b> {escape(note["smallest_notes"])}</p>')
        with TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)
            for name, df in products.items():
                df.to_csv(stage/name, index=False)
            (stage/"report.html").write_text(document("Cellpose-SAM visual review", "".join(body)))
            for name in (*products, "report.html"):
                (stage/name).replace(dest/name)
    for name, df in products.items():
        pd.testing.assert_frame_equal(pd.read_csv(dest/name), df.reset_index(drop=True))
    verify_links(dest/"report.html")
    after = primary_hashes(root, crops)
    if before != after:
        raise ValueError("Primary products changed while applying or verifying review")
    proof = {"primary_before_sha256": before, "primary_after_sha256": after, "reviewed_fibers": len(fibers),
             "inspected_labels": len(reviewed), "visual_exclusions": int(reviewed.decision.eq("exclude").sum()),
             "reviewed_report_sha256": digest(dest/"report.html"),
             "findings_sha256": digest(findings) if findings.is_file() else None}
    if verify_only:
        if json.loads((dest/"verification.json").read_text()) != proof:
            raise ValueError("Archived review or primary checksums differ")
    else:
        write_json(dest/"verification.json", proof)


def finish(root, crops, action):
    with (root / ".publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action == "review":
            comparison = pd.read_csv(root/"comparison.csv")
            published = json.loads((root/"verification.json").read_text())
            if primary_hashes(root, crops) != published["primary_sha256"]:
                raise ValueError("Primary publication has changed since verification")
            apply_reviews(root, crops, comparison, verify_only=False)
            return
        fibers, comparison = verify_automatic(root, crops)
        sections, people, groups = summaries(fibers, comparison)
        np.testing.assert_array_equal(sections.n_fibers, comparison.automatic)
        products = {"fibers.csv": fibers, "comparison.csv": comparison, "sections.csv": sections,
                    "specimens.csv": people, "cohort.csv": groups}
        if action != "verify":
            reviewed = root / "reviewed"
            reviewed.mkdir(exist_ok=True)
            if not (reviewed/"report.html").exists():
                (reviewed/"report.html").write_text(document("Cellpose-SAM visual review",
                    "<p>Visual review is pending. The primary automatic measurements are available.</p>"))
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp)
                for name, df in products.items():
                    df.to_csv(stage/name, index=False)
                for stain, part in people.groupby("stain"):
                    person_plot(stain, part, sections[sections.stain.eq(stain)], stage/f"{slug(stain)}_morphology.png")
                (stage/"report.html").write_text(write_primary_report(root,crops,comparison,groups))
                for p in sorted(stage.iterdir(), key=lambda p: p.name == "report.html"):
                    p.replace(root/p.name)
        for name, df in products.items():
            pd.testing.assert_frame_equal(pd.read_csv(root/name), df.reset_index(drop=True))
        verify_links(root/"report.html")
        proof = {"verified_sections": len(crops), "automatic_fibers": len(fibers),
                 "primary_sha256": primary_hashes(root, crops)}
        if action == "verify":
            if json.loads((root/"verification.json").read_text()) != proof:
                raise ValueError("Primary publication verification differs")
            if (root/"reviewed"/"verification.json").exists():
                apply_reviews(root, crops, comparison, verify_only=True)
        else:
            write_json(root/"verification.json", proof)
            if action == "run" and all(notes_path(root,s,p).exists() for s,p in crops):
                apply_reviews(root, crops, comparison, verify_only=False)
