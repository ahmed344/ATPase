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

from atpase.images import METRICS, image_id, short_id, slug
from atpase.storage import digest, verify_links, write_json
from atpase.config import settings
from atpase.sam_analysis import FILES, folder
from atpase.sam_review import notes_path, review_section
from atpase.sam_verify import verify_automatic


KEYS = ["stain", "group", "specimen"]
PRIMARY = ("fibers.csv", "sections.csv", "specimens.csv", "cohort.csv", "report.html")


def summaries(fibers, inventory):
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
    sections = inventory[keys].merge(summary(keys), how="left", validate="one_to_one")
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


def reviewed_he_html(page_root, root, crops):
    counts = pd.read_csv(root/"he_cleanup_counts.csv").set_index("image_id")
    slides = pd.read_csv(root/"he_cleanup_by_slide.csv")
    fields = pd.read_csv(root/"he_cleanup_validation.csv")
    held = fields[fields.role.isin(["reserved", "audit"])]
    total = counts.sum(numeric_only=True)
    body = [f'<h2 id="reviewed-he">H&amp;E · visually reviewed masks</h2>'
            f'<p>The reviewed masks retain {total.after_reviewed:,} profiles across {len(counts)} sections. '
            f'All {total.candidates:,} previously accepted profiles below 75 µm² were inspected in paired '
            'level-0 stain and outline crops before revealing the stronger automatic call. Cyan outlines '
            'mark retained fibers and orange outlines mark exclusions. Previous signed decisions apply '
            'outside the small-profile cohort.</p>']
    old = root/"reviewed/original_small_profiles/frozen/candidates.csv"
    if old.exists():
        body.append('<p>Original decisions were replayed and preserved. New decisions used reduced paired '
                    'views of native crops. Uncertain profiles were retained. Field scores below describe the '
                    'original locked reference set only. ' + link(page_root, old, 'Original frozen candidates') + '</p>')
    for stain, path in crops:
        if stain != "H&E":
            continue
        auto = folder(root, stain, path)
        sub = folder(root/"reviewed", stain, path)
        row = counts.loc[sub.name]
        href, thumb = (quote(os.path.relpath(sub/name, page_root)) for name in ("overview_full.jpg", "overview.jpg"))
        links = [(sub/"overview_full.jpg", "Full reviewed overview"), (sub/"fibers.ome.tif", "Reviewed mask"),
                 (sub/"excluded.ome.tif", "Reviewed exclusions"), (sub/"measurements.csv", "Reviewed measurements"),
                 (sub/"decisions.csv", "Label decisions and reasons"), (sub/"fields.jpg", "Stain and reviewed outlines"),
                 (auto/"panels/overview_full.jpg", "Automatic overview"), (auto/"fibers.ome.tif", "Automatic mask"),
                 (auto/"measurements.csv", "Automatic measurements")]
        body.append(f'<section class="crop"><a href="{href}"><img src="{thumb}" alt="Reviewed H&amp;E mask"></a>'
                    f'<div><h3>{escape(short_id(path))}</h3>Reviewed {row.before_reviewed:,} → '
                    f'{row.after_reviewed:,} · automatic {row.before_automatic:,} → {row.after_automatic:,}. '
                    f'Of {row.candidates:,} candidates, {row.confirmed_artifacts:,} were artifacts and '
                    f'{row.ambiguous_retained:,} were retained with uncertainty. The visual review restored '
                    f'{row.restored:,} automatic exclusions and excluded {row.extra_exclusions:,} additional artifacts.'
                    '<p>' + ' · '.join(link(page_root, p, title) for p, title in links) + '</p></div></section>')
    body.append('<h3>Change by source slide</h3><div class="scroll">' + slides.rename(columns={
        "source_slide":"Source slide", "before_automatic":"Prior automatic", "after_automatic":"New automatic",
        "before_reviewed":"Prior reviewed", "after_reviewed":"New reviewed", "candidates":"Inspected",
        "automatic_flags":"Flagged", "confirmed_artifacts":"Visual artifacts", "ambiguous_retained":"Ambiguous retained",
        "restored":"Restored", "extra_exclusions":"Additional exclusions", "disagreements":"Disagreements",
    }).to_html(index=False, border=0) + '</div>')
    body.append(f'<p>Across {len(held)} locked reserved and audit fields, automatic false positives fell '
                f'from {held.baseline_auto_fp.sum()} to {held.new_auto_fp.sum()}. Automatic single-fiber matches '
                f'were {held.baseline_auto_single.sum()} before and {held.new_auto_single.sum()} after screening. '
                f'Visual review yielded {held.new_review_fp.sum()} false positives and {held.new_review_single.sum()} '
                f'single-fiber matches, compared with {held.prior_review_fp.sum()} and {held.prior_review_single.sum()} '
                f'in the previous reviewed masks. The field table also includes the {len(fields)-len(held)} locked '
                'development fields.</p><p>' + ' · '.join(link(page_root, root/k, title) for k, title in (
                    ("he_cleanup_counts.csv","Section counts"), ("he_cleanup_by_slide.csv","Slide counts"),
                    ("he_cleanup_validation.csv","Field scores"), ("he_reference_marks.csv","Individual reference matches"),
                    ("reviewed/small_profiles/frozen/candidates.csv","Frozen candidates"))) + '</p>')
    return "".join(body)


def write_primary_report(root, crops, inventory, groups):
    reviewed_he = (root/"he_cleanup_by_slide.csv").is_file()
    links = [link(root, root / name, title) for name, title in (
        ("fibers.csv", "Download all automatic fibers"), ("sections.csv", "Section summaries"),
        ("specimens.csv", "Specimen summaries"), ("cohort.csv", "Group summaries"),
        ("reviewed/report.html", "AI visual review and signed decisions"))]
    body = ["<h2>Automatic measurements</h2><p>Each row represents an automatically accepted "
            "profile in a native section mask. Centroids use level-0 crop pixels. Area and minimum Feret "
            "diameter use the calibrated native pixel footprint.</p>", "<p>" + " · ".join(links) + "</p>",
            "<p>Group summaries give each person one observation, their median across accepted fibers in "
            "all their sections for that stain. Open points show section medians. No fiber types were assigned.</p>"]
    if reviewed_he:
        body.insert(0, reviewed_he_html(root, root, crops))
    for stain, part in inventory.groupby("stain", sort=False):
        labels = {image_id(p): short_id(p) for s, p in crops if s == stain}
        count = part.automatic.sum()
        sample = next(path for s, path in crops if s == stain)
        inputs = json.loads((folder(root, stain, sample) / "section.json").read_text())["signature"]
        params = inputs["parameters"]
        cleanup = inputs.get("he_cleanup")
        title = f"{stain} · automatic morphology" if reviewed_he else stain
        body.extend([f"<h2>{escape(title)}</h2><p>{len(part)} crops · {count:,} accepted profiles · "
                     f"{part.automatic_exclusions.sum():,} automatic exclusions.</p>",
                     f'<p>{escape(inputs["model"]["model"])} on {escape(inputs["model"]["gpu"])} · '
                     f'{params["pitch_um"]} µm/pixel · cell probability threshold {params["cellprob"]:g} · '
                     f'flow threshold {params["flow"]} · minimum area {inputs["eligibility"]["min_area_um2"]} µm².</p>',
                     (f'<p>Profiles up to {cleanup["max_area_um2"]} µm² were screened for dark nuclear fragments '
                      'and specks on pale background using the registered stain and surrounding tissue. '
                      'Cyan marks accepted fibers. Orange marks exclusions.</p>' if cleanup else ''),
                     '<div class="scroll">' + groups[groups.stain.eq(stain)].drop(columns="stain").rename(columns={
                         "group":"Group", "n_people":"People", "n_sections":"Sections", "n_fibers":"Fibers",
                         "median_person_area_um2":"Median person area (µm²)",
                         "median_person_min_feret_um":"Median person minimum Feret (µm)"}).to_html(
                             index=False, border=0, float_format=lambda x: f"{x:,.1f}") + "</div>",
                     f'<img src="{slug(stain)}_morphology.png" width="850" alt="Section and person medians">'])
        for row in part.itertuples():
            if reviewed_he and stain == "H&E":
                continue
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
            if (panels / "cleanup_comparison.jpg").is_file():
                resources.append((panels / "cleanup_comparison.jpg", "Same field before and after H&E cleanup"))
            body.append(f'<section class="crop"><a href="{href}"><img src="{thumb}" alt="Section preview"></a>'
                        f'<div><h3>{escape(labels[row.image_id])}</h3>{row.group} · {row.automatic:,} accepted · '
                        f'{row.automatic_exclusions:,} excluded · {row.preview_width_px} × {row.preview_height_px} px'
                        '<p>' + ' · '.join(link(root, p, title) for p, title in resources) + '</p></div></section>')
    for name, title in (("he_cleanup_counts.csv", "H&E removal counts per section"),
                        ("he_cleanup_validation.csv", "H&E results in locked reference fields")):
        if (root / name).is_file():
            body.append("<p>" + link(root, root / name, title) + "</p>")
    return document("Cellpose-SAM muscle morphology" if reviewed_he else "Cellpose-SAM automatic muscle morphology",
                    "".join(body))


def primary_hashes(root, crops):
    paths = [root / k for k in PRIMARY]
    if (root / "comparison.csv").is_file():  # Include the archived artifact in the published hash manifest.
        paths.append(root / "comparison.csv")
    paths.extend(root / f"{slug(stain)}_morphology.png" for stain in dict.fromkeys(s for s, _ in crops))
    paths.extend(folder(root, s, p) / k for s, p in crops for k in (*FILES, "section.json"))
    paths.extend(root / k for k in ("he_cleanup_counts.csv", "he_cleanup_validation.csv", "he_cleanup_by_slide.csv",
                                    "he_reference_marks.csv") if (root/k).is_file())
    paths.extend(root.glob("images/HE/*/panels/cleanup_comparison.jpg"))
    return {str(p.relative_to(root)): digest(p) for p in paths}


def apply_reviews(root, crops, inventory, *, verify_only, he_sections=None):
    dest = root / "reviewed"
    before = primary_hashes(root, crops)
    tables, decisions, notes = [], [], []
    for stain, path in crops:
        if stain == "H&E" and he_sections is not None:
            kept, local, note = he_sections[folder(root, stain, path).name]
        else:
            kept, local, note = review_section(root, stain, path, verify_only=verify_only)
        tables.append(kept)
        decisions.append(local)
        notes.append(note)
    fibers = pd.concat([t for t in tables if not t.empty], ignore_index=True)
    reviewed = pd.concat([t for t in decisions if not t.empty], ignore_index=True)
    sections, people, groups = summaries(fibers, inventory)
    products = {"fibers.csv": fibers, "decisions.csv": reviewed, "sections.csv": sections,
                "specimens.csv": people, "cohort.csv": groups}
    findings = dest / "inputs" / "findings.json"
    if not verify_only:
        body = [f'<p>Secondary morphology after AI inspection of {len(notes)} sections. '
                f'{len(reviewed):,} section-local labels inspected, '
                f'{reviewed.decision.eq("exclude").sum():,} excluded. '
                'Uninspected labels carry their automatic decisions. Missed profiles are described in the notes '
                'and have no imputed measurements.</p><p>' + link(dest, root/"report.html", "Primary automatic report")
                + ' · ' + ' · '.join(link(dest,dest/k,k) for k in products) + '</p>']
        if he_sections is not None:
            body.insert(0, reviewed_he_html(dest, root, crops))
        if findings.is_file() and he_sections is None:
            body.extend(f"<p>{escape(item)}</p>" for item in json.loads(findings.read_text()))
        for (stain, path), table, local, note in zip(crops, tables, decisions, notes):
            sub = folder(dest, stain, path)
            if stain == "H&E" and he_sections is not None:
                body.append('<p>' + link(dest, notes_path(root, stain, path),
                            f"Previous signed notes · {short_id(path)}") + '</p>')
                continue
            body.append(f'<h2>{escape(stain)} · {escape(short_id(path))}</h2><p>{len(table):,} retained · '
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
    if he_sections is not None:
        proof["he_sections_sha256"] = {name: digest(dest/"images/HE"/name/"review.json") for name in he_sections}
        proof["small_review_sha256"] = {str(p.relative_to(dest)): digest(p) for p in (dest/"small_profiles").rglob("*")
                                        if p.is_file() and p.suffix != ".lock"}
    if verify_only:
        if json.loads((dest/"verification.json").read_text()) != proof:
            raise ValueError("Archived review or primary checksums differ")
    else:
        write_json(dest/"verification.json", proof)


def finish(root, crops, action):
    with (root / ".publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        he_sections = None
        if (root/"reviewed/small_profiles/frozen/manifest.json").is_file():
            from atpase.he_review_publication import reconcile
            he_sections = reconcile(root, verify_only=action == "verify" or (root/"verification.json").is_file())
        if action == "review":
            inventory = pd.read_csv(root/"sections.csv")
            published = json.loads((root/"verification.json").read_text())
            if primary_hashes(root, crops) != published["primary_sha256"]:
                raise ValueError("Primary publication has changed since verification")
            apply_reviews(root, crops, inventory, verify_only=False, he_sections=he_sections)
            return
        verify_primary = action == "verify" or (root / "verification.json").is_file()
        fibers, inventory = verify_automatic(root, crops)
        sections, people, groups = summaries(fibers, inventory)
        np.testing.assert_array_equal(sections.n_fibers, inventory.automatic)
        products = {"fibers.csv": fibers, "sections.csv": sections,
                    "specimens.csv": people, "cohort.csv": groups}
        if not verify_primary:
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
                (stage/"report.html").write_text(write_primary_report(root,crops,inventory,groups))
                for p in sorted(stage.iterdir(), key=lambda p: p.name == "report.html"):
                    p.replace(root/p.name)
        for name, df in products.items():
            pd.testing.assert_frame_equal(pd.read_csv(root/name, float_precision="round_trip"),
                                          df.reset_index(drop=True), check_exact=True)
        verify_links(root/"report.html")
        proof = {"verified_sections": len(crops), "automatic_fibers": len(fibers),
                 "primary_sha256": primary_hashes(root, crops)}
        if verify_primary:
            if json.loads((root/"verification.json").read_text()) != proof:
                raise ValueError("Primary publication verification differs")
        else:
            write_json(root/"verification.json", proof)
        if (root/"reviewed"/"verification.json").exists():
            apply_reviews(root, crops, inventory, verify_only=True, he_sections=he_sections)
        elif (action == "run" or he_sections is not None) and all(notes_path(root,s,p).exists() for s,p in crops):
            apply_reviews(root, crops, inventory, verify_only=False, he_sections=he_sections)
