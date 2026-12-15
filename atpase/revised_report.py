"""Publish the pooled study guide and selected-cohort staining sensitivity report."""

import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from atpase.config import load_config
from atpase.expanded_report import PREVIOUS, comparison, diagnostics
from atpase.revised import ARCHIVE, ROSTER, RUN, SNAPSHOT, method_hashes
from atpase.sam_inputs import verified_csv, verify_hash
from atpase.sam_publication import document, link
from atpase.storage import verify_links, write_json
from atpase.tissues import tissue_names, tissue_order
from hierarchical_bayes.cohort import METRICS, read_analysis
from hierarchical_bayes.figures import annotation, plt, save_figure
from hierarchical_bayes.stain_sensitivity import attempts

QC = RUN / "stain_qc"


def table(frame, path):
    frame.to_csv(path, index=False)
    return '<div class="scroll">' + frame.to_html(index=False, border=0, float_format="{:,.2f}".format) + "</div>"


def image(root, path, title):
    src = quote(os.path.relpath(path, root))
    return f'<a href="{src}"><img loading="lazy" src="{src}" alt="{title}"></a>'


def publish(page, title, body):
    tmp = page.with_suffix(".tmp")
    tmp.write_text(document(title, body))
    tmp.replace(page)


def selected_calls(primary, ratio):
    """Align the two assignments by section and sparse label before comparing them."""
    keys = ["image_id", "label"]
    frames = []
    for analysis, score, name in [
        (primary, "blue_minus_red", "primary"),
        (ratio, "log_blue_red", "ratio"),
    ]:
        if analysis.config["participants"] != ROSTER:
            raise ValueError("Unexpected participant selection")
        frame = analysis.fibers.set_index(keys, verify_integrity=True)
        cols = [f"interior_{score}_median", f"local_threshold_{score}", "model_confidence", "separation_sd_64"]
        if analysis is ratio:
            cols.extend(["interior_r", "interior_g", "interior_b"])
        calls = verified_csv(Path(analysis.effective["typing"]) / "typed_fibers.csv",
                             analysis.effective["sha256"]["typed_fibers.csv"],
                             usecols=[*keys, "unresolved_reason", *cols])
        calls["unresolved_reason"] = calls.unresolved_reason.fillna("")
        joined = frame.join(calls.set_index(keys, verify_integrity=True), validate="one_to_one")
        frames.append(joined.rename(columns={"fiber_type": name, "unresolved_reason": name + "_reason",
                                             "model_confidence": name + "_confidence",
                                             "separation_sd_64": name + "_separation"}))
    a, b = frames
    common = ["person", "group", *METRICS]
    pd.testing.assert_frame_equal(a[common], b[common], check_exact=True)
    return a.join(b.drop(columns=common)).reset_index()


def stain_tables(calls):
    both = calls.primary.ne("unresolved") & calls.ratio.ne("unresolved")
    changed = calls.primary.ne(calls.ratio)
    rows = calls.assign(type_1=calls.primary.eq("type_1"), type_2=calls.primary.eq("type_2"),
                        unresolved=calls.primary.eq("unresolved"), ratio_unresolved=calls.ratio.eq("unresolved"),
                        changed=changed, both_resolved=both, reversed=both & changed, profiles=1)
    columns = ["profiles", "type_1", "type_2", "unresolved", "ratio_unresolved", "changed", "both_resolved", "reversed"]
    sections = rows.groupby(["person", "image_id"])[columns].sum().reset_index()
    people = sections.groupby("person")[columns].sum().reset_index()
    return sections, people


def distributions(calls, primary):
    fields = {
        "interior_r": "Red", "interior_g": "Green", "interior_b": "Blue",
        "interior_blue_minus_red_median": "Blue minus red", "local_threshold_blue_minus_red": "Primary threshold",
        "primary_separation": "Primary separation (SD)",
        "interior_log_blue_red_median": "Log blue-to-red ratio", "local_threshold_log_blue_red": "Log-ratio threshold",
        "ratio_separation": "Log-ratio separation (SD)", "primary_confidence": "Primary confidence",
        "ratio_confidence": "Log-ratio confidence", "brightness": "Mean RGB brightness",
    }
    calls = calls.assign(brightness=calls[["interior_r", "interior_g", "interior_b"]].mean(axis=1))
    fig, axes = plt.subplots(4, 3, figsize=(13, 12))
    for ax, (col, title) in zip(axes.flat, fields.items()):
        for person, color in primary.superplot_colors.items():
            values = np.sort(calls.loc[calls.person.eq(person), col].dropna())
            if not len(values):
                continue
            idx = np.unique(np.linspace(0, len(values) - 1, min(len(values), 600), dtype=int))
            ax.step(values[idx], (idx + 1) / len(values), where="post", label=person, color=color, lw=1.8)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_yticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .96), pad=1.5)
    save_figure(fig, QC, "distributions")


def review_evidence(calls):
    """Keep archived field identities, score readings only for the selected sections."""
    root = ARCHIVE / "stain_qc"
    proof = json.loads((root / "verification.json").read_text())
    ids = set(calls.image_id)

    def selected_rows(filename):
        frame = verified_csv(root / filename, proof[filename])
        selected = frame.loc[frame.image_id.isin(ids)]
        selected.to_csv(QC / filename, index=False)
        return selected

    selected_rows("quantiles.csv")
    selected = selected_rows("readings.csv")
    readings = selected.merge(calls[["image_id", "label", "primary", "ratio"]],
                              on=["image_id", "label"], validate="one_to_one", suffixes=("", "_check"))
    if (len(readings) != len(selected) or not readings.primary.equals(readings.fiber_type)
            or not readings.ratio.equals(readings.ratio_check)):
        raise ValueError("Archived fields disagree with selected calls")
    fields = []
    for row in readings.itertuples():
        path = root / "blind" / f"{row.id:03d}.png"
        verify_hash(path, row.sha256)
        fields.append(f'<figure>{image(QC, path, "Blinded field")}<figcaption>'
                      f'{row.id} · {row.specimen} · {row.visual}</figcaption></figure>')
    plates = []
    names = tissue_names(ids)
    for ident in sorted(ids, key=tissue_order):
        title = f"{ident.split()[0]} · {names[ident]}"
        pictures = []
        for kind in ("maps", "fields"):
            name = f"plates/{ident}/{kind}.jpg"
            verify_hash(root / name, proof[name])
            pictures.append(image(QC, root / name, title + " " + kind))
        plates.append(f"<details><summary>{title}</summary>{''.join(pictures)}</details>")
    return f"""<h2>Blinded readings and selected sections</h2>
<p>For C2, C3, C5 and C6 the original AI review sampled up to three profiles per primary class per section.
Of {len(readings)} fields, the reader left {readings.visual.eq("unresolved").sum()} unresolved.
Counting unresolved as a third category, the reader agreed with {readings.visual.eq(readings.primary).sum()}
primary and {readings.visual.eq(readings.ratio).sum()} log-ratio calls. These stratified readings have no
independent histological reference. <a href="readings.csv">Download decisions and image hashes</a>.</p>
<details><summary>Blinded fields in original reading order</summary>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr))">{''.join(fields)}</div></details>
<p>Section maps show the registered stain and assignments. Detail views show segmentation and typing in
bright, intermediate and dark fields. Turquoise marks type 1, orange type 2 and gray unresolved profiles.</p>
{''.join(plates)}"""


def sensitivity(primary, ratio):
    def typed(a):
        df = pd.read_csv(a.output / "contrasts.csv", float_precision="round_trip")
        return df.loc[df["mode"].eq("typed")].set_index(["metric", "contrast"], verify_integrity=True)

    a, b = typed(primary), typed(ratio)
    if len(a) != 12 or set(a.index) != set(b.index):
        raise ValueError("Incomplete stain contrasts")
    rows = []
    for (metric, contrast), first in a.iterrows():
        second = b.loc[metric, contrast]
        rows.append({"Measurement": METRICS[metric][0], "Contrast": contrast.replace("_", " "),
                     "Primary": annotation(first), "Log ratio": annotation(second),
                     "Shift (pp)": second.change_pct - first.change_pct})
    return pd.DataFrame(rows)


def stain_report(primary, ratio):
    calls = selected_calls(primary, ratio)
    sections, people = stain_tables(calls)
    sections.to_csv(QC / "sections.csv", index=False)
    for name in ("primary", "ratio"):
        reasons = calls[name + "_reason"].replace("", "resolved")
        pd.crosstab(calls.image_id, reasons).to_csv(QC / f"{name}_reasons.csv")
    distributions(calls, primary)
    comparisons = sensitivity(primary, ratio)
    within = comparisons.loc[comparisons.Contrast.isin(["type 1", "type 2"])]
    shift = within["Shift (pp)"].abs().max()
    cross = pd.crosstab(calls.primary, calls.ratio).rename_axis(columns=None).reset_index()
    checks = pd.read_csv(ratio.output / "predictive.csv")
    tails = checks.loc[checks["quantile"].ne(.5)]
    panels = []
    for metric, (title, _) in METRICS.items():
        fit = attempts(ratio, metric)[-1]
        trace = ratio.output / fit["trace"]
        charts = "".join(image(QC, ratio.output / f"diagnostics/{metric}_typed_{kind}.png", title + " " + kind)
                         for kind in ("chains", "forest", "distributions", "quantiles"))
        panels.append(f"""<details><summary>{title} · maximum R-hat {fit['max_rhat']:.4f},
minimum bulk and tail ESS {fit['min_bulk_ess']:.0f} and {fit['min_tail_ess']:.0f},
{fit['divergences']} divergences</summary>
<p>{link(QC, trace, "Posterior draws")} · {link(QC, trace.with_name(trace.stem + "_diagnostics.csv"), "Parameters")}</p>
{charts}</details>""")
    downloads = " · ".join(link(QC, ratio.output / name, name) for name in
                            ("contrasts.csv", "predictive.csv", "attempts.csv", "effective_config.json"))
    body = f"""<nav><a href="../index.html">Study overview</a> · {link(QC, primary.output / "report.html", "Morphology")}</nav>
<p>The two classifiers use the same {len(calls):,} Fast Myo masks and local neighborhoods.
The primary score is the median blue minus red intensity. The alternative uses the median pixel
log ratio log((B+1)/(R+1)). Locally light profiles are type 1 and dark profiles are type 2
under the fast-myosin interpretation. Unresolved profiles retain their reasons.</p>
<h2>How much the assignments change</h2>
<p>The primary score resolves {len(calls)-people.unresolved.sum():,} profiles and the log ratio resolves
{len(calls)-people.ratio_unresolved.sum():,}. The assignments differ for {people.changed.sum():,} profiles,
including {people.reversed.sum():,} direct reversals among {people.both_resolved.sum():,} resolved by both.
The matrix shows primary calls in rows and alternative calls in columns.</p>
{table(cross, QC / "agreement.csv")}
{table(people, QC / "people.csv")}
<p><a href="sections.csv">Section counts</a> · <a href="primary_reasons.csv">Primary reasons</a> ·
<a href="ratio_reasons.csv">Log-ratio reasons</a></p>
{image(QC, QC / "distributions.png", "Cumulative distributions of registered stain scores")}
<p>Curves give the percentage of each participant’s profiles at or below a value. Separation uses the
64-neighbor fit. Threshold and confidence curves include profiles with finite values.
<a href="quantiles.csv">Section quantiles for both neighborhood sizes</a>.</p>
<p>Staining, tissue quality and participant
differences can all affect the distributions. Many small type 1 outlines in C5 Tissue-2 follow nucleus-sized
objects or gaps. Changing the color score leaves those masks in place.</p>
<p>{link(QC, ARCHIVE / "stain_qc/c5_examples.png", "C5 examples")} ·
{link(QC, ARCHIVE / "stain_qc/report.html", "Archived full-inventory QC and blinded readings (earlier cohort)")}</p>
<h2>Effect on fitted contrasts</h2>
<p>Both refits use the same four patients and four controls. Each fit uses the profiles resolved by its
own classifier. The largest absolute shift in a within-type patient–control difference is {shift:.2f}
percentage points. Entries give the median change, 95% highest-density interval and probability of direction.
The shift subtracts the primary estimate from the alternative estimate.</p>
{table(comparisons, QC / "sensitivity_comparison.csv")}
<p><a href="sensitivity_comparison.csv">Download the comparison</a> · {downloads}</p>
<h2>Sampling and predictive checks</h2>
<p>After longer sampling, {int((~tails.inside).sum())} of {len(tails)} observed 10th or 90th
percentiles fell outside their 95% predictive intervals. The model smooths the peaks in the observed distributions.</p>
{''.join(panels)}
{review_evidence(calls)}"""
    publish(QC / "report.html", "Fast Myo staining and classification sensitivity", body)


def cohort_comparison(out):
    frame = comparison(out)
    frame.columns = ["Outcome", "Previous · C2 and C3", "Revised · C2, C3, C5 and C6"]
    return frame


def report():
    study = load_config(RUN / "config.yaml")
    primary, ratio = (read_analysis(RUN / name) for name in ("bayes.yaml", "sensitivity.yaml"))
    stain_report(primary, ratio)
    out = primary.output
    he = out / "he_nuclear"
    age = study.path("age_matched")
    sam = study.path("cellpose_analysis")
    audit = study.path("he_nuclear_internalization")
    comparison_table = cohort_comparison(out)
    sampling = diagnostics(out, ratio.output, age)
    morph = pd.read_csv(out / "contrasts.csv").set_index(["metric", "contrast"])
    nuclear = pd.read_csv(he / "contrasts.csv").set_index("model")
    coverage = primary.coverage
    observed = pd.read_csv(he / "section_counts.csv")
    central = pd.read_csv(he / "central_section_counts.csv")
    checks = pd.read_csv(out / "predictive_checks.csv")
    tails = checks.loc[checks["quantile"].ne(.5)]
    c5 = checks.loc[checks.person.eq("C5") & checks.stratum.eq("type_1") &
                    checks.metric.eq("area_um2") & checks["quantile"].eq(.1)].iloc[0]
    predictions = pd.read_csv(he / "predictive_checks.csv")
    radial = predictions.loc[predictions.model.eq("radial")]
    prev = predictions.loc[~predictions.model.eq("radial")]
    previews = []
    for person in ("C5", "C6"):
        sections = observed.loc[observed.participant.eq(person), "section"]
        first = sam / "reviewed/images/HE" / min(sections, key=tissue_order)
        previews.append("<figure>" + image(RUN, first / "overview.jpg", person + " reviewed H&amp;E") +
                        f"<figcaption>{person} · Tissue-1</figcaption></figure>")
    write_json(RUN / "methods.json", method_hashes())
    records = " · ".join(link(RUN, RUN / name, name) for name in
                          ("bayes.yaml", "config.yaml", "sensitivity.yaml", "ratio.yaml", "inputs.json", "methods.json"))
    body = f"""<style>main{{border-top:5px solid #06746c}}h1{{line-height:1.15}}h2{{margin:1.6em 0 .4em}}
nav a{{font-weight:600}}.reviews{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1em}}
.reviews img{{width:100%;height:190px;object-fit:contain}}figcaption{{text-align:center}}
aside{{padding:1em;border-left:4px solid #a85824;background:#fff3e8}}th{{text-align:left;background:#e8f4f3}}
td{{white-space:nowrap}}p{{max-width:95ch}}summary{{cursor:pointer}}</style>
<p>ASCC3 · 15 December 2026</p>
<p>Patients P1, P2, P3 and P10 are compared with controls C2, C3, C5 and C6.
C4 was excluded for insufficient biopsy quality. C1 remains excluded.
Both remain in the full imaging and quality-control archive.</p>
<nav>{link(RUN, sam / "reviewed/report.html", "Reviewed H&E overviews")} ·
{link(RUN, he / "report.html", "Nuclear position")} · {link(RUN, out / "report.html", "Morphology")} ·
<a href="stain_qc/report.html">Staining sensitivity</a> · {link(RUN, age / "report.html", "Age-matched comparisons")}</nav>
<div class="reviews">{''.join(previews)}</div>
<aside><strong>Interpretation limits.</strong> The results describe eight people. In C5 Tissue-2, many small
type 1 profiles follow nucleus-sized objects or gaps. The blinded reader agreed with 57 of the 98 additional
H&amp;E audit calls across the full inventory. The audit oversampled difficult fields.
Credible intervals condition on the recorded masks and decisions.</aside>
<h2>Patient–control differences</h2>
<p>The estimated differences in all-fiber area and minimum Feret diameter were
{morph.loc[("area_um2","all"),"change_pct"]:+.1f}% and {morph.loc[("min_feret_um","all"),"change_pct"]:+.1f}%.
Both 95% highest-density intervals include zero. Estimated internalization and central nucleation prevalence
were {nuclear.loc["prevalence_0.75","median"]:.1f} and {nuclear.loc["central_nucleation","median"]:.1f}
percentage points higher in patients. The nuclear contrasts average sections within people, then people within groups.</p>
<p>Each entry gives a posterior median, 95% highest-density interval and probability of direction (pd).
An asterisk marks intervals excluding zero. Morphology uses percent changes. The interaction compares
patient–control ratios between types. Nuclear prevalence uses percentage points (pp), and radial differences
use the minimum ratio. The earlier comparison uses the same patients and two controls.</p>
{table(comparison_table, RUN / "comparison.csv")}
<p><a href="comparison.csv">Download the comparison</a> · {link(RUN, PREVIOUS / "report.html", "Earlier C2/C3 analysis")}</p>
<h2>Which profiles contribute</h2>
<p>Across {len(coverage)} Fast Myo sections, {len(primary.fibers):,} profiles contribute to the all-fiber models,
including {coverage.unresolved.sum():,} unresolved calls. The typed models use {len(primary.fibers)-coverage.unresolved.sum():,}
resolved profiles. The combined type contrast gives the two groups equal weight.</p>
<p>Across {len(observed)} H&amp;E sections, {observed.positive.sum():,} of {observed.evaluable.sum():,} evaluable
profiles meet the strict internalization cutoff (&lt;0.75), and {central.positive.sum():,} of {central.evaluable.sum():,}
meet the central cutoff (&lt;0.25). The radial model uses {observed.complete_radial.sum():,} complete measurements.
No individual fibers were matched across stains.</p>
<p>The original age-matched comparisons of P3 with C3 and P1 and P2 with C2 retain their existing draws and figures.</p>
<h2>Sampling and predictive checks</h2>
{table(sampling, RUN / "diagnostics.csv")}
<p>The first three rows cover the 11 refits. The central nucleation model has the lowest effective sample sizes
and energy mixing. The contrast traces and rank plots show overlapping chains without sustained separation.</p>
<p>Even after longer runs, {int((~tails.inside).sum())} of {len(tails)} observed morphology tail quantiles
fell outside the 95% predictive intervals. The model smooths the sharp patient peak and the two control peaks.
For C5 type 1 area, the observed 10th percentile was {c5.observed:.0f} µm² and the replicated median was
{c5.predicted:.0f} µm². The prevalence intervals covered {prev.inside.sum()} of {len(prev)} section checks
across the four cutoffs. The radial model missed {int((~radial.inside).sum())} of {len(radial)} participant
quantiles. These discrepancies limit interpretation of the fitted distributions.</p>
<p><a href="diagnostics.csv">Download diagnostics</a> · {link(RUN, out / "predictive_checks.csv", "Morphology checks")}
· {link(RUN, he / "predictive_checks.csv", "Nuclear checks")}</p>
<h2>Provenance</h2><p>{records} · {link(RUN, SNAPSHOT, "Original metadata")} ·
{link(RUN, SNAPSHOT.with_suffix(".sha256"), "Original checksum")}</p>
<p>{link(RUN, sam / "report.html", "All masks and measurements")} ·
{link(RUN, audit / "publication/report.html", "Nuclear audit")} ·
{link(RUN, ARCHIVE / "index.html", "Archived 14 December study with its earlier roster")}</p>"""
    publish(RUN / "index.html", "Muscle biopsy morphology and nuclear position", body)
    # Both pages link to each other on a first publication.
    verify_links(QC / "report.html")
    verify_links(RUN / "index.html")
    print(RUN / "index.html")


if __name__ == "__main__":
    report()
