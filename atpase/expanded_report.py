"""Publish the C4–C6 study guide and compare the two pooled analysis rosters."""

from html import escape
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from atpase.config import activate, load_config, study_path
from atpase.expanded import LAYOUTS, ORIGINAL, PEOPLE, RUN
from atpase.sam_publication import link
from atpase.storage import digest, verify_links, write_json
from hierarchical_bayes.cohort import read_analysis
from hierarchical_bayes.figures import annotation, contrast_parts

PREVIOUS = ORIGINAL.path("results") / "main/Cellpose_SAM_Fast_Myo_hierarchical_bayes_subset_c2ff767025fd"


def anchor(path, title):
    return link(RUN, path, title)


def img(path, title):
    src = quote(path.relative_to(RUN).as_posix())
    return f'<a href="{src}"><img loading="lazy" src="{src}" alt="{escape(title)}"></a>'


def comparison(out):
    def results(root):
        rows = {}
        for r in pd.read_csv(root / "contrasts.csv", float_precision="round_trip").to_dict("records"):
            label = "Area" if r["metric"] == "area_um2" else "Minimum Feret"
            title = r["contrast"].replace("_", " ")
            rows[label + " · " + title] = annotation(r)
        for r in pd.read_csv(root / "he_nuclear/contrasts.csv", float_precision="round_trip").itertuples():
            unit, digits = ("", 3) if r.model == "radial" else (" pp", 1)
            parts = contrast_parts(
                r.median, r.low, r.high, 100 * max(r.probability, 1 - r.probability), unit, digits
            )
            rows[r.outcome] = "  ".join(parts)
        return rows

    before, after = results(PREVIOUS), results(out)
    if len(before) != 19 or before.keys() != after.keys():
        raise ValueError("Pooled endpoints differ")
    return (
        pd.DataFrame({"Previous · C2 and C3": before, "Expanded · C2 through C6": after})
        .rename_axis("Outcome")
        .reset_index()
    )


def diagnostics(out, ratio, age):
    rows = []
    for name, file in [
        ("Morphology", out / "sampling_attempts.csv"),
        ("Nuclear position", out / "he_nuclear/sampling_attempts.csv"),
        ("Log ratio", ratio / "attempts.csv"),
        ("Age matched", age / "diagnostics.csv"),
    ]:
        fits = pd.read_csv(file)
        if "pair" not in fits:
            fits = fits.sort_values("attempt").drop_duplicates(["metric", "mode"], keep="last")
        rows.append(
            {
                "Models": name,
                "Fits": len(fits),
                "Max R-hat": f"{fits.max_rhat.max():.4f}",
                "Min bulk ESS": int(fits.min_bulk_ess.min()),
                "Min tail ESS": int(fits.min_tail_ess.min()),
                "Min BFMI": f"{fits.min_bfmi.min():.3f}",
                "Divergences": fits.divergences.sum(),
                "Depth hits": fits.depth_hits.sum(),
            }
        )
    return pd.DataFrame(rows)


def table(frame, name):
    frame.to_csv(RUN / name, index=False)
    return '<div class="scroll">' + frame.to_html(index=False, border=0) + "</div>"


def report():
    activate(load_config(RUN / "config.yaml"))
    sam = study_path("cellpose_analysis")
    he = study_path("he_nuclear_internalization")
    typing = study_path("sam_typing")
    age = study_path("age_matched")
    out, ratio = [read_analysis(RUN / k).output for k in ("bayes.yaml", "sensitivity.yaml")]
    nuclear = out / "he_nuclear"
    reports = [
        (
            sam / "reviewed/report.html",
            "Reviewed H&E overviews",
            "All 44 H&E sections, visual exclusions and signed decisions",
        ),
        (
            RUN / "stain_qc/report.html",
            "Fast Myo staining and classification QC",
            "RGB distributions, blinded readings, segmentation and sensitivity",
        ),
        (
            out / "report.html",
            "Pooled morphology",
            "Area, minimum Feret diameter, fiber types and section differences",
        ),
        (
            nuclear / "report.html",
            "Pooled nuclear position",
            "Central and internalized prevalence, radial ratios and sensitivity",
        ),
        (age / "report.html", "Age-matched comparisons", "P3–C3, P1–C2 and P2–C2 · 21 models and 27 contrasts"),
        (
            he / "publication/report.html",
            "Nuclear audit",
            "Registered defect masks, overlap measurements and anonymous visual checks",
        ),
        (typing / "overviews/index.html", "Fast Myo maps", "22 sections with type outlines and filled masks"),
        (he / "overviews/index.html", "H&E maps", "44 sections with position categories and radial measurements"),
        (
            sam / "report.html",
            "Cellpose-SAM analysis",
            "All 66 automatic masks, calibration, sparse labels and section summaries",
        ),
    ]
    cards = "".join(f"<article>{anchor(p, title)}<p>{text}</p></article>" for p, title, text in reports)
    previews = []
    for person in PEOPLE:
        # Choose the first reviewed tissue in slide order, independent of file order.
        candidates = [p for p in (sam / "reviewed/images/HE").glob(person + " *") if p.is_dir()]
        folder = min(candidates, key=lambda p: tuple(map(int, p.name.split("__")[-1].split("_")[::-1])))
        previews.append(
            "<figure>"
            + img(folder / "overview.jpg", person + " reviewed H&E overview")
            + f"<figcaption>{person} · {PEOPLE[person][0]} · {PEOPLE[person][1]} years</figcaption></figure>"
        )
    links = [
        (RUN / k, k)
        for k in (
            "sources.json",
            "config.yaml",
            "bayes.yaml",
            "sensitivity.yaml",
            "ratio.yaml",
            "age.yaml",
            "original.yaml",
            "detector/detector/freeze.json",
            "input_check.json",
            "crop_check.json",
        )
    ]
    links.extend(
        [
            (sam / "verification.json", "SAM verification"),
            (sam / "reviewed/verification.json", "Review hashes"),
            (he / "verification.json", "H&E verification"),
            (RUN / "stain_qc/verification.json", "Color QC hashes"),
            (RUN / "original_replay/report.html", "Staged original replay"),
            (RUN / "original_replay/reviewed/report.html", "Original review replay"),
            (PREVIOUS / "report.html", "Previous morphology"),
            (PREVIOUS / "he_nuclear/report.html", "Previous H&E"),
        ]
    )
    layouts = "".join(
        "<figure>"
        + img(RUN / "layouts" / (stem + "_reviewed.png"), stem)
        + f"<figcaption>{escape(stem)}</figcaption></figure>"
        for stem in LAYOUTS
    )
    source_links = " · ".join(anchor(p, title) for p, title in links)
    source_files = [
        Path(__file__).with_name(k + ".py")
        for k in (
            "expanded",
            "expanded_run",
            "expanded_review",
            "expanded_nuclei",
            "stain_qc",
            "stain_report",
            "expanded_report",
        )
    ]
    source_files += [Path(__file__).resolve().parents[1] / "hierarchical_bayes/expanded_outcomes.py"]
    write_json(RUN / "methods.json", {p.name: digest(p) for p in source_files})
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ASCC3 · Expanded biopsy study</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#16344a;background:#f6f9fa;font:16px/1.53 system-ui,sans-serif}}
main{{margin:auto;max-width:1180px;padding:2rem clamp(1rem,4vw,3rem) 4rem}}h1,h2,h3{{line-height:1.2}}
h1{{font:600 clamp(2.2rem,4vw,3.8rem)/1.12 Georgia,serif;margin:.5rem 0 1rem}}h2{{margin:2.3rem 0 .65rem}}
header{{border-top:5px solid #087c78;padding-top:1.4rem}}header b{{color:#08685f;letter-spacing:.1em;font-size:.84rem}}
a{{color:#006763;text-underline-offset:.2em}}p{{max-width:95ch}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(285px,100%),1fr));gap:1rem}}
article,figure{{background:white;border:1px solid #d6e2e4;padding:1rem;margin:0;border-radius:8px}}
figure img{{display:block;width:100%;height:173px;object-fit:contain}}figcaption{{text-align:center;font-size:.88rem;margin-top:.5rem}}
article a{{font-weight:650;font-size:1.1rem}}article p{{font-size:.92rem;color:#435b6c;margin:.5rem 0 0}}
aside{{border-left:4px solid #a95026;background:#fff2e5;color:#613419;padding:.9rem 1.3rem;margin:1.2rem 0}}
.scroll{{overflow-x:auto;background:white}}table{{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}}
th,td{{padding:.55rem .8rem;text-align:left;border-bottom:1px solid #d6e2e4;white-space:nowrap}}th{{background:#16344a;color:white}}td:last-child{{background:#edf7f4}}
summary{{cursor:pointer;font-weight:600;margin:1rem 0}}footer{{border-top:1px solid #bacbd0;margin-top:1.8rem;font-size:.9rem;overflow-wrap:anywhere}}
</style><main><header><b>ASCC3 &nbsp; / &nbsp; 14 DEC 2026</b><h1>Muscle biopsy analysis with C4–C6</h1>
<p>Four patients (P1, P2, P3 and P10) and five controls (C2–C6) enter the pooled comparison. C1 remains in the verified inventory.
The same three age-matched comparisons use the original participants.</p></header>
<h2>{anchor(sam / "reviewed/report.html", "Reviewed H&E overviews")}</h2>
<p>First tissue from each new biopsy. Cyan marks retained profiles and orange marks exclusions.</p>
<div class="grid">{"".join(previews)}</div>
<aside><strong>Interpretation limits.</strong> All 45 C4 Fast Myo profiles are unresolved, and just three H&E profiles are evaluable.
Many small C5 Tissue-2 type 1 outlines follow nucleus-sized objects or gaps. In the new score-hidden H&E audit,
the reader agreed with 57 of 98 calls. Treat the results as exploratory, especially C5 type 1 morphology and the exact size of the nuclear differences.</aside>
<div class="grid">{cards}</div>
<h2>How the expanded comparison changes the estimates</h2>
<p>The all-fiber area estimate moves from +4.3% to −13.1%. Both 95% highest density intervals include zero.
The expanded minimum Feret estimate is −8.5%. Neither within-type patient–control difference nor the group-by-type interaction
excludes zero for either measurement. Adding controls changes the people, section quality and age distribution together.</p>
<p>The estimated patient excess in internalized prevalence rises from 16.5 to 19.8 percentage points.
The central prevalence difference moves from 6.4 to 6.1 points. These fitted contrasts describe this cohort.
Sections with evaluable outcomes contribute equally within each participant, and people contribute equally within groups.
C4 has substantial influence despite its very small sample. The intervals condition on the recorded masks and decisions.</p>
<p>Each entry gives Δ [95% HDI] and probability of direction (pd). An asterisk marks intervals excluding zero.
Morphology shows percent change. Within-type comparisons use controls as the reference. The interaction compares the two group ratios.
H&E uses percentage points (pp) or the difference in minimum radial ratio.</p>
{table(comparison(out), "comparison.csv")}
<p>{anchor(RUN / "comparison.csv", "Download all comparisons")} · {anchor(PREVIOUS / "report.html", "Open previous C2/C3 report")}</p>
<h2>Which profiles contribute</h2>
<p>The full inventory contains 120,021 Fast Myo and 124,944 automatic H&E profiles. The original 110,870 and 89,591 measurements
remain intact. After removing C1, 77,902 patient and 37,163 control profiles enter the all-fiber models.
Of 115,065 total profiles, 107,486 have resolved types and 7,579 retain their unresolved reasons.
Four controls contribute to within-type estimates. The combined type 1 versus type 2 estimate uses the roster weights of four patients and five controls.</p>
<p>Of 42 selected H&E sections, 38 have evaluable profiles. Four C4 sections have no observations for the prevalence likelihoods.
With strict cutoffs, 16,002 of 80,431 profiles have a minimum radial ratio below 0.75 and 3,342 of 77,764 fall below 0.25.
The radial analysis uses 68,753 complete scored profiles. The per-overlap archive retains its original inclusive scoring convention.
No individual fibers were matched across stains.</p>
<h2>Stain and measurement uncertainty</h2>
<p>The new controls have a different staining appearance and may reflect a batch effect. Their color, age, tissue quality and participant effects cannot be separated.
Local Fast Myo brightness defines fast-myosin type 1 (lighter) and type 2 (darker). No ATPase types were inferred.
The log-ratio analysis moved the typed group contrasts by at most 1.46 percentage points, but it changed which profiles were resolved.
C5 has 43.1% unresolved and an anomalous cluster of tiny light profiles. C6 is brighter and has 5.3% unresolved.
C4 includes clear spaces and sparse tissue. The automatic all-fiber estimates remain sensitive to these segmentation problems.</p>
<p>New reviews used AI inspection of anonymous paired fields and reduced contact sheets with native evidence retained.
The small-profile review preserved the original 5,323 decisions and added 16,302 readings. In the nuclear audit,
9 of 24 new near-threshold calls agreed. Of 35 new examples scored as internalized by the radial rule, 6 were read as internalized,
13 as peripheral and 16 as unresolved. Folds, dark deposits, irregular borders and tiny intersections complicate interpretation.
Sampling deliberately enriched difficult cases, so these fractions do not estimate population accuracy.
Independent histological review is warranted before biological interpretation.</p>
<h2>Sampling and predictive checks</h2>
{table(diagnostics(out, ratio, age), "diagnostics.csv")}
<p>Selected fits passed the configured diagnostics. Trace and rank plots show overlapping chains without sustained separation.
Central prevalence has the lowest effective sample sizes and energy mixing. The longer morphology and radial runs still
show predictive discrepancies. Replications smooth the sharp patient peak and the two control modes. In C5 the observed
10th percentile of type 1 area was 30 µm² against a replicated median of 143 µm².</p>
<p>Of 100 primary morphology tail checks, 94 fell outside the 95% predictive intervals. The log ratio missed 63 of 64.
All 38 section prevalence checks were covered at each cutoff, but the radial model missed 14 of 18 tail checks and 8 of 9 medians.
The age-matched radial models missed 16 of 18 quantiles. The paired morphology checks also show sharper observed peaks,
including in P3 and C2. These mismatches limit distributional interpretation even with good chain mixing.</p>
<details><summary>Reviewed layouts and processing decisions</summary>
<p>Only C5 HE_2 was included. HE_1 and seven hash-matched duplicate scans were excluded.
The reviewed layout retains four previously missed C4 H&E regions and separates three adjacent C5 Fast Myo cuts.
Each 32 × 32 native pixel block belongs to at most one section. Unowned crop padding is white. Tissue numbers follow
level-0 origin in y then x order. Frozen StarDist processing omitted three zero-contrast padding tiles after checking
that the tile and halo contained no accepted fiber pixels. Detector tuning evidence comes from the original study.</p>
<div class="grid">{layouts}</div></details>
<footer><h3>Provenance and archived comparisons</h3><p>{source_links} · {anchor(RUN / "methods.json", "Method hashes")} · {anchor(RUN / "diagnostics.csv", "Selected fit diagnostics")}</p></footer>
</main></html>"""
    index = RUN / "index.html"
    index.write_text(html)
    verify_links(index)
    print(index)


if __name__ == "__main__":
    report()
