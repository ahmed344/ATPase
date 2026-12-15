"""Publish paired color QC, blinded calls and posterior sensitivity for Fast Myo."""

from html import escape
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atpase.config import activate, load_config, study_path
from atpase.expanded import PEOPLE, RUN
from atpase.sam_inputs import verify_hash
from atpase.sam_publication import document, link
from atpase.stain_qc import KEY, ROOT, paired
from atpase.storage import digest, verify_links, write_json
from atpase.tissues import tissue_names, tissue_order
from experiments.he_nuclei.fields import read_json

ORDER = ["type_1", "type_2", "unresolved"]
COLORS = {
    "Original patients": "#913837",
    "C1": "#65747f",
    "C2": "#437cae",
    "C3": "#252e63",
    "C4": "#137f75",
    "C5": "#a25600",
    "C6": "#933b79",
}


def tab(df):
    return (
        '<div class="scroll">'
        + df.to_html(index=False, border=0, na_rep="—", float_format=lambda x: f"{x:,.3f}")
        + "</div>"
    )


def anchor(path, title):
    return link(ROOT, path, title)


def img(path, title):
    rel = quote(path.relative_to(ROOT).as_posix())
    return f'<a href="{rel}"><img loading="lazy" src="{rel}" alt="{escape(title)}"></a>'


def cross(left, right):
    return pd.crosstab(left, right).reindex(index=ORDER, columns=ORDER, fill_value=0)


def visual(a, b):
    keys = pd.read_csv(ROOT / "blind/key.csv")
    if not keys.id.is_unique or keys.duplicated(KEY).any():
        raise ValueError("Repeated visual sample")
    readings = "".join((RUN / "readings/color.txt").read_text().split())
    keys["visual"] = [{"l": "type_1", "d": "type_2", "u": "unresolved"}[k] for k in readings]
    for row in keys.itertuples():
        verify_hash(ROOT / "blind" / f"{row.id:03d}.png", row.sha256)
    m = keys.merge(a, on=KEY, validate="one_to_one").merge(
        b[[*KEY, "fiber_type"]].rename(columns={"fiber_type": "ratio"}), on=KEY, validate="one_to_one"
    )
    sample = a[a.specimen.isin(["C2", "C3", *PEOPLE])]

    def counts(t):
        return t.groupby(["image_id", "fiber_type"]).size()

    pd.testing.assert_series_equal(counts(m), counts(sample).clip(upper=3))
    m.to_csv(ROOT / "readings.csv", index=False)
    return m


def charts(a, b):
    stats = pd.DataFrame(
        {
            "Red": b.interior_r,
            "Green": b.interior_g,
            "Blue": b.interior_b,
            "Blue − red": a.interior_blue_minus_red_median,
            "Local threshold · B − R": a.local_threshold_blue_minus_red,
            "Separation · B − R (SD)": a.separation_sd_64,
            "Log blue / red": b.interior_log_blue_red_median,
            "Local threshold · log ratio": b.local_threshold_log_blue_red,
            "Separation · log ratio (SD)": b.separation_sd_64,
            "Confidence · B − R": a.model_confidence,
            "Confidence · log ratio": b.model_confidence,
            "Brightness · mean RGB": b[["interior_r", "interior_b", "interior_g"]].mean(axis=1),
        }
    )
    frames = []
    for method, df in (("primary", a), ("log_ratio", b)):
        fields = [
            k
            for k in df
            if k.startswith(
                (
                    "interior_",
                    "local_threshold",
                    "threshold_",
                    "separation_",
                    "bic_gain_",
                    "n_neighbors_",
                    "p_type_",
                    "model_confidence",
                )
            )
        ]
        groups = df.groupby("image_id")[fields]
        values = groups.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).rename_axis(["image_id", "quantile"]).reset_index()
        frames.append(values.assign(method=method))
        pd.crosstab(df.image_id, df.unresolved_reason).rename(columns={"": "resolved"}).to_csv(
            ROOT / f"{method}_reasons.csv"
        )
    pd.concat(frames, ignore_index=True).to_csv(ROOT / "quantiles.csv", index=False)
    fig, axes = plt.subplots(4, 3, figsize=(13, 11))
    groups = a.specimen.where(~a.specimen.str.startswith("P"), "Original patients")
    for col, ax in zip(stats, axes.flat):
        for who, color in COLORS.items():
            v = np.sort(stats.loc[groups.eq(who), col].dropna())
            if not len(v):
                continue
            idx = np.unique(np.linspace(0, len(v) - 1, min(450, len(v)), dtype=int))
            ax.step(v[idx], (idx + 1) / len(v), where="post", label=who, color=color, lw=1.6)
        ax.set_title(col, loc="left", fontsize=12, fontweight="semibold")
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.5, alpha=0.4)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=1.8)
    fig.savefig(ROOT / "distributions.png", dpi=140)
    plt.close(fig)


def summary(a, b, records):
    names = tissue_names(records)

    def median(values):
        return values.median() if values.notna().any() else np.nan

    entries = []
    for ident in sorted(records, key=tissue_order):
        p, r = [d.loc[d.image_id.eq(ident)] for d in (a, b)]
        both = p.fiber_type.ne("unresolved") & r.fiber_type.ne("unresolved")
        change = p.fiber_type.ne(r.fiber_type)
        entries.append(
            {
                "image_id": ident,
                "person": ident.split()[0],
                "tissue": names[ident],
                "profiles": len(p),
                "type_1": p.fiber_type.eq("type_1").sum(),
                "type_2": p.fiber_type.eq("type_2").sum(),
                "unresolved": p.fiber_type.eq("unresolved").sum(),
                "ratio_unresolved": r.fiber_type.eq("unresolved").sum(),
                "changed": change.sum(),
                "both_resolved": both.sum(),
                "reversed": (change & both).sum(),
                "median_r": median(r.interior_r),
                "median_g": median(r.interior_g),
                "median_b": median(r.interior_b),
                "median_score": median(p.interior_blue_minus_red_median),
                "threshold": median(p.local_threshold_blue_minus_red),
                "separation": median(p.separation_sd_64),
                "confidence": median(p.model_confidence),
            }
        )
    out = pd.DataFrame(entries)
    out.to_csv(ROOT / "sections.csv", index=False)
    people = out.groupby("person")[
        ["profiles", "type_1", "type_2", "unresolved", "ratio_unresolved", "changed", "both_resolved", "reversed"]
    ].sum()
    for col in ("unresolved", "ratio_unresolved", "changed"):
        people[col + " %"] = 100 * people[col] / people.profiles
    people.to_csv(ROOT / "people.csv")
    return out, people


def prepare():
    activate(load_config(RUN / "config.yaml"))
    a, b, records = paired()
    readings = visual(a, b)
    charts(a, b)
    sections, people = summary(a, b, records)
    pd.crosstab([a.image_id, a.fiber_type], b.fiber_type).to_csv(ROOT / "agreement.csv")
    return a, b, readings, sections, people


def sensitivity(primary, ratio):
    import arviz as az

    from hierarchical_bayes.cohort import METRICS
    from hierarchical_bayes.figures import annotation
    from hierarchical_bayes.report import selected_attempts, summarize

    selected, _ = selected_attempts(primary)
    alt = pd.read_csv(ratio.output / "contrasts.csv", float_precision="round_trip")
    output = []
    for metric, (title, _) in METRICS.items():
        fit = selected[metric, "typed"]
        verify_hash(primary.output / fit["trace"], fit["trace_sha256"])
        data = az.from_netcdf(primary.output / fit["trace"])
        rows = summarize(data.posterior, metric, "typed", primary.people_per_group)
        data.close()
        for row in rows:
            key = row["contrast"]
            (other,) = alt[alt.metric.eq(metric) & alt.contrast.eq(key)].to_dict("records")
            output.append(
                {
                    "Measurement": title,
                    "Contrast": key.replace("_", " "),
                    "Primary": annotation(row),
                    "Log": annotation(other),
                    "shift": other["change_pct"] - row["change_pct"],
                }
            )
    table = pd.DataFrame(output).rename(columns={"Log": "Log ratio", "shift": "Shift (pp)"})
    table.to_csv(ROOT / "sensitivity_comparison.csv", index=False)
    return table


def sensitivity_diagnostics(ratio):
    import arviz as az

    from hierarchical_bayes import diagnostic_plots as plots
    from hierarchical_bayes.cohort import METRICS
    from hierarchical_bayes.report import predictive_summary, summarize

    parts = ["<h3>Log-ratio refit diagnostics</h3>"]
    directory = ratio.output / "diagnostics"
    estimates = []
    for metric, (title, _) in METRICS.items():
        fit = read_json(max((ratio.output / "fits" / f"{metric}_typed").glob("attempt_*.json")))
        trace = ratio.output / fit["trace"]
        verify_hash(trace, fit["trace_sha256"])
        data = az.from_netcdf(trace)
        stats = pd.read_csv(trace.with_name(trace.stem + "_diagnostics.csv"), index_col="parameter")
        rows, hist, edges = predictive_summary(ratio, data.posterior, metric, "typed", distributions=True)
        checks = pd.DataFrame(rows)
        estimates.extend(summarize(data.posterior, metric, "typed", ratio.people_per_group))
        paths = [
            plots.chains(data, metric, "typed", fit, stats, directory),
            plots.posterior_forest(data.posterior, metric, "typed", stats, ratio.config["diagnostics"], directory),
            plots.predictive_distributions(hist, edges, metric, "typed", directory),
            plots.predictive_quantiles(checks, metric, "typed", ratio.effective["specimens"], directory),
        ]
        data.close()
        tails = checks.loc[checks["quantile"] != 0.5]
        parts.append(
            f"<details><summary>{title} · maximum R-hat {fit['max_rhat']:.4f}, "
            f"minimum bulk / tail ESS {fit['min_bulk_ess']:.0f} / {fit['min_tail_ess']:.0f}, "
            f"{fit['divergences']} divergences</summary>"
            f"<p>Observed 10th or 90th percentiles fall outside 95% predictive intervals in "
            f"{(~tails.inside).sum()} of {len(tails)} checks.</p>"
        )
        parts.extend(img(p, p.stem) for p in paths)
        parts.append("</details>")
    pd.testing.assert_frame_equal(
        pd.DataFrame(estimates),
        pd.read_csv(ratio.output / "contrasts.csv", float_precision="round_trip"),
        check_exact=True,
    )
    return parts


def report():
    from hierarchical_bayes.cohort import read_analysis

    a, b, m, sections, people = prepare()
    primary, ratio = [read_analysis(RUN / k) for k in ("bayes.yaml", "sensitivity.yaml")]
    contrasts = sensitivity(primary, ratio)
    changed = a.fiber_type.ne(b.fiber_type)
    both = a.fiber_type.ne("unresolved") & b.fiber_type.ne("unresolved")
    flips = both & changed
    selected = ~a.specimen.eq("C1")
    body = [
        (
            '<nav><a href="#review">Blinded readings</a> · <a href="#sensitivity">Model sensitivity</a> · '
            '<a href="#fields">Section images</a></nav>'
        ),
        (
            "<h2>Interpretation</h2><p>Keep the local blue-minus-red calls as the primary analysis. "
            "Treat C5 Tissue-2 type 1 calls as unreliable. C4 has no resolved calls. C6 shows a strong local color split "
            "despite its brighter stain. All three new biopsies are controls, so batch, age, tissue quality and "
            "participant effects cannot be separated from these data alone.</p>"
        ),
        (
            "<p>Fast Myo is interpreted as fast myosin. Locally light profiles are type 1, locally dark profiles "
            "are type 2. Stain scores are measured on the registered RGB pyramid at level 2 within each eroded "
            "interior, reverting to the sampled profile if erosion removes it. No RGB correction, global cutoff "
            "or target type proportion was used. Both methods use the same fragment, 400 µm radius, 64 and 128 "
            "neighbor limits, minimum 32 neighbors, BIC gain ≥ 6, separation ≥ 2 SD, probability ≥ 0.90 and "
            "agreement across supported scales. The log score is the median pixel value of log((B+1)/(R+1)).</p>"
        ),
        (
            "<h2>Why C5 Tissue-2 is unreliable</h2>"
            "<p>Automatic type 1 profiles have a median area of 47.6 µm² here, compared with 3,803 and 4,282 µm² "
            "in the other two C5 sections. In this section 147 of 241 type 1 profiles fall below 100 µm². "
            "The log ratio also assigns type 1 to 145 of these. In a separate random sample of 24 small profiles, "
            "the outlines often follow purple, nucleus-sized objects between bundles, pale gaps and fragments. "
            "Whole transverse muscle borders are difficult to identify. These calls cannot establish selective "
            "atrophy or a reliable fiber-type proportion. Agreement between scores can preserve a segmentation error.</p>"
            "<p>The 100 µm² split was used only to investigate this finding after inspecting the fitted sections. "
            "The primary and sensitivity models retain the prespecified automatic mask eligibility.</p>"
        ),
        img(ROOT / "c5_examples.png", "C5 Tissue-2 small profiles outlined in turquoise"),
        anchor(ROOT / "c5_examples.csv", "Follow-up profiles"),
        " · ",
        anchor(ROOT / "c5_sizes.csv", "C5 size breakdown"),
        (
            "<h2>Staining by biopsy</h2><p>Median B − R was −13 for C2, −17 for C3, −29 for C5 and −43 for C6. "
            "Median brightness was 94, 64, 103 and 150 respectively on the 0–255 scale. C4’s apparent high "
            "brightness largely reflects clear spaces. Its 45 automatic profiles include 28 in an adipose-like "
            "region. All 45 lack enough neighbors. No profiles could be sampled in C4 Tissue-2.</p>"
        ),
        img(ROOT / "distributions.png", "Cumulative distributions by participant"),
        (
            "<p>Each curve shows the percentage of profiles at or below each value. Original patients are pooled "
            "for display. Separation uses the 64-neighbor fit. Threshold and confidence curves use finite selected "
            "fits, including borderline profiles. Confidence describes the local mixture fit and cannot establish "
            "that the segmented object is a whole muscle fiber.</p>"
        ),
        anchor(ROOT / "quantiles.csv", "Section distributions across both neighborhood sizes"),
        "<h2>Agreement and unresolved profiles</h2>",
        (
            f"<p>The methods agree on {(~changed).sum():,} of {len(a):,} profiles including unresolved calls "
            f"({100 * (~changed).mean():.2f}%). Of {both.sum():,} resolved by both, {flips.sum():,} change type. "
            f"In the selected comparison {int((selected & flips).sum()):,} profiles change type and "
            f"{int((selected & changed & ~flips).sum()):,} move into or out of the unresolved category. "
            "C1 is listed here for inventory checks only.</p>"
        ),
        tab(people.reset_index()),
        "<p>Rows below give the primary call and columns give the log-ratio call.</p>",
        tab(cross(a.fiber_type, b.fiber_type).rename_axis("Primary").reset_index()),
        (
            "<p>C5 has 1,411 sparse and 250 weakly separated profiles among its 1,680 unresolved calls. C6 has "
            "205 sparse and 69 weakly separated among 278. In C2, the log ratio raises the unresolved rate from "
            "4.4% to 20.8%. In P1 the rate drops from 15.3% to 0.7%. The sensitivity estimate therefore reflects "
            "a different set of contributing fibers as well as direct type reversals.</p>"
        ),
        "<p>"
        + " · ".join(
            anchor(ROOT / name, title)
            for name, title in [
                ("sections.csv", "Section metrics"),
                ("people.csv", "Participant counts"),
                ("agreement.csv", "Section cross-tabs"),
                ("primary_reasons.csv", "Primary reasons"),
                ("log_ratio_reasons.csv", "Log-ratio reasons"),
                ("log_ratio/typed_fibers.csv", "Log-ratio calls"),
            ]
        )
        + " · "
        + anchor(study_path("sam_typing") / "typed_fibers.csv", "Primary calls")
        + "</p>",
        '<h2 id="review">Blinded visual readings</h2>',
        (
            "<p>Up to three profiles per available primary class were sampled per C2–C6 section. Shuffled fields "
            "showed the target in turquoise with neighbors, hiding the biopsy and both classifier calls. The AI "
            "reader left 42 of 96 unresolved, including 17 of 18 in C3 where many targets were tiny or very dark. "
            "Each method agreed on all 37 profiles resolved by both reader and method. Including unresolved as a "
            "third category, the primary method agreed on 56 of 96 and the log ratio on 53 of 96. This small, "
            "stratified sample has no independent histological reference and cannot estimate clinical accuracy.</p>"
        ),
    ]
    for key, label in (("fiber_type", "Primary"), ("ratio", "Log ratio")):
        body.extend(
            [
                f"<h3>{label} calls by visual reading</h3>",
                tab(cross(m.visual, m[key]).rename_axis("Visual").reset_index()),
            ]
        )
    body.extend(
        [
            anchor(ROOT / "readings.csv", "Blinded decisions with image hashes"),
            '<details><summary>All sampled fields in reading order</summary><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr))">',
        ]
    )
    for row in m.itertuples():
        body.append(
            f"<figure>{img(ROOT / 'blind' / f'{row.id:03d}.png', 'Paired context')}<figcaption>"
            f"{row.id} · {row.specimen} · {row.visual}</figcaption></figure>"
        )
    body.extend(
        [
            "</div></details><h3>Why calls reversed</h3>",
            (
                "<p>All 35 direct reversals on new tissue and seven examples from each original participant "
                "are shown below. Numbers give the primary then log-ratio type. In C5, 22 of 27 move from type 2 "
                "to type 1. Several targets are longitudinal bands, empty slits or specks. C6 includes dark folds "
                "and torn edges. Among patients, 1,197 of 1,378 reversals move from type 2 to type 1. Many fall "
                "in regions where brightness varies across neighbors. Dividing by red changes the ordering of "
                "colors and can change which local fits pass the separation tests. High fit confidence alone "
                "does not resolve these discrepancies. Preserve both scores and the original eligibility rules.</p>"
            ),
            img(ROOT / "discordant/fields.png", "Disagreement fields"),
            anchor(ROOT / "discordant/all.csv", "All direct reversals"),
            " · ",
            anchor(ROOT / "discordant/key.csv", "Displayed examples"),
            '<h2 id="sensitivity">Typed morphology sensitivity</h2>',
            (
                f"<p>The refits include {primary.fibers.fiber_type.ne('unresolved').sum():,} primary and "
                f"{ratio.fibers.fiber_type.ne('unresolved').sum():,} log-ratio calls. Each cell gives Δ [95% HDI] "
                "and probability of direction (pd). An asterisk marks intervals excluding zero. Shift is the "
                "log-ratio estimate minus the primary estimate in percentage points. The all-fiber models are "
                "independent of color calls. C4 contributes no resolved profiles. The largest change in a typed patient–control contrast was 1.46 percentage points for type 2 minimum Feret diameter. All typed group and interaction intervals span zero under both methods.</p>"
            ),
            tab(contrasts),
        ]
    )
    body.extend(sensitivity_diagnostics(ratio))
    for name in ("attempts.csv", "predictive.csv", "contrasts.csv"):
        body.append(anchor(ratio.output / name, name) + " · ")
    for path in sorted(ratio.output.glob("fits/*/attempt_*.nc")):
        body.append(anchor(path, path.parent.name + " " + path.stem) + " · ")
    body.extend(
        [
            (
                '<h2 id="fields">Section images</h2><p>Full-section maps compare the registered stain with '
                "primary and log-ratio calls. Rows of detail views center on the nearest profile to the 90th, "
                "50th and 10th brightness percentiles, or tissue alone for an empty section. Cyan and amber "
                "mark accepted and excluded outlines in the segmentation view. In type maps, turquoise means "
                "type 1, orange type 2 and gray unresolved.</p>"
            ),
            (
                "<p>Several C4 muscle edges are excluded and clear spaces accepted. In C5, long oblique bands "
                "are missed, joined or cut across, including at the frame edges. C6 has more coherent transverse "
                "outlines, with omissions near pale torn areas. C2 and C3 also show edge losses and unoutlined "
                "profiles. No section has been relabeled to correct the type balance.</p>"
            ),
        ]
    )
    for row in sections.itertuples():
        folder = ROOT / "plates" / row.image_id
        for name, sha in read_json(folder / "manifest.json")["sha256"].items():
            verify_hash(folder / name, sha)
        title = f"{row.person} · {row.tissue} · {row.profiles:,} profiles · {row.unresolved:,} unresolved"
        body.append(
            f"<details{' open' if row.person in PEOPLE else ''}><summary>{escape(title)}</summary>"
            + img(folder / "maps.jpg", title)
            + img(folder / "fields.jpg", title)
            + "</details>"
        )
    page = ROOT / "report.html"
    page.write_text(document("Fast Myo staining and classification QC", "".join(body)))
    verify_links(page)
    write_json(
        ROOT / "verification.json",
        {
            str(p.relative_to(ROOT)): digest(p)
            for p in ROOT.rglob("*")
            if p.is_file() and p.suffix in (".html", ".csv", ".jpg", ".png", ".nc")
        },
    )


if __name__ == "__main__":
    report()
