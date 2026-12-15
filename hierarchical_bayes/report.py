"""Reproduce the observed superplots, contrast summaries and model checks from saved draws."""
import html
import os
from urllib.parse import quote
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from .cohort import FITS, METRICS, TYPE_COMPARISONS, select_fibers
from .contrasts import STRATA, posterior_summaries, section_comparisons
from .figures import annotation, superplot
from .section_plots import section_superplot
from . import diagnostic_plots
from .fitting import selected_attempts
from .model import effect_draws, prepare


def type_effect_draws(post, people_per_group):
    """Population type 1/type 2 median ratios, standardized to the cohort's group mix."""
    control = -post.coefficient.sel(term="type").values
    patient = control - post.coefficient.sel(term="interaction").values
    patients, controls = people_per_group["Patient"], people_per_group["Control"]
    combined = (patients * patient + controls * control) / (patients + controls)
    log_ratios = {"Patient": patient, "Control": control, None: combined}
    return {key: 100 * np.expm1(log_ratios[group]) for key, (group, _) in TYPE_COMPARISONS.items()}


def summarize(post, metric, mode, people_per_group=None):
    effects = effect_draws(post, mode)
    if mode == "typed" and people_per_group is not None:
        effects.update(type_effect_draws(post, people_per_group))
    return [dict(metric=metric, mode=mode, contrast=key, **summary)
            for key, summary in posterior_summaries(effects).items()]


def predictive_summary(a, post, metric, mode, *, distributions=False, design=None):
    """Keep simulated section sizes and draw identity when pooling people or groups."""
    d = design if design is not None else prepare(a.fibers, metric, mode, a.config["priors"])
    if list(post.term.values) != d.coefficient_names or list(post.residual_cell.values) != d.residual_names:
        raise ValueError("Trace coordinates disagree with the published fiber inventory")
    coef = post.coefficient.values.reshape(-1, d.matrix.shape[1])
    sigma = post.residual_sd.values.reshape(-1, len(d.residual_names))
    rng = np.random.default_rng(a.config["sampling"]["seed"] + FITS.index((metric, mode)) + 1000)
    sample = rng.choice(len(coef), size=min(len(coef), a.config["diagnostics"]["predictive_draws"]), replace=False)
    mu = coef[sample] @ d.matrix.T + d.center
    data = select_fibers(a.fibers, mode)
    log_edges = np.linspace(np.log(data[metric].min()) - .10, np.log(data[metric].max()) + .10, 65)
    histograms = {}
    probs = [0.1, 0.5, 0.9]
    rows = []
    for (group, person, stratum), cells in d.cells.groupby(["group", "person", "stratum"]):
        observed = data.loc[data.person == person]
        if mode == "typed":
            observed = observed.loc[observed.fiber_type == stratum]
        q_obs = np.quantile(observed[metric], probs)
        if distributions:
            if (group, stratum) not in histograms:
                bins = len(log_edges) - 1
                histograms[group, stratum] = (np.zeros(bins), np.zeros((len(sample), bins)))
            obs_counts, rep_counts = histograms[group, stratum]
            obs_counts += np.histogram(np.log(observed[metric]), log_edges)[0]
        replicated = []
        for i, index in enumerate(sample):
            logs = np.concatenate([rng.normal(mu[i, j], sigma[index, d.residual_index[j]], n)
                                   for j, n in cells.n.items()])
            replicated.append(np.exp(np.quantile(logs, probs)))
            if distributions:
                rep_counts[i] += np.histogram(logs, log_edges)[0]
        low, med, high = np.quantile(replicated, [0.025, 0.5, 0.975], axis=0)
        for j, q in enumerate(probs):
            rows.append(dict(metric=metric, mode=mode, group=group, person=person, stratum=stratum,
                             quantile=q, observed=q_obs[j], predicted=med[j], low=low[j], high=high[j],
                             inside=bool(low[j] <= q_obs[j] <= high[j])))
    for obs_counts, rep_counts in histograms.values():
        # Replicates have the same total fiber count; a simulated tail can extend past the displayed bins.
        percent_per_fiber = 100 / obs_counts.sum()
        obs_counts *= percent_per_fiber
        rep_counts *= percent_per_fiber
    return rows, histograms, log_edges


def predictive_checks(a, post, metric, mode):
    rows, _, _ = predictive_summary(a, post, metric, mode)
    return rows


def link(path, label):
    return f'<a href="{html.escape(str(path), quote=True)}">{html.escape(label)}</a>'


def tail_mismatch(checks):
    """Flag a systematic miss when a majority of strata miss either tail."""
    tails = checks.loc[checks["quantile"].isin([0.1, 0.9])]
    return bool((tails.groupby("quantile").inside.mean() < 0.5).any())


def predictive_retries(a):
    selected, _ = selected_attempts(a)
    retries = []
    for (metric, mode), fit in selected.items():
        if fit["attempt"] != 1 or fit["warnings"]:
            continue
        path = a.output / fit["trace"]
        idata = az.from_netcdf(path)
        checks = pd.DataFrame(predictive_checks(a, idata.posterior, metric, mode))
        idata.close()
        checks.to_csv(path.with_name(path.stem + "_predictive.csv"), index=False)
        if tail_mismatch(checks):
            retries.append((metric, mode))
    return retries


def diagnostic_figure(name, label):
    png = f"figures/diagnostics/{name}.png"
    return (f"<figure><a href='{png}'><img loading='lazy' src='{png}' alt='{html.escape(label)}'></a>"
            f"<figcaption>{html.escape(label)} · {link(png, 'Full-size PNG')}</figcaption></figure>")


def section_report(sections, figures):
    from atpase.tissues import tissue_names
    names = tissue_names(pd.concat([sections.section_a, sections.section_b]).dropna())
    pairs = sections.loc[sections.status == "Estimated"]
    body = ["<h2 id='section-differences'>Within-person section differences</h2>",
            "<p>Tissue numbers identify locations on the same slide, ordered top to bottom and then left to right. "
            "The coordinates give the crop’s top-left pixel (x, y) at level 0. The order has no biological meaning. "
            "A change of +10% means that the fitted median in Tissue-2 is 10% larger than in Tissue-1. "
            "The all-fiber comparison includes unresolved type calls.</p>",
            "<p>Each participant has one striped violin and one swarm per comparison. In the violin, the width "
            "of each colored band shows that section’s contribution at each measurement. In the swarm, each "
            "fiber carries its tissue’s color. The table gives crop coordinates, counts, and observed "
            "medians. Triangles mark section medians and circles mark participant medians.</p>",
            "<p>Each 95% highest-density interval (HDI) describes one observed pair of crops. "
            "The estimates use the paired section effects at each saved draw, including the section-specific "
            "type slope for resolved types. The model assumes conditional independence of fibers within a section. "
            "Nearby fibers can share local tissue effects. Within each biopsy, these measurements "
            "provide limited information about variation in a future section from the same biopsy.</p>",
            f"<p>The 95% HDI excludes zero in {pairs.supported.sum()} of {len(pairs)} estimated differences. "
            "Each table gives observed fiber counts and medians alongside the model estimate, its 95% HDI, "
            "probability of direction (pd), R-hat, and bulk and tail effective sample sizes (ESS).</p>",
            '<p><a href="section_contrasts.csv" download>Download section contrasts and full crop identifiers (CSV)</a></p>']
    for (metric, stratum), subset in sections.groupby(["metric", "stratum"], sort=False):
        name, unit = METRICS[metric]
        title = f"{name} · {STRATA[stratum]}"
        body.append(f"<details><summary>{title}</summary>")
        values = []
        for r in subset.itertuples():
            record = {"Group": r.group, "Person": r.person}
            for number, label in enumerate(("a", "b"), 1):
                count = getattr(r, f"n_{label}")
                median = getattr(r, f"observed_median_{label}")
                xy = f"({getattr(r, f'x_{label}_px')}, {getattr(r, f'y_{label}_px')})"
                ident = getattr(r, f"section_{label}")
                record[f"Section {label.upper()} (x, y)"] = f"{names[ident]} {xy}" if pd.notna(count) else "—"
                record[f"n {label.upper()}"] = f"{count:,}" if pd.notna(count) else "—"
                record[f"Median {label.upper()} ({unit})"] = f"{median:,.1f}" if pd.notna(median) else "—"
            estimated = r.status == "Estimated"
            record["B vs A"] = annotation(r._asdict()) if estimated else r.status
            record["R-hat"] = f"{r.r_hat:.5f}" if estimated else "—"
            record["Bulk ESS"] = f"{r.ess_bulk:,.0f}" if estimated else "—"
            record["Tail ESS"] = f"{r.ess_tail:,.0f}" if estimated else "—"
            values.append(record)
        body.extend(["<div class='section-table'>", pd.DataFrame(values).to_html(index=False), "</div>"])
        images = figures.loc[(figures.metric == metric) & (figures.stratum == stratum)].drop_duplicates("png")
        for img in images.itertuples():
            label = f"{title} · {img.style.replace('_', ' ')}"
            body.append(f"<figure><a href='{img.png}'><img loading='lazy' src='{img.png}' alt='{label}'></a>"
                        f"<figcaption>{link(img.png, label + ' (full-size PNG)')}</figcaption></figure>")
        body.append("</details>")
    return body


def render_report(a, contrasts, attempts, checks, figures, selected, sections):
    table = contrasts.copy()
    table["Measurement"] = table.metric.map({m: name for m, (name, _) in METRICS.items()})
    labels = {"all": "All fibers", "type_1": "Type 1", "type_2": "Type 2", "interaction": "Group-by-type interaction"}
    labels.update({key: label for key, (_, label) in TYPE_COMPARISONS.items()})
    table["Comparison"] = table.contrast.map(labels)
    table["Change"] = table.apply(annotation, axis=1)
    by_type = table.contrast.isin(TYPE_COMPARISONS)
    type_table = table.loc[by_type, ["Measurement", "Comparison", "Change", "r_hat", "ess_bulk", "ess_tail"]].copy()
    limits = a.config["diagnostics"]
    mixing = (type_table.r_hat.le(limits["max_rhat"]) & type_table.ess_bulk.ge(limits["min_ess"])
              & type_table.ess_tail.ge(limits["min_ess"]))
    type_table["Chain checks"] = np.where(mixing, "Passed", "Review")
    type_table = type_table.round({"r_hat": 5, "ess_bulk": 0, "ess_tail": 0}).rename(columns={
        "Change": "Type 1 relative to type 2", "r_hat": "R-hat", "ess_bulk": "Bulk ESS", "ess_tail": "Tail ESS"})
    supported = int(table.supported.sum())
    limited = sum(tail_mismatch(group) for _, group in checks.groupby(["metric", "mode"]))
    coverage = a.coverage.groupby(["group", "person"])[["type_1", "type_2", "unresolved", "all"]].sum()
    coverage["unresolved %"] = (100 * coverage.unresolved / coverage["all"]).round(1)
    people = a.people_per_group
    gallery = Path(a.effective["typing"]) / "overviews/index.html"
    gallery_link = (" · " + link(quote(os.path.relpath(gallery, a.output)), "Tissue maps of fiber types")
                    if gallery.is_file() else "")
    caution = ""
    if {"C5", "C6"} <= set(a.coverage.person) and (a.output.parents[1] / "index.html").is_file():
        sparse = ('C4 contributes 45 unresolved profiles and no typed observations. Its second section has '
                  'no accepted profiles. ' if "C4" in set(a.coverage.person) else '')
        caution = (f'<p><strong>Staining and segmentation limits.</strong> {sparse}C5 Tissue-2 includes '
                   'numerous nucleus-sized objects among type 1 calls. Treat its section differences and the pooled '
                   'estimates as exploratory. See the <a href="../../stain_qc/report.html">staining QC and '
                   'log-ratio refits</a> and the <a href="../../index.html">comparison with C2/C3</a>.</p>')
    body = ["<h1>ASCC3 fiber morphology by group and fiber type</h1>",
            f'<nav>Fast Myo morphology · <a href="he_nuclear/report.html">H&amp;E nuclear internalization</a>{gallery_link}</nav>',
            '<p><a href="#type-comparisons">Type 1 versus type 2</a> · <a href="#section-differences">Within-person section differences</a> · <a href="#diagnostics">Chain diagnostics</a> · <a href="#predictive">Model fit</a></p>',
            f"<p>{len(a.fibers):,} primary automatic Cellpose-SAM Fast Myo fibers from {len(a.coverage)} section crops, "
            f"{people['Patient']} patients and {people['Control']} controls. "
            f"The 95% highest-density interval excludes zero for {supported} of {len(table)} contrasts.</p>",
            caution,
            f"<p>In {limited} of {len(selected)} final fits, a majority of observed lower or upper fiber "
            "quantiles fell outside their 95% predictive intervals. Interpret the group and fiber-type "
            "estimates alongside their uncertainty and the observed distributions below.</p>",
            "<h2>Patient–control differences</h2><p>Change is the percent difference in the typical "
            "fiber measurement (the model median) for a patient relative to a control. The interaction "
            "is the percent change in that ratio from type 1 to type 2. Brackets give the 95% HDI. "
            "Probability of direction (pd) is the posterior probability of the more likely sign. "
            "An asterisk marks a 95% HDI excluding zero. Intervals are reported separately for each contrast.</p>",
            table.loc[~by_type, ["Measurement", "Comparison", "Change"]].rename(
                columns={"Change": "Patient/control change"}).to_html(index=False),
            "<h2 id='type-comparisons'>Type 1 versus type 2</h2><p>Positive change means the typical type 1 "
            "fiber is larger than type 2. Only resolved Fast Myo calls contribute to these estimates. "
            f"The combined estimate averages the patient and control log ratios at each posterior draw, weighted "
            f"by the {people['Patient']} patients and {people['Control']} controls, then converts the ratio to percent change. "
            f"The 95% HDI excludes zero for {int(table.loc[by_type, 'supported'].sum())} of {by_type.sum()} type comparisons.</p>",
            type_table.to_html(index=False),
            f"<p>Chain checks require R-hat ≤ {limits['max_rhat']:g} and bulk and tail effective sample sizes "
            f"(ESS) each ≥ {limits['min_ess']}. The predictive checks below assess how well the typed fits "
            "reproduce the fiber measurements within each person.</p>",
            link("contrasts.csv", "Download group and type contrast estimates"), "<h2>Superplots</h2>"]
    within_person = figures.comparison == "within_person_sections"
    for (metric, mode, comparison), panels in figures.loc[~within_person].drop_duplicates("png").groupby(
        ["metric", "mode", "comparison"], sort=False
    ):
        description = "all fibers" if mode == "all" else "patient versus control within type"
        if comparison == "type_1_vs_type_2":
            description = "type 1 versus type 2"
        title = f"{METRICS[metric][0]} · {description}"
        body.append(f"<h3>{title}</h3><div class='panels'>")
        for item in panels.itertuples():
            body.append(f"<figure><a href='{item.png}'><img src='{item.png}' alt='{title} {item.style}'></a>"
                        f"<figcaption>{link(item.png, 'Full-size PNG')}</figcaption></figure>")
        body.append("</div>")
    body.extend(section_report(sections, figures.loc[within_person]))
    body.extend(["<h2 id='diagnostics'>Model and chain diagnostics</h2>",
                 "<p>Each positive fiber measurement has a lognormal likelihood. Group is a population effect. "
                 "Person and section intercepts are partially pooled. The resolved-type fits include type, "
                 "group-by-type interaction, and varying type effects at both levels. Residual spread varies "
                 "by group and, in typed fits, by type. Gaussian effects are integrated analytically during "
                 "NUTS sampling and recovered by conditional Gaussian simulation at every posterior draw. "
                 "All fibers contribute through the log measurements and their within-cell squared deviations.</p>",
                 f"<p>Fast Myo calls use local blue-minus-red stain within each registered SAM mask at level "
                 f"{a.effective['typing_settings']['typing']['level']}. "
                 "Locally light fibers are type 1 and locally dark fibers are type 2 under the study’s fast-myosin interpretation. "
                 "The biological replication is at the person level. Uncertainty in the group contrast "
                 "reflects the small cohort. The all-fiber analysis includes unresolved calls. Type-specific "
                 "contrasts describe the fibers assigned to each type.</p>"])
    diagnostic_rows = []
    for (metric, mode), row in selected.items():
        base = Path(row["trace"])
        diagnostic_rows.append(dict(fit=f"{metric}/{mode}", attempt=row["attempt"], divergences=row["divergences"],
                                    depth_hits=row["depth_hits"], max_Rhat=row["max_rhat"],
                                    min_bulk_ESS=row["min_bulk_ess"], min_tail_ESS=row["min_tail_ess"],
                                    min_BFMI=row["min_bfmi"], status=", ".join(row["warnings"]) or "Passed",
                                    files=link(base, "Trace") + " · " +
                                    link(base.with_name(base.stem + "_diagnostics.csv"), "Parameters")))
    body.append(diagnostic_figure("overview", "R-hat for every monitored parameter and contrast, effective sample sizes and energy by chain"))
    body.extend([pd.DataFrame(diagnostic_rows).round({"max_Rhat": 4, "min_bulk_ESS": 0, "min_tail_ESS": 0,
                                                      "min_BFMI": 2}).to_html(index=False, escape=False, na_rep="Unavailable"),
                 link("sampling_attempts.csv", f"All {len(attempts)} sampling attempts"),
                 "<p>Each chain panel shows its posterior density, retained draws in sequence, and contribution "
                 "to pooled rank bins. Similar densities, stationary traces and rank profiles near one indicate agreement. "
                 "Hierarchy standard deviations come directly from NUTS. Patient/control contrasts use the conditional "
                 "coefficient draws saved at each retained iteration.</p>"])
    for metric, mode in selected:
        title = diagnostic_plots.fit_title(metric, mode)
        body.extend([f"<h3>{title}</h3><div class='panels'>",
                     diagnostic_figure(f"{metric}_{mode}_forest", title + " · posterior intervals, R-hat and effective sample size"),
                     diagnostic_figure(f"{metric}_{mode}_chains", title + " · chain agreement"), "</div>"])
    body.extend(["<h2 id='predictive'>Posterior predictive checks</h2><p>For each person and stratum, simulate the observed "
                 "number of fibers per section and compare the observed 10th, 50th and 90th percentiles "
                 "with their central 95% predictive intervals. These checks assess the lognormal distribution "
                 "within people. A majority of misses at either tail triggers one confirmation fit with "
                 "increased sampling. Persistent misses limit the lognormal model’s description of variation "
                 "in individual fibers and warrant caution when interpreting model-based contrasts.</p>"])
    for metric, mode in selected:
        title = diagnostic_plots.fit_title(metric, mode)
        tails = checks.loc[(checks.metric == metric) & (checks["mode"] == mode)
                           & checks["quantile"].isin([0.1, 0.9])]
        misses = tails.loc[~tails.inside]
        finding = f"{len(misses)} of {len(tails)} observed tail quantiles fell outside the 95% predictive intervals."
        if len(misses):
            # Report relative errors on the measurement scale, for comparable tail discrepancies.
            worst = misses.loc[(misses.predicted / misses.observed - 1).abs().idxmax()]
            unit = METRICS[metric][1]
            finding += (f" The largest relative discrepancy occurred for {worst.person} ({STRATA[worst.stratum]}). "
                        f"The observed {int(worst['quantile'] * 100)}th percentile was {worst.observed:,.1f} {unit}. "
                        f"The model predicted {worst.predicted:,.1f} {unit} "
                        f"(95% interval {worst.low:,.1f}–{worst.high:,.1f}).")
        body.extend([f"<h3>{title}</h3><p>{html.escape(finding)}</p><div class='panels'>",
                     diagnostic_figure(f"{metric}_{mode}_distributions", title + " · observed and replicated distributions"),
                     diagnostic_figure(f"{metric}_{mode}_quantiles", title + " · predictive intervals by person"), "</div>"])
    summary = checks.groupby(["metric", "mode", "quantile"]).inside.agg(["sum", "count"]).reset_index()
    summary["Inside 95% predictive interval"] = summary["sum"].astype(str) + " / " + summary["count"].astype(str)
    body.extend([summary[["metric", "mode", "quantile", "Inside 95% predictive interval"]].to_html(index=False),
                 link("predictive_checks.csv", "Observed and replicated quantiles by person and stratum"),
                 "<h2>Typing coverage</h2>", coverage.to_html(),
                 link("section_coverage.csv", "Counts and unresolved percentages by section"),
                 "<h2>Reproduction</h2>", link("effective_config.json", "Settings, software and input hashes") + " · " +
                 link("figure_manifest.csv", "Figure annotations and fiber counts") + " · " +
                 link(quote(os.path.relpath(Path(a.effective["primary"]) / "report.html", a.output)),
                      "Primary automatic masks and measurements") + " · " +
                 link(quote(os.path.relpath(Path(a.effective["typing"]) / "provenance.json", a.output)),
                      "Typing settings and section checksums")])
    style = """body{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:48px auto;padding:0 24px;color:#192637}
    table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:12px 0 16px}td,th{padding:5px 12px;border-bottom:1px solid #ddd}
    th{text-align:left}h2{margin-top:42px}a{color:#14587c}.panels{display:flex;flex-wrap:wrap;gap:12px}figure{flex:1 1 400px;margin:0}
    img{width:100%;height:auto}figcaption{font-size:14px}details{margin:14px 0}summary{cursor:pointer;font-weight:600}
    .section-table{overflow-x:auto}.section-table table{font-size:14px}.section-table td,.section-table th{padding:5px 8px}"""
    page = "<!doctype html><html lang='en'><meta charset='utf-8'><title>ASCC3 fiber morphology</title><style>" + style
    return page + "</style><main>" + "\n".join(body) + "</main></html>"


def remove_legacy_exports(figures, superplot_paths, diagnostic_paths):
    """Retire the old flat PNGs and PDF counterparts after publishing their replacements."""
    for path in superplot_paths:
        old_png = figures / Path(path).name
        old_png.unlink(missing_ok=True)
        old_png.with_suffix(".pdf").unlink(missing_ok=True)
    for path in diagnostic_paths:
        path.with_suffix(".pdf").unlink(missing_ok=True)


def publish(a):
    selected, attempts = selected_attempts(a)
    figures = a.output / "figures"
    diagnostics = figures / "diagnostics"
    diagnostic_paths = []
    details, energies = {}, {}
    contrasts, type_contrasts, section_tables, checks, records = [], [], [], [], []
    resolved_by_group = a.coverage.groupby("group")[["type_1", "type_2"]].sum().sum(axis=1)
    type_panel_counts = {key: resolved_by_group.sum() if group is None else resolved_by_group[group]
                         for key, (group, _) in TYPE_COMPARISONS.items()}
    for (metric, mode), fit in selected.items():
        idata = az.from_netcdf(a.output / fit["trace"])
        rows = summarize(idata.posterior, metric, mode, a.people_per_group)
        group_rows = [r for r in rows if r["contrast"] not in TYPE_COMPARISONS]
        type_rows = [r for r in rows if r["contrast"] in TYPE_COMPARISONS]
        contrasts.extend(group_rows)
        type_contrasts.extend(type_rows)
        design = prepare(a.fibers, metric, mode, a.config["priors"])
        sections = section_comparisons(a, idata.posterior, metric, mode, design)
        section_tables.append(sections)
        for stratum, subset in sections.groupby("stratum", sort=False):
            for style in ("super_violin", "super_beeswarm"):
                records.extend(section_superplot(a, metric, stratum, style, subset, figures))
        fit_checks, histograms, edges = predictive_summary(a, idata.posterior, metric, mode,
                                                            distributions=True, design=design)
        checks.extend(fit_checks)
        trace = a.output / fit["trace"]
        stats = pd.read_csv(trace.with_name(trace.stem + "_diagnostics.csv"), index_col="parameter")
        details[metric, mode] = stats
        energies[metric, mode] = az.bfmi(idata)
        diagnostic_paths.extend([
            diagnostic_plots.posterior_forest(idata.posterior, metric, mode, stats, a.config["diagnostics"], diagnostics),
            diagnostic_plots.chains(idata, metric, mode, fit, stats, diagnostics),
            diagnostic_plots.predictive_distributions(histograms, edges, metric, mode, diagnostics),
            diagnostic_plots.predictive_quantiles(pd.DataFrame(fit_checks), metric, mode, a.effective["specimens"], diagnostics),
        ])
        limitations = list(fit["warnings"])
        if tail_mismatch(pd.DataFrame(fit_checks)):
            limitations.append("Observed 10th or 90th percentiles miss 95% predictive intervals in most strata.")
        total = len(select_fibers(a.fibers, mode))
        for compare_types, panel_rows in [(False, group_rows), (True, type_rows)]:
            if not panel_rows:
                continue
            expected = {r["contrast"]: annotation(r) for r in panel_rows}
            for style in ("super_violin", "super_beeswarm"):
                manifest = superplot(a, metric, mode, style, panel_rows, figures, limitations, compare_types=compare_types)
                if expected != {r["contrast"]: r["annotation"] for r in manifest} or any(r["fibers"] != total for r in manifest):
                    raise ValueError(f"Incomplete superplot {metric}/{mode}/{style}")
                if compare_types and {r["contrast"]: r["panel_fibers"] for r in manifest} != type_panel_counts:
                    raise ValueError(f"Incorrect resolved-fiber counts for {metric}/{style}")
                records.extend(manifest)
        idata.close()
    diagnostic_paths.append(diagnostic_plots.overview(details, energies, a.config["diagnostics"], diagnostics))
    contrasts, checks, records = map(pd.DataFrame, (contrasts + type_contrasts, checks, records))
    sections = pd.concat(section_tables, ignore_index=True)
    for filename, frame in (("contrasts", contrasts), ("sampling_attempts", attempts),
                            ("predictive_checks", checks), ("figure_manifest", records),
                            ("section_coverage", a.coverage), ("section_contrasts", sections)):
        temp = a.output / (filename + ".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(a.output / (filename + ".csv"))
    tmp = a.output / "report.tmp"
    tmp.write_text(render_report(a, contrasts, attempts, checks, records, selected, sections))
    tmp.replace(a.output / "report.html")
    remove_legacy_exports(figures, records.loc[records.comparison != "within_person_sections", "png"].unique(),
                          diagnostic_paths)
    print(f"Published {len(contrasts)} group and type contrasts, {(sections.status == 'Estimated').sum()} "
          f"section differences and {records.png.nunique()} superplots to {a.output}", flush=True)
