"""Publish the paired estimates, model checks and tissue-colored figures from saved draws."""
from contextlib import closing
from dataclasses import replace
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

import arviz as az
import numpy as np
import pandas as pd

from atpase.config import load_config
from atpase.storage import verify_links
from atpase.tissues import tissue_names, tissue_order
from .age_figures import PREVALENCE, age_figure, chain_plot, observations, outcome_title, parts, section_counts
from .age_fitting import selected_record
from .cohort import METRICS
from .diagnostic_plots import predictive_distributions
from .report import predictive_summary


def collect_fits(a, tasks, output):
    results, samples, attempts, diagnostics, predictions = [], [], [], [], []
    for task in tasks:
        record, path = selected_record(task, output)
        relative = path.relative_to(output).as_posix()
        for file in sorted(path.parent.glob("attempt_*.json")):
            row = json.loads(file.read_text())
            attempts.append(dict(row, pair=task.pair, fit=task.name,
                                 trace=f"{task.pair}/{row['trace']}", selected=row["attempt"] == record["attempt"]))
        with closing(az.from_netcdf(path)) as trace:
            post = trace.posterior
            effects = task.effects(post)
            unit = "%" if task.metric in METRICS else "pp" if task.metric in PREVALENCE else "ratio"
            coords = pd.MultiIndex.from_product([post.chain.values, post.draw.values], names=["chain", "draw"])
            for stratum, values in effects.items():
                delta = pd.Series(values.ravel(), index=coords, name="delta")
                if not np.isfinite(delta).all():
                    raise ValueError(f"Nonfinite effect in {relative}")
                low, high = az.hdi(delta.to_numpy(), hdi_prob=.95)
                pd_pct = 100 * max((delta > 0).mean(), (delta < 0).mean())
                keys = dict(patient=task.patient, control=task.control, metric=task.metric, stratum=stratum)
                samples.append(delta.reset_index().assign(**keys))
                results.append(dict(**keys, unit=unit, estimate=delta.median(), low=low, high=high, pd_pct=pd_pct,
                                    fit=task.name, attempt=record["attempt"], trace=relative))
            chain = chain_plot(task, effects, output)
            density = ""
            if task.metric in METRICS:
                # The existing replication routine pools exactly the observed section sizes within each biopsy.
                local = replace(a, fibers=task.fibers)
                rows, hist, edges = predictive_summary(local, post, task.metric, task.mode, distributions=True,
                                                      design=task.design)
                checks = pd.DataFrame(rows).rename(columns={"person": "participant"})
                checks["statistic"] = checks["quantile"].map({.1: "q10", .5: "q50", .9: "q90"})
                figure = predictive_distributions(hist, edges, task.metric, task.mode,
                                                  output / task.pair / "diagnostics")
                density = figure.relative_to(output).as_posix()
            else:
                checks = task.checks(post, a.config)
        if record["warnings"] and record["attempt"] < len(a.config["sampling"]["attempts"]) + 1:
            raise ValueError(f"{task.pair}/{task.name}: sampling retry is incomplete. Resume with run.")
        tails = checks.loc[checks.statistic.ne("q50")]
        if record["attempt"] == 1 and (tails.groupby("statistic").inside.mean() < .5).any():
            raise ValueError(f"{task.pair}/{task.name}: predictive retry is incomplete. Resume with run.")
        predictions.append(checks.assign(pair=task.pair, fit=task.name))
        diagnostics.append(dict(pair=task.pair, fit=task.name, trace=relative, chain_plot=chain, density_plot=density,
                                outside=int((~checks.inside).sum()), checks=len(checks),
                                **{k: record[k] for k in ("attempt", "divergences", "depth_hits", "max_rhat",
                                                          "min_bulk_ess", "min_tail_ess", "min_bfmi", "warnings")}))
    return (pd.DataFrame(results), pd.concat(samples, ignore_index=True), pd.DataFrame(attempts),
            pd.DataFrame(diagnostics), pd.concat(predictions, ignore_index=True))


def write_table(frame, output, filename):
    path = output / filename
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    temp.replace(path)


def plot_results(a, nuclear, panels, ages, results, he_coverage, output):
    figures = []
    tissue_colors = load_config(a.effective["study_config"]).values["age_tissue_colors"]
    cutoffs = dict(zip(PREVALENCE, (nuclear.cutoffs[0], a.config["nuclear"]["central_cutoff"])))
    for (metric, stratum), rows in results.groupby(["metric", "stratum"], sort=False):
        frame, coverage = observations(a, nuclear, he_coverage, metric, stratum)
        styles = ["bars"] if metric in PREVALENCE else ["super_violin", "beeswarm", "bars"]
        for style in styles:
            figures.extend(age_figure(a, panels, ages, frame, coverage, metric, stratum, style,
                                      rows.set_index(["patient", "control"], verify_integrity=True), cutoffs, output,
                                      tissue_colors=tissue_colors))
    return pd.DataFrame(figures)


def image_link(path, title):
    path, title = escape(path, quote=True), escape(title)
    return f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{title}"></a><figcaption>{title}</figcaption></figure>'


def html_report(a, ages, he, results, diagnostics, figures, predictions, output):
    body = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
            '<title>Age-matched biopsy comparisons</title><style>body{max-width:1180px;margin:2em auto;padding:0 1em;'
            'font:16px/1.5 system-ui;color:#203640}a{color:#145c80}table{border-collapse:collapse;font-variant-numeric:tabular-nums}'
            'td,th{padding:.35em .6em;border-bottom:1px solid #d5dfe1;text-align:left}figure{margin:.5em 0}'
            'img{max-width:100%;height:auto}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1em}'
            'summary{cursor:pointer}details{margin:.7em 0}.scroll{overflow:auto}figcaption{font-size:.9em}h2{margin-top:1.6em}</style>',
            '<main><h1>Age-matched biopsy comparisons</h1>',
            '<p>Each model uses one patient biopsy and its age-matched control. Fibers are nested in tissue sections, '
            'with condition as the fixed effect. The differences describe these individual biopsies. '
            'Both older patients share C2 as their control and have separate fits.</p>',
            '<p><a href="#estimates">Estimates</a> · <a href="#figures">Figures</a> · '
            '<a href="#checks">Model checks</a> · <a href="#data">Data and draws</a></p>',
            '<details open><summary>Reviewed H&amp;E tissue overviews</summary><div class="gallery">']
    names = tissue_names(he.image_id)
    for row in he.sort_values("image_id", key=lambda s: s.map(tissue_order)).itertuples():
        src = Path(a.effective["primary"]) / "reviewed/images/HE" / row.image_id / "overview.jpg"
        body.append(image_link(quote(os.path.relpath(src, output)), f"{row.person} · {ages[row.person]} · {names[row.image_id]}"))
    body.extend(['</div></details><h2 id="estimates">Pairwise estimates</h2>',
                 '<p>Fast Myo Δ is the percent change in fitted median (patient relative to control). All-fiber models '
                 'include unresolved stain calls. The resolved-type model includes condition, type, their interaction, '
                 'and tissue-specific intercepts and type effects. H&amp;E Δ is patient minus control, weighting '
                 'the fitted tissue values equally within each biopsy. Prevalence uses percentage points (pp). '
                 'Lower radial ratios place the innermost scored nucleus closer to the fiber center.</p>',
                 '<p>The interval is the 95% highest-density interval (HDI). Probability of direction (pd) is the '
                 'posterior probability of the more likely sign. An asterisk marks intervals excluding zero.</p>'])
    repeated = diagnostics.loc[diagnostics.attempt.gt(1) & diagnostics.outside.gt(0)]
    if len(repeated):
        body.append(f"<p>After repeat sampling, {len(repeated)} fits still missed at least one observed value "
                    "in the posterior predictive checks. The table identifies the affected estimates. P1 contributes "
                    "one tissue in each stain, which limits estimation of between-tissue variation for that biopsy.</p>")
    table = []
    for row in results.to_dict("records"):
        d = diagnostics.loc[(diagnostics.fit == row["fit"]) &
                            (diagnostics.pair == f"{row['patient']}-{row['control']}")].iloc[0]
        table.append({"Pair": f"{row['patient']} − {row['control']}", "Outcome": outcome_title(row["metric"], row["stratum"]),
                      "Δ [95% HDI] pd": "  ".join(parts(row)),
                      "Predictive checks outside 95% interval (fit)": f"{d.outside}/{d.checks}",
                      "Sampling": ", ".join(d.warnings) or "Passed"})
    body += [pd.DataFrame(table).to_html(index=False), '<h2 id="figures">Fiber distributions and tissue summaries</h2>',
             '<p>Bar heights summarize observed fibers in each biopsy. Each bracket uses the posterior draws for its '
             'labeled pair. Central and internalized prevalence each use their cutoff-specific evaluable fibers. '
             'A confirmed positive can coexist with unresolved overlaps. Readable zero-nucleus fibers count as negative. '
             'Radial position uses only fibers with complete position calls and a scored nucleus.</p>']
    for (metric, stratum), values in figures.drop_duplicates("png").groupby(["metric", "stratum"], sort=False):
        title = outcome_title(metric, stratum)
        body.append(f"<h3>{escape(title)}</h3>")
        for row in values.itertuples():
            body.append(image_link(row.png, title + " · " + row.style.replace("_", " ")))
    body.extend(['<h2 id="checks">Sampling and posterior predictive checks</h2>',
                 '<p>Replications preserve the observed tissue sizes. Checks compare the 10th, 50th and 90th '
                 'percentiles within each biopsy and morphology stratum, or the positive fraction in each tissue '
                 'for prevalence. The table counts observations outside their 95% posterior predictive intervals. '
                 'Persistent tail discrepancies limit how closely the model represents the fiber distribution.</p>'])
    for d in diagnostics.itertuples():
        name = f"{d.pair} · {d.fit}"
        checks = predictions.loc[(predictions.pair == d.pair) & (predictions.fit == d.fit)]
        parameters = str(Path(d.trace).with_name(Path(d.trace).stem + "_diagnostics.csv"))
        status = ", ".join(d.warnings) or "Passed"
        metrics = [format(v, fmt) if pd.notna(v) else "unavailable" for v, fmt in
                   ((d.max_rhat, ".4f"), (d.min_bulk_ess, ",.0f"), (d.min_tail_ess, ",.0f"), (d.min_bfmi, ".2f"))]
        body.extend([f'<details><summary>{escape(name)} · sampling {escape(status.lower())} · '
                     f'{d.outside}/{d.checks} predictive checks outside interval</summary>',
                     f'<p>Attempt {d.attempt}. Divergences {d.divergences}. Maximum-depth hits {d.depth_hits}. '
                     f'Maximum R-hat {metrics[0]}. Minimum bulk/tail ESS {metrics[1]}/{metrics[2]}. '
                     f'Minimum BFMI {metrics[3]}.</p>',
                     f'<p><a href="{d.trace}">Posterior draws (NetCDF)</a> · <a href="{parameters}">Parameter diagnostics</a></p>',
                     image_link(d.chain_plot, name + " · traces and ranks")])
        if d.density_plot:
            body.append(image_link(d.density_plot, name + " · observed and replicated distributions"))
        fields = ["participant", "section", "stratum", "statistic", "observed", "predicted", "low", "high", "inside"]
        body.extend(['<div class="scroll">', checks.reindex(columns=fields).dropna(axis=1, how="all")
                     .round(4).to_html(index=False, na_rep=""), '</div></details>'])
    body.append('<h2 id="data">Data and draws</h2><ul>')
    for file, label in (("contrasts.csv", "Pairwise estimates"), ("contrast_draws.csv.gz", "Contrast draws by chain"),
                        ("fast_myo_coverage.csv", "Fast Myo typing coverage by tissue"), ("he_coverage.csv", "H&E eligibility by tissue"),
                        ("diagnostics.csv", "Selected fit diagnostics"), ("sampling_attempts.csv", "All sampling attempts"),
                        ("predictive_checks.csv", "Observed and replicated values"), ("figure_manifest.csv", "Figure annotations and counts"),
                        ("effective_config.json", "Settings, ages and source hashes")):
        body.append(f'<li><a href="{file}">{label}</a></li>')
    body.append('</ul></main></html>')
    tmp = output / "report.tmp"
    tmp.write_text("\n".join(body))
    verify_links(tmp)
    tmp.replace(output / "report.html")


def publish(a, nuclear, panels, ages, tasks, output):
    results, draws, attempts, diagnostics, checks = collect_fits(a, tasks, output)
    fast = a.coverage.copy()
    he = section_counts(a, nuclear)
    for frame in (fast, he):
        frame["tissue"] = frame.image_id.map(tissue_names(frame.image_id))
        frame["age"] = frame.person.map(ages)
    figures = plot_results(a, nuclear, panels, ages, results, he, output)
    for filename, frame in (("contrasts.csv", results), ("contrast_draws.csv.gz", draws), ("diagnostics.csv", diagnostics),
                            ("sampling_attempts.csv", attempts), ("predictive_checks.csv", checks), ("figure_manifest.csv", figures),
                            ("fast_myo_coverage.csv", fast), ("he_coverage.csv", he)):
        write_table(frame, output, filename)
    html_report(a, ages, he, results, diagnostics, figures, checks, output)
