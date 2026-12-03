"""Reproduce the observed superplots, contrast summaries and model checks from saved draws."""
import html
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from .cohort import FITS, METRICS, select_fibers
from .figures import annotation, superplot
from . import diagnostic_plots
from .fitting import selected_attempts
from .model import effect_draws, prepare


def summarize(post, metric, mode):
    rows = []
    for contrast, draws in effect_draws(post, mode).items():
        draws = draws.ravel()
        lo, hi = az.hdi(draws, hdi_prob=0.95)
        p = np.mean(draws > 0)
        rows.append(dict(metric=metric, mode=mode, contrast=contrast, change_pct=np.median(draws),
                         hdi_low_pct=lo, hdi_high_pct=hi, direction_probability_pct=100 * max(p, 1 - p),
                         probability_positive_pct=100 * p, supported=bool(lo > 0 or hi < 0)))
    return rows


def predictive_summary(a, post, metric, mode, *, distributions=False):
    """Keep simulated section sizes and draw identity when pooling people or groups."""
    d = prepare(a.fibers, metric, mode, a.config["priors"])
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
    base = f"figures/diagnostics/{name}"
    return (f"<figure><a href='{base}.png'><img loading='lazy' src='{base}.png' alt='{html.escape(label)}'></a>"
            f"<figcaption>{html.escape(label)} · {link(base + '.png', 'Full-size PNG')} · "
            f"{link(base + '.pdf', 'PDF')}</figcaption></figure>")


def render_report(a, contrasts, attempts, checks, figures, selected):
    table = contrasts.copy()
    table["Measurement"] = table.metric.map({m: name for m, (name, _) in METRICS.items()})
    table["Comparison"] = table.contrast.map({"all": "All fibers", "type_1": "Type 1", "type_2": "Type 2",
                                              "interaction": "Group-by-type interaction"})
    table["Patient/control change"] = table.apply(annotation, axis=1)
    supported = int(table.supported.sum())
    limited = sum(tail_mismatch(group) for _, group in checks.groupby(["metric", "mode"]))
    coverage = a.coverage.groupby(["group", "person"])[["type_1", "type_2", "unresolved", "all"]].sum()
    coverage["unresolved %"] = (100 * coverage.unresolved / coverage["all"]).round(1)
    body = ["<h1>ASCC3 patient–control fiber morphology</h1>",
            '<p><a href="#diagnostics">Chain diagnostics</a> · <a href="#predictive">Model fit</a></p>',
            f"<p>{len(a.fibers):,} Fast Myo fibers from {len(a.coverage)} section crops, "
            f"{a.fibers.loc[a.fibers.group == 'Patient', 'person'].nunique()} patients and "
            f"{a.fibers.loc[a.fibers.group == 'Control', 'person'].nunique()} controls. "
            f"The 95% highest-density interval excludes zero for {supported} of {len(table)} contrasts.</p>",
            f"<p>In {limited} of {len(selected)} final fits, a majority of observed lower or upper fiber "
            "quantiles fell outside their 95% predictive intervals. Interpret the group estimates alongside "
            "the broad intervals and the observed distributions below.</p>",
            "<h2>Patient–control differences</h2><p>Change is the percent difference in the typical "
            "fiber measurement (the model median) for a patient relative to a control. The interaction "
            "is the percent change in that ratio from type 1 to type 2. Brackets give the 95% HDI. "
            "Probability of direction (pd) is the posterior probability of the more likely sign. "
            "An asterisk marks a 95% HDI excluding zero. Intervals are reported separately for each contrast.</p>",
            table[["Measurement", "Comparison", "Patient/control change"]].to_html(index=False),
            link("contrasts.csv", "Download all contrast estimates"), "<h2>Superplots</h2>"]
    for (metric, mode), panels in figures.drop_duplicates("png").groupby(["metric", "mode"], sort=False):
        title = METRICS[metric][0] + (" · all fibers" if mode == "all" else " · resolved types")
        body.append(f"<h3>{title}</h3><div class='panels'>")
        for item in panels.itertuples():
            body.append(f"<figure><a href='{item.png}'><img src='{item.png}' alt='{title} {item.style}'></a>"
                        f"<figcaption>{link(item.png, 'Full-size PNG')} · {link(item.pdf, 'PDF')}</figcaption></figure>")
        body.append("</div>")
    body.extend(["<h2 id='diagnostics'>Model and chain diagnostics</h2>",
                 "<p>Each positive fiber measurement has a lognormal likelihood. Group is a population effect. "
                 "Person and section intercepts are partially pooled. The resolved-type fits include type, "
                 "group-by-type interaction, and varying type effects at both levels. Residual spread varies "
                 "by group and, in typed fits, by type. Gaussian effects are integrated analytically during "
                 "NUTS sampling and recovered by conditional Gaussian simulation at every posterior draw. "
                 "All fibers contribute through the log measurements and their within-cell squared deviations.</p>",
                 "<p>The biological replication is at the person level. Uncertainty in the group contrast "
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
        body.extend([f"<h3>{title}</h3><div class='panels'>",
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
                 link("https://github.com/ahmed344/mito-counter/tree/22b9183b20571dbedb15bea8748eba9aafbac0d0/c3_patients",
                      "Reference analysis")])
    style = """body{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:48px auto;padding:0 24px;color:#192637}
    table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:12px 0 16px}td,th{padding:5px 12px;border-bottom:1px solid #ddd}
    th{text-align:left}h2{margin-top:42px}a{color:#14587c}.panels{display:flex;flex-wrap:wrap;gap:12px}figure{flex:1 1 400px;margin:0}
    img{width:100%;height:auto}figcaption{font-size:14px}"""
    page = "<!doctype html><html lang='en'><meta charset='utf-8'><title>ASCC3 fiber morphology</title><style>" + style
    return page + "</style><main>" + "\n".join(body) + "</main></html>"


def publish(a):
    selected, attempts = selected_attempts(a)
    figures = a.output / "figures"
    figures.mkdir(exist_ok=True)
    diagnostics = figures / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    details, energies = {}, {}
    contrasts, checks, records = [], [], []
    for (metric, mode), fit in selected.items():
        idata = az.from_netcdf(a.output / fit["trace"])
        rows = summarize(idata.posterior, metric, mode)
        contrasts.extend(rows)
        fit_checks, histograms, edges = predictive_summary(a, idata.posterior, metric, mode, distributions=True)
        checks.extend(fit_checks)
        trace = a.output / fit["trace"]
        stats = pd.read_csv(trace.with_name(trace.stem + "_diagnostics.csv"), index_col="parameter")
        details[metric, mode] = stats
        energies[metric, mode] = az.bfmi(idata)
        diagnostic_plots.posterior_forest(idata.posterior, metric, mode, stats, a.config["diagnostics"], diagnostics)
        diagnostic_plots.chains(idata, metric, mode, fit, stats, diagnostics)
        diagnostic_plots.predictive_distributions(histograms, edges, metric, mode, diagnostics)
        diagnostic_plots.predictive_quantiles(pd.DataFrame(fit_checks), metric, mode, a.effective["specimens"], diagnostics)
        limitations = list(fit["warnings"])
        if tail_mismatch(pd.DataFrame(fit_checks)):
            limitations.append("Observed 10th or 90th percentiles miss 95% predictive intervals in most strata.")
        for style in ("super_violin", "super_beeswarm"):
            manifest = superplot(a, metric, mode, style, rows, figures, limitations)
            expected = {r["contrast"]: annotation(r) for r in rows}
            if expected != {r["contrast"]: r["annotation"] for r in manifest} or any(
                r["fibers"] != len(select_fibers(a.fibers, mode)) for r in manifest
            ):
                raise ValueError(f"Incomplete superplot {metric}/{mode}/{style}")
            records.extend(manifest)
        idata.close()
    diagnostic_plots.overview(details, energies, a.config["diagnostics"], diagnostics)
    contrasts, checks, records = map(pd.DataFrame, (contrasts, checks, records))
    for filename, frame in (("contrasts", contrasts), ("sampling_attempts", attempts),
                            ("predictive_checks", checks), ("figure_manifest", records),
                            ("section_coverage", a.coverage)):
        temp = a.output / (filename + ".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(a.output / (filename + ".csv"))
    tmp = a.output / "report.tmp"
    tmp.write_text(render_report(a, contrasts, attempts, checks, records, selected))
    tmp.replace(a.output / "report.html")
    print(f"Published {len(contrasts)} contrasts and {records.png.nunique()} superplots to {a.output}", flush=True)
