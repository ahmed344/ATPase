"""Reproduce the selected-cohort H&E estimates and checks from bound draws."""
from contextlib import closing
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

import arviz as az
import numpy as np
import pandas as pd
from atpase.nuclear_display import strict_counts
from atpase.tissues import tissue_names

from .central_prevalence import CENTRAL, central_counts
from .diagnostic_plots import ranked_shares
from .figures import plt, save_figure
from .nuclear_figures import observed_figures
from .nuclear_fitting import latest, nuclear_seed, predictive_checks
from .nuclear_model import fitted_draws


def interval(draws):
    low, high = az.hdi(draws.ravel(), hdi_prob=.95)
    return dict(interval="95% HDI", median=np.median(draws), low=low, high=high)


def outcome(d):
    if d.name == CENTRAL:
        return "Fibers with a central nucleus"
    if not d.radial:
        return f"Prevalence at {d.cutoff:.2f}"
    return "Minimum radial ratio"


def rates(frame):
    frame = frame.copy()
    frame["internalized_overlaps_pct"] = 100 * frame.internalized / frame.classified_overlaps.replace(0, np.nan)
    denominator = frame.evaluable + frame.indeterminate
    frame["indeterminate_negative_pct"] = 100 * frame.positive / denominator
    frame["indeterminate_positive_pct"] = 100 * (frame.positive + frame.indeterminate) / denominator
    return frame


def count_tables(data):
    numeric = ["benchmark", "excluded", "indeterminate", "positive", "negative", "evaluable", "zero_retained_nuclei",
               "internalized", "classified_overlaps", "unresolved_overlaps", "excluded_overlaps"]
    sections = data.sections[["group", "participant", "section", *numeric]].copy()
    sections["complete_radial"] = sections.section.map(data.fibers.groupby("section").radial_eligible.sum()).fillna(0).astype(int)
    people = rates(sections.drop(columns="section").groupby(["group", "participant"], as_index=False).sum())
    sections = rates(sections)
    means = sections.groupby("participant")[["indeterminate_negative_pct", "indeterminate_positive_pct"]].mean()
    for bound in means:
        people["section_mean_" + bound] = people.participant.map(means[bound])
    return sections, people


def estimates_figure(d, participants, contrast, colors, directory):
    unit = "Mean minimum radial ratio" if d.radial else "Fibers with an internalized nucleus (%)"
    if d.name == CENTRAL:
        unit = outcome(d) + " (%)"
    change = "Difference in radial ratio" if d.radial else "Prevalence difference (percentage points)"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for y, row in enumerate(participants):
        ax = axes[0]
        color = colors[row["participant"]]
        ax.plot([row["low"], row["high"]], [y, y], color=color, lw=3)
        ax.plot(row["median"], y, "o", color=color, markeredgecolor="#343434")
    axes[0].set_yticks(range(len(participants)), [f"{r['participant']}   {r['group']}" for r in participants])
    axes[0].invert_yaxis()
    axes[0].set_xlabel(unit)
    axes[0].set_title("Participants · median and 95% HDI", loc="left")
    axes[1].hist(contrast.ravel(), bins=50, color="#447789")
    axes[1].axvline(0, color="#444", linestyle="--", lw=1)
    axes[1].set_yticks([])
    axes[1].set_xlabel(change)
    axes[1].set_title("Selected cohort · patient minus control", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(outcome(d))
    save_figure(fig, directory, d.name)


def chain_figure(d, draws, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    edges, shares = ranked_shares(draws)
    for i, (chain, heights) in enumerate(zip(draws, shares)):
        axes[0].plot(chain, lw=.4, alpha=.7)
        axes[1].stairs(heights, edges, label=f"Chain {i+1}")
    axes[0].set(xlabel="Retained draw", ylabel="Patient minus control")
    axes[1].axhline(1, color="#333", lw=.8, linestyle="--")
    axes[1].set(xlabel="Pooled posterior rank", ylabel="Relative frequency")
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle(outcome(d) + " · cohort contrast")
    save_figure(fig, directory, d.name + "_chains")


def publish_nuclear(a, data, models, roots):
    out = a.output / "he_nuclear"
    figures = out / "figures"
    contrasts, participants, checks, attempts, fits, thresholds = [], [], [], [], [], []
    sections, people = count_tables(data)
    central = next(d for d in models if d.name == CENTRAL)
    from .expanded_outcomes import full_counts, threshold_counts
    expanded = "outcome_rules" in data.hashes
    if expanded:
        models_for_tables = [d if d.radial else full_counts(data,d) for d in models]
        central = next(d for d in models_for_tables if d.name == CENTRAL)
        primary = threshold_counts(data,data.cutoffs[0],strict=True).set_index("section")
        for col in ("positive","negative","indeterminate","evaluable"):
            data.sections[col] = data.sections.section.map(primary["n" if col=="evaluable" else col])
        sections,people = count_tables(data)
    else:
        models_for_tables = models
    central_sections, central_people = central_counts(central)
    names = tissue_names(data.sections.section)
    for design in (d for d in models if d.name == CENTRAL or d.cutoff == data.cutoffs[0]):
        observed = strict_counts(data.fibers, design.cutoff).sort_index()
        fitted = design.cells.set_index("section")[["positive", "n"]].sort_index()
        if not observed.loc[observed.n.gt(0)].equals(fitted):
            raise ValueError(f"Strict cutoff {design.cutoff} gives different section counts from the saved model")
    for i, d in enumerate(models):
        root = roots[d.name]
        record = latest(root, d)
        path = root / record["trace"]
        for meta in sorted(path.parent.glob("attempt_*.json")):
            attempts.append(json.loads(meta.read_text()))
        with closing(az.from_netcdf(path)) as trace:
            by_person, draws = fitted_draws(d, trace.posterior)
            checks.append(predictive_checks(d, trace.posterior, a.config, nuclear_seed(a.config, d, i)))
            if d.name == CENTRAL:
                coordinates = pd.MultiIndex.from_product([trace.posterior.chain.values, trace.posterior.draw.values],
                                                         names=["chain", "draw"])
                central_draws = pd.Series(draws.ravel(), index=coordinates, name="patient_minus_control_pp").reset_index()
        groups = d.sections.set_index("participant").group.to_dict()
        estimates = [dict(model=d.name, participant=p, group=groups[p], **interval(values))
                     for p, values in by_person.items()]
        participants.extend(estimates)
        contrasts.append(dict(model=d.name, outcome=outcome(d), fibers=int(d.cells.n.sum()),
                              units="radial ratio" if d.radial else "percentage points",
                              **interval(draws),
                              direction="farther inward" if d.radial else "higher prevalence",
                              probability=float((draws < 0 if d.radial else draws > 0).mean())))
        if not d.radial and d.name != CENTRAL:
            thresholds.append(models_for_tables[i].sections.merge(models_for_tables[i].cells, validate="one_to_one", on="section").assign(cutoff=d.cutoff))
        estimates_figure(d, estimates, draws, a.superplot_colors, figures)
        chain_figure(d, draws, figures)
        fits.append(dict(model=d.name, attempt=record["attempt"], divergences=record["divergences"],
                         depth_hits=record["depth_hits"], max_rhat=record["max_rhat"],
                         min_bulk_ess=record["min_bulk_ess"], min_tail_ess=record["min_tail_ess"],
                         min_bfmi=record["min_bfmi"], warnings=", ".join(record["warnings"]) or "Passed",
                         trace=path.relative_to(out).as_posix()))
    contrasts, participants = pd.DataFrame(contrasts), pd.DataFrame(participants)
    checks, fits = pd.concat(checks, ignore_index=True), pd.DataFrame(fits)
    central_checks = checks.loc[checks.model.eq(CENTRAL)]
    cutoff_counts = pd.concat(thresholds, ignore_index=True)
    tables = dict(contrasts=contrasts, participant_estimates=participants, section_counts=sections,
                  participant_counts=people, cutoff_counts=cutoff_counts, predictive_checks=checks,
                  central_section_counts=central_sections, central_participant_counts=central_people,
                  central_contrast_draws=central_draws,
                  sampling_attempts=pd.DataFrame(attempts))
    for name, frame in tables.items():
        tmp = out / (name + ".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(out / (name + ".csv"))

    def table(frame):
        if "section" in frame:
            frame = frame.assign(section=frame.section.map(names).fillna("")).rename(columns={"section": "Tissue"})
        return frame.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}")

    def image(name, alt):
        src = f"figures/{name}.png"
        return f'<a href="{src}"><img src="{src}" alt="{escape(alt)}"></a>'

    def observed_image(name, alt, caption):
        return (f'<figure>{image(name, alt)}<figcaption>{escape(caption)}</figcaption></figure>')

    publication = quote(os.path.relpath(data.source / "publication/report.html", out))
    gallery = data.source / "overviews/index.html"
    gallery_link = (f' · <a href="{quote(os.path.relpath(gallery, out))}">Tissue maps and nuclear rays</a>'
                    if gallery.is_file() else "")
    tails = checks.loc[checks.model.eq("radial") & checks.statistic.isin(["q10", "q90"])]
    check_note = (f"{(~tails.inside).sum()} of {len(tails)} observed participant tail quantiles "
                  "(10th and 90th percentiles) fell outside the 95% predictive intervals.")
    for name, fig in observed_figures(a, models_for_tables, sections, cutoff_counts, contrasts, check_note):
        save_figure(fig, figures, name)
    hdi_columns = {"low": "95% HDI lower", "high": "95% HDI upper"}
    display = contrasts.drop(columns=["model", "interval"]).rename(columns={
        "outcome": "Outcome", "fibers": "Fibers", "units": "Units", "median": "Median difference",
        **hdi_columns, "direction": "Patient direction",
        "probability": "Directional probability"})
    caution = ""
    if expanded and (a.output.parents[1] / "index.html").is_file():
        sparse = 'Only three evaluable fibers remain in C4. ' if "C4" in set(data.sections.participant) else ''
        caution = (f'<p><strong>Measurement limits.</strong> {sparse}'
                   'In the full inventory, the score-hidden reader agreed with 57 of 98 new audit examples, '
                   'including 9 of 24 near the cutoff. '
                   'Dark folds and irregular outlines complicate interpretation. The credible intervals condition on '
                   'the recorded measurements. See the <a href="../../../index.html">expanded study overview</a>.</p>')
    body = ['<!doctype html><meta charset="utf-8"><title>H&amp;E nuclear internalization · ASCC3</title>',
            '<style>body{font:16px/1.5 system-ui;color:#20303b;max-width:1120px;margin:2em auto;padding:0 1em}'
            'table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:.3em .6em;'
            'border-bottom:1px solid #ddd;text-align:right}img{width:100%;max-width:950px}details{margin:1em 0}'
            '.wide{overflow-x:auto}figure{margin:1.2em 0}figure img{max-width:100%}figcaption{color:#414952}</style>',
            '<h1>H&amp;E nuclear internalization in the selected ASCC3 cohort</h1>',
            f'<nav><a href="../report.html">Fast Myo morphology</a> · <a href="{publication}">Reviewed H&amp;E sections and blinded audit</a>{gallery_link}</nav>',
            f'<p>The publication covers {len(data.hashes["sections"])} H&amp;E sections. The selected '
            f'{len(people)} participants contribute {len(sections)} sections. At a radial ratio &lt; {data.cutoffs[0]:.2f}, '
            f'{sections.positive.sum():,} of {sections.evaluable.sum():,} evaluable fibers contain an internalized '
            f'nucleus. The negative calls include {sections.zero_retained_nuclei.sum():,} readable fibers with '
            f'zero retained nuclei. The radial model uses the minimum ratio in each of {sections.complete_radial.sum():,} '
            'fibers with at least one scored nucleus and complete retained position calls. Smaller ratios lie closer to the fiber center.</p>',
            caution,
            '<p>Sections with no evaluable fibers remain in the counts and have no weight in that model. '
            'The same applies to participants without data for a given outcome.</p>',
            '<h2>Patient minus control in this cohort</h2><p>The binomial prevalence and beta radial models use '
            'a logit link, a participant-level patient effect and varying intercepts for participants and their '
            'nested sections. At every draw, we average section estimates within each participant, then average '
            'participants equally within each group. Each cohort contrast and participant estimate shows the '
            'posterior median and 95% highest-density interval (HDI) on the reported scale. The probability is the '
            'fraction of draws with higher patient prevalence or a smaller '
            'patient radial ratio, respectively.</p>',
            '<div class="wide">' + table(display) + '</div>',
            '<p>The primary outcome is prevalence at the published cutoff. The secondary outcome is the '
            'mean minimum radial ratio, which describes how close the innermost scored nucleus lies to the '
            'fiber center in the biopsies as observed.</p>',
            '<h2>Observed fiber prevalence</h2>',
            observed_image("prevalence_bars", "Fibers with an internalized nucleus by participant and tissue",
                           f"Counts give positive fibers out of evaluable fibers at a minimum radial ratio below {data.cutoffs[0]:g}. "
                           "Central nuclei also qualify. The sensitivity cutoffs are reported separately."),
            '<h2 id="central-nucleation">Fibers with a central nucleus</h2>',
            '<p>Muscle-biopsy reporting guidance distinguishes central nuclear placement. '
            '<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC4975562/">Common Data Elements for Muscle Biopsy Reporting</a>.</p>',
            f'<p>For this study, a scored nucleus qualifies when its distance from the fiber center is less than '
            f'{100 * central.cutoff:g}% of the distance to the boundary in the same direction. Each positive fiber counts once. '
            f'Across the selected cohort, {central_people.positive.sum():,} of {central_people.evaluable.sum():,} '
            f'evaluable fibers ({100 * central_people.positive.sum() / central_people.evaluable.sum():.2f}%) qualify. '
            f'Readable fibers with zero retained nuclei count as negative. An unresolved position without a confirmed '
            f'central nucleus leaves {central_people.indeterminate.sum():,} fibers indeterminate. Quality control '
            f'excludes another {central_people.qc_excluded.sum():,} fibers.</p>',
            observed_image("central_prevalence_bars", "Centrally nucleated fibers by participant and section",
                           "Bars show the observed participant prevalence and dots show section prevalence. "
                           "The annotation gives the fitted patient-minus-control difference for these participants."),
            f'<p>The observed prevalence fell inside the 95% posterior predictive interval in '
            f'{central_checks.inside.sum()} of {len(central_checks)} sections.</p>',
            '<p><a href="central_section_counts.csv">Section counts</a> · '
            '<a href="central_participant_counts.csv">Participant counts</a> · '
            '<a href="contrasts.csv">Contrast estimates</a> · '
            '<a href="central_contrast_draws.csv">Central-nucleation contrast draws</a> · '
            f'<a href="#{CENTRAL}-diagnostics">Model diagnostics and section predictions</a></p>',
            '<h2>Observed minimum radial ratio</h2>',
            '<p>A negative patient-minus-control difference places the innermost scored nucleus closer to the '
            'fiber center in patients. ' + check_note + '</p>',
            observed_image("radial_super_violin", "Section-colored super violins of minimum radial ratio",
                           "Band widths show the contribution of each H&E section. Circles mark participant medians "
                           "and triangles mark section medians."),
            observed_image("radial_beeswarm", "Minimum radial ratio for every eligible fiber, colored by section",
                           "Each point represents one fiber with complete position calls and a scored nucleus."),
            '<h2>Participant estimates and sensitivity</h2>',
            f'<p>The score-hidden reader agreed with <strong>{data.audit[0]}/{data.audit[1]}</strong> '
            'near-cutoff calls across the full audit. Each cutoff refit recalculates both positives and evaluable '
            'fibers. An unresolved overlap makes a fiber indeterminate unless another nucleus meets the cutoff.</p>']
    for d in models:
        unit = "ratio" if d.radial else "%"
        estimates = participants.loc[participants.model.eq(d.name)].drop(columns=["model", "interval"]).rename(columns={
            "participant": "Participant", "group": "Group", "median": f"Median ({unit})",
            **hdi_columns})
        body.extend([image(d.name, outcome(d) + " with participant 95% HDIs and cohort posterior"),
                     "<details><summary>" + outcome(d) + " · participant estimates</summary>",
                     table(estimates), "</details>"])
    bounds = people[["participant", "evaluable", "indeterminate", "indeterminate_negative_pct",
                     "indeterminate_positive_pct", "section_mean_indeterminate_negative_pct",
                     "section_mean_indeterminate_positive_pct"]].copy()
    bounds.columns = ["Participant", "Evaluable", "Indeterminate", "Pooled lower (%)", "Pooled upper (%)",
                      "Section-mean lower (%)", "Section-mean upper (%)"]
    body += [f'<h2>Prevalence bounds at {data.cutoffs[0]:.2f}</h2><p>Assigning all {people.indeterminate.sum():,} '
             'indeterminate fibers first as negative and then as positive gives these observed bounds. QC-excluded '
             'fibers remain outside the denominator. The pooled columns combine counts within each participant. '
             'The section-mean columns weight their sections equally.</p>', table(bounds),
             '<h2>Internalized nuclear overlaps</h2><p>Each classified fiber–nucleus intersection contributes once. '
             'Shared detections contribute to each fiber they overlap.</p>',
             observed_image("overlap_bars", "Observed internalized overlaps by participant and section",
                            "Counts give internalized overlaps out of all classified overlaps. "
                            "Dots show the observed percentage in each section.")]
    for frame, cols in [(people, ["participant"]), (sections, ["participant", "section"])]:
        body.append(table(frame[[*cols, "internalized", "classified_overlaps", "internalized_overlaps_pct"]].rename(
            columns={"internalized": "Internalized overlaps", "classified_overlaps": "Classified overlaps",
                     "internalized_overlaps_pct": "Internalized (%)"})))
    body += ['<h2>Chain diagnostics and posterior predictions</h2>',
             '<div class="wide">' + table(fits.drop(columns="trace")) + '</div>',
             '<p>Replications preserve observed section sizes. '
             'Section prevalence and participant radial quantiles are on the 0–1 scale. The table counts observed '
             'values outside their central 95% posterior predictive intervals for the selected attempts.</p>']
    misses = checks.assign(outside=~checks.inside).groupby(["model", "statistic"]).outside.agg(["sum", "count"])
    body.append(table(misses.reset_index().rename(columns={"sum": "Outside interval", "count": "Checked"})))
    for row in fits.itertuples():
        base = Path(row.trace)
        params = base.with_name(base.stem + "_diagnostics.csv")
        body.extend([f'<details id="{escape(row.model)}-diagnostics"><summary>{escape(row.model)} · predictions and chains</summary>',
                     table(checks.loc[checks.model.eq(row.model)].drop(columns="model")),
                     image(row.model + "_chains", "Cohort contrast trace and pooled ranks by chain"),
                     f'<p><a href="{row.trace}">Posterior draws</a> · <a href="{params}">Parameter diagnostics</a></p></details>'])
    body += ['<h2>Data and fit records</h2><p>' + ' · '.join(
             f'<a href="{name}.csv">{name.replace("_", " ").capitalize()}</a>' for name in tables)
             + f' · <a href="{roots[models[0].name].relative_to(out)}/effective_config.json">Internalization input hashes and priors</a>'
             + f' · <a href="{roots[CENTRAL].relative_to(out)}/effective_config.json">Central-nucleation input hashes and priors</a></p>']
    tmp = out / "report.tmp"
    tmp.write_text("\n".join(body))
    tmp.replace(out / "report.html")
