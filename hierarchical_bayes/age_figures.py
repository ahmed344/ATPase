"""Observed age-group panels with annotations from separate two-biopsy fits."""
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from atpase.nuclear_display import strict_counts
from atpase.tissues import tissue_names, tissue_order
from .cohort import METRICS
from .contrasts import STRATA
from .diagnostic_plots import ranked_shares
from .figures import contrast_parts, draw_contrast, draw_group, save_figure


NUCLEAR = {"internalization": "Fibers with an internalized nucleus",
           "centralization": "Fibers with a central nucleus", "radial": "Minimum nuclear radial ratio"}
PREVALENCE = ("internalization", "centralization")
TISSUE_MARKERS = {"Tissue-1": "^", "Tissue-2": "s", "Tissue-3": "D"}


def outcome_title(metric, stratum):
    if metric in METRICS:
        return f"{METRICS[metric][0]} · {STRATA[stratum]}"
    return NUCLEAR[metric]


def parts(row):
    unit, digits = {"%": ("%", 1), "pp": (" pp", 1), "ratio": ("", 3)}[row["unit"]]
    return contrast_parts(row["estimate"], row["low"], row["high"], row["pd_pct"], unit, digits)


def section_counts(a, nuclear):
    he = nuclear.sections[["section", "participant", "group", "benchmark", "excluded"]].copy()
    for metric, cutoff in zip(PREVALENCE, [nuclear.cutoffs[0], a.config["nuclear"]["central_cutoff"]]):
        counts = strict_counts(nuclear.fibers, cutoff)
        he[metric + "_positive"] = he.section.map(counts.positive)
        he[metric + "_n"] = he.section.map(counts.n)
        he[metric + "_indeterminate"] = he.benchmark - he.excluded - he[metric + "_n"]
    he["radial_n"] = he.section.map(nuclear.fibers.groupby("section").radial_eligible.sum())
    return he.rename(columns={"section": "image_id", "participant": "person"})


def observations(a, nuclear, coverage, metric, stratum):
    if metric in METRICS:
        data = a.fibers if stratum == "all" else a.fibers.loc[a.fibers.fiber_type.eq(stratum)]
        return data, a.coverage
    if metric in PREVALENCE:
        return None, coverage
    data = nuclear.fibers.loc[nuclear.fibers.radial_eligible, ["section", "participant", "minimum"]]
    return data.rename(columns={"section": "image_id", "participant": "person", "minimum": "radial"}), coverage


def age_figure(a, panels, ages, frame, coverage, metric, stratum, style, contrasts, cutoffs, out, *, tissue_colors):
    binary = metric in PREVALENCE
    bar = style == "bars"
    names = tissue_names(coverage.image_id)
    palette = {row.image_id: tissue_colors[row.person][names[row.image_id]] for row in coverage.itertuples()}
    markers = {ident: TISSUE_MARKERS[name] for ident, name in names.items()}
    symbols = {ident: dict(marker=markers[ident], color=palette[ident], s=58, edgecolor="#202a34", linewidth=.7)
               for ident in names}
    colors = a.superplot_colors
    widths = [1 + len(p["patients"]) for p in panels.values()]
    fig, axes = plt.subplots(1, len(panels), squeeze=False, figsize=(2.65 * sum(widths) + 1.4, 8),
                             gridspec_kw={"width_ratios": widths}, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.31, top=.69, wspace=.16)
    title = outcome_title(metric, stratum)
    fig.text(.05, .955, title, size=21, weight="bold")
    stain = "Fast Myo" if metric in METRICS else "H&E"
    subtitle = {"super_violin": "Super violins", "beeswarm": "Fiber beeswarms", "bars": "Observed biopsy summaries"}[style]
    if binary:
        subtitle += f"  ·  Minimum radial ratio < {cutoffs[metric]:g}"
    fig.text(.05, .913, f"{stain}  /  {subtitle}", size=12, color="#485766")
    if binary:
        y_label = "Positive fibers (%)"
    elif metric in METRICS:
        y_label = f"{METRICS[metric][0]} ({METRICS[metric][1]})"
    else:
        y_label = "Minimum radial ratio"
    axes[0, 0].set_ylabel(y_label)
    if not bar:
        edges = np.linspace(0, 1, 281)
        if metric in METRICS:
            low, high = np.log(frame[metric].agg(["min", "max"]))
            edges = np.linspace(low - .04, high + .04, 281)
            axes[0, 0].set(yscale="log", ylim=np.exp(edges[[0, -1]]))
            ticks = [v * 10.**k for k in range(-2, 7) for v in (1, 2, 5)
                     if edges[0] <= np.log(v * 10.**k) <= edges[-1]]
            axes[0, 0].yaxis.set_major_locator(FixedLocator(ticks))
            axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
        else:
            axes[0, 0].set_ylim(0, 1)
    emitted = []
    for ax, (panel, roster) in zip(axes[0], panels.items()):
        members = [roster["control"], *roster["patients"]]
        ax.set_xlim(-.60, len(members) - .40)
        ax.set_title(panel, loc="left", y=1.41, fontsize=14, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(axis="y", color="#e2e4e6", lw=.65)
        ax.set_axisbelow(True)
        ticklabels = []
        counts = {}
        for x, person in enumerate(members):
            tissues = coverage.loc[coverage.person.eq(person)].sort_values("image_id", key=lambda s: s.map(tissue_order))
            ids = tissues.image_id.tolist()
            if binary:
                num, den = tissues[metric + "_positive"], tissues[metric + "_n"]
                total = int(den.sum())
                summary = 100 * num.sum() / total
                tissue_values = 100 * num.to_numpy() / den.to_numpy()
                count_label = f"{num.sum():,} / {total:,}"
            else:
                data = frame.loc[frame.person.eq(person)]
                total = len(data)
                expected = tissues["radial_n" if metric == "radial" else stratum].sum()
                if total != expected:
                    raise ValueError(f"{person}: plotted fibers disagree with {metric}/{stratum} coverage")
                count_label = f"n = {total:,}"
                statistic = "mean" if metric == "radial" else "median"
                summary = data[metric].agg(statistic)
                tissue_values = data.groupby("image_id")[metric].agg(statistic).reindex(ids).to_numpy()
            if bar:
                ax.bar(x, summary, width=.6, color=colors[person], alpha=.45)
                offsets = np.linspace(-.14, .14, len(ids)) if len(ids) > 1 else [0]
                for ident, dx, value in zip(ids, offsets, tissue_values, strict=True):
                    ax.scatter(x + dx, value, **symbols[ident], zorder=4)
            else:
                present = set(data.image_id)
                available = [ident for ident in ids if ident in present]
                if available:
                    draw_group(ax, data, metric, x, style, a, palette, edges, a.config["sampling"]["seed"] + x,
                               section_order=available, section_markers=markers)
            counts[person] = total
            ticklabels.append(f"{person} · {ages[person]}\n{count_label}")
            for i, ident in enumerate(ids):
                y = -.24 - .072 * i
                ax.scatter(x - .19, y, **symbols[ident], transform=ax.get_xaxis_transform(), clip_on=False)
                ax.text(x - .12, y, names[ident], va="center", size=9, transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(members)), ticklabels, linespacing=1.4)
        for i, patient in enumerate(roster["patients"], 1):
            row = contrasts.loc[(patient, roster["control"])]
            y = 1.035 + (i - 1) * .19
            ax.plot([0, 0, i, i], [y-.025, y, y, y-.025], transform=ax.get_xaxis_transform(),
                    clip_on=False, lw=1.1, color="#263442")
            label = parts(row)
            left, right = ax.get_xlim()
            midpoint = (i / 2 - left) / (right - left)
            draw_contrast(ax, (midpoint, y + .02), label, centered=True)
            emitted.append(dict(panel=panel, patient=patient, control=roster["control"], metric=metric,
                                stratum=stratum, style=style, annotation="  ".join(label), bracket_height=y,
                                patient_n=counts[patient], control_n=counts[roster["control"]]))
    if bar:
        axes[0, 0].set_ylim(bottom=0)
    if bar:
        statistic = "percentages" if binary else "means" if metric == "radial" else "medians"
        caption = f"Bars show biopsy {statistic}. Symbols show tissue {statistic}."
        if binary:
            caption += " Counts give positive / evaluable fibers."
    else:
        encoding = "Violin bands show each tissue’s share of the density." if style == "super_violin" else (
            "Each point represents one fiber.")
        caption = f"{encoding} Circles mark biopsy medians. Outlined tissue symbols mark tissue medians."
    fig.text(.05, .087, caption, size=10)
    delta = {"%": "percent difference in fitted median", "pp": "difference in prevalence (percentage points)",
             "ratio": "difference in mean minimum radial ratio"}[contrasts.iloc[0].unit]
    fig.text(.05, .045, f"Δ = patient relative to control, {delta}. Brackets give the 95% HDI. "
             "pd = probability of direction. * HDI excludes zero.", size=10)
    path = save_figure(fig, out / "figures" / style, f"{metric}_{stratum}").relative_to(out).as_posix()
    return [dict(row, png=path) for row in emitted]


def chain_plot(task, effects, out):
    fig, axes = plt.subplots(len(effects), 2, figsize=(10, 1.5 + 2.8 * len(effects)), squeeze=False,
                             layout="constrained")
    for (stratum, values), (trace, rank) in zip(effects.items(), axes):
        edges, shares = ranked_shares(values)
        for i, (chain, heights) in enumerate(zip(values, shares)):
            trace.plot(chain, lw=.4, alpha=.7)
            rank.stairs(heights, edges, label=f"Chain {i + 1}")
        trace.set(xlabel="Retained draw", ylabel="Δ", title=STRATA[stratum])
        rank.axhline(1, ls="--", color="#425260", lw=.8)
        rank.set(xlabel="Pooled posterior rank", ylabel="Relative frequency")
        rank.legend(ncol=2, fontsize=8)
    fig.suptitle(f"{task.pair} · {outcome_title(task.metric, 'all').split(' · ')[0]}")
    return save_figure(fig, out / task.pair / "diagnostics", task.name).relative_to(out).as_posix()
