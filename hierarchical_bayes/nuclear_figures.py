"""Observed H&E distributions, participant counts and fitted cohort contrasts."""
import numpy as np
from itertools import cycle
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from atpase.tissues import tissue_names

from .central_prevalence import CENTRAL
from .cohort import GROUPS
from .figures import contrast_parts, draw_contrast, draw_group, legend, plt, section_palette


def nuclear_parts(row, unit, digits):
    pd_pct = 100 * max(row.probability, 1 - row.probability)
    return contrast_parts(row["median"], row.low, row.high, pd_pct, unit, digits)


def radial_figure(a, observations, coverage, palette, contrast, check_note, style):
    fig = plt.figure(figsize=(10.8, max(8, .35*(len(coverage)+len(a.superplot_colors)))))
    grid = fig.add_gridspec(1, 2, width_ratios=(3.4, 1), left=.08, right=.985,
                            bottom=.22, top=.79, wspace=.16)
    ax = fig.add_subplot(grid[0])
    ax.set(xlim=(-.5, 1.5), ylim=(0, 1), ylabel="Minimum radial ratio")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e4e6", lw=.65)
    ax.set_axisbelow(True)
    ticks = []
    for x, group in enumerate(GROUPS):
        frame = observations.loc[observations.group.eq(group)]
        draw_group(ax, frame, "minimum", x, style, a, palette, np.linspace(0, 1, 281),
                   a.config["sampling"]["seed"] + x)
        ticks.append(f"{group}s\n{frame.person.nunique()} people · {frame.image_id.nunique()} sections"
                     f"\n{len(frame):,} fibers")
    ax.set_xticks(range(len(ticks)), ticks, linespacing=1.4)
    ax.tick_params(axis="x", length=0, pad=8)
    medians = observations.groupby("person").minimum.median().to_dict()
    medians.update(observations.groupby("image_id").minimum.median())
    legend(fig.add_subplot(grid[1]), a, palette, coverage, medians)

    fig.text(.055, .947, "Minimum nuclear radial ratio", fontsize=21, weight="bold")
    fig.text(.055, .905, f"H&E   /   {style.replace('_', ' ').capitalize()}   /   {len(observations):,} fibers",
             fontsize=12, color="#414952")
    draw_contrast(fig, (.055, .847), nuclear_parts(contrast, "", 3))
    encoding = ("Band widths show each section’s contribution to the density." if style == "super_violin"
                else "Each point shows one fiber in its section’s color.")
    fig.text(.055, .098, encoding + " Circles mark participant medians and triangles mark section medians.", fontsize=10)
    fig.text(.055, .062, "Δ is the patient minus control mean radial ratio. Brackets give the 95% HDI. pd = probability of direction.",
             fontsize=10)
    fig.text(.055, .026, check_note, fontsize=10, color="#883920")
    return fig


def bar_panel(ax, sections, numerator, denominator, colors, palette, count_label):
    """Pool section counts for each bar and retain the individual section rates as dots."""
    ticks, labels = [], []
    names = tissue_names(sections.section)
    markers = dict(zip(sorted(set(names.values()), key=lambda n: int(n.split("-")[1])),
                       cycle(("o", "^", "D", "s", "v", "P", "X", "*", "<", ">", "h", "p"))))
    y = 0
    for group in GROUPS:
        members = sections.loc[sections.group.eq(group)]
        ax.text(0, y, group + "s", transform=ax.get_yaxis_transform(), va="center",
                weight="bold", fontsize=11, backgroundcolor="white")
        for person in colors:
            local = members.loc[members.participant.eq(person)].sort_values(
                "section", key=lambda s: s.map(lambda ident: int(names[ident].split("-")[1])))
            if local.empty:
                continue
            y += 1
            ticks.append(y)
            labels.append(person)
            positive, total = local[[numerator, denominator]].sum()
            if total:
                ax.barh(y, 100 * positive / total, height=.66, color=colors[person], alpha=.65)
            offsets = [0] if len(local) == 1 else np.linspace(-.20, .20, len(local))
            for dy, (_, section) in zip(offsets, local.iterrows()):
                if section[denominator]:
                    ax.scatter(100 * section[numerator] / section[denominator], y + dy,
                               color=palette[section.section], marker=markers[names[section.section]],
                               s=32, edgecolor="#263442", lw=.85, zorder=3)
            ax.text(1.04, y, f"{positive:,} / {total:,}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=10)
        y += 1.25
    ax.text(1.04, 0, count_label, transform=ax.get_yaxis_transform(), va="center", fontsize=9, weight="bold")
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - .55, -.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e2e4e6", lw=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [Line2D([], [], linestyle="", marker=m, color="#51606A", label=n) for n, m in markers.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.14),
              ncol=min(6,len(handles)), frameon=False, fontsize=9)


def percent_ticks(axes, positive, total):
    maximum = (100 * positive / total.replace(0, np.nan)).max()
    ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, max(1., maximum))
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlim(0, ticks[-1])


def prevalence_figure(counts, model, contrasts, colors, palette):
    fig, ax = plt.subplots(figsize=(10.8, max(7.1,counts.participant.nunique()*1.25)))
    fig.subplots_adjust(left=.08, right=.78, bottom=.28, top=.71)
    central = model.name == CENTRAL
    title = "Fibers with a central nucleus" if central else "Fibers with an internalized nucleus"
    fig.text(.025, .935, title, fontsize=21, weight="bold")
    local = counts.loc[counts.cutoff.eq(model.cutoff)]
    bar_panel(ax, local, "positive", "n", colors, palette, "Positive / evaluable")
    fig.text(.025, .877, f"Minimum radial ratio < {model.cutoff:.2f}   ·   Patient − control",
             fontsize=14)
    draw_contrast(fig, (.025, .808), nuclear_parts(contrasts.loc[model.name], " pp", 1))
    ax.set_xlabel("Positive fibers (%)")
    percent_ticks([ax], local.positive, local.n)
    fig.text(.025, .12, "Bars pool fiber counts within participants. Symbols show individual tissues. "
             "Readable fibers with zero retained nuclei count as negative.", fontsize=10)
    weighting = ("The model weights sections equally within each participant and participants equally within each group."
                 if central else f"Each fitted difference weights the {counts.participant.nunique()} people equally "
                 "within their groups and uses the fibers evaluable at that cutoff.")
    fig.text(.025, .085, weighting, fontsize=10)
    fig.text(.025, .04, "pp = percentage points. Brackets give the 95% HDI. pd = probability of direction. * HDI excludes zero.", fontsize=10)
    return fig


def overlap_figure(sections, cutoff, colors, palette):
    fig, ax = plt.subplots(figsize=(10.8, max(5.8,sections.participant.nunique()*1.25)))
    fig.subplots_adjust(left=.095, right=.69, bottom=.29, top=.79)
    fig.text(.055, .92, "Internalized nuclear overlaps", fontsize=20, weight="bold")
    fig.text(.055, .855, f"H&E   /   Observed overlaps at radial ratio ≤ {cutoff:.2f}", fontsize=12)
    bar_panel(ax, sections, "internalized", "classified_overlaps", colors, palette, "Internalized / classified")
    percent_ticks([ax], sections.internalized, sections.classified_overlaps)
    ax.set_xlabel("Internalized overlaps (%)")
    fig.text(.055, .09, "Bars pool classified overlaps within each participant. Dots show individual sections.", fontsize=10)
    fig.text(.055, .045, "A shared nucleus contributes once to each fiber it overlaps.", fontsize=10)
    return fig


def observed_figures(a, models, sections, cutoff_counts, contrasts, check_note):
    coverage = sections[["section", "participant", "group"]].rename(
        columns={"section": "image_id", "participant": "person"})
    palette = section_palette(a, coverage)
    fitted = contrasts.set_index("model")
    radial = next(d for d in models if d.name == "radial")
    observations = radial.observations[["section", "minimum"]].rename(columns={"section": "image_id"}).merge(
        coverage, on="image_id", validate="many_to_one")
    for style in ("super_violin", "beeswarm"):
        yield "radial_" + style, radial_figure(a, observations, coverage, palette, fitted.loc[radial.name], check_note, style)
    binary = [d for d in models if not d.radial and d.name != CENTRAL]
    yield "prevalence_bars", prevalence_figure(cutoff_counts, binary[0], fitted, a.superplot_colors, palette)
    for d in models:
        if d.name == CENTRAL:
            counts = d.sections.merge(d.cells, on="section", validate="one_to_one").assign(cutoff=d.cutoff)
            yield "central_prevalence_bars", prevalence_figure(counts, d, fitted, a.superplot_colors, palette)
    yield "overlap_bars", overlap_figure(sections, binary[0].cutoff, a.superplot_colors, palette)
