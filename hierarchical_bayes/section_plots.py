"""Observed fiber distributions and fitted section contrasts, grouped by participant."""
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from .cohort import GROUPS, METRICS
from .contrasts import STRATA
from atpase.tissues import tissue_names
from .figures import annotation, draw_contrast, draw_group, morphology_parts, save_figure, section_palette


def section_superplot(a, metric, stratum, style, rows, directory):
    name, unit = METRICS[metric]
    sub = a.fibers if stratum == "all" else a.fibers.loc[a.fibers.fiber_type == stratum]
    palette = section_palette(a)
    names = tissue_names(a.coverage.image_id)
    low, high = np.log(a.fibers[metric].agg(["min", "max"]))
    edges = np.linspace(low - .04, high + .04, 280)
    ticks = [v * 10.**k for k in range(int(np.floor(low / np.log(10))), int(np.ceil(high / np.log(10))) + 1)
             for v in (1, 2, 5) if edges[0] <= np.log(v * 10.**k) <= edges[-1]]
    columns = min(4, int(rows.groupby("group").size().max()))
    heights = [int(np.ceil(rows.group.eq(g).sum()/columns)) for g in GROUPS]
    height = 4.5 * sum(heights) + 1.4
    fig = plt.figure(figsize=(4.6 * columns + 1, height), facecolor="white")
    grid = fig.add_gridspec(sum(heights), columns, left=.08, right=.985, bottom=1.6/height, top=1-2.18/height,
                            wspace=.20, hspace=1.02)
    fig.text(.055, 1-.53/height, name, fontsize=22, weight="bold")
    fig.text(.055, 1-.93/height, f"Fast Myo   /   {STRATA[stratum]}   /   Within-person sections   /   "
             + style.replace("_", " "), fontsize=12, color="#414952")
    manifest = []
    for i, group in enumerate(GROUPS):
        for j, row in enumerate(rows.loc[rows.group == group].itertuples()):
            ax = fig.add_subplot(grid[sum(heights[:i]) + j//columns, j%columns])
            if j == 0:
                fig.text(.055, ax.get_position().y1 + .74/height, group + "s", weight="bold", fontsize=15)
            if j % columns == 0:
                ax.set_ylabel(f"{name} ({unit}, log scale)", fontsize=9)
            ax.set(yscale="log", ylim=np.exp(edges[[0, -1]]))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="y", labelleft=j % columns == 0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e2e4e6", lw=.65)
            ax.set_axisbelow(True)
            ax.text(0, 1.14, row.person, transform=ax.transAxes, weight="bold", fontsize=12)
            if row.status == "Estimated":
                draw_contrast(ax, (0, 1.03), morphology_parts(row._asdict()))
                caption = annotation(row._asdict())
            else:
                caption = row.status
                ax.text(0, 1.035, caption, transform=ax.transAxes, fontsize=10)

            data = sub.loc[(sub.person == row.person) & sub.image_id.isin([row.section_a,row.section_b])]
            counts = data.image_id.value_counts()
            labels = ("a", "b") if pd.notna(row.section_b) else ("a",)
            positions = (-.27, .27) if len(labels) == 2 else (0,)
            ax.set_xlim(-.55, .55)
            tick_labels, section_order = [], []
            for x, label in zip(positions, labels):
                ident = getattr(row, f"section_{label}")
                count = getattr(row, f"n_{label}")
                median = getattr(row, f"observed_median_{label}")
                if count != counts.get(ident, 0):
                    raise ValueError(f"{ident}: plotted fiber count disagrees with section inventory")
                if count:
                    section_order.append(ident)
                ax.plot([x - .065, x + .065], [-.043, -.043], transform=ax.get_xaxis_transform(),
                        color=palette[ident], lw=4, solid_capstyle="butt", clip_on=False, label=ident)
                median_text = f"{median:,.1f}" if count else "—"
                tick_labels.append(f"{names[ident]}\nn = {count:,}\nMedian {median_text}")
            if len(section_order) != len(counts):
                raise ValueError(f"{row.person}: fibers from a section outside the comparison")
            panel_count = 0
            if section_order:
                seed = a.config["sampling"]["seed"] + i * columns + j
                panel_count = draw_group(ax, data, metric, 0, style, a, palette, edges, seed,
                                         section_order=section_order)
            ax.set_xticks(positions, tick_labels, fontsize=9, linespacing=1.45)
            ax.tick_params(axis="x", length=0, pad=14)
            manifest.append(dict(metric=metric, mode=row.mode, style=style, contrast=f"{stratum}/{row.person}/{names[row.section_a]}/{names.get(row.section_b, '—')}",
                                 comparison="within_person_sections", person=row.person, stratum=stratum,
                                 annotation=caption, fibers=len(sub), panel_fibers=panel_count))

    encoding = ("Band widths show each section’s contribution to the pooled density." if style == "super_violin"
                else "Each point represents one fiber, colored by section.")
    fig.text(.055, .58/height, encoding + " Circles mark participant medians. Triangles mark section medians.", fontsize=10)
    fig.text(.055, .31/height, "Δ compares fitted medians for the right tissue relative to the left. "
             "Brackets give the 95% HDI. pd = probability of direction.", fontsize=10)
    path = save_figure(fig, directory / f"{style}s", f"{metric}_{stratum}_within_person_sections_{style}")
    for item in manifest:
        item["png"] = path.relative_to(directory.parent).as_posix()
    return manifest
