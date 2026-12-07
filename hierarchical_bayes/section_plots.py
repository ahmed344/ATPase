"""Observed fiber distributions and fitted section contrasts, grouped by participant."""
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from .cohort import GROUPS, METRICS
from .contrasts import STRATA
from .figures import draw_group, save_figure, section_palette


def section_superplot(a, metric, stratum, style, rows, directory):
    name, unit = METRICS[metric]
    sub = a.fibers if stratum == "all" else a.fibers.loc[a.fibers.fiber_type == stratum]
    palette = section_palette(a)
    low, high = np.log(a.fibers[metric].agg(["min", "max"]))
    edges = np.linspace(low - .04, high + .04, 280)
    ticks = [v * 10.**k for k in range(int(np.floor(low / np.log(10))), int(np.ceil(high / np.log(10))) + 1)
             for v in (1, 2, 5) if edges[0] <= np.log(v * 10.**k) <= edges[-1]]
    columns = int(rows.groupby("group").size().max())
    fig = plt.figure(figsize=(3.25 * columns + 1, 10.4), facecolor="white")
    grid = fig.add_gridspec(len(GROUPS), columns, left=.08, right=.985, bottom=.155, top=.79,
                            wspace=.20, hspace=1.02)
    fig.text(.055, .949, name, fontsize=22, weight="bold")
    fig.text(.055, .911, f"Fast Myo   /   {STRATA[stratum]}   /   Within-person sections   /   "
             + style.replace("_", " "), fontsize=12, color="#414952")
    manifest = []
    for i, group in enumerate(GROUPS):
        for j, row in enumerate(rows.loc[rows.group == group].itertuples()):
            ax = fig.add_subplot(grid[i, j])
            if j == 0:
                fig.text(.055, ax.get_position().y1 + .071, group + "s", weight="bold", fontsize=15)
                ax.set_ylabel(f"{name} ({unit}, log scale)", fontsize=9)
            ax.set(yscale="log", ylim=np.exp(edges[[0, -1]]))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="y", labelleft=j == 0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e2e4e6", lw=.65)
            ax.set_axisbelow(True)
            ax.text(0, 1.14, row.person, transform=ax.transAxes, weight="bold", fontsize=12)
            if row.status == "Estimated":
                estimate = f"B vs A  {row.change_pct:+.1f}%"
                detail = (f"95% HDI [{row.hdi_low_pct:+.1f}, {row.hdi_high_pct:+.1f}]%"
                          f"   ·   pd {row.direction_probability_pct:.1f}%")
                ax.text(1, 1.14, estimate, transform=ax.transAxes, ha="right", fontsize=10, weight="bold")
                caption = estimate + "   " + detail
            else:
                detail = caption = row.status
            ax.text(0, 1.035, detail, transform=ax.transAxes, fontsize=9)

            data = sub.loc[sub.person == row.person]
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
                pos = (getattr(row, f"x_{label}_px"), getattr(row, f"y_{label}_px"))
                median_text = f"{median:,.1f}" if count else "—"
                tick_labels.append(f"{label.upper()}   ({pos[0]}, {pos[1]})\nn = {count:,}\nMedian {median_text}")
            if len(section_order) != len(counts):
                raise ValueError(f"{row.person}: fibers from a section outside the comparison")
            panel_count = 0
            if section_order:
                seed = a.config["sampling"]["seed"] + i * columns + j
                panel_count = draw_group(ax, data, metric, 0, style, a, palette, edges, seed,
                                         section_order=section_order)
            ax.set_xticks(positions, tick_labels, fontsize=9, linespacing=1.45)
            ax.tick_params(axis="x", length=0, pad=14)
            manifest.append(dict(metric=metric, mode=row.mode, style=style, contrast=f"{stratum}/{row.person}",
                                 comparison="within_person_sections", person=row.person, stratum=stratum,
                                 annotation=caption, fibers=len(sub), panel_fibers=panel_count))

    encoding = ("Band widths show each section’s contribution to the pooled density." if style == "super_violin"
                else "Each point represents one fiber, colored by section.")
    fig.text(.055, .056, encoding + " Circles mark participant medians. Triangles mark section medians.", fontsize=10)
    fig.text(.055, .030, "Coordinates (x, y) give the crop origin in level-0 slide pixels. "
             "B vs A compares the fitted medians. HDI = highest-density interval. "
             "pd = probability of direction.", fontsize=10)
    path = save_figure(fig, directory / f"{style}s", f"{metric}_{stratum}_within_person_sections_{style}")
    for item in manifest:
        item["png"] = path.relative_to(directory.parent).as_posix()
    return manifest
