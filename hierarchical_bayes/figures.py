"""Section-striped super violins and all-fiber density-shaped super beeswarms."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .cohort import GROUPS, METRICS


def save_figure(fig, directory, name):
    for ext in ("png", "pdf"):
        path = directory / f"{name}.{ext}"
        temp = path.with_suffix(".tmp")
        fig.savefig(temp, format=ext, dpi=175)
        temp.replace(path)
    plt.close(fig)


def annotation(row):
    mark = " *" if row["supported"] else ""
    return (f"{row['change_pct']:+.1f}%  [{row['hdi_low_pct']:+.1f}, {row['hdi_high_pct']:+.1f}]"
            f"   pd {row['direction_probability_pct']:.1f}%{mark}")


def section_palette(a):
    palette = {}
    for person, (_, color) in a.effective["specimens"].items():
        ids = sorted(a.coverage.loc[a.coverage.person == person, "image_id"])
        rgb = np.asarray(to_rgb(color))
        for i, ident in enumerate(ids):
            light = 0 if len(ids) == 1 else np.linspace(-0.2, 0.26, len(ids))[i]
            palette[ident] = rgb * (1 + light) if light < 0 else rgb * (1 - light) + light
    return palette


def legend(ax, a, palette):
    ax.set_axis_off()
    ax.text(0, 1.035, "People and section crops", fontsize=11, weight="bold", transform=ax.transAxes)
    y = 0.99
    for person, (_, color) in a.effective["specimens"].items():
        ids = sorted(a.coverage.loc[a.coverage.person == person, "image_id"])
        ax.scatter(0.038, y, s=52, color=color, edgecolor="#333333", lw=0.8, transform=ax.transAxes)
        ax.text(0.13, y, person, va="center", weight="bold", fontsize=9, transform=ax.transAxes)
        y -= 0.046
        for ident in ids:
            ax.scatter(0.13, y, marker="s", s=32, color=palette[ident], edgecolor="#555555",
                       lw=0.4, transform=ax.transAxes)
            ax.text(0.22, y, ident.rsplit("__", 1)[-1], va="center", fontsize=8, transform=ax.transAxes)
            y -= 0.041
        y -= 0.014


def density_rows(sub, metric, edges, ids, bandwidth):
    rows = []
    for ident in ids:
        log_y = np.log(sub.loc[sub.image_id == ident, metric].values)
        histogram = np.histogram(log_y, bins=edges)[0].astype(float)
        rows.append(gaussian_filter1d(histogram, bandwidth, mode="constant"))
    return np.array(rows)


def swarm_positions(log_y, edges, width, rng):
    # Assign every fiber a position inside its local density envelope. Stable sorting
    # and seeded permutations keep very large swarms deterministic and O(n log n).
    bins = np.clip(np.searchsorted(edges, log_y, side="right") - 1, 0, len(width) - 1)
    order = np.argsort(bins, kind="stable")
    offsets = np.zeros(len(log_y))
    for indices in np.split(order, np.flatnonzero(np.diff(bins[order])) + 1):
        half = width[bins[indices[0]]]
        positions = ((np.arange(len(indices)) + 0.5) / len(indices) * 2 - 1) * half
        offsets[indices] = rng.permutation(positions)
    return offsets


def draw_group(ax, sub, metric, x, style, a, palette, edges, seed):
    ids = sorted(sub.image_id.unique(), key=lambda s: (list(a.effective["specimens"]).index(
        sub.loc[sub.image_id == s, "person"].iloc[0]), s))
    log_y = np.log(sub[metric].to_numpy())
    # A common bandwidth within the group preserves each section's count contribution.
    bandwidth = max(1.0, log_y.std() * len(log_y)**(-0.2) / np.diff(edges)[0])
    density = density_rows(sub, metric, edges, ids, bandwidth)
    total = density.sum(axis=0)
    half = 0.40 * total / total.max()
    heights = np.exp((edges[:-1] + edges[1:]) / 2)
    if style == "super_violin":
        left = x - half
        for ident, stripe in zip(ids, density):
            right = left + 0.80 * stripe / total.max()
            ax.fill_betweenx(heights, left, right, color=palette[ident], lw=0)
            ax.plot(left[total > 0], heights[total > 0], color="#464646", lw=0.45)
            left = right
        ax.plot(left[total > 0], heights[total > 0], color="#464646", lw=0.45)
    else:
        rng = np.random.default_rng(seed)
        offsets = swarm_positions(log_y, edges, half, rng)
        # Mix section drawing order so the final section cannot cover the others.
        order = rng.permutation(len(sub))
        colors = np.array([palette[ident] for ident in sub.image_id])
        ax.scatter(x + offsets[order], sub[metric].to_numpy()[order], s=2.1, c=colors[order],
                   alpha=0.63, linewidths=0, rasterized=True)
    people = [p for p in a.effective["specimens"] if p in set(sub.person)]
    for person, shift in zip(people, np.linspace(-0.22, 0.22, len(people))):
        data = sub.loc[sub.person == person]
        color = a.effective["specimens"][person][1]
        for dx, (ident, med) in zip(np.linspace(-0.022, 0.022, data.image_id.nunique()),
                                    data.groupby("image_id")[metric].median().items()):
            ax.scatter(x + shift + 0.058 + dx, med, marker="^", s=40, color=palette[ident],
                       edgecolor="#222222", lw=0.7, zorder=5)
        ax.scatter(x + shift, data[metric].median(), s=73, color=color, edgecolor="white", lw=2, zorder=6)
        ax.scatter(x + shift, data[metric].median(), s=73, facecolors="none", edgecolor="#202020", lw=0.9, zorder=7)
    return len(sub)


def superplot(a, metric, mode, style, rows, directory, warnings):
    typed = mode == "typed"
    strata = ["type_1", "type_2"] if typed else ["all"]
    palette = section_palette(a)
    name, unit = METRICS[metric]
    fig = plt.figure(figsize=(13 if typed else 10, 7.7), facecolor="white")
    grid = fig.add_gridspec(1, len(strata) + 1, width_ratios=[1] * len(strata) + [0.50],
                            left=0.085, right=0.99, bottom=0.235, top=0.74, wspace=0.20)
    fig.text(0.055, 0.945, name, fontsize=22, weight="bold")
    fig.text(0.055, 0.902, "Fast Myo   /   " + ("Resolved fiber types" if typed else "All accepted fibers") +
             "   /   " + style.replace("_", " "), fontsize=12, color="#414952")
    table = {row["contrast"]: row for row in rows}
    sub = a.fibers.loc[a.fibers.fiber_type != "unresolved"] if typed else a.fibers
    min_log, max_log = np.log(sub[metric].agg(["min", "max"]))
    edges = np.linspace(min_log - 0.04, max_log + 0.04, 280)
    emitted, plotted = [], 0
    for panel, stratum in enumerate(strata):
        ax = fig.add_subplot(grid[0, panel])
        frame = sub if not typed else sub.loc[sub.fiber_type == stratum]
        ticks = []
        for x, group in enumerate(GROUPS):
            data = frame.loc[frame.group == group]
            plotted += draw_group(ax, data, metric, x, style, a, palette, edges, 7023 + panel * 10 + x)
            ticks.append(f"{group}\n{data.person.nunique()} people · {data.image_id.nunique()} sections\n{len(data):,} fibers")
        ax.set_yscale("log")
        ax.set_ylim(np.exp(edges[[0, -1]]))
        ticks_y = [v * 10**k for k in range(-1, 6) for v in (1, 2, 5) if edges[0] <= np.log(v * 10**k) <= edges[-1]]
        ax.yaxis.set_major_locator(FixedLocator(ticks_y))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.yaxis.set_minor_locator(NullLocator())
        if panel == 0:
            ax.set_ylabel(f"{name} ({unit}, log scale)", fontsize=10)
        else:
            ax.tick_params(labelleft=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e2e4e6", lw=0.65)
        ax.set_axisbelow(True)
        ax.set_xticks([0, 1], ticks, fontsize=9, linespacing=1.5)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-0.54, 1.54)
        ax.set_title(stratum.replace("_", " ").capitalize() if typed else "Patient versus control",
                     y=1.157, fontsize=12, weight="bold", pad=0)
        ax.plot([0, 0, 1, 1], [1.01, 1.035, 1.035, 1.01], transform=ax.get_xaxis_transform(),
                clip_on=False, color="#263442", lw=1.1)
        label = annotation(table[stratum])
        ax.text(0.5, 1.054, label, ha="center", transform=ax.transAxes, fontsize=9.5)
        emitted.append((stratum, label))
    legend(fig.add_subplot(grid[0, -1]), a, palette)
    if typed:
        label = annotation(table["interaction"])
        fig.text(0.055, 0.116, "Group-by-type interaction    " + label, fontsize=10, weight="bold")
        emitted.append(("interaction", label))
    fig.text(0.055, 0.077, "Circles show person medians. Triangles show section medians. Each group uses its own maximum plot width.", fontsize=9)
    fig.text(0.055, 0.046, "Brackets show patient/control change, 95% HDI, and probability of direction (pd).  * 95% HDI excludes zero.", fontsize=9)
    if warnings:
        fig.text(0.055, 0.016, "Model check · " + ", ".join(warnings), fontsize=8.5, color="#8f3825")
    base = f"{metric}_{mode}_{style}"
    save_figure(fig, directory, base)
    return [dict(metric=metric, mode=mode, style=style, contrast=k, annotation=v, fibers=plotted,
                 png=f"figures/{base}.png", pdf=f"figures/{base}.pdf") for k, v in emitted]
