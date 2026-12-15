"""Section-striped super violins and all-fiber density-shaped super beeswarms."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.markers import MarkerStyle
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .cohort import GROUPS, METRICS, TYPE_COMPARISONS, select_fibers
from atpase.tissues import tissue_names, tissue_order


def save_figure(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    temp = path.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=175)
    temp.replace(path)
    plt.close(fig)
    return path


def contrast_parts(estimate, low, high, pd_pct, unit="%", digits=1):
    mark = " *" if low > 0 or high < 0 else ""
    return (f"Δ {estimate:+.{digits}f}{unit}", f"[{low:+.{digits}f}, {high:+.{digits}f}]",
            f"pd {pd_pct:.1f}%{mark}")


def morphology_parts(row):
    return contrast_parts(row["change_pct"], row["hdi_low_pct"], row["hdi_high_pct"],
                          row["direction_probability_pct"])


def annotation(row):
    return "  ".join(morphology_parts(row))


def draw_contrast(parent, xy, parts, *, centered=False):
    """Keep the interval separately colored and the annotation aligned at export DPI."""
    transform = parent.transAxes if hasattr(parent, "transAxes") else parent.transFigure
    labels = [TextArea(label, textprops=dict(size=12, weight="bold", color=color))
              for label, color in zip(parts, ("#24313C", "#17365D", "#24313C"))]
    box = HPacker(children=labels, align="baseline", pad=0, sep=6)
    artist = AnnotationBbox(box, xy, xycoords=transform, frameon=False, pad=0,
                            box_alignment=(.5 if centered else 0, 0), annotation_clip=False)
    parent.add_artist(artist)
    return artist


def section_palette(a, coverage=None):
    coverage = a.coverage if coverage is None else coverage
    palette = {}
    for person, color in a.superplot_colors.items():
        ids = sorted(coverage.loc[coverage.person == person, "image_id"], key=tissue_order)
        rgb = np.asarray(to_rgb(color))
        shades = [0] if len(ids) == 1 else np.linspace(-0.2, 0.26, len(ids))
        for ident, light in zip(ids, shades):
            palette[ident] = rgb * (1 + light) if light < 0 else rgb * (1 - light) + light
    return palette


def legend(ax, a, palette, coverage=None, medians=None):
    coverage = a.coverage if coverage is None else coverage
    names = tissue_names(coverage.image_id)
    ax.set_axis_off()
    title = "People and tissues" if medians is None else "Person / tissue"
    ax.text(0, 1.035, title, fontsize=11, weight="bold", transform=ax.transAxes)
    if medians is not None:
        ax.text(.99, 1.035, "Median", ha="right", fontsize=11, weight="bold", transform=ax.transAxes)
    spacing = min(1., .99 / (.060*len(a.superplot_colors) + .041*len(coverage)))
    y = 0.99
    for person, color in a.superplot_colors.items():
        ids = sorted(coverage.loc[coverage.person == person, "image_id"], key=tissue_order)
        ax.scatter(0.038, y, s=52, color=color, edgecolor="#333333", lw=0.8, transform=ax.transAxes)
        ax.text(0.13, y, person, va="center", weight="bold", fontsize=9, transform=ax.transAxes)
        if medians is not None:
            ax.text(.99, y, f"{medians[person]:.3f}" if person in medians else "—", va="center", ha="right", weight="bold",
                    fontsize=9, transform=ax.transAxes)
        y -= 0.046 * spacing
        for ident in ids:
            ax.scatter(0.13, y, marker="s" if medians is None else "^", s=32, color=palette[ident], edgecolor="#555555",
                       lw=0.4, transform=ax.transAxes)
            ax.text(0.22, y, names[ident], va="center", fontsize=9, transform=ax.transAxes)
            if medians is not None:
                ax.text(.99, y, f"{medians[ident]:.3f}" if ident in medians else "—", va="center", ha="right", fontsize=8, transform=ax.transAxes)
            y -= 0.041 * spacing
        y -= 0.014 * spacing


def swarm_positions(values, edges, width, rng):
    # Assign every fiber a position inside its local density envelope. Stable sorting
    # and seeded permutations keep very large swarms deterministic and O(n log n).
    bins = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(width) - 1)
    order = np.argsort(bins, kind="stable")
    offsets = np.zeros(len(values))
    for indices in np.split(order, np.flatnonzero(np.diff(bins[order])) + 1):
        half = width[bins[indices[0]]]
        positions = ((np.arange(len(indices)) + 0.5) / len(indices) * 2 - 1) * half
        offsets[indices] = rng.permutation(positions)
    return offsets


def draw_violin(ax, sub, metric, x, ids, density, heights, a, palette, *, section_markers=None):
    markers = dict.fromkeys(ids, "^") if section_markers is None else section_markers
    total = density.sum(axis=0)
    scale = 0.80 / total.max()
    left = x - scale * total / 2
    bounds = np.vstack([left, left + np.cumsum(scale * density, axis=0)])
    for i, ident in enumerate(ids):
        ax.fill_betweenx(heights, bounds[i], bounds[i + 1], color=palette[ident], lw=0)
    for boundary in bounds:
        ax.plot(boundary[total > 0], heights[total > 0], color="#464646", lw=0.45)

    # Interpolate along the measurement axis on which the bands were drawn.
    transform_y = ax.yaxis.get_transform().transform
    axis_heights = transform_y(heights)
    points = 72 / ax.figure.dpi
    screen_edges = np.array([ax.transData.transform(np.column_stack((edge, heights))) * points
                             for edge in bounds])
    anchors = []

    def add_anchor(median, first, last, fraction, marker, color, nested_section=None):
        axis_median = transform_y(median)
        lo = np.interp(axis_median, axis_heights, bounds[first])
        hi = np.interp(axis_median, axis_heights, bounds[last + 1])
        center = lo + fraction * (hi - lo)
        if section_markers is not None and marker == "o" and first < last:
            # Place the biopsy circle between bands, leaving their centers for tissue medians.
            inner_edges = [np.interp(axis_median, axis_heights, edge) for edge in bounds[first + 1:last + 1]]
            center = min(inner_edges, key=lambda edge: abs(edge - center))
        # A sloping edge can pass close above or below a median even in a wide horizontal slice.
        xy = ax.transData.transform((center, median)) * points
        sides = screen_edges[[first, last + 1]]
        segments = np.diff(sides, axis=1)
        delta = xy - sides[:, :-1]
        t = np.clip((delta * segments).sum(axis=2) / (segments**2).sum(axis=2), 0, 1)
        clearance = np.linalg.norm(delta - t[:, :, None] * segments, axis=2).min()
        anchors.append((center, median, clearance, marker, color, nested_section))

    index = {ident: i for i, ident in enumerate(ids)}
    for person, fibers in sub.groupby("person", sort=False):
        sections = fibers.groupby("image_id")[metric].median()
        sections = sections.loc[[ident for ident in ids if ident in sections.index]]
        first, last = index[sections.index[0]], index[sections.index[-1]]
        single = len(sections) == 1
        add_anchor(fibers[metric].median(), first, last, .5, "o", a.superplot_colors[person],
                   sections.index[0] if single else None)
        if not single:
            # Give the person circle space between the outer section symbols.
            for (ident, median), fraction in zip(sections.items(), np.linspace(.43, .57, len(sections))):
                add_anchor(median, index[ident], index[ident], fraction, markers[ident], palette[ident])

    # Limit each symbol by its closest band edge and neighboring median in display space.
    centers = ax.transData.transform([(m[0], m[1]) for m in anchors]) * points
    distances = np.linalg.norm(centers[:, None] - centers, axis=-1)
    np.fill_diagonal(distances, np.inf)
    for anchor, nearest in zip(anchors, distances.min(axis=1)):
        center, median, clearance, marker, color, nested_section = anchor
        desired = 8.5 if marker == "o" else 6.3
        if nested_section is not None and section_markers is not None:
            desired = 12
        # Bound the corners of noncircular markers as well as a circle's rim.
        radius_factor = .5 if marker == "o" else np.sqrt(.5)
        diameter = max(1.0, min(desired, .96 * min(clearance, nearest / 2) / radius_factor))
        outline = min(.7, diameter * .10)
        ax.scatter(center, median, marker=marker, s=(diameter - outline)**2, color=color,
                   edgecolor="#202a34", lw=outline, zorder=6)
        if nested_section is not None:
            ax.scatter(center, median, marker=markers[nested_section], s=(diameter * .51)**2,
                       color=palette[nested_section], edgecolor="white", lw=outline, zorder=7)


def draw_group(ax, sub, metric, x, style, a, palette, edges, seed, *, section_order=None, section_markers=None):
    ids = section_order
    if ids is None:
        ids = sorted(sub.image_id.unique(), key=lambda s: (list(a.effective["specimens"]).index(
            sub.loc[sub.image_id == s, "person"].iloc[0]), tissue_order(s)))
    logarithmic = ax.get_yscale() == "log"
    values = sub[metric].to_numpy()
    axis_values = np.log(values) if logarithmic else values
    # A common bandwidth within the group preserves each section's count contribution.
    bandwidth = max(1.0, axis_values.std() * len(values)**(-0.2) / np.diff(edges)[0])
    histograms = [np.histogram(axis_values[sub.image_id == ident], bins=edges)[0] for ident in ids]
    density = gaussian_filter1d(np.asarray(histograms, dtype=float), bandwidth, axis=1,
                                mode="constant" if logarithmic else "reflect")
    heights = (edges[:-1] + edges[1:]) / 2
    if logarithmic:
        heights = np.exp(heights)
    if style == "super_violin":
        draw_violin(ax, sub, metric, x, ids, density, heights, a, palette, section_markers=section_markers)
        return len(sub)

    total = density.sum(axis=0)
    half = 0.40 * total / total.max()
    rng = np.random.default_rng(seed)
    offsets = swarm_positions(axis_values, edges, half, rng)
    # Mix section drawing order so the final section cannot cover the others.
    order = rng.permutation(len(sub))
    ordered_ids = sub.image_id.to_numpy()[order]
    swarm = ax.scatter(x + offsets[order], values[order], s=2.1 if section_markers is None else 5,
                       c=[palette[ident] for ident in ordered_ids], alpha=.63, linewidths=0, rasterized=True)
    if section_markers is not None:
        paths = {}
        for ident in ids:
            marker = MarkerStyle(section_markers[ident])
            paths[ident] = marker.get_path().transformed(marker.get_transform())
        swarm.set_paths([paths[ident] for ident in ordered_ids])
    people = [p for p in a.effective["specimens"] if p in set(sub.person)]
    shifts = [0] if len(people) == 1 else np.linspace(-0.22, 0.22, len(people))
    for person, shift in zip(people, shifts):
        data = sub.loc[sub.person == person]
        color = a.superplot_colors[person]
        medians = data.groupby("image_id")[metric].median()
        medians = medians.loc[[ident for ident in ids if ident in medians.index]]
        nested = section_markers is not None and len(medians) == 1
        if nested:
            offsets = [0]
        elif section_markers is not None and len(people) == 1:
            # Reserve the central position for the biopsy circle, including for three tissues.
            slots = np.arange(len(medians)) - len(medians) // 2
            offsets = .12 * (slots + (slots >= 0))
        else:
            offsets = (np.linspace(-.12, .12, len(medians)) if len(people) == 1 else
                       .058 + np.linspace(-.022, .022, len(medians)))
        circle_size = 144 if nested else 73
        ax.scatter(x + shift, data[metric].median(), marker="o", s=circle_size, color=color,
                   edgecolor="white", lw=2, zorder=6)
        ax.scatter(x + shift, data[metric].median(), marker="o", s=circle_size, facecolors="none",
                   edgecolor="#202020", lw=.9, zorder=7)
        for dx, (ident, med) in zip(offsets, medians.items()):
            marker = "^" if section_markers is None else section_markers[ident]
            ax.scatter(x + shift + dx, med, marker=marker, s=40, color=palette[ident],
                       edgecolor="white" if nested else "#222222", lw=.7, zorder=8 if nested else 5)
    return len(sub)


def superplot(a, metric, mode, style, rows, directory, warnings, *, compare_types=False):
    typed = mode == "typed"
    sub = select_fibers(a.fibers, mode)
    if compare_types:
        panels = [(key, title, sub if group is None else sub.loc[sub.group == group])
                  for key, (group, title) in TYPE_COMPARISONS.items()]
        category = "fiber_type"
        ticks_by_value = {"type_1": "Type 1", "type_2": "Type 2"}
        subtitle = "Type 1 versus type 2"
    else:
        panels = ([(s, s.replace("_", " ").capitalize(), sub.loc[sub.fiber_type == s]) for s in ("type_1", "type_2")]
                  if typed else [("all", "Patient versus control", sub)])
        category = "group"
        ticks_by_value = {group: group for group in GROUPS}
        subtitle = "Resolved fiber types" if typed else "All accepted fibers"
    palette = section_palette(a)
    name, unit = METRICS[metric]
    fig = plt.figure(figsize=(7 + 4 * len(panels), max(7.7, .37*(len(a.coverage)+len(a.superplot_colors)))), facecolor="white")
    grid = fig.add_gridspec(1, len(panels) + 1, width_ratios=[1] * len(panels) + [0.50],
                            left=0.085, right=0.99, bottom=0.235, top=0.74, wspace=0.20)
    fig.text(0.055, 0.945, name, fontsize=22, weight="bold")
    fig.text(0.055, 0.902, "Fast Myo   /   " + subtitle + "   /   " + style.replace("_", " "), fontsize=12, color="#414952")
    table = {row["contrast"]: row for row in rows}
    min_log, max_log = np.log(sub[metric].agg(["min", "max"]))
    edges = np.linspace(min_log - 0.04, max_log + 0.04, 280)
    emitted = []
    for panel, (contrast, title, frame) in enumerate(panels):
        ax = fig.add_subplot(grid[0, panel])
        ax.set_yscale("log")
        ax.set_ylim(np.exp(edges[[0, -1]]))
        ax.set_xlim(-0.54, 1.54)
        ticks = []
        plotted = 0
        for x, (value, tick) in enumerate(ticks_by_value.items()):
            data = frame.loc[frame[category] == value]
            plotted += draw_group(ax, data, metric, x, style, a, palette, edges, 7023 + panel * 10 + x)
            ticks.append(f"{tick}\n{data.person.nunique()} people · {data.image_id.nunique()} sections\n{len(data):,} fibers")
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
        ax.set_title(title, y=1.157, fontsize=12, weight="bold", pad=0)
        ax.plot([0, 0, 1, 1], [1.01, 1.035, 1.035, 1.01], transform=ax.get_xaxis_transform(),
                clip_on=False, color="#263442", lw=1.1)
        label = annotation(table[contrast])
        draw_contrast(ax, (.5, 1.054), morphology_parts(table[contrast]), centered=True)
        emitted.append((contrast, label, plotted))
    legend(fig.add_subplot(grid[0, -1]), a, palette)
    if compare_types:
        people = a.people_per_group
        fig.text(0.055, 0.116, f"All participants   ·   Distributions show observed fibers. The model weights the group "
                 f"log ratios by {people['Patient']} patients and {people['Control']} controls.", fontsize=10)
    elif typed:
        label = annotation(table["interaction"])
        fig.text(.055, .125, "Group-by-type interaction", fontsize=12, weight="bold")
        draw_contrast(fig, (.055, .093), morphology_parts(table["interaction"]))
        emitted.append(("interaction", label, len(sub)))
    marker_note = "Circles show person medians. Triangles show section medians."
    if style == "super_violin":
        marker_note += " A triangle inside a circle marks a person with one section."
    else:
        marker_note += " Each group uses its own maximum plot width."
    fig.text(0.055, 0.065, marker_note, fontsize=9)
    change = "percent change for type 1 relative to type 2" if compare_types else "patient/control change"
    fig.text(0.055, 0.046, f"Brackets show {change}, 95% HDI, and probability of direction (pd).  * 95% HDI excludes zero.", fontsize=9)
    if warnings:
        fig.text(0.055, 0.016, "Model check · " + ", ".join(warnings), fontsize=8.5, color="#8f3825")
    comparison = "type_1_vs_type_2" if compare_types else "patient_control"
    base = f"{metric}_{comparison if compare_types else mode}_{style}"
    path = save_figure(fig, directory / f"{style}s", base)
    unique_fibers = len(sub) if compare_types else sum(count for key, _, count in emitted if key != "interaction")
    return [dict(metric=metric, mode=mode, style=style, contrast=key, annotation=label, fibers=unique_fibers,
                 png=path.relative_to(directory.parent).as_posix(), comparison=comparison, panel_fibers=count)
            for key, label, count in emitted]
