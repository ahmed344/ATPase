"""Chain mixing and posterior predictive figures for the selected cohort fits."""
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import arviz as az
import numpy as np
from scipy.stats import rankdata

from .cohort import GROUPS, METRICS
from .figures import save_figure
from .model import effect_draws


CHAIN_COLORS = ("#266c9a", "#d27a2a", "#008578", "#99548b")
INK = "#263646"
LIMIT = "#aa4438"


def fit_title(metric, mode):
    return METRICS[metric][0] + (" · all fibers" if mode == "all" else " · resolved types")


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, length=3)


def overview(details, energies, limits, directory):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True,
                             gridspec_kw={"width_ratios": [1.35, 1.2, 1]})
    fig.subplots_adjust(left=.18, right=.985, bottom=.22, top=.72, wspace=.28)
    fig.text(.035, .91, "Sampling diagnostics across the four fits", fontsize=18, weight="bold", color=INK)
    fig.text(.035, .836, "Each R-hat point is one parameter or contrast. Dashed lines mark the limits of "
             f"{limits['max_rhat']:g} for R-hat, {limits['min_ess']:g} for effective sample size and "
             f"{limits['min_bfmi']:g} for energy BFMI.", fontsize=10)
    labels = []
    for y, ((metric, mode), stats) in enumerate(details.items()):
        labels.append(("Area" if metric == "area_um2" else "Min. Feret") + (" · all" if mode == "all" else " · typed"))
        offsets = np.linspace(-.19, .19, len(stats))
        axes[0].scatter(stats.r_hat, y + offsets, s=12, color="#448696", alpha=.55, linewidth=0)
        if stats.r_hat.notna().any():
            peak = stats.r_hat.max()
            axes[0].scatter(peak, y, marker="D", s=23, color=INK)
            axes[0].annotate(f"{peak:.5f}", (peak, y), xytext=(7, -3), textcoords="offset points", fontsize=8)
        for column, marker, color, shift in [("ess_bulk", "o", "#24778a", -.085), ("ess_tail", "s", "#a46a27", .085)]:
            axes[1].scatter(stats[column].min(), y + shift, marker=marker, color=color, s=37)
        values = energies[metric, mode]
        for j, (value, shift) in enumerate(zip(values, np.linspace(-.20, .20, len(values)))):
            axes[2].scatter(value, y + shift, color=CHAIN_COLORS[j % len(CHAIN_COLORS)], s=29)
    axes[0].axvline(1, color="#b4c3c6", lw=.9, zorder=0)
    for ax, threshold in zip(axes, (limits["max_rhat"], limits["min_ess"], limits["min_bfmi"])):
        ax.axvline(threshold, color=LIMIT, ls="--", lw=1.1)
        ax.grid(axis="y", color="#e2e8eb", lw=.6)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=10)
    axes[0].set_ylim(len(labels)-.5, -.5)
    axes[0].set_title("Rank-normalized split R-hat", fontsize=11, loc="left")
    if axes[0].get_xlim()[1] < limits["max_rhat"] + .003 and limits["max_rhat"] > 1:
        axes[0].set_xticks([1, (1 + limits["max_rhat"]) / 2, limits["max_rhat"]])
    else:
        axes[0].xaxis.set_major_locator(MaxNLocator(4))
    axes[0].xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[1].set_title("Minimum effective sample size", fontsize=11, loc="left")
    axes[1].set_xscale("log")
    axes[2].set_title("Energy BFMI by chain", fontsize=11, loc="left")
    axes[2].xaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_xlabel("Diamond marks the maximum", fontsize=9)
    axes[1].legend(handles=[Line2D([], [], lw=0, marker=m, color=c, label=l) for m,c,l in
                           [("o","#24778a","Bulk"), ("s","#a46a27","Tail")]],
                   loc="upper center", bbox_to_anchor=(.5,-.15), ncol=2, frameon=False, fontsize=8)
    axes[2].set_xlabel("One point per chain", fontsize=9)
    return save_figure(fig, directory, "overview")


def ranked_shares(values, bins=20):
    """Bin pooled ranks, keeping the chain labels. Uniform mixing gives a ratio of one."""
    ranks = (rankdata(values.ravel()).reshape(values.shape) - .5) / values.size
    edges = np.linspace(0, 1, bins + 1)
    heights = np.array([np.histogram(row, edges)[0] * bins / len(row) for row in ranks])
    return edges, heights


def posterior_forest(post, metric, mode, stats, limits, directory):
    """Keep row order identical for the parameter estimate, R-hat and both ESS measures."""
    terms = [("intercept", "Centered intercept"), ("group", "Patient group effect")]
    if mode == "typed":
        terms += [("type", "Type effect in controls"), ("interaction", "Group-by-type interaction")]
    rows = [(label, post.coefficient.sel(term=term), f"coefficient[{term}]") for term, label in terms]
    for family in post.scale_family.values:
        rows.append((family.replace("_type", " type slope").capitalize() + " SD",
                     post.random_sd.sel(scale_family=family), f"random_sd[{family}]"))
    for cell in post.residual_cell.values:
        rows.append(("Residual SD · " + cell.replace("/", " · ").replace("_", " "),
                     post.residual_sd.sel(residual_cell=cell), f"residual_sd[{cell}]"))
    height = 2.4 + .34 * len(rows)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.5, height),
                             gridspec_kw={"width_ratios": [1.35, 1, 1]})
    fig.subplots_adjust(left=.245, right=.97, top=1-.97/height, bottom=.72/height, wspace=.23)
    fig.text(.035, 1-.34/height, fit_title(metric, mode), fontsize=18, weight="bold", color=INK)
    fig.text(.035, 1-.65/height, "Posterior estimates and convergence by parameter", fontsize=11)
    for y, (_, draws, key) in enumerate(rows):
        samples = draws.values.ravel()
        lo, hi = az.hdi(samples, hdi_prob=.95)
        axes[0].plot([lo, hi], [y, y], color="#447a88", lw=2)
        axes[0].plot(np.median(samples), y, "o", ms=4, color=INK)
        row = stats.loc[key]
        axes[1].plot(row.r_hat, y, "o", color="#447a88", ms=4)
        axes[2].plot(row.ess_bulk, y-.08, "o", color="#24778a", ms=4)
        axes[2].plot(row.ess_tail, y+.08, "s", color="#a46a27", ms=4)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    axes[0].set_ylim(len(rows)-.5, -.5)
    axes[0].axvline(0, color="#a3aeb4", ls=":", lw=.9)
    axes[1].axvline(1, color="#a3aeb4", ls=":", lw=.9)
    axes[1].axvline(limits["max_rhat"], color=LIMIT, ls="--", lw=1)
    axes[1].xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[1].xaxis.set_major_locator(MaxNLocator(3))
    axes[2].axvline(limits["min_ess"], color=LIMIT, ls="--", lw=1)
    axes[2].set_xscale("log")
    for ax, title in zip(axes, ("Median and 95% HDI", "Split R-hat", "Effective sample size")):
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="y", color="#e2e8eb", lw=.6)
        ax.set_axisbelow(True)
        clean(ax)
    fig.text(.035, .18/height, "Estimates use the model’s natural-log scale. Effective sample sizes are shown for the bulk (circle) and tails (square).", fontsize=9)
    return save_figure(fig, directory, f"{metric}_{mode}_forest")


def chains(idata, metric, mode, fit, stats, directory):
    post = idata.posterior
    labels = {"all": "Patient/control", "type_1": "Type 1 patient/control",
              "type_2": "Type 2 patient/control", "interaction": "Group-by-type interaction"}
    series = [(labels[k], "log ratio", np.log1p(v / 100), "contrast_" + k)
              for k, v in effect_draws(post, mode).items()]
    for family in post.scale_family.values:
        name = family.replace("_type", " type slope").capitalize()
        series.append((name + " SD", "log measurement", post.random_sd.sel(scale_family=family).values,
                       f"random_sd[{family}]"))
    n = len(series)
    fig = plt.figure(figsize=(12.2, 2.15 + 1.46*n))
    grid = fig.add_gridspec(n, 3, width_ratios=[1, 1.6, 1.05], left=.17, right=.982,
                            top=1-1.42/fig.get_figheight(), bottom=.64/fig.get_figheight(), hspace=.65, wspace=.28)
    fig.text(.03, 1-.34/fig.get_figheight(), fit_title(metric, mode), fontsize=18, weight="bold", color=INK)
    nchains = post.sizes["chain"]
    colors = [CHAIN_COLORS[i % len(CHAIN_COLORS)] for i in range(nchains)]
    fig.text(.03, 1-.64/fig.get_figheight(), f"Chain agreement · fit {fit['attempt']} · {post.sizes['draw']:,} retained draws per chain · "
             f"{fit['divergences']} divergences", fontsize=10)
    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=f"Chain {i+1}") for i,c in enumerate(colors)],
               loc="upper right", bbox_to_anchor=(.985, 1-.18/fig.get_figheight()), frameon=False, ncol=2, fontsize=8)
    for row,(name, unit, values, key) in enumerate(series):
        density = fig.add_subplot(grid[row,0])
        low, high = float(np.min(values)), float(np.max(values))
        edges = np.histogram_bin_edges(values, bins=46)
        tracks = grid[row,1].subgridspec(nchains, 1, hspace=.10)
        rank = fig.add_subplot(grid[row,2])
        bins, shares = ranked_shares(values)
        for j,(chain, color) in enumerate(zip(values, colors)):
            hist = np.histogram(chain, bins=edges, density=True)[0]
            density.plot((edges[1:] + edges[:-1])/2, hist, color=color, lw=1.2)
            track = fig.add_subplot(tracks[j,0])
            track.plot(np.arange(1,len(chain)+1), chain, color=color, lw=.36, rasterized=True)
            track.set_xlim(.5,len(chain)+.5)
            track.set_ylim(low - .02*(high-low or 1), high + .02*(high-low or 1))
            track.set_yticks([])
            track.spines[["left", "top", "right"]].set_visible(False)
            track.spines["bottom"].set_visible(j==nchains-1)
            track.tick_params(axis="x", length=2 if j==nchains-1 else 0, labelbottom=j==nchains-1, labelsize=7)
            if j == 0 and row == 0:
                track.set_title("Retained draws by chain", fontsize=11, loc="left", pad=10)
            rank.stairs(shares[j], bins, color=color, lw=1.1)
        for ax in (density,rank):
            clean(ax)
        density.set_yticks([])
        density.spines["left"].set_visible(False)
        rank.axhline(1, color=INK, ls=":", lw=.9)
        rank.set_xlim(0,1)
        rank.set_ylim(0, max(1.5, shares.max()*1.04))
        rank.set_xticks([0,.5,1])
        rank.set_yticks([0,1] if shares.max()<2 else [0,1,2])
        if row == 0:
            density.set_title("Posterior density", fontsize=11, loc="left", pad=10)
            rank.set_title("Pooled ranks by chain", fontsize=11, loc="left", pad=10)
        if row == n-1:
            rank.set_xlabel("Pooled rank fraction", fontsize=8)
            track.set_xlabel("Draw after warmup", fontsize=8)
        pos = density.get_position()
        fig.text(.024, pos.y0+pos.height*.65, name, fontsize=9.5, weight="bold", color=INK)
        fig.text(.024, pos.y0+pos.height*.40, unit, fontsize=8)
        fig.text(.024, pos.y0+pos.height*.14, f"R-hat  {stats.loc[key,'r_hat']:.5f}", fontsize=8)
    fig.text(.03, .15/fig.get_figheight(), "Each trace strip uses the same vertical scale within a row. A rank height of 1 is the expected share for a well-mixed chain.", fontsize=9)
    return save_figure(fig, directory, f"{metric}_{mode}_chains")


def predictive_distributions(histograms, edges, metric, mode, directory):
    strata = ["all"] if mode == "all" else ["type_1","type_2"]
    fig, axes = plt.subplots(len(strata), 2, sharex=True, sharey=True, squeeze=False, figsize=(10.5, 2.4+2.2*len(strata)))
    fig.subplots_adjust(left=.09,right=.975,bottom=.76/fig.get_figheight(),top=1-.96/fig.get_figheight(),hspace=.45,wspace=.16)
    fig.text(.045, 1-.36/fig.get_figheight(), fit_title(metric, mode), fontsize=18, weight="bold", color=INK)
    fig.text(.045, 1-.65/fig.get_figheight(), "Observed fibers and posterior predictive distributions", fontsize=11)
    centers = np.exp((edges[:-1]+edges[1:])/2)
    tallest = 0.0
    for i, stratum in enumerate(strata):
        for j, group in enumerate(GROUPS):
            ax = axes[i,j]
            observed, replicates = histograms[group,stratum]
            low, median, high = np.quantile(replicates, [.025,.5,.975], axis=0)
            tallest = max(tallest, observed.max(), high.max())
            color = "#217998" if group=="Control" else "#b46122"
            ax.fill_between(centers, low, high, color=color, alpha=.24, lw=0)
            ax.plot(centers, median, color=color, lw=2, ls="--")
            ax.plot(centers, observed, color=INK, lw=1.6)
            ax.set_title(group + ("" if mode=="all" else " · "+stratum.replace("_"," ").capitalize()), fontsize=10, loc="left", weight="bold")
            ax.set_xscale("log")
            ticks = (1, 3) if metric == "area_um2" else (1, 2, 5)
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y", color="#e2e8eb", lw=.6)
            ax.set_axisbelow(True)
            clean(ax)
            if j == 0:
                ax.set_ylabel("Fibers per bin (%)", fontsize=9)
            if i == len(strata)-1:
                ax.set_xlabel(f"{METRICS[metric][0]} ({METRICS[metric][1]}, log scale)", fontsize=9)
    # All panels share the y-axis. Compute the upper limit after seeing every group and type.
    axes[0, 0].set_ylim(0, tallest * 1.05)
    fig.text(.045, .18/fig.get_figheight(), "Solid line = observed. Dashed line = predictive median. Shading = pointwise 95% predictive interval. Bins have equal log width.", fontsize=9)
    return save_figure(fig, directory, f"{metric}_{mode}_distributions")


def predictive_quantiles(checks, metric, mode, people, directory):
    strata = ["all"] if mode=="all" else ["type_1", "type_2"]
    rows = [(person, s) for s in strata for person in people if ((checks.person==person)&(checks.stratum==s)).any()]
    h = 2.5+.32*len(rows)
    fig, axes = plt.subplots(1,3,figsize=(11,h),sharex=True,sharey=True)
    fig.subplots_adjust(left=.15,right=.98,bottom=.84/h,top=1-.97/h,wspace=.19)
    fig.text(.045,1-.34/h,fit_title(metric,mode),fontsize=18,weight="bold",color=INK)
    fig.text(.045,1-.63/h,"Posterior predictive check for each person",fontsize=11)
    for ax,q in zip(axes,(.1,.5,.9)):
        table = checks.loc[checks["quantile"]==q].set_index(["person","stratum"])
        for i,key in enumerate(rows):
            r = table.loc[key]
            lo,mid,hi = 100*(r[["low","predicted","high"]].to_numpy(dtype=float)/r.observed-1)
            color = "#22796e" if r.inside else "#ac4a29"
            ax.plot([lo,hi],[i,i],color=color,lw=2,solid_capstyle="round")
            ax.plot(mid,i,marker="o" if r.inside else "D",color=color,ms=4)
        ax.axvline(0,color=INK,lw=.9,ls="--")
        ax.set_title(f"{int(q*100)}th percentile",fontsize=11,loc="left")
        ax.grid(axis="y",color="#e2e8eb",lw=.6)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_yticks(range(len(rows)), [p if mode=="all" else f"{p} · type {s[-1]}" for p,s in rows])
    axes[0].set_ylim(len(rows)-.5,-.5)
    fig.supxlabel("Predicted percentile relative to the observed percentile (%)",y=.43/h,fontsize=10)
    fig.text(.045,.15/h,"Bars span the central 95% predictive interval. Zero marks the observation. Circles indicate coverage. Diamonds mark misses.",fontsize=9)
    return save_figure(fig, directory, f"{metric}_{mode}_quantiles")
