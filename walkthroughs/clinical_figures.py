"""Reproduce the README's four figures with synthetic data only.

From the repository root, run python -m walkthroughs.clinical_figures.
Requires the README's statistics environment plus matplotlib. The relationships
below are designed for illustration and have no clinical interpretation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Wedge
from matplotlib.path import Path as Curve
from scipy.stats import gaussian_kde

from pie import stats

INK, WHITE, TEXT, GRID = "#0c1422", "#f4f7fc", "#bfccde", "#344359"
AQUA, BLUE, VIOLET, PINK, GOLD = "#4de0ca", "#68b7ff", "#ad93ff", "#ff839c", "#ffc16d"
OUT = Path("output/clinical-figures")


def simulate(n=480):
    """One record per person per year. Stage and exam score share a latent trend."""
    rng = np.random.default_rng(125)
    start = rng.normal(18, 6, n)
    slope = rng.normal(2.6, 1.6, n)
    visits = []
    for year in range(5):
        severity = start + year * slope
        exam = (severity + rng.normal(0, 2.4, n)).round().clip(0, 132)
        # These are arbitrary cut points on the latent variable, not scoring rules.
        stage = 1 + np.digitize(severity + rng.normal(0, 4, n), [18, 29])
        visits.append(pd.DataFrame({
            "id": np.arange(n), "year": year, "motor": exam, "stage": stage,
            "taps": (62 - 0.72 * exam + rng.normal(0, 7.5, n)).round().clip(0),
        }))

    # Eight simulated symptom ratings at year four. Shared factors create
    # related pairs without making the measures identical.
    last_exam = visits[-1]["motor"].to_numpy()
    movement = (last_exam - last_exam.mean()) / last_exam.std()
    rest, mood, attention = rng.normal(size=(3, n))
    factors = {
        "Gait": movement,
        "Balance": 0.9 * movement + 0.4 * attention,
        "Memory": attention + 0.4 * mood,
        "Focus": attention + 0.5 * rest,
        "Anxiety": mood + 0.3 * rest,
        "Low mood": mood + 0.35 * movement,
        "Sleep": rest + 0.35 * mood,
        "Fatigue": rest + 0.55 * movement,
    }
    symptoms = pd.DataFrame({
        name: (5 + 1.7 * x + rng.normal(0, 1.3, n)).round().clip(0, 10)
        for name, x in factors.items()
    })
    return pd.concat(visits, ignore_index=True), symptoms


def panel(label, color, title, subtitle):
    fig = Figure(figsize=(8, 6.8), facecolor=INK)
    fig.text(.06, .921, label, color=color, fontsize=15, weight="bold")
    fig.text(.94, .921, "SYNTHETIC DATA", color=TEXT, fontsize=13, ha="right")
    fig.text(.055, .824, title, color=WHITE, fontsize=26, weight="bold")
    fig.text(.06, .755, subtitle, color=TEXT, fontsize=16)
    return fig


def axes(fig, bounds):
    ax = fig.add_axes(bounds, facecolor="none")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=TEXT, length=0, pad=9, labelsize=16)
    ax.set_axisbelow(True)
    return ax


def motor_scores(visits):
    change = stats.change_from_baseline(visits, "id", "year", "motor")
    delta = change["summary_by_time"][4]["mean_change"]
    fig = panel("01   /   MOTOR EXAM", AQUA, "Motor scores over time",
                f"Mean change by year 4    {delta:+.1f} points")
    ax = axes(fig, [.177, .172, .76, .505])
    x = np.linspace(0, 60, 400)
    ax.set(xlim=(0, 60), ylim=(-.12, 5.53), xticks=range(0, 61, 10))
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_xlabel("MDS-UPDRS Part III score", color=TEXT, fontsize=16, labelpad=13)
    for year, color in enumerate([AQUA, BLUE, VIOLET, PINK, GOLD]):
        values = visits.loc[visits.year == year, "motor"]
        y = 4 - year
        curve = gaussian_kde(values)(x) * 23
        # Mask the previous ridge before filling the next one.
        ax.fill_between(x, y, y + curve, color=INK, zorder=year * 4)
        ax.fill_between(x, y, y + curve, color=color, alpha=.53, zorder=year * 4 + 1)
        ax.plot(x, y + curve, color=color, lw=2.8, zorder=year * 4 + 2)
        mean = values.mean()
        height = np.interp(mean, x, curve)
        ax.vlines(mean, y, y + height, color=WHITE, lw=1.8, zorder=year * 4 + 3)
        ax.scatter(mean, y + height, s=105, color=WHITE, edgecolor=INK, zorder=year * 4 + 3)
        ax.text(-2, y + .1, f"Year {year}" if year else "Start", va="center",
                ha="right", color=color, fontsize=16, weight="bold")
    return fig


def stage_flow(visits):
    fig = panel("02   /   DISEASE STAGE", GOLD, "Hoehn and Yahr stages", "")
    levels = [1, 2, 3]
    colors = [AQUA, VIOLET, GOLD]
    for x, stage, color in zip([.06, .37, .68], levels, colors):
        fig.text(x, .751, f"●  Stage {stage}", color=color, fontsize=16, weight="bold")
    ax = axes(fig, [.05, .06, .90, .62])
    ax.set(xlim=(-.48, 2.48), ylim=(-.17, 1.03))
    ax.set_axis_off()
    stages = visits.pivot(index="id", columns="year", values="stage")
    scale = .89 / len(stages)
    years = [0, 2, 4]
    tops = []
    for x, year in enumerate(years):
        summary = stats.hoehn_yahr_summary(stages[year])
        counts = np.array([summary["counts"].get(s, 0) for s in levels])
        heights = counts * scale
        top = 1 - np.arange(3) * .055 - np.r_[0, np.cumsum(heights[:-1])]
        tops.append(top)
        for i, color in enumerate(colors):
            ax.vlines(x, top[i] - heights[i], top[i], lw=10, color=color, zorder=5)
            if x != 1:
                ax.text(x + (-.07 if x == 0 else .07), top[i] - heights[i] / 2,
                        str(counts[i]), va="center", ha="right" if x == 0 else "left",
                        color=color, fontsize=16, weight="bold")
        ax.text(x, -.11, f"Year {year}" if year else "Start", ha="center", color=TEXT, fontsize=16)
    for x, (left, right) in enumerate(zip(years, years[1:])):
        pairs = pd.crosstab(stages[left], stages[right]).reindex(
            index=levels, columns=levels, fill_value=0)
        src, dst = tops[x].copy(), tops[x + 1].copy()
        t = np.linspace(0, 1, 100)
        ease = t ** 2 * (3 - 2 * t)
        for (i, j), count in np.ndenumerate(pairs.to_numpy()):
            if count:
                high = src[i] + (dst[j] - src[i]) * ease
                ax.fill_between(x + t, high - scale * count, high, color=colors[i],
                                alpha=.67, lw=0, zorder=1 if i == j else 2)
                src[i] -= scale * count
                dst[j] -= scale * count
    return fig


def symptom_links(symptoms):
    names = list(symptoms)
    matrix = stats.correlation_matrix(symptoms, names, method="spearman")["matrix"]
    fig = panel("03   /   SYMPTOMS", VIOLET, "Which symptoms are linked?",
                "Year 4    ·    Spearman correlations ≥ 0.20")
    ax = axes(fig, [.03, .06, .94, .62])
    ax.set(xlim=(-1.86, 1.86), ylim=(-1.1, 1.1), aspect="equal")
    ax.set_axis_off()
    angles = np.deg2rad(112.5 - 45 * np.arange(len(names)))
    colors = [AQUA, AQUA, BLUE, BLUE, PINK, PINK, GOLD, GOLD]

    # Reserve a separate endpoint for each visible link. Angular widths
    # use one common scale, so equal correlations get equal space.
    def point(angle, radius=.91):
        return radius * np.array([np.cos(angle), np.sin(angle)])

    ends = {}
    weights = np.array([[matrix[a][b] for b in names] for a in names])
    np.fill_diagonal(weights, 0)
    weights[weights < .20] = 0
    scale = np.deg2rad(33) / weights.sum(axis=1).max()
    for i, name in enumerate(names):
        x, y = point(angles[i], radius=1)
        ax.add_patch(Wedge((0, 0), 1, np.degrees(angles[i]) - 20,
                           np.degrees(angles[i]) + 20, width=.07, color=colors[i]))
        ax.text(x * 1.03 + np.sign(x) * .075, y * 1.08, name,
                color=colors[i], fontsize=16, weight="bold", va="center",
                ha="left" if x > 0 else "right")
        # Arrange endpoints in reverse circular order to avoid crossing
        # two links that start at the same symptom.
        neighbors = [(i - k) % len(names) for k in range(1, len(names))]
        neighbors = [j for j in neighbors if weights[i, j]]
        gap = np.deg2rad(1.5)
        cursor = angles[i] + (weights[i].sum() * scale + (len(neighbors) - 1) * gap) / 2
        for j in neighbors:
            width = weights[i, j] * scale
            ends[i, j] = (point(cursor), point(cursor - width))
            cursor -= width + gap

    for i, j in zip(*np.nonzero(np.triu(weights))):
        a, b = ends[i, j]
        c, d = ends[j, i]
        ribbon = Curve([a, a * .36, d * .36, d, c, c * .36, b * .36, b, a],
                       [Curve.MOVETO] + [Curve.CURVE4] * 3 + [Curve.LINETO]
                       + [Curve.CURVE4] * 3 + [Curve.CLOSEPOLY])
        color = (np.array(to_rgb(colors[i])) + to_rgb(colors[j])) / 2
        ax.add_patch(PathPatch(ribbon, fc=color, ec=INK, alpha=.82, lw=.65))
    return fig


def tapping(visits):
    last = visits.loc[visits.year == 4]
    x, y = last.motor, last.taps
    corr = stats.correlate_pair(x, y, method="spearman")
    fig = panel("04   /   DIGITAL MEASURES", PINK, "Tapping speed vs. motor score",
                f"Year 4    ·    Spearman ρ = {corr['r']:.2f}".replace("-", "−"))
    ax = axes(fig, [.156, .17, .78, .515])
    ax.set(xlim=(0, 65), ylim=(0, 80), xticks=range(0, 61, 10), yticks=range(0, 81, 20))
    ax.grid(color=GRID, alpha=.6)
    ax.set_xlabel("MDS-UPDRS Part III score", color=TEXT, fontsize=16, labelpad=13)
    ax.set_ylabel("Taps in 10 seconds", color=TEXT, fontsize=16, labelpad=10)
    values = np.vstack([x, y])
    density = gaussian_kde(values)
    xx, yy = np.mgrid[0:65:120j, 0:80:120j]
    z = density(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    cmap = LinearSegmentedColormap.from_list("concentration", [BLUE, VIOLET, PINK, GOLD])
    ax.contour(xx, yy, z, levels=z.max() * np.array([.07, .24, .47, .75]),
               cmap=cmap, linewidths=1.6, alpha=.85)
    ax.scatter(x, y, c=density(values), s=28, cmap=cmap, edgecolors="none", alpha=.88)
    return fig


def main():
    visits, symptoms = simulate()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, figure in [
        ("motor-scores", motor_scores(visits)),
        ("stage-flow", stage_flow(visits)),
        ("symptom-links", symptom_links(symptoms)),
        ("tapping", tapping(visits)),
    ]:
        figure.savefig(OUT / f"{name}.png", dpi=170)


if __name__ == "__main__":
    main()
