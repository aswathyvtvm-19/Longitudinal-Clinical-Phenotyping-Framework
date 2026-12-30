"""
Step 5 - Figures and the comorbidity tree.

WHY A TREE: clinicians think in "disease area -> specific condition". The tree
shows each persistent patient group in that form, on one page.
"""

import matplotlib
matplotlib.use("Agg")    # draw straight to files; no display is needed
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from . import config

INK, MUTED, HIGHLIGHT = "#191919", "#c9c9c9", "#257de0"


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_heatmap(table, title, path, top_n=20):
    """
    Conditions (rows) x clusters or groups (columns), coloured by prevalence.

    Blank cells are not zero: they mean no reportable value (too few patients).
    """
    order = table.fillna(0).mean(axis=1).sort_values(ascending=False).index
    top = table.loc[order[:top_n]].astype(float)
    if top.empty:
        return
    fig, ax = plt.subplots(figsize=(2.8 + 0.85 * top.shape[1], 1.6 + 0.42 * len(top)))
    sns.heatmap(top, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100,
                linewidths=1.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Prevalence (%)"})
    ax.set(xlabel="", ylabel="")
    ax.set_title(title, loc="left", color=INK, pad=12)
    ax.tick_params(length=0)
    plt.setp(ax.get_xticklabels(), rotation=0)
    _save(fig, path)


def plot_clusters(coords, labels, title, path):
    """
    Patients on the first two MCA dimensions, one panel per cluster.

    WHY PANELS: ten overlapping colours in one plot cannot be told apart. Here
    each panel highlights one cluster against everyone else.
    """
    clusters = sorted(labels.unique())
    n_cols = min(5, len(clusters))
    n_rows = int(np.ceil(len(clusters) / n_cols))
    if coords.shape[1] < 2:
        return
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows + 0.5),
                             sharex=True, sharey=True, squeeze=False)
    x, y = coords.iloc[:, 0], coords.iloc[:, 1]
    # Patients with identical conditions share the same point, so a tiny jitter
    # is added for display only.
    rng = np.random.default_rng(config.RANDOM_SEED)
    x = x + rng.normal(0, 0.02 * x.std(), len(x))
    y = y + rng.normal(0, 0.02 * y.std(), len(y))
    for ax, cluster in zip(axes.flat, clusters):
        mine = (labels == cluster).to_numpy()
        ax.scatter(x[~mine], y[~mine], s=8, color=MUTED, alpha=0.5, linewidths=0)
        ax.scatter(x[mine], y[mine], s=12, color=HIGHLIGHT, alpha=0.8, linewidths=0)
        ax.set_title(f"Cluster {cluster} (n={mine.sum()})", fontsize=10, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(clusters):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.supxlabel("MCA dimension 1", fontsize=10)
    fig.supylabel("MCA dimension 2", fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def build_tree(cohort, prevalence, subconditions, unique_patients):
    """Text tree: cohort -> persistent group -> category -> specific condition."""
    lines = [f"{cohort} patients"]
    groups = list(prevalence.index)
    for g, group in enumerate(groups):
        last_group = g == len(groups) - 1
        n = unique_patients[group]
        lines.append(f"{'└──' if last_group else '├──'} {group} [{n} unique patients]")
        bar = "    " if last_group else "│   "

        shown = prevalence.loc[group].dropna().sort_values(ascending=False).head(config.TOP_N_CONDITIONS)
        shown = shown[shown >= config.MIN_PREVALENCE_IN_TREE]
        for c, (condition, value) in enumerate(shown.items()):
            last_condition = c == len(shown) - 1
            lines.append(f"{bar}{'└──' if last_condition else '├──'} {condition} ({value:.1f}%)")

            subs = subconditions[(subconditions["Group"] == group)
                                 & (subconditions["Comorbidity"] == condition)
                                 & (subconditions["Prevalence (%)"] >= config.MIN_PREVALENCE_IN_TREE)]
            subs = subs.head(config.TOP_N_SUBCONDITIONS)
            for s, row in enumerate(subs.to_dict("records")):
                branch = "└──" if s == len(subs) - 1 else "├──"
                lines.append(f"{bar}{'    ' if last_condition else '│   '}{branch} "
                             f"{row['Sub-condition']} ({row['Prevalence (%)']:.1f}%)")
    return "\n".join(lines)


def save_tree_images(trees, path):
    """Draw one or more text trees side by side (e.g. BAV next to non-BAV)."""
    height = max(t.count("\n") + 1 for t in trees)
    fig, axes = plt.subplots(1, len(trees), figsize=(6 * len(trees), 0.18 * height + 0.5),
                             squeeze=False)
    for ax, tree in zip(axes.flat, trees):
        ax.axis("off")
        ax.text(0, 1, tree, family="monospace", fontsize=8, va="top", color=INK,
                transform=ax.transAxes, linespacing=1.3)
    _save(fig, path)
