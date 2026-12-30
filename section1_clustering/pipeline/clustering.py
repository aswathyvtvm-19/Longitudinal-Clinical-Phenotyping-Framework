"""
Step 2 - Group patients with similar condition profiles, one year at a time.

WHY SEVERAL ALGORITHMS: clustering has no ground truth, and each method assumes
a different cluster shape. Comparing them shows whether the chosen one is
justified and not just convenient.

    kmeans        compact, round clusters of similar size
    gmm           elliptical clusters, based on probabilities
    hierarchical  Ward linkage: repeatedly merges the two closest groups, so the
                  result is nested and needs no random starting point
    fuzzy         patients can partly belong to several clusters
    hdbscan       density based; can label patients as noise
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score, davies_bouldin_score, silhouette_score,
)
from sklearn.mixture import GaussianMixture

from . import config

METHODS = ("kmeans", "gmm", "hierarchical", "fuzzy", "hdbscan")


# ---------------------------------------------------------------------------
# Measuring cluster quality
# ---------------------------------------------------------------------------
def quality_metrics(X, labels):
    """
    Three complementary internal metrics (no true labels are needed).

    silhouette      is a patient closer to its own cluster than to the next one?
                    -1 to 1, higher is better
    calinski        between-cluster spread / within-cluster spread, higher is better
    davies_bouldin  average overlap between each cluster and its closest
                    neighbour, LOWER is better
    """
    return {
        "silhouette": silhouette_score(X, labels),
        "calinski": calinski_harabasz_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
    }


def composite_score(metrics):
    """Combine the three metrics into one number used to choose k."""
    scaled = {}
    for name, (low, high) in config.METRIC_BOUNDS.items():
        scaled[name] = (metrics[name] - low) / (high - low)
    # Davies-Bouldin is "lower is better", so flip it to point the same way.
    scaled["davies_bouldin"] = 1 - scaled["davies_bouldin"]

    weights = dict(config.METRIC_WEIGHTS)
    if config.REPRODUCE_ORIGINAL_RUN:
        # The original run flipped Davies-Bouldin AND gave it a negative weight,
        # so the two cancelled out and it slightly favoured more overlap.
        weights["davies_bouldin"] *= -1
    return sum(weights[name] * scaled[name] for name in weights)


def xie_beni_index(X, labels):
    """
    Compactness / separation, lower is better.

    Mean squared distance to the own centroid, divided by the squared distance
    between the two closest centroids. Reported as an extra check; it is not
    used to choose k.
    """
    ids = np.unique(labels)
    centroids = np.array([X[labels == c].mean(axis=0) for c in ids])
    within = sum(((X[labels == c] - centre) ** 2).sum() for c, centre in zip(ids, centroids))
    closest = min(((centroids[i] - centroids[j]) ** 2).sum()
                  for i in range(len(ids)) for j in range(i + 1, len(ids)))
    return within / (len(X) * closest)


# ---------------------------------------------------------------------------
# Running one algorithm
# ---------------------------------------------------------------------------
def _candidate_labels(X, method):
    """Yield (k, labels) for each number of clusters tried."""
    ks = range(2, min(config.MAX_CLUSTERS + 1, len(X)))
    seed = config.RANDOM_SEED

    if method == "hierarchical":
        # The merge tree is built once and then cut at each k.
        tree = linkage(X, method="ward")
        for k in ks:
            yield k, fcluster(tree, t=k, criterion="maxclust") - 1
    elif method == "kmeans":
        for k in ks:
            yield k, KMeans(n_clusters=k, random_state=seed).fit_predict(X)
    elif method == "gmm":
        for k in ks:
            yield k, GaussianMixture(n_components=k, random_state=seed).fit_predict(X)
    elif method == "fuzzy":
        from skfuzzy.cluster import cmeans  # optional dependency
        for k in ks:
            memberships = cmeans(X.T, c=k, m=2.0, error=0.005, maxiter=1000, seed=seed)[1]
            # Assign each patient to the cluster with the strongest membership.
            yield k, memberships.argmax(axis=0)
    elif method == "hdbscan":
        # HDBSCAN finds the number of clusters itself, so there is one candidate.
        size = max(config.MIN_CLUSTER_SIZE, len(X) // config.MAX_CLUSTERS)
        labels = HDBSCAN(min_cluster_size=size, min_samples=2, copy=True).fit_predict(X)
        yield len(set(labels) - {-1}), labels
    else:
        raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}.")


def cluster_patients(coords, method="hierarchical"):
    """
    Try k = 2..MAX_CLUSTERS, keep the best-scoring solution, tidy the labels.

    Returns None if no usable solution exists, otherwise a dict with
        labels      cluster number per patient (0 = largest cluster)
        metrics     quality of the chosen solution
        all_scores  one row per k, so the choice of k can be checked
    """
    X = coords.to_numpy()
    if len(X) < config.MIN_CLUSTER_SIZE:
        return None

    best, rows = None, []
    for k, labels in _candidate_labels(X, method):
        clustered = labels != -1          # -1 is HDBSCAN noise, not a cluster
        if len(np.unique(labels[clustered])) < 2:
            continue                      # quality is undefined for one cluster
        metrics = quality_metrics(X[clustered], labels[clustered])
        score = composite_score(metrics)
        rows.append({"n_clusters": k, **metrics, "composite": score,
                     "noise_share": 1 - clustered.mean()})
        if best is None or score > best["score"]:
            best = {"score": score, "labels": labels, "metrics": metrics}
    if best is None:
        return None

    # Drop noise and very small clusters: they are unstable, and their results
    # could not be released from a secure environment anyway.
    labels = pd.Series(best["labels"], index=coords.index)
    sizes = labels[labels != -1].value_counts()
    keep = sizes[sizes >= config.MIN_CLUSTER_SIZE].index
    labels = labels[labels.isin(keep)]
    if labels.empty:
        return None

    # Algorithms number clusters arbitrarily. Renumbering by size (0 = largest)
    # gives the same meaning in every table and plot.
    order = {old: new for new, old in enumerate(labels.value_counts().index)}
    return {"labels": labels.map(order), "metrics": best["metrics"],
            "all_scores": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# Comparing algorithms
# ---------------------------------------------------------------------------
def compare_methods(scores):
    """
    Rank the algorithms (1 = best) using every k, year and metric.

    `scores` has the columns Method, Year, n_clusters and the three metrics.
    Ranks are used because the metrics have different units and one extreme
    year should not decide the result.
    """
    long = scores.melt(id_vars=["Method", "Year", "n_clusters"],
                       value_vars=["silhouette", "calinski", "davies_bouldin"],
                       var_name="Metric", value_name="Value")
    lower_is_better = long["Metric"] == "davies_bouldin"
    long["Value"] = long["Value"].where(~lower_is_better, -long["Value"])
    long["Rank"] = long.groupby(["Year", "Metric"])["Value"].rank(ascending=False)
    return long.groupby("Method")["Rank"].mean().sort_values().rename("Average rank")
