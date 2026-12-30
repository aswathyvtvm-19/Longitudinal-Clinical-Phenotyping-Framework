"""
Step 4 - Match clusters across years to find patterns that persist.

WHY: each year is clustered separately, so "cluster 2" in 2005 has nothing to do
with "cluster 2" in 2006. To see which multimorbidity patterns are stable over
time, clusters are compared by their condition profile and linked when similar.

WHY COSINE SIMILARITY: it compares the SHAPE of two profiles (which conditions
dominate relative to each other) and ignores overall level. That suits an ageing
cohort, where every prevalence tends to rise from year to year.
"""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from . import config


class YearAwareUnionFind:
    """
    Joins clusters into groups, allowing at most one cluster per year per group.

    WHY THE RULE: two clusters from the same year were separated by the
    clustering step on purpose. Plain connected components can put them back
    together through a chain (A2005 ~ B2006 ~ C2005), which would undo that
    separation and merge distinct patient groups.
    """

    def __init__(self, years):
        self.parent = list(range(len(years)))
        self.years = [{y} for y in years]    # years already present in each group

    def find(self, i):
        """Return the representative of i's group (shortening the path as it goes)."""
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a == b or self.years[a] & self.years[b]:
            return                           # same group, or a year would repeat
        self.parent[b] = a
        self.years[a] |= self.years[b]


def _link(vectors, years, threshold):
    """Group clusters whose similarity is >= threshold, strongest pairs first."""
    similarity = cosine_similarity(vectors)
    pairs = [(similarity[i, j], i, j)
             for i in range(len(years)) for j in range(i + 1, len(years))
             if years[i] != years[j] and similarity[i, j] >= threshold]

    groups = YearAwareUnionFind(years)
    # Strongest first matters: once a year is taken in a group, a weaker match
    # from the same year can no longer enter. Exact ties go to the larger cluster
    # (lower number), so the result never depends on file or row order.
    for _, i, j in sorted(pairs, key=lambda p: (-round(p[0], 10), p[1], p[2])):
        groups.union(i, j)

    members = defaultdict(list)
    for i in range(len(years)):
        members[groups.find(i)].append(i)
    return [m for m in members.values() if len(m) > 1], similarity


def match_clusters_across_years(profiles, sizes):
    """
    Parameters
        profiles  {(year, cluster): Series of prevalence indexed by condition}
        sizes     {(year, cluster): number of patients}

    Returns
        membership  one row per yearly cluster, with the group it belongs to
        prevalence  patient-weighted condition prevalence per group
    """
    # Clusters with no reportable condition have no profile to compare.
    keys = [k for k in sorted(profiles) if len(profiles[k])]
    if not keys:
        raise ValueError("No cluster has a reportable condition profile.")

    # Line all profiles up on the same list of conditions (absent = 0).
    matrix = pd.DataFrame({k: profiles[k] for k in keys}).fillna(0).sort_index().T
    matrix.index = pd.Index(keys, tupleize_cols=False)
    values = matrix.to_numpy()

    membership, prevalence = [], []
    remaining = list(range(len(keys)))

    for threshold in config.SIMILARITY_THRESHOLDS:
        if len(remaining) < 2:
            break
        groups, similarity = _link(values[remaining], [keys[i][0] for i in remaining], threshold)
        for group in groups:
            # Zero-padded so that Group-02 sorts before Group-10.
            name = f"Group-{len(prevalence) + 1:02d}"
            rows = [remaining[g] for g in group]
            weights = np.array([sizes[keys[r]] for r in rows])

            # Weighted by patients, so a cluster of 500 counts more than one of 20.
            mean = np.average(values[rows], axis=0, weights=weights)
            prevalence.append(pd.Series(mean, index=matrix.columns, name=name))

            within = similarity[np.ix_(group, group)][np.triu_indices(len(group), 1)]
            for r in rows:
                membership.append({
                    "Group": name, "Year": keys[r][0], "Cluster": keys[r][1],
                    "Patients": sizes[keys[r]], "Threshold": threshold,
                    # The minimum matters as much as the maximum: groups grow by
                    # chaining, so it shows how alike the least similar pair is.
                    "Max cosine": round(within.max(), 3), "Min cosine": round(within.min(), 3),
                })
        used = {remaining[g] for group in groups for g in group}
        remaining = [i for i in remaining if i not in used]

    for r in remaining:    # patterns seen in one year only
        membership.append({"Group": "Unmatched", "Year": keys[r][0], "Cluster": keys[r][1],
                           "Patients": sizes[keys[r]]})

    membership = pd.DataFrame(membership).sort_values(["Group", "Year"], ignore_index=True)
    prevalence = pd.DataFrame(prevalence)
    prevalence = prevalence.where(prevalence > 0).round(2)   # blank = nothing reportable
    return membership, prevalence


def unique_patients_per_group(membership, patient_ids):
    """
    Count distinct people in each group.

    Yearly cluster sizes cannot be added up, because the same person appears in
    several years.
    """
    matched = membership[membership["Group"] != "Unmatched"]
    return {group: len(set().union(*(patient_ids[(r.Year, r.Cluster)] for r in rows.itertuples())))
            for group, rows in matched.groupby("Group")}


def subcondition_prevalence(membership, subconditions):
    """
    Patient-weighted prevalence of specific conditions within each group.

    `subconditions` is {(year, cluster): table from profiling.condition_prevalence}.
    """
    records = []
    for group, rows in membership[membership["Group"] != "Unmatched"].groupby("Group"):
        weighted, weight = defaultdict(float), defaultdict(float)
        for r in rows.itertuples():
            for s in subconditions[(r.Year, r.Cluster)].to_dict("records"):
                if config.REPRODUCE_ORIGINAL_RUN and s["Prevalence (%)"] < config.MIN_PREVALENCE_IN_TREE:
                    continue
                key = (s["Comorbidity"], s["Sub-condition"])
                weighted[key] += s["Prevalence (%)"] * r.Patients
                weight[key] += r.Patients
        for key, total in weighted.items():
            # Original run: average only over the clusters where the condition was
            # reportable, which overstates conditions seen in few of the years.
            # Revised: divide by all patients in the group, as for categories.
            denominator = weight[key] if config.REPRODUCE_ORIGINAL_RUN else rows["Patients"].sum()
            records.append({"Group": group, "Comorbidity": key[0], "Sub-condition": key[1],
                            "Prevalence (%)": round(total / denominator, 2)})
    table = pd.DataFrame(records, columns=["Group", "Comorbidity", "Sub-condition", "Prevalence (%)"])
    return table.sort_values(["Group", "Comorbidity", "Prevalence (%)"],
                             ascending=[True, True, False], ignore_index=True)
