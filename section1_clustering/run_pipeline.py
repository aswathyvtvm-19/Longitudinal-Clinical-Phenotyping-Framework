"""
Run the whole analysis from the command line.

    python run_pipeline.py --data-dir synthetic_data --mapping synthetic_data/condition_mapping.csv

For each cohort and algorithm:
    1. MCA           condition flags -> a few continuous dimensions
    2. Clustering    group similar patients, separately for every year
    3. Profiling     demographics and condition prevalence per cluster
    4. Matching      link similar clusters across years into persistent groups
    5. Reporting     tables, heatmaps and the comorbidity tree
"""

import argparse
from pathlib import Path

import pandas as pd

from pipeline import clustering, profiling, reporting, similarity
from pipeline.mca import run_mca

# Name used in the output -> key inside each yearly pickle file.
COHORTS = {"BAV": "original", "Non-BAV": "matched"}


def analyse_year(df, year, method, mapping, out_dir, cohort):
    """Steps 1-3 for a single year. Returns None if no clusters are found."""
    df = df.copy()                       # never modify the caller's data
    df["AGE"] = year - df["YOB"]

    coords = run_mca(df[profiling.category_columns(df)])
    result = clustering.cluster_patients(coords, method)
    if result is None:
        print(f"  {year}: no usable clusters, skipped")
        return None

    labels = result["labels"]
    df, coords = df.loc[labels.index], coords.loc[labels.index]
    df["Cluster"] = labels

    year_dir = out_dir / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    result["all_scores"].round(4).to_csv(year_dir / "cluster_scores_by_k.csv", index=False)
    overall, by_age = profiling.demographics(df, year)
    overall.to_csv(year_dir / "demographics.csv", index=False)
    by_age.to_csv(year_dir / "demographics_by_age.csv", index=False)

    profiles, subs, ids, sizes = {}, {}, {}, {}
    for cluster, group in df.groupby("Cluster"):
        key = (year, cluster)
        categories, subconditions = profiling.condition_prevalence(group, year, mapping)
        categories.to_csv(year_dir / f"cluster_{cluster}_categories.csv", index=False)
        subconditions.to_csv(year_dir / f"cluster_{cluster}_subconditions.csv", index=False)
        profiles[key] = categories.set_index("Comorbidity")["Prevalence (%)"].astype(float)
        subs[key], sizes[key] = subconditions, len(group)
        ids[key] = set(group["ALF_E"])   # kept in memory only, never written to disk

    heat = pd.DataFrame({f"C{c}\nn={sizes[(y, c)]}": p for (y, c), p in profiles.items()})
    reporting.plot_heatmap(heat, f"{cohort} {year}: condition prevalence by cluster (%)",
                           year_dir / "heatmap.png")
    # Patient-level plot: for use inside the secure environment, not for export.
    reporting.plot_clusters(coords, labels, f"{cohort} {year}",
                            year_dir / "patient_level_do_not_export" / "clusters.png")

    n_clusters = labels.nunique()
    quality = {"Year": year, "Clusters": n_clusters, **result["metrics"]}
    if n_clusters > 1:
        quality["xie_beni"] = clustering.xie_beni_index(coords.to_numpy(), labels.to_numpy())
    print(f"  {year}: {n_clusters} clusters, silhouette {quality['silhouette']:.2f}")
    return {"profiles": profiles, "subs": subs, "ids": ids, "sizes": sizes,
            "quality": quality, "scores": result["all_scores"].assign(Year=year, Method=method)}


def analyse_cohort(cohort, data_dir, years, method, mapping, out_root):
    """Run every year, then match clusters across years. Returns (scores, tree)."""
    print(f"\n{cohort} - {method}")
    out_dir = out_root / cohort / method
    yearly = []
    for year in years:
        path = data_dir / f"{year}.pkl"
        if not path.exists():
            print(f"  {year}: file not found, skipped")
            continue
        # Pickle files can run code when opened: only load files you trust.
        data = pd.read_pickle(path)
        result = analyse_year(data[COHORTS[cohort]], year, method, mapping, out_dir, cohort)
        if result:
            yearly.append(result)
    if not yearly:
        return None

    def combine(name):
        return {k: v for result in yearly for k, v in result[name].items()}

    quality = pd.DataFrame([r["quality"] for r in yearly]).round(3)
    quality.to_csv(out_dir / "cluster_quality_by_year.csv", index=False)

    # Step 4: which patterns come back year after year?
    membership, prevalence = similarity.match_clusters_across_years(
        combine("profiles"), combine("sizes"))
    membership.to_csv(out_dir / "group_membership.csv", index=False)
    scores = pd.concat([r["scores"] for r in yearly])
    if prevalence.empty:
        print("  no cluster pattern appears in more than one year")
        return scores, None

    subs = similarity.subcondition_prevalence(membership, combine("subs"))
    unique = similarity.unique_patients_per_group(membership, combine("ids"))
    prevalence.to_csv(out_dir / "group_prevalence.csv", index_label="Group")
    subs.to_csv(out_dir / "group_subcondition_prevalence.csv", index=False)

    # Step 5: one-page summaries.
    n_years = membership.groupby("Group")["Year"].nunique()
    columns = {g: f"{g.replace('Group-', 'G')}\n{n_years[g]} yrs" for g in prevalence.index}
    reporting.plot_heatmap(prevalence.T.rename(columns=columns),
                           f"{cohort}: persistent groups, prevalence (%)",
                           out_dir / "group_heatmap.png")
    tree = reporting.build_tree(cohort, prevalence, subs, unique)
    (out_dir / "comorbidity_tree.txt").write_text(tree, encoding="utf-8")
    reporting.save_tree_images([tree], out_dir / "comorbidity_tree.png")
    return scores, tree


def main():
    parser = argparse.ArgumentParser(description="Multimorbidity clustering pipeline")
    parser.add_argument("--data-dir", type=Path, required=True, help="folder with <year>.pkl files")
    parser.add_argument("--mapping", type=Path, required=True, help="condition -> category lookup")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--cohorts", nargs="+", default=list(COHORTS), choices=list(COHORTS))
    parser.add_argument("--methods", nargs="+", default=["hierarchical"], choices=clustering.METHODS)
    parser.add_argument("--years", type=int, nargs=2, default=[2000, 2019], metavar=("FIRST", "LAST"))
    args = parser.parse_args()

    mapping = profiling.load_condition_mapping(args.mapping)
    years = range(args.years[0], args.years[1] + 1)
    trees = {}

    for cohort in args.cohorts:
        all_scores = []
        for method in args.methods:
            outcome = analyse_cohort(cohort, args.data_dir, years, method, mapping, args.out)
            if outcome:
                all_scores.append(outcome[0])
                trees[(method, cohort)] = outcome[1]
        if len(all_scores) > 1:
            ranking = clustering.compare_methods(pd.concat(all_scores))
            ranking.round(2).to_csv(args.out / cohort / "method_ranking.csv")
            print(f"\n{cohort} ranking (1 = best):\n{ranking.round(2).to_string()}")

    # Put the two cohorts side by side so differences are easy to see.
    for method in args.methods:
        pair = [trees.get((method, c)) for c in COHORTS]
        if all(pair):
            reporting.save_tree_images(pair, args.out / f"tree_BAV_vs_Non-BAV_{method}.png")
    print(f"\nResults saved in {args.out}/")


if __name__ == "__main__":
    main()
