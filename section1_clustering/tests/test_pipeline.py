"""
Checks on the parts of the pipeline where a silent mistake would matter most.
Run with:  python -m pytest
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from pipeline import clustering, config, profiling, reporting, similarity  # noqa: E402


def profile(**prevalence):
    return pd.Series(prevalence, dtype=float)


def three_blobs(n=40):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(centre, 0.3, (n, 2)) for centre in (0, 4, 8)])
    return pd.DataFrame(X)


# --- clustering ---------------------------------------------------------------
@pytest.mark.parametrize("method", ["kmeans", "gmm", "hierarchical", "hdbscan"])
def test_each_method_recovers_three_obvious_clusters(method):
    result = clustering.cluster_patients(three_blobs(), method)
    assert result["labels"].nunique() == 3


def test_clusters_are_numbered_from_largest_to_smallest():
    X = pd.concat([three_blobs(), three_blobs().iloc[:40] + 0.01], ignore_index=True)
    sizes = clustering.cluster_patients(X)["labels"].value_counts().sort_index()
    assert sizes.is_monotonic_decreasing


def test_revised_score_prefers_less_overlap(monkeypatch):
    low = {"silhouette": 0.4, "calinski": 300, "davies_bouldin": 0.8}
    high = {**low, "davies_bouldin": 2.0}
    monkeypatch.setattr(config, "REPRODUCE_ORIGINAL_RUN", False)
    assert clustering.composite_score(low) > clustering.composite_score(high)


def test_xie_beni_does_not_depend_on_label_numbers():
    X = three_blobs().to_numpy()
    a, b = np.repeat([0, 1, 2], 40), np.repeat([0, 2, 7], 40)
    assert clustering.xie_beni_index(X, a) == pytest.approx(clustering.xie_beni_index(X, b))


# --- profiling ----------------------------------------------------------------
def test_small_counts_are_hidden():
    assert profiling.suppress(9) == "-"
    assert profiling.suppress(10) == 10


def test_later_diagnoses_do_not_leak_into_earlier_years():
    df = pd.DataFrame({"FIRST_X_DATE": ["2005-03-01", "2011-07-01", None]})
    assert profiling.diagnosed_by(df, "FIRST_X", 2010) == 1


def test_hiding_one_sex_hides_both_and_no_age_is_lost():
    df = pd.DataFrame({
        "Cluster": 0, "AGE": [20] * 12 + [85] * 15,
        "GNDR_NAME": ["Male"] * 5 + ["Female"] * 22,
        "DOD": None, "GP_COVERAGE_END_DATE": None, "COHORT_END_DATE": None})
    overall, by_age = profiling.demographics(df, 2010)
    assert overall.loc[0, ["Male", "Female"]].tolist() == ["-", "-"]
    assert by_age["Age group"].tolist() == ["20-39", "80+"]
    assert by_age["Total Patients"].sum() == len(df)


# --- matching across years ------------------------------------------------------
def test_similar_clusters_are_matched_and_different_ones_are_not():
    profiles = {(2000, 0): profile(Heart=80, Lung=10), (2001, 0): profile(Heart=85, Lung=12),
                (2001, 1): profile(Heart=5, Lung=90)}
    membership, prevalence = similarity.match_clusters_across_years(
        profiles, {k: 50 for k in profiles})
    assert list(prevalence.index) == ["Group-01"]
    assert (membership["Group"] == "Unmatched").sum() == 1


def test_a_group_never_holds_two_clusters_from_one_year():
    # Both 2000 clusters resemble the 2001 one: only the closest may join it.
    profiles = {(2000, 0): profile(A=80, B=20), (2000, 1): profile(A=80, B=30),
                (2001, 0): profile(A=80, B=21)}
    membership, _ = similarity.match_clusters_across_years(profiles, {k: 50 for k in profiles})
    matched = membership[membership["Group"] == "Group-01"]
    assert matched["Year"].is_unique
    assert matched.set_index("Year").loc[2000, "Cluster"] == 0


def test_group_prevalence_is_weighted_by_patients():
    profiles = {(2000, 0): profile(A=100.0), (2001, 0): profile(A=50.0)}
    _, prevalence = similarity.match_clusters_across_years(
        profiles, {(2000, 0): 300, (2001, 0): 100})
    assert prevalence.loc["Group-01", "A"] == pytest.approx(87.5)


def test_person_seen_in_two_years_is_counted_once():
    membership = pd.DataFrame({"Group": "Group-01", "Year": [2000, 2001], "Cluster": 0})
    ids = {(2000, 0): {1, 2, 3}, (2001, 0): {2, 3, 4}}
    assert similarity.unique_patients_per_group(membership, ids) == {"Group-01": 4}


# --- reporting ------------------------------------------------------------------
def test_tree_places_conditions_under_the_right_category():
    prevalence = pd.DataFrame({"Skin": [40.0], "Eye": [1.0]}, index=["Group-01"])
    subs = pd.DataFrame({"Group": ["Group-01"], "Comorbidity": ["Skin"],
                         "Sub-condition": ["Eczema"], "Prevalence (%)": [25.0]})
    tree = reporting.build_tree("Demo", prevalence, subs, {"Group-01": 120})
    assert "Skin (40.0%)" in tree and "Eczema (25.0%)" in tree
    assert "Eye" not in tree          # below the 3% display limit


# --- whole pipeline -----------------------------------------------------------------
def test_full_run_on_synthetic_data(tmp_path):
    pytest.importorskip("prince")
    root = Path(__file__).parents[1]
    data, out = tmp_path / "data", tmp_path / "out"
    subprocess.run([sys.executable, root / "make_synthetic_data.py", "--out", data,
                    "--n-bav", "300", "--n-non-bav", "300", "--years", "2008", "2010"], check=True)
    subprocess.run([sys.executable, root / "run_pipeline.py", "--data-dir", data, "--mapping",
                    data / "condition_mapping.csv", "--out", out, "--years", "2008", "2010"], check=True)
    membership = pd.read_csv(out / "BAV" / "hierarchical" / "group_membership.csv")
    assert (membership["Patients"] >= config.MIN_CELL_COUNT).all()
    assert (out / "tree_BAV_vs_Non-BAV_hierarchical.png").exists()
