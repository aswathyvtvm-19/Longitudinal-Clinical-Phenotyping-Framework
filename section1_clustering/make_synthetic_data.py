"""
Create a fully synthetic cohort so the pipeline can be run by anyone.

WHY THIS FILE EXISTS
--------------------
The real records sit inside the SAIL Databank Trusted Research Environment and
can never be shared. This script invents patients with the same *file layout*
(one pickle per year, one row per person, one flag + first-diagnosis date per
condition) so that a reader can run every step end to end.

Nothing here is derived from SAIL data. The condition names, the groupings, the
prevalences and the age profile are all made up, and results obtained from
these files have no clinical meaning.

Usage:  python make_synthetic_data.py --out synthetic_data
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Invented two-level hierarchy: broad category -> the specific conditions in it.
HIERARCHY = {
    "CARDIOVASCULAR": ["HYPERTENSION", "HEART_FAILURE", "ATRIAL_FIBRILLATION"],
    "METABOLIC": ["TYPE_2_DIABETES", "OBESITY"],
    "RESPIRATORY": ["ASTHMA", "COPD"],
    "MENTAL_HEALTH": ["DEPRESSION", "ANXIETY"],
    "MUSCULOSKELETAL": ["OSTEOARTHRITIS", "BACK_PAIN"],
    "SKIN": ["ECZEMA", "PSORIASIS"],
    "GASTROINTESTINAL": ["REFLUX", "IRRITABLE_BOWEL"],
    "RENAL": ["CHRONIC_KIDNEY_DISEASE"],
    "NEUROLOGICAL": ["MIGRAINE", "EPILEPSY"],
    "EYE": ["CATARACT", "GLAUCOMA"],
}

# Hidden "patient types". Each lifts the lifetime risk of a few categories.
# The clustering step should partly rediscover these, which makes the demo a
# useful sanity check and not only a smoke test.
PHENOTYPES = {
    "cardiometabolic": {"CARDIOVASCULAR": 0.85, "METABOLIC": 0.75, "RENAL": 0.45},
    "respiratory_skin": {"RESPIRATORY": 0.85, "SKIN": 0.75},
    "mental_health_gi": {"MENTAL_HEALTH": 0.85, "GASTROINTESTINAL": 0.65, "NEUROLOGICAL": 0.40},
    "low_burden": {},
}
BACKGROUND_RISK = 0.12


def simulate_people(n, cardiac_boost, rng, id_offset):
    """Simulate each person once: birth year, sex, death, and all onset dates."""
    birth_year = rng.integers(1930, 1998, n)
    people = pd.DataFrame({
        "ALF_E": np.arange(n) + id_offset,      # fake ID; same column name as SAIL
        "YOB": birth_year,
        "GNDR_NAME": rng.choice(["Male", "Female"], n),
    })

    def random_dates(first_year, last_year, size):
        start = pd.Timestamp(first_year, 1, 1)
        days = (pd.Timestamp(last_year, 12, 31) - start).days
        return start + pd.to_timedelta(rng.integers(0, days, size), unit="D")

    dies = rng.random(n) < 0.12
    people["DOD"] = pd.Series(random_dates(2001, 2024, n)).where(dies)
    leaves = rng.random(n) < 0.10
    people["GP_COVERAGE_END_DATE"] = pd.Series(random_dates(2003, 2024, n)).where(leaves)
    people["COHORT_END_DATE"] = people[["DOD", "GP_COVERAGE_END_DATE"]].min(axis=1)

    phenotype = rng.choice(list(PHENOTYPES), n, p=[0.30, 0.22, 0.23, 0.25])
    onsets = {}
    for category, conditions in HIERARCHY.items():
        risk = np.array([PHENOTYPES[p].get(category, BACKGROUND_RISK) for p in phenotype])
        if category == "CARDIOVASCULAR":
            risk = np.clip(risk + cardiac_boost, 0, 0.97)
        affected = rng.random(n) < risk
        # Each affected person gets one main condition; some also get a second.
        main = rng.integers(0, len(conditions), n)
        for i, condition in enumerate(conditions):
            has_it = affected & ((main == i) | (rng.random(n) < 0.25))
            onsets[condition] = pd.Series(random_dates(1990, 2019, n)).where(has_it)
    return people, onsets


def snapshot(people, onsets, year):
    """Return the cohort as it would look at the end of `year`."""
    year_end = pd.Timestamp(year, 12, 31)
    year_start = pd.Timestamp(year, 1, 1)
    # Keep people still under follow-up at some point during this year.
    present = people["COHORT_END_DATE"].isna() | (people["COHORT_END_DATE"] >= year_start)
    columns = {}
    for category, conditions in HIERARCHY.items():
        dates = pd.DataFrame({c: onsets[c].where(onsets[c] <= year_end) for c in conditions})
        for c in conditions:
            columns[f"FIRST_{c}"] = dates[c].notna().astype(int)
            columns[f"FIRST_{c}_DATE"] = dates[c]
        # Category onset = earliest onset among the conditions inside it.
        first = dates.min(axis=1)
        columns[f"TOP_CAT_FIRST_{category}"] = first.notna().astype(int)
        columns[f"TOP_CAT_FIRST_{category}_DATE"] = first
    return pd.concat([people, pd.DataFrame(columns)], axis=1)[present].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--out", default="synthetic_data")
    parser.add_argument("--n-bav", type=int, default=900)
    parser.add_argument("--n-non-bav", type=int, default=1800)
    parser.add_argument("--years", type=int, nargs=2, default=[2000, 2019], metavar=("FIRST", "LAST"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bav = simulate_people(args.n_bav, 0.10, rng, id_offset=1)
    non_bav = simulate_people(args.n_non_bav, 0.0, rng, id_offset=100_001)
    for year in range(args.years[0], args.years[1] + 1):
        pd.to_pickle({"original": snapshot(*bav, year), "matched": snapshot(*non_bav, year)},
                     out / f"{year}.pkl")

    mapping = [(sub, cat) for cat, subs in HIERARCHY.items() for sub in subs]
    pd.DataFrame(mapping, columns=["Sub_disease", "Comorbidity"]).to_csv(
        out / "condition_mapping.csv", index=False)
    print(f"Synthetic cohort written to {out}/")


if __name__ == "__main__":
    main()
