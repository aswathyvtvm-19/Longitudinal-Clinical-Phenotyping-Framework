"""
Step 3 - Describe who is in each cluster and which conditions define it.

WHY: a cluster number means nothing to a clinician. These tables turn it into a
profile: size, age, sex, and the share of patients with each condition.
"""

import pandas as pd

from . import config

CATEGORY_PREFIX = "TOP_CAT_FIRST_"
CONDITION_PREFIX = "FIRST_"
# Helper columns that share the prefix but are not yes/no condition flags.
NON_FLAG_SUFFIXES = ("_DATE", "_AGE", "_AFTER_CHD")

# right=False below means each band includes its lower edge: 20 falls in 20-39.
AGE_EDGES = [0, 20, 40, 60, 80, 130]
AGE_LABELS = ["0-19", "20-39", "40-59", "60-79", "80+"]


def category_columns(df):
    """The broad condition-category flags used as input to MCA."""
    return [c for c in df.columns
            if c.startswith(CATEGORY_PREFIX) and not c.endswith(NON_FLAG_SUFFIXES)]


def tidy_name(name):
    """'TOP_CAT_FIRST_MENTAL_HEALTH' -> 'Mental Health'."""
    name = name.removeprefix(CATEGORY_PREFIX).replace("_", " ").strip().title()
    return config.DISPLAY_NAMES.get(name, name)


def suppress(count):
    """Hide small counts. Zero is hidden as well, so '-' always means '< 10'."""
    return int(count) if count >= config.MIN_CELL_COUNT else "-"


def load_condition_mapping(path):
    """
    Read the lookup that says which specific conditions belong to each category.

    Needs two columns, Sub_disease and Comorbidity (.csv or .xlsx).
    Returns {'MENTAL HEALTH': ['DEPRESSION', 'ANXIETY'], ...}.
    """
    path = str(path)
    table = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)
    # Normalise spelling so the names match the column names in the data.
    category = table["Comorbidity"].astype(str).str.replace("_", " ").str.strip().str.upper()
    condition = table["Sub_disease"].astype(str).str.strip().str.replace(" ", "_").str.upper()
    return condition.groupby(category).apply(list).to_dict()


def diagnosed_by(df, flag_column, year):
    """
    Number of patients diagnosed on or before the end of `year`.

    The diagnosis DATE is used, not the flag, so a later diagnosis can never
    leak into an earlier year.
    """
    date_column = f"{flag_column}_DATE"
    if date_column not in df.columns:
        return 0
    return int((pd.to_datetime(df[date_column], errors="coerce").dt.year <= year).sum())


def condition_prevalence(cluster_df, year, mapping):
    """
    Prevalence of each category, and of the conditions within it, in one cluster.

    Returns two tables: categories and sub-conditions. Rows describing fewer than
    MIN_CELL_COUNT patients are left out.
    """
    n = len(cluster_df)
    categories, subconditions = [], []

    for column in category_columns(cluster_df):
        count = diagnosed_by(cluster_df, column, year)
        if count < config.MIN_CELL_COUNT:
            continue
        name = tidy_name(column)
        lookup = column.removeprefix(CATEGORY_PREFIX).replace("_", " ").upper()

        reportable = []
        for condition in mapping.get(lookup, []):
            sub_count = diagnosed_by(cluster_df, CONDITION_PREFIX + condition, year)
            if sub_count >= config.MIN_CELL_COUNT:
                reportable.append({
                    "Comorbidity": name,
                    "Sub-condition": tidy_name(condition),
                    "Patients": sub_count,
                    "Prevalence (%)": round(sub_count / n * 100, 2),
                })
        subconditions += reportable

        # Original run: a category was kept only if at least one of its
        # conditions was itself large enough to report.
        if config.REPRODUCE_ORIGINAL_RUN and not reportable:
            continue
        categories.append({"Comorbidity": name, "Patients": count,
                           "Prevalence (%)": round(count / n * 100, 2)})

    categories = pd.DataFrame(categories, columns=["Comorbidity", "Patients", "Prevalence (%)"])
    subconditions = pd.DataFrame(
        subconditions, columns=["Comorbidity", "Sub-condition", "Patients", "Prevalence (%)"])
    return (categories.sort_values("Prevalence (%)", ascending=False, ignore_index=True),
            subconditions.sort_values(["Comorbidity", "Prevalence (%)"],
                                      ascending=[True, False], ignore_index=True))


def _describe(group, year):
    """Counts shared by the overall and the age-band tables."""
    year_end = pd.Timestamp(year, 12, 31)
    died = pd.to_datetime(group["DOD"], errors="coerce").dt.year == year
    gp_end = pd.to_datetime(group["GP_COVERAGE_END_DATE"], errors="coerce") <= year_end
    cohort_end = pd.to_datetime(group["COHORT_END_DATE"], errors="coerce") <= year_end
    male = suppress((group["GNDR_NAME"] == "Male").sum())
    female = suppress((group["GNDR_NAME"] == "Female").sum())
    if "-" in (male, female):
        # Hiding only one sex is not enough: total - other sex would reveal it.
        male = female = "-"
    return {
        "Total Patients": suppress(len(group)),
        "Male": male,
        "Female": female,
        "Deaths in year": suppress(died.sum()),     # this year only, not cumulative
        "GP coverage ended": suppress(gp_end.sum()),
        "Follow-up ended": suppress(cohort_end.sum()),
    }


def demographics(df, year):
    """Two tables: one row per cluster, and one row per cluster and age band."""
    bands = pd.cut(df["AGE"], bins=AGE_EDGES, labels=AGE_LABELS, right=False)
    overall, by_age = [], []
    for cluster, group in df.groupby("Cluster"):
        overall.append({"Cluster": cluster, **_describe(group, year)})
        for band in AGE_LABELS:
            in_band = group[bands.loc[group.index] == band]
            if len(in_band):
                by_age.append({"Cluster": cluster, "Age group": band, **_describe(in_band, year)})
    return pd.DataFrame(overall), pd.DataFrame(by_age)
