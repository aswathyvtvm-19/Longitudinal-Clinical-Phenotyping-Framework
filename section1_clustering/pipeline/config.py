"""
Every setting the analysis depends on, in one place.

WHY: analytic choices (thresholds, seeds, weights) should be visible and easy to
question, not buried inside functions.
"""

RANDOM_SEED = 42

# --- Disclosure control -----------------------------------------------------
# Any count below this is withheld from the output tables. Small counts can make
# a patient identifiable, so this is applied before anything is saved for export.
MIN_CELL_COUNT = 10

# --- MCA ----------------------------------------------------------------------
# Upper limit on the number of dimensions calculated before the selection rule.
MAX_MCA_COMPONENTS = 20

# --- Clustering -----------------------------------------------------------------
MAX_CLUSTERS = 10        # k = 2..10 is tried for every year
MIN_CLUSTER_SIZE = 10    # smaller clusters are dropped (unstable and disclosive)

# The number of clusters is chosen with a weighted score, because each metric
# rewards something slightly different and none is reliable alone.
METRIC_WEIGHTS = {"silhouette": 0.5, "calinski": 0.3, "davies_bouldin": 0.2}
# Ranges used to put the three metrics on a comparable scale.
METRIC_BOUNDS = {"silhouette": (-1, 1), "calinski": (0, 1000), "davies_bouldin": (0, 10)}

# --- Matching clusters across years ----------------------------------------------
# Strictest level first: the most similar clusters are matched before the rule
# is relaxed for whatever is left.
SIMILARITY_THRESHOLDS = (0.90, 0.85, 0.80)
TOP_N_CONDITIONS = 15

# --- Reporting --------------------------------------------------------------------
MIN_PREVALENCE_IN_TREE = 3.0   # percent; hides very rare conditions in the tree
TOP_N_SUBCONDITIONS = 10

# Clearer names for reports. "Cardiovascular" is renamed because the category
# excludes atherosclerotic disease, which the short name does not tell a reader.
DISPLAY_NAMES = {
    "Cardiovascular": "Non-atherosclerotic cardiovascular disease",
    "Copd": "COPD",
}

# --- Reproducibility switch ---------------------------------------------------------
# When preparing this public version I reviewed the research code and revised three
# steps (listed in the README under "What I revised after reviewing my own code").
#   False = revised logic (default)
#   True  = behave exactly like the research version, for comparison
REPRODUCE_ORIGINAL_RUN = False
