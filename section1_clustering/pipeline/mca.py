"""
Step 1 - Multiple Correspondence Analysis (MCA).

WHY MCA: every patient is described by dozens of yes/no condition flags.
Euclidean distance on raw 0/1 flags treats a very common condition and a rare
one alike, and gets noisy as the number of flags grows. MCA is the categorical
counterpart of PCA: it turns the flags into a few continuous dimensions that
capture which conditions tend to occur together. Clustering then runs on those.
"""

import pandas as pd
from prince import MCA

from . import config


def count_components_to_keep(eigenvalues, n_patients, n_conditions):
    """
    Keep each dimension that explains more than an average share of the variation.

    An eigenvalue is the amount of variation (inertia) one dimension captures.
    The cut-off is total inertia / min(n - 1, p): the share each dimension would
    have if variation were spread evenly. A dimension below that adds more noise
    than signal.

    This is an average-eigenvalue (Kaiser-type) rule. The Karlis-Saporta-Spinakis
    (KSS) rule extends the same idea with an extra margin for sampling error,
    which is not applied here.
    """
    threshold = sum(eigenvalues) / min(n_patients - 1, n_conditions)
    return max(1, sum(value > threshold for value in eigenvalues))


def run_mca(flags):
    """
    Convert a patients x conditions table of 0/1 flags into MCA coordinates.

    Returns one row per patient (same index as `flags`), one column per dimension.
    """
    # MCA expects categories, not numbers, so 0/1 become the labels "0"/"1".
    flags = flags.astype(str)
    n_patients, n_conditions = flags.shape

    # First fit: generous number of dimensions, only to inspect the eigenvalues.
    n_max = min(n_conditions, config.MAX_MCA_COMPONENTS)
    trial = MCA(n_components=n_max, random_state=config.RANDOM_SEED).fit(flags)
    n_keep = count_components_to_keep(trial.eigenvalues_, n_patients, n_conditions)

    # Second fit: only the dimensions worth keeping.
    model = MCA(n_components=n_keep, random_state=config.RANDOM_SEED).fit(flags)
    coords = pd.DataFrame(model.row_coordinates(flags))
    coords.columns = [f"Dim_{i + 1}" for i in range(coords.shape[1])]
    return coords
