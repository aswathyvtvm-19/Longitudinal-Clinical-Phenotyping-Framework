# Longitudinal Comorbidity Phenotyping in Bicuspid Aortic Valve (BAV)

**Healthcare data science · Unsupervised machine learning · Multiple Correspondence Analysis · Longitudinal similarity analysis**

## Project overview

How do patterns of recorded comorbidity vary among patients with bicuspid aortic valve (BAV) and a matched non-BAV comparison cohort over time?

This project explores annual comorbidity phenotypes using categorical diagnosis history, dimensionality reduction, unsupervised clustering and cosine similarity. It was developed from a research workflow for linked healthcare records in the SAIL (Secure Anonymised Information Linkage) Databank, covering 2000–2019.

The public repository is a **data-free, refactored implementation** of the research approach. The example below is generated from fictional records. It does not contain real patient data or report clinical findings.

## Analysis workflow

```mermaid
flowchart TD
    A[Annual cohort snapshots] --> B[Diagnosis history at year end]
    B --> C[Multiple Correspondence Analysis]
    C --> D[Candidate clustering models]
    D --> E[Internal validation and minimum cluster size]
    E --> F[Demographics and comorbidity prevalence]
    F --> G[Cross-year cosine similarity]
    G --> H[Longitudinal groups and weighted summaries]
```

| Stage | Approach | Why it is used |
|---|---|---|
| Temporal preprocessing | Diagnosis dates on or before each analysis year | Prevent future diagnoses from influencing earlier phenotypes |
| Dimensionality reduction | MCA via singular value decomposition (SVD) | Represent categorical disease histories in a numerical space without treating disease codes as continuous quantities |
| Unsupervised learning | K-means, Gaussian mixture models and Ward hierarchical clustering; optional fuzzy c-means and HDBSCAN | Compare complementary definitions of cluster structure |
| Model selection | Silhouette, Calinski–Harabasz and Davies–Bouldin; weighted composite | Assess cohesion and separation rather than relying on a single metric |
| Cluster profiling | Recorded disease prevalence, age and sex distributions, recorded deaths and coverage end | Interpret the statistical groups in healthcare terms |
| Longitudinal linkage | Cosine similarity with thresholds 0.90, 0.85 and 0.80 | Compare disease-profile direction across different years, without comparing independently fitted MCA axes |
| Group summaries | Patient-year-weighted prevalence and distinct patient counts when IDs are available | Distinguish repeated annual observations from unique individuals |

## Synthetic example

The heatmap shows how cluster-level prevalence can make an unsupervised partition interpretable. Darker cells indicate higher recorded prevalence; blank cells represent primary-suppressed counts.

![Synthetic cluster-level prevalence heatmap](docs/synthetic_heatmap.png)

*Illustrative synthetic data only. No real SAIL data, clinical prevalence estimates or research findings are shown.*

## Methodology and technical decisions

### 1. Prepare annual cohort snapshots

Expected input is one row per patient per analysis year. BAV and non-BAV cohorts are processed separately. Each recorded disease is represented as a binary indicator derived from its diagnosis date relative to the analysis year. Demographics are used for cluster interpretation rather than as model features.

The code validates required columns, rejects invalid diagnosis dates and preserves row alignment. It treats absent recorded dates as no recorded diagnosis, not proof of disease absence.

### 2. Apply Multiple Correspondence Analysis (MCA)

MCA is useful when the source features are categorical. The implementation creates a complete-disjunctive indicator matrix, calculates row and column masses, and applies SVD to standardized residuals. Row principal coordinates become the clustering inputs.

A **KSS-inspired component-retention heuristic** uses eigenvalues above the mean of the full nonzero spectrum, retaining at least one dimension. This is a deliberate revision of the original notebook’s capped-eigenvalue calculation, not an assertion of exact numerical equivalence.

### 3. Compare clustering approaches

| Algorithm | Underlying idea |
|---|---|
| K-means | Assign observations to Euclidean centroids |
| Gaussian mixture model (GMM) | Model clusters as probabilistic Gaussian components |
| Ward hierarchical clustering | Iteratively merge groups to limit increases in within-cluster variance |
| Fuzzy c-means (optional) | Estimate soft memberships, then use the highest membership for hard-label reporting |
| HDBSCAN (optional) | Identify dense groups and distinguish noise without specifying a cluster count |

For non-density-based algorithms, candidate cluster counts range from 2 to 10, subject to sample size. The default minimum retained cluster size is 10 and default minimum retained coverage is 80%. These are design parameters, not proof of disclosure compliance. Ineligible partitions are rejected; HDBSCAN noise is excluded rather than designated a phenotype.

### 4. Evaluate clusters

| Metric | Preferred direction | What it describes |
|---|---|---|
| Silhouette score | Higher | Within-cluster cohesion relative to separation |
| Calinski–Harabasz index | Higher | Between-cluster versus within-cluster dispersion |
| Davies–Bouldin index | Lower | Average similarity of each cluster to its most similar alternative |
| Hard-partition Xie–Beni analogue | Lower | Within-cluster dispersion relative to minimum squared centroid separation |

The first three metrics are combined after normalization using 50%, 30% and 20% weights. The original notebook’s Davies–Bouldin double inversion has been corrected. Fixed normalization bounds are heuristic; sensitivity to the bounds, weights and retained coverage should be investigated.

One selected partition per method and year is compared on years shared by all requested methods. Rankings are exploratory: different retention masks can influence comparability, and internal metrics do not establish clinically meaningful phenotypes.

### 5. Build longitudinal profiles

For each cluster-year, disease prevalence is calculated as:

`100 × number of patients with a recorded diagnosis by year-end / number of patients in the cluster`

Vectors use the same disease order across years. Cosine similarity compares profile direction, not the absolute count of patients or individual patient transitions. At each descending threshold, a greedy union-find algorithm links the strongest cross-year edges while enforcing **at most one cluster from each year in a group**. Unmatched clusters remain separate.

Because grouping is transitive, two members of a group can have similarity below its entry threshold. Both minimum and maximum within-group similarities are exported.

### 6. Summarize groups

Group prevalence is patient-year-weighted:

`100 × sum of disease counts across cluster-years / sum of cluster-year sizes`

If a stable patient identifier is available, the union of identifiers provides a separate unique-patient count. A person represented in multiple years contributes multiple observations to the weighted prevalence calculation; this is not unique-person disease prevalence.

Optional sub-disease mapping supports more detailed profiles without embedding the original study mapping.

## Run locally with synthetic data

Use Python 3.12 and install the tested core dependency versions.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python pipeline.py --demo --start-year 2000 --end-year 2002 \
  --methods hierarchical kmeans gmm --out outputs
python -m unittest -v
```

Optional algorithms:

```bash
pip install -r requirements-optional.txt
python pipeline.py --demo --start-year 2000 --end-year 2002 \
  --methods fuzzy hdbscan --out outputs_optional
```

Use a new or empty output directory for each run. Both cohorts are included by default; add `--cohorts BAV` to run one cohort. Use `--help` to see all configuration options.

Core algorithms and regression tests were exercised on synthetic data. The optional fuzzy and HDBSCAN branches require separate integration testing because their dependencies were not available in the review environment.

## Repository structure

```text
.
├── README.md
├── pipeline.py                 # Documented analysis workflow and CLI
├── test_pipeline.py            # Synthetic regression tests
├── requirements.txt            # Core dependencies
├── requirements-optional.txt   # Optional clustering libraries
├── .gitignore                  # Prevent accidental data/output commits
└── docs/
    └── synthetic_heatmap.png  # Fictional example visualization
```

## Outputs

For each cohort and method, the workflow saves annual MCA inertia, candidate evaluations, selected cluster metrics, descriptive demographic tables, comorbidity prevalence tables and heatmaps. Synthetic runs also produce a two-dimensional MCA scatter plot when at least two components are retained.

The longitudinal stage outputs cluster-year group assignments, patient-year-weighted disease summaries, cluster-year prevalence tables, unique-patient totals when available, and a readable text tree. A cohort-level score summary, common-year method ranking and skipped-year log make the run auditable.

## Input contract (authorized private environment only)

The optional private input mode expects trusted annual `YYYY.pkl` files containing a dictionary with `original` (BAV) and `matched` (non-BAV) DataFrames. Pickle files can execute arbitrary code; never load an untrusted file.

| Field | Role |
|---|---|
| `TOP_CAT_FIRST_<CATEGORY>` and matching `_DATE` column | Candidate disease category and first recorded diagnosis date |
| `YOB`, `GNDR_NAME` | Demographic profiling |
| `DOD`, `GP_COVERAGE_END_DATE`, `COHORT_END_DATE` | Optional annual/cumulative follow-up summaries |
| `ALF_E` | Optional stable research identifier used in memory for distinct patient counting; never exported |
| `FIRST_<SUB_DISEASE>` and matching `_DATE` | Optional sub-disease details |

Pass an optional JSON mapping such as `{"Respiratory": ["Example Sub Disease"]}` using `--sub-mapping`; the names must correspond to the normalized input column names. This example is only a schema illustration, not a clinical mapping.

Real-data execution is restricted to an authorized research environment: `--data-dir` requires explicit `--secure-environment`. No automatic disclosure authorization is conferred by this flag or the threshold.

## Data governance and limitations

- Real SAIL patient records, identifiers, linkage files, study mappings, unreviewed statistics and individual MCA coordinates are not included in this repository.
- A minimum cell count of 10 is only primary suppression. Complementary suppression, differencing, derived statistics and release authorization require formal disclosure review. Keep all real-data outputs private until approved.
- The upstream cohort matching, eligibility and data extraction are assumed to have been completed; this repository does not reproduce those steps.
- Recorded diagnoses may reflect missingness, coding and healthcare-contact patterns; inferred clusters are descriptive, not causal.
- Annual cluster numbers are re-assigned by size and cannot be treated as stable patient identifiers.
- MCA, candidate selection and cross-year alignment have been revised for the public example; real-data parity with the notebook has not been established.
- Dense MCA SVD, pairwise silhouette distances and hierarchical linkage may require considerable memory for large cohorts. Benchmark and adapt within the secure environment before production use.
- No clinical results are claimed from a synthetic demonstration. External validation and sensitivity analyses would be needed for clinical inference.

## Technical skills demonstrated

Python · pandas · NumPy · SciPy · scikit-learn · matplotlib · seaborn · categorical dimensionality reduction · unsupervised learning · model evaluation · temporal data preparation · graph-based clustering · reproducibility · automated testing · healthcare data governance.
