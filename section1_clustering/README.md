# Finding multimorbidity patterns in people with bicuspid aortic valve

Which long-term conditions tend to occur together in people born with a bicuspid aortic valve (BAV), and do those patterns last over time?

This Python pipeline groups patients by their recorded conditions in each year from 2000 to 2019, then links similar groups across years to find the patterns that persist. It runs on a BAV cohort and a matched non-BAV cohort so the two can be compared.

**No patient data or study results are in this repository.** The research used linked health records inside the SAIL Databank, a secure research environment. Everything shown here comes from an invented dataset that you can generate and run yourself.

![Heatmap of condition prevalence in each persistent patient group](docs/demo_group_heatmap.png)

*Synthetic demo. Each column is a patient group found in more than one year, and each cell is the percentage with that condition. Blank means too few patients to report. The demo data was built with a cardiometabolic, a respiratory and skin, and a mental health and gastrointestinal patient type. The pipeline recovers them without being told (G01, G02 and G04).*

## Why it matters

BAV is a common congenital heart condition, and care often focuses on the valve and the aorta. Many patients also live with conditions managed by other specialties. Knowing which conditions cluster together can help services plan joined-up care.

## How it works

| Step | What it does | Why this method |
|---|---|---|
| 1. MCA<br>`pipeline/mca.py` | Turns dozens of yes/no condition flags into a few continuous dimensions | It is the categorical counterpart of PCA, so it suits diagnosis flags |
| 2. Clustering<br>`pipeline/clustering.py` | Groups similar patients in each year, trying 2 to 10 clusters | Ward hierarchical clustering is the default. K-means, GMM, fuzzy c-means and HDBSCAN are available for comparison |
| 3. Profiling<br>`pipeline/profiling.py` | Reports age, sex, deaths and condition prevalence per cluster | Turns a cluster number into something a clinician can interpret |
| 4. Matching<br>`pipeline/similarity.py` | Links clusters with similar profiles across years | Cosine similarity compares the shape of a profile, so it copes with prevalence rising as a cohort ages |
| 5. Reporting<br>`pipeline/reporting.py` | Draws heatmaps and a tree of group, category and condition | Fits each pattern into one readable view |

Design choices worth a look:

- **Choosing the number of clusters.** Three quality metrics (silhouette, Calinski-Harabasz, Davies-Bouldin) are combined, because each one alone has blind spots.
- **One cluster per year in each group.** Simple linking can chain two clusters from the same year back together. A union-find structure with a year check prevents that.
- **Counting people once.** The same person appears in many years, so group sizes count unique patients.
- **No looking ahead.** Prevalence uses diagnosis dates, so a 2015 diagnosis never appears in a 2010 profile.

Part of the output tree (synthetic):

```
BAV patients
├── Group-01 [350 unique patients]
│   ├── Non-atherosclerotic cardiovascular disease (87.8%)
│   │   ├── Atrial Fibrillation (43.5%)
│   │   ├── Heart Failure (41.9%)
│   │   └── Hypertension (38.6%)
│   ├── Metabolic (76.6%)
│   │   ├── Obesity (50.4%)
│   │   └── Type 2 Diabetes (43.8%)
```

## Run it yourself

```bash
pip install -r requirements.txt

python make_synthetic_data.py --out synthetic_data
python run_pipeline.py --data-dir synthetic_data --mapping synthetic_data/condition_mapping.csv
```

Results are saved in `results/`. To compare algorithms and rank them:

```bash
python run_pipeline.py --data-dir synthetic_data --mapping synthetic_data/condition_mapping.csv \
    --methods kmeans gmm hierarchical hdbscan
```

Run the tests with `python -m pytest`.

## Protecting patient privacy

- Counts below 10 are hidden in the output tables.
- If one sex is hidden, the other is too, because it could be worked out from the total.
- Patient identifiers are used in memory to count unique people and are never saved.
- The only patient-level plot goes into a folder named `patient_level_do_not_export`.

These checks support a formal output review. They do not replace one. For example, a single hidden age band could still be worked out by subtraction.

## What I revised after reviewing my own code

This is a restructured version of the research code. While preparing it I revised three steps:

| Step | Research version | This version |
|---|---|---|
| Score for choosing the number of clusters | Davies-Bouldin was inverted and also given a negative weight, so it slightly rewarded overlap | Less overlap scores higher |
| Conditions used for matching | A category counted only if one of its specific conditions had 10 or more patients | Every category with 10 or more patients counts |
| Specific-condition prevalence per group | Averaged only over years where the condition was reportable, which overstates it | Averaged over all patients in the group |

Set `REPRODUCE_ORIGINAL_RUN = True` in `pipeline/config.py` to use the research version of these steps.

## Limitations

- Clusters describe conditions that occur together. They do not show that one causes another.
- A missing record is treated as not having the condition.
- Groups grow by linking neighbours, so two members can be less alike than the threshold. The output reports the lowest similarity in each group as well as the highest.
- Hidden small counts are treated as zero when profiles are compared.

## My role

I worked on this as part of a research collaboration with the Division of Cardiovascular Sciences, University of Manchester, extending my MSc project on multimorbidity in congenital heart disease. I developed the MCA, clustering and cross-year matching method and wrote the Python implementation. The grouping of conditions into categories was defined by the clinical team and is not included here. A paper is in preparation.

**Aswathy Vasantha Kumar**, MSc Health Data Science, University of Manchester

**Skills shown:** Python, pandas, scikit-learn, unsupervised learning, electronic health records, disclosure control, testing
