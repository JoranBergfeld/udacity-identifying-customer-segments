# Identifying Customer Segments

A Udacity Data Science Nanodegree project that uses unsupervised learning to identify segments of the German population that form the core customer base for a mail-order sales company. The data is provided by Bertelsmann Arvato Analytics.

The analysis applies PCA for dimensionality reduction and K-Means clustering to compare general population demographics against customer demographics, identifying which population segments are overrepresented or underrepresented among customers.

## Project structure

- `Identify_Customer_Segments.ipynb` — Main notebook with the full analysis, visualizations, and discussion.
- `scripts/` — Reusable Python modules that the notebook imports:
  - `step_0_load_data.py` — Data loading functions.
  - `step_1_preprocessing.py` — Missing value handling, feature engineering, categorical encoding, and the reusable `clean_data()` function.
  - `step_2_feature_transformation.py` — Imputation, feature scaling, PCA, and component interpretation.
  - `step_3_clustering.py` — K-Means fitting, cluster comparison, and inverse transform for interpretation.
  - `run_pipeline.py` — CLI entry point that runs the full pipeline end-to-end with configurable parameters.
  - `common.py` — Shared dataclasses and constants.
- `results/` — Pipeline output logs for different parameter configurations and a detailed analysis of how parameter choices affect the segmentation.

## Data

Due to the terms of use, the datasets cannot be included in this repository. The following files are expected in a `data/` directory:

- `Udacity_AZDIAS_Subset.csv` — General population demographics (891,211 rows x 85 columns).
- `Udacity_CUSTOMERS_Subset.csv` — Customer demographics (191,652 rows x 85 columns).
- `AZDIAS_Feature_Summary.csv` — Feature metadata (85 rows x 4 columns).

All CSV files use semicolon (`;`) delimiters.

## Environment

- **Python**: 3.13
- **Package manager**: [uv](https://docs.astral.sh/uv/)
- **Dependencies** (managed via `pyproject.toml`):
  - ipykernel >= 6.29.5
  - matplotlib >= 3.10.8
  - numpy >= 2.4.4
  - pandas >= 3.0.2
  - scikit-learn >= 1.8.0
  - seaborn >= 0.13.2

## Setup

```bash
# Install uv if you don't have it
# See https://docs.astral.sh/uv/getting-started/installation/

# Install dependencies
uv sync

# Run the notebook
uv run jupyter notebook Identify_Customer_Segments.ipynb

# Or run the full pipeline from the command line
uv run python -m scripts.run_pipeline
uv run python -m scripts.run_pipeline --help
```

## Pipeline parameters

The CLI pipeline accepts several parameters, all with sensible defaults:

| Parameter | Default | Description |
| --- | --- | --- |
| `--column-missing-threshold` | 0.20 | Drop columns with missing proportion above this value |
| `--row-missing-threshold` | 0.13 | Drop rows with missing proportion above this value |
| `--number-of-components` | 25 | Number of PCA components to retain |
| `--number-of-clusters` | 10 | Number of K-Means clusters |
| `--skip-elbow` | false | Skip the elbow analysis (use when cluster count is known) |
| `--minimum-clusters` | 2 | Minimum K for elbow analysis |
| `--maximum-clusters` | 25 | Maximum K for elbow analysis |
