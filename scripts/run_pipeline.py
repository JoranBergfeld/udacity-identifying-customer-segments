"""
CLI entry point: runs the full Identify Customer Segments pipeline.

Usage:
    uv run python -m scripts.run_pipeline
    uv run python -m scripts.run_pipeline --help
    uv run python -m scripts.run_pipeline --column-missing-threshold 0.25 --number-of-clusters 12
    uv run python -m scripts.run_pipeline --skip-elbow --number-of-clusters 10

All parameters have defaults derived from exploratory analysis on the
Arvato/Bertelsmann demographic data. Override them via CLI flags.
"""

from __future__ import annotations

import argparse
import sys

from scripts.step_0_load_data import (
    load_customer_data,
    load_feature_summary,
    load_population_data,
)
from scripts.step_1_preprocessing import (
    classify_categorical_columns,
    compute_column_missing_proportions,
    compute_row_missing_counts,
    clean_data,
    identify_categorical_columns,
    identify_columns_to_drop,
    identify_mixed_columns,
    parse_missing_value_codes,
    replace_missing_value_codes_with_nan,
    split_by_row_missing_threshold,
)
from scripts.step_2_feature_transformation import (
    apply_fitted_imputer,
    apply_fitted_pca,
    apply_fitted_scaler,
    fit_full_pca,
    fit_reduced_pca,
    get_cumulative_explained_variance,
    get_principal_component_weights,
    impute_missing_values,
    scale_features,
)
from scripts.step_3_clustering import (
    compute_cluster_proportion_differences,
    compute_cluster_proportions,
    compute_kmeans_scores_for_cluster_range,
    fit_final_kmeans,
    interpret_cluster_via_inverse_transform,
    predict_clusters,
)


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with all pipeline parameters."""
    parser = argparse.ArgumentParser(
        description="Identify Customer Segments — Full Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--data-directory",
        type=str,
        default="data",
        help="Path to directory containing the CSV data files.",
    )

    # Step 1 parameters
    parser.add_argument(
        "--column-missing-threshold",
        type=float,
        default=0.20,
        help=(
            "Drop columns with missing proportion above this threshold. "
            "Determined by inspecting the column missing distribution and "
            "picking the natural break point (gap between 34.8%% and 17.7%%)."
        ),
    )
    parser.add_argument(
        "--row-missing-threshold",
        type=float,
        default=0.13,
        help=(
            "Split rows: keep rows with missing proportion above this "
            "threshold. Uses the same convention as --column-missing-threshold. "
            "Default 0.13 corresponds to ~10 columns out of 79 remaining."
        ),
    )

    # Step 2 parameters
    parser.add_argument(
        "--number-of-components",
        type=int,
        default=25,
        help=(
            "Number of PCA components to retain. 25 components capture "
            "84.2%% of total variance in this dataset."
        ),
    )

    # Step 3 parameters
    parser.add_argument(
        "--skip-elbow",
        action="store_true",
        help=(
            "Skip the expensive K-Means elbow analysis (fitting K=2..max). "
            "Use when you already know the number of clusters."
        ),
    )
    parser.add_argument(
        "--minimum-clusters",
        type=int,
        default=2,
        help="Minimum cluster count for elbow analysis.",
    )
    parser.add_argument(
        "--maximum-clusters",
        type=int,
        default=25,
        help="Maximum cluster count for elbow analysis.",
    )
    parser.add_argument(
        "--number-of-clusters",
        type=int,
        default=10,
        help=(
            "Number of clusters for the final K-Means fit. Determined by "
            "inspecting the elbow plot. The curve for this dataset decreases "
            "steadily without a sharp elbow; 10 is chosen as a reasonable "
            "balance in the 8-12 range where the rate of decrease slows."
        ),
    )

    return parser


def print_section(title: str) -> None:
    """Print a section header."""
    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)


def run_pipeline(arguments: argparse.Namespace) -> None:
    """Execute the full pipeline with the given parameters."""

    # ==============================================================
    # Step 0: Load the Data
    # ==============================================================
    print_section("STEP 0: Load the Data")

    population_dataframe = load_population_data(arguments.data_directory)
    feature_summary = load_feature_summary(arguments.data_directory)

    print(f"Population shape: {population_dataframe.shape}")
    print(f"Feature summary shape: {feature_summary.shape}")
    print(f"Feature types:\n{feature_summary['type'].value_counts()}")

    # ==============================================================
    # Step 1.1.1: Convert Missing Value Codes to NaNs
    # ==============================================================
    print_section("STEP 1.1.1: Convert Missing Value Codes to NaNs")

    missing_value_codes = parse_missing_value_codes(feature_summary)
    nan_count_before = population_dataframe.isnull().sum().sum()
    population_dataframe = replace_missing_value_codes_with_nan(population_dataframe, missing_value_codes)
    nan_count_after = population_dataframe.isnull().sum().sum()

    print(f"NaN count before code replacement: {nan_count_before}")
    print(f"NaN count after code replacement:  {nan_count_after}")
    print(f"New NaNs introduced: {nan_count_after - nan_count_before}")

    # ==============================================================
    # Step 1.1.2: Assess Missing Data in Each Column
    # ==============================================================
    print_section("STEP 1.1.2: Assess Missing Data in Each Column")

    column_missing_proportions = compute_column_missing_proportions(population_dataframe)
    print("Top 15 columns by missing proportion:" + column_missing_proportions.head(15).to_string())

    columns_to_drop = identify_columns_to_drop(column_missing_proportions, arguments.column_missing_threshold)
    print(f"Columns to drop (>{arguments.column_missing_threshold:.0%} missing): "f"{columns_to_drop}")
    print(f"Number of columns to drop: {len(columns_to_drop)}")

    # ==============================================================
    # Step 1.1.3: Assess Missing Data in Each Row
    # ==============================================================
    print_section("STEP 1.1.3: Assess Missing Data in Each Row")

    population_after_column_drop = population_dataframe.drop(columns=columns_to_drop)
    row_missing_counts = compute_row_missing_counts(population_after_column_drop)
    print("Row missing count statistics:")
    print(row_missing_counts.describe())
    print("\nRow missing count distribution (selected percentiles):")
    for percentile in [50, 75, 90, 95, 99]:
        value = row_missing_counts.quantile(percentile / 100)
        print(f"{percentile}th percentile: {value:.0f}")

    row_split = split_by_row_missing_threshold(population_after_column_drop, arguments.row_missing_threshold)
    number_of_columns = population_after_column_drop.shape[1]
    max_missing_count = int(arguments.row_missing_threshold * number_of_columns)
    print(f"Using row missing threshold: {arguments.row_missing_threshold:.0%} ({max_missing_count} of {number_of_columns} columns)")
    print(f"Rows kept (below/equal threshold): {len(row_split.below_threshold)}")
    print(f"Rows dropped (above threshold):    {len(row_split.above_threshold)}")

    # ==============================================================
    # Step 1.2: Select and Re-Encode Features
    # ==============================================================
    print_section("STEP 1.2: Select and Re-Encode Features")

    categorical_columns = identify_categorical_columns(feature_summary)
    mixed_columns = identify_mixed_columns(feature_summary)
    print(f"Categorical columns ({len(categorical_columns)}): {categorical_columns}")
    print(f"Mixed columns ({len(mixed_columns)}): {mixed_columns}")

    classification = classify_categorical_columns(population_after_column_drop, categorical_columns)
    print(f"\nBinary numeric (keep): {classification.binary_numeric}")
    print(f"Multi-level (drop):    {classification.multi_level}")
    print(f"Binary non-numeric (re-encode): {classification.binary_non_numeric}")

    engineered_mixed = ["PRAEGENDE_JUGENDJAHRE", "CAMEO_INTL_2015"]
    mixed_columns_to_drop = [
        column for column in mixed_columns if column not in engineered_mixed
    ]
    print(f"\nMixed columns to engineer: {engineered_mixed}")
    print(f"Mixed columns to drop:     {mixed_columns_to_drop}")

    # ==============================================================
    # Step 1.3: Create a Cleaning Function — run on population
    # ==============================================================
    print_section("STEP 1.3: Run clean_data() on Population Data")

    population_cleaning = clean_data(
        dataframe=load_population_data(arguments.data_directory),
        feature_summary=feature_summary,
        columns_to_drop_for_missing_data=columns_to_drop,
        multi_level_categorical_columns=classification.multi_level,
        mixed_columns_to_drop=mixed_columns_to_drop,
        row_missing_threshold=arguments.row_missing_threshold,
    )
    print(f"Cleaned population shape: {population_cleaning.cleaned_dataframe.shape}")
    print(f"High-missing rows shape:  {population_cleaning.high_missing_rows.shape}")
    print(f"Columns ({len(population_cleaning.cleaned_dataframe.columns)}):")
    print(f"  {list(population_cleaning.cleaned_dataframe.columns)}")

    # ==============================================================
    # Step 1.3b: Run clean_data() on Customer Data
    # ==============================================================
    print_section("STEP 1.3b: Run clean_data() on Customer Data")

    customer_dataframe = load_customer_data(arguments.data_directory)
    print(f"Raw customer shape: {customer_dataframe.shape}")

    customer_cleaning = clean_data(
        dataframe=customer_dataframe,
        feature_summary=feature_summary,
        columns_to_drop_for_missing_data=columns_to_drop,
        multi_level_categorical_columns=classification.multi_level,
        mixed_columns_to_drop=mixed_columns_to_drop,
        row_missing_threshold=arguments.row_missing_threshold,
    )
    print(f"Cleaned customer shape: {customer_cleaning.cleaned_dataframe.shape}")
    print(f"High-missing rows:      {customer_cleaning.high_missing_rows.shape}")

    population_columns = set(population_cleaning.cleaned_dataframe.columns)
    customer_columns = set(customer_cleaning.cleaned_dataframe.columns)
    columns_match = population_columns == customer_columns
    print(f"Columns match between datasets: {columns_match}")
    if not columns_match:
        print(f"  In population only: {population_columns - customer_columns}")
        print(f"  In customer only:   {customer_columns - population_columns}")
        print("ERROR: Column mismatch — pipeline cannot continue.")
        sys.exit(1)

    # ==============================================================
    # Step 2.1: Apply Feature Scaling
    # ==============================================================
    print_section("STEP 2.1: Apply Feature Scaling")

    imputation = impute_missing_values(population_cleaning.cleaned_dataframe)
    print(f"Remaining NaNs after imputation: {imputation.dataframe.isnull().sum().sum()}")

    scaling = scale_features(imputation.dataframe)
    print(f"Scaled data shape: {scaling.scaled_data.shape}")
    print(f"Scaled data mean (should be ~0): {scaling.scaled_data.mean():.6f}")
    print(f"Scaled data std (should be ~1): {scaling.scaled_data.std():.6f}")

    # ==============================================================
    # Step 2.2: Perform Dimensionality Reduction
    # ==============================================================
    print_section("STEP 2.2: Perform Dimensionality Reduction (PCA)")

    full_pca = fit_full_pca(scaling.scaled_data)
    cumulative_variance = get_cumulative_explained_variance(full_pca)

    print("Cumulative explained variance at key component counts:")
    feature_count = scaling.scaled_data.shape[1]
    for component_count in [5, 10, 15, 20, 25, 30, 35, 40, 50, feature_count]:
        if component_count <= len(cumulative_variance):
            print(f"{component_count:3d} components: {cumulative_variance[component_count - 1]:.4f} ({cumulative_variance[component_count - 1]:.1%})")

    pca_result = fit_reduced_pca(scaling.scaled_data, arguments.number_of_components)
    print(f"Retaining {arguments.number_of_components} components ({cumulative_variance[arguments.number_of_components - 1]:.1%} variance)")
    print(f"PCA-reduced data shape: {pca_result.transformed_data.shape}")

    # ==============================================================
    # Step 2.3: Interpret Principal Components
    # ==============================================================
    print_section("STEP 2.3: Interpret Principal Components")

    feature_names = list(imputation.dataframe.columns)
    for component_index in range(min(3, arguments.number_of_components)):
        weights = get_principal_component_weights(full_pca, feature_names, component_index)
        explained = full_pca.explained_variance_ratio_[component_index]
        print(f"Component {component_index + 1} ({explained:.2%} variance):")
        print("Top positive weights:")
        top_positive = weights[weights > 0].head(5)
        for name, weight in top_positive.items():
            print(f"    {name:30s} {weight:+.4f}")
        print("Top negative weights:")
        top_negative = weights[weights < 0].head(5)
        for name, weight in top_negative.items():
            print(f"    {name:30s} {weight:+.4f}")

    # ==============================================================
    # Step 3.1: Apply Clustering to General Population
    # ==============================================================
    if not arguments.skip_elbow:
        print_section("STEP 3.1: K-Means Elbow Analysis")

        kmeans_scores = compute_kmeans_scores_for_cluster_range(pca_result.transformed_data, minimum_clusters=arguments.minimum_clusters, maximum_clusters=arguments.maximum_clusters)
        print("\nK-Means average within-cluster distances:")
        for cluster_count, score in sorted(kmeans_scores.items()):
            print(f"  K={cluster_count:2d}: {score:.4f}")
    else:
        print_section("STEP 3.1: K-Means Elbow Analysis (SKIPPED)")
        print(f"Using pre-determined cluster count: {arguments.number_of_clusters}")

    print_section("STEP 3.1b: Fit Final K-Means")

    population_kmeans = fit_final_kmeans(pca_result.transformed_data, arguments.number_of_clusters)
    print(f"Number of clusters: {arguments.number_of_clusters}")
    print(f"Population cluster distribution:")
    population_proportions = compute_cluster_proportions(population_kmeans.cluster_labels, arguments.number_of_clusters)
    print(population_proportions.to_string())

    # ==============================================================
    # Step 3.2: Apply All Steps to the Customer Data
    # ==============================================================
    print_section("STEP 3.2: Apply Pipeline to Customer Data")

    customer_imputed = apply_fitted_imputer(customer_cleaning.cleaned_dataframe, imputation.fitted_imputer)
    customer_scaled = apply_fitted_scaler(customer_imputed, scaling.fitted_scaler)
    customer_pca = apply_fitted_pca(customer_scaled, pca_result.fitted_pca)
    customer_labels = predict_clusters(customer_pca, population_kmeans.fitted_kmeans)
    print(f"Customer data processed: {len(customer_labels)} samples clustered")

    customer_proportions = compute_cluster_proportions(customer_labels, arguments.number_of_clusters)
    print(f"Customer cluster distribution:")
    print(customer_proportions.to_string())

    # ==============================================================
    # Step 3.3: Compare Customer Data to Demographics Data
    # ==============================================================
    print_section("STEP 3.3: Compare Customer Data to Demographics Data")

    differences = compute_cluster_proportion_differences(population_proportions, customer_proportions)
    print("Cluster proportion differences (customer - population):")
    print(differences.to_string())

    overrepresented_cluster = differences.idxmax()
    underrepresented_cluster = differences.idxmin()
    print(f"Most overrepresented cluster:  {overrepresented_cluster} ({differences.max():+.4f})")
    print(f"Most underrepresented cluster: {underrepresented_cluster} ({differences.min():+.4f})")

    # ----------------------------------------------------------
    # Interpret key clusters
    # ----------------------------------------------------------
    print_section("STEP 3.3b: Interpret Key Clusters")

    for cluster_index, label in [
        (overrepresented_cluster, "OVERREPRESENTED (target audience)"),
        (underrepresented_cluster, "UNDERREPRESENTED (not target audience)"),
    ]:
        centroid = population_kmeans.fitted_kmeans.cluster_centers_[cluster_index]
        original_features = interpret_cluster_via_inverse_transform(centroid, pca_result.fitted_pca, scaling.fitted_scaler, feature_names)
        print(f"Cluster {cluster_index} — {label}:")
        print("Top 10 features by magnitude in original feature space:")
        for name, value in original_features.head(10).items():
            print(f"    {name:30s} {value:+.4f}")

    # ==============================================================
    # Summary
    # ==============================================================
    print_section("PIPELINE COMPLETE")
    print("Parameters used:")
    print(f"  --data-directory           {arguments.data_directory}")
    print(f"  --column-missing-threshold {arguments.column_missing_threshold}")
    print(f"  --row-missing-threshold    {arguments.row_missing_threshold}")
    print(f"  --number-of-components     {arguments.number_of_components}")
    print(f"  --number-of-clusters       {arguments.number_of_clusters}")
    if not arguments.skip_elbow:
        print(f"  --minimum-clusters         {arguments.minimum_clusters}")
        print(f"  --maximum-clusters         {arguments.maximum_clusters}")
    else:
        print("  --skip-elbow               (elbow analysis skipped)")


def main() -> None:
    """Parse arguments and run the pipeline."""
    parser = build_argument_parser()
    arguments = parser.parse_args()
    run_pipeline(arguments)


if __name__ == "__main__":
    main()
