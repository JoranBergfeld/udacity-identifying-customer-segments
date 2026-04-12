"""
Step 3: Clustering

Handles all clustering operations:
  - Step 3.1: Apply clustering to general population (K-Means + elbow)
  - Step 3.2: Apply all steps to the customer data
  - Step 3.3: Compare customer data to demographics data

Assumptions documented inline where decisions were made.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from scripts.common import KMeansResult


# ============================================================
# Step 3.1: Apply Clustering to General Population
# ============================================================

def compute_kmeans_scores_for_cluster_range(pca_transformed_data: NDArray[np.float64], minimum_clusters: int, maximum_clusters: int, random_state: int = 42) -> Dict[int, float]:
    """
    Fit KMeans for each cluster count and return average within-cluster distances.

    KMeans.score() returns the negative sum of squared distances to the nearest cluster center. 
    We negate it and divide by the number of samples to get the average per-sample distance, which is easier to interpret in an elbow plot.

    ASSUMPTION: n_init=10 is used (sklearn default) to reduce sensitivity to random initialization. random_state is fixed for reproducibility.
    """
    number_of_samples = pca_transformed_data.shape[0]
    scores: Dict[int, float] = {}

    for cluster_count in range(minimum_clusters, maximum_clusters + 1):
        print(f"  Fitting KMeans with {cluster_count} clusters...")
        kmeans = KMeans(n_clusters=cluster_count, random_state=random_state, n_init=10)
        kmeans.fit(pca_transformed_data)
        average_distance = -kmeans.score(pca_transformed_data) / number_of_samples
        scores[cluster_count] = average_distance

    return scores


def fit_final_kmeans(pca_transformed_data: NDArray[np.float64], number_of_clusters: int, random_state: int = 42) -> KMeansResult:
    """
    Fit KMeans with the chosen cluster count and return labels + model.

    ASSUMPTION: The number of clusters is chosen by inspecting the elbow plot from compute_kmeans_scores_for_cluster_range and picking the point where the rate of decrease in average distance slows significantly.
    """
    kmeans = KMeans(n_clusters=number_of_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(pca_transformed_data)
    return KMeansResult(cluster_labels=cluster_labels, fitted_kmeans=kmeans)



def predict_clusters(pca_transformed_data: NDArray[np.float64], fitted_kmeans: KMeans) -> NDArray[np.intp]:
    """
    Predict cluster assignments using a fitted KMeans model.
    Used in Step 3.2 to assign customer data to clusters that were learned from the general population.
    """
    return fitted_kmeans.predict(pca_transformed_data)


# ============================================================
# Step 3.3: Compare Customer Data to Demographics Data
# ============================================================

def compute_cluster_proportions(cluster_labels: NDArray[np.intp], number_of_clusters: int) -> pd.Series:
    """
    Compute the proportion of data points in each cluster.
    
    Uses reindex to ensure all cluster indices appear even if no points were assigned to a particular cluster.
    """
    counts = pd.Series(cluster_labels).value_counts().reindex(range(number_of_clusters), fill_value=0)
    return counts / counts.sum()


def compute_cluster_proportion_differences(population_proportions: pd.Series, customer_proportions: pd.Series) -> pd.Series:
    """
    Compute customer_proportion - population_proportion for each cluster.

    Positive values = overrepresented in customers (target audience).
    Negative values = underrepresented (not target audience).
    Sorted by difference descending.
    """
    differences = customer_proportions - population_proportions
    return differences.sort_values(ascending=False)


def interpret_cluster_via_inverse_transform(cluster_centroid: NDArray[np.float64], fitted_pca: PCA, fitted_scaler: StandardScaler, feature_names: List[str]) -> pd.Series:
    """
    Inverse-transform a cluster centroid back to the original feature space.

    This reverses the PCA and scaling transformations so we can interpret cluster centroids in terms of the original demographic features.

    Returns a Series of feature values sorted by absolute value descending, which highlights the most distinguishing features of the cluster.

    NOTE: The returned values are in the original feature scale. 
    Features with naturally large ranges (e.g., year values, car counts) will dominate the sort. 
    For relative importance, compare to the population mean or use the standardized centroid values directly.
    """
    centroid_2d = cluster_centroid.reshape(1, -1)
    pca_inverse = fitted_pca.inverse_transform(centroid_2d)
    original_space = fitted_scaler.inverse_transform(pca_inverse)

    feature_values = pd.Series(original_space.flatten(), index=feature_names)
    return feature_values.reindex(feature_values.abs().sort_values(ascending=False).index)
