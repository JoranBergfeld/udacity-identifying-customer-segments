"""
Step 2: Feature Transformation

Handles all feature transformation operations:
  - Step 2.1: Apply feature scaling (imputation + StandardScaler)
  - Step 2.2: Perform dimensionality reduction (PCA)
  - Step 2.3: Interpret principal components

Assumptions documented inline where decisions were made.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from scripts.common import ImputationResult, PcaResult, ScalingResult


# ============================================================
# Step 2.1: Apply Feature Scaling
# ============================================================

def impute_missing_values(dataframe: pd.DataFrame, strategy: str = "median") -> ImputationResult:
    """
    Fit a SimpleImputer and return the imputed dataframe plus the fitted imputer for reuse on customer data.

    ASSUMPTION: Median imputation is used rather than mean. 
    Most features are ordinal, meaning they represent ordered categories (e.g., 1=very high, 5=very low). 
    Mean imputation would produce fractional values like 2.7 which have no meaning on these ordinal scales. 
    Median preserves valid category values.
    """
    imputer = SimpleImputer(strategy=strategy)
    imputed_array = imputer.fit_transform(dataframe)
    imputed_dataframe = pd.DataFrame(imputed_array, columns=dataframe.columns, index=dataframe.index)
    return ImputationResult(dataframe=imputed_dataframe, fitted_imputer=imputer)

def apply_fitted_imputer(dataframe: pd.DataFrame, fitted_imputer: SimpleImputer) -> pd.DataFrame:
    """Apply a previously fitted imputer to new data."""
    imputed_array = fitted_imputer.transform(dataframe)
    return pd.DataFrame(imputed_array, columns=dataframe.columns, index=dataframe.index)


def scale_features(dataframe: pd.DataFrame) -> ScalingResult:
    """
    Fit a StandardScaler (mean=0, std=1) and return the scaled array plus the fitted scaler.

    StandardScaler is used because PCA is sensitive to feature scale.
    Without scaling, features with larger numeric ranges would dominate the principal components regardless of their actual importance.
    """
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(dataframe)
    return ScalingResult(scaled_data=scaled_array, fitted_scaler=scaler)



def apply_fitted_scaler(dataframe: pd.DataFrame, fitted_scaler: StandardScaler) -> NDArray[np.float64]:
    """Apply a previously fitted scaler to new data."""
    return fitted_scaler.transform(dataframe)


# ============================================================
# Step 2.2: Perform Dimensionality Reduction
# ============================================================

def fit_full_pca(scaled_data: NDArray[np.float64]) -> PCA:
    """
    Fit PCA retaining all components for variability analysis.

    This is used to inspect the cumulative explained variance and decide how many components to retain before re-fitting with a reduced count.
    """
    pca = PCA()
    pca.fit(scaled_data)
    return pca


def get_cumulative_explained_variance(fitted_pca: PCA) -> NDArray[np.float64]:
    """Return the cumulative sum of explained variance ratios."""
    return np.cumsum(fitted_pca.explained_variance_ratio_)

def fit_reduced_pca(scaled_data: NDArray[np.float64], number_of_components: int) -> PcaResult:
    """
    Fit PCA with the specified number of components and transform the data.

    ASSUMPTION: The number of components is chosen by inspecting the cumulative explained variance from the full PCA fit.
    This balances dimensionality reduction with information retention.
    """
    pca = PCA(n_components=number_of_components)
    transformed_data = pca.fit_transform(scaled_data)
    return PcaResult(transformed_data=transformed_data, fitted_pca=pca)

def apply_fitted_pca(scaled_data: NDArray[np.float64], fitted_pca: PCA) -> NDArray[np.float64]:
    """Apply a previously fitted PCA to new data."""
    return fitted_pca.transform(scaled_data)


# ============================================================
# Step 2.3: Interpret Principal Components
# ============================================================

def get_principal_component_weights(fitted_pca: PCA, feature_names: List[str], component_index: int) -> pd.Series:
    """
    Return feature weights for the specified principal component, sorted by absolute weight descending.

    The weights indicate how strongly each original feature contributes to the principal component. 
    Features with large positive weights move together, and features with large negative weights move in the opposite direction.
    """
    weights = pd.Series(fitted_pca.components_[component_index], index=feature_names)
    return weights.reindex(weights.abs().sort_values(ascending=False).index)
