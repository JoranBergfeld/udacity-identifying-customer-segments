"""
Common dataclasses and constants shared across all pipeline steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ============================================================
# Result Dataclasses
# ============================================================

@dataclass
class RowSplitResult:
    """Result of splitting a dataframe by row-level missing count."""
    below_threshold: pd.DataFrame
    above_threshold: pd.DataFrame


@dataclass
class CategoricalClassification:
    """Classification of categorical columns into handling groups."""
    binary_numeric: List[str]
    multi_level: List[str]
    binary_non_numeric: List[str]


@dataclass
class CleaningResult:
    """Result of the clean_data pipeline."""
    cleaned_dataframe: pd.DataFrame
    high_missing_rows: pd.DataFrame


@dataclass
class ImputationResult:
    """Result of fitting an imputer on a dataframe."""
    dataframe: pd.DataFrame
    fitted_imputer: SimpleImputer


@dataclass
class ScalingResult:
    """Result of fitting a scaler on a dataframe."""
    scaled_data: NDArray[np.float64]
    fitted_scaler: StandardScaler


@dataclass
class PcaResult:
    """Result of fitting PCA with a chosen number of components."""
    transformed_data: NDArray[np.float64]
    fitted_pca: PCA


@dataclass
class KMeansResult:
    """Result of fitting a final KMeans model."""
    cluster_labels: NDArray[np.intp]
    fitted_kmeans: KMeans


# ============================================================
# Constants
# ============================================================

POPULATION_DATA_FILENAME: str = "Udacity_AZDIAS_Subset.csv"
CUSTOMER_DATA_FILENAME: str = "Udacity_CUSTOMERS_Subset.csv"
FEATURE_SUMMARY_FILENAME: str = "AZDIAS_Feature_Summary.csv"
CSV_DELIMITER: str = ";"

# The single binary non-numeric categorical column
EAST_WEST_COLUMN: str = "OST_WEST_KZ"
EAST_WEST_ENCODING: Dict[str, int] = {"W": 1, "O": 0}

# PRAEGENDE_JUGENDJAHRE mappings
# Maps raw value -> decade ordinal (1=40s, 2=50s, 3=60s, 4=70s, 5=80s, 6=90s)
JUGENDJAHRE_DECADE_MAP: Dict[int, int] = {
    1: 1, 2: 1,
    3: 2, 4: 2,
    5: 3, 6: 3, 7: 3,
    8: 4, 9: 4,
    10: 5, 11: 5, 12: 5, 13: 5,
    14: 6, 15: 6,
}

# Maps raw value -> movement binary (1=mainstream, 0=avantgarde)
JUGENDJAHRE_MOVEMENT_MAP: Dict[int, int] = {
    1: 1, 2: 0,
    3: 1, 4: 0,
    5: 1, 6: 0, 7: 0,
    8: 1, 9: 0,
    10: 1, 11: 0, 12: 1, 13: 0,
    14: 1, 15: 0,
}
