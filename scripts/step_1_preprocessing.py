"""
Step 1: Preprocessing

Handles all data cleaning operations:
  - Step 1.1: Assess missing data (columns and rows)
  - Step 1.2: Select and re-encode features (categorical, mixed)
  - Step 1.3: Reusable clean_data() function

Assumptions documented inline where decisions were made.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from scripts.common import (
    EAST_WEST_COLUMN,
    EAST_WEST_ENCODING,
    JUGENDJAHRE_DECADE_MAP,
    JUGENDJAHRE_MOVEMENT_MAP,
    CategoricalClassification,
    CleaningResult,
    RowSplitResult,
)


# ============================================================
# Step 1.1.1: Convert Missing Value Codes to NaNs
# ============================================================

def _parse_single_missing_value_string(raw_string: str) -> List:
    """
    Parse a single missing_or_unknown string like '[-1,0]' or '[-1,X]' into a Python list with correct types.
    Values that look like integers are converted to int.
    Everything else is kept as a string.
    """
    raw_string = raw_string.strip()
    if raw_string == "[]":
        return []

    inner = raw_string.strip("[]")
    raw_values = [value.strip() for value in inner.split(",")]

    parsed_values: List = []
    for value in raw_values:
        if value == "":
            continue
        try:
            parsed_values.append(int(value))
        except ValueError:
            parsed_values.append(value)

    return parsed_values


def parse_missing_value_codes(feature_summary: pd.DataFrame) -> Dict[str, List]:
    """
    Build a dict mapping each feature name to its list of missing value codes.
    The feature summary's 'missing_or_unknown' column contains string representations like '[-1,0]' or '[XX]'. 
    This parses them into actual Python lists.
    """
    missing_value_codes: Dict[str, List] = {}

    for _, row in feature_summary.iterrows():
        attribute_name: str = row["attribute"]
        raw_codes_string: str = str(row["missing_or_unknown"])
        missing_value_codes[attribute_name] = _parse_single_missing_value_string(raw_codes_string)

    return missing_value_codes


def replace_missing_value_codes_with_nan(dataframe: pd.DataFrame, missing_value_codes: Dict[str, List]) -> pd.DataFrame:
    """
    Replace all known missing-value codes with np.nan.
    Only processes columns that exist in both the dataframe and the missing_value_codes dict. 
    Note: Returns a modified copy.
    """
    result = dataframe.copy()

    for column_name, codes in missing_value_codes.items():
        if column_name not in result.columns:
            continue
        if len(codes) == 0:
            continue
        result[column_name] = result[column_name].replace(codes, np.nan)

    return result


# ============================================================
# Step 1.1.2: Assess Missing Data in Each Column
# ============================================================

def compute_column_missing_proportions(dataframe: pd.DataFrame) -> pd.Series:
    """Return missing-value proportions per column, sorted descending."""
    total_rows = len(dataframe)
    missing_counts = dataframe.isnull().sum()
    missing_proportions = missing_counts / total_rows
    return missing_proportions.sort_values(ascending=False)


def identify_columns_to_drop(column_missing_proportions: pd.Series, threshold = 0.20) -> List[str]:
    """
    Return column names whose missing proportion exceeds the threshold.

    ASSUMPTION: The threshold is chosen by inspecting the distribution of missing proportions and picking a natural break point.
    With the default of 0.20, this drops columns with >20% missing data.
    """
    above_threshold = column_missing_proportions[column_missing_proportions > threshold]
    return list(above_threshold.index)


# ============================================================
# Step 1.1.3: Assess Missing Data in Each Row
# ============================================================

def compute_row_missing_counts(dataframe: pd.DataFrame) -> pd.Series:
    """Return missing-value counts per row."""
    return dataframe.isnull().sum(axis=1)


def split_by_row_missing_threshold(dataframe: pd.DataFrame, threshold: float = 0.20) -> RowSplitResult:
    """
    Split dataframe into rows with missing proportion at or below threshold vs above threshold.

    Uses the same convention as identify_columns_to_drop: the threshold is a proportion (0.0-1.0).
    Internally this is converted to a column count based on the dataframe's width.

    ASSUMPTION: The threshold is chosen by inspecting the row missing count distribution and picking a natural break point.
    Rows above the threshold are set aside as qualitatively different data.
    We do not discard them entirely, since they may be useful for the notebook comparison in Step 1.1.3.
    """
    number_of_columns = dataframe.shape[1]
    max_missing_count = int(threshold * number_of_columns)
    row_missing_counts = compute_row_missing_counts(dataframe)
    below_mask = row_missing_counts <= max_missing_count
    return RowSplitResult(below_threshold=dataframe.loc[below_mask].copy(), above_threshold=dataframe.loc[~below_mask].copy())


# ============================================================
# Step 1.2.1: Re-Encode Categorical Features
# ============================================================

def identify_categorical_columns(feature_summary: pd.DataFrame) -> List[str]:
    """Return column names marked as 'categorical' in the feature summary."""
    categorical_mask = feature_summary["type"] == "categorical"
    return list(feature_summary.loc[categorical_mask, "attribute"])


def identify_mixed_columns(feature_summary: pd.DataFrame) -> List[str]:
    """Return column names marked as 'mixed' in the feature summary."""
    mixed_mask = feature_summary["type"] == "mixed"
    return list(feature_summary.loc[mixed_mask, "attribute"])


def classify_categorical_columns(dataframe: pd.DataFrame, categorical_columns: List[str]) -> CategoricalClassification:
    """
    Classify categorical columns into three groups:
    - binary_numeric: two unique non-null values, both numeric (keep as-is)
    - multi_level: three or more unique non-null values (will be dropped)
    - binary_non_numeric: two unique non-null values, at least one non-numeric (needs re-encoding; expected to be only OST_WEST_KZ)

    ASSUMPTION: Multi-level categoricals are dropped rather than one-hot encoded. 
    One-hot encoding would add many sparse columns that perform poorly with PCA. 
    The rubric explicitly offers this as a valid choice.
    """
    binary_numeric: List[str] = []
    multi_level: List[str] = []
    binary_non_numeric: List[str] = []

    for column_name in categorical_columns:
        if column_name not in dataframe.columns:
            continue

        unique_values = dataframe[column_name].dropna().unique()
        number_of_unique_values = len(unique_values)

        if number_of_unique_values <= 2:
            all_numeric = all(isinstance(value, (int, float, np.integer, np.floating))
                for value in unique_values
            )
            if all_numeric:
                binary_numeric.append(column_name)
            else:
                binary_non_numeric.append(column_name)
        else:
            multi_level.append(column_name)

    return CategoricalClassification(binary_numeric=binary_numeric, multi_level=multi_level, binary_non_numeric=binary_non_numeric)


# ============================================================
# Step 1.2.2: Engineer Mixed-Type Features
# ============================================================

def engineer_praegende_jugendjahre(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Create two new columns from PRAEGENDE_JUGENDJAHRE:

    - JUGENDJAHRE_DECADE: ordinal 1-6 mapping decades 40s through 90s
    - JUGENDJAHRE_MOVEMENT: binary 1=mainstream, 0=avantgarde

    Drops the original column. Returns a modified copy.
    """
    result = dataframe.copy()
    source_column = result["PRAEGENDE_JUGENDJAHRE"]

    result["JUGENDJAHRE_DECADE"] = source_column.map(JUGENDJAHRE_DECADE_MAP)
    result["JUGENDJAHRE_MOVEMENT"] = source_column.map(JUGENDJAHRE_MOVEMENT_MAP)
    result = result.drop(columns=["PRAEGENDE_JUGENDJAHRE"])

    return result


def engineer_cameo_international(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Create two new columns from CAMEO_INTL_2015:

    - CAMEO_INTL_WEALTH: tens digit (1-5, ordinal)
    - CAMEO_INTL_LIFE_STAGE: ones digit (1-5, ordinal)

    The column contains two-digit string codes like '51'. 
    We extract each digit positionally. 
    Non-numeric values stay NaN.

    Drops the original column. Returns a modified copy.
    """
    result = dataframe.copy()
    source_column = result["CAMEO_INTL_2015"].astype(str)

    result["CAMEO_INTL_WEALTH"] = pd.to_numeric(source_column.str[0], errors="coerce")
    result["CAMEO_INTL_LIFE_STAGE"] = pd.to_numeric(source_column.str[1], errors="coerce")
    result = result.drop(columns=["CAMEO_INTL_2015"])

    return result


# ============================================================
# Step 1.3: Create a Cleaning Function
# ============================================================

def clean_data(
        dataframe: pd.DataFrame, 
        feature_summary: pd.DataFrame, 
        columns_to_drop_for_missing_data: List[str], 
        multi_level_categorical_columns: List[str], 
        mixed_columns_to_drop: List[str], 
        row_missing_threshold: float) -> CleaningResult:
    """
    Full cleaning pipeline, applied identically to population and customer data.

    Parameters are determined during exploratory analysis on the population data and then passed in explicitly so the same decisions apply to the customer data.
    This avoids data leakage and ensures consistent treatment.

    Steps:
        1. Replace missing value codes with NaN
        2. Drop columns with excessive missing data
        3. Re-encode OST_WEST_KZ (binary non-numeric -> numeric)
        4. Engineer PRAEGENDE_JUGENDJAHRE -> decade + movement
        5. Engineer CAMEO_INTL_2015 -> wealth + life_stage
        6. Drop multi-level categorical columns
        7. Drop remaining mixed-type columns
        8. Split rows by missing threshold

    PRAEGENDE_JUGENDJAHRE and CAMEO_INTL_2015 are engineered into new features. 
    The remaining five mixed-type columns are dropped rather than engineered. 

    Returns a CleaningResult with the cleaned dataframe and the high-missing rows set aside.
    """
    missing_value_codes = parse_missing_value_codes(feature_summary)

    # Step 1: Replace missing value codes with NaN
    result = replace_missing_value_codes_with_nan(dataframe, missing_value_codes)

    # Step 2: Drop high-missing columns
    result = result.drop(columns=[column for column in columns_to_drop_for_missing_data if column in result.columns])

    # Step 3: Re-encode OST_WEST_KZ
    if EAST_WEST_COLUMN in result.columns:
        result[EAST_WEST_COLUMN] = result[EAST_WEST_COLUMN].map(EAST_WEST_ENCODING)

    # Step 4: Engineer PRAEGENDE_JUGENDJAHRE
    if "PRAEGENDE_JUGENDJAHRE" in result.columns:
        result = engineer_praegende_jugendjahre(result)

    # Step 5: Engineer CAMEO_INTL_2015
    if "CAMEO_INTL_2015" in result.columns:
        result = engineer_cameo_international(result)

    # Step 6: Drop multi-level categorical columns
    result = result.drop(columns=[column for column in multi_level_categorical_columns if column in result.columns])

    # Step 7: Drop remaining mixed-type columns
    result = result.drop(columns=[column for column in mixed_columns_to_drop if column in result.columns])

    # Step 8: Split rows by missing threshold
    split_result = split_by_row_missing_threshold(result, row_missing_threshold)

    return CleaningResult(cleaned_dataframe=split_result.below_threshold, high_missing_rows=split_result.above_threshold)
