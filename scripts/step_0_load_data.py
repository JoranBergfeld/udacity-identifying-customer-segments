"""
Step 0: Load the Data

Loads the general population demographics, customer demographics, and feature
summary files. All CSV files use semicolon delimiters.
"""

from __future__ import annotations

import pandas as pd

from scripts.common import (
    CSV_DELIMITER,
    CUSTOMER_DATA_FILENAME,
    FEATURE_SUMMARY_FILENAME,
    POPULATION_DATA_FILENAME,
)


def load_population_data(data_directory: str) -> pd.DataFrame:
    """
    Load the general population demographics CSV.
    891,211 persons (rows) x 85 features (columns).
    """
    file_path = f"{data_directory}/{POPULATION_DATA_FILENAME}"
    return pd.read_csv(file_path, delimiter=CSV_DELIMITER)


def load_customer_data(data_directory: str) -> pd.DataFrame:
    """
    Load the customer demographics CSV.
    191,652 persons (rows) x 85 features (columns).
    """
    file_path = f"{data_directory}/{CUSTOMER_DATA_FILENAME}"
    return pd.read_csv(file_path, delimiter=CSV_DELIMITER)


def load_feature_summary(data_directory: str) -> pd.DataFrame:
    """
    Load the feature summary CSV.
    85 features (rows) x 4 columns (attribute, information_level, type, missing_or_unknown).
    """
    file_path = f"{data_directory}/{FEATURE_SUMMARY_FILENAME}"
    return pd.read_csv(file_path, delimiter=CSV_DELIMITER)
