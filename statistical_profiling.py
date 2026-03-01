"""
Statistical Profiling Module - Provides comprehensive data summaries and outlier detection.
Uses vectorized numpy/pandas operations for efficiency.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from config import TARGET_PARAMETERS


def compute_basic_statistics(df: pd.DataFrame) -> Dict:
    """
    Computes basic descriptive statistics for all numeric columns.
    Returns a dictionary with mean, std, min, max, and quartiles.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        return {}
    
    stats = df[numeric_cols].describe().to_dict()
    
    # Add additional statistics
    for col in numeric_cols:
        stats[col]['median'] = df[col].median()
        stats[col]['skewness'] = df[col].skew()
        stats[col]['kurtosis'] = df[col].kurtosis()
    
    return stats


def analyze_missing_data_patterns(df: pd.DataFrame) -> Dict[str, float]:
    """
    Analyzes missing data patterns across all columns.
    Returns a dictionary mapping column names to missing percentage.
    """
    total_rows = len(df)
    if total_rows == 0:
        return {}
    
    missing_counts = df.isnull().sum()
    missing_percentages = (missing_counts / total_rows * 100).to_dict()
    
    return missing_percentages


def identify_outliers_iqr(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Identifies outliers using the Interquartile Range (IQR) method.
    Returns a DataFrame containing outlier rows.
    """
    if column not in df.columns:
        return pd.DataFrame()
    
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    
    return outliers


def generate_data_profile(df: pd.DataFrame) -> Dict:
    """
    Generates a comprehensive data profile including shape, dtypes, and summaries.
    """
    profile = {
        'shape': df.shape,
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'dtypes': df.dtypes.to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
        'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
        'missing_data': analyze_missing_data_patterns(df),
        'basic_stats': compute_basic_statistics(df)
    }
    
    return profile



