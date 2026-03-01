"""
Time Series Analysis Module - Analyzes temporal patterns and periodicity.
Uses vectorized pandas operations instead of loops.
"""

import pandas as pd
import numpy as np
from typing import Dict
from config import TARGET_PARAMETERS


def compute_daily_aggregates(df: pd.DataFrame, metric_col: str = 'pm25') -> pd.DataFrame:
    """
    Computes daily aggregates (mean) for a given metric across all stations.
    Returns a pivoted matrix: stations (rows) x dates (columns).
    """
    if metric_col not in df.columns:
        return pd.DataFrame()
    
    # Group by station and date (daily frequency)
    daily_agg = df.groupby(['locationId', pd.Grouper(key='date', freq='D')])[metric_col].mean().reset_index()
    
    # Pivot to create station x date matrix
    heatmap_matrix = daily_agg.pivot(index='locationId', columns='date', values=metric_col)
    
    return heatmap_matrix


def detect_threshold_violations(df: pd.DataFrame, metric_col: str = 'pm25', threshold: float = 35.0) -> pd.DataFrame:
    """
    Detects time points where the metric exceeds a specified threshold.
    Returns a DataFrame with violation records including magnitude of exceedance.
    """
    if metric_col not in df.columns:
        return pd.DataFrame()
    
    violations = df[df[metric_col] > threshold].copy()
    violations['exceedance_magnitude'] = violations[metric_col] - threshold
    
    return violations


def extract_hourly_patterns(df: pd.DataFrame, metric_cols: list = None) -> pd.DataFrame:
    """
    Extracts average hourly patterns (0-23 hours) for specified metrics.
    Uses vectorized groupby operations.
    """
    if metric_cols is None:
        metric_cols = ['pm25', 'no2']
    
    available_cols = [col for col in metric_cols if col in df.columns]
    if not available_cols:
        return pd.DataFrame()
    
    # Extract hour from datetime
    df_with_hour = df.copy()
    df_with_hour['hour'] = df_with_hour['date'].dt.hour
    
    # Group by hour and compute mean
    hourly_pattern = df_with_hour.groupby('hour')[available_cols].mean()
    
    return hourly_pattern


def extract_monthly_patterns(df: pd.DataFrame, metric_cols: list = None) -> pd.DataFrame:
    """
    Extracts average monthly patterns (1-12 months) for specified metrics.
    """
    if metric_cols is None:
        metric_cols = ['pm25', 'no2']
    
    available_cols = [col for col in metric_cols if col in df.columns]
    if not available_cols:
        return pd.DataFrame()
    
    # Extract month from datetime
    df_with_month = df.copy()
    df_with_month['month'] = df_with_month['date'].dt.month
    
    # Group by month and compute mean
    monthly_pattern = df_with_month.groupby('month')[available_cols].mean()
    
    return monthly_pattern


def compute_temporal_statistics(df: pd.DataFrame, metric_col: str = 'pm25') -> Dict:
    """
    Computes temporal statistics including trends and variability over time.
    """
    if metric_col not in df.columns:
        return {}
    
    stats = {
        'mean': df[metric_col].mean(),
        'std': df[metric_col].std(),
        'min': df[metric_col].min(),
        'max': df[metric_col].max(),
        'median': df[metric_col].median(),
        'q25': df[metric_col].quantile(0.25),
        'q75': df[metric_col].quantile(0.75),
        'q99': df[metric_col].quantile(0.99)
    }
    
    return stats

