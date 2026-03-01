"""
Probability Distribution Analysis Module - Analyzes distributions and extreme events.
Uses vectorized numpy operations for efficiency.
"""

import pandas as pd
import numpy as np
from typing import Tuple


def calculate_extreme_event_probability(df: pd.DataFrame, metric_col: str = 'pm25', threshold: float = 200.0) -> float:
    """
    Calculates the probability of extreme hazard events (e.g., PM2.5 > 200 µg/m³).
    Uses vectorized boolean operations for efficiency.
    """
    if metric_col not in df.columns or df.empty:
        return 0.0
    
    # Vectorized comparison
    extreme_mask = df[metric_col] > threshold
    extreme_count = np.sum(extreme_mask)
    total_count = len(df)
    
    probability = extreme_count / total_count if total_count > 0 else 0.0
    
    return float(probability)


def compute_percentile_value(df: pd.DataFrame, metric_col: str = 'pm25', percentile: float = 99.0) -> float:
    """
    Computes a specific percentile value for a given metric.
    """
    if metric_col not in df.columns or df.empty:
        return 0.0
    
    valid_data = df[metric_col].dropna()
    if valid_data.empty:
        return 0.0
    
    percentile_value = np.percentile(valid_data, percentile)
    
    return float(percentile_value)


def prepare_histogram_data(df: pd.DataFrame, metric_col: str = 'pm25') -> pd.Series:
    """
    Prepares data for histogram visualization (peak-revealing plot with linear scale).
    Returns a Series with valid values only.
    """
    if metric_col not in df.columns:
        return pd.Series(dtype=float)
    
    histogram_data = df[metric_col].dropna()
    
    return histogram_data


def prepare_ccdf_data(df: pd.DataFrame, metric_col: str = 'pm25') -> pd.DataFrame:
    """
    Prepares Complementary Cumulative Distribution Function (CCDF) data for tail analysis.
    Uses vectorized numpy operations for efficiency.
    """
    if metric_col not in df.columns:
        return pd.DataFrame()
    
    valid_data = df[metric_col].dropna()
    if valid_data.empty:
        return pd.DataFrame()
    
    # Sort values
    sorted_values = np.sort(valid_data.values)
    
    # Compute CCDF: P(X > x) = 1 - P(X <= x)
    n = len(sorted_values)
    ccdf_values = 1.0 - np.arange(1, n + 1) / n
    
    ccdf_df = pd.DataFrame({
        'value': sorted_values,
        'ccdf': ccdf_values
    })
    
    return ccdf_df


def get_distribution_justification() -> str:
    """
    Returns technical justification for using CCDF plots to reveal distribution tails.
    """
    justification = (
        "The Complementary Cumulative Distribution Function (CCDF) plot provides superior "
        "visualization of distribution tails compared to standard linear-scale histograms. "
        "Linear histograms compress extreme values into narrow bins at the distribution's edge, "
        "making rare but critical events (like PM2.5 > 200 µg/m³) visually indistinguishable. "
        "The CCDF explicitly shows the probability that a value exceeds any given threshold, "
        "ensuring that tail behavior is both numerically precise and visually apparent. "
        "This approach aligns with best practices in environmental risk assessment where "
        "extreme events, though rare, have significant health and policy implications."
    )
    
    return justification

