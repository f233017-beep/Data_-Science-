"""
Dataset Loading Module - Handles data acquisition and initial validation.
Implements functional programming patterns with vectorized operations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from config import PROCESSED_DATA_DIR, TARGET_PARAMETERS


def load_processed_dataset(file_path: Path = None) -> pd.DataFrame:
    """
    Loads the processed parquet dataset. Uses same data path as "new ass" folder
    (Documents/data/processed/cleaned_data.parquet). Falls back to project-local
    data/processed/ if shared path not found.
    """
    candidates = []
    if file_path is not None:
        candidates.append(file_path)
    else:
        # Primary: shared path (same as "new ass")
        candidates.append(PROCESSED_DATA_DIR / "cleaned_data.parquet")
        # Fallback: project-local data
        project_local = Path(__file__).parent / "data" / "processed" / "cleaned_data.parquet"
        if project_local != candidates[0]:
            candidates.append(project_local)
    
    for file_path in candidates:
        try:
            if file_path.exists():
                dataset = pd.read_parquet(file_path)
                return dataset
        except Exception as e:
            continue
    
    # Check for CSV files in project root (assignment dataset)
    project_root = Path(__file__).parent
    csv_files = list(project_root.glob("*.csv"))
    if csv_files:
        print(f"Found CSV file(s), loading: {csv_files[0]}")
        try:
            dataset = pd.read_csv(csv_files[0])
            # Convert date column if exists
            if 'date' in dataset.columns:
                dataset['date'] = pd.to_datetime(dataset['date'])
            return dataset
        except Exception as e:
            print(f"Error loading CSV: {e}")
    
    print(f"Warning: Processed data not found. Checked: {PROCESSED_DATA_DIR / 'cleaned_data.parquet'} and project data folder.")
    return pd.DataFrame()


def validate_dataset_structure(df: pd.DataFrame) -> Tuple[bool, Dict]:
    """
    Validates that the dataset contains required columns and has valid data.
    Returns validation status and summary statistics.
    """
    required_cols = ['locationId', 'date'] + TARGET_PARAMETERS
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    validation_passed = len(missing_cols) == 0 and not df.empty
    
    summary = {
        'row_count': len(df),
        'column_count': len(df.columns),
        'missing_columns': missing_cols,
        'date_range': (df['date'].min(), df['date'].max()) if 'date' in df.columns else None,
        'unique_stations': df['locationId'].nunique() if 'locationId' in df.columns else 0
    }
    
    return validation_passed, summary


def extract_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Extracts the numeric feature matrix for machine learning pipelines.
    Handles missing values by dropping rows with any NaN in target parameters.
    """
    if df.empty:
        return np.array([])
    
    feature_cols = [col for col in TARGET_PARAMETERS if col in df.columns]
    if not feature_cols:
        return np.array([])
    
    # Remove rows with any missing values in feature columns
    complete_data = df[feature_cols].dropna()
    
    if complete_data.empty:
        return np.array([])
    
    return complete_data.values


def ingest_curated_pollution_data(sample_fraction: float = 1.0) -> pd.DataFrame:
    """
    1. Data Loading
    Loads the processed environmental dataset, optionally sampling a fraction.
    """
    raw_frame = load_processed_dataset()
    
    if raw_frame.empty:
        print("ERROR: No data loaded. Ensure processed data exists.")
        return pd.DataFrame()
    
    if sample_fraction < 1.0:
        n_samples = int(len(raw_frame) * sample_fraction)
        raw_frame = raw_frame.sample(n=n_samples, random_state=42).reset_index(drop=True)
    
    return raw_frame


def summarize_environmental_context(df: pd.DataFrame) -> Dict:
    """
    2. Exploratory Data Analysis
    Generates summary statistics and missing data patterns.
    """
    if df.empty:
        return {"shape_info": "Empty dataset", "missing_ratios": {}}
    
    shape_info = f"Rows: {len(df)}, Columns: {len(df.columns)}"
    
    missing_counts = df.isnull().sum()
    total_rows = len(df)
    missing_ratios = {
        col: missing_counts[col] / total_rows 
        for col in df.columns 
        if missing_counts[col] > 0
    }
    
    return {
        "shape_info": shape_info,
        "missing_ratios": missing_ratios,
        "numeric_summary": df.select_dtypes(include=[np.number]).describe().to_dict() if not df.select_dtypes(include=[np.number]).empty else {}
    }


def craft_indicator_variables(df: pd.DataFrame, hazard_cutoff: float = 200.0) -> pd.DataFrame:
    """
    3. Feature Engineering
    Creates derived features including extreme event flags and temporal indicators.
    """
    if df.empty:
        return df
    
    enriched = df.copy()
    
    # Extreme PM2.5 event indicator
    if "pm25" in enriched.columns:
        enriched["is_extreme_pm25"] = (enriched["pm25"] > hazard_cutoff).astype(int)
    
    # Temporal features
    if "date" in enriched.columns:
        enriched["calendar_day"] = enriched["date"].dt.dayofyear
        enriched["hour_of_day"] = enriched["date"].dt.hour
    
    # Station-level aggregation feature
    if "locationId" in enriched.columns and "pm25" in enriched.columns:
        station_means = enriched.groupby("locationId")["pm25"].transform("mean")
        enriched["station_load"] = station_means
    
    return enriched



