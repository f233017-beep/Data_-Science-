"""
Data Transformation Pipeline Module - Uses sklearn Pipeline and ColumnTransformer.
Implements different preprocessing strategy: median imputation + RobustScaler + OneHotEncoder.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from config import TARGET_PARAMETERS


def build_preprocessing_pipeline(numeric_features: List[str], categorical_features: List[str] = None) -> ColumnTransformer:
    """
    Constructs a sklearn ColumnTransformer for preprocessing numeric and categorical features.
    
    Numeric pipeline: Median imputation -> RobustScaler (more robust to outliers than StandardScaler)
    Categorical pipeline: OneHotEncoder (if categorical features exist)
    """
    numeric_transformer = ColumnTransformer(
        transformers=[
            ('num', RobustScaler(), numeric_features)
        ],
        remainder='passthrough'
    )
    
    # Pre-imputation step for numeric features
    numeric_imputer = SimpleImputer(strategy='median')
    
    # Build full pipeline
    transformers = [
        ('numeric', numeric_transformer, numeric_features)
    ]
    
    if categorical_features:
        categorical_transformer = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
            ],
            remainder='passthrough'
        )
        transformers.append(('categorical', categorical_transformer, categorical_features))
    
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder='drop'
    )
    
    return preprocessor, numeric_imputer


def apply_imputation(df: pd.DataFrame, numeric_cols: List[str], strategy: str = 'median') -> pd.DataFrame:
    """
    Applies imputation to numeric columns before scaling.
    Uses median strategy which is more robust to outliers than mean.
    """
    df_imputed = df.copy()
    
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy=strategy)
    
    df_imputed[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    return df_imputed


def prepare_feature_dataframe(df: pd.DataFrame, target_cols: List[str] = None) -> pd.DataFrame:
    """
    Prepares a clean feature DataFrame ready for machine learning pipelines.
    Drops rows with missing values in target columns and ensures proper data types.
    """
    if target_cols is None:
        target_cols = TARGET_PARAMETERS
    
    # Filter to only columns that exist in the dataframe
    available_cols = [col for col in target_cols if col in df.columns]
    
    if not available_cols:
        return pd.DataFrame()
    
    # Drop rows with any missing values in target columns
    clean_df = df.dropna(subset=available_cols).copy()
    
    # Ensure numeric types
    for col in available_cols:
        clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce')
    
    # Remove any rows that became NaN after conversion
    clean_df = clean_df.dropna(subset=available_cols)
    
    return clean_df

