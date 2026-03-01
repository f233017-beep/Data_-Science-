"""
Dimensionality Reduction Module - Implements PCA and clustering using sklearn Pipeline.
Uses MiniBatchKMeans instead of standard KMeans for better scalability.
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from typing import Tuple, Dict
from config import TARGET_PARAMETERS


def create_dimensionality_reduction_pipeline(n_components: int = 2, n_clusters: int = 3, random_seed: int = 42) -> Pipeline:
    """
    Creates a complete sklearn Pipeline for dimensionality reduction and clustering.
    
    Pipeline steps:
    1. Imputation (median)
    2. Robust Scaling
    3. PCA
    4. MiniBatchKMeans clustering
    """
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler()),
        ('pca', PCA(n_components=n_components, random_state=random_seed)),
        ('clusterer', MiniBatchKMeans(n_clusters=n_clusters, random_state=random_seed, n_init=10))
    ])
    
    return pipeline


def fit_reduction_pipeline(pipeline: Pipeline, feature_matrix: np.ndarray) -> Tuple[Pipeline, np.ndarray, np.ndarray]:
    """
    Fits the dimensionality reduction pipeline and returns transformed coordinates and cluster labels.
    
    Returns:
        - Fitted pipeline
        - PCA transformed coordinates (n_samples, n_components)
        - Cluster labels (n_samples,)
    """
    if feature_matrix.size == 0 or len(feature_matrix) == 0:
        return pipeline, np.array([]), np.array([])
    
    # Fit the pipeline
    cluster_labels = pipeline.fit_predict(feature_matrix)
    
    # Extract PCA coordinates (before clustering step)
    pca_step = pipeline.named_steps['pca']
    pca_coords = pca_step.transform(
        pipeline.named_steps['scaler'].transform(
            pipeline.named_steps['imputer'].transform(feature_matrix)
        )
    )
    
    return pipeline, pca_coords, cluster_labels


def compute_pca_metrics(pipeline: Pipeline) -> Dict:
    """
    Computes PCA metrics including explained variance ratios and component loadings.
    """
    pca_step = pipeline.named_steps['pca']
    
    metrics = {
        'explained_variance_ratio': pca_step.explained_variance_ratio_.tolist(),
        'total_variance_explained': float(np.sum(pca_step.explained_variance_ratio_)),
        'singular_values': pca_step.singular_values_.tolist(),
        'n_components': pca_step.n_components
    }
    
    return metrics


def extract_component_loadings(pipeline: Pipeline, feature_names: list) -> pd.DataFrame:
    """
    Extracts PCA component loadings as a DataFrame.
    """
    pca_step = pipeline.named_steps['pca']
    
    loadings_df = pd.DataFrame(
        pca_step.components_.T,
        columns=[f'PC{i+1}' for i in range(pca_step.n_components)],
        index=feature_names[:len(pca_step.components_[0])]
    )
    
    return loadings_df


def compute_clustering_metrics(pipeline: Pipeline, feature_matrix: np.ndarray, labels: np.ndarray) -> Dict:
    """
    Computes clustering quality metrics including inertia and silhouette score.
    """
    from sklearn.metrics import silhouette_score
    
    metrics = {
        'n_clusters': len(np.unique(labels)),
        'inertia': pipeline.named_steps['clusterer'].inertia_ if feature_matrix.size > 0 else 0.0
    }
    
    if feature_matrix.size > 0 and len(np.unique(labels)) > 1:
        try:
            # Use PCA coordinates for silhouette (lower dimensional space)
            pca_step = pipeline.named_steps['pca']
            pca_coords = pca_step.transform(
                pipeline.named_steps['scaler'].transform(
                    pipeline.named_steps['imputer'].transform(feature_matrix)
                )
            )
            metrics['silhouette_score'] = float(silhouette_score(pca_coords, labels))
        except:
            metrics['silhouette_score'] = 0.0
    else:
        metrics['silhouette_score'] = 0.0
    
    return metrics

