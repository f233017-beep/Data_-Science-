"""
Model Assembly Module - Constructs preprocessing and modeling pipelines.
Uses sklearn Pipeline and ColumnTransformer for modular design.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from config import TARGET_PARAMETERS


def assemble_preprocessor(frame: pd.DataFrame) -> Tuple[ColumnTransformer, pd.DataFrame]:
    """
    4. Preprocessing Pipeline
    Build a ColumnTransformer to impute, scale and encode features.
    """
    numeric_fields = TARGET_PARAMETERS + ["station_load"]
    numeric_fields = [c for c in numeric_fields if c in frame.columns]

    categorical_fields = [c for c in ["zone"] if c in frame.columns]  # zone only; city has too many levels

    transformer = ColumnTransformer(
        transformers=[
            (
                "num_block",
                Pipeline(
                    steps=[
                        ("gap_filler", SimpleImputer(strategy="median")),
                        ("robust_scaler", RobustScaler()),
                    ]
                ),
                numeric_fields,
            ),
            (
                "cat_block",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_fields,
            ),
        ],
        remainder="drop",
    )

    feature_table = frame[numeric_fields + categorical_fields].copy()
    return transformer, feature_table


def construct_analysis_pipeline(
    column_transformer: ColumnTransformer,
    pca_dims: int = 2,
    cluster_count: int = 3,
    seed: int = 42,
) -> Pipeline:
    """
    5. Model Building (definition)
    Bundle preprocessing, PCA and clustering into a single sklearn Pipeline.
    """
    sequence = Pipeline(
        steps=[
            ("pre_block", column_transformer),
            ("pca_step", PCA(n_components=pca_dims, random_state=seed)),
            (
                "cluster_step",
                MiniBatchKMeans(
                    n_clusters=cluster_count,
                    random_state=seed,
                    batch_size=2048,
                ),
            ),
        ]
    )
    return sequence


def fit_pipeline_model(workflow: Pipeline, design_matrix: pd.DataFrame) -> Tuple[Pipeline, np.ndarray, np.ndarray]:
    """
    5. Model Building (fitting)
    Fit the complete pipeline and also expose PCA coordinates and cluster labels.
    """
    workflow.fit(design_matrix)

    pca_step: PCA = workflow.named_steps["pca_step"]
    transformed_array = pca_step.transform(
        workflow.named_steps["pre_block"].transform(design_matrix)
    )

    cluster_labels = workflow.named_steps["cluster_step"].labels_
    return workflow, transformed_array, cluster_labels



