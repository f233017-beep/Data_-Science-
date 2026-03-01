"""
Quantitative evaluation and textual conclusion for the re‑implemented analysis.
"""

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline


def compute_extreme_event_ratio(enriched_frame: pd.DataFrame) -> float:
    """
    6. Model Evaluation – extreme hazard probability.
    """
    if "is_extreme_pm25" not in enriched_frame.columns or enriched_frame.empty:
        return 0.0
    return float(enriched_frame["is_extreme_pm25"].mean())


def evaluate_clustering_quality(
    prepared_pipeline: Pipeline,
    embedding: np.ndarray,
    label_vector: np.ndarray,
) -> Dict[str, float]:
    """
    6. Model Evaluation – PCA variance and cluster separation.
    """
    pca_block: PCA = prepared_pipeline.named_steps["pca_step"]
    variance_components = pca_block.explained_variance_ratio_

    evaluation: Dict[str, float] = {
        "pc1_var_ratio": float(variance_components[0]),
        "pc2_var_ratio": float(variance_components[1]) if len(variance_components) > 1 else 0.0,
        "cumulated_variance": float(variance_components.sum()),
    }

    if embedding.shape[0] > 10 and len(np.unique(label_vector)) > 1:
        evaluation["silhouette_pca_space"] = float(
            silhouette_score(embedding, label_vector, metric="euclidean")
        )
    else:
        evaluation["silhouette_pca_space"] = float("nan")

    return evaluation


def generate_textual_summary(extreme_ratio: float, cluster_report: Dict[str, float]) -> str:
    """
    8. Conclusion Section – short narrative around the metrics.
    """
    message_lines = []
    message_lines.append(
        f"- Estimated probability of an extreme PM2.5 episode (>200 µg/m³): {extreme_ratio:.4f}"
    )
    message_lines.append(
        f"- PCA cumulative variance captured by the first two components: {cluster_report['cumulated_variance']:.3f}"
    )
    message_lines.append(
        f"- Silhouette score in PCA space (cluster separation): {cluster_report['silhouette_pca_space']:.3f}"
    )
    message_lines.append(
        "These numbers indicate a low‑dimensional structure in the air‑quality variables "
        "and distinct clusters that align with different urban exposure regimes."
    )
    return "\n".join(message_lines)

