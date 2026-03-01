"""
Graphics Output Module - Generates visualization charts for analysis results.
Uses matplotlib and seaborn for publication-quality figures.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless/automated runs
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

_OUTPUT_DIR = Path(__file__).parent / "output_plots"
_OUTPUT_DIR.mkdir(exist_ok=True)


def plot_pca_clusters(enriched_frame: pd.DataFrame) -> None:
    """
    7. Visualization of Results – PCA scatter coloured by cluster.
    """
    sns.set(style="whitegrid")
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=enriched_frame,
        x="PC_axis_1",
        y="PC_axis_2",
        hue="cluster_id",
        palette="viridis",
        alpha=0.6,
        edgecolor="none",
    )
    plt.title("PCA Projection of Urban Air Quality (Clustered)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster", loc="best", frameon=True)
    plt.tight_layout()
    out_path = _OUTPUT_DIR / "pca_clusters.png"
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_daily_profiles(enriched_frame: pd.DataFrame) -> None:
    """
    7. Visualization of Results – average daily cycles.
    """
    profile = (
        enriched_frame
        .assign(hour=enriched_frame["date"].dt.hour)
        .groupby("hour")[["pm25", "no2"]]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(9, 5))
    sns.lineplot(data=profile, x="hour", y="pm25", label="PM2.5")
    sns.lineplot(data=profile, x="hour", y="no2", label="NO2")
    plt.title("Typical Daily Pollution Cycle")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Concentration (µg/m³)")
    plt.xticks(range(0, 24, 3))
    plt.grid(True, axis="y", alpha=0.2)
    plt.tight_layout()
    out_path = _OUTPUT_DIR / "daily_profiles.png"
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_distribution_and_tail(enriched_frame: pd.DataFrame) -> None:
    """
    7. Visualization of Results – histogram and CCDF for PM2.5.
    """
    # Histogram for peaks
    plt.figure(figsize=(8, 4))
    sns.histplot(enriched_frame["pm25"].dropna(), bins=60, color="#2ecc71")
    plt.title("PM2.5 Distribution – Peak‑Oriented View")
    plt.xlabel("PM2.5 (µg/m³)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    out_path = _OUTPUT_DIR / "pm25_histogram.png"
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"  Saved: {out_path}")

    # CCDF for the long tail
    valid = enriched_frame["pm25"].dropna().values
    sorted_vals = np.sort(valid)
    ccdf_vals = 1.0 - np.arange(len(sorted_vals)) / float(len(sorted_vals))

    plt.figure(figsize=(8, 4))
    plt.semilogy(sorted_vals, ccdf_vals)
    plt.title("PM2.5 Tail – Log‑CCDF View")
    plt.xlabel("PM2.5 value (µg/m³)")
    plt.ylabel("P(X > x)")
    plt.grid(True, which="both", axis="both", alpha=0.3)
    plt.tight_layout()
    out_path = _OUTPUT_DIR / "pm25_ccdf_tail.png"
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f"  Saved: {out_path}")



