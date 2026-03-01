"""
High‑level orchestrator for the re‑implemented Urban Environmental Intelligence analysis.

Logical sections:
1. Data Loading
2. Exploratory Data Analysis
3. Feature Engineering
4. Preprocessing Pipeline
5. Model Building
6. Model Evaluation
7. Visualization of Results
8. Conclusion Section
"""

from data_ingestion import (
    ingest_curated_pollution_data,
    summarize_environmental_context,
    craft_indicator_variables,
)
from ml_workflow import (
    assemble_preprocessor,
    construct_analysis_pipeline,
    fit_pipeline_model,
)
from metrics_computation import (
    compute_extreme_event_ratio,
    evaluate_clustering_quality,
    generate_textual_summary,
)
from chart_generation import (
    plot_pca_clusters,
    plot_daily_profiles,
    plot_distribution_and_tail,
)


def main() -> None:
    # 1. Data Loading
    air_panel = ingest_curated_pollution_data(sample_fraction=1.0)

    # 2. Exploratory Data Analysis
    eda_artifacts = summarize_environmental_context(air_panel)
    print("Basic dataset profile:", eda_artifacts["shape_info"])
    print("\nMissing value ratios per variable:")
    for col_name, miss_ratio in eda_artifacts["missing_ratios"].items():
        print(f"  {col_name}: {miss_ratio:.3%}")

    # 3. Feature Engineering
    engineered = craft_indicator_variables(air_panel, hazard_cutoff=200.0)

    # 4. Preprocessing Pipeline
    pre_block, design_df = assemble_preprocessor(engineered)

    # 5. Model Building
    analysis_pipeline = construct_analysis_pipeline(pre_block, pca_dims=2, cluster_count=3)
    fitted_model, low_dim_coords, labels = fit_pipeline_model(analysis_pipeline, design_df)

    # Attach PCA coordinates and clusters back to the analytical frame
    engineered = engineered.copy()
    engineered["PC_axis_1"] = low_dim_coords[:, 0]
    engineered["PC_axis_2"] = low_dim_coords[:, 1]
    engineered["cluster_id"] = labels

    # 6. Model Evaluation
    extreme_share = compute_extreme_event_ratio(engineered)
    metrics_report = evaluate_clustering_quality(fitted_model, low_dim_coords, labels)

    print("\nQuantitative evaluation:")
    for key, val in metrics_report.items():
        print(f"  {key}: {val:.4f}")
    print(f"  extreme_event_ratio: {extreme_share:.4f}")

    # 7. Visualization of Results
    plot_pca_clusters(engineered)
    plot_daily_profiles(engineered)
    plot_distribution_and_tail(engineered)

    # 8. Conclusion Section
    narrative = generate_textual_summary(extreme_share, metrics_report)
    print("\n--- Analytical Conclusion ---")
    print(narrative)


if __name__ == "__main__":
    main()

