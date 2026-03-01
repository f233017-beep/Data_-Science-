"""
Complete Analysis Runner - Orchestrates the full data science workflow.
Implements all 8 required sections in logical sequence.
"""

import numpy as np
from dataset_loader import (
    ingest_curated_pollution_data,
    summarize_environmental_context,
    craft_indicator_variables,
)
from model_assembly import (
    assemble_preprocessor,
    construct_analysis_pipeline,
    fit_pipeline_model,
)
from performance_assessment import (
    compute_extreme_event_ratio,
    evaluate_clustering_quality,
    generate_textual_summary,
)
from graphics_output import (
    plot_pca_clusters,
    plot_daily_profiles,
    plot_distribution_and_tail,
)


def main() -> None:
    """
    Execute the complete analysis workflow:
    1. Data Loading
    2. Exploratory Data Analysis
    3. Feature Engineering
    4. Preprocessing Pipeline
    5. Model Building
    6. Model Evaluation
    7. Visualization of Results
    8. Conclusion Section
    """
    print("=" * 70)
    print("URBAN ENVIRONMENTAL INTELLIGENCE - COMPLETE ANALYSIS")
    print("=" * 70)
    
    # 1. Data Loading
    print("\n[Section 1] Loading dataset...")
    air_panel = ingest_curated_pollution_data(sample_fraction=0.05)  # 5% for faster completion (~45k rows)
    
    if air_panel.empty:
        print("ERROR: No data available. Please ensure processed data exists.")
        print("Run: python -c \"from data_fetch import OpenAQFetcher; OpenAQFetcher().generate_mock_data()\"")
        print("Then: python -c \"from bigdata_pipeline import BigDataPipeline; BigDataPipeline().run()\"")
        return
    
    print(f"Loaded {len(air_panel)} records from {air_panel['locationId'].nunique()} stations")

    # 2. Exploratory Data Analysis
    print("\n[Section 2] Performing exploratory data analysis...")
    eda_artifacts = summarize_environmental_context(air_panel)
    print("Basic dataset profile:", eda_artifacts["shape_info"])
    print("\nMissing value ratios per variable:")
    for col_name, miss_ratio in eda_artifacts["missing_ratios"].items():
        print(f"  {col_name}: {miss_ratio:.3%}")

    # 3. Feature Engineering
    print("\n[Section 3] Engineering features...")
    engineered = craft_indicator_variables(air_panel, hazard_cutoff=200.0)
    print(f"Created {len(engineered.columns) - len(air_panel.columns)} new features")

    # 4. Preprocessing Pipeline
    print("\n[Section 4] Assembling preprocessing pipeline...")
    pre_block, design_df = assemble_preprocessor(engineered)
    print(f"Preprocessing pipeline ready for {len(design_df.columns)} features")

    # 5. Model Building
    print("\n[Section 5] Building and fitting models...")
    analysis_pipeline = construct_analysis_pipeline(pre_block, pca_dims=2, cluster_count=3)
    fitted_model, low_dim_coords, labels = fit_pipeline_model(analysis_pipeline, design_df)
    
    # Attach PCA coordinates and clusters back to the analytical frame
    engineered = engineered.copy()
    engineered["PC_axis_1"] = low_dim_coords[:, 0]
    engineered["PC_axis_2"] = low_dim_coords[:, 1]
    engineered["cluster_id"] = labels
    print(f"PCA and clustering completed. Identified {len(np.unique(labels))} clusters")

    # 6. Model Evaluation
    print("\n[Section 6] Evaluating model performance...")
    extreme_share = compute_extreme_event_ratio(engineered)
    metrics_report = evaluate_clustering_quality(fitted_model, low_dim_coords, labels)

    print("\nQuantitative evaluation:")
    for key, val in metrics_report.items():
        if not np.isnan(val):
            print(f"  {key}: {val:.4f}")
    print(f"  extreme_event_ratio: {extreme_share:.4f}")

    # 7. Visualization of Results
    print("\n[Section 7] Generating visualizations...")
    plot_pca_clusters(engineered)
    plot_daily_profiles(engineered)
    plot_distribution_and_tail(engineered)
    print("Visualizations displayed")

    # 8. Conclusion Section
    print("\n[Section 8] Generating conclusion...")
    narrative = generate_textual_summary(extreme_share, metrics_report)
    print("\n--- Analytical Conclusion ---")
    print(narrative)
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()



