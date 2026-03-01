"""Quick run - uses 1% sample, saves output to file."""
import sys
sys.stdout = open('run_log.txt', 'w', encoding='utf-8')
sys.stderr = sys.stdout

from dataset_loader import ingest_curated_pollution_data, summarize_environmental_context, craft_indicator_variables
from model_assembly import assemble_preprocessor, construct_analysis_pipeline, fit_pipeline_model
from performance_assessment import compute_extreme_event_ratio, evaluate_clustering_quality, generate_textual_summary
from graphics_output import plot_pca_clusters, plot_daily_profiles, plot_distribution_and_tail
import numpy as np

print("Starting...")
df = ingest_curated_pollution_data(sample_fraction=0.01)
print(f"Loaded {len(df)} rows")
eda = summarize_environmental_context(df)
print("EDA:", eda["shape_info"])
eng = craft_indicator_variables(df, 200.0)
pre_block, design_df = assemble_preprocessor(eng)
pipe = construct_analysis_pipeline(pre_block, 2, 3)
fitted, coords, labels = fit_pipeline_model(pipe, design_df)
eng["PC_axis_1"] = coords[:, 0]
eng["PC_axis_2"] = coords[:, 1]
eng["cluster_id"] = labels
extreme = compute_extreme_event_ratio(eng)
metrics = evaluate_clustering_quality(fitted, coords, labels)
print("Metrics:", metrics)
print("Extreme ratio:", extreme)
print(generate_textual_summary(extreme, metrics))
plot_pca_clusters(eng)
plot_daily_profiles(eng)
plot_distribution_and_tail(eng)
print("DONE")
