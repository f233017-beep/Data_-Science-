# How to Run the Complete Analysis

## Quick Start (Windows Command Prompt)

### Option 1: Use the Batch Script (Easiest)
```cmd
setup_and_run.bat
```

### Option 2: Manual Step-by-Step Commands

Open **Command Prompt** and navigate to the project folder:

```cmd
cd /d "C:\Users\Admin\OneDrive\Documents\23F-3003_23f-3078_A2"
```

**Step 1: Install dependencies (if not already installed)**
```cmd
python -m pip install -r requirements.txt
```

**Step 2: Generate mock data**
```cmd
python -c "from data_fetch import OpenAQFetcher; fetcher = OpenAQFetcher(); fetcher.generate_mock_data(); print('Mock data generated')"
```

**Step 3: Process the data**
```cmd
python -c "from bigdata_pipeline import BigDataPipeline; pipeline = BigDataPipeline(); pipeline.run(); print('Data processed')"
```

**Step 4: Run the complete analysis**
```cmd
python run_complete_analysis.py
```

## What the Analysis Does

The `run_complete_analysis.py` script executes all 8 required sections:

1. **Data Loading** - Loads processed environmental dataset
2. **Exploratory Data Analysis** - Generates summary statistics
3. **Feature Engineering** - Creates derived features
4. **Preprocessing Pipeline** - Assembles sklearn preprocessing
5. **Model Building** - Fits PCA and clustering models
6. **Model Evaluation** - Computes performance metrics
7. **Visualization of Results** - Generates charts (PCA, daily profiles, distributions)
8. **Conclusion Section** - Prints analytical summary

## Output

- Console output with metrics and statistics
- Three matplotlib/seaborn plots will open automatically:
  - PCA cluster scatter plot
  - Daily pollution cycle line chart
  - PM2.5 distribution histogram and CCDF tail plot

## Troubleshooting

If you get "No data available" error:
1. Make sure Step 2 (data generation) completed successfully
2. Check that `data\processed\cleaned_data.parquet` exists
3. If using assignment dataset CSV, place it in the project root folder

