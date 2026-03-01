@echo off
echo ========================================
echo Setting up and running analysis...
echo ========================================
echo.

echo Step 1: Generating mock data...
python -c "from data_fetch import OpenAQFetcher; fetcher = OpenAQFetcher(); fetcher.generate_mock_data(); print('Mock data generated')"
if errorlevel 1 (
    echo ERROR: Failed to generate mock data
    pause
    exit /b 1
)

echo.
echo Step 2: Processing data with pipeline...
python -c "from bigdata_pipeline import BigDataPipeline; pipeline = BigDataPipeline(); pipeline.run(); print('Data processed')"
if errorlevel 1 (
    echo ERROR: Failed to process data
    pause
    exit /b 1
)

echo.
echo Step 3: Running complete analysis...
python run_complete_analysis.py
if errorlevel 1 (
    echo ERROR: Analysis failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo All steps completed successfully!
echo ========================================
pause

