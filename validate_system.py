import sys
import os
import pandas as pd
import numpy as np

# Add parent directory to path to import src modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import load_data, clean_data, engineer_features, build_time_series_features
from src.models import train_and_evaluate, forecast_future

def run_tests():
    print("==================================================")
    print("RUNNING SYSTEM VALIDATION FOR SALES FORECASTING SYSTEM")
    print("==================================================")
    
    # Test 1: Load Data
    print("Test 1: Loading dataset...")
    try:
        df = load_data()
        print(f"  [PASS] Data loaded successfully. Shape: {df.shape}")
    except Exception as e:
        print(f"  [FAIL] Failed to load data: {e}")
        return False
        
    # Test 2: Clean Data
    print("Test 2: Cleaning dataset...")
    try:
        df_clean = clean_data(df)
        print(f"  [PASS] Data cleaned. Shape: {df_clean.shape}")
        # Verify returned is cleaned
        if df_clean['returned'].isnull().sum() > 0:
            print("  [FAIL] Missing values still exist in 'returned'")
            return False
        else:
            print("  [PASS] 'returned' column missing values resolved.")
    except Exception as e:
        print(f"  [FAIL] Failed to clean data: {e}")
        return False
        
    # Test 3: Feature Engineering
    print("Test 3: Feature Engineering...")
    try:
        df_feat = engineer_features(df_clean)
        required_cols = ['year', 'month', 'day', 'day_of_week', 'quarter', 'is_holiday_season', 'lead_time', 'profit_margin']
        missing_cols = [col for col in required_cols if col not in df_feat.columns]
        if missing_cols:
            print(f"  [FAIL] Missing engineered columns: {missing_cols}")
            return False
        else:
            print(f"  [PASS] Engineered columns created successfully: {required_cols}")
    except Exception as e:
        print(f"  [FAIL] Failed to engineer features: {e}")
        return False
        
    # Test 4: Time Series Aggregation & Lags
    print("Test 4: Time-Series Feature Construction...")
    try:
        df_ts, df_ml = build_time_series_features(df_feat, target_col='sales', freq='MS')
        print(f"  [PASS] Aggregated monthly steps: {len(df_ts)}")
        print(f"  [PASS] Clean training rows (after dropping lags): {len(df_ml)}")
        
        required_ml_cols = ['year', 'month', 'quarter', 'lag_1', 'lag_2', 'lag_3', 'lag_12', 'rolling_mean_3', 'rolling_mean_6', 'rolling_std_3']
        missing_ml_cols = [col for col in required_ml_cols if col not in df_ml.columns]
        if missing_ml_cols:
            print(f"  [FAIL] Missing ML feature columns: {missing_ml_cols}")
            return False
        else:
            print("  [PASS] All lag and rolling window features generated correctly.")
    except Exception as e:
        print(f"  [FAIL] Failed to construct time-series features: {e}")
        return False
        
    # Test 5: ML Training and Evaluation
    print("Test 5: Training and Evaluating Models...")
    try:
        # 1. Linear Regression
        model_lr, metrics_lr, results_lr, feature_cols = train_and_evaluate(
            df_ml, target_col='sales', test_size=6, model_type='linear_regression'
        )
        print("  [PASS] Linear Regression trained successfully.")
        print(f"         LR Test R2: {metrics_lr['test']['r2']:.4f}, MAE: ${metrics_lr['test']['mae']:,.2f}")
        
        # 2. Random Forest
        model_rf, metrics_rf, results_rf, _ = train_and_evaluate(
            df_ml, target_col='sales', test_size=6, model_type='random_forest'
        )
        print("  [PASS] Random Forest Regressor trained successfully.")
        print(f"         RF Test R2: {metrics_rf['test']['r2']:.4f}, MAE: ${metrics_rf['test']['mae']:,.2f}")
    except Exception as e:
        print(f"  [FAIL] Failed to train models: {e}")
        return False
        
    # Test 6: Recursive Forecasting
    print("Test 6: Recursive Forecasting...")
    try:
        horizon = 6
        forecast_df = forecast_future(
            model_rf, df_ts, feature_cols, target_col='sales', freq='MS', horizon=horizon
        )
        if len(forecast_df) != horizon:
            print(f"  [FAIL] Expected forecast size of {horizon}, got {len(forecast_df)}")
            return False
        
        # Check column names
        if 'order_date' not in forecast_df.columns or 'forecast' not in forecast_df.columns:
            print("  [FAIL] Forecast dataframe does not have 'order_date' or 'forecast' columns")
            return False
            
        print(f"  [PASS] Generated forecast for the next {horizon} months successfully:")
        for idx, row in forecast_df.iterrows():
            print(f"         {row['order_date'].strftime('%Y-%m-%d')}: ${row['forecast']:,.2f}")
            
    except Exception as e:
        print(f"  [FAIL] Failed recursive forecasting: {e}")
        return False
        
    print("==================================================")
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("==================================================")
    return True

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
