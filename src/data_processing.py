import os
import pandas as pd
import numpy as np

def load_data(file_path=None):
    """
    Loads the Superstore Sales Dataset.
    """
    if file_path is None:
        # Default path relative to workspace
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        file_path = os.path.join(base_dir, "data", "sample_superstore.csv")
    
    try:
        # Try reading with windows-1252 encoding
        df = pd.read_csv(file_path, encoding='windows-1252')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='utf-8')
    
    return df

def clean_data(df, remove_outliers=False, outlier_cols=['sales', 'profit'], threshold=3.0):
    """
    Cleans the dataset:
    - Fills missing values in 'returned' with 'No'
    - Removes duplicate rows
    - Converts date columns to datetime
    - Detects and optionally removes/clips outliers
    """
    df_clean = df.copy()
    
    # 1. Handle missing values in 'returned'
    if 'returned' in df_clean.columns:
        df_clean['returned'] = df_clean['returned'].fillna('No')
    
    # 2. Convert date columns
    for date_col in ['order_date', 'ship_date']:
        if date_col in df_clean.columns:
            df_clean[date_col] = pd.to_datetime(df_clean[date_col])
            
    # 3. Remove duplicate records
    df_clean = df_clean.drop_duplicates()
    
    # 4. Outlier Handling
    if remove_outliers:
        for col in outlier_cols:
            if col in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[col]):
                # Use Z-score or IQR. Let's use IQR for robustness
                q1 = df_clean[col].quantile(0.25)
                q3 = df_clean[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - threshold * iqr
                upper_bound = q3 + threshold * iqr
                # Keep records within bounds
                df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
                
    return df_clean

def engineer_features(df):
    """
    Creates meaningful business features:
    - Date parts (Year, Month, Day of week, Quarter)
    - Holiday Season indicator (November and December)
    - Lead Time (days between Order Date and Ship Date)
    - Profit Margin
    """
    df_feat = df.copy()
    
    if 'order_date' in df_feat.columns:
        # Date parts
        df_feat['year'] = df_feat['order_date'].dt.year
        df_feat['month'] = df_feat['order_date'].dt.month
        df_feat['day'] = df_feat['order_date'].dt.day
        df_feat['day_of_week'] = df_feat['order_date'].dt.dayofweek # Monday=0, Sunday=6
        df_feat['quarter'] = df_feat['order_date'].dt.quarter
        
        # Holiday Season (November & December are peak retail months in US)
        df_feat['is_holiday_season'] = df_feat['month'].apply(lambda x: 1 if x in [11, 12] else 0)
        
    if 'order_date' in df_feat.columns and 'ship_date' in df_feat.columns:
        # Lead Time in days
        df_feat['lead_time'] = (df_feat['ship_date'] - df_feat['order_date']).dt.days
        
    if 'sales' in df_feat.columns and 'profit' in df_feat.columns:
        # Profit Margin (avoid division by zero)
        df_feat['profit_margin'] = df_feat.apply(
            lambda row: row['profit'] / row['sales'] if row['sales'] != 0 else 0, axis=1
        )
        
    return df_feat

def build_time_series_features(df, target_col='sales', freq='MS', lags=[1, 2, 3, 12]):
    """
    Aggregates data by frequency (e.g. 'MS' for Month Start, 'W' for Weekly)
    and constructs lag and rolling window features for time-series forecasting.
    Returns:
        aggregated dataframe, and a dataframe of engineered features + target.
    """
    # 1. Resample and aggregate
    df_ts = df.set_index('order_date').resample(freq)[[target_col]].sum().reset_index()
    
    # 2. Add time features
    df_ts['year'] = df_ts['order_date'].dt.year
    df_ts['month'] = df_ts['order_date'].dt.month
    df_ts['quarter'] = df_ts['order_date'].dt.quarter
    
    # 3. Create Lag Features
    for lag in lags:
        df_ts[f'lag_{lag}'] = df_ts[target_col].shift(lag)
        
    # 4. Create Rolling Features (e.g., 3-period and 6-period rolling mean of lags to prevent leakage)
    # Note: we roll the 1-period lag to avoid data leakage
    df_ts['rolling_mean_3'] = df_ts[target_col].shift(1).rolling(window=3).mean()
    df_ts['rolling_mean_6'] = df_ts[target_col].shift(1).rolling(window=6).mean()
    df_ts['rolling_std_3'] = df_ts[target_col].shift(1).rolling(window=3).std()
    
    # 5. Drop NaN rows resulting from lags/rolling
    df_ml = df_ts.dropna().copy()
    
    return df_ts, df_ml
