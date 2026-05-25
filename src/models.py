import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_and_evaluate(df_ml, target_col='sales', test_size=6, model_type='linear_regression', rf_estimators=100):
    """
    Splits the data sequentially (time-series split), trains the chosen model,
    and returns metrics, predictions, and the trained model.
    """
    # 1. Feature selection (exclude date and target)
    feature_cols = [col for col in df_ml.columns if col not in ['order_date', target_col]]
    
    # 2. Sequential Train/Test Split (to preserve time ordering)
    train_df = df_ml.iloc[:-test_size]
    test_df = df_ml.iloc[-test_size:]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # 3. Model Initialization
    if model_type == 'random_forest':
        model = RandomForestRegressor(n_estimators=rf_estimators, random_state=42)
    else:
        model = LinearRegression()
        
    # 4. Training
    model.fit(X_train, y_train)
    
    # 5. Evaluation
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train': {
            'mae': mean_absolute_error(y_train, y_pred_train),
            'rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'r2': r2_score(y_train, y_pred_train)
        },
        'test': {
            'mae': mean_absolute_error(y_test, y_pred_test),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'r2': r2_score(y_test, y_pred_test)
        }
    }
    
    # Combine actual and predictions for easy plotting
    results_df = test_df[['order_date', target_col]].copy()
    results_df['predicted'] = y_pred_test
    
    return model, metrics, results_df, feature_cols

def forecast_future(model, df_ts, feature_cols, target_col='sales', freq='MS', horizon=6, lags=[1, 2, 3, 12]):
    """
    Performs recursive multi-step forecasting for the next `horizon` periods.
    """
    # Get the last row of the time series as the baseline
    last_date = df_ts['order_date'].max()
    
    # We will maintain a list of past sales values to construct lags dynamically.
    # We need at least max(lags) + rolling_window_max values. Let's keep the whole historical series.
    history_sales = list(df_ts[target_col].values)
    history_dates = list(df_ts['order_date'].values)
    
    forecast_results = []
    
    current_date = last_date
    for i in range(1, horizon + 1):
        # Calculate next date
        if freq == 'MS':
            # Add one month
            next_date = current_date + pd.DateOffset(months=1)
        elif freq == 'W':
            next_date = current_date + pd.DateOffset(weeks=1)
        else:
            next_date = current_date + pd.DateOffset(days=1)
            
        current_date = next_date
        
        # Build features for this new step
        features = {}
        features['year'] = next_date.year
        features['month'] = next_date.month
        features['quarter'] = (next_date.month - 1) // 3 + 1
        
        # Lag features (relative to the end of history_sales)
        for lag in lags:
            features[f'lag_{lag}'] = history_sales[-lag]
            
        # Rolling features
        # rolling_mean_3 uses history_sales[-1], history_sales[-2], history_sales[-3]
        features['rolling_mean_3'] = np.mean(history_sales[-3:])
        features['rolling_mean_6'] = np.mean(history_sales[-6:])
        features['rolling_std_3'] = np.std(history_sales[-3:], ddof=1) if len(history_sales) >= 3 else 0
        
        # Convert features to a DataFrame row matching feature_cols order
        feat_df = pd.DataFrame([features])[feature_cols]
        
        # Predict
        predicted_val = model.predict(feat_df)[0]
        # Prevent negative sales predictions
        predicted_val = max(0.0, predicted_val)
        
        # Append to history for subsequent steps
        history_sales.append(predicted_val)
        history_dates.append(next_date)
        
        forecast_results.append({
            'order_date': next_date,
            'forecast': predicted_val
        })
        
    return pd.DataFrame(forecast_results)
