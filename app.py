import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Import custom modules
from src.data_processing import load_data, clean_data, engineer_features, build_time_series_features
from src.eda import (
    plot_sales_trends, plot_category_performance, plot_regional_analysis, 
    plot_sales_vs_profit, plot_seasonal_patterns, plot_customer_behavior
)
from src.models import train_and_evaluate, forecast_future

# Page Configuration
st.set_page_config(
    page_title="Sales Forecasting & Business Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS for premium design (harmonious fonts, hover animations, glassmorphism card design)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Title banner */
    .title-banner {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .title-banner h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    .title-banner p {
        font-size: 1.1rem;
        font-weight: 300;
        margin-top: 0.5rem;
        opacity: 0.9;
    }
    
    /* Metric Card Container */
    .metric-container {
        display: flex;
        justify-content: space-between;
        gap: 1.5rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        flex: 1;
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #f0f2f6;
        transition: all 0.3s ease;
        border-top: 5px solid #1f77b4;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px rgba(0,0,0,0.1);
    }
    .metric-title {
        font-size: 0.9rem;
        color: #64748b;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1e293b;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #10b981;
        margin-top: 0.5rem;
        font-weight: 600;
    }
    .metric-sub.negative {
        color: #ef4444;
    }
    
    /* Recommendation Cards */
    .rec-card {
        background: #f8fafc;
        border-left: 5px solid #3b82f6;
        padding: 1rem 1.5rem;
        border-radius: 4px 12px 12px 4px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .rec-title {
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.3rem;
        font-size: 1.05rem;
    }
    .rec-desc {
        color: #334155;
        font-size: 0.95rem;
    }
    
    </style>
""", unsafe_allow_html=True)

# ----------------- Load & Cache Data -----------------
@st.cache_data
def get_clean_data():
    df_raw = load_data()
    df_cleaned = clean_data(df_raw)
    df_featured = engineer_features(df_cleaned)
    return df_featured

df = get_clean_data()
print("DF Columns loaded in Streamlit:", df.columns.tolist())

# ----------------- Header Banner -----------------
st.markdown("""
    <div class="title-banner">
        <h1>Sales Forecasting & Business Analytics System</h1>
        <p>Analyze historical store performance, train machine learning models, and forecast future sales</p>
    </div>
""", unsafe_allow_html=True)

# ----------------- Sidebar Controls -----------------
st.sidebar.image("https://img.icons8.com/color/96/data-configuration.png", width=80)
st.sidebar.header("Filter Dashboard")

# Date range selection
min_date = df['order_date'].min().date()
max_date = df['order_date'].max().date()
start_date, end_date = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Region filter
regions = ["All Regions"] + list(df['region'].unique())
selected_region = st.sidebar.selectbox("Select Region", regions)

# Category filter
categories = ["All Categories"] + list(df['category'].unique())
selected_category = st.sidebar.selectbox("Select Category", categories)

# Apply filters
df_filtered = df[(df['order_date'].dt.date >= start_date) & (df['order_date'].dt.date <= end_date)]

if selected_region != "All Regions":
    df_filtered = df_filtered[df_filtered['region'] == selected_region]

if selected_category != "All Categories":
    df_filtered = df_filtered[df_filtered['category'] == selected_category]

# Sidebar - Dataset Download
st.sidebar.markdown("---")
st.sidebar.subheader("Export Cleaned Data")
csv_buffer = io.StringIO()
df_filtered.to_csv(csv_buffer, index=False)
st.sidebar.download_button(
    label="Download Filtered Data (CSV)",
    data=csv_buffer.getvalue(),
    file_name="filtered_superstore_sales.csv",
    mime="text/csv"
)

# ----------------- Key Performance Indicators (KPIs) -----------------
total_sales = df_filtered['sales'].sum()
total_profit = df_filtered['profit'].sum()
profit_margin = (total_profit / total_sales) * 100 if total_sales != 0 else 0
total_orders = df_filtered['order_id'].nunique()
return_count = (df_filtered['returned'] == 'Yes').sum()
return_rate = (return_count / len(df_filtered)) * 100 if len(df_filtered) > 0 else 0

st.markdown(f"""
    <div class="metric-container">
        <div class="metric-card" style="border-top-color: #1e3c72;">
            <div class="metric-title">Total Sales</div>
            <div class="metric-value">${total_sales:,.2f}</div>
            <div class="metric-sub">{total_orders:,} Total Orders</div>
        </div>
        <div class="metric-card" style="border-top-color: #10b981;">
            <div class="metric-title">Total Profit</div>
            <div class="metric-value" style="color: {'#10b981' if total_profit >= 0 else '#ef4444'};">${total_profit:,.2f}</div>
            <div class="metric-sub">Margin: {profit_margin:.1f}%</div>
        </div>
        <div class="metric-card" style="border-top-color: #f59e0b;">
            <div class="metric-title">Customer Count</div>
            <div class="metric-value">{df_filtered['customer_id'].nunique():,}</div>
            <div class="metric-sub" style="color: #64748b;">Active Customers</div>
        </div>
        <div class="metric-card" style="border-top-color: #ef4444;">
            <div class="metric-title">Return Rate</div>
            <div class="metric-value">{return_rate:.2f}%</div>
            <div class="metric-sub negative">{return_count:,} Returned Rows</div>
        </div>
    </div>
""", unsafe_allow_html=True)

# ----------------- Tabs Layout -----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Exploratory Data Analysis", 
    "🤖 Machine Learning Models", 
    "🔮 Sales Forecasting", 
    "💡 Business Insights & Recommendations",
    "📁 Raw Data Preview"
])

# ----------------- Tab 1: Exploratory Data Analysis -----------------
with tab1:
    st.subheader("Visualizing Sales Performance & Customer Behavior")
    
    # 1. Sales & Profit Trends Over Time
    st.markdown("### Sales & Profit Trends")
    trend_freq = st.radio("Trend Aggregation Interval", ["Month", "Year"], horizontal=True, key="trend_freq")
    fig_trends = plot_sales_trends(df_filtered, period=trend_freq)
    st.pyplot(fig_trends)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Category & Sub-category Performance")
        fig_cat = plot_category_performance(df_filtered)
        st.pyplot(fig_cat)
        
    with col2:
        st.markdown("### Regional Analysis")
        fig_reg = plot_regional_analysis(df_filtered)
        st.pyplot(fig_reg)
        
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("### Sales vs. Profit & Feature Correlation")
        fig_vs = plot_sales_vs_profit(df_filtered)
        st.pyplot(fig_vs)
        
    with col4:
        st.markdown("### Seasonal Patterns & Day of Week Effects")
        fig_seas = plot_seasonal_patterns(df_filtered)
        st.pyplot(fig_seas)
        
    st.markdown("### Customer Segment Purchasing Behavior")
    fig_cust = plot_customer_behavior(df_filtered)
    st.pyplot(fig_cust)


# ----------------- Tab 2: Machine Learning Models -----------------
with tab2:
    st.subheader("Model Training & Evaluation Dashboard")
    
    st.markdown("""
        Convert the time series of sales into a supervised learning problem using **Lags** and **Rolling Statistics**
        as features, then train and evaluate machine learning models.
    """)
    
    col_ml1, col_ml2 = st.columns([1, 3])
    
    with col_ml1:
        st.markdown("#### Model Configurations")
        agg_interval = st.selectbox("Forecasting Time Steps", ["Monthly", "Weekly"])
        model_selection = st.selectbox("Select ML Model", ["Linear Regression", "Random Forest Regressor"])
        
        # Test size selection
        default_test_size = 6 if agg_interval == "Monthly" else 26
        test_size = st.slider("Test Set Size (Steps)", min_value=2, max_value=15 if agg_interval == "Monthly" else 52, value=default_test_size)
        
        # RF specific hyperparameter
        rf_estimators = 100
        if model_selection == "Random Forest Regressor":
            rf_estimators = st.slider("Number of Trees (Estimators)", min_value=10, max_value=200, value=100, step=10)
            
        train_trigger = st.button("Train & Compare Models", type="primary")
        
    with col_ml2:
        st.markdown("#### Model Training & Performance Metrics")
        
        # Prepare TS features
        freq_code = 'MS' if agg_interval == "Monthly" else 'W'
        df_ts, df_ml = build_time_series_features(df_filtered, target_col='sales', freq=freq_code)
        
        if len(df_ml) <= test_size + 2:
            st.error(f"Not enough data points ({len(df_ml)}) to train with test size of {test_size}. Please select a larger date range, change aggregation to Weekly, or decrease test size.")
        else:
            model_type_code = 'linear_regression' if model_selection == "Linear Regression" else 'random_forest'
            model, metrics, results_df, feature_cols = train_and_evaluate(
                df_ml, target_col='sales', test_size=test_size, model_type=model_type_code, rf_estimators=rf_estimators
            )
            
            # Show Metrics Side-by-Side
            col_met1, col_met2, col_met3 = st.columns(3)
            with col_met1:
                st.metric("R² Score (Test Set)", f"{metrics['test']['r2']:.3f}")
            with col_met2:
                st.metric("MAE (Mean Absolute Error)", f"${metrics['test']['mae']:,.2f}")
            with col_met3:
                st.metric("RMSE (Root Mean Squared Error)", f"${metrics['test']['rmse']:,.2f}")
                
            # Plot actual vs predicted on test set
            fig_ml, ax_ml = plt.subplots(figsize=(10, 4.5))
            
            # Convert order_date to string for plotting if x-axis gets congested
            results_df['order_date_str'] = results_df['order_date'].dt.strftime('%Y-%m-%d')
            
            sns.lineplot(data=results_df, x='order_date_str', y='sales', marker='o', label='Actual Sales', ax=ax_ml, color='#1f77b4', linewidth=2)
            sns.lineplot(data=results_df, x='order_date_str', y='predicted', marker='x', label='Predicted Sales', ax=ax_ml, color='#ff7f0e', linestyle='--', linewidth=2)
            
            ax_ml.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
            ax_ml.set_title(f"{model_selection} - Actual vs Predicted (Test Set)", weight='bold')
            ax_ml.set_xlabel("Date")
            ax_ml.set_ylabel("Sales")
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig_ml)
            
            # Show Feature Importance for Random Forest, or Coefficients for Linear Regression
            st.markdown("#### Feature Influence Analysis")
            if model_selection == "Linear Regression":
                importance_df = pd.DataFrame({
                    'Feature': feature_cols,
                    'Coefficient': model.coef_
                }).sort_values(by='Coefficient', key=abs, ascending=False)
                
                fig_imp, ax_imp = plt.subplots(figsize=(10, 3.5))
                sns.barplot(data=importance_df, x='Coefficient', y='Feature', palette='coolwarm', ax=ax_imp)
                ax_imp.set_title("Linear Regression Coefficients (Feature Weights)", weight='bold')
                plt.tight_layout()
                st.pyplot(fig_imp)
            else:
                importance_df = pd.DataFrame({
                    'Feature': feature_cols,
                    'Importance': model.feature_importances_
                }).sort_values(by='Importance', ascending=False)
                
                fig_imp, ax_imp = plt.subplots(figsize=(10, 3.5))
                sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis', ax=ax_imp)
                ax_imp.set_title("Random Forest Feature Importance", weight='bold')
                plt.tight_layout()
                st.pyplot(fig_imp)


# ----------------- Tab 3: Sales Forecasting -----------------
with tab3:
    st.subheader("🔮 Predict Future Sales")
    
    st.markdown("""
        Generate recursive multi-step forecasting for the next N periods based on the selected machine learning model.
    """)
    
    col_fc1, col_fc2 = st.columns([1, 3])
    
    # Rerun model on filtered data to ensure correct model state
    freq_code = 'MS' if agg_interval == "Monthly" else 'W'
    df_ts, df_ml = build_time_series_features(df_filtered, target_col='sales', freq=freq_code)
    model_type_code = 'linear_regression' if model_selection == "Linear Regression" else 'random_forest'
    
    if len(df_ml) > test_size + 2:
        model, metrics, results_df, feature_cols = train_and_evaluate(
            df_ml, target_col='sales', test_size=test_size, model_type=model_type_code, rf_estimators=rf_estimators
        )
        
        with col_fc1:
            st.markdown("#### Forecast Settings")
            horizon = st.slider("Forecasting Horizon (Steps)", min_value=1, max_value=12 if agg_interval == "Monthly" else 52, value=6)
            
            # Predict
            df_forecast = forecast_future(
                model, df_ts, feature_cols, target_col='sales', freq=freq_code, horizon=horizon
            )
            
            # Download link
            fc_buffer = io.StringIO()
            df_forecast.to_csv(fc_buffer, index=False)
            st.download_button(
                label="📥 Download Forecast Report (CSV)",
                data=fc_buffer.getvalue(),
                file_name=f"sales_forecast_{agg_interval.lower()}_{horizon}_periods.csv",
                mime="text/csv"
            )
            
            # Small forecast data table
            st.markdown("##### Forecast Table")
            df_forecast_disp = df_forecast.copy()
            df_forecast_disp['Date'] = df_forecast_disp['order_date'].dt.strftime('%Y-%m-%d')
            df_forecast_disp['Forecasted Sales'] = df_forecast_disp['forecast'].map(lambda x: f"${x:,.2f}")
            st.dataframe(df_forecast_disp[['Date', 'Forecasted Sales']], hide_index=True)
            
        with col_fc2:
            st.markdown("#### Sales Forecast Visualisation")
            
            fig_fc, ax_fc = plt.subplots(figsize=(10, 5))
            
            # Display last 12 historical periods for context + forecast
            historical_slice = df_ts.iloc[-24:] if len(df_ts) >= 24 else df_ts
            historical_slice['order_date_str'] = historical_slice['order_date'].dt.strftime('%Y-%m-%d')
            
            df_forecast['order_date_str'] = df_forecast['order_date'].dt.strftime('%Y-%m-%d')
            
            # Combine history and forecast to plot a continuous line
            # Bridge the gap between last history value and first forecast value
            bridge_row = pd.DataFrame({
                'order_date_str': [historical_slice['order_date_str'].iloc[-1]],
                'forecast': [historical_slice['sales'].iloc[-1]]
            })
            df_forecast_plot = pd.concat([bridge_row, df_forecast[['order_date_str', 'forecast']]], ignore_index=True)
            
            sns.lineplot(data=historical_slice, x='order_date_str', y='sales', marker='o', label='Historical Sales', ax=ax_fc, color='#1f77b4', linewidth=2.5)
            sns.lineplot(data=df_forecast_plot, x='order_date_str', y='forecast', marker='s', label='Forecasted Sales', ax=ax_fc, color='#e377c2', linewidth=2.5)
            
            ax_fc.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
            ax_fc.set_title(f"Sales Forecast - {model_selection} ({agg_interval})", weight='bold', pad=15)
            ax_fc.set_xlabel("Date")
            ax_fc.set_ylabel("Sales")
            
            # Handle axis label overcrowding
            plt.xticks(rotation=45)
            ax_fc.xaxis.set_major_locator(plt.MaxNLocator(12))
            
            plt.tight_layout()
            st.pyplot(fig_fc)
            
            st.info("💡 The future forecast uses recursive prediction, meaning the predicted sales of one time step are used to calculate lag features for subsequent time steps.")
    else:
        st.error("Please expand your date range in the sidebar to view forecasting.")


# ----------------- Tab 4: Business Insights & Recommendations -----------------
with tab4:
    st.subheader("💡 Data-Driven Business Insights & Recommendations")
    
    st.markdown("""
        Based on detailed analysis of the filtered Superstore data, the system has identified the following business optimization opportunities:
    """)
    
    # 1. Check Sub-category profitability
    sub_profit = df_filtered.groupby('sub_category')[['sales', 'profit']].sum().reset_index()
    sub_profit['margin'] = sub_profit['profit'] / sub_profit['sales']
    unprofitable_subs = sub_profit[sub_profit['profit'] < 0].sort_values(by='profit')
    low_margin_subs = sub_profit[(sub_profit['profit'] >= 0) & (sub_profit['margin'] < 0.05)].sort_values(by='margin')
    
    # 2. Check region profitability
    reg_profit = df_filtered.groupby('region')[['sales', 'profit']].sum().reset_index()
    reg_profit['margin'] = reg_profit['profit'] / reg_profit['sales']
    lowest_margin_region = reg_profit.sort_values(by='margin').iloc[0] if len(reg_profit) > 0 else None
    
    # 3. Check returns rate
    ret_by_cat = df_filtered.groupby('category').apply(
        lambda x: (x['returned'] == 'Yes').sum() / len(x) if len(x) > 0 else 0
    ).reset_index(name='return_rate')
    high_return_cat = ret_by_cat.sort_values(by='return_rate', ascending=False).iloc[0] if len(ret_by_cat) > 0 else None
    
    # Recommendations presentation
    if len(unprofitable_subs) > 0:
        unprof_list = ", ".join([f"**{row['sub_category']}** (Profit: ${row['profit']:,.0f})" for _, row in unprofitable_subs.iterrows()])
        st.markdown(f"""
            <div class="rec-card" style="border-left-color: #ef4444;">
                <div class="rec-title" style="color: #991b1b;">⚠️ Immediate Action Required: Unprofitable Sub-Categories</div>
                <div class="rec-desc">
                    The following product sub-categories are generating net losses under current operations: {unprof_list}.
                    <br/><b>Recommendation:</b> Review pricing strategies, audit procurement/shipping costs, or consider sundown strategies for these product lines.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    if len(low_margin_subs) > 0:
        low_list = ", ".join([f"**{row['sub_category']}** (Margin: {row['margin']*100:.1f}%)" for _, row in low_margin_subs.iterrows()])
        st.markdown(f"""
            <div class="rec-card" style="border-left-color: #f59e0b;">
                <div class="rec-title" style="color: #92400e;">⚠️ Margin Improvement Target: Low-Margin Sub-Categories</div>
                <div class="rec-desc">
                    The following sub-categories are generating sales but have margins below 5%: {low_list}.
                    <br/><b>Recommendation:</b> Shift focus toward cross-selling higher-margin items alongside these products, or bundle them to increase total transaction value.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    if lowest_margin_region is not None and lowest_margin_region['margin'] < 0.10:
        st.markdown(f"""
            <div class="rec-card" style="border-left-color: #3b82f6;">
                <div class="rec-title" style="color: #1e40af;">📍 Regional Profitability Optimization: {lowest_margin_region['region']} Region</div>
                <div class="rec-desc">
                    The <b>{lowest_margin_region['region']}</b> region has the lowest profit margin ({lowest_margin_region['margin']*100:.1f}%) despite generating ${lowest_margin_region['sales']:,.0f} in sales.
                    <br/><b>Recommendation:</b> Audit regional logistics and shipping costs. Optimize warehouse distribution or implement region-specific pricing markups to protect margins.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    if high_return_cat is not None and high_return_cat['return_rate'] > 0.08:
        st.markdown(f"""
            <div class="rec-card" style="border-left-color: #8b5cf6;">
                <div class="rec-title" style="color: #5b21b6;">🔄 High Return Rate Alert: {high_return_cat['category']}</div>
                <div class="rec-desc">
                    The <b>{high_return_cat['category']}</b> category is experiencing a high return rate of {high_return_cat['return_rate']*100:.1f}%.
                    <br/><b>Recommendation:</b> High returns damage profitability. Investigate customer feedback on item quality, improve sizing charts/product descriptions, or review return policies.
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    # General seasonality insight
    st.markdown(f"""
        <div class="rec-card" style="border-left-color: #10b981;">
            <div class="rec-title" style="color: #065f46;">📅 Seasonality Inventory Recommendation</div>
            <div class="rec-desc">
                Analysis shows significant sales surges in November and December (Holiday Season).
                <br/><b>Recommendation:</b> Increase stock levels for top-selling categories (e.g. Technology and Office Supplies) by late October. Scale up shipping capacities to manage holiday surge and prevent delivery delays.
            </div>
        </div>
    """, unsafe_allow_html=True)


# ----------------- Tab 5: Raw Data Preview -----------------
with tab5:
    st.subheader("Data Inspector")
    st.markdown("Preview the cleaned, filtered, and feature-engineered dataset:")
    st.dataframe(df_filtered.head(100))
    st.caption("Showing first 100 rows. Use the download button in the sidebar to export the complete filtered dataset.")
