# Retail Sales Forecasting & Business Analytics System

An end-to-end data science and machine learning platform designed to clean, analyze, and forecast retail sales performance. Built using historical Superstore transaction data, the system implements data preprocessing pipelines, exploratory analysis, and recursive multi-step forecasting models (Linear Regression & Random Forest Regressor) inside a premium, interactive Streamlit dashboard.

---

## 🚀 Live Interactive Dashboard Preview
*   **KPI Metrics**: Instant tracking of Total Sales, Profits, Margins, Customer Volumes, and Return Rates.
*   **Deep Exploratory Analytics**: Dynamic charts covering sales trends, regional shares, category performances, correlation matrices, and seasonal patterns.
*   **Machine Learning Studio**: Dynamic side-by-side comparison of Linear Regression and Random Forest Regressor models with automated feature importance visualization.
*   **Future Sales forecasting**: Interactive slider to forecast future sales (1 to 12 months or 1 to 52 weeks) with support for exporting forecasts to CSV files.
*   **Business Intelligence**: Automated rule-based recommendation engine identifying unprofitable sub-categories, low regional margins, high returns, and seasonality preparations.

---

## 🛠️ Tech Stack & Requirements
*   **Core**: Python 3
*   **Data Manipulation**: Pandas, NumPy
*   **Visualization**: Matplotlib, Seaborn
*   **Machine Learning**: Scikit-Learn (Linear Regression & Random Forest Regressor)
*   **Dashboard Framework**: Streamlit

---

## 📂 Project Structure
```
├── data/
│   └── sample_superstore.csv       # Cleaned historical sales dataset
├── src/
│   ├── __init__.py                 # Package initializer
│   ├── data_processing.py          # Data cleaning & lag feature generation
│   ├── eda.py                      # Matplotlib & Seaborn chart builders
│   └── models.py                   # Model training, scoring & recursive forecasting
├── app.py                          # Streamlit application entry point
├── download_data.py                # Dataset downloader utility
├── requirements.txt                # Project dependencies
└── validate_system.py              # End-to-end verification script
```

---

## 💻 Quick Start & Installation

### 1. Clone the repository
```bash
git clone https://github.com/CHEPHEUS07/retail-sales-prediction-system.git
cd retail-sales-prediction-system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the System Validation tests
Verify that the cleaning, feature engineering, and model training processes are executing correctly on your system:
```bash
python validate_system.py
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to interact with the platform.

---

## 🧠 Machine Learning Methodology
Since retail sales depend heavily on past trends and yearly events, the project approaches sales forecasting by converting time-series records into a supervised regression framework:
1.  **Lags**: Capture autocorrelation (e.g. Sales in previous month, 2 months ago, 3 months ago, and 12 months ago to represent yearly seasonality).
2.  **Rolling Windows**: Capture short-term moving average and volatility of past sales.
3.  **Recursive Multi-step Forecasting**: To forecast $N$ periods ahead, the system predicts one step, appends the output to historical values, re-calculates the lags/rolling statistics, and predicts the next step iteratively. This prevents future data leakage and provides realistic trajectories.
