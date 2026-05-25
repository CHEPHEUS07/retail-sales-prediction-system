import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set clean aesthetic style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.facecolor'] = '#ffffff'
plt.rcParams['axes.facecolor'] = '#ffffff'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# Harmonious color palette
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
PALETTE = sns.color_palette("muted")

def plot_sales_trends(df, period='Month'):
    """
    Plots sales and profit over time.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    if period.lower() == 'year':
        df_trend = df.groupby('year')[['sales', 'profit']].sum().reset_index()
        sns.lineplot(data=df_trend, x='year', y='sales', marker='o', color='#1f77b4', linewidth=2.5, label='Sales', ax=ax)
        sns.lineplot(data=df_trend, x='year', y='profit', marker='s', color='#2ca02c', linewidth=2, label='Profit', ax=ax)
        ax.set_xticks(df_trend['year'].unique())
        ax.set_xlabel('Year')
    else: # Default is Monthly
        # Group by Year-Month
        df_monthly = df.copy()
        df_monthly['year_month'] = df_monthly['order_date'].dt.to_period('M')
        df_trend = df_monthly.groupby('year_month')[['sales', 'profit']].sum().reset_index()
        df_trend['year_month_str'] = df_trend['year_month'].astype(str)
        
        sns.lineplot(data=df_trend, x='year_month_str', y='sales', marker='o', color='#1f77b4', linewidth=2.5, label='Sales', ax=ax)
        sns.lineplot(data=df_trend, x='year_month_str', y='profit', marker='s', color='#2ca02c', linewidth=2, label='Profit', ax=ax)
        
        # Rotate and thin out x-ticks for readability
        ticks = ax.get_xticks()
        ax.set_xticks(ticks[::3])
        plt.xticks(rotation=45)
        ax.set_xlabel('Date (Year-Month)')
        
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax.set_title(f'{period.capitalize()}ly Sales & Profit Trends', pad=15, weight='bold')
    ax.set_ylabel('Amount')
    ax.legend(frameon=True, facecolor='#ffffff')
    plt.tight_layout()
    return fig

def plot_category_performance(df):
    """
    Plots Category & Sub-category breakdown by Sales and Profit.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Category Sales
    cat_df = df.groupby('category')[['sales', 'profit']].sum().sort_values(by='sales', ascending=False).reset_index()
    sns.barplot(data=cat_df, x='category', y='sales', hue='category', palette="Blues_r", legend=False, ax=axes[0])
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[0].set_title('Sales by Category', pad=10, weight='bold')
    axes[0].set_xlabel('Category')
    axes[0].set_ylabel('Total Sales')
    
    # Add values on top of bars
    for i, p in enumerate(axes[0].patches):
        axes[0].annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
        
    # 2. Sub-Category Sales & Profit
    subcat_df = df.groupby('sub_category')[['sales', 'profit']].sum().sort_values(by='sales', ascending=False).reset_index()
    sns.barplot(data=subcat_df, y='sub_category', x='sales', hue='sub_category', palette="viridis", legend=False, ax=axes[1])
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[1].set_title('Sales by Sub-Category', pad=10, weight='bold')
    axes[1].set_xlabel('Total Sales')
    axes[1].set_ylabel('Sub-Category')
    
    plt.tight_layout()
    return fig

def plot_regional_analysis(df):
    """
    Plots Sales & Profit by Region.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    region_df = df.groupby('region')[['sales', 'profit']].sum().reset_index()
    
    # 1. Sales Distribution (Pie Chart)
    axes[0].pie(region_df['sales'], labels=region_df['region'], autopct='%1.1f%%', 
                startangle=90, colors=COLORS[:4], wedgeprops={'edgecolor': 'white'})
    axes[0].set_title('Sales Share by Region', pad=10, weight='bold')
    
    # 2. Profit by Region (Bar Chart)
    sns.barplot(data=region_df.sort_values(by='profit', ascending=False), x='region', y='profit', hue='region', palette="Greens_r", legend=False, ax=axes[1])
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[1].set_title('Profit by Region', pad=10, weight='bold')
    axes[1].set_xlabel('Region')
    axes[1].set_ylabel('Total Profit')
    
    # Add values on top of bars
    for i, p in enumerate(axes[1].patches):
        axes[1].annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
        
    plt.tight_layout()
    return fig

def plot_sales_vs_profit(df):
    """
    Creates a scatter plot of Sales vs Profit and a Correlation Heatmap.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Scatter Plot
    sns.scatterplot(data=df, x='sales', y='profit', hue='category', alpha=0.7, palette="Set1", ax=axes[0])
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[0].set_title('Sales vs Profit by Category', pad=10, weight='bold')
    axes[0].set_xlabel('Sales')
    axes[0].set_ylabel('Profit')
    axes[0].legend(title='Category', frameon=True)
    
    # 2. Correlation Heatmap
    corr_cols = ['sales', 'profit', 'quantity', 'discount']
    if 'lead_time' in df.columns:
        corr_cols.append('lead_time')
    if 'profit_margin' in df.columns:
        corr_cols.append('profit_margin')
        
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, square=True, ax=axes[1])
    axes[1].set_title('Metrics Correlation Heatmap', pad=10, weight='bold')
    
    plt.tight_layout()
    return fig

def plot_seasonal_patterns(df):
    """
    Visualizes seasonality patterns.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Monthly Seasonality (Average Sales per Month across all years)
    monthly_avg = df.groupby('month')[['sales', 'profit']].mean().reset_index()
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_avg['month_name'] = [month_names[m-1] for m in monthly_avg['month']]
    
    sns.barplot(data=monthly_avg, x='month_name', y='sales', color='#1f77b4', ax=axes[0])
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[0].set_title('Average Sales by Month (Seasonality)', pad=10, weight='bold')
    axes[0].set_xlabel('Month')
    axes[0].set_ylabel('Average Sales')
    
    # 2. Sales Distribution by Day of Week
    dow_avg = df.groupby('day_of_week')[['sales']].mean().reset_index()
    dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    dow_avg['day_name'] = [dow_names[d] for d in dow_avg['day_of_week']]
    
    sns.barplot(data=dow_avg, x='day_name', y='sales', color='#2ca02c', ax=axes[1])
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[1].set_title('Average Sales by Day of Week', pad=10, weight='bold')
    axes[1].set_xlabel('Day of Week')
    axes[1].set_ylabel('Average Sales')
    
    plt.tight_layout()
    return fig

def plot_customer_behavior(df):
    """
    Analyzes customer segment behavior.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    segment_df = df.groupby('segment')[['sales', 'profit', 'quantity', 'customer_id']].agg({
        'sales': 'sum',
        'profit': 'sum',
        'quantity': 'sum',
        'customer_id': 'nunique'
    }).rename(columns={'customer_id': 'unique_customers'}).reset_index()
    
    segment_df['avg_sales_per_cust'] = segment_df['sales'] / segment_df['unique_customers']
    segment_df['avg_profit_per_cust'] = segment_df['profit'] / segment_df['unique_customers']
    
    # 1. Sales and Profit by Segment
    df_melted = pd.melt(segment_df, id_vars=['segment'], value_vars=['sales', 'profit'], var_name='Metric', value_name='Value')
    sns.barplot(data=df_melted, x='segment', y='Value', hue='Metric', palette=['#1f77b4', '#2ca02c'], ax=axes[0])
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[0].set_title('Sales vs Profit by Segment', pad=10, weight='bold')
    axes[0].set_xlabel('Customer Segment')
    axes[0].set_ylabel('Value')
    axes[0].legend(frameon=True)
    
    # 2. Avg Sales per Customer by Segment
    sns.barplot(data=segment_df, x='segment', y='avg_sales_per_cust', hue='segment', palette="Blues_d", legend=False, ax=axes[1])
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    axes[1].set_title('Average Sales per Customer', pad=10, weight='bold')
    axes[1].set_xlabel('Customer Segment')
    axes[1].set_ylabel('Average Sales / Customer')
    
    # Add values on top of bars
    for i, p in enumerate(axes[1].patches):
        axes[1].annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)
        
    plt.tight_layout()
    return fig
