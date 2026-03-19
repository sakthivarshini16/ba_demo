import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.api import SimpleExpSmoothing, Holt, ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.stattools import adfuller
import warnings

warnings.filterwarnings('ignore')

def load_and_aggregate_data(file_path='sales_data.csv'):
    # Load Transactional Data
    df = pd.read_csv(file_path, parse_dates=['Date'])
    
    # Aggregate to Monthly Sales
    monthly_sales = df.groupby(pd.Grouper(key='Date', freq='MS'))['TotalSales'].sum()
    monthly_sales.index.freq = 'MS'
    
    return monthly_sales

def check_stationarity(series):
    print("\n--- 1. Series Analysis ---")
    result = adfuller(series)
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')
    if result[1] > 0.05:
        print("Conclusion: Series is Non-Stationary (Likely Trend/Seasonality present)")
    else:
        print("Conclusion: Series is Stationary")

def calculate_metrics(y_true, y_pred, model_name):
    mae = round(mean_absolute_error(y_true, y_pred), 2)
    rmse = round(np.sqrt(mean_squared_error(y_true, y_pred)), 2)
    mape = round(mean_absolute_percentage_error(y_true, y_pred) * 100, 2)
    return {'Model': model_name, 'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

def main():
    print("Loading and Aggregating Data...")
    ts = load_and_aggregate_data()
    
    # 1. Analysis
    check_stationarity(ts)
    
    # Split Train/Test (Last 12 months as test)
    train = ts.iloc[:-12]
    test = ts.iloc[-12:]
    
    print(f"\nTraining Data: {len(train)} months")
    print(f"Test Data: {len(test)} months")
    
    metrics = []
    preds = {}
    
    print("\n--- 2. Applying Forecasting Models ---")
    
    # Model 1: Moving Average (3-month rolling)
    # For forecasting, we use the last known rolling average from train
    window = 3
    ma_val = train.rolling(window=window).mean().iloc[-1]
    preds['Moving Average'] = pd.Series([ma_val] * len(test), index=test.index)
    metrics.append(calculate_metrics(test, preds['Moving Average'], 'Moving Average'))
    
    # Model 2: Simple Exponential Smoothing (SES)
    fit_ses = SimpleExpSmoothing(train).fit(optimized=True)
    preds['SES'] = fit_ses.forecast(len(test))
    metrics.append(calculate_metrics(test, preds['SES'], 'Exponential Smoothing'))
    
    # Model 3: Holt’s Method (Trend)
    fit_holt = Holt(train).fit(optimized=True)
    preds['Holt'] = fit_holt.forecast(len(test))
    metrics.append(calculate_metrics(test, preds['Holt'], 'Holt’s Method'))
    
    # Model 4: Holt-Winters Method (Trend + Seasonality)
    # Seasonal periods = 12 (Monthly)
    fit_hw = ExponentialSmoothing(train, seasonal_periods=12, trend='add', seasonal='add').fit()
    preds['Holt-Winters'] = fit_hw.forecast(len(test))
    metrics.append(calculate_metrics(test, preds['Holt-Winters'], 'Holt-Winters Method'))
    
    # 3. Comparison
    print("\n--- 3. Comparison of Error Metrics ---")
    results_df = pd.DataFrame(metrics).sort_values(by='RMSE')
    print(results_df.to_string(index=False))
    
    # 4. Recommendation
    best_model = results_df.iloc[0]['Model']
    print(f"\n--- 4. Recommendation ---")
    print(f"✅ Best Model: {best_model}")
    print("Justification: Lowest error metrics better capturing the underlying patterns.")

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(train.index, train, label='Train', color='gray', alpha=0.6)
    plt.plot(test.index, test, label='Actual (Test)', color='black', linewidth=2)
    
    colors = {'Moving Average': 'red', 'SES': 'orange', 'Holt': 'green', 'Holt-Winters': 'blue'}
    for name, pred in preds.items():
        # Match name to colors key mapping loosely if needed, or exact
        color = colors.get(name, 'purple')
        # name in preds might differ slightly from key in logic above, let's fix keys in preds
        # Keys used: 'Moving Average', 'SES', 'Holt', 'Holt-Winters'
        # Colors dict keys match.
        label_name = name if name != 'SES' else 'Exponential Smoothing' 
        plt.plot(pred.index, pred, label=label_name, linestyle='--')
        
    plt.title('Forecasting Model Comparison (Monthly Sales)')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    print("\nComparison plot saved to 'model_comparison.png'")

if __name__ == "__main__":
    main()
