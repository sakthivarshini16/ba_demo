import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

def perform_eda(file_path='sales_data.csv'):
    print("Loading data...")
    df = pd.read_csv(file_path, parse_dates=True, index_col=0)
    
    print("\nData Info:")
    print(df.info())
    print("\nSummary Statistics:")
    print(df.describe())
    
    # 1. Visualize Sales & Features
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True)
    
    axes[0].plot(df.index, df['Sales'], label='Sales', color='blue')
    axes[0].set_title('Daily Sales')
    axes[0].legend()
    
    axes[1].plot(df.index, df['Temperature'], label='Temperature', color='orange')
    axes[1].set_title('Temperature')
    axes[1].legend()
    
    # Plot Promo as scatter/bar? Too dense. Just simple line or step
    axes[2].plot(df.index, df['Promo'], label='Promo', color='green', marker='o', linestyle='None', markersize=2)
    axes[2].set_title('Promo Days (1=Active)')
    
    axes[3].plot(df.index, df['Holiday'], label='Holiday', color='red')
    axes[3].set_title('Holidays')
    
    plt.tight_layout()
    plt.savefig('eda_features.png')
    print("Saved eda_features.png")
    
    # 2. Decompose Data (Frequency=7 for Weekly)
    print("\nPerforming Seasonal Decomposition (Weekly)...")
    try:
        decomposition = seasonal_decompose(df['Sales'], model='additive', period=7)
        fig = decomposition.plot()
        fig.set_size_inches(12, 8)
        plt.savefig('eda_decomposition_daily.png')
        print("Saved eda_decomposition_daily.png")
    except Exception as e:
        print(f"Decomposition failed: {e}")
    
    # 3. Check Stationarity
    print("\nPerforming ADF Test...")
    result = adfuller(df['Sales'])
    print(f'ADF Statistic: {result[0]}')
    print(f'p-value: {result[1]}')
    
    if result[1] > 0.05:
        print("Conclusion: Non-Stationary (Trend/Seasonality present)")
    else:
        print("Conclusion: Stationary")
        
    # 4. Correlation Matrix
    print("\nCorrelation with Sales:")
    corr = df.corr()['Sales'].sort_values(ascending=False)
    print(corr)

if __name__ == "__main__":
    perform_eda()
