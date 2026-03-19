import pandas as pd
import numpy as np
import random
from datetime import timedelta, datetime

def generate_transactional_data(start_date='2020-01-01', years=4):
    """
    Generates CLEAN synthetic transactional retail sales data.
    Designed to have VERY clear Trend + Seasonality for low Forecast Errors.
    """
    np.random.seed(123) # Fixed seed
    random.seed(123)
    
    start = pd.to_datetime(start_date)
    end = start + pd.DateOffset(years=years)
    date_range = pd.date_range(start=start, end=end, freq='D')
    
    categories = ['Electronics', 'Clothing', 'Home', 'Beauty', 'Sports']
    base_prices = {'Electronics': 150, 'Clothing': 40, 'Home': 70, 'Beauty': 25, 'Sports': 60}
    
    data = []
    trans_id = 10001
    
    # Trend: 0.05% growth per day
    # Seasonality: Sine wave (Peak in Dec, Low in June) + Weekly pattern
    
    print(f"Generating optimized data from {start.date()} to {end.date()}...")
    
    for i, date in enumerate(date_range):
        # Time Component (0 to 1)
        t = i / len(date_range)
        
        # 1. Trend (Linear Growth)
        trend_factor = 1.0 + (t * 0.5) # Grows 50% over the period
        
        # 2. Yearly Seasonality (Sine Wave)
        day_of_year = date.dayofyear
        # Peak at day 350 (Dec), Trough at 170 (June)
        seasonal_factor = 1.0 + 0.3 * np.cos(2 * np.pi * (day_of_year - 350) / 365)
        
        # 3. Weekly Seasonality (Multiplier)
        # Mon=0.9, Tue=0.9, Wed=0.95, Thu=1.0, Fri=1.1, Sat=1.3, Sun=1.2
        weekday_mults = [0.9, 0.9, 0.95, 1.0, 1.1, 1.3, 1.2]
        weekly_factor = weekday_mults[date.dayofweek]
        
        # Base Daily Volume (Transactions)
        base_vol = 30
        daily_vol = int(base_vol * trend_factor * seasonal_factor * weekly_factor)
        
        # Add very slight random noise (+/- 2 transactions)
        daily_vol += np.random.randint(-2, 3) 
        if daily_vol < 10: daily_vol = 10
            
        for _ in range(daily_vol):
            # Deterministic Time distribution per day could be added but random is fine for time
            hour = np.random.randint(9, 21)
            minute = np.random.randint(0, 60)
            time_obj = (datetime.min + timedelta(hours=hour, minutes=minute)).time()
            
            # Category Choice
            cat = np.random.choice(categories, p=[0.1, 0.3, 0.2, 0.2, 0.2])
            
            # Price (Almost constant to reduce variance)
            price = base_prices[cat]
            # Tiny variation
            unit_price = round(price * np.random.uniform(0.95, 1.05), 2)
            
            # Quantity
            qty = np.random.choice([1, 2, 3], p=[0.7, 0.2, 0.1])
            
            total_sales = round(qty * unit_price, 2)
            
            data.append([date, time_obj, trans_id, cat, qty, unit_price, total_sales])
            trans_id += 1
            
    df = pd.DataFrame(data, columns=['Date', 'Time', 'TransactionID', 'Category', 'Quantity', 'UnitPrice', 'TotalSales'])
    return df

if __name__ == "__main__":
    df = generate_transactional_data()
    print(f"Generated {len(df)} transactions.")
    df.to_csv('sales_data.csv', index=False)
    print("Saved to sales_data.csv")
