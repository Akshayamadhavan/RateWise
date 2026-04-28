

import pandas as pd
import numpy as np

print("Loading cleaned CSV for feature engineering...")

# --- Load CSV ---
data_path = r"C:\Users\Akshaya Madhavan\Documents\RateWise\usd_inr_daily.csv"
data = pd.read_csv(data_path)

# --- Fix column names  ---
data.columns = [col.strip() for col in data.columns]

# --- Force Date to datetime ---
if 'Date' in data.columns:
    data['Date'] = pd.to_datetime(data['Date'])
else:
    raise KeyError(" 'Date' column missing in CSV. Check your data file!")

# --- Convert all numeric columns safely ---
for col in data.columns:
    if col != 'Date':
        data[col] = pd.to_numeric(data[col], errors='coerce')

# --- Drop rows where USDINR is missing ---
data.dropna(subset=['USDINR'], inplace=True)

# --- Show types to confirm everything is numeric ---
print("\n Data types after cleaning:")
print(data.dtypes)

# --- Show first few rows ---
print("\n First 10 cleaned rows:\n", data.head(10))

# --- Set Date as index ---
data.set_index('Date', inplace=True)

print(f"\n Data cleaned successfully. Total usable rows: {len(data)}")


# Feature Engineering 


# --- Simple Moving Average (SMA-10) ---
sma_period = 10
sma_values = []
for i in range(len(data)):
    if i < sma_period:
        sma_values.append(np.nan)
    else:
        sma_values.append(data['USDINR'].iloc[i-sma_period:i].mean())
data['SMA_10'] = sma_values

# --- Exponential Moving Average (EMA-10) ---
ema_period = 10
alpha = 2 / (ema_period + 1)
ema_values = []
for i in range(len(data)):
    if i == 0:
        ema_values.append(data['USDINR'].iloc[0])
    else:
        ema_values.append(alpha * data['USDINR'].iloc[i] + (1-alpha)*ema_values[-1])
data['EMA_10'] = ema_values

# --- Momentum ---
mom_period = 10
momentum = []
for i in range(len(data)):
    if i < mom_period:
        momentum.append(np.nan)
    else:
        momentum.append(data['USDINR'].iloc[i] - data['USDINR'].iloc[i-mom_period])
data['Momentum'] = momentum

# --- Volatility (std of last 10 days) ---
vol_period = 10
vol = []
for i in range(len(data)):
    if i < vol_period:
        vol.append(np.nan)
    else:
        vol.append(data['USDINR'].iloc[i-vol_period:i].std())
data['Volatility'] = vol


# OUTPUT 


print("\n First 15 rows with engineered features:\n", data.head(15))

save_path = r"C:\Users\Akshaya Madhavan\Documents\RateWise\usd_inr_features.csv"
data.to_csv(save_path)
print(f"\n Feature-rich CSV saved successfully at:\n{save_path}")
