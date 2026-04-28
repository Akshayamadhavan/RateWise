import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

print(" Downloading USD/INR and macro indicators...")

# et dataset
usd_inr = yf.download('USDINR=X', start='2020-01-01', interval='1d')[['Close']]
usd_inr.rename(columns={'Close':'USDINR'}, inplace=True)
print(f" USD-INR downloaded: {usd_inr.shape[0]} rows")

# --- Download Macro Indicators ---
tickers = {'Crude':'CL=F', 'Gold':'GC=F', 'USD_Index':'DX-Y.NYB'}
macro_data = pd.DataFrame()
for name, symbol in tickers.items():
    temp = yf.download(symbol, start='2020-01-01', interval='1d')[['Close']]
    temp.rename(columns={'Close':name}, inplace=True)
    macro_data = pd.concat([macro_data, temp], axis=1)
print(f" Macro indicators downloaded: {macro_data.shape[0]} rows")

# --- Merge USD-INR with macro data ---
data = usd_inr.merge(macro_data, left_index=True, right_index=True, how='left')
data.fillna(method='ffill', inplace=True)
data.reset_index(inplace=True)

print("\n First 10 rows of downloaded data:\n", data.head(10))

# --- Graph ---
plt.figure(figsize=(12,5))
plt.plot(data['Date'], data['USDINR'], label='USD/INR', color='purple')
plt.title("USD/INR Exchange Rate")
plt.xlabel("Date")
plt.ylabel("Rate (INR)")
plt.grid(True)
plt.legend()
plt.show()

# ---CSV ---
csv_path = r"C:\Users\Akshaya Madhavan\Documents\RateWise\usd_inr_daily.csv"
data.to_csv(csv_path, index=False)
print(f" CSV saved at {csv_path}")
