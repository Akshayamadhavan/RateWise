

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

import tkinter as tk
from tkinter import ttk

# CONFIG

PROJECT_PATH = r"C:\Users\Akshaya Madhavan\Documents\RateWise"
FEATURES_CSV = PROJECT_PATH + r"\usd_inr_features.csv"

TEST_DAYS = 14
FORECAST_HORIZON = 7


# 1) LOAD & CLEAN DATA

print(" Loading and cleaning data...")

df = pd.read_csv(FEATURES_CSV)
df.columns = [c.strip() for c in df.columns]

if "Date" not in df.columns:
    raise KeyError("CSV must contain a 'Date' column.'")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

required = ["USDINR", "Crude", "Gold"]
for col in required:
    if col not in df.columns:
        raise KeyError(f"Missing required column: {col}")

for col in df.columns:
    if col != "Date":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["USDINR", "Crude", "Gold"]).reset_index(drop=True)

print(f" Loaded {len(df)} rows")
print("\n First 8 rows:\n", df[["Date", "USDINR", "Crude", "Gold"]].head(8).to_string(index=False))



n = len(df)
if n < TEST_DAYS + 30:
    print("  Warning: very short series; increase data length for robust models.")

train_df = df.iloc[:-TEST_DAYS].copy()
test_df = df.iloc[-TEST_DAYS:].copy()

print(f"\nTrain rows: {len(train_df)}, Test rows: {len(test_df)} (last {TEST_DAYS} days)")


# 3) SARIMAX MODEL

print("\n Training SARIMAX model with exogenous variables...")

order = (2, 1, 2)
exog_train = train_df[["Crude", "Gold"]].values
y_train = train_df["USDINR"].values

sarimax_model = SARIMAX(y_train, exog=exog_train, order=order,
                        enforce_stationarity=False, enforce_invertibility=False)
sarimax_res = sarimax_model.fit(disp=False)
print("SARIMAX coefficients:\n", sarimax_res.params.round(5))

exog_test = test_df[["Crude", "Gold"]].values
pred_test_sarimax_arr = sarimax_res.predict(start=len(train_df),
                                        end=len(train_df) + len(test_df) - 1,
                                        exog=exog_test)
pred_test_sarimax = pd.Series(pred_test_sarimax_arr, index=test_df["Date"])
print("\n SARIMAX sample predictions:\n", pred_test_sarimax.head(5).round(4).to_string())


# 4) PROPHET MODEL

print("\n Training Prophet model with regressors...")

prophet_train = train_df.rename(columns={"Date": "ds", "USDINR": "y"})
m = Prophet(daily_seasonality=False, yearly_seasonality=True, weekly_seasonality=True)
m.add_regressor("Crude")
m.add_regressor("Gold")
m.fit(prophet_train)

prophet_test = test_df.rename(columns={"Date": "ds"})
prophet_pred_test_df = m.predict(prophet_test)
pred_test_prophet = pd.Series(prophet_pred_test_df["yhat"].values, index=test_df["Date"])
print("\n Prophet sample predictions:\n", pred_test_prophet.head(5).round(4).to_string())


# 5) COMBO MODEL (AVERAGE OF BOTH)

combo_test = (pred_test_sarimax + pred_test_prophet) / 2.0

# fitted combo for train
fitted_train_sarimax = pd.Series(sarimax_res.fittedvalues, index=train_df["Date"])
fitted_train_prophet = pd.Series(m.predict(prophet_train)["yhat"].values, index=train_df["Date"])
fitted_combo_train = (fitted_train_sarimax + fitted_train_prophet) / 2.0
residuals_train = train_df["USDINR"].values - fitted_combo_train.values


# 6) LSTM RESIDUAL MODEL

print("\ Preparing LSTM model for residual learning...")

train_for_lstm = pd.DataFrame({
    "Residual": residuals_train,
    "Crude": train_df["Crude"].values,
    "Gold": train_df["Gold"].values
})

seq_len = 14
X, y = [], []
for i in range(seq_len, len(train_for_lstm)):
    X.append(train_for_lstm.iloc[i - seq_len:i].values)
    y.append(train_for_lstm["Residual"].iloc[i])

X = np.array(X)
y = np.array(y).reshape(-1, 1)

# Scaling
scaler_X = MinMaxScaler().fit(X.reshape(-1, X.shape[-1]))
X_scaled = scaler_X.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
scaler_y = MinMaxScaler().fit(y)
y_scaled = scaler_y.transform(y)

split_idx = int(0.8 * len(X_scaled))
X_train, X_val = X_scaled[:split_idx], X_scaled[split_idx:]
y_train, y_val = y_scaled[:split_idx], y_scaled[split_idx:]

print("📏 LSTM shapes ->", X_train.shape, X_val.shape, y_train.shape, y_val.shape)

# Model
lstm = Sequential([
    LSTM(64, input_shape=(seq_len, 3), return_sequences=False),
    Dense(32, activation="relu"),
    Dense(1)
])
lstm.compile(optimizer="adam", loss="mse")
es = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)

print("\n Training LSTM residual model...")
lstm.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=60, batch_size=32, callbacks=[es], verbose=1)


# 7) LSTM ROLLING PREDICTION (TEST)

print("\n Predicting residuals on test set (rolling)...")

rolling_window = train_for_lstm.iloc[-seq_len:].copy()
pred_res_test_list = []

for t in range(len(test_df)):
    arr = scaler_X.transform(rolling_window.values).reshape(1, seq_len, 3)
    pred_scaled = lstm.predict(arr, verbose=0)[0, 0]
    pred_res = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
    pred_res_test_list.append(pred_res)
    new_row = pd.DataFrame({"Residual": [pred_res],
                            "Crude": [test_df["Crude"].iloc[t]],
                            "Gold": [test_df["Gold"].iloc[t]]})
    rolling_window = pd.concat([rolling_window.iloc[1:], new_row], ignore_index=True)

pred_res_test = pd.Series(pred_res_test_list, index=test_df["Date"])


# 8) FINAL TEST EVALUATION

final_pred_test = combo_test + pred_res_test
y_test = test_df["USDINR"].values

metrics = {
    "SARIMAX": (mean_absolute_error(y_test, pred_test_sarimax), np.sqrt(mean_squared_error(y_test, pred_test_sarimax))),
    "Prophet": (mean_absolute_error(y_test, pred_test_prophet), np.sqrt(mean_squared_error(y_test, pred_test_prophet))),
    "Combo": (mean_absolute_error(y_test, combo_test), np.sqrt(mean_squared_error(y_test, combo_test))),
    "Hybrid": (mean_absolute_error(y_test, final_pred_test), np.sqrt(mean_squared_error(y_test, final_pred_test))),
}

print("\n Test Metrics (last {} days):".format(TEST_DAYS))
for k, (mae, rmse) in metrics.items():
    print(f"{k:<9} -> MAE: {mae:.4f}, RMSE: {rmse:.4f}")

comparison = pd.DataFrame({
    "Date": test_df["Date"],
    "Actual": y_test,
    "SARIMAX": pred_test_sarimax.values,
    "Prophet": pred_test_prophet.values,
    "Combo": combo_test.values,
    "LSTM_resid": pred_res_test.values,
    "Hybrid_final": final_pred_test.values
})
print("\n First 10 rows of test comparison:\n", comparison.head(10).round(4).to_string(index=False))


# 9) RETRAIN ON FULL DATA + 7-DAY FORECAST

print("\n Retraining full hybrid and forecasting next 7 days...")

# FULL models
exog_full = df[["Crude", "Gold"]].values
y_full = df["USDINR"].values
sarimax_full = SARIMAX(y_full, exog=exog_full, order=order,
                       enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)

prophet_full = df.rename(columns={"Date": "ds", "USDINR": "y"})
m_full = Prophet(daily_seasonality=False, yearly_seasonality=True, weekly_seasonality=True)
m_full.add_regressor("Crude")
m_full.add_regressor("Gold")
m_full.fit(prophet_full)

last_crude, last_gold = df["Crude"].iloc[-1], df["Gold"].iloc[-1]
future_dates = pd.date_range(start=df["Date"].iloc[-1] + pd.Timedelta(days=1),
                             periods=FORECAST_HORIZON)
exog_future = np.tile([last_crude, last_gold], (FORECAST_HORIZON, 1))

# sarimax_future is numpy array
sarimax_future = sarimax_full.predict(start=len(df), end=len(df) + FORECAST_HORIZON - 1, exog=exog_future)
# prophet_future is pandas Series aligned to future_dates
prophet_future_df = pd.DataFrame({"ds": future_dates, "Crude": [last_crude] * FORECAST_HORIZON,
                                  "Gold": [last_gold] * FORECAST_HORIZON})
prophet_future_series = pd.Series(m_full.predict(prophet_future_df)["yhat"].values, index=future_dates)

# combo_future -> convert to pandas Series aligned with future_dates
combo_future = (np.asarray(sarimax_future) + prophet_future_series.values) / 2.0
combo_future = pd.Series(combo_future, index=future_dates)

# Residual correction rolling (full)
fitted_sarimax_full = pd.Series(sarimax_full.fittedvalues, index=df["Date"])
fitted_prophet_full = pd.Series(m_full.predict(prophet_full)["yhat"].values, index=df["Date"])
fitted_combo_full = (fitted_sarimax_full + fitted_prophet_full) / 2.0
residuals_full = df["USDINR"].values - fitted_combo_full.values

train_for_lstm_full = pd.DataFrame({
    "Residual": residuals_full,
    "Crude": df["Crude"].values,
    "Gold": df["Gold"].values
})
rolling_full = train_for_lstm_full.iloc[-seq_len:].copy()
pred_res_future_list = []

for _ in range(FORECAST_HORIZON):
    arr = scaler_X.transform(rolling_full.values).reshape(1, seq_len, 3)
    pred_scaled = lstm.predict(arr, verbose=0)[0, 0]
    pred_res = scaler_y.inverse_transform([[pred_scaled]])[0, 0]
    pred_res_future_list.append(pred_res)
    new_row = pd.DataFrame({"Residual": [pred_res], "Crude": [last_crude], "Gold": [last_gold]})
    rolling_full = pd.concat([rolling_full.iloc[1:], new_row], ignore_index=True)

pred_res_future = pd.Series(pred_res_future_list, index=future_dates)
final_future = combo_future + pred_res_future

# Compute CI bounds using residual std (95% ~ ±1.96*std)
resid_sigma = np.std(residuals_full)
ci_mult = 1.96
lower_bound = final_future - ci_mult * resid_sigma
upper_bound = final_future + ci_mult * resid_sigma

# Assemble forecast_output dataframe (no .values calls)
forecast_output = pd.DataFrame({
    "Date": future_dates,
    "SARIMAX": np.asarray(sarimax_future),
    "Prophet": prophet_future_series.values,
    "Combo": combo_future.values,
    "LSTM_resid": pred_res_future.values,
    "Hybrid_final": final_future.values,
    "Lower": lower_bound.values,
    "Upper": upper_bound.values
}, index=range(len(future_dates)))

print("\n FINAL 7-day hybrid forecast:\n", forecast_output.round(4).to_string(index=False))

# Save CSV
out_csv = PROJECT_PATH + r"\usd_inr_7day_forecast_hybrid.csv"
forecast_output.to_csv(out_csv, index=False)
print(f"\n Saved final forecast CSV to: {out_csv}")


# 10)Table with the forecast

print("\n Opening popup table with final 7-day forecast...")

# Format for display
display_df = forecast_output.copy()
display_df["Date"] = pd.to_datetime(display_df["Date"]).dt.strftime("%Y-%m-%d")
display_df[["SARIMAX","Prophet","Combo","LSTM_resid","Hybrid_final","Lower","Upper"]] = \
    display_df[["SARIMAX","Prophet","Combo","LSTM_resid","Hybrid_final","Lower","Upper"]].round(4)

# Tkinter window
root = tk.Tk()
root.title("USD/INR 7-Day Forecast — Hybrid Model")
root.geometry("900x300")

frame = ttk.Frame(root)
frame.pack(fill="both", expand=True, padx=8, pady=8)

cols = list(display_df.columns)
tree = ttk.Treeview(frame, columns=cols, show="headings", height=8)

for col in cols:
    tree.heading(col, text=col)
    # set width for Date smaller, numeric wider
    if col == "Date":
        tree.column(col, anchor="center", width=110)
    else:
        tree.column(col, anchor="center", width=120)

# Insert rows
for _, row in display_df.iterrows():
    tree.insert("", "end", values=list(row.values))

tree.pack(fill="both", expand=True, side="left")

# Add vertical scrollbar
vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
tree.configure(yscrollcommand=vsb.set)
vsb.pack(side="right", fill="y")

# Start GUI
root.mainloop()

print("\n Done! Popup closed.")
