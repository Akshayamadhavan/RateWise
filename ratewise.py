# ratewise.py
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ----------------------------
# Config
# ----------------------------
st.set_page_config(page_title="Ratewise: USD-INR Currency Prediction",
                   layout="centered", initial_sidebar_state="collapsed")

# --- simple theme CSS (soft)
st.markdown("""
    <style>
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 1rem !important;
            background-color: #f4f6fb;
            border-radius: 12px;
        }
        .stApp {background-color: #e8eef7;}
        h1, h2, h3 {color: #003366 !important;}
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Paths (change if needed)
# ----------------------------
DATA_PATH = r"C:\Users\Akshaya Madhavan\Documents\RateWise\usd_inr_features.csv"
FORECAST_PATH = r"C:\Users\Akshaya Madhavan\Documents\RateWise\usd_inr_7day_forecast_hybrid.csv"

# ----------------------------
# Load CSVs (robust)
# ----------------------------
@st.cache_data
def load_data(data_path, forecast_path):
    # Historical
    df = pd.read_csv(data_path)
    # Forecast
    fc = pd.read_csv(forecast_path)

    # Normalize columns (strip)
    df.columns = [c.strip() for c in df.columns]
    fc.columns = [c.strip() for c in fc.columns]

    # Try to detect USDINR-like column in forecast (priority)
    # Prefer 'Combo' then 'Hybrid_final' then 'USDINR' then column named like '1 USD' etc.
    forecast_usd_col = None
    for candidate in ['Combo', 'Hybrid_final', 'USDINR', '1 USD (in INR)', 'Predicted', 'Pred']:
        if candidate in fc.columns:
            forecast_usd_col = candidate
            break

    # If nothing found, try numeric columns except Date
    if forecast_usd_col is None:
        numeric_cols = [c for c in fc.columns if pd.api.types.is_numeric_dtype(fc[c])]
        if len(numeric_cols) > 0:
            forecast_usd_col = numeric_cols[0]

    # rename found column to 'USDINR' so rest of code is consistent
    if forecast_usd_col:
        fc = fc.rename(columns={forecast_usd_col: 'USDINR'})
    else:
        # user file malformed
        raise KeyError("Could not find a numeric USD column in forecast CSV. "
                       "Make sure column 'Combo' or 'Hybrid_final' or 'USDINR' exists.")

    # Parse Date columns robustly (support various formats)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce', dayfirst=False)
    # forecast CSV often has day-month-year text; try dayfirst True as fallback
    fc['Date'] = pd.to_datetime(fc['Date'], errors='coerce', dayfirst=False)
    # if any NaT, try dayfirst True trial for those rows
    if fc['Date'].isna().any():
        fc.loc[fc['Date'].isna(), 'Date'] = pd.to_datetime(fc.loc[fc['Date'].isna(), 'Date'].astype(str),
                                                           errors='coerce', dayfirst=True)

    # Drop rows where date or USDINR is missing
    df = df.dropna(subset=['Date'])
    fc = fc.dropna(subset=['Date', 'USDINR'])

    # Force USDINR numeric
    df['USDINR'] = pd.to_numeric(df['USDINR'], errors='coerce')
    fc['USDINR'] = pd.to_numeric(fc['USDINR'], errors='coerce')
    df = df.dropna(subset=['USDINR'])
    fc = fc.dropna(subset=['USDINR'])

    # Sort
    df = df.sort_values('Date').reset_index(drop=True)
    fc = fc.sort_values('Date').reset_index(drop=True)

    return df, fc

try:
    data, forecast = load_data(DATA_PATH, FORECAST_PATH)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# ----------------------------
# Date ranges and helpers
# ----------------------------
hist_start = data['Date'].min()
hist_end = data['Date'].max()
forecast_start = forecast['Date'].min()
forecast_end = forecast['Date'].max()

# Title
st.markdown("<h1 style='text-align:center;'>Ratewise: USD-INR Currency Prediction</h1>", unsafe_allow_html=True)
st.write("")

# --- Date input wide open range so you can pick any date
date_selected = st.date_input(
    "📅 Select a date:",
    value=datetime.today().date(),
    min_value=datetime(2000, 1, 1),
    max_value=datetime(2030, 12, 31)
)
# convert to Timestamp for comparisons
selected_ts = pd.Timestamp(date_selected)

# ----------------------------
# Decision: historical vs forecast vs missing
# ----------------------------
def show_rate_for_date(ts):
    # ts is pd.Timestamp
    if hist_start <= ts <= hist_end:
        row = data.loc[data['Date'] == ts]
        if not row.empty:
            rate = float(row['USDINR'].iloc[0])
            st.subheader(f"Exchange Rate for {ts.strftime('%d %b %Y')}")
            st.markdown(f"### 1 USD = **{rate:.4f} INR**  *(Historical)*")
            return
        # if date in historical range but exact row missing, fallthrough to showing nearest last 7
    if forecast_start <= ts <= forecast_end:
        row = forecast.loc[forecast['Date'] == ts]
        if not row.empty:
            rate = float(row['USDINR'].iloc[0])
            st.subheader(f"Exchange Rate for {ts.strftime('%d %b %Y')}")
            st.markdown(f"### 1 USD = **{rate:.4f} INR**  *(Predicted)*")
            return
    # not found: show last 7 available (combo of history + forecast)
    st.warning("That date isn't in the dataset yet — showing last 7 available days ")
    # merge and show last 7 by date
    combined_all = pd.concat([data[['Date', 'USDINR']], forecast[['Date', 'USDINR']]]).drop_duplicates(subset=['Date']).sort_values('Date')
    st.table(combined_all.tail(7).rename(columns={'USDINR': '1 USD (in INR)'}))

# show the rate / fallback
show_rate_for_date(selected_ts)

# ----------------------------
# Build combined series for plotting
# ----------------------------
combined = pd.concat([data[['Date', 'USDINR']], forecast[['Date', 'USDINR']]]).drop_duplicates(subset=['Date']).sort_values('Date')
# convert Date to datetime (plotly likes datetime)
combined['Date'] = pd.to_datetime(combined['Date'])

# ----------------------------
# Plot controls
# ----------------------------
st.markdown("---")
st.markdown("### USD-INR Rate Trend (Historical + Predicted)")

view_mode = st.radio("📈 Graph View:", ["1 Month Around Selected Date", "Full Graph"], horizontal=True)

if view_mode == "1 Month Around Selected Date":
    start_date = (selected_ts - pd.Timedelta(days=30))
    end_date = (selected_ts + pd.Timedelta(days=30))
    filtered = combined[(combined['Date'] >= start_date) & (combined['Date'] <= end_date)].copy()
    if filtered.empty:
        # fallback to last 60 days if nothing found
        filtered = combined.tail(60)
else:
    filtered = combined.copy()

# split historical vs predicted within filtered
hist_mask = (filtered['Date'] <= hist_end)
pred_mask = (filtered['Date'] >= forecast_start)

hist_data = filtered[hist_mask]
pred_data = filtered[pred_mask]

# If historical and predicted overlap (rare), ensure plotting order
fig = go.Figure()

# Historical
if not hist_data.empty:
    fig.add_trace(go.Scatter(
        x=hist_data['Date'],
        y=hist_data['USDINR'],
        mode='lines+markers',
        name='Historical',
        line=dict(color='#0077b6', width=1),    # thin blue
        marker=dict(size=6),
        hovertemplate='<b>%{x|%d %b %Y}</b><br>1 USD = %{y:.4f} INR<extra></extra>'
    ))

# Predicted
if not pred_data.empty:
    fig.add_trace(go.Scatter(
        x=pred_data['Date'],
        y=pred_data['USDINR'],
        mode='lines+markers',
        name='Predicted',
        line=dict(color='red', width=1, dash='dash'),  # thin red dashed
        marker=dict(size=6),
        hovertemplate='<b>%{x|%d %b %Y}</b><br>1 USD = %{y:.4f} INR<extra></extra>'
    ))

# highlight forecast region if available
if pd.notna(forecast_start) and pd.notna(forecast_end):
    fig.add_vrect(x0=forecast_start, x1=forecast_end,
                  fillcolor="rgba(255,0,0,0.06)", line_width=0, layer="below")

# layout tweaks: minimal, light background, unified hover, dd mm yyyy format in hover already
fig.update_layout(
    xaxis_title="Date",
    yaxis_title="USD to INR",
    plot_bgcolor="#f4f6fb",
    paper_bgcolor="#e8eef7",
    font=dict(color="#003366"),
    hovermode='x unified',
    title=dict(text="USD-INR Exchange Rate (Historical + Predicted)", x=0.01),
    legend=dict(bgcolor="#e8eef7", bordercolor="#b0c4de", borderwidth=1),
    hoverlabel=dict(bgcolor="white", font_size=12)
)

# make x-axis ticks sensible (rotate if crowded)
fig.update_xaxes(tickformat="%d %b %Y", tickangle=-45, nticks=8)

st.plotly_chart(fig, use_container_width=True)
