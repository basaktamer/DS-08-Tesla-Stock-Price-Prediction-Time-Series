import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.express as px
from prophet import Prophet
from statsmodels.tsa.seasonal import seasonal_decompose
import os

# 1. Page Configuration
st.set_page_config(page_title="Tesla Stock Analysis", page_icon="🚗", layout="wide")

# Professional Styling
st.markdown("""
    <style>
    .main { background-color: #f9f9f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 5px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

st.title("🚗 Tesla ($TSLA$) Stock Price Dashboard")
st.markdown("### Assignment: Specialize in Data Science")

# 2. Data Loading with Live Download & CSV Fallback
@st.cache_data(ttl=3600)
def get_data():
    # Attempt 1: Live Download from yfinance
    try:
        df = yf.download("TSLA", period="5y")
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.reset_index(inplace=True)
            df['Date'] = df['Date'].dt.tz_localize(None)
            return df, "Live Data (Yahoo Finance)"
    except Exception:
        pass # If live download fails, move to Attempt 2

    # Attempt 2: Local CSV Fallback
    csv_path = "tesla_stock_prices.csv"
    if os.path.exists(csv_path):
        try:
            # Using your specific CSV loading logic
            df_csv = pd.read_csv(csv_path, skiprows=3, 
                                 names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'])
            df_csv['Date'] = pd.to_datetime(df_csv['Date'])
            df_csv.dropna(inplace=True)
            return df_csv, "Local Backup (CSV File)"
        except Exception:
            return pd.DataFrame(), "No Data Available"
    
    return pd.DataFrame(), "No Data Available"

with st.spinner('Accessing data...'):
    df, data_source = get_data()

# --- SAFETY CHECK ---
if df.empty:
    st.error("⚠️ Data Error: Could not connect to Yahoo Finance AND 'tesla_stock_prices.csv' was not found. Please check your file names.")
    st.stop()
# --------------------

# 3. Metrics Row
col1, col2, col3 = st.columns(3)

latest_price = float(df['Close'].iloc[-1])
previous_price = float(df['Close'].iloc[-2])
price_change = latest_price - previous_price

col1.metric("Current Price", f"${latest_price:.2f}", f"{price_change:.2f}")
col2.metric("Data Source", data_source) # Shows if it's Live or CSV
col3.metric("Focus", "Time Series Analysis")

st.divider()

# 4. Interactive Sidebar
st.sidebar.title("🛠️ Analysis Controls")
forecast_days = st.sidebar.slider(
    "Prediction Horizon (Days):", 1, 252, 30,
    help="Predict up to 1 full trading year."
)

# 5. Dashboard Tabs
tab1, tab2, tab3 = st.tabs(["📊 Historical Trends", "🧬 Decomposition", "🔮 Prophet Forecast"])

with tab1:
    st.subheader("Tesla Price History")
    fig = px.line(df, x='Date', y='Close', template='plotly_white')
    fig.update_traces(line_color='#E31937')
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Time Series Decomposition")
    # Preparing data for Statsmodels
    temp_df = df.set_index('Date').asfreq('B').ffill()
    result = seasonal_decompose(temp_df['Close'], model='multiplicative', period=252)
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Trend Component**")
        st.line_chart(result.trend)
    with col_b:
        st.write("**Seasonal Cycle**")
        st.line_chart(result.seasonal)

with tab3:
    st.subheader(f"Prophet Model: {forecast_days}-Day Forecast")
    df_p = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
    
    with st.spinner('Processing Forecast...'):
        m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
        m.fit(df_p)
        future = m.make_future_dataframe(periods=forecast_days)
        forecast = m.predict(future)
    
    fig_f = px.line(forecast.tail(forecast_days + 90), x='ds', y='yhat', 
                    labels={'yhat': 'Predicted Price ($)', 'ds': 'Date'},
                    color_discrete_sequence=['#2ecc71'])
    st.plotly_chart(fig_f, use_container_width=True)
    st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(forecast_days))

# 6. Sidebar Insight
st.sidebar.markdown("---")
st.sidebar.write("**Assignment:** Specialize in Data Science")
st.sidebar.write("**Student:** Basak")