---
title: Tesla Stock Price Prediction
emoji: 🚗
colorFrom: red
colorTo: gray
sdk: streamlit
sdk_version: 1.31.0
app_file: app.py
pinned: false
license: mit
---

# Tesla ($TSLA$) Stock Price Analysis & Forecasting

This interactive dashboard provides a deep dive into Tesla's market performance using a hybrid approach of statistical analysis and machine learning. 

## 🎯 Project Goals
The aim of this project is to filter through market volatility to identify long-term momentum trends. It compares traditional time-series models with modern deep learning architectures.

## 🛠️ Technical Stack
- **Dashboard:** [Streamlit](https://streamlit.io/)
- **Data Engine:** [yfinance](https://pypi.org/project/yfinance/) (Live data fetching)
- **Forecasting Models:** - **Prophet:** For business trend and seasonality identification.
  - **SARIMA:** For statistical rigor in seasonal data.
  - **LSTM:** (Neural Network) For capturing non-linear price patterns.
- **Visualization:** [Plotly Express](https://plotly.com/python/plotly-express/) (Interactive charts)

## 📊 Business Insights
- **Key Metric:** MAPE (Mean Absolute Percentage Error) is used to validate model reliability.
- **Volatility Filtering:** Utilizing **Seasonal Decomposition** to separate daily "noise" from the structural growth trend of the asset.
- **Cycle Identification:** Detecting weekly and yearly trading rhythms to assist in strategic decision-making.

## 🚀 How to Run Locally
1. Clone this space:
   ```bash
   git clone [https://huggingface.co/spaces/basaktamer/tesla-stock-prediction](https://huggingface.co/spaces/basaktamer/tesla-stock-prediction)