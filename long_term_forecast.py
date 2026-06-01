#!/usr/bin/env python3
"""
Long-Term 1-Year Stock Price Forecaster.

Uses weekly macro-economic data (SPY, Treasury yields, VIX) and momentum
features with a Gradient Boosting Machine to predict 52-week forward returns.

Disclaimer:
    This project is a hobby / educational exercise. It is NOT financial advice.
    Do not use this tool to make real investment decisions.
"""

import argparse
import warnings
from datetime import date
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import yfinance as yf

warnings.filterwarnings('ignore')

__all__ = [
    "fetch_long_term_data",
    "train_long_term_model",
]

# MACRO DATA ACQUISITION & FEATURE ENG.
def fetch_long_term_data(ticker_symbol, start_date, end_date):
    """
    Fetches weekly data for the target stock along with macroeconomic proxies.
    Engineers long-term momentum and fundamental-proxy features.
    """
    print(f"[{ticker_symbol}] Fetching weekly data & Macro proxies...")

    # Safely fetch individual tickers using yf.download to avoid index issues
    def get_weekly_close(tkr):
        data = yf.download(tkr, start=start_date, end=end_date, progress=False)
        if data.empty:
            return pd.Series(dtype=float)
        # Resample daily to weekly, taking the last available price of the week
        # Squeeze in case it returns a DataFrame with one column
        close_series = data['Close'].squeeze()
        return close_series.resample('W').last()

    df = pd.DataFrame()
    df['Close'] = get_weekly_close(ticker_symbol)
    df['SPY_Close'] = get_weekly_close('SPY')
    df['Treasury_10Y'] = get_weekly_close('^TNX') # 10-Year Treasury Yield
    df['VIX'] = get_weekly_close('^VIX')          # Market Volatility Index

    if df['Close'].isna().all():
        raise ValueError(f"Failed to retrieve data for {ticker_symbol}.")

    print(f"Data lengths: {ticker_symbol}: {len(df['Close'].dropna())}, SPY: {len(df['SPY_Close'].dropna())}, TNX: {len(df['Treasury_10Y'].dropna())}, VIX: {len(df['VIX'].dropna())}")

    # Forward fill any missing weeks (e.g. holiday weeks for certain assets)
    df.ffill(inplace=True)
    df.dropna(inplace=True)

    print(f"[{ticker_symbol}] Engineering Long-Term Macro & Momentum Features...")

    # Momentum Features (Weekly)
    df['Return_13W'] = df['Close'].pct_change(13)  # ~3 months (1 Quarter)
    df['Return_26W'] = df['Close'].pct_change(26)  # ~6 months
    df['Return_52W'] = df['Close'].pct_change(52)  # ~1 year

    # Market Relative Features
    df['SPY_Return_52W'] = df['SPY_Close'].pct_change(52)
    df['Relative_Strength_1Y'] = df['Return_52W'] - df['SPY_Return_52W']

    # Macro Trends
    df['Treasury_Trend_13W'] = df['Treasury_10Y'].diff(13) # Change in interest rates
    df['VIX_Trend_13W'] = df['VIX'].diff(13)

    # Distance from 52-week High/Low
    rolling_max_52 = df['Close'].rolling(52).max()
    rolling_min_52 = df['Close'].rolling(52).min()
    df['Dist_From_52W_High'] = (df['Close'] / rolling_max_52) - 1
    df['Dist_From_52W_Low'] = (df['Close'] / rolling_min_52) - 1

    # --- DIRECT FORECAST TARGET ---
    # We want to predict the price exactly 52 weeks (1 year) from a given row.
    # Therefore, the target for row 'i' is the return from row 'i' to row 'i+52'
    df['Target_1Y_Return'] = (df['Close'].shift(-52) / df['Close']) - 1

    # Drop rows where we don't have enough historical data to calculate the 52W features
    df.dropna(subset=['Return_52W', 'SPY_Return_52W', 'Dist_From_52W_High'], inplace=True)

    if len(df) < 52:
        raise ValueError("CRITICAL: Not enough data to train a long-term model. Please use a --start-date at least 3-5 years in the past (e.g., 2010-01-01).")

    return df

# GRADIENT BOOSTING MACHINE MODEL
def train_long_term_model(df, ticker):
    print(f"\n[{ticker}] Initializing Gradient Boosting Machine for Direct Macro Forecasting...")

    # The features used to make the 1-year prediction
    features = [
        'Return_13W', 'Return_26W', 'Return_52W',
        'SPY_Return_52W', 'Relative_Strength_1Y',
        'Treasury_10Y', 'Treasury_Trend_13W',
        'VIX', 'VIX_Trend_13W',
        'Dist_From_52W_High', 'Dist_From_52W_Low'
    ]

    # Separate data into training vs live prediction data
    # "Trainable" data = rows where 1 year has already passed, so we know the actual 1Y future return
    # "Live" data = the most recent 52 weeks, where the 1-year future hasn't happened yet!
    trainable_data = df.dropna(subset=['Target_1Y_Return'])
    live_data = df[df['Target_1Y_Return'].isna()]

    # Temporal Split for out-of-sample testing (85/15)
    split_idx = int(len(trainable_data) * 0.85)
    train_df = trainable_data.iloc[:split_idx]
    test_df = trainable_data.iloc[split_idx:]

    X_train = train_df[features]
    y_train = train_df['Target_1Y_Return']
    X_test = test_df[features]
    y_test = test_df['Target_1Y_Return']

    # Model: Gradient Boosting is robust for non-linear tabular macro data
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42
    )

    print("Training model on historical multi-year cycles...")
    model.fit(X_train, y_train)

    # Evaluate Out-of-Sample
    test_preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_preds)
    r2 = r2_score(y_test, test_preds)

    print(f"\n==================================================")
    print("LONG-TERM MODEL VALIDATION (Out-of-Sample)")
    print("==================================================")
    print(f"  MAE (1Y Return Variance): {mae:.2%}")
    print(f"  R-Squared:                {r2:.4f}")

    # Predict the FUTURE (1 Year from today)
    # We use the VERY LAST row of our live data to predict 1 year from now
    current_features = live_data.iloc[-1:][features]
    predicted_1y_return = model.predict(current_features)[0]

    current_price = df['Close'].iloc[-1]
    predicted_price = current_price * (1 + predicted_1y_return)

    # Feature Importance Extraction
    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)

    return model, importances, test_df, test_preds, predicted_1y_return, predicted_price, current_price

# EXECUTION & VISUALIZATION
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Long-Term 1-Year Stock Price Forecaster')
    parser.add_argument('--ticker', '-t', type=str, required=True, help='Stock ticker (e.g. NVDA)')
    # Default start date is far back to get enough multi-year macro cycles
    parser.add_argument('--start-date', '-s', type=str, default='2010-01-01', help='Start date (YYYY-MM-DD)')
    args = parser.parse_args()

    TICKER = args.ticker.upper()
    START_DATE = args.start_date
    END_DATE = date.today().isoformat()

    print(f"\n--- LONG-TERM MACRO FORECAST PIPELINE ({TICKER}) ---")

    df = fetch_long_term_data(TICKER, START_DATE, END_DATE)

    results = train_long_term_model(df, TICKER)
    model, importances, test_df, test_preds, pred_return, pred_price, current_price = results

    print(f"\n==================================================")
    print("UNIFIED QUANTITATIVE STRATEGY: 1-YEAR MACRO TARGET")
    print("==================================================")
    print(f"Current Market Data Point: ${current_price:.2f}")

    sentiment = "Bullish" if pred_return > 0 else "Bearish"
    color_code = "\033[92m" if pred_return > 0 else "\033[91m"
    reset_code = "\033[0m"

    print(f"1-Year ML Forecast:        {color_code}${pred_price:.2f} ({pred_return:+.2%}){reset_code}")
    print(f"Macro Bias Implication:    {sentiment} Trajectory")
    print("==================================================\n")

    # ---- VISUALIZATION DASHBOARD ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'{TICKER} — 1-Year Long-Term Macro Forecast', fontsize=16, fontweight='bold')

    # Panel 1: Out-of-Sample Predictions vs Actuals
    ax1 = axes[0]
    ax1.plot(test_df.index, test_df['Target_1Y_Return'], label='Actual 1Y Return', color='#3498db')
    ax1.plot(test_df.index, test_preds, label='GBM Predicted Return', color='#e74c3c', linestyle='--')
    ax1.set_title('Out-of-Sample Model Testing (Past Unseen Data)', fontweight='bold')
    ax1.set_ylabel('1-Year Forward Return (1.0 = 100%)')
    ax1.axhline(0, color='black', linewidth=1, alpha=0.5)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel 2: Feature Importances
    ax2 = axes[1]
    importances.plot(kind='barh', ax=ax2, color='#2ecc71', edgecolor='black')
    ax2.set_title('Macro/Momentum Feature Drivers', fontweight='bold')
    ax2.set_xlabel('Relative Importance (Tree Weight)')
    ax2.invert_yaxis() # Highest importance at the top
    ax2.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.show()
