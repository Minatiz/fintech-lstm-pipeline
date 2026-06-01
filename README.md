# 📈 Fintech LSTM Pipeline

**Stock valuation and price prediction combining DCF analysis, technical indicators, and LSTM deep learning.**

> ⚠️ **Disclaimer**: This project is a **hobby / educational exercise**. It is **not** financial advice and should **not** be used to make real investment decisions. The authors are not financial advisors. Use at your own risk.

---

## Overview

A quantitative analysis pipeline that fuses three independent methodologies into a single report:

| Module | Method | Horizon |
|--------|--------|---------|
| **Fundamental** | Discounted Cash Flow (DCF) valuation | Intrinsic value anchor |
| **Short-Term ML** | PyTorch LSTM with custom Directional Huber Loss | Next-day (T+1) forecast |
| **Long-Term ML** | Gradient Boosting Machine on macro features | 1-year (52-week) forecast |

---

## Features

- **15 engineered technical indicators** — SMA, RSI, Bollinger Bands, MACD, ATR, OBV, ROC, and more
- **Stationary feature engineering** — converts absolute prices to relative percentages so the model generalizes beyond historical price ranges
- **Data-leak-proof pipeline** — scaler is fit on training data only; temporal train/val/test split
- **Custom loss function** — `DirectionalHuberLoss` combines Huber regression with a sign-penalty to improve directional accuracy
- **Early stopping & LR scheduling** — prevents overfitting with patience-based stopping and `ReduceLROnPlateau`
- **DCF intrinsic valuation** — projects free cash flow with configurable growth rates and WACC
- **Macro long-term forecaster** — weekly SPY, Treasury yields, VIX features fed into a Gradient Boosting model
- **Automated dashboard** — 4-panel matplotlib visualization (price/Bollinger, RSI, MACD, valuation comparison)
- **Structured output** — JSON summaries, CSV predictions, and PNG dashboards saved per run

---

## Dashboard Example

![Analysis Dashboard](docs/dashboard_example.png)

---

## Installation

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

**Requirements**: Python 3.10+

---

## Usage

### Short-Term Forecast (LSTM + DCF)

```bash
# Basic usage — uses data from 2020-01-01 to today
python lstm_short_term_forecast.py --ticker AMD

# Custom date range
python lstm_short_term_forecast.py --ticker NVDA --start-date 2019-01-01 --end-date 2025-12-31
```

### Long-Term Forecast (Gradient Boosting, 1-Year)

```bash
# Requires several years of history — defaults to 2010-01-01
python long_term_forecast.py --ticker NVDA

# Custom start date
python long_term_forecast.py --ticker AAPL --start-date 2012-01-01
```

### Output

Each run creates a timestamped directory under `data/`:

```
data/AMD_20260602_154419/
├── summary.json                # Key metrics & forecasts
├── predictions_vs_actuals.csv  # Test set predictions
├── technical_data.csv          # Full feature-engineered dataset
└── dashboard.png               # 4-panel analysis chart
```

---

## Project Structure

```
fintech-lstm-pipeline/
├── lstm_short_term_forecast.py # Core pipeline: data → features → DCF → LSTM → output
├── long_term_forecast.py    # Macro-driven 1-year GBM forecaster
├── requirements.txt         # Pinned dependencies
├── pyproject.toml           # Project metadata & tool config
├── .gitignore               # Excludes data/, caches, IDE files
├── docs/
│   └── dashboard_example.png
├── tests/
│   ├── conftest.py          # Shared test configuration
│   └── test_model.py        # Unit + integration tests
└── .github/
    └── workflows/
        └── test.yml         # CI — runs unit tests on push/PR
```

---

## Testing

```bash
# Run fast unit tests only (no network, no GPU)
pytest tests/ -v -m "not slow"

# Run everything including integration tests (fetches live data, trains model)
pytest tests/ -v
```

---

## Supported Tickers

The DCF module has pre-configured growth rates for these tickers, but **any valid Yahoo Finance ticker works** with the LSTM pipeline:

`NVDA` · `AMD` · `GOOGL` · `GOOG` · `AAPL` · `MSFT` · `META` · `AMZN`

Unlisted tickers default to a 7% growth rate for DCF calculations.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Yahoo Finance API                  │
└───────────────────┬─────────────────────────────────┘
                    │  OHLCV + Fundamentals
                    ▼
┌─────────────────────────────────────────────────────┐
│          Feature Engineering (15 indicators)        │
│   SMA · RSI · Bollinger · MACD · ATR · OBV · ROC   │
│        + Stationarity conversion (relative %)       │
└───────┬─────────────────────────────────┬───────────┘
        │                                 │
        ▼                                 ▼
┌───────────────────┐        ┌────────────────────────┐
│   DCF Valuation   │        │  LSTM Neural Network   │
│  (Intrinsic Val)  │        │  3-layer, 128 hidden   │
│                   │        │  DirectionalHuberLoss  │
│  FCF → Discount   │        │  Early Stop + LR Sched │
│  → Terminal Value  │        │  → T+1 Price Forecast  │
└───────┬───────────┘        └──────────┬─────────────┘
        │                               │
        ▼                               ▼
┌─────────────────────────────────────────────────────┐
│              Unified Target Synthesis               │
│         Dashboard · Metrics · JSON/CSV Output       │
└─────────────────────────────────────────────────────┘
```

---

## Metrics

The pipeline reports both **regression** and **directional classification** metrics:

| Category | Metric | Description |
|----------|--------|-------------|
| Regression | MAE | Mean Absolute Error ($) |
| Regression | RMSE | Root Mean Squared Error ($) |
| Regression | R² | Coefficient of determination |
| Regression | MAPE | Mean Absolute Percentage Error |
| Directional | Accuracy | Did the model predict up/down correctly? |
| Directional | Precision / Recall / F1 | Classification quality of direction calls |

---

## Future Work

- **Sentiment analysis integration** — Incorporate NLP-based market sentiment (news headlines, social media, earnings call transcripts) as an additional input feature. Exploring whether this benefits the LSTM short-term model, the GBM long-term model, or both
- **Transformer / attention-based architectures** — Experiment with temporal attention mechanisms as an alternative to LSTM for capturing long-range dependencies
- **Options flow & institutional data** — Add unusual options activity and 13F filing data as supplementary signals
- **Hyperparameter optimization** — Integrate Optuna or Ray Tune for automated hyperparameter search across sequence length, hidden dimensions, and learning rate schedules
- **Walk-forward validation** — Replace the static train/val/test split with expanding-window walk-forward backtesting for more realistic performance estimates
- **Live paper-trading mode** — Add a scheduler that runs predictions daily and logs performance against actual market close without placing real trades
