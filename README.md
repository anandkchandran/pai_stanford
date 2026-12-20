# Probabilistic Buy/Sell Signal Model for Indian Equities (NSE)

## Overview
This project implements a supervised, probabilistic machine learning pipeline to forecast next-day directional price movement (**Buy** vs. **Sell**) for Indian stocks listed on the National Stock Exchange (NSE). Rather than relying on rigid rule-based thresholds or outputting hard binary guesses, the model generates calibrated probability scores (`P(Buy)` and `P(Sell)`) from a rolling **20-candle Daily chart window**, allowing low-conviction, noisy market days to be filtered out via confidence thresholding.

*Disclaimer: This project is strictly for academic, educational, and systematic backtesting purposes and does not constitute financial or investment advice.*

---

## Key Features & Methodology

### 1. Data Sourcing & Strict Out-of-Sample Split
- **Source:** Historical Daily (`1d`) OHLCV data fetched via Yahoo Finance (`yfinance`) using `.NS` NSE tickers alongside the **NIFTY 50 Index (`^NSEI`)** as a macro market benchmark.
- **Training Universe (15 NIFTY Large-Cap Stocks):** `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `INFY.NS`, `BHARTIARTL.NS`, `ITC.NS`, `SBIN.NS`, `LT.NS`, `BAJFINANCE.NS`, `HINDUNILVR.NS`, `TATACONSUM.NS`, `SUNPHARMA.NS`, `TITAN.NS`, `M&M.NS`.
- **Temporal + Cross-Sectional Validation:**
  - **Training Window:** `2021-01-01` to `2025-06-30` (15 NIFTY large-cap stocks).
  - **Unseen Test Window:** `2025-08-01` to `2026-12-20` (tested on completely unseen NSE tickers with a 45-day indicator warm-up buffer to prevent cold-start NaNs without data leakage).

### 2. 20-Candle Normalized Feature Engineering (9 Features)
All technical indicators are normalized into price-invariant ratios or percentages so a single model generalizes across stocks regardless of share price:

| Feature Name | Technical Indicator | Financial Intuition |
| :--- | :--- | :--- |
| `Dist_SMA20` | 20-Day Simple Moving Average | Percentage distance of Close from the 20-day SMA (mean-reversion overextension). |
| `Ret_3d` | 3-Day Price Return | Captures short-term multi-day pullbacks or momentum bursts. |
| `BB_Pos_20` | 20-Day Bollinger Bands (2 SD) | Relative position inside the bands (`0.0` = lower band, `1.0` = upper band). |
| `RSI_14` | 14-Day Relative Strength Index | Measures internal momentum and overbought/oversold conditions within the 20-candle window. |
| `MACD_Hist_Norm` | MACD Histogram (12, 26, 9) | MACD histogram divided by Close price for cross-stock scale invariance. |
| `Vol_Ratio_20` | 20-Day Relative Volume | Current session volume divided by the 20-day rolling average volume. |
| `Range_Pos_20` | 20-Day High/Low Channel | Position of Close within the 20-day High–Low trading range (`0.0` to `1.0`). |
| `NIFTY_Ret_5d` | NIFTY 50 5-Day Return (`^NSEI`) | Captures broader Indian market tailwinds or headwinds (systematic beta). |
| `NIFTY_Dist_SMA20` | NIFTY 50 20-Day SMA Distance | Measures whether the benchmark index itself is overextended. |

### 3. Target Labeling (Option A)
- **`1` (Buy):** Next trading day's Close is strictly greater than today's Close (`Close[t+1] > Close[t]`).
- **`0` (Sell):** Next trading day's Close is less than or equal to today's Close.

### 4. Model Architecture & Bias Mitigation
- **Pipeline:** `StandardScaler()` + L2-regularized `LogisticRegression(alpha=2.0, class_weight="balanced", random_state=42)`.
- **Why `class_weight="balanced"`?** Eliminates historical bull-market drift in Indian equities so the model predicts `BUY` and `SELL` signals in balanced proportions (~50/50 split) rather than defaulting to bullish guesses.
- **Model Persistence:** Serialized to `upgraded_nifty_model.joblib` via `joblib` so unseen datasets and live 20-candle charts can be scored without retraining.

---

## Model Valuation & Key Findings

Evaluated strictly out-of-sample on **8 unseen NSE stocks** (`MRF.NS`, `RRKABEL.NS`, `SPIC.NS`, `TVSELECT.NS`, `ABB.NS`, `BLUEDART.NS`, `CIPLA.NS`, `SUNTV.NS`) across **2,720 unseen trading days** (`2025-08-01` to `2026-12-20`):

- **Balanced Predictions:** Predicted **SELL 46.6%** (`1,268` days) and **BUY 53.4%** (`1,452` days), successfully removing bull-market bias.
- **All-Days Baseline Accuracy (50% Cutoff):** `50.48%` (`ROC-AUC = 0.5067`), reflecting expected single-day market noise when forced to trade every session.
- **Confidence Threshold Filtering:** Filtering out low-conviction signals (`50%–54%` probabilities) steadily improves execution win rate from **50.48%** up to **~57.5%** at the **62% confidence cutoff**.
- **Learned Strategy (Feature Weights):** The model combines **mean-reversion** (penalizing overextension above the 20-day SMA via `Dist_SMA20 = -0.15` and `RSI_14 = -0.06`) with **momentum confirmation** (rewarding strength near the top of the 20-day range via `Range_Pos_20 = +0.15` and `MACD_Hist_Norm = +0.07`).

---

## Notebook Structure & Usage

### Prerequisites
Install the required Python packages (tested on Python 3.10+ / macOS):
```bash
pip install yfinance pandas numpy scikit-learn joblib matplotlib seaborn jupyter
```

### Execution Flow in the Notebook
1. **Imports & Setup (Cell 1):** Loads `yfinance`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, and `seaborn`.
2. **Feature Engineering (`build_upgraded_features`, Cell 2):** Computes the 7 stock-level normalized indicators, joins the 2 `^NSEI` market regime indicators, and generates next-day targets.
3. **4-Panel Valuation Plotter (`plot_model_performance`, Cell 3):** Generates and saves `upgraded_logreg_valuation.png` containing:
   - Balanced Confusion Matrix Heatmap
   - Out-of-Sample ROC Curve
   - Win Rate / Efficiency vs. Confidence Cutoff Curve
   - Standardized Log-Odds Indicator Weights Bar Chart
4. **Model Training (`train_model`, Cells 4 & 6):** Clears old `.joblib` artifacts, trains the pipeline on 15 NIFTY large-caps (`2021-01-01` to `2025-06-30`), and saves `upgraded_nifty_model.joblib`.
5. **Temporal & Cross-Sectional Testing (`testModel`, Cells 5, 7 & 8):** Evaluates the saved model on unseen tickers over future dates (`2025-08-01` to `2026-12-20`), prints accuracy, ROC-AUC, Brier Score, Confusion Matrix, and confidence threshold sweeps.

---

## Limitations & Future Improvements
- **Large-Cap vs. Mid/Small-Cap Domain Shift:** Training on NIFTY 50 mega-caps and testing on smaller/more volatile stocks introduces tail variance at extreme probability cutoffs (`>= 63%`). Training sector- or market-cap-specific models can improve tail stability.
- **Multi-Day Swing Horizon:** Extending the target label from next-day (`shift(-1)`) to a 3-day or 5-day horizon (`shift(-5)`) reduces overnight news noise.
- **Transaction Costs:** Production deployment in India must incorporate NSE/BSE friction costs (STT, stamp duty, brokerage, GST, and slippage).
