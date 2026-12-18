# Stock Return Predictor

A machine-learning-based Streamlit application for exploring estimated
next-period returns across selected financial-market instruments.

The application retrieves daily market data from the Twelve Data API,
engineers return-based and technical features, compares trained models
within the selected asset category, and displays an estimated next price
alongside a zero-return baseline.

> **Disclaimer:** This project is for educational and experimental
> purposes only. Model outputs are estimates, not financial advice or
> reliable trading signals. Cross-instrument predictions are especially
> uncertain because a model trained on one instrument is applied to
> another.

## Features

-   Search instruments from supported Twelve Data asset catalogues.
-   Select US stocks, cryptocurrencies, forex, or commodities.
-   Retrieve daily historical market data through Twelve Data.
-   Generate 12 model input features.
-   Compare trained models available within the selected category.
-   Select the candidate with the lowest MAE on a recent chronological
    validation window.
-   Display predicted return, estimated next price, selected model, and
    validation results.
-   Compare the selected model against a zero-return baseline.

## Technology Stack

-   Python
-   Streamlit
-   Pandas and NumPy
-   scikit-learn
-   Joblib
-   Requests
-   python-dotenv
-   Twelve Data API

## Trained Models

  Asset category   Trained model instruments
  ---------------- ---------------------------
  US stocks        AAPL, MSFT, NVDA
  Cryptocurrency   BTC/USD, ETH/USD
  Forex            EUR/USD, GBP/USD
  Commodities      XAU/USD

For example, when a user selects XAG/USD, the application can compare
the available commodity model, XAU/USD, against the selected
instrument's recent historical data.

**Important:** These are cross-instrument experiments. A lower
validation MAE among available candidates does not prove that the
selected model will accurately predict future returns.

## Features Used

The prediction engine uses these 12 features:

1.  `Daily_Return`
2.  `Return_Lag_1`
3.  `Return_Lag_2`
4.  `Return_Lag_5`
5.  `MA_5_Ratio`
6.  `MA_10_Ratio`
7.  `MA_20_Ratio`
8.  `Volatility_5`
9.  `Volatility_10`
10. `Momentum_5`
11. `Momentum_10`
12. `Daily_Range`

The training target is `Next_Period_Return`, calculated as the next
period's closing price divided by the current closing price, minus one.

## Project Structure

``` text
Stock Return Predictor/
├── app.py
├── app_redesigned.py
├── prediction_engine.py
├── data_loader.py
├── config.py
├── models/
│   ├── AAPL_model.joblib
│   ├── MSFT_model.joblib
│   ├── NVDA_model.joblib
│   ├── BTC_USD_model.joblib
│   ├── ETH_USD_model.joblib
│   ├── EUR_USD_model.joblib
│   ├── GBP_USD_model.joblib
│   └── XAU_USD_model.joblib
├── data/
├── reports/
├── .env.example
├── .gitignore
└── README.md
```

Your local project may contain additional scripts and subfolders for
data collection, cleaning, feature engineering, model comparison,
tuning, and validation.

## Setup and Installation

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR-USERNAME/Stock-Return-Predictor.git
cd Stock-Return-Predictor
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment

Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

If a `requirements.txt` file is included:

``` bash
pip install -r requirements.txt
```

Otherwise, install the main application dependencies:

``` bash
pip install streamlit pandas numpy scikit-learn joblib requests python-dotenv
```

### 4. Configure the Twelve Data API key

Create a `.env` file in the project root:

``` env
TWELVE_DATA_API_KEY=your_twelve_data_api_key
```

Create an API key through the Twelve Data website.

Never commit or publish your `.env` file. Include an `.env.example` file
with a placeholder instead:

``` env
TWELVE_DATA_API_KEY=your_api_key_here
```

### 5. Run the application

For the redesigned Streamlit interface:

``` bash
streamlit run app_redesigned.py
```

For the original interface, if you use it:

``` bash
streamlit run app.py
```

## How Model Selection Works

1.  The user selects an asset category and searches for an instrument.
2.  The application fetches daily historical data for that instrument.
3.  The prediction engine calculates the 12 configured features.
4.  It creates a recent chronological validation window from rows with
    known next-period returns.
5.  Each available trained model in the selected category predicts
    returns for that window.
6.  Mean Absolute Error (MAE) is calculated for each candidate. The
    candidate with the lowest MAE is selected.
7.  The selected model predicts the next-period return using the latest
    feature row.
8.  The application calculates an estimated next price and compares the
    model with a zero-return baseline.

The zero-return baseline assumes a 0% next-period return, so its
estimated next price equals the current price.

## Important Limitations

-   Historical data availability depends on Twelve Data, the instrument
    symbol, API access, and plan limits.
-   An instrument appearing in a searchable catalogue does not guarantee
    that its historical time-series data is available.
-   The trained model catalogue is currently limited to the instruments
    listed above.
-   Applying a model trained on one instrument to another is a
    cross-instrument experiment and may not generalize.
-   Selecting the lowest MAE from candidates on the same recent
    validation window is a model-selection procedure, not an independent
    final performance test. The selected score may be optimistic.
-   Earlier walk-forward validation in this project found that the
    tested machine-learning models did not consistently outperform a
    zero-return baseline across the evaluated instruments.
-   Market conditions change, and historical patterns may not persist.
-   The application does not execute trades or provide investment
    recommendations.

## Security

-   Store API keys in `.env`.
-   Ensure `.env` is listed in `.gitignore`.
-   Do not hard-code API keys or include them in screenshots, source
    files, or commits.
-   If a key is exposed, revoke or regenerate it with the API provider.

## Future Improvements

-   Expand and validate the trained model catalogue.
-   Add stronger out-of-sample and walk-forward evaluation for
    cross-instrument predictions.
-   Improve API error handling and instrument-specific data availability
    checks.
-   Add automated tests for feature generation and model selection.
-   Track model performance over time.

## Author

Developed as a machine-learning project exploring financial time-series
data, model evaluation, and interactive application development.
