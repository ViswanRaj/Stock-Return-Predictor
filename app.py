import os
import requests
import pandas as pd
import streamlit as st

from dotenv import load_dotenv

from data_loader import fetch_stock_data
from prediction_engine import predict_next_period


# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Stock Return Predictor",
    page_icon="📈",
    layout="wide"
)

load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")

BASE_URL = "https://api.twelvedata.com"


# ==================================================
# SUPPORTED MODEL SYMBOLS
# ==================================================

SUPPORTED_MODEL_SYMBOLS = {
    "AAPL",
    "MSFT",
    "NVDA",
    "BTC/USD",
    "ETH/USD",
    "EUR/USD",
    "GBP/USD",
    "XAU/USD"
}


# ==================================================
# ASSET CATEGORY CONFIGURATION
# ==================================================

ASSET_CATEGORIES = {
    "US Stocks": "stocks",
    "Cryptocurrency": "cryptocurrencies",
    "Forex": "forex_pairs",
    "Commodities": "commodities"
}


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .sub-title {
        font-size: 16px;
        color: #9CA3AF;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    .info-card {
        padding: 18px;
        border-radius: 12px;
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
    }

    .warning-card {
        padding: 15px;
        border-radius: 10px;
        background-color: rgba(255, 165, 0, 0.10);
        border: 1px solid rgba(255, 165, 0, 0.4);
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# LOAD ASSET CATALOG
# ==================================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_asset_catalog(category, api_key):

    endpoint = ASSET_CATEGORIES[category]

    url = f"{BASE_URL}/{endpoint}"

    params = {
        "apikey": api_key
    }

    # Restrict stocks to United States
    if category == "US Stocks":

        params["country"] = "United States"

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if "data" not in data:

        raise ValueError(
            data.get(
                "message",
                "Could not retrieve asset catalog."
            )
        )

    return data["data"]


# ==================================================
# ASSET DISPLAY NAME
# ==================================================

def get_asset_label(asset, category):

    symbol = asset.get("symbol", "")

    if category == "US Stocks":

        name = asset.get("name", "Unknown Company")

        exchange = asset.get("exchange", "Unknown Exchange")

        return f"{symbol} — {name} ({exchange})"

    elif category == "Cryptocurrency":

        base = asset.get("currency_base", "")

        quote = asset.get("currency_quote", "")

        return f"{symbol} — {base} / {quote}"

    elif category == "Forex":

        base = asset.get("currency_base", "")

        quote = asset.get("currency_quote", "")

        group = asset.get("currency_group", "")

        return f"{symbol} — {base} / {quote} ({group})"

    elif category == "Commodities":

        name = asset.get("name", "Unknown Commodity")

        commodity_type = asset.get("category", "")

        return f"{symbol} — {name} ({commodity_type})"

    return symbol


# ==================================================
# SEARCH ASSETS
# ==================================================

def search_assets(assets, query, category):

    query = query.strip().lower()

    if not query:

        return []

    matches = []

    for asset in assets:

        symbol = asset.get("symbol", "")

        label = get_asset_label(
            asset,
            category
        )

        searchable_text = (
            symbol + " " + label
        ).lower()

        if query in searchable_text:

            matches.append(asset)

    # Prioritize symbols beginning with the query
    matches.sort(
        key=lambda asset: (
            not asset.get("symbol", "").lower().startswith(query),
            asset.get("symbol", "")
        )
    )

    # Limit suggestions for better performance
    return matches[:30]


# ==================================================
# LOAD HISTORICAL DATA FOR CHART
# ==================================================

@st.cache_data(ttl=900, show_spinner=False)
def load_chart_data(symbol):

    return fetch_stock_data(
        symbol,
        outputsize=500
    )


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">📈 Stock Return Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="sub-title">
    Machine Learning Based Next-Period Return Prediction
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# ASSET SELECTION
# ==================================================

st.markdown(
    '<div class="section-title">Select Your Instrument</div>',
    unsafe_allow_html=True
)

category = st.selectbox(
    "Choose Asset Category",
    options=list(ASSET_CATEGORIES.keys())
)


# ==================================================
# CHECK API KEY
# ==================================================

if not API_KEY:

    st.error(
        "Twelve Data API key not found. "
        "Please check your .env file."
    )

    st.stop()


# ==================================================
# LOAD SELECTED CATEGORY ASSETS
# ==================================================

try:

    with st.spinner("Loading available instruments..."):

        assets = load_asset_catalog(
            category,
            API_KEY
        )

except Exception as error:

    st.error(
        f"Unable to load asset catalog: {error}"
    )

    st.stop()


st.success(
    f"{len(assets):,} instruments loaded in {category}."
)


# ==================================================
# SEARCH INPUT
# ==================================================

st.markdown(
    '<div class="section-title">Search Instrument</div>',
    unsafe_allow_html=True
)

search_query = st.text_input(
    "Search by ticker or instrument name",
    placeholder="Example: TSLA, Tesla, Bitcoin, EUR/USD",
    key="asset_search"
)


selected_asset = None


# ==================================================
# DISPLAY SEARCH SUGGESTIONS
# ==================================================

if search_query.strip():

    matching_assets = search_assets(
        assets,
        search_query,
        category
    )

    if matching_assets:

        labels = {
            get_asset_label(asset, category): asset
            for asset in matching_assets
        }

        selected_label = st.selectbox(
            "Matching Instruments",
            options=list(labels.keys())
        )

        selected_asset = labels[selected_label]

    else:

        st.warning(
            "No matching instruments found. "
            "Try another ticker or company name."
        )

else:

    st.info(
        "Start typing to search available instruments."
    )


# ==================================================
# SELECTED INSTRUMENT DETAILS
# ==================================================

if selected_asset:

    selected_symbol = selected_asset["symbol"]

    st.markdown(
        '<div class="section-title">Selected Instrument</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Ticker",
            selected_symbol
        )

    with col2:

        if category == "US Stocks":

            exchange = selected_asset.get(
                "exchange",
                "N/A"
            )

            st.metric(
                "Exchange",
                exchange
            )

        elif category == "Commodities":

            st.metric(
                "Category",
                selected_asset.get("category", "N/A")
            )

        else:

            st.metric(
                "Asset Category",
                category
            )

    with col3:

        currency = selected_asset.get(
            "currency",
            selected_asset.get("currency_quote", "N/A")
        )

        st.metric(
            "Currency",
            currency
        )


# ==================================================
# GENERATE PREDICTION
# ==================================================

st.divider()

if selected_asset:

    predict_button = st.button(
        "🚀 Generate Prediction",
        use_container_width=True,
        type="primary"
    )

    if predict_button:

        selected_symbol = selected_asset["symbol"]

        # Only known non-stock instruments have
        # individually trained models at present.
        #
        # New US stocks use the AAPL model.
        if (
            category != "US Stocks"
            and selected_symbol not in SUPPORTED_MODEL_SYMBOLS
        ):

            st.error(
                "A prediction model is not currently available "
                "for this instrument. Search works, but a compatible "
                "trained model has not been configured yet."
            )

            st.stop()

        try:

            with st.spinner(
                f"Generating prediction for {selected_symbol}..."
            ):

                result = predict_next_period(
                    selected_symbol
                )

            st.success(
                "Prediction generated successfully!"
            )

            # ======================================
            # PREDICTION RESULTS
            # ======================================

            st.markdown(
                '<div class="section-title">Prediction Dashboard</div>',
                unsafe_allow_html=True
            )

            st.caption(
                f"Latest market data: {result['latest_date']}"
            )

            st.caption(
                f"Prediction model: {result['model_name']}"
            )

            # ======================================
            # METRIC CARDS
            # ======================================

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Current Price",
                    f"{result['current_price']:.4f} {currency}"
                )

            with col2:

                st.metric(
                    "Predicted Return",
                    f"{result['predicted_return_percentage']:.4f}%"
                )

            with col3:

                st.metric(
                    "Estimated Next Price",
                    f"{result['predicted_price']:.4f} {currency}"
                )

            # ======================================
            # DIRECTION
            # ======================================

            st.markdown(
                '<div class="section-title">Predicted Direction</div>',
                unsafe_allow_html=True
            )

            if result["predicted_direction"] == "UP":

                st.success("📈 Predicted Direction: UP")

            elif result["predicted_direction"] == "DOWN":

                st.error("📉 Predicted Direction: DOWN")

            else:

                st.info("Predicted Direction: UNCHANGED")

            # ======================================
            # MODEL INFORMATION
            # ======================================

            st.markdown(
                '<div class="section-title">Model Information</div>',
                unsafe_allow_html=True
            )

            model_col1, model_col2 = st.columns(2)

            with model_col1:

                st.write(
                    f"**Selected Instrument:** {selected_symbol}"
                )

                st.write(
                    f"**Model Training Instrument:** "
                    f"{result['model_symbol']}"
                )

            with model_col2:

                st.write(
                    f"**Algorithm:** {result['model_name']}"
                )

                if result["cross_instrument"]:

                    st.warning(
                        "Cross-instrument prediction: "
                        "The selected model was trained on another "
                        "instrument. This prediction has not been "
                        "validated for the selected asset."
                    )

                else:

                    st.success(
                        "Using an individually trained model."
                    )

            # ======================================
            # BASELINE COMPARISON
            # ======================================

            st.markdown(
                '<div class="section-title">Zero-Return Baseline</div>',
                unsafe_allow_html=True
            )

            baseline_col1, baseline_col2 = st.columns(2)

            with baseline_col1:

                st.metric(
                    "Baseline Return",
                    "0.00%"
                )

            with baseline_col2:

                st.metric(
                    "Baseline Price",
                    f"{result['baseline_price']:.4f} {currency}"
                )

            # ======================================
            # HISTORICAL PRICE CHART
            # ======================================

            st.markdown(
                '<div class="section-title">Historical Price Chart</div>',
                unsafe_allow_html=True
            )

            with st.spinner("Loading historical price chart..."):

                history = load_chart_data(
                    selected_symbol
                )

            if history is not None and not history.empty:

                chart_data = history[
                    ["datetime", "close"]
                ].copy()

                chart_data["datetime"] = pd.to_datetime(
                    chart_data["datetime"]
                )

                chart_data = chart_data.set_index(
                    "datetime"
                )

                st.line_chart(
                    chart_data["close"],
                    use_container_width=True
                )

            else:

                st.warning(
                    "Historical chart data is unavailable."
                )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ==================================================
# DISCLAIMER
# ==================================================

st.divider()

st.markdown(
    """
    ### Disclaimer

    This application is an educational machine learning project.

    Predictions are generated using historical market data and
    trained machine learning models.

    Financial markets are inherently uncertain. Predictions are
    estimates and should not be considered financial advice.
    """
)