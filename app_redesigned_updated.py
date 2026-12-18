import os
import requests
import pandas as pd
import streamlit as st

from dotenv import load_dotenv

from data_loader import fetch_stock_data
from prediction_engine import predict_next_period


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Stock Return Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")
BASE_URL = "https://api.twelvedata.com"

ASSET_CATEGORIES = {
    "US Stocks": "stocks",
    "Cryptocurrency": "cryptocurrencies",
    "Forex": "forex_pairs",
    "Commodities": "commodities",
}


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    /* Overall application */
    .stApp {
        background: #101014;
        color: #F4F5F8;
    }

    [data-testid="stHeader"] {
        background: rgba(16, 16, 20, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #15151B;
        border-right: 1px solid #252530;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1600px;
    }

    /* Sidebar brand */
    .brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 8px 4px 25px 4px;
    }

    .brand-icon {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: #414BFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 23px;
    }

    .brand-name {
        color: #FFFFFF;
        font-size: 23px;
        font-weight: 750;
        letter-spacing: -0.8px;
    }

    .sidebar-caption {
        color: #858594;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin: 18px 0 8px 2px;
    }

    /* Main heading and top bar */
    .page-heading {
        color: #FFFFFF;
        font-size: 29px;
        line-height: 1.2;
        font-weight: 750;
        letter-spacing: -0.8px;
        margin: 0 0 5px 0;
    }

    .page-subheading {
        color: #9292A2;
        font-size: 13px;
        margin-bottom: 22px;
    }

    .top-strip {
        background: #17171E;
        border: 1px solid #282832;
        border-radius: 15px;
        padding: 15px 19px;
        margin-bottom: 18px;
    }

    .eyebrow {
        color: #9292A2;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 7px;
    }

    .selected-symbol {
        color: #FFFFFF;
        font-size: 22px;
        font-weight: 750;
    }

    .muted-text {
        color: #9292A2;
        font-size: 12px;
    }

    /* Metric cards */
    .metric-card {
        background: #17171E;
        border: 1px solid #292934;
        border-radius: 15px;
        padding: 18px 19px;
        min-height: 118px;
        margin-bottom: 12px;
    }

    .metric-label {
        color: #A0A0AE;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .metric-value {
        color: #F7F7FA;
        font-size: 25px;
        line-height: 1.15;
        font-weight: 750;
        overflow-wrap: anywhere;
    }

    .metric-subtext {
        color: #888897;
        font-size: 11px;
        margin-top: 8px;
    }

    .positive {
        color: #18D6A5 !important;
    }

    .negative {
        color: #FF4D59 !important;
    }

    .accent {
        color: #6872FF !important;
    }

    /* Content panels */
    .panel {
        background: #17171E;
        border: 1px solid #292934;
        border-radius: 15px;
        padding: 18px 19px;
        margin-bottom: 14px;
    }

    .panel-title {
        color: #F4F4F8;
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .panel-caption {
        color: #898998;
        font-size: 11px;
        margin-bottom: 12px;
    }

    .status-pill {
        display: inline-block;
        padding: 6px 11px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        background: rgba(104, 114, 255, 0.14);
        color: #8990FF;
        border: 1px solid rgba(104, 114, 255, 0.28);
    }

    .positive-pill {
        background: rgba(24, 214, 165, 0.12);
        color: #18D6A5;
        border: 1px solid rgba(24, 214, 165, 0.25);
    }

    .negative-pill {
        background: rgba(255, 77, 89, 0.12);
        color: #FF6872;
        border: 1px solid rgba(255, 77, 89, 0.25);
    }

    .disclaimer {
        color: #858594;
        font-size: 11px;
        line-height: 1.6;
        border-top: 1px solid #292934;
        padding-top: 15px;
        margin-top: 25px;
    }

    /* Streamlit widgets */
    div[data-testid="stButton"] button[kind="primary"] {
        background: #414BFF;
        border: 1px solid #414BFF;
        border-radius: 10px;
        min-height: 43px;
        font-weight: 700;
    }

    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: #5660FF;
        border-color: #5660FF;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stTextInput"] label {
        color: #C7C7D1;
        font-size: 12px;
        font-weight: 600;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    hr {
        border-color: #292934;
    }

    /* Hide Streamlit's default footer */
    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA AND SEARCH FUNCTIONS
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_asset_catalog(category, api_key):
    endpoint = ASSET_CATEGORIES[category]
    url = f"{BASE_URL}/{endpoint}"

    params = {"apikey": api_key}

    if category == "US Stocks":
        params["country"] = "United States"

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if "data" not in data:
        raise ValueError(
            data.get("message", "Could not retrieve asset catalog.")
        )

    return data["data"]


def get_asset_label(asset, category):
    symbol = asset.get("symbol", "")

    if category == "US Stocks":
        name = asset.get("name", "Unknown Company")
        exchange = asset.get("exchange", "Unknown Exchange")
        return f"{symbol} — {name} ({exchange})"

    if category == "Cryptocurrency":
        base = asset.get("currency_base", "")
        quote = asset.get("currency_quote", "")
        return f"{symbol} — {base} / {quote}"

    if category == "Forex":
        base = asset.get("currency_base", "")
        quote = asset.get("currency_quote", "")
        group = asset.get("currency_group", "")
        return f"{symbol} — {base} / {quote} ({group})"

    if category == "Commodities":
        name = asset.get("name", "Unknown Commodity")
        commodity_type = asset.get("category", "")
        return f"{symbol} — {name} ({commodity_type})"

    return symbol


def search_assets(assets, query, category):
    query = query.strip().lower()

    if not query:
        return []

    matches = []

    for asset in assets:
        symbol = asset.get("symbol", "")
        label = get_asset_label(asset, category)
        searchable_text = f"{symbol} {label}".lower()

        if query in searchable_text:
            matches.append(asset)

    matches.sort(
        key=lambda asset: (
            not asset.get("symbol", "").lower().startswith(query),
            asset.get("symbol", ""),
        )
    )

    return matches[:30]


@st.cache_data(ttl=900, show_spinner=False)
def load_chart_data(symbol):
    return fetch_stock_data(symbol, outputsize=500)


def format_price(value):
    return f"{value:,.4f}"


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "prediction_symbol" not in st.session_state:
    st.session_state.prediction_symbol = None

if "prediction_currency" not in st.session_state:
    st.session_state.prediction_currency = "N/A"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">⌁</div>
            <div class="brand-name">StockPredict</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-caption">Workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="status-pill">● Market prediction</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-caption">Market selection</div>', unsafe_allow_html=True)

    category = st.selectbox(
        "Asset category",
        options=list(ASSET_CATEGORIES.keys()),
        key="asset_category",
    )

    if not API_KEY:
        st.error("Twelve Data API key not found. Check your .env file.")
        st.stop()

    try:
        with st.spinner("Loading market instruments..."):
            assets = load_asset_catalog(category, API_KEY)
    except Exception as error:
        st.error(f"Unable to load asset catalog: {error}")
        st.stop()

    st.caption(f"{len(assets):,} instruments available")

    search_query = st.text_input(
        "Find an instrument",
        placeholder="Ticker or company name...",
        key="asset_search",
    )

    matching_assets = search_assets(assets, search_query, category)

    selected_asset = None

    if matching_assets:
        labels = [
            get_asset_label(asset, category)
            for asset in matching_assets
        ]

        selected_label = st.selectbox(
            "Search results",
            options=labels,
            key="asset_suggestion",
        )

        selected_index = labels.index(selected_label)
        selected_asset = matching_assets[selected_index]

    elif search_query.strip():
        st.warning("No matching instruments found.")
    else:
        st.info("Type a ticker or asset name to begin.")

    st.markdown('<div class="sidebar-caption">Project</div>', unsafe_allow_html=True)
    st.caption("Machine-learning based return estimation")
    st.caption("Daily market data · Twelve Data")

    st.markdown("---")
    st.caption("Educational project — not financial advice")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="page-heading">Market Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="page-subheading">'
    'Analyze market instruments and explore model-generated return estimates.'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# SELECTED INSTRUMENT SUMMARY
# ============================================================

if selected_asset:
    selected_symbol = selected_asset["symbol"]

    currency = selected_asset.get(
        "currency",
        selected_asset.get("currency_quote", "N/A"),
    )

    if category == "US Stocks":
        asset_name = selected_asset.get("name", selected_symbol)
        exchange_name = selected_asset.get("exchange", "N/A")
    else:
        asset_name = get_asset_label(selected_asset, category)
        exchange_name = category

    st.markdown(
        f"""
        <div class="top-strip">
            <div class="eyebrow">Selected instrument · {category}</div>
            <div class="selected-symbol">{selected_symbol}</div>
            <div class="muted-text">{asset_name} &nbsp; | &nbsp; {exchange_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    predict_col, info_col = st.columns([1, 3])

    with predict_col:
        predict_button = st.button(
            "⚡ Generate Prediction",
            type="primary",
            use_container_width=True,
        )

    with info_col:
        st.markdown(
            '<div style="padding-top:9px;color:#9292A2;font-size:12px;">'
            'Predictions use the latest available daily market data.'
            '</div>',
            unsafe_allow_html=True,
        )

    if predict_button:
        try:
            with st.spinner(
                f"Comparing {category} models and predicting {selected_symbol}..."
            ):
                # Pass the category selected in the sidebar. The prediction
                # engine compares every trained candidate in that category.
                result = predict_next_period(selected_symbol, category)

            st.session_state.prediction_result = result
            st.session_state.prediction_symbol = selected_symbol
            st.session_state.prediction_currency = currency

        except Exception as error:
            st.session_state.prediction_result = None
            st.error(f"Prediction failed: {error}")

else:
    st.markdown(
        """
        <div class="panel" style="padding:28px;">
            <div class="panel-title" style="font-size:19px;">
                Welcome to Stock Return Predictor
            </div>
            <div class="panel-caption" style="font-size:13px;line-height:1.7;">
                Choose an asset category from the sidebar, search for a ticker
                or instrument name, and select an instrument to get started.
            </div>
            <div style="margin-top:20px;">
                <span class="status-pill">US Stocks</span>
                &nbsp; <span class="status-pill">Crypto</span>
                &nbsp; <span class="status-pill">Forex</span>
                &nbsp; <span class="status-pill">Commodities</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PREDICTION DASHBOARD
# ============================================================

result = st.session_state.prediction_result

# Show results only while the currently selected instrument matches
# the instrument for which the prediction was generated.
if (
    result
    and selected_asset
    and st.session_state.prediction_symbol == selected_asset["symbol"]
):
    currency = st.session_state.prediction_currency
    predicted_return = result["predicted_return_percentage"]
    direction = result["predicted_direction"]

    st.markdown("---")
    st.markdown("### Prediction Overview")

    st.caption(
        f"Latest data: {result['latest_date']}  ·  "
        f"Selected model: {result['model_symbol']} "
        f"({result['model_name']})"
    )

    score_col1, score_col2, score_col3 = st.columns(3)
    score_col1.metric(
        "Selected model validation MAE",
        f"{result['selected_validation_mae']:.6f}",
    )
    score_col2.metric(
        "Zero-return baseline MAE",
        f"{result['baseline_validation_mae']:.6f}",
    )
    score_col3.metric(
        "Validation observations",
        result["validation_observations"],
    )

    if result["beats_baseline"]:
        st.success(
            "The selected model beat the zero-return baseline on this "
            "instrument's recent validation window."
        )
    else:
        st.warning(
            "The selected model had the lowest MAE among the category "
            "candidates, but it did not beat the zero-return baseline."
        )

    with st.expander("Compare category models"):
        comparison_rows = []
        for score in result["candidate_scores"]:
            comparison_rows.append({
                "Model instrument": score["model_symbol"],
                "Algorithm": score["model_name"],
                "Validation MAE": (
                    score["validation_mae"]
                    if score["validation_mae"] is not None
                    else "—"
                ),
                "Status": score["status"],
            })

        st.dataframe(
            pd.DataFrame(comparison_rows),
            use_container_width=True,
            hide_index=True,
        )

    return_class = "positive" if predicted_return > 0 else (
        "negative" if predicted_return < 0 else ""
    )

    direction_class = "positive-pill" if direction == "UP" else (
        "negative-pill" if direction == "DOWN" else ""
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">CURRENT PRICE</div>
                <div class="metric-value">{format_price(result['current_price'])}</div>
                <div class="metric-subtext">{currency}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metric2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">PREDICTED RETURN</div>
                <div class="metric-value {return_class}">
                    {predicted_return:+.4f}%
                </div>
                <div class="metric-subtext">Next-period estimate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metric3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">PREDICTED DIRECTION</div>
                <div style="margin-top:4px;">
                    <span class="status-pill {direction_class}">{direction}</span>
                </div>
                <div class="metric-subtext">Model output</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metric4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">ESTIMATED NEXT PRICE</div>
                <div class="metric-value">{format_price(result['predicted_price'])}</div>
                <div class="metric-subtext">{currency}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # CHARTS
    # --------------------------------------------------------

    chart_col, baseline_col = st.columns([2, 1])

    with chart_col:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">Historical Price</div>
                <div class="panel-caption">
                    Daily closing prices · Latest 500 observations
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        try:
            with st.spinner("Loading historical price chart..."):
                history = load_chart_data(result["symbol"])

            if history is not None and not history.empty:
                chart_data = history[["datetime", "close"]].copy()
                chart_data["datetime"] = pd.to_datetime(chart_data["datetime"])
                chart_data = chart_data.sort_values("datetime").set_index("datetime")

                st.line_chart(
                    chart_data["close"],
                    height=340,
                    use_container_width=True,
                )
            else:
                st.warning("Historical chart data is unavailable.")

        except Exception as error:
            st.warning(f"Could not load historical chart: {error}")

    with baseline_col:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">Zero-Return Baseline</div>
                <div class="panel-caption">
                    A simple reference: assumes the next return is 0%.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">BASELINE RETURN</div>
                <div class="metric-value">0.0000%</div>
                <div class="metric-subtext">No price movement assumed</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">BASELINE PRICE</div>
                <div class="metric-value">{format_price(result['baseline_price'])}</div>
                <div class="metric-subtext">{currency}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # MODEL DETAILS
    # --------------------------------------------------------

    st.markdown("### Model Details")

    model_col, instrument_col = st.columns(2)

    with model_col:
        st.markdown(
            f"""
            <div class="panel">
                <div class="eyebrow">Selected algorithm</div>
                <div class="metric-value accent">{result['model_name']}</div>
                <div class="muted-text" style="margin-top:10px;">
                    Model training instrument: {result['model_symbol']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with instrument_col:
        if result["cross_instrument"]:
            st.warning(
                f"The {result['model_symbol']} model is being applied to "
                f"{result['symbol']}. Category candidates were compared on "
                "a recent chronological holdout for this instrument. "
                "This selection does not guarantee reliable future predictions."
            )
        else:
            st.success(
                f"Using the individually trained model for {result['symbol']}."
            )

    st.markdown(
        """
        <div class="disclaimer">
            <strong>Disclaimer:</strong> This is an educational machine-learning
            project. Predictions are estimates based on historical data.
            Financial markets are uncertain, and model outputs should not be
            treated as financial advice or trading recommendations. The
            zero-return baseline is included as a simple benchmark.
        </div>
        """,
        unsafe_allow_html=True,
    )

elif st.session_state.prediction_result and selected_asset:
    st.info(
        "The displayed prediction belongs to a different instrument. "
        "Generate a new prediction for the currently selected asset."
    )
