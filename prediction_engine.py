import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error

from config import FEATURES
from data_loader import fetch_stock_data


# ============================================================
# PROJECT PATHS AND CATEGORY MODEL CANDIDATES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CATEGORY_MODELS = {
    "US Stock": ["AAPL", "MSFT", "NVDA"],
    "Cryptocurrency": ["BTC/USD", "ETH/USD"],
    "Forex": ["EUR/USD", "GBP/USD"],
    "Commodities": ["XAU/USD"],
}

CATEGORY_ALIASES = {
    "us stock": "US Stock",
    "us stocks": "US Stock",
    "stock": "US Stock",
    "stocks": "US Stock",
    "cryptocurrency": "Cryptocurrency",
    "cryptocurrencies": "Cryptocurrency",
    "crypto": "Cryptocurrency",
    "forex": "Forex",
    "forex pairs": "Forex",
    "commodity": "Commodities",
    "commodities": "Commodities",
}


# ============================================================
# MODEL LOADING
# ============================================================

def get_model_filename(model_symbol):
    safe_symbol = model_symbol.replace("/", "_")
    return MODEL_DIR / f"{safe_symbol}_model.joblib"


def load_trained_model(model_symbol):
    model_path = get_model_filename(model_symbol)

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    bundle = joblib.load(model_path)

    required_keys = {"model", "features", "model_name"}
    missing_keys = required_keys.difference(bundle)

    if missing_keys:
        raise ValueError(
            f"{model_path.name} is missing required keys: "
            f"{sorted(missing_keys)}"
        )

    if list(bundle["features"]) != list(FEATURES):
        raise ValueError(
            f"Feature mismatch in {model_path.name}. "
            "Saved model features do not match config.FEATURES."
        )

    return bundle["model"], bundle["features"], bundle


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_latest_features(data):
    df = data.copy()

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    for column in ["open", "high", "low", "close"]:
        if column not in df.columns:
            raise ValueError(
                f"Required market-data column is missing: {column}"
            )

        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["Daily_Return"] = df["close"].pct_change(fill_method=None)

    df["Return_Lag_1"] = df["Daily_Return"].shift(1)
    df["Return_Lag_2"] = df["Daily_Return"].shift(2)
    df["Return_Lag_5"] = df["Daily_Return"].shift(5)

    for window in [5, 10, 20]:
        moving_average = df["close"].rolling(window=window).mean()
        df[f"MA_{window}_Ratio"] = (
            df["close"] / moving_average
        ) - 1

    for window in [5, 10]:
        df[f"Volatility_{window}"] = (
            df["Daily_Return"].rolling(window=window).std()
        )

    for window in [5, 10]:
        df[f"Momentum_{window}"] = df["close"].pct_change(
            periods=window,
            fill_method=None,
        )

    df["Daily_Range"] = (
        (df["high"] - df["low"]) / df["close"]
    )

    missing_features = [
        feature for feature in FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Feature engineering did not create: {missing_features}"
        )

    return df, df[FEATURES].copy()


# ============================================================
# MARKET CATEGORY
# ============================================================

def normalize_market_category(market_category):
    if market_category is None:
        raise ValueError(
            "Asset category is required for model selection. "
            "Pass the category selected in the Streamlit app."
        )

    normalized = CATEGORY_ALIASES.get(
        str(market_category).strip().lower()
    )

    if normalized is None:
        raise ValueError(
            f"Unsupported market category: {market_category}"
        )

    return normalized


# ============================================================
# CHRONOLOGICAL VALIDATION DATA
# ============================================================

def prepare_validation_data(market_data, feature_data):
    """
    Create a recent chronological holdout from the selected instrument.

    The target for date t is close[t+1] / close[t] - 1.
    The final row has no known next-period target and is excluded.

    These rows are used only to compare already-trained candidate models;
    no candidate model is fitted on this selected instrument.
    """
    target = (
        market_data["close"].shift(-1) / market_data["close"]
    ) - 1

    feature_values = feature_data.to_numpy(dtype=float)
    target_values = target.to_numpy(dtype=float)

    valid_mask = (
        feature_data.notna().all(axis=1).to_numpy()
        & target.notna().to_numpy()
        & np.isfinite(feature_values).all(axis=1)
        & np.isfinite(target_values)
    )

    valid_positions = np.flatnonzero(valid_mask)

    if len(valid_positions) < 60:
        raise ValueError(
            "Not enough valid observations for model comparison. "
            "At least 60 valid feature/target rows are required."
        )

    validation_size = max(
        30,
        int(np.ceil(len(valid_positions) * 0.20)),
    )

    validation_positions = valid_positions[-validation_size:]

    X_validation = feature_data.iloc[validation_positions].copy()
    y_validation = target.iloc[validation_positions].copy()

    return X_validation, y_validation


# ============================================================
# COMPARE CATEGORY MODELS
# ============================================================

def select_best_model(market_category, X_validation, y_validation):
    candidate_symbols = CATEGORY_MODELS[market_category]

    usable_candidates = []
    candidate_scores = []

    for model_symbol in candidate_symbols:
        try:
            model, model_features, bundle = load_trained_model(
                model_symbol
            )

            predictions = np.asarray(
                model.predict(X_validation[model_features]),
                dtype=float,
            )

            if not np.isfinite(predictions).all():
                raise ValueError(
                    "Candidate model returned non-finite predictions."
                )

            validation_mae = float(
                mean_absolute_error(y_validation, predictions)
            )

            usable_candidates.append({
                "model_symbol": model_symbol,
                "model": model,
                "model_features": model_features,
                "model_bundle": bundle,
                "validation_mae": validation_mae,
            })

            candidate_scores.append({
                "model_symbol": model_symbol,
                "model_name": bundle["model_name"],
                "validation_mae": validation_mae,
                "status": "Evaluated",
            })

        except Exception as error:
            candidate_scores.append({
                "model_symbol": model_symbol,
                "model_name": "Unavailable",
                "validation_mae": None,
                "status": str(error),
            })

    if not usable_candidates:
        details = "; ".join(
            f"{item['model_symbol']}: {item['status']}"
            for item in candidate_scores
        )
        raise RuntimeError(
            f"No usable trained models for {market_category}. {details}"
        )

    # Lowest MAE wins among the available trained models in this category.
    best_candidate = min(
        usable_candidates,
        key=lambda item: item["validation_mae"],
    )

    # Compare the selected model with the zero-return baseline.
    baseline_mae = float(
        mean_absolute_error(
            y_validation,
            np.zeros(len(y_validation), dtype=float),
        )
    )

    best_candidate["baseline_validation_mae"] = baseline_mae
    best_candidate["beats_baseline"] = (
        best_candidate["validation_mae"] < baseline_mae
    )
    best_candidate["candidate_scores"] = candidate_scores
    best_candidate["validation_observations"] = len(y_validation)

    return best_candidate


# ============================================================
# GENERATE PREDICTION
# ============================================================

def predict_next_period(symbol, market_category):
    symbol = str(symbol).upper().strip()
    market_category = normalize_market_category(market_category)

    print(f"\nFetching latest data for {symbol}...")
    print(f"Market Category: {market_category}")

    data = fetch_stock_data(symbol, outputsize=500)

    if data is None or data.empty:
        raise ValueError(f"No market data received for {symbol}.")

    if len(data) < 60:
        raise ValueError(
            "Insufficient market data. At least 60 observations are required."
        )

    market_data, feature_data = create_latest_features(data)

    latest_row = market_data.iloc[-1]
    latest_features = feature_data.iloc[[-1]]

    if latest_features.isnull().any().any():
        raise ValueError(
            "Latest observation contains missing feature values."
        )

    if not np.isfinite(latest_features.to_numpy(dtype=float)).all():
        raise ValueError(
            "Latest observation contains infinite feature values."
        )

    # Compare all trained models available for this category.
    X_validation, y_validation = prepare_validation_data(
        market_data,
        feature_data,
    )

    selection = select_best_model(
        market_category,
        X_validation,
        y_validation,
    )

    model_symbol = selection["model_symbol"]
    model = selection["model"]
    model_features = selection["model_features"]
    model_bundle = selection["model_bundle"]

    print(
        f"Selected model: {model_symbol} "
        f"({model_bundle['model_name']})"
    )
    print(
        f"Selected model validation MAE: "
        f"{selection['validation_mae']:.8f}"
    )
    print(
        f"Zero-return baseline validation MAE: "
        f"{selection['baseline_validation_mae']:.8f}"
    )

    predicted_return = float(
        model.predict(latest_features[model_features])[0]
    )

    if not np.isfinite(predicted_return):
        raise ValueError(
            "The selected model returned a non-finite prediction."
        )

    current_price = float(latest_row["close"])
    predicted_price = current_price * (1 + predicted_return)

    if predicted_return > 0:
        direction = "UP"
    elif predicted_return < 0:
        direction = "DOWN"
    else:
        direction = "UNCHANGED"

    return {
        # Existing fields used by the Streamlit dashboard.
        "symbol": symbol,
        "market_category": market_category,
        "model_symbol": model_symbol,
        "model_name": model_bundle["model_name"],
        "latest_date": latest_row["datetime"],
        "current_price": current_price,
        "predicted_return": predicted_return,
        "predicted_return_percentage": predicted_return * 100,
        "predicted_price": predicted_price,
        "predicted_direction": direction,
        "baseline_return": 0.0,
        "baseline_price": current_price,
        "cross_instrument": symbol != model_symbol,

        # Model-selection diagnostics.
        "candidate_scores": selection["candidate_scores"],
        "selected_validation_mae": selection["validation_mae"],
        "baseline_validation_mae": selection["baseline_validation_mae"],
        "beats_baseline": selection["beats_baseline"],
        "validation_observations": selection["validation_observations"],
        "model_selection_method": (
            "Lowest MAE among category models on a recent chronological holdout"
        ),
    }


if __name__ == "__main__":
    # Run with: python prediction_engine.py
    test_symbol = "XAG/USD"
    test_category = "Commodities"

    try:
        result = predict_next_period(test_symbol, test_category)

        print("\n" + "=" * 60)
        print("STOCK RETURN PREDICTION")
        print("=" * 60)
        print(f"Symbol: {result['symbol']}")
        print(f"Category: {result['market_category']}")
        print(f"Latest data date: {result['latest_date']}")
        print(f"Selected model instrument: {result['model_symbol']}")
        print(f"Algorithm: {result['model_name']}")

        print("\nCATEGORY MODEL COMPARISON")
        for score in result["candidate_scores"]:
            if score["validation_mae"] is None:
                print(
                    f"{score['model_symbol']}: unavailable "
                    f"({score['status']})"
                )
            else:
                print(
                    f"{score['model_symbol']} ({score['model_name']}): "
                    f"MAE = {score['validation_mae']:.8f}"
                )

        print("-" * 60)
        print(
            f"Selected model MAE: "
            f"{result['selected_validation_mae']:.8f}"
        )
        print(
            f"Zero-return baseline MAE: "
            f"{result['baseline_validation_mae']:.8f}"
        )

        if result["beats_baseline"]:
            print("Selected model beat the baseline on this holdout.")
        else:
            print(
                "WARNING: Selected model did not beat the zero-return "
                "baseline on this holdout."
            )

        print("-" * 60)
        print(f"Current price: {result['current_price']:.4f}")
        print(
            f"Predicted return: "
            f"{result['predicted_return_percentage']:.4f}%"
        )
        print(f"Predicted direction: {result['predicted_direction']}")
        print(f"Estimated next price: {result['predicted_price']:.4f}")
        print(f"Baseline price: {result['baseline_price']:.4f}")
        print("=" * 60)

    except Exception as error:
        print(f"\nPrediction failed: {error}")
