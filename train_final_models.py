from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from config import FEATURES, TARGET


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FOLDER = BASE_DIR / "data" / "features"
MODEL_FOLDER = BASE_DIR / "models"
REPORT_FOLDER = BASE_DIR / "reports"

MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. FINAL MODEL CONFIGURATIONS
# ==================================================

MODEL_CONFIGS = {

    "AAPL": {
        "model_name": "Random Forest",
        "parameters": {
            "n_estimators": 300,
            "min_samples_split": 20,
            "min_samples_leaf": 2,
            "max_features": 0.7,
            "max_depth": 3
        }
    },

    "MSFT": {
        "model_name": "Ridge",
        "parameters": {
            "alpha": 100.0
        }
    },

    "NVDA": {
        "model_name": "Random Forest",
        "parameters": {
            "n_estimators": 500,
            "min_samples_split": 5,
            "min_samples_leaf": 8,
            "max_features": 1.0,
            "max_depth": 3
        }
    },

    "BTC_USD": {
        "model_name": "Ridge",
        "parameters": {
            "alpha": 100.0
        }
    },

    "ETH_USD": {
        "model_name": "Ridge",
        "parameters": {
            "alpha": 100.0
        }
    },

    "EUR_USD": {
        "model_name": "Ridge",
        "parameters": {
            "alpha": 100.0
        }
    },

    "GBP_USD": {
        "model_name": "Ridge",
        "parameters": {
            "alpha": 100.0
        }
    },

    "XAU_USD": {
        "model_name": "Ridge",
        "parameters": {
            "alpha": 100.0
        }
    }
}


RANDOM_STATE = 42


# ==================================================
# 3. LOAD ENGINEERED DATA
# ==================================================

def load_data(symbol):

    file_path = DATA_FOLDER / f"{symbol}.csv"

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{symbol}: Missing columns: {missing_columns}"
        )

    # Preserve chronological order
    if "datetime" in df.columns:

        df["datetime"] = pd.to_datetime(
            df["datetime"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["datetime"]
        )

        df = df.sort_values(
            "datetime"
        )

    # Convert model columns to numeric
    for col in required_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Replace infinite values
    df[required_columns] = df[
        required_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows without a target
    df = df.dropna(
        subset=[TARGET]
    )

    if len(df) < 30:

        raise ValueError(
            f"{symbol}: Insufficient training observations."
        )

    return df.reset_index(drop=True)


# ==================================================
# 4. CREATE FINAL MODEL PIPELINE
# ==================================================

def create_model(model_name, parameters):

    if model_name == "Ridge":

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                Ridge(
                    **parameters
                )
            )
        ])

    elif model_name == "Random Forest":

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                RandomForestRegressor(
                    **parameters,
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ])

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model


# ==================================================
# 5. TRAIN AND SAVE FINAL MODELS
# ==================================================

def main():

    training_results = []

    successful_models = 0
    failed_models = 0

    print("\n" + "=" * 65)
    print("FINAL MODEL TRAINING STARTED")
    print("=" * 65)

    for symbol, config in MODEL_CONFIGS.items():

        print("\n" + "=" * 65)
        print(f"Training: {symbol}")
        print("=" * 65)

        try:

            # Load complete engineered dataset
            df = load_data(symbol)

            X = df[FEATURES]
            y = df[TARGET]

            model_name = config["model_name"]
            parameters = config["parameters"]

            print("Model:", model_name)
            print("Observations:", len(df))
            print("Features:", len(FEATURES))
            print("Target:", TARGET)

            print("Parameters:", parameters)

            # Create model
            model = create_model(
                model_name,
                parameters
            )

            # Train using all available observations
            model.fit(
                X,
                y
            )

            # Create model bundle
            model_bundle = {
                "model": model,
                "symbol": symbol,
                "model_name": model_name,
                "features": FEATURES,
                "target": TARGET,
                "parameters": parameters,
                "training_rows": len(df)
            }

            # Save trained model
            model_path = (
                MODEL_FOLDER / f"{symbol}_model.joblib"
            )

            joblib.dump(
                model_bundle,
                model_path
            )

            # Save training metadata
            training_results.append({

                "Symbol": symbol,
                "Model": model_name,
                "Training_Rows": len(df),
                "Number_of_Features": len(FEATURES),
                "Target": TARGET,
                "Parameters": json.dumps(parameters),
                "Model_Path": str(model_path),
                "Status": "Success"

            })

            successful_models += 1

            print("\nTraining completed successfully.")
            print("Saved model:", model_path)

        except Exception as error:

            failed_models += 1

            training_results.append({

                "Symbol": symbol,
                "Model": config["model_name"],
                "Training_Rows": 0,
                "Number_of_Features": len(FEATURES),
                "Target": TARGET,
                "Parameters": json.dumps(
                    config["parameters"]
                ),
                "Model_Path": None,
                "Status": f"Failed: {error}"

            })

            print("\nERROR:", error)

    # ==================================================
    # 6. SAVE TRAINING REPORT
    # ==================================================

    results_df = pd.DataFrame(
        training_results
    )

    report_path = (
        REPORT_FOLDER / "final_model_training_report.csv"
    )

    results_df.to_csv(
        report_path,
        index=False
    )

    # ==================================================
    # 7. FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 65)
    print("FINAL MODEL TRAINING COMPLETED")
    print("=" * 65)

    print("Successful models:", successful_models)
    print("Failed models:", failed_models)

    print("\nTraining report:")
    print(report_path)

    print("\nModel folder:")
    print(MODEL_FOLDER)

    print("\nTraining summary:")

    print(
        results_df[
            ["Symbol", "Model", "Training_Rows", "Status"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)


# ==================================================
# 8. RUN SCRIPT
# ==================================================

if __name__ == "__main__":
    main()