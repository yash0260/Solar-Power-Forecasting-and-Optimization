"""
Model Training Module.
Trains:
- Linear Regression (Baseline)
- Random Forest Regressor (with validation-based grid search, honoring --quick)
- XGBoost Regressor (with hyperparameter tuning logging, honoring --quick)
Saves each model to models/ and records metrics JSON with run_mode ("quick" or "full").
"""

import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# Ensure src can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    get_output_paths,
    ensure_directories,
    RANDOM_STATE,
)
from src.features import (
    prepare_features_and_splits,
    FEATURE_LIST,
    TARGET_COL,
)

def compute_metrics(y_true, y_pred):
    """Compute MAE, RMSE, and R2 regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}

def train_linear_regression(train_df, val_df, test_df, paths, quick=False):
    """
    Train Linear Regression baseline model.
    Saves model and validation/test metrics JSON.
    """
    print("\n--- Training Linear Regression Baseline ---")
    run_mode = "quick" if quick else "full"
    
    X_train = train_df[FEATURE_LIST]
    y_train = train_df[TARGET_COL]
    X_val = val_df[FEATURE_LIST]
    y_val = val_df[TARGET_COL]
    X_test = test_df[FEATURE_LIST]
    y_test = test_df[TARGET_COL]
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    val_preds = model.predict(X_val)
    test_preds = model.predict(X_test)
    
    val_metrics = compute_metrics(y_val, val_preds)
    test_metrics = compute_metrics(y_test, test_preds)
    
    print(f"Linear Regression Val  - MAE: {val_metrics['mae']:.2f}, RMSE: {val_metrics['rmse']:.2f}, R2: {val_metrics['r2']:.4f}")
    print(f"Linear Regression Test - MAE: {test_metrics['mae']:.2f}, RMSE: {test_metrics['rmse']:.2f}, R2: {test_metrics['r2']:.4f}")
    
    # Save model
    model_file = paths["models"] / "linear_regression.joblib"
    joblib.dump(model, model_file)
    print(f"Saved Linear Regression model to: {model_file}")
    
    # Save metrics JSON
    metrics_data = {
        "model_name": "Linear Regression",
        "run_mode": run_mode,
        "features": FEATURE_LIST,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    metrics_file = paths["reports"] / "metrics_linear_regression.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"Saved Linear Regression metrics to: {metrics_file}")
    
    return model, metrics_data

def train_random_forest(train_df, val_df, test_df, paths, quick=False):
    """
    Train Random Forest Regressor with validation-guided selection.
    In quick mode: small trees (n_estimators=30, max_depth=10).
    In full mode: validation search over tree depths and estimators.
    """
    print("\n--- Training Random Forest Regressor ---")
    run_mode = "quick" if quick else "full"
    
    X_train = train_df[FEATURE_LIST]
    y_train = train_df[TARGET_COL]
    X_val = val_df[FEATURE_LIST]
    y_val = val_df[TARGET_COL]
    X_test = test_df[FEATURE_LIST]
    y_test = test_df[TARGET_COL]
    
    if quick:
        param_grid = [
            {"n_estimators": 25, "max_depth": 8, "min_samples_split": 5},
            {"n_estimators": 40, "max_depth": 12, "min_samples_split": 4},
        ]
    else:
        param_grid = [
            {"n_estimators": 100, "max_depth": 12, "min_samples_split": 5},
            {"n_estimators": 150, "max_depth": 16, "min_samples_split": 4},
            {"n_estimators": 200, "max_depth": 20, "min_samples_split": 2},
        ]
        
    best_model = None
    best_val_rmse = float("inf")
    best_params = None
    
    for params in param_grid:
        rf = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        val_pred = rf.predict(X_val)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        print(f"RF Trial params: {params} => Val RMSE: {val_rmse:.2f}")
        
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model = rf
            best_params = params
            
    val_preds = best_model.predict(X_val)
    test_preds = best_model.predict(X_test)
    
    val_metrics = compute_metrics(y_val, val_preds)
    test_metrics = compute_metrics(y_test, test_preds)
    
    print(f"Best RF Params: {best_params}")
    print(f"RF Val  - MAE: {val_metrics['mae']:.2f}, RMSE: {val_metrics['rmse']:.2f}, R2: {val_metrics['r2']:.4f}")
    print(f"RF Test - MAE: {test_metrics['mae']:.2f}, RMSE: {test_metrics['rmse']:.2f}, R2: {test_metrics['r2']:.4f}")
    
    # Save model
    model_file = paths["models"] / "random_forest.joblib"
    joblib.dump(best_model, model_file)
    print(f"Saved Random Forest model to: {model_file}")
    
    # Save metrics JSON
    metrics_data = {
        "model_name": "Random Forest",
        "run_mode": run_mode,
        "best_params": best_params,
        "features": FEATURE_LIST,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    metrics_file = paths["reports"] / "metrics_random_forest.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"Saved Random Forest metrics to: {metrics_file}")
    
    return best_model, metrics_data

def train_xgboost(train_df, val_df, test_df, paths, quick=False):
    """
    Train XGBoost Regressor with hyperparameter tuning.
    Quick mode: 3 search trials.
    Full mode: up to ~25 trials.
    Appends each trial's parameters, validation RMSE, and test metrics to reports/xgb_tuning_log.csv
    immediately after each trial finishes.
    Saves best model and metrics JSON.
    """
    print("\n--- Training & Tuning XGBoost Regressor ---")
    run_mode = "quick" if quick else "full"
    
    X_train = train_df[FEATURE_LIST]
    y_train = train_df[TARGET_COL]
    X_val = val_df[FEATURE_LIST]
    y_val = val_df[TARGET_COL]
    X_test = test_df[FEATURE_LIST]
    y_test = test_df[TARGET_COL]
    
    tuning_log_file = paths["reports"] / "xgb_tuning_log.csv"
    # Initialize tuning log header if file does not exist
    if not tuning_log_file.exists():
        with open(tuning_log_file, "w") as f:
            f.write("trial_id,run_mode,n_estimators,max_depth,learning_rate,subsample,colsample_bytree,val_mae,val_rmse,val_r2\n")
            
    if quick:
        param_candidates = [
            {"n_estimators": 50, "max_depth": 4, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8},
            {"n_estimators": 80, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.9},
            {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9},
        ]
    else:
        # Full mode grid up to ~25 trials
        n_estimators_list = [100, 200, 350, 500]
        max_depths = [4, 6, 8]
        learning_rates = [0.03, 0.08, 0.15]
        subsamples = [0.8, 0.9]
        
        param_candidates = []
        for n_est in n_estimators_list:
            for depth in max_depths:
                for lr in learning_rates:
                    for sub in subsamples:
                        param_candidates.append({
                            "n_estimators": n_est,
                            "max_depth": depth,
                            "learning_rate": lr,
                            "subsample": sub,
                            "colsample_bytree": 0.85,
                        })
        # Deterministically sample 25 combinations if larger
        np.random.seed(RANDOM_STATE)
        if len(param_candidates) > 25:
            indices = np.random.choice(len(param_candidates), size=25, replace=False)
            param_candidates = [param_candidates[i] for i in sorted(indices)]
            
    best_model = None
    best_val_rmse = float("inf")
    best_params = None
    
    for idx, params in enumerate(param_candidates, start=1):
        model = xgb.XGBRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        val_metrics = compute_metrics(y_val, val_pred)
        
        print(f"XGB Trial {idx}/{len(param_candidates)}: {params} => Val RMSE: {val_metrics['rmse']:.2f}")
        
        # Append to CSV immediately
        with open(tuning_log_file, "a") as f:
            f.write(
                f"{idx},{run_mode},{params['n_estimators']},{params['max_depth']},"
                f"{params['learning_rate']},{params['subsample']},{params['colsample_bytree']},"
                f"{val_metrics['mae']:.4f},{val_metrics['rmse']:.4f},{val_metrics['r2']:.4f}\n"
            )
            
        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_model = model
            best_params = params
            
    val_preds = best_model.predict(X_val)
    test_preds = best_model.predict(X_test)
    
    val_metrics = compute_metrics(y_val, val_preds)
    test_metrics = compute_metrics(y_test, test_preds)
    
    print(f"Best XGBoost Params: {best_params}")
    print(f"XGB Val  - MAE: {val_metrics['mae']:.2f}, RMSE: {val_metrics['rmse']:.2f}, R2: {val_metrics['r2']:.4f}")
    print(f"XGB Test - MAE: {test_metrics['mae']:.2f}, RMSE: {test_metrics['rmse']:.2f}, R2: {test_metrics['r2']:.4f}")
    
    # Save model
    model_file = paths["models"] / "xgboost.joblib"
    joblib.dump(best_model, model_file)
    print(f"Saved XGBoost model to: {model_file}")
    
    # Save metrics JSON
    metrics_data = {
        "model_name": "XGBoost",
        "run_mode": run_mode,
        "best_params": best_params,
        "features": FEATURE_LIST,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    metrics_file = paths["reports"] / "metrics_xgboost.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"Saved XGBoost metrics to: {metrics_file}")
    
    return best_model, metrics_data

def run_train_stage(quick=True):
    """Execute feature splitting and training across all three models."""
    paths = ensure_directories(quick=quick)
    train_df, val_df, test_df, _ = prepare_features_and_splits(quick=quick)
    
    lr_model, lr_metrics = train_linear_regression(train_df, val_df, test_df, paths, quick=quick)
    rf_model, rf_metrics = train_random_forest(train_df, val_df, test_df, paths, quick=quick)
    xgb_model, xgb_metrics = train_xgboost(train_df, val_df, test_df, paths, quick=quick)
    
    return {
        "linear_regression": (lr_model, lr_metrics),
        "random_forest": (rf_model, rf_metrics),
        "xgboost": (xgb_model, xgb_metrics),
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", default=False)
    args = parser.parse_args()
    run_train_stage(quick=args.quick)
