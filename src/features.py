"""
Feature Engineering and Chronological Data Splitting Module.
Constructs fixed feature sets:
- Primary environmental inputs: IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE
- Engineered physical features: TEMP_DIFF (MODULE_TEMP - AMBIENT_TEMP), IRR_X_MOD_TEMP (IRRADIATION * MODULE_TEMP)
- Calendar & diurnal features: hour, minute, day_of_year, hour_sin, hour_cos
- Categorical identifiers: PLANT_ID, SOURCE_KEY (OrdinalEncoded, fitted strictly on training split)
Performs strict chronological train/val/test splitting by date:
- Train: ~70% earliest dates (24 days: 2020-05-15 to 2020-06-07)
- Val:   ~15% intermediate dates (5 days: 2020-06-08 to 2020-06-12)
- Test:  ~15% latest dates (5 days: 2020-06-13 to 2020-06-17)
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OrdinalEncoder

# Ensure src can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    get_output_paths,
    ensure_directories,
    TARGET_COL,
    RAW_TARGET_COL,
)

# Canonical fixed feature list used consistently across training, tuning, evaluation, and dashboard
FEATURE_LIST = [
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "TEMP_DIFF",
    "IRR_X_MOD_TEMP",
    "hour",
    "minute",
    "day_of_year",
    "hour_sin",
    "hour_cos",
    "PLANT_ID_CODE",
    "SOURCE_KEY_CODE",
]

def engineer_base_features(df):
    """
    Computes time-based and interaction features on raw/clean dataframe.
    Safe against data leakage (never uses AC_POWER or yield metrics).
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["DATE_TIME"]):
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
        
    df["hour"] = df["DATE_TIME"].dt.hour
    df["minute"] = df["DATE_TIME"].dt.minute
    df["day_of_year"] = df["DATE_TIME"].dt.dayofyear
    
    # Cyclical hour encoding (24 hour diurnal cycle)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    
    # Domain physical engineered features
    df["TEMP_DIFF"] = df["MODULE_TEMPERATURE"] - df["AMBIENT_TEMPERATURE"]
    df["IRR_X_MOD_TEMP"] = df["IRRADIATION"] * df["MODULE_TEMPERATURE"]
    
    return df

def perform_chronological_split(df):
    """
    Chronological train/val/test split by distinct dates:
    - Train: earliest ~70% (24 days)
    - Val: next ~15% (5 days)
    - Test: latest ~15% (5 days)
    Guarantees non-overlapping contiguous temporal partitions.
    """
    if "DATE" not in df.columns:
        df["DATE"] = df["DATE_TIME"].dt.date
        
    unique_dates = sorted(df["DATE"].unique())
    n_dates = len(unique_dates)
    
    n_train = int(round(n_dates * 0.70))
    n_val = int(round(n_dates * 0.15))
    n_test = n_dates - n_train - n_val
    
    train_dates = unique_dates[:n_train]
    val_dates = unique_dates[n_train:n_train + n_val]
    test_dates = unique_dates[n_train + n_val:]
    
    train_df = df[df["DATE"].isin(train_dates)].copy()
    val_df = df[df["DATE"].isin(val_dates)].copy()
    test_df = df[df["DATE"].isin(test_dates)].copy()
    
    split_info = {
        "total_days": n_dates,
        "train": {
            "num_days": len(train_dates),
            "start_date": str(train_dates[0]),
            "end_date": str(train_dates[-1]),
            "row_count": len(train_df),
            "percentage": float(len(train_df) / len(df) * 100.0),
        },
        "val": {
            "num_days": len(val_dates),
            "start_date": str(val_dates[0]),
            "end_date": str(val_dates[-1]),
            "row_count": len(val_df),
            "percentage": float(len(val_df) / len(df) * 100.0),
        },
        "test": {
            "num_days": len(test_dates),
            "start_date": str(test_dates[0]),
            "end_date": str(test_dates[-1]),
            "row_count": len(test_df),
            "percentage": float(len(test_df) / len(df) * 100.0),
        },
    }
    
    return train_df, val_df, test_df, split_info

def fit_and_apply_encoders(train_df, val_df, test_df):
    """
    Fit OrdinalEncoder strictly on training split for PLANT_ID and SOURCE_KEY.
    Encodes unknown/unseen categories safely with -1.
    """
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )
    
    cat_cols = ["PLANT_ID", "SOURCE_KEY"]
    encoder.fit(train_df[cat_cols])
    
    for split_df in [train_df, val_df, test_df]:
        encoded = encoder.transform(split_df[cat_cols])
        split_df["PLANT_ID_CODE"] = encoded[:, 0].astype(int)
        split_df["SOURCE_KEY_CODE"] = encoded[:, 1].astype(int)
        
    return train_df, val_df, test_df, encoder

def prepare_features_and_splits(quick=False):
    """
    Loads clean_merged.csv, computes features, executes chronological splitting,
    fits encoders on training data only, and persists artifacts.
    """
    paths = ensure_directories(quick=quick)
    
    clean_csv_path = paths["processed_data"] / "clean_merged.csv"
    if not clean_csv_path.exists():
        # Fallback to base processed data if quick directory does not have its own copy yet
        clean_csv_path = Path("data/processed/clean_merged.csv")
        
    df = pd.read_csv(clean_csv_path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    
    # 1. Feature Engineering
    df_feat = engineer_base_features(df)
    
    # 2. Chronological Split
    train_df, val_df, test_df, split_info = perform_chronological_split(df_feat)
    
    # 3. Fit encoders on train only
    train_df, val_df, test_df, encoder = fit_and_apply_encoders(train_df, val_df, test_df)
    
    # If quick mode, subsample training and validation for speed while retaining split bounds
    if quick:
        print("[Quick Mode] Downsampling train/val sets for rapid testing...")
        train_df = train_df.sample(n=min(len(train_df), 3000), random_state=42).sort_values("DATE_TIME").reset_index(drop=True)
        val_df = val_df.sample(n=min(len(val_df), 1000), random_state=42).sort_values("DATE_TIME").reset_index(drop=True)
        test_df = test_df.sample(n=min(len(test_df), 1000), random_state=42).sort_values("DATE_TIME").reset_index(drop=True)
        split_info["run_mode"] = "quick"
        split_info["quick_downsampled_rows"] = {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        }
    else:
        split_info["run_mode"] = "full"
        
    # Persist split info
    split_info_file = paths["models"] / "split_info.json"
    with open(split_info_file, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"Saved split metadata to: {split_info_file}")
    
    # Persist fitted encoder
    encoder_file = paths["models"] / "encoder.joblib"
    joblib.dump(encoder, encoder_file)
    print(f"Saved fitted encoder to: {encoder_file}")
    
    # Persist feature list
    feature_meta = {
        "features": FEATURE_LIST,
        "target": TARGET_COL,
        "raw_target": RAW_TARGET_COL,
    }
    with open(paths["models"] / "features.json", "w") as f:
        json.dump(feature_meta, f, indent=2)
        
    return train_df, val_df, test_df, split_info

if __name__ == "__main__":
    # Test both quick and regular invocation
    prepare_features_and_splits(quick=True)
