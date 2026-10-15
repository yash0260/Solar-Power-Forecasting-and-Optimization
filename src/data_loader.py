"""
Data Loader Module for Solar Power Generation Forecasting.
Loads raw generation and weather files for Plant 1 and Plant 2,
validates schemas, date ranges, sampling intervals, and inverter counts.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure src can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_DIR,
    PLANT1_GEN_FILE,
    PLANT2_GEN_FILE,
    PLANT1_WEATHER_FILE,
    PLANT2_WEATHER_FILE,
    PLANT1_DATE_FORMAT,
    PLANT2_DATE_FORMAT,
)

def check_raw_files_exist():
    """Verify that all four required raw files exist."""
    required_files = [
        DATA_DIR / PLANT1_GEN_FILE,
        DATA_DIR / PLANT2_GEN_FILE,
        DATA_DIR / PLANT1_WEATHER_FILE,
        DATA_DIR / PLANT2_WEATHER_FILE,
    ]
    missing = [str(f) for f in required_files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required raw data file(s): {missing}. Aborting.")
    return True

def load_plant1_generation():
    """Load Plant 1 generation data parsing DATE_TIME as %d-%m-%Y %H:%M."""
    filepath = DATA_DIR / PLANT1_GEN_FILE
    df = pd.read_csv(filepath)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], format=PLANT1_DATE_FORMAT)
    return df

def load_plant2_generation():
    """Load Plant 2 generation data parsing DATE_TIME as %Y-%m-%d %H:%M:%S."""
    filepath = DATA_DIR / PLANT2_GEN_FILE
    df = pd.read_csv(filepath)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], format=PLANT2_DATE_FORMAT)
    return df

def load_plant1_weather():
    """Load Plant 1 weather data from Sheet1."""
    filepath = DATA_DIR / PLANT1_WEATHER_FILE
    df = pd.read_excel(filepath, sheet_name="Sheet1", engine="openpyxl")
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    return df

def load_plant2_weather():
    """Load Plant 2 weather data from Sheet1."""
    filepath = DATA_DIR / PLANT2_WEATHER_FILE
    df = pd.read_excel(filepath, sheet_name="Sheet1", engine="openpyxl")
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    return df

def audit_dataframe(df, name):
    """Print schema, nulls, duplicates, date range, and unique entities."""
    print(f"\n{'='*25} AUDIT: {name} {'='*25}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumns and Dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")
    
    null_counts = df.isnull().sum()
    print(f"\nNull counts:\n{null_counts[null_counts > 0] if null_counts.sum() > 0 else '  No missing values.'}")
    
    exact_duplicates = df.duplicated().sum()
    print(f"Exact row duplicates: {exact_duplicates}")
    
    if "DATE_TIME" in df.columns:
        dt_min = df["DATE_TIME"].min()
        dt_max = df["DATE_TIME"].max()
        unique_timestamps = df["DATE_TIME"].nunique()
        print(f"Date Range: {dt_min} to {dt_max} ({unique_timestamps:,} unique timestamps)")
    
    if "PLANT_ID" in df.columns:
        print(f"Unique Plant IDs: {df['PLANT_ID'].unique().tolist()}")
        
    if "SOURCE_KEY" in df.columns:
        unique_sources = df["SOURCE_KEY"].nunique()
        print(f"Unique SOURCE_KEY count: {unique_sources}")
        
    if "DATE_TIME" in df.columns and "SOURCE_KEY" in df.columns:
        pair_duplicates = df.duplicated(subset=["DATE_TIME", "SOURCE_KEY"]).sum()
        print(f"Duplicate (DATE_TIME, SOURCE_KEY) pairs: {pair_duplicates}")

def check_sampling_and_gaps(gen_df, plant_label="Plant 1"):
    """Check 15-minute sampling interval and timestamp gaps per inverter."""
    print(f"\n--- Sampling Interval & Gap Analysis: {plant_label} ---")
    inverters = gen_df["SOURCE_KEY"].unique()
    
    diff_stats = []
    gaps_summary = []
    
    for inv in inverters:
        inv_df = gen_df[gen_df["SOURCE_KEY"] == inv].sort_values("DATE_TIME")
        diffs = inv_df["DATE_TIME"].diff().dropna()
        diff_minutes = diffs.dt.total_seconds() / 60.0
        
        # Check standard 15-min intervals
        pct_15min = (diff_minutes == 15.0).mean() * 100
        diff_stats.append({
            "inverter": inv,
            "total_rows": len(inv_df),
            "pct_15min": pct_15min,
            "min_interval": diff_minutes.min(),
            "max_interval": diff_minutes.max(),
        })
        
        # Intra-day gaps: diff > 15 min but < 12 hours (longer is night gap)
        day_gaps = diffs[(diff_minutes > 15.0) & (diff_minutes <= 720.0)]
        if len(day_gaps) > 0:
            gaps_summary.append({
                "inverter": inv,
                "intraday_gap_count": len(day_gaps),
                "max_intraday_gap_min": (day_gaps.dt.total_seconds() / 60.0).max(),
            })
            
    stats_df = pd.DataFrame(diff_stats)
    print(f"Average rows per inverter: {stats_df['total_rows'].mean():.1f} (min: {stats_df['total_rows'].min()}, max: {stats_df['total_rows'].max()})")
    print(f"Percentage of 15-min consecutive steps (excluding overnight): {stats_df['pct_15min'].mean():.2f}%")
    if gaps_summary:
        print(f"Inverters with daytime gaps (>15 min within a day): {len(gaps_summary)} out of {len(inverters)}")
        sample_gaps = pd.DataFrame(gaps_summary).head(3)
        print(f"Sample gap details:\n{sample_gaps.to_string(index=False)}")
    else:
        print("No intra-day gaps detected.")

def run_loader_audit():
    """Execute complete raw data loading and print audit summary."""
    check_raw_files_exist()
    print("All 4 raw files verified present in DATA_DIR.")
    
    p1_gen = load_plant1_generation()
    p2_gen = load_plant2_generation()
    p1_wth = load_plant1_weather()
    p2_wth = load_plant2_weather()
    
    audit_dataframe(p1_gen, "Plant 1 Generation")
    check_sampling_and_gaps(p1_gen, "Plant 1")
    
    audit_dataframe(p2_gen, "Plant 2 Generation")
    check_sampling_and_gaps(p2_gen, "Plant 2")
    
    audit_dataframe(p1_wth, "Plant 1 Weather")
    audit_dataframe(p2_wth, "Plant 2 Weather")
    
    return p1_gen, p2_gen, p1_wth, p2_wth

if __name__ == "__main__":
    run_loader_audit()
