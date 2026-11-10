"""
Shared cached data-loading utilities for the Streamlit dashboard.
All heavy I/O is wrapped in st.cache_data so it only runs once per session.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure root is on the path so src.* imports work
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_output_paths, TARGET_COL
from src.features import engineer_base_features, FEATURE_LIST


# ── paths ──────────────────────────────────────────────────────────────────────
PATHS = get_output_paths(quick=False)
MODELS_DIR = PATHS["models"]
REPORTS_DIR = PATHS["reports"]
FIGURES_DIR = PATHS["figures"]


# ── model artefacts ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_and_encoder():
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    encoder = joblib.load(MODELS_DIR / "encoder.joblib")
    return model, encoder


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    with open(MODELS_DIR / "metadata.json") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_split_info() -> dict:
    p = MODELS_DIR / "split_info.json"
    if not p.exists():
        p = ROOT / "_quick" / "models" / "split_info.json"
    with open(p) as f:
        return json.load(f)


# ── processed data ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_clean_data() -> pd.DataFrame:
    csv = PATHS["processed_data"] / "clean_merged.csv"
    df = pd.read_csv(csv)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    df["DATE"] = df["DATE_TIME"].dt.date
    return df


@st.cache_data(show_spinner=False)
def load_featured_data() -> pd.DataFrame:
    """Full dataset with engineered features + encoded categorical columns."""
    df = load_clean_data()
    df = engineer_base_features(df)
    model, encoder = load_model_and_encoder()

    cat_cols = ["PLANT_ID", "SOURCE_KEY"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        encoded = encoder.transform(df[cat_cols])
    df["PLANT_ID_CODE"] = encoded[:, 0].astype(int)
    df["SOURCE_KEY_CODE"] = encoded[:, 1].astype(int)
    return df


# ── report artefacts ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "model_comparison.csv")


@st.cache_data(show_spinner=False)
def load_per_plant_sanity() -> dict:
    with open(REPORTS_DIR / "per_plant_sanity_check.json") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_weather_ablation() -> dict:
    with open(REPORTS_DIR / "weather_ablation_study.json") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_inverter_ranking() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "inverter_ranking.csv")


@st.cache_data(show_spinner=False)
def load_underperformance_events() -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / "underperformance_events.csv")
    df["start_time"] = pd.to_datetime(df["start_time"])
    df["end_time"] = pd.to_datetime(df["end_time"])
    return df


@st.cache_data(show_spinner=False)
def load_metrics_json(model_name: str) -> dict:
    slug = model_name.lower().replace(" ", "_")
    p = REPORTS_DIR / f"metrics_{slug}.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


# ── inference helpers ──────────────────────────────────────────────────────────
def predict_from_row(
    irradiation: float,
    ambient_temp: float,
    module_temp: float,
    hour: int,
    minute: int,
    day_of_year: int,
    plant_id: int,
    source_key: str,
) -> float:
    """Run the best model on a single synthesised row."""
    model, encoder = load_model_and_encoder()

    row = pd.DataFrame([{
        "DATE_TIME": pd.Timestamp(year=2020, month=6, day=1, hour=hour, minute=minute),
        "PLANT_ID": plant_id,
        "SOURCE_KEY": source_key,
        "IRRADIATION": irradiation,
        "AMBIENT_TEMPERATURE": ambient_temp,
        "MODULE_TEMPERATURE": module_temp,
    }])
    row = engineer_base_features(row)
    row["day_of_year"] = day_of_year   # override with user value

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        encoded = encoder.transform(row[["PLANT_ID", "SOURCE_KEY"]])
    row["PLANT_ID_CODE"] = int(encoded[0, 0])
    row["SOURCE_KEY_CODE"] = int(encoded[0, 1])

    X = row[FEATURE_LIST]
    pred = float(model.predict(X)[0])
    return max(0.0, pred)   # clamp negatives


def get_plant_label(plant_id: int) -> str:
    return {4135001: "Plant 1 (Gujarat)", 4136001: "Plant 2 (Rajasthan)"}.get(plant_id, str(plant_id))


PLANT_IDS = [4135001, 4136001]
PLANT_COLORS = {4135001: "#F59E0B", 4136001: "#3B82F6"}
