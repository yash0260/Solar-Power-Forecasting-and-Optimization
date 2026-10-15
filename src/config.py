import os
from pathlib import Path

# Base directories configurable via environment variables
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SOLAR_DATA_DIR", ROOT_DIR / "data" / "raw"))
OUTPUT_ROOT = Path(os.environ.get("SOLAR_OUTPUT_ROOT", ROOT_DIR))

# Subdirectories under OUTPUT_ROOT
PROCESSED_DATA_DIR = OUTPUT_ROOT / "data" / "processed"
MODELS_DIR = OUTPUT_ROOT / "models"
REPORTS_DIR = OUTPUT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Plant 1 and Plant 2 raw filenames
PLANT1_GEN_FILE = "Plant1_filtered.csv"
PLANT2_GEN_FILE = "Plant2_filtered.csv"
PLANT1_WEATHER_FILE = "Plant1_Weather_filtered.xlsx"
PLANT2_WEATHER_FILE = "Plant2_Weather_filtered.xlsx"

# Expected date formats
PLANT1_DATE_FORMAT = "%d-%m-%Y %H:%M"
PLANT2_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Feature definitions
TARGET_COL = "DC_POWER_CORRECTED"
RAW_TARGET_COL = "DC_POWER"

BASE_FEATURES = [
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "hour",
    "minute",
    "day_of_year",
    "PLANT_ID",
    "SOURCE_KEY",
]

# Random seed
RANDOM_STATE = 42

def get_output_paths(quick=False):
    """
    Returns a dictionary of paths depending on quick or full mode.
    If quick=True, routes all outputs under OUTPUT_ROOT / '_quick'.
    """
    root = (OUTPUT_ROOT / "_quick") if quick else OUTPUT_ROOT
    return {
        "root": root,
        "processed_data": root / "data" / "processed",
        "models": root / "models",
        "reports": root / "reports",
        "figures": root / "reports" / "figures",
    }

def ensure_directories(quick=False):
    """Ensure output directories exist."""
    paths = get_output_paths(quick=quick)
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths
