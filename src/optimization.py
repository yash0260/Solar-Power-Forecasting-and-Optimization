"""
Optimization and Performance Monitoring Module for Solar Generation Telemetry.
Provides functions for:
- expected_power(df, model, encoder): Computes model expected DC power (kW)
- performance_gap(df, min_irradiation=0.05): Computes shortfall (P_expected - P_actual)
  and percentage shortfall, filtering low-light dusk/dawn periods.
- estimate_energy(power_series, interval_hours=0.25): Computes energy in Wh and kWh (E = P * dt).
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib

from src.config import get_output_paths, TARGET_COL
from src.features import engineer_base_features, FEATURE_LIST

# Default threshold for minimum solar irradiance to prevent division by near-zero at dawn/dusk
DEFAULT_MIN_IRRADIATION = 0.05  # kW/m² (~50 W/m²)


def load_best_model_and_encoder(quick=False):
    """
    Loads saved best model and fitted categorical encoder from models directory.
    """
    paths = get_output_paths(quick=quick)
    model_path = paths["models"] / "best_model.joblib"
    encoder_path = paths["models"] / "encoder.joblib"

    if not model_path.exists():
        fallback_model = Path("models/best_model.joblib")
        fallback_encoder = Path("models/encoder.joblib")
        if fallback_model.exists():
            model_path = fallback_model
            encoder_path = fallback_encoder
        else:
            raise FileNotFoundError(f"Best model not found at {model_path} or {fallback_model}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(model_path)
        encoder = joblib.load(encoder_path)

    return model, encoder


def prepare_features_for_inference(df, encoder=None):
    """
    Ensures date/time engineered features and categorical encodings exist on df.
    """
    df_out = engineer_base_features(df)

    if "PLANT_ID_CODE" not in df_out.columns or "SOURCE_KEY_CODE" not in df_out.columns:
        if encoder is None:
            _, encoder = load_best_model_and_encoder()
        cat_cols = ["PLANT_ID", "SOURCE_KEY"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            encoded = encoder.transform(df_out[cat_cols])
        df_out["PLANT_ID_CODE"] = encoded[:, 0].astype(int)
        df_out["SOURCE_KEY_CODE"] = encoded[:, 1].astype(int)

    return df_out


def expected_power(df, model=None, encoder=None, quick=False):
    """
    Computes model expected DC power (kW) for the input dataframe.
    Returns a pandas Series with the expected DC power.
    """
    if model is None or encoder is None:
        loaded_model, loaded_encoder = load_best_model_and_encoder(quick=quick)
        if model is None:
            model = loaded_model
        if encoder is None:
            encoder = loaded_encoder

    df_prepared = prepare_features_for_inference(df, encoder=encoder)
    X = df_prepared[FEATURE_LIST]

    preds = model.predict(X)
    return pd.Series(preds, index=df.index, name="P_expected")


def performance_gap(df, p_expected=None, min_irradiation=DEFAULT_MIN_IRRADIATION, actual_col=TARGET_COL):
    """
    Calculates power shortfall:
      P_loss = P_expected - P_actual
      pct_shortfall = (P_loss / P_expected) * 100.0

    To avoid unstable near-zero division and twilight sensor noise at dawn/dusk,
    pct_shortfall is computed only where IRRADIATION >= min_irradiation and P_expected > 0.
    Outside this condition, pct_shortfall is returned as 0.0 or NaN.

    Returns:
      pandas DataFrame with columns: ['P_expected', 'P_actual', 'P_loss', 'pct_shortfall', 'valid_gap_mask']
    """
    df = df.copy()

    if p_expected is None:
        p_exp = expected_power(df)
    elif isinstance(p_expected, (pd.Series, np.ndarray, list)):
        p_exp = pd.Series(p_expected, index=df.index, name="P_expected")
    else:
        p_exp = pd.Series(p_expected, index=df.index, name="P_expected")

    # If actual column is missing, check alternative DC_POWER
    if actual_col in df.columns:
        p_act = df[actual_col]
    elif "DC_POWER" in df.columns:
        p_act = df["DC_POWER"]
    else:
        raise KeyError(f"Neither '{actual_col}' nor 'DC_POWER' found in dataframe columns: {df.columns.tolist()}")

    p_loss = p_exp - p_act

    # Dawn/dusk filtering mask
    if "IRRADIATION" in df.columns:
        valid_mask = (df["IRRADIATION"] >= min_irradiation) & (p_exp > 0)
    else:
        valid_mask = p_exp > 0

    pct_shortfall = pd.Series(0.0, index=df.index, dtype=float)
    pct_shortfall[valid_mask] = (p_loss[valid_mask] / p_exp[valid_mask]) * 100.0

    gap_df = pd.DataFrame({
        "P_expected": p_exp,
        "P_actual": p_act,
        "P_loss": p_loss,
        "pct_shortfall": pct_shortfall,
        "valid_gap_mask": valid_mask,
    }, index=df.index)

    return gap_df


def estimate_energy(power_series, interval_hours=0.25):
    """
    Converts instantaneous power series (or scalar) into estimated energy:
      E = P * dt
    If power is in Watts: returns energy in Wh and kWh.
    If power is in kW: returns energy in kWh and Wh.

    Returns dict:
      {'energy_kwh': ..., 'energy_wh': ...}
    """
    if isinstance(power_series, (pd.Series, np.ndarray)):
        # Array/Series sum
        total_p_hours = float(np.sum(power_series) * interval_hours)
    else:
        # Scalar
        total_p_hours = float(power_series * interval_hours)

    return {
        "energy_kwh": total_p_hours,
        "energy_wh": total_p_hours * 1000.0,
    }


# Configurable per-plant underperformance thresholds (derived from validation residual spreads)
# Plant 1 validation residual std ~ 50.10 kW -> 2*std ~ 100.0 kW
# Plant 2 validation residual std ~ 111.50 kW -> 2*std ~ 220.0 kW
DEFAULT_PLANT_SHORTFALL_THRESHOLDS = {
    4135001: 100.0,  # Plant 1 absolute shortfall threshold (kW)
    4136001: 220.0,  # Plant 2 absolute shortfall threshold (kW)
}
DEFAULT_PCT_SHORTFALL_THRESHOLD = 25.0  # Percentage shortfall threshold (%)
DEFAULT_MIN_CONSECUTIVE_INTERVALS = 3   # 3 intervals of 15 min = 45 consecutive minutes


def detect_underperformance(
    df,
    p_expected=None,
    plant_thresholds=None,
    pct_threshold=DEFAULT_PCT_SHORTFALL_THRESHOLD,
    min_consecutive=DEFAULT_MIN_CONSECUTIVE_INTERVALS,
    min_irradiation=DEFAULT_MIN_IRRADIATION,
    actual_col=TARGET_COL,
):
    """
    Detects sustained inverter underperformance events.
    An inverter interval is flagged as an anomaly only if:
      1. Shortfall (P_loss) exceeds the plant-specific absolute threshold (e.g. 2*std of val residuals)
         AND the percentage shortfall exceeds pct_threshold (default 25%)
      2. The condition persists for at least `min_consecutive` consecutive intervals (default 3 intervals = 45 min)
      3. Solar irradiation >= min_irradiation (filtering low light/dawn/dusk).

    Returns:
      df_annotated: Copy of input dataframe with columns:
        ['P_expected', 'P_loss', 'pct_shortfall', 'is_shortfall_point', 'is_underperforming_event', 'event_id']
      events_df: Summary dataframe of contiguous underperformance episodes:
        ['event_id', 'PLANT_ID', 'SOURCE_KEY', 'start_time', 'end_time', 'duration_intervals',
         'duration_minutes', 'avg_shortfall_kw', 'max_shortfall_kw', 'estimated_energy_loss_kwh']
    """
    if plant_thresholds is None:
        plant_thresholds = DEFAULT_PLANT_SHORTFALL_THRESHOLDS

    df_out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_out["DATE_TIME"]):
        df_out["DATE_TIME"] = pd.to_datetime(df_out["DATE_TIME"])

    # Compute performance gap
    gap_df = performance_gap(
        df_out,
        p_expected=p_expected,
        min_irradiation=min_irradiation,
        actual_col=actual_col,
    )
    df_out["P_expected"] = gap_df["P_expected"]
    df_out["P_loss"] = gap_df["P_loss"]
    df_out["pct_shortfall"] = gap_df["pct_shortfall"]
    df_out["valid_gap_mask"] = gap_df["valid_gap_mask"]

    # Determine point-wise shortfall based on plant-specific thresholds
    def is_pt_shortfall(row):
        if not row["valid_gap_mask"]:
            return False
        plant_id = row.get("PLANT_ID", 4135001)
        abs_thresh = plant_thresholds.get(plant_id, 100.0)
        return (row["P_loss"] >= abs_thresh) and (row["pct_shortfall"] >= pct_threshold)

    df_out["is_shortfall_point"] = df_out.apply(is_pt_shortfall, axis=1)
    df_out["is_underperforming_event"] = False
    df_out["event_id"] = None

    # Track persistence per inverter
    event_records = []
    global_event_counter = 0

    # Ensure sorting for temporal sequence
    group_cols = ["PLANT_ID", "SOURCE_KEY"]
    df_out = df_out.sort_values(group_cols + ["DATE_TIME"])

    for (plant_id, inv_id), group in df_out.groupby(group_cols):
        shortfall_flags = group["is_shortfall_point"].values
        timestamps = group["DATE_TIME"].values
        p_losses = group["P_loss"].values
        indices = group.index.values
        n = len(group)

        i = 0
        while i < n:
            if shortfall_flags[i]:
                # Scan contiguous run of true flags
                run_start = i
                while i < n and shortfall_flags[i]:
                    # Also check 15-minute cadence continuity
                    if i > run_start:
                        time_delta_min = (pd.to_datetime(timestamps[i]) - pd.to_datetime(timestamps[i - 1])).total_seconds() / 60.0
                        if time_delta_min > 20.0:  # Gap in timestamps, break run
                            break
                    i += 1
                run_end = i
                run_length = run_end - run_start

                if run_length >= min_consecutive:
                    global_event_counter += 1
                    event_id = f"EVT_{global_event_counter:04d}"
                    run_indices = indices[run_start:run_end]
                    df_out.loc[run_indices, "is_underperforming_event"] = True
                    df_out.loc[run_indices, "event_id"] = event_id

                    run_losses = p_losses[run_start:run_end]
                    energy_loss_kwh = float(np.sum(run_losses) * 0.25)
                    event_records.append({
                        "event_id": event_id,
                        "PLANT_ID": plant_id,
                        "SOURCE_KEY": inv_id,
                        "start_time": timestamps[run_start],
                        "end_time": timestamps[run_end - 1],
                        "duration_intervals": run_length,
                        "duration_minutes": run_length * 15,
                        "avg_shortfall_kw": float(np.mean(run_losses)),
                        "max_shortfall_kw": float(np.max(run_losses)),
                        "estimated_energy_loss_kwh": energy_loss_kwh,
                    })
            else:
                i += 1

    events_df = pd.DataFrame(event_records)
    if events_df.empty:
        events_df = pd.DataFrame(columns=[
            "event_id", "PLANT_ID", "SOURCE_KEY", "start_time", "end_time",
            "duration_intervals", "duration_minutes", "avg_shortfall_kw",
            "max_shortfall_kw", "estimated_energy_loss_kwh"
        ])

    return df_out, events_df


def compute_daily_energy_summary(df, p_expected=None, actual_col=TARGET_COL):
    """
    Computes daily expected vs actual energy per inverter and estimated energy loss.
    Returns:
      pandas DataFrame indexed by [PLANT_ID, SOURCE_KEY, DATE] with:
        ['actual_energy_kwh', 'expected_energy_kwh', 'energy_loss_kwh', 'performance_ratio']
    """
    df_eval = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_eval["DATE_TIME"]):
        df_eval["DATE_TIME"] = pd.to_datetime(df_eval["DATE_TIME"])

    df_eval["DATE"] = df_eval["DATE_TIME"].dt.date

    if p_expected is None:
        df_eval["P_expected"] = expected_power(df_eval)
    else:
        df_eval["P_expected"] = p_expected

    if actual_col in df_eval.columns:
        df_eval["P_actual"] = df_eval[actual_col]
    else:
        df_eval["P_actual"] = df_eval["DC_POWER"]

    # Daytime energy calculation per 15-minute interval: E = P * 0.25 kWh
    df_eval["actual_interval_kwh"] = df_eval["P_actual"] * 0.25
    df_eval["expected_interval_kwh"] = df_eval["P_expected"] * 0.25

    grouped = df_eval.groupby(["PLANT_ID", "SOURCE_KEY", "DATE"]).agg(
        actual_energy_kwh=("actual_interval_kwh", "sum"),
        expected_energy_kwh=("expected_interval_kwh", "sum"),
        count=("P_actual", "count"),
    ).reset_index()

    # Energy loss = expected - actual (clamped >= 0 for loss accounting)
    grouped["energy_loss_kwh"] = np.maximum(0.0, grouped["expected_energy_kwh"] - grouped["actual_energy_kwh"])
    grouped["performance_ratio"] = np.where(
        grouped["expected_energy_kwh"] > 0,
        grouped["actual_energy_kwh"] / grouped["expected_energy_kwh"],
        np.nan
    )

    return grouped


def inverter_ranking(df, p_expected=None, actual_col=TARGET_COL):
    """
    Ranks inverters by average performance ratio (actual/expected energy)
    and by total estimated energy loss (kWh).

    Returns:
      pandas DataFrame with columns:
        ['PLANT_ID', 'SOURCE_KEY', 'total_actual_kwh', 'total_expected_kwh',
         'total_energy_loss_kwh', 'overall_pr', 'rank_pr', 'rank_loss']
    """
    daily_summary = compute_daily_energy_summary(df, p_expected=p_expected, actual_col=actual_col)

    ranking_df = daily_summary.groupby(["PLANT_ID", "SOURCE_KEY"]).agg(
        total_actual_kwh=("actual_energy_kwh", "sum"),
        total_expected_kwh=("expected_energy_kwh", "sum"),
        total_energy_loss_kwh=("energy_loss_kwh", "sum"),
        days_monitored=("DATE", "nunique"),
    ).reset_index()

    ranking_df["overall_pr"] = np.where(
        ranking_df["total_expected_kwh"] > 0,
        ranking_df["total_actual_kwh"] / ranking_df["total_expected_kwh"],
        np.nan
    )

    # Inverter ranking: higher PR is better (rank 1 = best PR)
    # Higher loss is worse (rank 1 = highest loss)
    ranking_df["rank_pr"] = ranking_df["overall_pr"].rank(ascending=False, method="min").astype(int)
    ranking_df["rank_loss"] = ranking_df["total_energy_loss_kwh"].rank(ascending=False, method="min").astype(int)

    return ranking_df.sort_values(["PLANT_ID", "overall_pr"]).reset_index(drop=True)
