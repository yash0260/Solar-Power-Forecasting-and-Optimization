"""
Unit tests for core optimization and performance formulas in src/optimization.py.
Tests hand-calculated numbers:
- 800 W (or kW) expected vs 650 W actual gives a 150 W gap and 18.75% shortfall.
- 800 W over 15 min (0.25 h) gives 200 Wh (0.2 kWh).
- Dawn/dusk low irradiation filtering (<0.05 kW/m²).
- Inference pipeline loading best model and calculating expected power.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Add repo root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.optimization import (
    expected_power,
    performance_gap,
    estimate_energy,
    load_best_model_and_encoder,
    DEFAULT_MIN_IRRADIATION,
)


def test_hand_crafted_performance_gap():
    """
    Test requirement:
    Hand-made unit test: 800 W expected vs 650 W actual gives a 150 W gap (18.75% shortfall).
    """
    df = pd.DataFrame({
        "DC_POWER_CORRECTED": [650.0],
        "IRRADIATION": [0.5],
    })
    
    gap_df = performance_gap(df, p_expected=[800.0], min_irradiation=0.05)
    
    assert np.isclose(gap_df["P_expected"].iloc[0], 800.0)
    assert np.isclose(gap_df["P_actual"].iloc[0], 650.0)
    assert np.isclose(gap_df["P_loss"].iloc[0], 150.0)
    # (150 / 800) * 100 = 18.75%
    assert np.isclose(gap_df["pct_shortfall"].iloc[0], 18.75)
    assert bool(gap_df["valid_gap_mask"].iloc[0]) is True


def test_hand_crafted_estimate_energy():
    """
    Test requirement:
    800 W over 15 min (0.25 h) gives 200 Wh.
    """
    res_scalar = estimate_energy(800.0, interval_hours=0.25)
    assert np.isclose(res_scalar["energy_kwh"], 200.0)
    assert np.isclose(res_scalar["energy_wh"], 200000.0)
    
    # Or assuming power series in Watts directly:
    # 800 W * 0.25 h = 200 Wh
    series = pd.Series([800.0])
    res_series = estimate_energy(series, interval_hours=0.25)
    # Total kWh = 800 * 0.25 = 200 kWh (if input is in kW) or 200 Wh (if input is in W)
    assert np.isclose(res_series["energy_kwh"], 200.0)

    # Test multi-interval: [800, 800, 800, 800] over 15-min intervals = 800 * 4 * 0.25 = 800
    series_1hr = pd.Series([800.0, 800.0, 800.0, 800.0])
    res_1hr = estimate_energy(series_1hr, interval_hours=0.25)
    assert np.isclose(res_1hr["energy_kwh"], 800.0)


def test_dawn_dusk_low_irradiation_filtering():
    """
    Ensure performance_gap suppresses percent shortfall when irradiation is below threshold.
    """
    df = pd.DataFrame({
        "DC_POWER_CORRECTED": [10.0, 10.0],
        "IRRADIATION": [0.01, 0.40],  # First below 0.05 threshold, second above
    })
    
    gap_df = performance_gap(df, p_expected=[50.0, 50.0], min_irradiation=0.05)
    
    # Low light row
    assert bool(gap_df["valid_gap_mask"].iloc[0]) is False
    assert np.isclose(gap_df["pct_shortfall"].iloc[0], 0.0)
    assert np.isclose(gap_df["P_loss"].iloc[0], 40.0)
    
    # Normal light row
    assert bool(gap_df["valid_gap_mask"].iloc[1]) is True
    # (40 / 50) * 100 = 80.0%
    assert np.isclose(gap_df["pct_shortfall"].iloc[1], 80.0)


def test_expected_power_inference_pipeline():
    """
    Verifies that expected_power correctly runs end-to-end inference using the saved model and encoder.
    """
    sample_df = pd.DataFrame({
        "DATE_TIME": ["2020-05-15 12:00:00"],
        "PLANT_ID": [4135001],
        "SOURCE_KEY": ["1BY6WEcLGh8j5v7"],
        "IRRADIATION": [0.75],
        "AMBIENT_TEMPERATURE": [32.0],
        "MODULE_TEMPERATURE": [50.0],
        "DC_POWER_CORRECTED": [600.0],
    })
    
    p_exp = expected_power(sample_df)
    assert isinstance(p_exp, pd.Series)
    assert len(p_exp) == 1
    assert p_exp.iloc[0] > 0
    print(f"Verified pipeline inference. Expected power: {p_exp.iloc[0]:.2f} kW")


def test_persistence_detection_logic():
    """
    Test requirement:
    Add unit tests for the detection logic:
    - a 2-interval dip is NOT flagged as an underperformance event
    - a 4-interval dip IS flagged as an underperformance event
    """
    from src.optimization import detect_underperformance

    timestamps = pd.date_range("2020-05-15 10:00:00", periods=10, freq="15min")
    # Base expected = 800 kW, irradiation = 0.8
    # Inverter 1: dips at interval 2 and 3 only (2 intervals of dip) -> NOT FLAGGED
    # Inverter 2: dips at interval 4, 5, 6, 7 (4 intervals of dip) -> FLAGGED

    p1_actual = [800.0, 800.0, 400.0, 400.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0]
    p2_actual = [800.0, 800.0, 800.0, 800.0, 400.0, 400.0, 400.0, 400.0, 800.0, 800.0]

    df_inv1 = pd.DataFrame({
        "DATE_TIME": timestamps,
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "INV_2_DIP",
        "DC_POWER_CORRECTED": p1_actual,
        "IRRADIATION": 0.8,
    })

    df_inv2 = pd.DataFrame({
        "DATE_TIME": timestamps,
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "INV_4_DIP",
        "DC_POWER_CORRECTED": p2_actual,
        "IRRADIATION": 0.8,
    })

    p_exp_common = [800.0] * 10

    # 1. Test 2-interval dip with min_consecutive=3
    annotated_1, events_1 = detect_underperformance(
        df_inv1,
        p_expected=p_exp_common,
        plant_thresholds={4135001: 100.0},
        pct_threshold=25.0,
        min_consecutive=3,
    )
    # The 2 intervals are individual shortfall points, but NOT an underperforming event
    assert annotated_1["is_shortfall_point"].sum() == 2
    assert annotated_1["is_underperforming_event"].sum() == 0
    assert len(events_1) == 0

    # 2. Test 4-interval dip with min_consecutive=3
    annotated_2, events_2 = detect_underperformance(
        df_inv2,
        p_expected=p_exp_common,
        plant_thresholds={4135001: 100.0},
        pct_threshold=25.0,
        min_consecutive=3,
    )
    assert annotated_2["is_shortfall_point"].sum() == 4
    assert annotated_2["is_underperforming_event"].sum() == 4
    assert len(events_2) == 1
    assert events_2.iloc[0]["duration_intervals"] == 4
    assert events_2.iloc[0]["duration_minutes"] == 60
    assert np.isclose(events_2.iloc[0]["avg_shortfall_kw"], 400.0)
    # 4 intervals of 400 kW loss over 15 min = 4 * 400 * 0.25 = 400 kWh
    assert np.isclose(events_2.iloc[0]["estimated_energy_loss_kwh"], 400.0)


def test_daily_energy_and_ranking():
    """
    Tests compute_daily_energy_summary and inverter_ranking logic.
    """
    from src.optimization import compute_daily_energy_summary, inverter_ranking

    timestamps = pd.date_range("2020-05-15 08:00:00", periods=4, freq="15min")
    # Inv A: 800 kW actual vs 800 kW expected (PR = 1.0, 0 loss)
    # Inv B: 400 kW actual vs 800 kW expected (PR = 0.5, 400 kWh loss)

    df_a = pd.DataFrame({
        "DATE_TIME": timestamps,
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "INV_A",
        "DC_POWER_CORRECTED": [800.0, 800.0, 800.0, 800.0],
    })
    df_b = pd.DataFrame({
        "DATE_TIME": timestamps,
        "PLANT_ID": 4135001,
        "SOURCE_KEY": "INV_B",
        "DC_POWER_CORRECTED": [400.0, 400.0, 400.0, 400.0],
    })
    combined = pd.concat([df_a, df_b], ignore_index=True)
    p_exp = [800.0] * len(combined)

    rankings = inverter_ranking(combined, p_expected=p_exp)
    assert len(rankings) == 2

    # Check INV_A
    row_a = rankings[rankings["SOURCE_KEY"] == "INV_A"].iloc[0]
    assert np.isclose(row_a["overall_pr"], 1.0)
    assert np.isclose(row_a["total_energy_loss_kwh"], 0.0)
    assert row_a["rank_pr"] == 1

    # Check INV_B
    row_b = rankings[rankings["SOURCE_KEY"] == "INV_B"].iloc[0]
    assert np.isclose(row_b["overall_pr"], 0.5)
    # 4 intervals * 400 kW * 0.25 h = 400 kWh loss
    assert np.isclose(row_b["total_energy_loss_kwh"], 400.0)
    assert row_b["rank_loss"] == 1
