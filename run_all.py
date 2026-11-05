"""
Master Orchestration Script for Solar Power Generation Forecasting & Optimization.
Usage:
    python run_all.py --stage [preprocess|train|optimize|all] [--quick]

Flags:
    --stage:
        - preprocess: Data loader audit, inner merge, DC scale correction, and EDA plots.
        - train: Features, chronological split, LR / RF / XGBoost training, evaluation, ablation, and model report.
        - optimize: Performance analysis, inverter degradation, failure detection rules, and recommendations (Part 3).
        - all: Runs preprocess, train, and optimize sequentially.
    --quick:
        - Small run mode (data downsampling, 3 XGBoost trials, small forests) writing strictly to OUTPUT_ROOT/_quick/.
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from src.config import ensure_directories
from src.preprocess import run_preprocess_and_checks
from src.eda_plots import generate_eda_figures
from src.train import run_train_stage
from src.evaluate import run_evaluation_stage
from src.report import run_reporting_stage

def stage_preprocess(quick=False):
    print(f"\n{'='*30} STAGE: PREPROCESS (quick={quick}) {'='*30}")
    combined_df, validity_summary = run_preprocess_and_checks(quick=quick)
    generate_eda_figures(quick=quick)
    print(f"Preprocess stage completed successfully. Clean records: {len(combined_df):,}")

def stage_train(quick=False):
    print(f"\n{'='*30} STAGE: TRAIN (quick={quick}) {'='*30}")
    # 1. Train models (LR, RF, XGB with tuning log)
    run_train_stage(quick=quick)
    # 2. Evaluate all models, per-plant sanity, weather ablation
    run_evaluation_stage(quick=quick)
    # 3. Diagnostic figures, model selection, metadata, model_report.md
    best_name, metadata = run_reporting_stage(quick=quick)
    print(f"Train stage completed successfully. Selected Best Model: {best_name}")

def stage_optimize(quick=False):
    print(f"\n{'='*30} STAGE: OPTIMIZE (quick={quick}) {'='*30}")
    from src.run_optimization import run_optimization_pipeline
    run_optimization_pipeline(quick=quick)
    print("Optimize stage completed successfully.")

def main():
    parser = argparse.ArgumentParser(description="Run Solar Power Project Pipeline")
    parser.add_argument(
        "--stage",
        choices=["preprocess", "train", "optimize", "all"],
        default="all",
        help="Pipeline stage to execute"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        default=False,
        help="Run in fast lightweight mode writing exclusively into _quick/"
    )
    args = parser.parse_args()

    ensure_directories(quick=args.quick)

    if args.stage in ["preprocess", "all"]:
        stage_preprocess(quick=args.quick)
    if args.stage in ["train", "all"]:
        stage_train(quick=args.quick)
    if args.stage in ["optimize", "all"]:
        stage_optimize(quick=args.quick)

if __name__ == "__main__":
    main()
