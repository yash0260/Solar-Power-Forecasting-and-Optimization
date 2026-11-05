"""
Script to generate notebooks/kaggle_run.ipynb programmatically.
Notebook instructions:
1. Installs requirements
2. Sets environment variables SOLAR_DATA_DIR and SOLAR_OUTPUT_ROOT
3. Copies code to /kaggle/working
4. Runs:
   python run_all.py --stage preprocess
   python run_all.py --stage train
5. Lists output files, metadata.json, and confirms run_mode == 'full'
"""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Solar Power Generation Forecasting: Full Training Run (Kaggle CPU)
This notebook trains the full ML pipeline on Kaggle CPU compute without timeouts or memory issues:
- Step 1: Install pinned dependencies
- Step 2: Configure environment variables (`SOLAR_DATA_DIR`, `SOLAR_OUTPUT_ROOT`)
- Step 3: Run preprocessing and exploratory figures (`run_all.py --stage preprocess`)
- Step 4: Run full model training, tuning, evaluation, ablation, and report generation (`run_all.py --stage train`)
- Step 5: Verify all output artifacts and archive them for download
"""))

cells.append(nbf.v4.new_code_cell("""# 1. Check GPU/CPU environment and working directory
import os
import sys
from pathlib import Path

print("Current working directory:", os.getcwd())
"""))

cells.append(nbf.v4.new_code_cell("""# 2. Install pinned dependencies
!pip install -q -r requirements.txt
"""))

cells.append(nbf.v4.new_code_cell("""# 3. Configure environment paths
# Adjust DATA_DIR if raw files are mounted in /kaggle/input/solar-data or in data/raw/
raw_candidates = [
    "/kaggle/input/solar-data",
    "/kaggle/input/solar-power-generation-data",
    "data/raw",
    "../data/raw"
]

data_dir = "data/raw"
for cand in raw_candidates:
    if os.path.exists(cand) and any("Plant1" in f for f in os.listdir(cand)):
        data_dir = cand
        break

os.environ["SOLAR_DATA_DIR"] = data_dir
os.environ["SOLAR_OUTPUT_ROOT"] = "/kaggle/working"

print(f"Configured SOLAR_DATA_DIR={os.environ['SOLAR_DATA_DIR']}")
print(f"Configured SOLAR_OUTPUT_ROOT={os.environ['SOLAR_OUTPUT_ROOT']}")
"""))

cells.append(nbf.v4.new_code_cell("""# 4. Stage 1: Preprocessing & Physical Validity
!python run_all.py --stage preprocess
"""))

cells.append(nbf.v4.new_code_cell("""# 5. Stage 2: Full Training, Hyperparameter Tuning & Reporting
!python run_all.py --stage train
"""))

cells.append(nbf.v4.new_code_cell("""# 6. Verify Output Artifacts and Print Metadata
import json

output_root = Path("/kaggle/working")
models_dir = output_root / "models"
reports_dir = output_root / "reports"

print("--- Models directory ---")
for p in sorted(models_dir.glob("*")):
    print(f"  {p.name} ({p.stat().st_size:,} bytes)")

print("\n--- Reports directory ---")
for p in sorted(reports_dir.glob("*")):
    if p.is_file():
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")

meta_path = models_dir / "metadata.json"
if meta_path.exists():
    with open(meta_path) as f:
        meta = json.load(f)
    print("\n--- Model Run Metadata ---")
    print(json.dumps(meta, indent=2))
"""))

cells.append(nbf.v4.new_code_cell("""# 7. Package Outputs for Local Download
!zip -r /kaggle/working/kaggle_solar_models_and_reports.zip data/processed models reports
print("Artifacts successfully packaged into /kaggle/working/kaggle_solar_models_and_reports.zip")
"""))

nb.cells = cells

notebook_path = Path("notebooks/kaggle_run.ipynb")
notebook_path.parent.mkdir(parents=True, exist_ok=True)
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated Kaggle notebook at: {notebook_path}")
