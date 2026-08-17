"""Basic deployment sanity checks for the Conflict Risk Model.

Run with: python verify_deployment.py
This checks the files/paths that Streamlit Cloud must see before app.py starts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
required = [
    "app.py",
    "requirements.txt",
    ".streamlit/config.toml",
    "src/__init__.py",
    "src/feature_engineering.py",
    "src/data_loader.py",
    "src/train_model.py",
    "model/conflict_risk_model.joblib",
    "data/predictions.csv",
]

missing = [p for p in required if not (ROOT / p).exists()]
if missing:
    print("FAIL - missing files:")
    for p in missing:
        print("  -", p)
    raise SystemExit(1)

print("PASS - repository structure is ready for Streamlit deployment.")
print("Set Streamlit Cloud Python version to 3.11 (3.12 fallback).")
print("Main file: app.py")
