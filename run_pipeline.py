"""
run_pipeline.py — Run all steps in order
==========================================
One command to run the full pipeline end to end.

Run:  python run_pipeline.py
"""

import subprocess
import sys

steps = [
    ("ETL",      "etl.py"),
    ("Analysis", "analysis.py"),
    ("Model",    "model.py"),
    ("Visuals",  "visuals.py"),
]

for name, script in steps:
    print(f"\n{'─'*50}")
    print(f"  Running: {name} ({script})")
    print(f"{'─'*50}")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\n {name} failed. Fix the error above before continuing.")
        sys.exit(1)

print("\n" + "="*50)
print("Complete!")
print("  Check outputs/ for model, metrics, and charts.")
print("="*50)
