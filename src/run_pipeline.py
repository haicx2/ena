"""One command for the whole pipeline, from the raw CSVs to the report:

    python src/run_pipeline.py

Steps (each is also runnable on its own):
  1. prepare_data.py  raw CSVs -> data/parquet/*.parquet
  2. explore.py       data facts and figures -> reports/eda_summary.json, reports/figures/
  3. evaluate.py      time-based held-out evaluation -> reports/metrics.json
  4. predict.py       final model on all labeled data -> validation_predictions.csv,
                      data/december_chart_inputs.csv (predicted_rate filled)
  5. score.py         the company's scorer -> scorer_results/candidate_december.png
  6. report.py        reports/freight_rate_report.docx
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["src/prepare_data.py"],
    ["src/explore.py"],
    ["src/evaluate.py"],
    ["src/predict.py"],
    ["score.py", "--predictions", "validation_predictions.csv", "--december-predictions", "data/december_chart_inputs.csv"],
    ["src/report.py"],
]


def main() -> None:
    for step in STEPS:
        print(f"\n=== {' '.join(step)} ===", flush=True)
        start = time.perf_counter()
        subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
        print(f"--- done in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
