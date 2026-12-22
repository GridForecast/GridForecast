"""
Run the whole GridForecast pipeline with one command.

    raw (ENTSO-E) -> raw (weather) -> silver -> models (demand, solar, wind)

Usage:
    python src/run_pipeline.py                                   # last 7 days, then retrain
    python src/run_pipeline.py --start 2024-01-01 --end 2026-12-01   # first-time backfill
    python src/run_pipeline.py --skip-ingest                     # rebuild + retrain only

Each step runs as its own process, exactly as if typed by hand, and the
pipeline stops at the first step that fails. The weather step is optional: if
Open-Meteo is unreachable, the run continues without temperature.
"""

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent  # scripts live next to this file; run from the repo root


def step(args: list[str], optional: bool = False) -> None:
    print(f"\n>>> python {' '.join(args)}", flush=True)
    script, *rest = args
    result = subprocess.run([sys.executable, str(SRC / Path(script).name), *rest], check=False)
    if result.returncode != 0:
        if optional:
            print(f"(optional step failed with code {result.returncode}; continuing)")
            return
        raise SystemExit(f"Step failed with code {result.returncode}: {' '.join(args)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ingestion, silver and models.")
    parser.add_argument("--start", help="Backfill start, YYYY-MM-DD")
    parser.add_argument("--end", help="Backfill end, YYYY-MM-DD")
    parser.add_argument("--skip-ingest", action="store_true", help="Use the raw data on disk")
    parser.add_argument("--test-days", default="28")
    parser.add_argument("--calib-days", default="28")
    args = parser.parse_args()

    window = []
    if args.start:
        window += ["--start", args.start]
    if args.end:
        window += ["--end", args.end]

    if not args.skip_ingest:
        step(["src/ingest.py", *window])
        step(["src/ingest_weather.py", *window], optional=True)
    step(["src/build_silver.py"])
    step(["src/train_baseline.py", "--target", "all",
          "--test-days", args.test_days, "--calib-days", args.calib_days])
    print("\nDone. Results in reports/; dashboard: streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
