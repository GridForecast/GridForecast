# GridForecast

> Real-time probabilistic forecasting platform for electricity demand and renewable generation, with drift monitoring and automated retraining.

## Overview

GridForecast ingests live grid data (from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)), forecasts electricity demand and renewable generation with **calibrated uncertainty**, monitors data drift, retrains automatically, and exposes a dashboard plus a natural-language reporting layer.

## Why this project exists

Electricity is hard to store, so the grid has to match supply and demand almost minute by minute. Every forecast error has a cost: if demand is underestimated, expensive backup plants have to be switched on at the last moment; if it is overestimated, power is produced and wasted. As more of Spain's electricity comes from wind and sun, which depend on the weather, getting this right gets harder.

GridForecast answers a simple question: **how much electricity will Spain need tomorrow, and how sure are we?** It forecasts demand one day ahead, compares itself honestly against the grid operators' own published forecast, and attaches calibrated uncertainty to each prediction so a planner can see the risk, not just a single number.

It is also a portfolio project: a small team building, in the open, the kind of system that runs in industry, with live data, honest out-of-sample evaluation, CI, monitoring and a dashboard. The longer write-up is in [`docs/project-story.md`](./docs/project-story.md).

This repository is the single source of truth for the project. Before contributing, read [`CHARTER.md`](./CHARTER.md) for the vision, roles, methodology, and Definition of Done.

## Prerequisites

- **Python 3.11 or newer**
- **Git**
- An **ENTSO-E API token** — free, but takes ~3 working days to obtain. See [Data source](#data-source) below.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/GridForecast/GridForecast.git
cd GridForecast
```

### 2. Create and activate a virtual environment

A virtual environment keeps this project's dependencies isolated from the rest of your system.

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

When active, your terminal prompt shows `(.venv)`. Run `deactivate` to exit.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Secrets (like the API token) never go in the code or in Git. They live in a local `.env` file that is ignored by version control.

```bash
cp .env.example .env
```

Then open `.env` and paste your ENTSO-E token:

```
ENTSOE_API_TOKEN=your_token_here
```

> **Never commit `.env`.** It contains your personal token. The `.gitignore` already excludes it — keep it that way.

### 5. Verify the setup

```bash
python -c "import entsoe, pandas, dotenv; print('Environment OK')"
```

If you see `Environment OK`, you're ready to work.

## Running the pipeline

One command does everything below (first time: add `--start 2024-01-01 --end 2026-12-01`):

```bash
python src/run_pipeline.py
```

Or step by step:

```bash
# 1. Raw (bronze) layer: download from ENTSO-E
python src/ingest.py                                        # last 7 days
python src/ingest.py --start 2024-01-01 --end 2026-12-01    # historical backfill (a few minutes)
python src/ingest_weather.py --start 2024-01-01 --end 2026-12-01   # day-ahead temperature (Open-Meteo, optional)

# 2. Silver layer: clean, align and combine every raw pull (and weather, if present) into one table
python src/build_silver.py

# 3. Day-ahead models for demand, solar and wind, scored walk-forward against
#    naive rules and ENTSO-E's official forecasts, with conformal prediction intervals
python src/train_baseline.py --target all --test-days 28 --calib-days 28

# 4. Dashboard: actual vs our forecast vs ENTSO-E, per target
streamlit run app/dashboard.py
```

The model needs at least `14 + test-days + calib-days` days of history, so run the backfill once first.

Tests: `python -m pytest -q`.
Results are written to `reports/<target>_metrics.md`.

## Dashboard

```bash
streamlit run app/dashboard.py
```

Five tabs compare our forecasts with reality and with ENTSO-E's official ones: overview, forecast, errors, uncertainty and generation mix. To see a full year instead of only the last 28 days, first run:

```bash
python src/train_baseline.py --target all --test-days 365 --refit-every 30 --tag year
```

![Overview tab: error of GridForecast and ENTSO-E for demand, solar and wind](docs/img/dashboard-overview.png)

![Forecast tab: actual demand, our forecast with its uncertainty bands, and ENTSO-E's forecast](docs/img/dashboard-forecast.png)

The full-year test overlaps the period used to tune the model. On the last 28 days, which were not used for tuning, our edge over ENTSO-E is a statistical tie. Details in [`docs/project-story.md`](./docs/project-story.md).

## Project structure

```
GridForecast/
├── CHARTER.md          # Vision, roles, methodology, Definition of Done
├── README.md           # This file
├── requirements.txt    # Python dependencies
├── .env.example        # Template for environment variables (copy to .env)
├── .gitignore          # Files Git should ignore
├── src/                # Pipeline: ingestion, silver layer, models
├── app/                # Streamlit dashboard
├── reports/            # Result tables
├── docs/               # Project story and screenshots
├── data/               # Local data (ignored by Git)
└── notebooks/          # Exploratory notebooks
```

Directories like `src/`, `data/`, and `notebooks/` are created as work begins; they may not all exist yet.

## Data source

GridForecast uses the **ENTSO-E Transparency Platform**, the official open dataset of the European electricity grid, published under EU Regulation 543/2013. Data is free to use, including commercially, provided ENTSO-E is credited as the source.

To get API access:

1. Register a free account at [transparency.entsoe.eu](https://transparency.entsoe.eu/).
2. Email `transparency@entsoe.eu` with the subject `RESTful API access` and your registered email in the body. Access is granted within ~3 working days.
3. Sign in, go to **My Account**, and generate a token. **Copy it immediately** — it is shown only once.
4. Paste the token into your local `.env` file (step 4 above).

## Development workflow

We work on GitHub with two-week sprints and a Kanban board. In short:

- Every task is a GitHub **Issue** on the project board.
- Work happens on a **branch**, never directly on `main`.
- Changes are merged via **Pull Request** with **at least one peer review**.
- A task is done only if it meets the Definition of Done in [`CHARTER.md`](./CHARTER.md).

## Dependencies

Dependencies are intentionally minimal — only what the current milestone needs. scikit-learn arrived with the baseline model and Streamlit with the dashboard prototype; MLflow, etc. will be added at their defined milestones, not up front.

Once your environment works, lock exact versions for reproducibility:

```bash
pip freeze > requirements.txt
```

## License & attribution

Data © ENTSO-E, used under EU Regulation 543/2013. Attribution to ENTSO-E as the source is required.

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
