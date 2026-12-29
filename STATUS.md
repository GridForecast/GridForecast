# GridForecast — Project Status

> **Living context document.** This file is the running memory of the project: where
> things stand, how we work, and what comes next. Read it first when picking the project
> back up after a break, and update it whenever something material changes (a layer
> shipped, a decision made, a convention learned). It complements — it does not replace —
> `CHARTER.md` (the fixed vision and rules).

**Last updated:** 2026-12-22

---

## 1. What GridForecast is

A portfolio project (3-person team) that forecasts **Spanish electricity demand and
renewable generation** with **calibrated uncertainty**, built as a running,
production-grade system rather than a one-off notebook.

- **Purpose (the *why*):** show the full modern data-science lifecycle — live data
  pipeline, probabilistic model, deployment, monitoring, tests/CI, and a public
  dashboard — so each member can point a recruiter at something that *runs* and is
  verifiable. The differentiator is the **engineering around the model**, not the model
  in isolation.
- **Data source:** [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) —
  official open EU grid data (Reg. 543/2013), country `ES`, 15-minute resolution. Free,
  attribution to ENTSO-E required.
- **Honesty guardrail:** only quote numbers from `reports/`, always with their period and
  the caveats in section 8. ENTSO-E's official day-ahead forecast is the **baseline to beat**.

## 2. Current status

| Area | State | Notes |
|------|-------|-------|
| Repo, docs, CI | ✅ Done | `CHARTER.md`, `README.md`, `CLAUDE.md`, branch protection, GitHub Actions running `ruff` |
| Data source + API access | ✅ Done | ENTSO-E chosen; token obtained and stored in local `.env` |
| Raw / bronze ingestion | ✅ Done | `src/ingest.py` — load, generation, wind/solar forecast, **ENTSO-E load forecast**; `--start/--end` for backfills |
| EDA | ✅ Done | `notebooks/02_eda.ipynb` — seasonality, generation mix, forecast-vs-actual, data quality |
| Silver layer | ✅ Done | `src/build_silver.py` — combines every raw pull (newest wins), adds `fcst_load` |
| Historical backfill | ✅ Done | 2024-01-01 to 2026-11-30, 102,088 rows in silver; ENTSO-E published no wind/solar forecast on 9 days (e.g. 2026-11-06..12) |
| Demand model | ✅ Scored on real data | `src/train_baseline.py`: applies half of a learned correction to ENTSO-E's forecast; results in section 8 |
| Temperature feature | ✅ Runs on the live API | `src/ingest_weather.py`: Open-Meteo *previous-day* forecasts, 6 cities, population-weighted; small effect, see section 8 |
| Solar + wind models | ✅ Scored on real data | `--target solar/wind/all`; learns ENTSO-E's forecast error; results in section 8 |
| Calibrated intervals (conformal) | ✅ Checked on real data | Within 1.5 points of the 80%/90% targets over a year; low on wind in November 2026 |
| Model tests | 🟨 Local only | `tests/` (pytest) pass locally; CI on this branch only runs `ruff`. The CI test job is in Eliseo's PR #19 |
| Monitoring design | 🟨 Draft | `docs/monitoring-design.md` for Eliseo to review/own; branch `docs/monitoring-design` |
| Dashboard | ✅ Done | `app/dashboard.py` + `app/charts.py` (Streamlit, Altair): overview, forecast, errors, uncertainty, generation mix; branch `feat/dashboard-v2` |
| Project narrative | ✅ Drafted | "Why" section in README + `docs/project-story.md` |
| Deployment | ⬜ Pending | Later milestone (Eliseo) |
| Drift monitoring + retraining | ⬜ Pending | Later milestone (Eliseo) |
| LLM reporting layer | ⬜ Stretch | Ambitious goal, cut first if time is tight |

## 3. Architecture & data flow

Medallion architecture:

```
ENTSO-E API
    │  src/ingest.py
    ▼
data/raw/es/<type>/*.parquet        # bronze: raw pulls, one Parquet per window
    │  src/build_silver.py
    ▼
data/silver/es_silver_<start>_<end>.parquet   # silver: cleaned, aligned, 0 nulls, model-ready
    │  src/train_baseline.py  (walk-forward, day-ahead)
    ▼
reports/<target>_metrics.md   ─►  (next: conformal intervals)  ─►  [ dashboard ] / [ monitoring ] / [ LLM report ]
```

- **Raw:** three feeds — `load`, `generation`, `wind_solar_forecast` — saved verbatim as
  Parquet under `data/raw/es/<type>/`.
- **Silver:** `build_silver.py` takes the latest raw file of each feed, cleans columns
  (drops all-zero generation types for Spain, slugs names to `demand` / `gen_*` / `fcst_*`),
  inner-joins them on the timestamp index, sorts, and writes one tidy table. Validated on
  real data: **663 rows × 19 columns, 0 nulls, all float64**; passes `ruff check`.

## 4. Repo map

```
GridForecast/
├── CHARTER.md              # Fixed vision, roles, methodology, Definition of Done
├── STATUS.md               # This file — living project status
├── README.md               # Setup + data source + workflow
├── CLAUDE.md               # Rules for Claude Code in this repo
├── requirements.txt        # Prod deps (ingestion phase, minimal)
├── requirements-dev.txt    # Dev deps (jupyterlab, nbstripout, matplotlib, ruff)
├── .env.example            # Template for the API token (real .env is gitignored)
├── .gitignore / .gitattributes
├── .github/workflows/ci.yml   # ruff check on push/PR to main
├── src/
│   ├── ingest.py           # Raw-layer ingestion from ENTSO-E (--start/--end)
│   ├── ingest_weather.py   # Day-ahead temperature forecasts (Open-Meteo)
│   ├── run_pipeline.py     # One command: ingest -> weather -> silver -> all models
│   ├── build_silver.py     # Silver layer
│   └── train_baseline.py   # Day-ahead models (demand/solar/wind) + walk-forward metrics
├── app/dashboard.py        # Streamlit dashboard prototype
├── docs/project-story.md   # Portfolio write-up (why / how / what we can claim)
├── reports/                # Committed result tables (baseline_metrics.md)
├── notebooks/
│   ├── 01_entsoe_api_connection.ipynb   # How we connect to the API (guide)
│   └── 02_eda.ipynb                     # Exploratory data analysis
└── data/                   # Gitignored — never committed
```

## 5. Team & roles (3 people)

| Member | Role | Owns |
|--------|------|------|
| **Jalil** | Data & Infra + Modeling (tech lead, budget owner) | Ingestion, storage, silver, and the forecasting model |
| **Eliseo** | MLOps & Monitoring | CI/CD, deployment, drift detection, retraining; co-reviewer of modeling |
| **David** | Product & GenAI | Dashboard, docs, narrative; LLM layer (stretch) |

> Willy (original Modeling lead) left; his role was absorbed into Jalil's because ingestion
> and modeling happen in sequence, not in parallel.

## 6. Tech stack & milestones

- **Now (ingestion/data):** Python 3.11+, pandas, pyarrow/Parquet, entsoe-py, python-dotenv.
- **Dev:** jupyterlab, nbstripout, matplotlib, ruff.
- **Modeling:** scikit-learn (HistGradientBoosting) added; seasonal-naive baselines,
  walk-forward validation. Next: conformal prediction for calibrated intervals.
- **Later:** MLflow (tracking), Streamlit (dashboard), Azure (serverless, scale-to-zero).
- **Rule:** add a dependency only when its milestone arrives, then update `requirements.txt`.

## 7. Conventions & gotchas (read before touching git)

- **Branch protection:** no direct push to `main`. Work on a branch → Pull Request →
  **one peer review** → merge.
- **English only** across the repo (code, comments, docs, notebooks) from now on.
- **Secrets:** the ENTSO-E token lives only in the local `.env` (gitignored). Never commit
  it; `.env.example` is the public template.
- **`data/` is gitignored** — raw and silver Parquet files never get committed.
- **CI:** GitHub Actions runs `python -m ruff check .` on every push/PR to `main`. Keep it
  green.
- **Work split:** Claude commits from the Linux VM on Jalil's machine; **Jalil pushes and
  opens PRs from his own PowerShell** (GitHub credentials live there).
- **nbstripout filter breaks git in the VM.** The repo has an `nbstripout` filter on
  `*.ipynb`; in the Linux VM it points at a Windows Python path that doesn't resolve, so any
  `git checkout` / `reset` / `switch` that touches a notebook fails. Always run git in the
  VM with the filter bypassed:
  ```
  git -c filter.nbstripout.clean=cat -c filter.nbstripout.smudge=cat -c filter.nbstripout.required=false <command>
  ```
- **Device delete permission resets each session.** If git complains about
  `.git/index.lock` ("Operation not permitted"), re-grant delete permission for the folder,
  then `rm -f .git/index.lock`.
- **Notebook outputs:** keep them stripped before committing (the filter does this on
  Windows). Never commit a notebook with the API token visible in any cell output.

## 8. Where we left off / next step

**2026-12-22.** First results on real data. MAE in MW, every model scored on the same quarter-hours:

| Target | Period | GBM | ENTSO-E | Gain vs ENTSO-E (95% CI) | Naive 24h / 168h | 80% / 90% interval coverage |
|---|---|---:|---:|---:|---:|---:|
| Demand | year | **373** | 382 | 2.4% (0.7 to 4.1) | 1910 / 1423 | 79.7 / 89.2 |
| Solar | year | **660** | 923 | 28.6% (23.8 to 33.3) | 1177 / 1579 | 80.3 / 89.6 |
| Wind | year | **711** | 989 | 28.0% (19.7 to 35.4) | 2514 / 3703 | 79.1 / 88.7 |
| Demand | last 28 days | 363 | 368 | 1.5% (-3.3 to 5.0) | 1908 / 1258 | 76.9 / 87.5 |
| Solar | last 28 days | 400 | 402 | 0.5% (-9.6 to 7.3) | 1155 / 1139 | 85.8 / 93.4 |
| Wind | last 28 days | 680 | 699 | 2.7% (-2.2 to 8.8) | 3754 / 4638 | 73.4 / 84.3 |

- Year: 365 forecast days ending 2026-11-30, refit every 30 days. Last 28 days: refit daily. Confidence intervals: bootstrap over 7-day blocks.
- **Caveat:** the year overlaps the validation year (2025-10-11 to 2026-10-05) used to pick the model settings. The last 28 days were not used to pick them; there the gain is a statistical tie.
- The solar and wind gain comes from months when ENTSO-E's forecast is strongly biased (wind in February 2026: +2,133 MW on average). Curtailment is a plausible cause, not verified yet.
- Interval coverage on wind is 5.7 to 6.6 points low in November, against about 1 point over the year.
- Temperature helps when ENTSO-E's demand forecast is not an input (validation MAE 741 to 682), but adds almost nothing on top of it (375.8 to 374.7).
- **Adaptive intervals (2026-12-27): built, off by default** (`--aci-gamma`, default 0). The step size 0.02 was picked on data before 2026-09-01 and then checked once on 2026-09-01 to 2026-11-30. Worst 28-day coverage of the 90% interval, static to adaptive: demand 85.3 to 86.1, solar 87.3 to 86.0, wind 81.5 to 83.9; mean width +3.5%, -3.6%, +6.6%. For the 80% interval: 74.6 to 74.4, 78.2 to 74.9, 69.2 to 69.7. The gain is not consistent, so the static intervals stay.
- **Yearly coverage hides bad months.** In its worst 28 days of the year, the static 90% interval covered 80.7% (demand), 75.2% (solar) and 79.2% (wind).

Reproduce with `python src/run_pipeline.py --start 2024-01-01 --end 2026-12-01` (last 28 days)
and `python src/train_baseline.py --target all --test-days 365 --refit-every 30 --tag year`.

All the model work is in one pull request (`feat/weather` into `main`, PR #20).
`docs/monitoring-design` is a separate branch, to merge into PR #19.

**Next steps, in order:**
1. Review and merge PR #19 and PR #20.
2. Find out why ENTSO-E's wind and solar forecasts are biased in some months (curtailment?).
3. `src/monitor.py` (data checks + daily scoring), per the monitoring design.
4. Wind intervals are still too narrow in November; adaptive intervals helped only partly.

**Proposed tasks for the team (2026-12-15):**
- **Eliseo:** review the baseline and CI PRs (leakage, validation); close PR #17 and delete
  `prueba-github-actions` + `feat/silver-layer`. The CI tests and the monitoring design
  were drafted by Claude on 2026-12-15: Eliseo reviews, decides the open questions in
  `docs/monitoring-design.md`, and owns building `src/monitor.py` + the daily cron job.
- **David:** ~~Streamlit prototype + *why* write-up~~ drafted by Claude on 2026-12-15
  (branch `feat/dashboard`, stacked on `feat/baseline-model`). David: review that PR, run
  the dashboard on real data, polish the wording, and own it from here.

Minor housekeeping still open: delete the stale remote branches `feat/silver-layer` and
`prueba-github-actions` (and close PR #17).

## 9. History (merged work)

- Sprint 0: org/repo, branch protection, Projects board, README, charter, data-source
  decision, Azure budget setup.
- Raw ingestion script + API-connection notebook.
- Generation + wind/solar-forecast feeds added; raw layer structured as medallion bronze.
- Repo translated to English (PR #14/#15); EDA notebook (PR #16).
- CI workflow with ruff added by Eliseo.
- **Silver layer merged (PR #18).**
- 2026-12-15: backfill-ready ingestion, load-forecast feed, baseline model (branch `feat/baseline-model`).
- 2026-12-15: Streamlit dashboard prototype + project narrative (branch `feat/dashboard`).
- 2026-12-15: conformal intervals, model tests in CI, monitoring design draft.
- 2026-12-22: solar + wind targets, per-hour conformal intervals, Spanish holidays feature, dashboard target selector (branch `feat/renewables`).
- 2026-12-22: day-ahead temperature feature from Open-Meteo (branch `feat/weather`).
- 2026-12-22: historical backfill, first real results, model now corrects ENTSO-E's forecast (PR #20).
