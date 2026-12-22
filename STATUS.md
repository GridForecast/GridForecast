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
- **Honesty guardrail:** the baseline model **code exists but has not been scored on real
  history yet** (only 7 days of data were ingested). No accuracy metric may be claimed (on a
  CV, in an interview, anywhere) until `reports/<target>_metrics.md` is generated from a real
  backfill. ENTSO-E's official day-ahead load forecast (`fcst_load`) is the **baseline to beat**.

## 2. Current status

| Area | State | Notes |
|------|-------|-------|
| Repo, docs, CI | ✅ Done | `CHARTER.md`, `README.md`, `CLAUDE.md`, branch protection, GitHub Actions running `ruff` |
| Data source + API access | ✅ Done | ENTSO-E chosen; token obtained and stored in local `.env` |
| Raw / bronze ingestion | ✅ Done | `src/ingest.py` — load, generation, wind/solar forecast, **ENTSO-E load forecast**; `--start/--end` for backfills |
| EDA | ✅ Done | `notebooks/02_eda.ipynb` — seasonality, generation mix, forecast-vs-actual, data quality |
| Silver layer | ✅ Done | `src/build_silver.py` — combines every raw pull (newest wins), adds `fcst_load` |
| **Historical backfill** | ⬜ **Next (Jalil)** | Run `ingest.py --start 2024-01-01 --end 2026-12-01` on Windows, then rebuild silver |
| Baseline demand model | 🟨 Code ready | `src/train_baseline.py` — naive 24h/168h vs ENTSO-E vs gradient boosting, walk-forward; tested on synthetic data only |
| Temperature feature | 🟨 Code ready | `src/ingest_weather.py`: Open-Meteo *previous-day* temperature forecasts, 6 cities, population-weighted; joined in silver, used by the demand model; branch `feat/weather` (not yet run against the live API) |
| Solar + wind models | 🟨 Code ready | `--target solar/wind/all`; GBM post-processes ENTSO-E's own forecast; holidays feature; per-hour conformal intervals; branch `feat/renewables` |
| Calibrated intervals (conformal) | 🟨 Code ready | Sequential split conformal, 80%/90%, coverage reported; band on the dashboard; branch `feat/conformal-intervals` |
| Model tests in CI | 🟨 Code ready | `tests/` (pytest): leakage tests, scoring, interval validity; CI runs them; branch `test/model-ci` |
| Monitoring design | 🟨 Draft | `docs/monitoring-design.md` for Eliseo to review/own; branch `docs/monitoring-design` |
| Dashboard prototype | 🟨 Code ready | `app/dashboard.py` (Streamlit) — actual vs GBM vs ENTSO-E, error by hour/day, generation mix; branch `feat/dashboard` |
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

**2026-12-15.** No repo activity since PR #18 (2026-10-14). `STATUS.md` was committed
locally on `docs/project-status` on 2026-11-29 but never pushed. Today, on branch
`feat/baseline-model` (built on top of it):

- `ingest.py` accepts `--start/--end` (entsoe-py chunks long ranges per month) and adds the
  `load_forecast` feed: ENTSO-E's official day-ahead demand forecast, the benchmark.
- `build_silver.py` combines all raw files of a feed instead of only the latest, so a
  backfill plus weekly pulls make one continuous table; adds `fcst_load`.
- `train_baseline.py`: day-ahead setup (forecast day D with data up to end of D-1),
  expanding-window walk-forward, MAE/RMSE/MAPE on identical timestamps for all models.
  Verified on synthetic data; refuses to run on < 14 + test-days days.

**Branch stack (merge in this order, one PR each):**
1. `feat/baseline-model` (includes the STATUS.md commit) → 2. `feat/dashboard` →
3. `feat/conformal-intervals` → 4. `test/model-ci` → 5. `feat/renewables` → 6. `feat/weather`. Independent: `docs/monitoring-design`
(branched from `main`). After each merge, GitHub retargets the next PR automatically if it
was opened against the previous branch; otherwise rebase it on `main`.

**Next steps, in order:**
1. *(Jalil, Windows)* push the branches, run
   `python src/run_pipeline.py --start 2024-01-01 --end 2026-12-01`, commit
   `reports/<target>_metrics.md`. That is the first defensible number (point error *and*
   interval coverage).
2. ~~Mondrian (per-hour) conformal~~ done in `feat/renewables`; next: adaptive conformal.
3. `src/monitor.py` (data checks + daily scoring), per the monitoring design.
4. ~~Extend to wind/solar~~ done in `feat/renewables`. ~~Temperature for demand~~ done in
   `feat/weather`: run `python src/ingest_weather.py --start 2024-01-01 --end 2026-12-01`
   once; if the API rejects `start_date/end_date` on that endpoint, tell Claude.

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
