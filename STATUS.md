# GridForecast — Project Status

> **Living context document.** This file is the running memory of the project: where
> things stand, how we work, and what comes next. Read it first when picking the project
> back up after a break, and update it whenever something material changes (a layer
> shipped, a decision made, a convention learned). It complements — it does not replace —
> `CHARTER.md` (the fixed vision and rules).

**Last updated:** 2026-11-29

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
- **Honesty guardrail:** the forecasting **model does not exist yet**. No accuracy metric
  may be claimed (on a CV, in an interview, anywhere). The ENTSO-E wind/solar forecast is
  the identified **baseline to beat** once modeling starts.

## 2. Current status

| Area | State | Notes |
|------|-------|-------|
| Repo, docs, CI | ✅ Done | `CHARTER.md`, `README.md`, `CLAUDE.md`, branch protection, GitHub Actions running `ruff` |
| Data source + API access | ✅ Done | ENTSO-E chosen; token obtained and stored in local `.env` |
| Raw / bronze ingestion | ✅ Done | `src/ingest.py` — load, generation, wind/solar forecast → Parquet |
| EDA | ✅ Done | `notebooks/02_eda.ipynb` — seasonality, generation mix, forecast-vs-actual, data quality |
| **Silver layer** | ✅ Done | `src/build_silver.py` — cleaned, aligned, model-ready table (merged in PR #18) |
| Forecasting model | ⬜ **Next** | Not started — baseline model on the silver table |
| Deployment / dashboard | ⬜ Pending | Later milestone (Eliseo / David) |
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
    │  (next)
    ▼
[ model ]  ─►  [ dashboard ] / [ monitoring ] / [ LLM report ]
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
│   ├── ingest.py           # Raw-layer ingestion from ENTSO-E
│   └── build_silver.py     # Silver layer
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
- **Modeling (next):** seasonal-naive baseline + gradient boosting, walk-forward
  out-of-sample validation, conformal prediction for calibrated intervals.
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

Raw → silver pipeline is complete and merged (PR #18). The repo is fully in English, CI is
green, and the silver table is validated on real data.

**Next brick: the baseline forecasting model.**
- Target: electricity demand (and, after, renewable generation) on the silver table.
- Approach: start with a **seasonal-naive baseline**, then **gradient boosting**, evaluated
  with **walk-forward (expanding-window) out-of-sample validation**.
- Benchmark: beat ENTSO-E's own wind/solar forecast (the `fcst_*` columns).
- Then layer calibrated uncertainty (conformal prediction) — the real differentiator.
- Coordinate with Eliseo once the model exists, since drift/calibration monitoring sits
  right next to modeling.

Minor housekeeping still open: delete the stale remote branches `feat/silver-layer` and
`prueba-github-actions`.

## 9. History (merged work)

- Sprint 0: org/repo, branch protection, Projects board, README, charter, data-source
  decision, Azure budget setup.
- Raw ingestion script + API-connection notebook.
- Generation + wind/solar-forecast feeds added; raw layer structured as medallion bronze.
- Repo translated to English (PR #14/#15); EDA notebook (PR #16).
- CI workflow with ruff added by Eliseo.
- **Silver layer merged (PR #18).**
