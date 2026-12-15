# Monitoring & retraining — design draft

*Status: draft for review. Owner: Eliseo (MLOps & Monitoring). Drafted 2026-12-15 as a
starting point; everything here is open to change in review.*

## Goal

Know, every day and without anyone looking at a notebook, whether GridForecast is still
trustworthy, and retrain or raise an alarm when it is not. "Trustworthy" has four parts,
checked in this order because each one depends on the previous:

1. **The data arrived** (freshness and completeness).
2. **The inputs look like what the model was trained on** (input drift).
3. **The forecast is still accurate** (performance drift).
4. **The uncertainty is still honest** (calibration drift). This is the project's
   differentiator, so it gets the most care.

## 1. Data checks (run right after ingestion)

| Check | Rule | Action |
|---|---|---|
| Freshness | latest `demand` timestamp is less than 26 h old | alert |
| Completeness | at least 95% of the expected 96 quarter-hours per day are present, per feed | alert; skip that day in scoring |
| Range | demand within [10 000, 50 000] MW for Spain; no negative generation | alert, quarantine the day |
| Benchmark present | `fcst_load` present for tomorrow | warn (the comparison is weaker, the model still runs) |

These are cheap and catch most real failures (an expired API token, an ENTSO-E outage, a
schema change in `entsoe-py`).

## 2. Input drift

Compare the last 7 days of each model feature with a reference window (the last 90
days of training data):

- **Population Stability Index (PSI)** per feature, on decile bins of the reference.
  PSI < 0.1 is stable, 0.1 to 0.25 means watch it, > 0.25 is drift.
- Calendar features are excluded (they drift by design).

Input drift alone does not trigger retraining: demand moves with the seasons and the
model is expected to handle that. It is context for interpreting sections 3 and 4.

## 3. Performance drift

Every day, once D's actual demand is in, score D's forecast (the same way
`train_baseline.py` scores the walk-forward).

- Track a **rolling 14-day MAE** for GridForecast and for ENTSO-E's forecast.
- **Alert** if our rolling MAE is above ENTSO-E's for 7 days in a row (we have lost our
  edge), or more than 25% above our own 90-day median (something broke).

The comparison against ENTSO-E matters more than the absolute number: both forecasts
suffer on unusual days (heat waves, holidays), so the *gap* is the cleaner signal.

## 4. Calibration drift

The 90% interval should contain the actual value about 90% of the time. Check:

- **Rolling 14-day coverage** of the 80% and 90% intervals.
- **Statistical test:** quarter-hours inside one day are strongly correlated, so they are
  not independent trials. Use **daily coverage** (share of each day's 96 points that fall
  inside) and test the 14 daily values against the target with a one-sample t-test, or
  simply alert if 14-day coverage falls below 85% for the 90% interval.
- **Coverage by hour of day:** a global 90% can hide 70% at the evening peak and 100% at
  night. Show it on the dashboard; if it is persistently uneven, move to intervals
  conditioned on the hour (Mondrian conformal).

**Fix that does not need retraining:** *adaptive conformal inference* (Gibbs & Candès,
2021) adjusts the quantile level online after each day: if the last interval missed, widen
the next one a little; if it covered, narrow it a little. It keeps long-run coverage on
target even when the data drifts. It is a natural second step after plain split conformal.

## 5. Retraining policy

- **Scheduled:** retrain weekly on the full history (the model trains in seconds).
- **Triggered:** retrain at once if a performance alert (section 3) fires; if the alert is
  still active 3 days after retraining, it goes to a human.
- **Promotion gate:** a retrained model replaces the current one only if its walk-forward
  MAE over the last 28 days is not worse, and its interval coverage is within 3 points of
  target. Every candidate is logged (MLflow, when it arrives).

## 6. Where it runs (and what it costs)

| Piece | Proposal | Cost |
|---|---|---|
| Daily job (ingest → silver → forecast → score → checks) | GitHub Actions `schedule` (cron), token as a repository secret | free for this volume |
| Monitoring history | one Parquet file per day under `data/monitoring/`, or a small Azure Blob container | cents per month |
| Alerts | the job fails (GitHub emails the team) plus a Slack webhook message | free |
| Visualization | a "Monitoring" page in the Streamlit dashboard | free |

This passes the charter's cost gate: no always-on resource. Azure Functions are an
option later if we need to run outside GitHub.

## 7. Open questions for review

1. Can the daily job keep the raw/silver history between runs? (GitHub Actions runners
   are ephemeral: we need an Actions cache, a release artifact, or Azure Blob storage.)
2. Is a 14-day window the right trade-off between reacting fast and false alarms?
3. Do we monitor renewable generation forecasts with the same rules once they exist?

## Suggested build order

1. Data checks + daily scoring script (`src/monitor.py`), run by hand.
2. Cron job in GitHub Actions + alert on failure.
3. Monitoring page in the dashboard.
4. Adaptive conformal inference.
