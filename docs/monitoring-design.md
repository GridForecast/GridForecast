# Monitoring and retraining design

*Owner: MLOps & Monitoring. Merged from `docs/monitoring-design` (data/error checks)
and PR #19 (drift and coverage thresholds).*

## Goal

Know, every day and without anyone looking at a notebook, whether GridForecast is
still trustworthy, and retrain or raise an alarm when it is not. "Trustworthy" has
four parts, checked in this order because each depends on the previous:

1. **The data arrived** (freshness and completeness).
2. **The inputs look like what the model was trained on** (input drift).
3. **The forecast is still accurate** (performance drift).
4. **The uncertainty is still honest** (calibration drift) — the project's
   differentiator, so it gets the most care.

## 1. Data checks (run right after ingestion)

| Check | Rule | Action |
|---|---|---|
| Freshness | latest `demand` timestamp less than 26 h old | alert |
| Completeness | at least 95% of the expected 96 quarter-hours per day, per feed | alert; skip that day in scoring |
| Range | demand within [10 000, 50 000] MW for Spain; no negative generation | alert, quarantine the day |
| Benchmark present | `fcst_load` present for tomorrow | warn (comparison is weaker, model still runs) |

These cheap checks catch most real failures: expired API token, ENTSO-E outage,
or a schema change in `entsoe-py`.

## 2. Input drift

Compare the last 7 days of each model feature with a reference window (the last
90 days of training data), **always against the same weeks of the previous year**
(or after removing seasonality). Otherwise the annual cycle is mistaken for drift.

- **No KS p-value as an alarm.** With 15-minute data (96 points/day), the
  Kolmogorov-Smirnov p-value is significant almost every day purely because of
  sample size. Use the **KS statistic D** or **PSI** with fixed thresholds.
- Calendar features are excluded (they drift by design).

| State | KS statistic D | PSI |
|---|---:|---:|
| Stable | D < 0.10 | PSI < 0.10 |
| Watch | 0.10 ≤ D < 0.20 | 0.10 ≤ PSI < 0.25 |
| Drift | D ≥ 0.20 | PSI ≥ 0.25 |

PSI is computed on decile bins of the reference window. Input drift alone does
not trigger retraining: demand moves with the seasons and the model is expected
to handle it. It is context for interpreting sections 3 and 4.

## 3. Performance / error checks

Every day, once day D's actual values are in, score D's forecast the same way
`train_baseline.py` scores the walk-forward (same timestamps for every model).

- Track a **rolling 14-day MAE** for GridForecast and for ENTSO-E's official
  forecast, per target (demand, solar, wind).
- **Alert** if our rolling MAE is above ENTSO-E's for **7 days in a row** (we
  lost our edge), or more than **25% above our own 90-day median** (something broke).
- Comparing against ENTSO-E matters more than the absolute number: both
  forecasts suffer on unusual days (heat waves, holidays), so the *gap* is the
  cleaner signal.

## 4. Calibration drift

Check the **rolling 14-day coverage** of the 80% and 90% intervals, per target:

| Interval | Target coverage | Alarm outside |
|---|---:|---:|
| 80% | 80% | **[75%, 85%]** |
| 90% | 90% | [85%, 95%] |

Additional rules:

- **Use daily coverage** (share of each day's 96 points that fall inside) rather
  than treating quarter-hours as independent trials; they are strongly correlated.
- **Coverage by hour of day:** an 80% global figure can hide 70% at the evening
  peak and 100% at night. Show it on the dashboard; if persistently uneven, use
  intervals conditioned on the hour (Mondrian conformal, already in
  `train_baseline.py`).
- **Watch wind specifically:** in November wind intervals undercovered by 5.7
  to 6.6 points against the annual average (~1 point). Report each target
  separately so a single aggregate number cannot hide a wind problem.
- **Fix that does not need retraining:** *adaptive conformal inference*
  (Gibbs & Candès, 2021) adjusts the quantile level online after each day. A
  natural second step after plain split conformal.

## 5. Retraining policy

- **Scheduled:** retrain weekly on the full history.
- **Triggered:** retrain at once if a performance alert (section 3) fires; if
  the alert is still active 3 days after retraining, escalate to a human.
- **Promotion gate:** a retrained model replaces the current one only if its
  walk-forward MAE over the last 28 days is not worse and its interval coverage
  is within 3 points of target. Log every candidate (MLflow, when it arrives).

## 6. Where it runs (and what it costs)

| Piece | Proposal | Cost |
|---|---|---|
| Daily job (ingest → silver → forecast → score → checks) | GitHub Actions `schedule` (cron), ENTSO-E token as a repository secret | free at this volume |
| Monitoring history | one Parquet file per day under `data/monitoring/`, or a small Azure Blob container | cents per month |
| Alerts | the job fails (GitHub emails the team) plus optional Slack webhook | free |
| Visualization | a "Monitoring" page in the Streamlit dashboard | free |

This passes the charter's cost gate: no always-on resource. Azure Functions
remain an option later if we need to run outside GitHub.

**Cold start:** GitHub runners are ephemeral, so run the workflow manually once
(`workflow_dispatch` with `backfill_start=2024-01-01`) to ingest enough history
for the walk-forward windows. GitHub deletes caches unused for 7 days, so if the
daily schedule is paused you must run that backfill again.

## 7. Open questions for review

1. Can the daily job keep raw/silver history between runs? GitHub Actions
   runners are ephemeral: we need an Actions cache, a release artifact, or
   Azure Blob storage.
2. Is a 14-day window the right trade-off between reacting fast and false alarms?
3. Should renewable generation forecasts use the same rules? They already do,
   with the wind-specific caveat in section 4.

## Suggested build order

1. Data checks + daily scoring script (`src/monitor.py`), run by hand.
2. Cron job in GitHub Actions + alert on failure.
3. Monitoring page in the dashboard.
4. Adaptive conformal inference.
