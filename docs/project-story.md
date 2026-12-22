# GridForecast — the project story

*A portfolio write-up: what the project is for, how it works, and what we can honestly
claim today. Kept short enough to read in five minutes.*

## The problem (the *why*)

A power grid has almost no storage. Every second, the electricity produced has to match
the electricity consumed, so grid operators plan tomorrow's generation today, using a
forecast of demand. When that forecast is wrong, someone pays: underestimate demand and
fast, expensive backup plants have to start at the last minute; overestimate it and
energy is produced for nobody.

Spain makes this harder every year. A growing share of its electricity comes from wind
and solar, whose output follows the weather rather than a schedule. The question every
planner asks the evening before is: **how much electricity will we need tomorrow, and
how much should we trust that number?**

GridForecast exists to answer that question for the Spanish grid, in a way anyone can
check:

1. **Day-ahead forecasts** of demand and of solar and wind generation, quarter-hour by
   quarter-hour.
2. **An honest comparison** against the forecast that ENTSO-E, the European network of
   grid operators, already publishes. Beating a naive rule is easy; beating the
   operators' own forecast is the real bar.
3. **Calibrated uncertainty**: a range around each prediction that contains the real
   value as often as it claims to, so the risk is visible.

## Who it is for

- **A grid or energy planner** who wants to know tomorrow's load and how wrong it could be.
- **A recruiter or hiring manager** who wants to see a data team build something that
  runs, not a notebook with one good score. That is the project's second purpose: it is
  a portfolio for its three members.

## How it works (the *how*, briefly)

- **Data:** open data from the ENTSO-E Transparency Platform (Spain, 15-minute
  resolution): actual demand, generation by technology, wind/solar forecasts, and
  ENTSO-E's own demand forecast.
- **Pipeline:** a medallion layout. A raw layer keeps exactly what the API returned; a
  silver layer cleans and aligns everything into one table.
- **Model:** gradient boosting on information that is really available the day before
  (past values, calendar and national holidays, published wind/solar forecasts, and the
  temperature forecast made the day before). For
  solar and wind the model learns to correct ENTSO-E's own forecast.
- **Uncertainty:** conformal prediction intervals, calibrated per hour of the day on
  the model's own out-of-sample errors.
- **Evaluation:** walk-forward. The model is retrained before each test day and never
  sees the day it predicts. Every competitor is scored on the same quarter-hours.
- **Dashboard:** a Streamlit app showing actual demand, our forecast and ENTSO-E's,
  plus where each one misses (by hour, by day).
- **Engineering:** GitHub with branch protection and mandatory review, CI that checks
  every pull request, and secrets kept out of the repo.

## What we can claim today

Be precise here; it is what an interviewer will probe.

- **Done and running:** live ingestion, raw and silver layers, exploratory analysis,
  a linter in CI, model tests, day-ahead models for demand, solar and wind with walk-forward
  evaluation and calibrated intervals, and the dashboard prototype.
- **Results:** over 365 days ending 2026-11-30, mean absolute error is 2.4% lower than
  ENTSO-E's official forecast for demand, 28.6% for solar and 28.0% for wind, and the 80% and
  90% intervals cover within 1.5 points of their target.
- **Say this too:** that year overlaps the one used to choose the model settings. On the last
  28 days, which were not used for that, the gain is a statistical tie. Details in
  `STATUS.md`, section 8.
- **Next:** drift monitoring, tests in CI, and deployment.

## Team

| Member | Role |
|--------|------|
| Jalil | Data & Infra + Modeling (technical lead) |
| Eliseo | MLOps & Monitoring |
| David | Product & GenAI (dashboard, documentation, narrative) |

*Data sources: ENTSO-E Transparency Platform, used under its open-data terms with
attribution; weather forecasts by Open-Meteo.com (CC BY 4.0).*
