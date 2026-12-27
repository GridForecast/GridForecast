# GridForecast: the project story

*What the project is for, how it works, and what we can honestly claim today. A
five-minute read.*

![Dashboard overview: our error against ENTSO-E's for demand, solar and wind](img/dashboard-overview.png)

## The problem

A power grid has almost no storage. Every second, the electricity produced has to match
the electricity consumed, so operators plan tomorrow's generation today, using a
forecast. When that forecast is wrong, someone pays. Underestimate demand, and expensive
backup plants have to start at the last minute. Overestimate it, and energy is produced
for nobody.

Spain makes this harder every year, because a growing share of its electricity comes from
wind and sun, which follow the weather and not a schedule. The question a planner asks
the evening before is: **how much electricity will we need tomorrow, and how much should
we trust that number?**

GridForecast answers it for the Spanish grid, in a way anyone can check:

1. **Day-ahead forecasts** of demand, solar and wind, for every quarter of an hour.
2. **A fair opponent.** ENTSO-E, the European network of grid operators, already publishes
   its own forecast. Beating "same as yesterday" is easy; beating the official forecast is
   the real bar.
3. **Uncertainty you can trust.** Each forecast comes with a range, and we measure how often
   the real value falls inside it.

## Who it is for

- **A grid or energy planner** who needs tomorrow's number and how wrong it could be.
- **A hiring manager** who wants to see a data team build something that runs, and not a
  notebook with one good score.

## How it works

- **Data.** Actual demand, generation by technology and official forecasts from the ENTSO-E
  Transparency Platform, every 15 minutes since January 2024. Temperature forecasts, as they
  were issued the day before, from Open-Meteo.
- **Pipeline.** A raw layer keeps what each source returned. A silver layer cleans and aligns
  it into one table.
- **Model.** Gradient boosting that learns to *correct* ENTSO-E's forecast from its recent
  errors, recent history, the calendar and the weather. It only uses information available
  before the forecast day starts. For demand, where the official forecast is already very good, only
  half of the correction is applied.
- **Uncertainty.** Conformal prediction intervals, calibrated for each hour of the day on the
  model's own past errors.
- **Evaluation.** Walk-forward: the model never sees the day it predicts, and every forecast is
  scored on the same quarter-hours.
- **Dashboard.** A Streamlit app to explore all of it.
- **Engineering.** Protected main branch, mandatory reviews, a linter in CI, tests that check
  for data leakage, and no secrets in the repository.

## Results

MAE is the mean absolute error, in megawatts. Lower is better.

| Target | Period | GridForecast | ENTSO-E | Lower error (95% interval) | 80% / 90% interval coverage |
|---|---|---:|---:|---:|---:|
| Demand | 365 days | **373** | 382 | 2.4% (0.7 to 4.1) | 79.7 / 89.2 |
| Solar | 365 days | **660** | 923 | 28.6% (23.8 to 33.3) | 80.3 / 89.6 |
| Wind | 365 days | **711** | 989 | 28.0% (19.7 to 35.4) | 79.1 / 88.7 |
| Demand | last 28 days | 363 | 368 | 1.5% (-3.3 to 5.0) | 76.9 / 87.5 |
| Solar | last 28 days | 400 | 402 | 0.5% (-9.6 to 7.3) | 85.8 / 93.4 |
| Wind | last 28 days | 680 | 699 | 2.7% (-2.2 to 8.8) | 73.4 / 84.3 |

Both periods end on 2026-11-30.

![One week of demand: actual, our forecast with its uncertainty bands, and ENTSO-E](img/dashboard-forecast.png)

### What these numbers do not say

This is what an interviewer should ask about, so we say it first.

- **The year overlaps the tuning period.** The model settings were chosen on October 2025 to
  October 2026. The last 28 days were not used for that, and there the gain over ENTSO-E is a
  statistical tie.
- **We do not know yet why ENTSO-E misses.** The solar and wind gain comes from months in which
  its forecast is strongly biased; in February 2026, wind was overestimated by 2,133 MW on
  average. Wind and solar plants being told to produce less (curtailment) could explain it, but we have not checked.
- **The wind intervals were too narrow in November.** The 90% interval contained the real value
  84.3% of the time. Over the whole year it was 88.7%.
- **A good yearly average hides bad months.** In the worst 28 days of the year, the 90% interval
  contained the real value 80.7% of the time for demand, 75.2% for solar and 79.2% for wind.
- **Intervals that adjust themselves did not clearly fix it.** We built adaptive conformal
  inference: if today's values fall outside the range too often, tomorrow's range gets wider; if
  they almost never do, it gets narrower. We chose its speed on data before September 2026 and
  tested it once on September to November. In the worst 28 days, the wind 90% interval went from
  containing 81.5% of the real values to 83.9%, but solar went from 87.3% to 86.0%. That is not
  a consistent improvement, so it stays available as an option and is off by default.

## A look at the dashboard

- [Overview](img/dashboard-overview.png): the headline numbers and their caveats.
- [Forecast](img/dashboard-forecast.png): any range of days, with uncertainty bands.
- [Errors](img/dashboard-errors.png): when each forecast misses, by hour and by month.
- [Uncertainty](img/dashboard-uncertainty.png): whether the intervals keep their promise.
- [Generation mix](img/dashboard-generation-mix.png): where the electricity came from.

## What comes next

Drift monitoring, the test suite in CI, better wind intervals when conditions change, and
deployment.

## Team

| Member | Role |
|--------|------|
| Jalil | Data & Infra + Modeling (technical lead) |
| Eliseo | MLOps & Monitoring |
| David | Product & GenAI (dashboard, documentation, narrative) |

*Data: ENTSO-E Transparency Platform, used under its open-data terms with attribution.
Weather data by Open-Meteo.com (CC BY 4.0).*
