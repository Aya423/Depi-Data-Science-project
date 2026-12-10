# Phase 5: Business Findings & Recommendations

- **Dataset:** Rossmann store sales, 1,115 stores, `2013-01-01` to `2015-07-31`
- **Forecast target:** daily sales per store (`Sales`), the unit the business plans stock and staff in
- **Model in production:** LightGBM on `log1p(Sales)`, 22 features (store, calendar, promo, competition, store history)
- **Where the numbers come from:** `notebooks/01_eda_and_kpis-v2.ipynb` (EDA), `sql/03_kpi_and_analytics.sql` (KPIs), `docs/Model_Benchmark_Report.md` (benchmark), `dashboard/dashboard_cache.pkl` (aggregates)

## 1. What this model is for

A retail chain of 1,115 stores has to answer one question every week, store by store: how much will we sell tomorrow and over the next six weeks? The answer drives three decisions that cost real money when they are wrong: how much stock to send, how many staff hours to schedule, and where and when to run a promotion.

Today that answer comes from last year's number, the store manager's feel, or a chain-wide average. All three are wrong in the same way: they ignore that a Monday promotion in December behaves nothing like a Saturday in September, and that one store can sell eight times what another sells on the same day.

This model produces one forecast per store per day, six weeks ahead, from data the chain already has. It is a planning tool, not a live system: forecasts are generated in batch (`python -m src.predict`), refreshed weekly, and read in the dashboard. It does not forecast individual products, and it does not set stock levels by itself.

## 2. What the data says

**The scale of the business.** 1,017,209 store-days over two and a half years, of which 172,817 are closed days (17.0%) and 54 are open days with zero sales. The 844,338 open store-days with sales carry 5,873,180,623 in sales and 644,041,747 customer visits: an average of 6,956 per open store-day and 9.12 per customer. 804,056 of those store-days are the training window and 40,282 are the 42-day holdout the model is scored on.

**Promotions are the biggest lever the chain controls.** 44.6% of open store-days are promo days, and they carry 52.8% of sales. A promo day averages 8,228 against 5,929 on a non-promo day, a lift of 38.8%. The lift is not the same everywhere: store type `a` gains 43.0%, `d` 36.9%, `c` 33.4%, `b` only 18.2%.

**Promotions work far better early in the week.** With promo off, Monday averages 6,223 and Friday 6,344. With promo on, Monday jumps to 9,773 (+57.1%) while Friday only reaches 7,744 (+22.1%). The lift by day: Monday +57.1%, Tuesday +44.8%, Wednesday +36.8%, Thursday +32.1%, Friday +22.1%. Saturday is never promoted and is the weakest day of the week at 5,875.

**December is the peak and January the trough.** Per open store-day, December averages 8,613 (2013) and 8,604 (2014); January averages 6,240 (2013), 6,539 (2014) and 6,913 (2015). December runs 30% to 38% above January, and January is the lowest month in both complete years. November is the second peak at 7,540 (2014). February is close to January at 6,429 to 6,678.

**Holidays are a small share of days with a large per-day effect.** Only 3.43% of stores are open on public holidays, 2.17% at Easter and 1.73% at Christmas. Where a store is open, it averages 8,487 on a public holiday (+22.1% against a normal open day), 9,888 at Easter (+42.2%) and 9,744 at Christmas (+40.1%). School holidays are much more common and much milder: 163,445 open store-days at 7,201, against 6,897 outside them, +4.4%.

**Sunday is a large, unexploited day.** Only 33 of 1,115 stores open on Sunday, and those that do average 8,225, the highest of any day of the week. All 17 type `b` stores open on Sunday, which is part of why that format looks so strong.

**Stores are not comparable, and averaging them hides the business.** Average daily sales run from 2,704 (store 307) to 21,757 (store 817), an eightfold spread around a median of 6,590. The top 10% of stores produce 17.9% of revenue; the bottom 10%, 112 stores, produce 5.4%. A chain-wide average over-stocks the small stores and starves the large ones.

**Formats differ in what the customer does, not only in how much they spend.** Type `b` (17 stores) sells 10,111 per day at a basket of 5.17 with about 2,000 customers a day: high traffic, small basket. Type `d` (348 stores) sells 6,824 at a basket of 11.43: fewer, bigger visits. Type `a` is 602 stores and 53.9% of revenue.

**A near competitor is a sign of footfall, not of lost sales.** Stores with a competitor within 500m average 7,611 per day, the highest of any distance band, against 6,679 for the 2 to 5 km band and 6,932 beyond 15 km. Dense locations are where the customers are.

**Continuous promotion (Promo2) looks worse, and that is not a causal finding.** Stores on Promo2 average 5,530 on non-promo days against 6,328 for stores without it, a 12.6% gap. Weaker stores are the ones that enrol. The number says nothing about whether Promo2 works; it marks a segment of stores that need attention.

**High sales days are real demand, not data errors.** 3.64% of open store-days sit above 13,612 sales. 72.3% of them are promo days and 17.3% fall in December. They stay in the training data on purpose.

**Data quality is uneven and the model carries the marks.** 180 stores have no data from July to December 2014, so those months show 935 active stores instead of 1,115. Competition fields are missing for 31.8% of rows and Promo2 fields for 49.9%; both are imputed with an explicit missing flag. The forecast period covers 856 stores, not 1,115.

## 3. What the model now enables

**A forecast per store per day.** 41,088 rows for 856 stores over the 48 days from `2015-08-01` to `2015-09-17`, the same shape as the submission file. The same code produces a rolling six-week forecast for any future window once the data is refreshed.

**An accuracy level the business can plan against.** Measured on the last 42 days held out of the training data (`2015-06-20` to `2015-07-31`, 40,282 open store-days):

| Run | MAE | RMSE | R2 | RMSPE |
| --- | --- | --- | --- | --- |
| Final tuned run (Optuna search, refit clamps off) | 662.27 | 961.23 | 0.9010 | 0.1356 |

This is one run reported in three places, and the three now agree: the table in `docs/Model_Benchmark_Report.md`, the model registered as `retail_sales_best` v3 (`@champion`), and the committed `dashboard/dashboard_cache.pkl`. An earlier run with runtime clamps applied is still in the MLflow registry as v2 and is superseded by v3, so any number quoted in the presentation should come from v3. The final run clears the project targets (R2 above 0.80, at least 10% better than the naive baseline) with room to spare.

**The error in money terms.** An RMSE of 961.23 on an average open store-day of 6,956 is roughly 14% of the day's sales. The RMSPE of 0.1356 states the same error as a percentage (root mean square, so the biggest misses count for more than a plain average would). The average absolute miss was 662 per store-day, about 9.5% of an average day. In practice: for a store that sells 7,000 on a Tuesday, the forecast will usually land within about 660 to 960. Chain-wide totals are more accurate than that, because over-forecasts and under-forecasts on different stores partly cancel, but that aggregate has not been measured here and should not be assumed.

**A forecast that beats the simple rules it replaces.** On the same held-out rows:

| Forecast | RMSE | MAE |
| --- | --- | --- |
| LightGBM | 961.23 | 662.27 |
| Naive (last known value per store) | 2,065.94 | 1,625.69 |
| Seasonal naive (same weekday last week) | 2,830.13 | 2,191.87 |

That is 53.5% lower RMSE than the naive forecast, and 66.0% lower than the seasonal naive. The gap holds on MAE too: 59.3% lower than naive and 69.8% lower than seasonal naive. Both baseline rows and both improvement lines are in the committed `docs/Model_Benchmark_Report.md`, so a reviewer can check them in the repo.

## 4. Recommendations

| # | Recommendation | Basis | What to do |
| --- | --- | --- | --- |
| 1 | Plan stock and staff per store from the forecast, not from chain averages | Daily sales range from 2,704 to 21,757 per store, an eightfold spread | Replace the chain-wide daily target with the per-store forecast in the weekly replenishment and rostering cycle |
| 2 | Move part of the promotion calendar from Friday to Monday and Tuesday | Monday promo lift +57.1%, Tuesday +44.8%, Friday +22.1%; Saturday is never promoted and averages 5,875 | Test shifting two promo days a month into Monday and Tuesday, and compare the lift per promo day |
| 3 | Set promo depth and frequency by store format | Lift is 43.0% in type `a`, 36.9% in `d`, 33.4% in `c`, 18.2% in `b` | Keep the heavy calendar for `a` and `d`, cut promo days in `b`, where the same discount buys less |
| 4 | Build for December from November, and plan January down | December runs 30% to 38% above January per store-day; November is the second peak | Start the stock build in the first half of November; cut replenishment and hours in January and February rather than holding December levels |
| 5 | Review which stores open on public holidays | Open on 3.43% of stores, but +22.1% (public), +42.2% (Easter), +40.1% (Christmas) per open day | Compare the extra sales against the staff cost of opening for the stores that stay shut, starting with the highest-forecast ones |
| 6 | Treat school-holiday weeks as slightly heavier, not as a separate plan | 7,201 against 6,897 per open store-day, +4.4% over 163,445 days | Add a small uplift to the weekly replenishment in school-holiday weeks; do not build a separate holiday plan for it |
| 7 | Manage the bottom decile of stores as a separate group | 112 stores under 3,301,674 total sales produce 5.4% of revenue | Use the per-store forecast to see their daily contribution, and review format, assortment and opening hours before any closure decision |
| 8 | Do not read Promo2 as a performance lever | 5,530 against 6,328 on non-promo days, driven by which stores enrol | Keep Promo2 as a segmentation flag in planning, and do not use it to justify or defend promotion spend |
| 9 | Treat a near competitor as a demand signal when choosing sites | Stores with a competitor within 500m average 7,611, the highest band | Weigh footfall and density in site selection instead of penalising proximity |
| 10 | Put the forecast in front of the weekly review | R2 0.90 on a held-out 42-day window, 53.5% better than naive | Refresh the forecast weekly, review the largest forecast-versus-actual gaps by store, and feed the gap back to the store manager |

## 5. Limitations and what would improve it next

- **The accuracy is measured on one summer window.** The holdout is 42 days from 20 June to 31 July, which contains no December, no Christmas and no Easter. There is no evidence yet on how the model performs in the peak it is meant to plan for. The next step is a second holdout over a December and January window before the December stock build is trusted to the model.
- **Store-day totals only, no products.** Stock decisions need a product mix. That needs a product-level dataset, which this one does not have.
- **The model has no demand drivers beyond the calendar.** No stock levels, no price, no weather, no local events, no competitor pricing, and promotion is a binary flag with no depth or campaign type. Promotion depth is the most valuable addition, because the 38.8% average lift clearly hides a wide range.
- **No lag features.** The feature set uses store-level averages and medians, not the last days' sales, so the model cannot react to a recent spike or dip. Adding lag and rolling features with the same time-based split would likely improve the short horizon most.
- **Coverage gaps.** 180 stores are missing from July to December 2014, 31.8% of rows lack competition fields and 49.9% lack Promo2 fields. The forecast period covers 856 stores.
- **Error varies by store size.** RMSPE punishes small stores, and the reported figure is one number for the whole chain. A per-store error report would show where the forecast can be trusted and where a manager's judgement should override it.
- **The committed `data/processed/submission.csv` comes from the final model on the real data.** It holds 41,088 rows (856 stores over 48 days) and matches the `python -m src.predict` run behind the numbers above. Re-run that command after any retraining so the file and the model stay in step.
- **The dashboard cache is built from the champion, not by the dashboard itself.** The committed cache records the model source as `registry:retail_sales_best@champion (v3)` and its own validation RMSPE is 0.1356, the same held-out window as the model. It goes stale the moment the model is retrained, so re-run `python dashboard/build_cache.py` after every training run, or the Demand Forecast tab will show the previous model's forecasts.
- **Retraining cadence.** Retrain monthly, and after any pricing, assortment or store-opening change, because the model learns store averages from history.
