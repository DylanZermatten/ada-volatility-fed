# Analysis plan (pre-registration)

Draft, 2026-12-01 — to be committed before the first final run.

These choices are fixed before any test result is seen. Every later change is dated and justified here and in the author's notes.
Origin: written by Claude Code (Anthropic) at Dylan Zermatten's request. Sources: "spec" = the project specification agreed on 2026-11-30 (project notes, section 5, from the proposal of 3 Nov. 2026 and the e-mail of 13 Nov. 2026); "Dylan, date" = a decision of Dylan Zermatten.

| # | Item | Decision | Date, source |
|---|---|---|---|
| 1 | Main loss | QLIKE on the variance: QLIKE(σ̂², σ²) = σ²/σ̂² − ln(σ²/σ̂²) − 1. MSE on the variance is reported next to it in every table. | 2026-11-30, spec § 5.6 |
| 2 | Test | Losses averaged across stocks each day; Diebold-Mariano test, two-sided, 5 % level, Newey-West variance with lag L = max(h − 1, ⌊4 (T/100)^(2/9)⌋), T = number of loss dates. | 2026-11-30, spec § 5.6 |
| 3 | Main tests and correction | Holm correction over four tests: T1 LSTM vs HAR* (h = 1), T2 LSTM vs HAR* (h = 5), T3 HAR* + calendar vs HAR* (h = 1), T4 HAR* + calendar vs HAR* (h = 5). HAR* = the better of per-stock and pooled HAR in QLIKE on the 2007 validation. All other comparisons (revisions, LSTM + Fed variables, announcement days, crises, crises × announcements, signed revisions) are exploratory, outside Holm. | 2026-11-30, spec § 5.4, 5.6 |
| 4 | Crisis windows | 2008-09-15 to 2009-06-30; 2020-02-20 to 2020-06-30; 2022-01-03 to 2022-12-30. | 2026-11-30, Dylan |
| 5 | Gaussian-process criterion | Brown-Forsythe test at 5 % comparing the dispersion of HAR* residuals (daily cross-sectional mean, log-variance) on days [−1, +1] around scheduled FOMC meetings with all other days, over 2002–2007. If p < 0.05: Gaussian process on announcement days with uncertainty intervals. Otherwise: the statistic and p-value are reported. | 2026-11-30, Dylan |
| 6 | Tuning grid | At most 6 configurations (16 or 32 units; learning rate 0.001 or 0.0003; `nn.Dropout` 0 or 0.1 after the LSTM), one variable at a time, on the first window only, validation 2007, no 2008 data. | 2026-11-30, spec § 5.4 |
| 7 | LSTM protocol | 3 seeds (42, 43, 44), forecasts averaged; re-training every 1 January (expanding window, tests 2008-01-02 to 2026-11-02); purge: an origin enters training only if its target ends by the previous 31 December; validation = last 252 common dates of the purged sample; at most 10 epochs, patience 2, best epoch kept. HAR is estimated on exactly the period of the LSTM weights. | 2026-11-30, spec § 5.4, 5.5, 5.7 |
| 8 | Rolling-window robustness | The rolling window keeps 5 years of training data, the same length as the first expanding window; it moves forward by one year at each yearly re-training. | 2026-12-01, Dylan |
| 9 | Execution | LSTM runs use 3 processes in parallel on the Mac, 1 PyTorch thread each, under `caffeinate`, provided the forecasts are identical to a single run on the first window (check of 2026-12-01 below). | 2026-12-01, Dylan |
| 10 | Error analysis | The list of the 10 worst days states explicitly whether any of the 6 floored days (variance set to 1e-8) is among them. | 2026-12-01, Dylan |
| 11 | Computing levers | None. Projected LSTM time on the Mac for the whole scope: 32 h (mean epochs) to 46 h (10 epochs) in one process (`tables/lstm_time_projection.csv`). | 2026-12-01, Dylan (no lever needed) |
| 12 | SEP-meeting indicator `sep_next_h` | Before 2011-04-27 the indicator follows the SEP publication date (release of the minutes, column `minutes_release` of `fomc_calendar.csv`, equal to the ALFRED date); from 2011-04-27 it follows the meeting date. It is 0 before 2007-11-20 (first SEP). `fomc_next_h` always follows the meeting date and uses scheduled meetings only. | 2026-12-01, Dylan |

## Checks recorded

- 2026-12-01, parallel vs single run (`code/src/run_parallel.py`, first window, h = 1): 3 processes in parallel (seeds 42, 43, 44, 1 thread each, `caffeinate -i`) and one single run (seed 42) give identical forecasts, maximum absolute difference 0.0 on 25 200 validation and 25 300 test rows. Wall time: 71 s for the 3 parallel tasks against 55 s for one task alone.

## Section of 2026-12-01: Fed checks, HAR, losses and Diebold-Mariano

Written on 2026-12-01 before any HAR, loss or test result. The decisions below are Dylan's of 2026-12-01 (answers Q1 to Q7, "decision of Dylan, 1.12.2026"). After the commit of this file, this section is not changed without a dated note in the author's notes.

### B1. June 2020 revision

- Facts (check of 2026-12-01): the SEP of 2020-06-10 is compared with 2019-12-11, because the March 2020 SEP was not published (meeting cancelled). Its R_k is 7.62 with the std of `as_of_year` = 2020 (the next largest is 2.99), and it raises the training std of unemployment and GDP revisions from 2021 on (unemployment 0.355 → 0.666, GDP 0.347 → 0.858), which lowers every later R_k.
- Rule: the main analysis uses all 75 revisions. The only robustness check on June 2020 removes from the estimation sample the 5 closes where `sep_rev` carries this revision (2020-06-10, 06-11, 06-12, 06-15, 06-16) and excludes this revision from the standardisation std. Decision of Dylan, 1.12.2026 (Q4a).

### B2. March 2020 and the FOMC calendar

- `fomc_next_h` uses the calendar published in advance, i.e. what the market knew. The scheduled meeting of 17-18 March 2020 was cancelled (Fed page `fomchistorical2020.htm`: "March 17-18 (cancelled) Meeting - 2020") but was on the calendar published in advance: the FOMC calendar page archived on 2020-02-03 lists "March 17-18*" among the 2020 meetings (https://web.archive.org/web/20200203230932/https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm). It is kept in `data/raw/fomc_calendar.csv` with `scheduled = 1`, `sep = 1`, `cancelled = 1`. Decision of Dylan, 1.12.2026 (Q1b).
- The SEP announced for that meeting (asterisk of "March 17-18*" on the archived calendar) counts for `sep_next_h`, like the meeting counts for `fomc_next_h`: the indicators follow what the market knew in advance. Decision of Dylan, 1.12.2026 (Q8b). `sep_rev` is unchanged: no SEP was published in March 2020, so there is no revision, and the June 2020 revision is compared with December 2019.
- Resulting values: `fomc_next_1` = `sep_next_1` = 1 on 2020-03-17; `fomc_next_5` = `sep_next_5` = 1 from 2020-03-11 to 2020-03-17. The 76 SEP publications are unchanged; this meeting is not a publication.

### B3. HAR specification

| Point | Rule | Source |
|---|---|---|
| Scale | Log-variance: ln σ²_{t+h} = β0 + βd rv1_t + βw rv5_t + βm rv22_t + ε, by OLS. y1 = ln v_{t+1}; y5 = ln of the mean of v_{t+1..t+5}. | spec § 5.2, 5.4 |
| Back to variance | σ̂² = c · exp(ŷ), c = mean of exp(residual) on the training sample, same for HAR and LSTM. No lognormal correction exp(σ̂²/2). Forecasts are therefore > 0 by construction. | spec § 5.2 |
| Components | rv1, rv5, rv22 = ln of the mean Garman-Klass variance (after the 1e-8 floor) over the last 1, 5, 22 days up to t included. | spec § 5.3 |
| Versions | Per-stock HAR (100 OLS regressions) and pooled HAR. HAR* = the better of the two in QLIKE on the 2007 validation. | spec § 5.4 |
| Pooled HAR | One intercept per stock (stock fixed effects), common slopes. | Decision of Dylan, 1.12.2026 (Q5b) |
| Calendar variables | HAR* + calendar = HAR* with `fomc_next_h` and `sep_next_h` added. If HAR* is the per-stock HAR, the calendar coefficients are specific to each stock. | spec § 5.4; decision of Dylan, 1.12.2026 (Q6a) |
| Revisions | HAR* + calendar + `sep_rev`, one coefficient common to all stocks (estimated jointly), exploratory; test 2016-01-01 to 2026-11-02, initial training 2008-02-20 to 2015-12-31 (33 revisions), re-estimated each January with the column `as_of_year` of the test year. | e-mail of 13 Nov. 2026; spec § 5.4, 5.5 |
| Estimation windows | Same as the LSTM weights: test years 2008 to 2026, re-estimated each 1 January; origins whose target ends by 31 December of the previous year, minus the last 252 common dates (validation). First window: origins 2002-02-01 to 2006-12-26 (h = 1) or 2006-12-13 (h = 5). | spec § 5.5 |

### B4. Losses

- Loss on the variance, after converting forecasts with c · exp(ŷ): QLIKE(σ², f) = σ²/f − ln(σ²/f) − 1 (main, Patton 2011) and MSE = (σ² − f)², where σ² is the realised Garman-Klass variance of t+1 (h = 1) or the mean over t+1..t+5 (h = 5), and f the forecast.
- Floored days: the 6 days with the variance set to 1e-8 (BIIB 2006-03-07, 2006-03-08, 2020-11-06, 2023-06-09; GEN 2019-11-05; GILD 2002-08-06) are kept in the QLIKE. Decision of Dylan, 1.12.2026 (Q2a).
- Forecast f ≤ 0 (or not finite): the code raises an error. Decision of Dylan, 1.12.2026 (Q3a).

### B5. Diebold-Mariano tests

- d_t = mean over stocks of L(A)_{i,t} − mean over stocks of L(B)_{i,t}, one value per forecast date t; DM statistic with Newey-West variance, lag L = max(h − 1, ⌊4 (T/100)^(2/9)⌋), T = number of dates; two-sided at 5 %. Statistic and p-value reported for QLIKE and MSE, h = 1 and h = 5.
- Main tests: T1 LSTM vs HAR* (h = 1), T2 LSTM vs HAR* (h = 5), T3 HAR* + calendar vs HAR* (h = 1), T4 HAR* + calendar vs HAR* (h = 5), on 2008-01-02 to 2026-11-02.
- Main / secondary loss rule, fixed in advance: QLIKE is the main loss and MSE the secondary loss. Holm correction over the 4 QLIKE p-values of T1–T4; a separate Holm correction over the 4 MSE p-values of T1–T4. Conclusions rest on the QLIKE family. Decision of Dylan, 1.12.2026 (Q7a).
- Exploratory pairs, outside Holm, each for h = 1 and h = 5, QLIKE and MSE: HAR* + calendar + `sep_rev` vs HAR* + calendar (2016–2026); LSTM + calendar vs LSTM (2008–2026); LSTM + calendar + `sep_rev` vs LSTM + calendar (2016–2026); per-stock HAR vs pooled HAR; the pairs T1–T4 on announcement days ([−1, +1] around scheduled meetings), on each crisis window, and on crises × announcements.
- Output files (CSV) carry the working commit: the hash of HEAD, plus "uncommitted changes" when `git status` is not clean.

### B6. Robustness (additions of 2026-12-01)

- DM results recomputed without the floored days (3 targets at h = 1 and 15 at h = 5 in the test period). Decision of Dylan, 1.12.2026 (Q2a).
- June 2020: see B1 (only robustness check on this revision). Decision of Dylan, 1.12.2026 (Q4a).

## Dated changes after the freeze

- 2026-12-01, 17:40: revision test (main: pooled HAR; complementary: per-stock HAR* with one common coefficient), estimation sample of the revision comparison, Driscoll-Kraay standard errors. See the dated note `docs/plan-change-2026-12-01.md`; the section of 2026-12-01 above is unchanged.
- 2026-12-02, 08:31: LSTM tuning criterion (validation QLIKE 2007, mean of 3 seeds, order units, learning rate, dropout; the tuned configuration is reused for the LSTM with Fed variables) and Fed variables as extra input channels of the 22-day window (sep_rev standardised on the training sample); 08:49: one tuned configuration per horizon, and the LSTM revision comparison (LSTM + calendar + sep_rev vs LSTM + calendar, 2016-2026) trained on origins from 2008-02-20. See the dated note `docs/plan-change-2026-12-02.md`.
- 2026-12-02, 10:49: decisions after the review of the LSTM code, taken before any new result: mean of the three seed forecasts in variance (Q16a); a Fed channel constant in the training windows is held at that value in validation and test (Q17a); scale of sep_rev in the LSTM frozen at the last training origin of each fold (Q18a); early stopping on the same standardised MSE as training, and tuning redone (Q19a); FOMC and SEP indicators as publicly known at each close, March 2020 (Q20a). Earlier HAR results and the first tuning existed already; the provisional outputs are kept apart. See the dated note `docs/plan-change-2026-12-02-review.md`.
- 2026-12-02, 23:30: after a review of the LSTM evaluation: the pair "LSTM + calendar vs HAR* + calendar", outside list B5, is withdrawn (added without a decision, computed once); the B6 sensitivity without floored days is produced for T1-T4; wording of Q17a for a channel constant at a value other than zero. See the dated note `docs/plan-change-2026-12-02-evening.md`.
- 2026-12-05, 13:12: before any result on announcements, crises, the Gaussian-process criterion or the error analysis: a loss is dated by its target period (Q21a); the cancelled meeting of 18 March 2020 is not an announcement day (Q22a); the Brown-Forsythe residuals come from a per-stock HAR at h = 1 estimated on 2002-2007 (Q23a); definitions of the error analysis (Q24a) and of the HAR diagnostics (Q25a). See the dated note `docs/plan-change-2026-12-05.md`.
- 2026-12-05, 14:49: robustness checks R1-R5 (Parkinson, 5-year rolling window, 100 stocks drawn from the 367, LSTM window of 10 and 44 days, re-training on the whole purged sample): models, configurations, draw, re-training rule, rolling-window weights and Table 5 (Q26a-Q32a), fixed before any robustness result. See the dated note `docs/plan-change-2026-12-05-robustness.md`.
- 2026-12-05, 21:34: after the code review by Codex: first SEP counted from its announcement of 14.11.2007 (Q33), R5 on the whole purged sample (Q34), DM p-values of subperiod cells under 30 dates flagged as unreliable (Q35), analyses outside list B5 labelled (Q36), worst dates with their target period and MSE (Q37); every model recomputed. See the dated note `docs/plan-change-2026-12-05-codex.md`.
- 2026-12-06, 11:53: signed SEP revisions per series (item 3, P-018), one model per series: r_{s,k} = mean over common target years of the signed revision divided by the training std of series s (as for R_k), on the 5 closes from the publication-day close; pooled HAR + calendar + x_s (one common coefficient) vs pooled HAR + calendar, revision sample, test 2016-2026, h = 1 and 5, DM in QLIKE and MSE, Driscoll-Kraay coefficients; exploratory, outside Holm, no multiple-testing correction. Fixed before any result on signed revisions. See the dated note `docs/plan-change-2026-12-06-signed-revisions.md`.
