# Model card · Day-ahead rental volume and surge alerts

## Intended decision

Estimate completed, system-wide rentals for one target hour, issued 24 local clock hours before it starts. A surge means at least 400 observed rentals in that hour. An analyst can use the count for planning and the alert for review. The archive covers a single historical system and contains neither station inventory nor unmet demand. Decisions about moving individual bikes, staffing costs, or present-day service levels require additional data.

## Training data and information boundary

The fitted artifact uses 2011–2012 observations from Washington, D.C. Each input row has a target timestamp and holiday flag from the planning calendar. The time fields are local hour labels. The archive lacks UTC offsets to resolve repeated daylight-saving hours. This backtest therefore measures a local-clock horizon. [Data provenance](data/README.md)

The five calendar features are hour, weekday, month, holiday and working day. History features are exact counts 48, 168 and 336 hours earlier, mean count across the most recent 24 completed hourly buckets, and mean count at the same hour two through eight days earlier. Means use available observations. Missing lag values remain unknown. Boosting handles them natively and the linear-model pipelines impute from the fitting fold. The weekly baseline falls back to that fold's median count for a missing weekly observation.

For target hour *t*, the newest accessible count has bucket start *t* minus 25 hours. Later counts, contemporaneous weather, the record identifier, and rider-type totals are excluded. In particular, casual plus registered equals the target. Actual weather enters only the error report. The backtest assumes completed counts arrive immediately and the holiday flag is known at issue time.

## Evaluation design

| Stage | Target times, inclusive | Hours | Surges | Use |
| --- | --- | ---: | ---: | --- |
| Training | Jan 1, 2011–Jul 30, 2012 | 13,723 | 1,473 | Fit parameters and select model families |
| Validation | Aug 1–Sep 29, 2012 | 1,440 | 422 | Compare candidates and set cutoffs |
| Test | Oct 1–Dec 31, 2012 | 2,168 | 379 | Evaluate the frozen models and decision rules |

Three expanding training windows predict the following 28 days starting October 1, 2011, February 1, 2012 and June 1, 2012. A 24-hour gap before each evaluation window ensures the fitting labels are complete by the earliest issue time. The same rule separates train, validation and test. Earlier observations from within an evaluation window can become history for later hourly forecasts once they finish. The fitted parameters stay fixed. [Exact split counts](reports/run.json)

Candidate models included ridge regression, logistic regression with and without balanced class weights, and histogram gradient boosting. Full-feature boosting searched 7, 15 and 31 maximum leaves with learning rate 0.075 and 160 boosting iterations. A 15-leaf calendar-only model tests the contribution of history. Regression selection minimizes the equally weighted mean of the three fold MAEs. Classifier selection maximizes mean fold average precision (AP). AP measures the quality of the ranking of positive hours across cutoffs, useful when training prevalence is only 10.7%. [Selection code](bikeshare/train.py) · [Fold results](reports/cross_validation.csv)

## Selected models and tradeoffs

**Count forecast.** The 15-leaf boosted regressor with history averaged 45.1 rentals of error in cross-validation. The same tree settings with calendar alone averaged 71.5, and the seasonal baseline averaged 52.0. Historical volume therefore adds value beyond recurring calendar patterns. On validation its MAE was 49.6 versus the baseline's 51.9. On test it was 52.6 versus 72.1.

**Surge ranking.** Calendar-only boosting averaged .856 AP across folds, ahead of the best history-augmented boosted classifier (.801). Temporal variation matters. In the subsequent validation window the 7-leaf full-feature classifier reached .938 AP, above the calendar model's .900. The saved calendar model follows the original cross-validation selection rule.

**Alert cutoff.** Each ranking model maximized F1 on validation, weighting precision and recall equally. The selected classifier's cutoff was 0.023695 and the baseline's was 402 prior-week rentals. This low score cutoff, together with prevalence changing from 10.7% in training to 29.3% in validation and 17.5% in test, makes probability calibration an open question. A separate comparator triggers whenever the selected regressor predicts 400 or more. Its score for AP and ROC AUC is the continuous count forecast.

| Test rule | True alerts | False alerts | Missed surges | Correct quiet hours | Precision | Recall | F1 | AP | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weekly baseline | 282 | 138 | 97 | 1,651 | .671 | .744 | .706 | .762 | .918 |
| Calendar classifier | 259 | 67 | 120 | 1,722 | .794 | .683 | .735 | .787 | .944 |
| Predicted count ≥ 400 | 296 | 66 | 83 | 1,723 | .818 | .781 | .799 | .865 | .968 |

A missed surge and a false alarm may have very different operational costs. The archive provides neither cost. F1 is an explicit evaluation choice and deployment would require an operating point agreed with the planning team. [All validation comparisons](reports/alerts.csv) · [Errors and limitations](reports/ERROR_ANALYSIS.md)

## Engineer handoff

The trusted local artifact contains the fitted regressor, classifier, ordered feature lists, event definition and classifier cutoff. Use Python 3.12 with the pinned scikit-learn 1.8.0 environment. Joblib uses pickle serialization, so load only a trusted artifact. [Fitted bundle](models/day_ahead.joblib) · [Dependencies](requirements.txt)

```python
import pandas as pd
from bikeshare.predict import forecast

history = pd.read_csv("examples/history.csv", index_col="timestamp")["count"]
targets = pd.read_csv("examples/targets.csv", index_col="timestamp")["holiday"]
predictions = forecast(history, targets)
```

Supply unique local timestamps on exact hours, nonnegative integer observations and a binary target holiday flag. Supply up to 14 days of history before each target for full feature coverage. Omit absent hours. With sparse history, expect less reliable counts. Outputs are nonnegative expected rentals, a continuous surge score, and a Boolean classifier alert. To evaluate the count-based rule, compare `predictions.expected_rentals >= 400`. The two rules can disagree because they use different features and objectives.

A present-day pilot would need contemporary backtesting, a timezone-aware feed with measured reporting delays, and archived weather forecasts available at the actual issue time. Compare MAE, signed bias, prevalence, precision and recall by calendar week and weather regime before using forecasts to schedule resources.
