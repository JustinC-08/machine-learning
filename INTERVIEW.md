# Interview walkthrough

## A 60-second explanation to practice

“A bike-share planner needs to know tomorrow's busy hours. I framed that as two questions. How many rentals will happen, and will there be at least 400 in an hour? The benchmark was what happened at that hour last week. I built calendar and demand-history features using only information available 24 hours ahead, then compared models across expanding time windows. On the last three months, gradient boosting cut average error from 72 rentals to 53. The most interesting result was the alert comparison. Thresholding the count forecast caught 296 busy hours, while a separate classifier caught 259 with almost the same number of false alarms. I'd test the simpler rule prospectively. The biggest remaining forecasting problem was wet weather.”

Use this as a practice outline. Be ready to run the example, change a feature, and explain a result in your own words.

## Show three things in the repository

1. Run `python -m bikeshare.predict --history examples/history.csv --targets examples/targets.csv`. At 07:00 the count forecast is 501 and the classifier stays quiet. The actual count is 483. Explain how a calendar classifier can miss a surge that the history-aware regressor catches.
2. Open the clock-boundary test. For a forecast issued at 08:00, change every count from 08:00 onward. Predictions must have identical features because the 08:00–09:00 bucket has only just begun. [Test](tests/test_forecast.py)
3. Open the row for October 2 at 08:00. Last week's 805 rentals made a busy commute plausible, but only 134 occurred. Explain how you would evaluate weather forecasts that were actually available on the previous day. [Error report](reports/ERROR_ANALYSIS.md)

## Questions worth rehearsing

**Why is last week a hard baseline to beat?** It already captures weekday and hour effects, including commuter peaks. A constant prediction would understate the value of that information. On validation, boosting improved MAE by only 2.3 rentals per hour. The larger test improvement shows why reporting the period matters.

**How did you handle imbalance?** Only 10.7% of training hours crossed the threshold. The project compared regular and class-weighted logistic regression, ranked candidates by average precision, and chose alert cutoffs on validation. Balanced class weights lowered mean fold AP from .801 to .769. A quiet-only classifier could score 82.5% test accuracy while missing all 379 surges.

**What evidence says the engineered features helped?** Compare the 15-leaf models with identical boosting settings. Adding lagged demand to the regressor reduced mean fold MAE from 71.5 to 45.1. The same comparison went the other way for classifiers on fold AP. Feature value depends on the target, training period and metric.

**Why preserve a classifier that lost to a simple rule?** It won the training-fold selection criterion. Keeping that choice makes the test result honest. The count-based rule is a good candidate for a new period. Repeatedly switching models against the same test data would turn it into another validation set.

**What does the study leave unanswered?** Rentals measure completed trips. There are no records of people who wanted a bike but could not find one. The data also cannot show that any staffing policy saved money. For that claim, define operational costs with the planning team and evaluate decisions using contemporary data.
