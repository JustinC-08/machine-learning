# BikeShare · Day-ahead demand forecasting

An operations planner has one day to prepare for a busy hour. How many rentals should they expect across Washington, D.C.'s Capital Bikeshare system, and which hours deserve a second look? This project forecasts hourly rental volume and scores the chance of crossing a planning threshold of **400 rentals**. The threshold is a project assumption. The dataset provides observed trips, with no staffing levels or capacity targets. [UCI Bike Sharing dataset](https://doi.org/10.24432/C5W894)

**The count forecast cut held-out mean absolute error by 27%, from 72.1 to 52.6 rentals per hour.** The comparison uses a practical baseline that predicts the count from the same hour last week. Rainy or snowy hours were the most expensive weather slice, averaging 110.1 rentals of error.

![Observed rentals, day-ahead forecasts and last week's counts for the first week of the test period](reports/first_test_week.png)

## Results

The test period covers 2,168 observed hours from October through December 2012. All model settings and alert cutoffs were fixed before evaluating it.

| Model | Validation MAE | Test MAE | Test RMSE |
| --- | ---: | ---: | ---: |
| Same hour last week | 51.9 | 72.1 | 119.7 |
| Gradient boosting with calendar and rental history | 49.6 | 52.6 | 83.6 |

| Busy-hour rule | Validation F1 | Test precision | Test recall | Test F1 | Test average precision | Test ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Last week's count, validation-tuned cutoff | .864 | .671 | .744 | .706 | .762 | .918 |
| Calendar classifier, validation-tuned cutoff | .839 | .794 | .683 | .735 | .787 | .944 |
| Count forecast ≥ 400 | .859 | .818 | .781 | .799 | .865 | .968 |

The alert comparison complicates the usual model-selection story. The calendar classifier had the best average precision across three training folds. On the final test period, flagging the regression forecast at 400 caught 296 of 379 surges with 66 false alarms. The classifier caught 259 with 67 false alarms. The simpler rule deserves a prospective trial. The saved bundle preserves the original classifier and cutoff so the comparison can be reproduced. [Full regression results](reports/regression.csv) · [Full classification results](reports/alerts.csv)

## Try the saved model

From the repository root with Python 3.12, run the following commands. The data and fitted model are included.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m bikeshare.predict --history examples/history.csv --targets examples/targets.csv
```

For October 1 at 08:00 the example returns **707.77 expected rentals**, a **0.4817 surge score**, and an alert. There were 784 observed rentals. A batch contains separate forecasts issued 24 local clock hours before each target. Each row uses only counts that had finished by its own issue time. The classifier score supports ranking and thresholding. Its calibration as an absolute probability has not been established.

To regenerate both fitted models, all evaluation CSVs and the figure, then check the saved-model round trip, run:

```bash
python -m bikeshare.train
python -m unittest discover -s tests -v
```

## What to inspect

- **How leakage was prevented.** At 08:00 Monday, the count for Monday 08:00–09:00 is still unknown. A Tuesday 08:00 forecast can use Monday 07:00–08:00 and earlier observations. Exact timestamp lookups also prevent missing rows from changing the forecast horizon. The training and scoring paths share the feature code. [Feature builder](bikeshare/features.py) · [Clock-boundary tests](tests/test_forecast.py)
- **How models earned their place.** Expanding-window cross-validation compared seasonal persistence, regularized linear models, class weighting, calendar-only boosting and three tree sizes. Validation set the alert cutoff. The final quarter measured performance after those decisions. [Model card and split dates](MODEL_CARD.md) · [Fold-level scores](reports/cross_validation.csv)
- **What went wrong.** A wet Tuesday commute produced only 134 trips against a forecast of 722. A clear Sunday afternoon produced 724 against a forecast of 360. The underlying observations and signed errors make each case inspectable. [Error analysis](reports/ERROR_ANALYSIS.md) · [Test predictions](reports/test_predictions.csv)
- **How to explain it.** A short walkthrough covers the decision, one leakage test, the two competing alert rules and the next experiment. [Interview guide](INTERVIEW.md)

## Data and methods

Hadi Fanaee-T's *Bike Sharing* dataset contains hourly Capital Bikeshare records from 2011–2012. The original UCI archive is included with its checksum and attribution. The scikit-learn forecasting example motivated chronological evaluation. Its threshold-tuning guide informed the separate validation step. [Data provenance and license](data/README.md) · [Lagged features and time-based evaluation](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) · [Decision-threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
