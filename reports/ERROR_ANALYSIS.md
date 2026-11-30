# Where the forecasts fail

The count model overpredicted by 5.8 rentals per hour on average across the 2,168 held-out hours. That small signed average hides errors in opposite directions. It overpredicted the 1,789 below-surge hours by 22.0 on average and underpredicted the 379 surge hours by 70.8. Grouping by the realized outcome partly creates this pattern, since unusually high outcomes tend to have negative forecast errors. Weather and day type give a more operational view. [All slices and supports](error_slices.csv)

| Test slice | Hours | Actual surges | Count MAE | Mean forecast minus actual | Weekly baseline MAE | Classifier false alarms | Classifier misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Working day | 1,449 | 250 | 47.9 | +0.4 | 67.2 | 31 | 74 |
| Weekend or holiday | 719 | 129 | 62.2 | +16.6 | 81.8 | 36 | 46 |
| Clear | 1,224 | 254 | 52.2 | −7.3 | 65.1 | 22 | 86 |
| Mist or cloud | 784 | 116 | 41.6 | +7.4 | 69.1 | 25 | 34 |
| Rain or snow | 160 | 9 | 110.1 | +98.2 | 140.3 | 20 | 0 |

Weather is the realized condition attached to the target hour. In the rain-or-snow slice the classifier raised 29 alerts and only nine were actual surges. All nine were caught, but that is a small sample. Weather and day-type rows overlap. These are descriptive slices of one quarter. [Weather definitions](https://doi.org/10.24432/C5W894)

## Two individual errors

**October 2 at 08:00, the largest overprediction.** A Tuesday commute had drawn 805 rentals the previous week and 672 two weeks earlier. The regressor forecast 722, and the classifier raised an alert. Only 134 rentals occurred. The recorded weather fell into the rain/snow category. The historical commute signal explains the direction of the forecast, while weather is one plausible contributor to the shortfall. The records cannot identify its causal effect.

**November 11 at 15:00, the largest underprediction.** A clear Sunday afternoon drew 724 rentals. The mean for the same hour two through eight days earlier was 312. The regressor forecast 360 and the classifier missed the surge. The weekly baseline of 449 would have raised an alert. The calendar classifier gives the same score to hours with identical calendar features, so it cannot react to unusually strong recent demand. The archive contains no event attendance or station availability to explain the spike. [Individual predictions](test_predictions.csv)

## What to test next

The held-out alert results suggest trying the regression-based rule in the next chronological window. It recovered 37 more surges than the classifier with one fewer false alarm. Preserve this quarter as the reported comparison and evaluate the prospective choice on fresh data.

For the count model, the +98.2 rental bias in wet weather suggests a specific experiment. Join weather forecasts by their issue timestamp, hold the split and baseline constant, and test whether adding day-ahead precipitation predictions lowers wet-hour MAE without increasing error overall. Using observed weather in backtesting would give the model information unavailable to a planner.
