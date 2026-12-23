# Lab 12: Bike Demand Planner

## User and decision
A bicycle rental station operator decides whether to arrange extra bicycles for a given hour.
**Cutoff: 100 rentals per hour**, a scenario assumption that available capacity is 100 bicycles.
A missed shortage (lost customers) is assumed to cost more than an unnecessary delivery.

## Data
UCI Bike Sharing Dataset, `hour.csv` (Fanaee-T, 2013, CC BY 4.0, https://doi.org/10.24432/C5W894).
City-wide Washington, D.C. counts, 2011–2012. Place it at `data/hour.csv`; if absent, the training script downloads it.
Units: target in bikes per hour; temperature °C (`temp`×41); humidity % (`hum`×100); wind km/h (`windspeed`×67).

## Run
    python -m pip install -r requirements.txt
    python train_model.py
    python check_app.py
    python -m streamlit run app.py

## Pandas findings
- `df.info()` / `isna()` / `duplicated()`: 17,379 rows, 0 missing, 0 duplicates. 17,379 rows after cleaning.
- Cleaning decision: 22 rows had 0% humidity, which is physically implausible. The rows are kept (their counts are valid),
  humidity is set to missing and filled with the training median inside the pipeline.
- Training rows: mean demand is 5.1 at 04:00, 276.4 at 08:00 and 352.4 at 17:00. So hour is one-hot encoded, not treated as linear.
- Excluded: `casual`, `registered` (they add up to `cnt`), `instant` (identifier), `dteday`, `yr`, `season` (month covers it), `atemp`.
- Weather inputs assume a forecast is available. The models were trained on observed weather, so real accuracy may be lower.

## Split (time order, same for all models, seed 42)
| Part | Rows | Dates | Below 100 | 100 or more |
|---|---|---|---|---|
| Train 60% | 10,427 | 2011-01-01 to 2012-03-15 | 4,884 | 5,543 |
| Validation 20% | 3,476 | 2012-03-15 to 2012-08-07 | 1,015 | 2,461 |
| Test 20% | 3,476 | 2012-08-07 to 2012-12-31 | 1,111 | 2,365 |

## Regression (validation)
Linear Regression MAE **114.2 bikes**; training-median baseline **199.6 bikes**.

## Classifiers (validation)
Primary metric, chosen before comparing: **F2**, which weights recall above precision.

| Classifier | Key settings | F2 | Recall | Precision | Trade-off |
|---|---|---|---|---|---|
| Logistic Regression | C=1, scaled | 0.914 | 0.901 | 0.969 | Simple, misses the most shortages |
| Decision Tree | depth 10, leaf 10 | **0.944** | **0.945** | 0.939 | Fewest misses, most false alarms |
| Random Forest | 150 trees, leaf 4 | 0.935 | 0.924 | 0.982 | Few false alarms, larger model |
| SVM | RBF, C=2, scaled | 0.925 | 0.911 | 0.988 | Highest precision, more misses |

**Choice: Decision Tree**, with the highest F2 and recall.

## Independent test (evaluated once)
Test MAE **116.3 bikes** (baseline 188.7). F2 0.894, recall 0.885, precision 0.931.

| | Predicted normal | Predicted high |
|---|---|---|
| Actual normal | 956 | 155 (unneeded delivery) |
| Actual high | 271 (missed shortage) | 2094 |

## Documented checks
Common inputs: Tuesday, June, clear, not a holiday, humidity 55%, wind 12 km/h.

| Case | Inputs | Expected | Actual (app and direct Python match) |
|---|---|---|---|
| Below cutoff | hour 3, 10 °C | Low estimate, no alert | -21.195293 (shown as 0), class 0 |
| At/above cutoff | hour 17, 24 °C | Estimate ≥100, alert | 371.810468 (shown as 372), class 1 |
| Invalid | hour 25, temp "abc" | Both fields named, no prediction | As expected |

## Limitations
- Linear Regression can give negative demand (the 03:00 case). The app shows 0 and keeps the raw value visible.
- An average error of about 116 bikes is large next to a cutoff of 100, so treat the estimate as rough.
- City-wide historical data is not one station's demand. Check current stock and local events before acting.

## Screenshots
Add your three browser screenshots as `screenshots/below.png`, `above.png` and `invalid.png`.

![Below cutoff](screenshots/below.png)
![Above cutoff](screenshots/above.png)
![Invalid entry](screenshots/invalid.png)
