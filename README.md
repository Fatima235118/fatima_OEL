# Lab 12 - Bike Demand Prediction App

This is my open-ended lab for Data Science (CS-402L). The app is for a bike rental operator. It estimates rentals for one hour and warns if demand may reach 100 or more. I assumed the station has 100 bikes available, and that running short is worse than sending extra bikes.

## Dataset
I used `hour.csv` from the [UCI Bike Sharing Dataset](https://doi.org/10.24432/C5W894) (Fanaee-T, 2013, CC BY 4.0). It has city-wide data from Washington, D.C. for 2011-2012. Put the file in `data/`. Rentals are counted per hour, temperature is in °C, humidity in % and wind speed in km/h.

## How to run
    python -m pip install -r requirements.txt
    python train_model.py
    python check_app.py
    python -m streamlit run app.py

## What I found in the data
The data has 17,379 rows with no missing values or duplicates. I noticed 22 rows with 0% humidity, which is not realistic. I kept those rows because the rental counts are fine, and filled humidity with the training median. The row count stayed at 17,379.

In the training data, the average is about 5 rentals at 4 am, 276 at 8 am and 352 at 5 pm. Since demand does not rise in a straight line, I treated hour as a category.

I did not use `casual` and `registered` because they add up to the target. I also left out `instant`, `dteday`, `yr`, `season` and `atemp`.

## Train, validation and test split
I split the data by date (60/20/20), because the app predicts future demand.

| Part | Rows | Dates | Below 100 | 100 or more |
|---|---|---|---|---|
| Train 60% | 10,427 | 2011-01-01 to 2012-03-15 | 4,884 | 5,543 |
| Validation 20% | 3,476 | 2012-03-15 to 2012-08-07 | 1,015 | 2,461 |
| Test 20% | 3,476 | 2012-08-07 to 2012-12-31 | 1,111 | 2,365 |

## Regression
On validation data, Linear Regression had an MAE of 114.2 bikes. Always guessing the training median gave 199.6.

## Classifiers
I used F2 as the main score because it gives more weight to recall.

| Classifier | Key settings | F2 | Recall | Precision | Trade-off |
|---|---|---|---|---|---|
| Logistic Regression | C=1, scaled | 0.914 | 0.901 | 0.969 | Simple, misses the most shortages |
| Decision Tree | depth 10, leaf 10 | **0.944** | **0.945** | 0.939 | Fewest misses, most false alarms |
| Random Forest | 150 trees, leaf 4 | 0.935 | 0.924 | 0.982 | Few false alarms, larger model |
| SVM | RBF, C=2, scaled | 0.925 | 0.911 | 0.988 | Highest precision, more misses |

I selected the Decision Tree. It had the best F2 and missed the fewest busy hours, although it gave more false alarms than the others.

## Test results
The test MAE was 116.3 bikes (median baseline: 188.7). The Decision Tree scored 0.894 F2, 0.885 recall and 0.931 precision.

| | Predicted normal | Predicted high |
|---|---|---|
| Actual normal | 956 | 155 (unneeded delivery) |
| Actual high | 271 (missed shortage) | 2094 |

## Checks
Common inputs: Tuesday, June, clear, not a holiday, humidity 55%, wind 12 km/h.

| Case | Inputs | Expected | Actual (app and direct Python match) |
|---|---|---|---|
| Below cutoff | hour 3, 10 °C | Low estimate, no alert | -21.195293 (shown as 0), class 0 |
| At/above cutoff | hour 17, 24 °C | Estimate ≥100, alert | 371.810468 (shown as 372), class 1 |
| Invalid | hour 25, temp "abc" | Both fields named, no prediction | As expected |

## Limitations
The regression can predict negative rentals, for example at 3 am, so the app shows 0. Its average error is also large compared with the cutoff of 100. The data comes from a whole city, so an operator should check current stock and local events before acting.