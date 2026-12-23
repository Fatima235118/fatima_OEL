"""Train, compare and save the bike demand pipelines. Run: python train_model.py"""
import io, urllib.request, zipfile
from pathlib import Path
import joblib, sklearn, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, fbeta_score, mean_absolute_error, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CSV = Path("data/hour.csv")
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
CUTOFF, SEED = 100, 42
CATS = ["hr", "weekday", "mnth", "holiday", "workingday", "weathersit"]
NUMS = ["temp_c", "humidity", "windspeed_kmh"]
FEATURES = CATS + NUMS

if not CSV.exists():
    CSV.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extract("hour.csv", CSV.parent)

# 1. Inspect and clean
df = pd.read_csv(CSV)
df.info()
print("Missing:", int(df.isna().sum().sum()), "| Duplicates:", df.duplicated().sum())
rows_before = len(df)
df = df.drop_duplicates().sort_values(["dteday", "hr"]).reset_index(drop=True)
df["temp_c"] = df["temp"] * 41
df["humidity"] = df["hum"] * 100
df["windspeed_kmh"] = df["windspeed"] * 67
bad = df["humidity"] == 0
df.loc[bad, "humidity"] = float("nan")   # sensor fault: keep row, impute later
print(f"Rows before {rows_before}, after {len(df)}; zero-humidity readings fixed: {bad.sum()}")

# 2. Time-ordered 60/20/20 split
X, y = df[FEATURES], df["cnt"]
label = (y >= CUTOFF).astype(int)
a, b = int(len(df) * .6), int(len(df) * .8)
train, val, test = slice(0, a), slice(a, b), slice(b, None)
for name, s in [("train", train), ("validation", val), ("test", test)]:
    part = df.iloc[s]
    print(name, len(part), part.dteday.iloc[0], "to", part.dteday.iloc[-1], label.iloc[s].value_counts().to_dict())
print("\nTraining rows: demand by hour\n", df.iloc[train].groupby("hr")["cnt"].agg(["mean", "median"]).round(1))

def pipe(model):
    cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore"))])
    num = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return Pipeline([("prep", ColumnTransformer([("cat", cat, CATS), ("num", num, NUMS)])), ("model", model)])

# 3. Regression against a median baseline
reg = pipe(LinearRegression()).fit(X.iloc[train], y.iloc[train])
median = y.iloc[train].median()
val_mae = mean_absolute_error(y.iloc[val], reg.predict(X.iloc[val]))
val_base = mean_absolute_error(y.iloc[val], [median] * (b - a))
print(f"\nValidation MAE {val_mae:.1f} bikes | median baseline {val_base:.1f} bikes")

# 4. Four classifiers; primary metric is F2 (recall weighted above precision)
models = {
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=4, random_state=SEED),
    "Support Vector Machine": SVC(C=2.0, kernel="rbf", gamma="scale"),
}
fitted, rows = {}, []
for name, model in models.items():
    fitted[name] = pipe(model).fit(X.iloc[train], label.iloc[train])
    p, t = fitted[name].predict(X.iloc[val]), label.iloc[val]
    rows.append({"Classifier": name, "F2": fbeta_score(t, p, beta=2),
                 "Recall": recall_score(t, p), "Precision": precision_score(t, p)})
table = pd.DataFrame(rows).round(3)
print(table.to_string(index=False))
best = table.loc[table["F2"].idxmax(), "Classifier"]

# 5. One final test
p, t = fitted[best].predict(X.iloc[test]), label.iloc[test]
test_res = {"mae": mean_absolute_error(y.iloc[test], reg.predict(X.iloc[test])),
            "base_mae": mean_absolute_error(y.iloc[test], [median] * len(t)),
            "f2": fbeta_score(t, p, beta=2), "recall": recall_score(t, p),
            "precision": precision_score(t, p), "cm": confusion_matrix(t, p).tolist()}
print("\nSelected:", best, "\nTest:", test_res)

Path("model").mkdir(exist_ok=True)
joblib.dump({"regressor": reg, "classifier": fitted[best], "classifier_name": best,
             "features": FEATURES, "cutoff": CUTOFF, "units": "bikes rented per hour",
             "labels": {0: "Normal demand", 1: "High demand: arrange extra bicycles"},
             "test": test_res, "table": table.to_dict("records"),
             "sklearn": sklearn.__version__}, "model/models.joblib", compress=3)
print("Saved model/models.joblib")
