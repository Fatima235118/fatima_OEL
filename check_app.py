"""Three documented checks: compares the app with direct Python predictions."""
import joblib, pandas as pd
from streamlit.testing.v1 import AppTest

m = joblib.load("model/models.joblib")
cases = {"Below cutoff": ("3", "10"), "At/above cutoff": ("17", "24"), "Invalid entry": ("25", "abc")}
for name, (hr, temp) in cases.items():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.text_input(key="hr").set_value(hr)
    at.text_input(key="temp_c").set_value(temp)
    at.button[0].click().run()
    assert not at.exception, at.exception
    print(f"\n{name}: hour={hr}, temp={temp}, Tuesday, June, clear, no holiday, humidity=55, wind=12")
    if at.error:
        print("  App rejected:", [e.value for e in at.error])
        continue
    row = pd.DataFrame([dict(hr=int(hr), weekday=2, mnth=6, holiday=0, workingday=1, weathersit=1,
                             temp_c=float(temp), humidity=55.0, windspeed_kmh=12.0)])[m["features"]]
    value, cls = m["regressor"].predict(row)[0], int(m["classifier"].predict(row)[0])
    shown = next(x.value for x in at.markdown if x.value.startswith("Regression output"))
    assert shown == f"Regression output: {value:.6f} | Classifier class: {cls}"
    print("  Python:", round(float(value), 6), cls, "| App:", shown, "| MATCH")
