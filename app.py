import base64
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Demand Planner", page_icon="🚲", layout="wide")
BIKE = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 400 250' fill='none' stroke='#c2257a' stroke-width='9' stroke-linecap='round' stroke-linejoin='round' opacity='.22'>
<circle cx='85' cy='165' r='72'/><circle cx='315' cy='165' r='72'/>
<path d='M85 165L150 80H270L200 165H85M135 55L200 165M270 80L315 165M270 80L258 45H290M115 55H158'/>
<circle cx='200' cy='165' r='16'/></svg>"""
bike = base64.b64encode(BIKE.encode()).decode()

st.markdown("""<style>
.stApp{background:url("data:image/svg+xml;base64,BIKEDATA") center bottom/min(95vw,1200px) no-repeat fixed,
 linear-gradient(135deg,#bde0fe,#e2d4ff 45%,#ffc8dd) fixed}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:96%;padding-top:3.5rem}
.stApp p,.stApp label{font-weight:700;color:#4a1942}
.hero{background:linear-gradient(120deg,#3a86ff,#8338ec,#ff4d9d);padding:2.2rem;border-radius:28px;text-align:center;box-shadow:0 10px 30px rgba(131,56,236,.3);margin-bottom:1.2rem}
.hero h1{color:#fff;font-size:3.2rem;font-weight:900;margin:0}.stApp .hero p,.stApp .hero b{color:#fff;font-size:1.15rem}
div[data-testid="stForm"],div[data-testid="stMetric"]{background:rgba(255,255,255,.72);border:2px solid #fff;border-radius:24px;padding:1.4rem;box-shadow:0 8px 24px rgba(194,37,122,.18)}
div[data-testid="stFormSubmitButton"] button{background:linear-gradient(90deg,#3a86ff,#ff4d9d);border:0;border-radius:40px;padding:.8rem}
.stApp div[data-testid="stFormSubmitButton"] button p{color:#fff;font-size:1.3rem;font-weight:900}
.alert{padding:1.2rem;border-radius:20px;border-left:10px solid;margin:.6rem 0;font-weight:900;font-size:1.3rem;color:#4a1942}
.high{border-color:#e5176f;background:#ffd6e7}.ok{border-color:#2f6fed;background:#d6e6ff}
</style>""".replace("BIKEDATA", bike), unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load("model/models.joblib")

try:
    m = load_bundle()
except FileNotFoundError:
    st.error("Model file not found. Run: python train_model.py")
    st.stop()

st.markdown(f"""<div class="hero"><h1>🚲🌸 Bike Demand Planner</h1>
<p>For rental station operators deciding when to arrange extra bicycles. An alert means demand is
likely to reach <b>{m['cutoff']} or more rentals in one hour</b>, our assumed capacity.</p></div>""",
            unsafe_allow_html=True)

DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
WEATHER = {1: "Clear or partly cloudy", 2: "Mist or cloudy", 3: "Light rain or snow", 4: "Heavy rain, ice or fog"}
# key: (label, minimum, maximum, default, whole number only)
RULES = {"hr": ("Hour of day (0 to 23, 24-hour clock)", 0, 23, "17", True),
         "temp_c": ("Temperature (°C, 0 to 41)", 0, 41, "24", False),
         "humidity": ("Humidity (%, 1 to 100)", 1, 100, "55", False),
         "windspeed_kmh": ("Wind speed (km/h, 0 to 57)", 0, 57, "12", False)}

with st.form("inputs"):
    left, right = st.columns(2)
    day = left.selectbox("Weekday", DAYS, index=2)
    month = right.selectbox("Month", MONTHS, index=5)
    weather = left.selectbox("Forecast weather", list(WEATHER), format_func=WEATHER.get)
    holiday = right.selectbox("Public holiday", ["No", "Yes"])
    raw = {k: (left if i % 2 == 0 else right).text_input(r[0], r[3], key=k) for i, (k, r) in enumerate(RULES.items())}
    submitted = st.form_submit_button("Predict demand", type="primary", width="stretch")

if submitted:
    values, errors = {}, []
    for key, (label, low, high, _, whole) in RULES.items():
        try:
            v = float(raw[key].strip())
            if not low <= v <= high or (whole and not v.is_integer()):
                raise ValueError
            values[key] = int(v) if whole else v
        except ValueError:
            kind = "a whole number" if whole else "a number"
            errors.append(f"**{label}**: enter {kind} from {low} to {high}.")
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    weekday, is_holiday = DAYS.index(day), int(holiday == "Yes")
    row = pd.DataFrame([{**values, "weekday": weekday, "mnth": MONTHS.index(month) + 1,
                         "holiday": is_holiday, "weathersit": weather,
                         "workingday": int(weekday not in (0, 6) and not is_holiday)}])[m["features"]]
    raw_estimate = float(m["regressor"].predict(row)[0])
    estimate = max(0.0, raw_estimate)  # demand cannot be negative
    alert = int(m["classifier"].predict(row)[0])

    st.subheader("Result")
    c1, c2 = st.columns(2)
    c1.metric("Estimated rentals (bikes per hour)", f"{estimate:.0f}")
    c2.metric("Gap to cutoff (bikes)", f"{estimate - m['cutoff']:+.0f}")
    st.progress(min(estimate / (2 * m["cutoff"]), 1.0), text="The middle of this bar is the cutoff")
    st.markdown(f'<div class="alert {"high" if alert else "ok"}">{m["labels"][alert]}</div>', unsafe_allow_html=True)
    st.caption(f"Estimate: Linear Regression. Alert: {m['classifier_name']}.")
    if (estimate >= m["cutoff"]) != bool(alert):
        st.warning("The estimate and alert disagree because the models learned different objectives: "
                   "one predicts a quantity, the other a yes/no class. Before acting, check the latest "
                   "weather, local events and bikes currently available.")
    st.info("Limitation: trained on 2011–2012 Washington, D.C. city-wide data. "
            "Verify against your own station's records before relying on it.")
    with st.expander("Unrounded values and model input"):
        st.write(f"Regression output: {raw_estimate:.6f} | Classifier class: {alert}")
        st.dataframe(row, hide_index=True)

with st.expander("How reliable is this? (reserved test data)"):
    t = m["test"]
    st.write(f"Average error: {t['mae']:.1f} bikes (median baseline {t['base_mae']:.1f}). "
             f"Alert recall {t['recall']:.1%}, precision {t['precision']:.1%}.")
    st.dataframe(pd.DataFrame(t["cm"], index=["Actual normal", "Actual high"],
                              columns=["Predicted normal", "Predicted high"]))
