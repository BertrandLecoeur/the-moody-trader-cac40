from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "dataset_moody_trader_indicateurs_financiers.csv"
RESULTS_FILE = ROOT / "resultats_comparaison_modeles_cours.csv"
PREDICTIONS_FILE = ROOT / "backtest_predictions_cours.csv"
TARGET = "return_pct"
CATEGORICAL = {"month", "weekday", "season", "moon_phase_8", "nom_vacances"}
CAC_HISTORY = ["return_lag1_pct", "momentum_5sessions_pct", "volatility_5sessions_pct", "volatility_20sessions_pct"]
MARKET = [
    "eurostoxx50_return_1d_pct", "eurostoxx50_momentum_5d_pct", "eurostoxx50_volatility_20d_pct",
    "dax_return_1d_pct", "dax_momentum_5d_pct", "dax_volatility_20d_pct",
    "vstoxx_level", "vstoxx_change_1d", "vstoxx_change_5d_pct",
    "eurusd_return_1d_pct", "eurusd_return_5d_pct", "brent_return_1d_pct", "brent_return_5d_pct",
    "gold_return_1d_pct", "gold_return_5d_pct",
]
FINANCE = CAC_HISTORY + MARKET
WEATHER_HOLIDAY = [
    "month", "weekday", "season", "holiday_week", "holiday_weekday_count",
    "session_before_holiday", "session_after_holiday", "rain_mm", "snowfall_cm",
    "precipitation_hours", "temperature_mean_c", "sunshine_duration_seconds",
    "wind_speed_max_kmh", "rain_3d_mm", "snowfall_3d_cm", "precipitation_hours_3d",
    "temperature_mean_3d_c", "sunshine_duration_3d_seconds", "wind_speed_max_3d_kmh",
]
SEASON = ["month", "weekday", "season"]
MOON = ["moon_phase_8", "moon_phase_sin", "moon_phase_cos", "moon_illumination_pct", "moon_age_days", "full_moon_window", "new_moon_window"]
SCHOOL = ["school_vacation_day", "school_vacation_week", "school_vacation_days_in_week", "nom_vacances"]
INTERACTIONS = ["school_x_rain", "school_x_sun", "school_x_full_moon", "school_x_public_holiday_week", "rain_x_full_moon"]
ALL_CONTEXT = list(dict.fromkeys(WEATHER_HOLIDAY + SEASON + MOON + SCHOOL + INTERACTIONS))
FEATURE_SETS = {
    "Finance uniquement": FINANCE,
    "Finance + météo et jours fériés": FINANCE + WEATHER_HOLIDAY,
    "Finance + saisons": FINANCE + SEASON,
    "Finance + phases lunaires": FINANCE + MOON,
    "Finance + vacances scolaires": FINANCE + SCHOOL,
    "Finance + toutes les variables de contexte": FINANCE + ALL_CONTEXT,
}
FEATURE_NAMES = {
    "Finance uniquement": "Financial indicators only",
    "Finance + météo et jours fériés": "Finance + weather and public holidays",
    "Finance + saisons": "Finance + seasons",
    "Finance + phases lunaires": "Finance + moon phases",
    "Finance + vacances scolaires": "Finance + school holidays",
    "Finance + toutes les variables de contexte": "Finance + all context factors",
}
MODEL_NAMES = {
    "LASSO": "LASSO regression",
    "Arbre de décision": "Decision tree",
    "Forêt aléatoire": "Random forest",
    "XGBoost": "XGBoost",
    "Référence · moyenne historique": "Historical mean",
    "Référence · rendement nul": "Zero-return baseline",
}
MODELS = ["LASSO", "Arbre de décision", "Forêt aléatoire", "XGBoost"]
FEATURE_ORDER = list(FEATURE_SETS)
EDIT_LABELS = {
    "return_lag1_pct": "CAC 40 return, previous session (%)",
    "momentum_5sessions_pct": "CAC 40 return over 5 sessions (%)",
    "volatility_5sessions_pct": "CAC 40 volatility over 5 sessions (%)",
    "volatility_20sessions_pct": "CAC 40 volatility over 20 sessions (%)",
    "eurostoxx50_return_1d_pct": "EURO STOXX 50 return (%)",
    "eurostoxx50_momentum_5d_pct": "EURO STOXX 50 return over 5 sessions (%)",
    "eurostoxx50_volatility_20d_pct": "EURO STOXX 50 volatility over 20 sessions (%)",
    "dax_return_1d_pct": "DAX return (%)",
    "dax_momentum_5d_pct": "DAX return over 5 sessions (%)",
    "dax_volatility_20d_pct": "DAX volatility over 20 sessions (%)",
    "vstoxx_level": "VSTOXX level", "vstoxx_change_1d": "VSTOXX daily change",
    "vstoxx_change_5d_pct": "VSTOXX change over 5 sessions (%)",
    "eurusd_return_1d_pct": "EUR/USD daily change (%)", "eurusd_return_5d_pct": "EUR/USD change over 5 sessions (%)",
    "brent_return_1d_pct": "Brent daily change (%)", "brent_return_5d_pct": "Brent change over 5 sessions (%)",
    "gold_return_1d_pct": "Gold daily change (%)", "gold_return_5d_pct": "Gold change over 5 sessions (%)",
    "rain_mm": "Rain on the previous day (mm)", "snowfall_cm": "Snow on the previous day (cm)",
    "precipitation_hours": "Precipitation duration (hours)", "temperature_mean_c": "Mean temperature (°C)",
    "sunshine_duration_seconds": "Sunshine duration (seconds)", "wind_speed_max_kmh": "Maximum wind speed (km/h)",
    "rain_3d_mm": "Rain over 3 days (mm)", "snowfall_3d_cm": "Snow over 3 days (cm)",
    "precipitation_hours_3d": "Precipitation over 3 days (hours)", "temperature_mean_3d_c": "Mean temperature over 3 days (°C)",
    "sunshine_duration_3d_seconds": "Sunshine over 3 days (seconds)", "wind_speed_max_3d_kmh": "Maximum wind over 3 days (km/h)",
    "holiday_week": "Public holiday week (0/1)", "holiday_weekday_count": "Weekday public holiday count",
    "session_before_holiday": "Session before holiday (0/1)", "session_after_holiday": "Session after holiday (0/1)",
    "season": "Season", "month": "Month", "weekday": "Day of week",
    "school_vacation_day": "School holiday date (0/1)", "school_vacation_week": "School holiday week (0/1)",
    "school_vacation_days_in_week": "School holiday days in week", "nom_vacances": "School holiday period",
    "moon_phase_8": "Moon phase", "moon_phase_sin": "Moon phase cycle (sine)", "moon_phase_cos": "Moon phase cycle (cosine)",
    "moon_illumination_pct": "Moon illumination (%)", "moon_age_days": "Moon age (days)",
    "full_moon_window": "Within 24 hours of full moon (0/1)", "new_moon_window": "Within 24 hours of new moon (0/1)",
    "school_x_rain": "School holidays × rain", "school_x_sun": "School holidays × sunshine",
    "school_x_full_moon": "School holidays × full moon", "school_x_public_holiday_week": "School holidays × holiday week",
    "rain_x_full_moon": "Rain × full moon",
}

st.set_page_config(page_title="The Moody Trader", page_icon="📈", layout="wide")
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp {background:radial-gradient(ellipse at 82% -8%,rgba(35,91,93,.22),transparent 34rem),#0b1116;color:#e8eef0}
.block-container{max-width:1380px;padding-top:3.6rem;padding-bottom:2.7rem}
[data-testid="stHeader"]{background:rgba(11,17,22,.92)}
h1,h2,h3,h4{color:#f0f3f2;letter-spacing:-.025em} p,li{color:#c1ccd1} hr{border-color:#25343d}
.masthead{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:3px 1px 18px;border-bottom:1px solid #26343c;margin-bottom:18px}
.brand{display:flex;align-items:center;gap:11px}
.brand-icon{display:grid;place-items:center;width:39px;height:39px;border-radius:11px;background:linear-gradient(145deg,#e2a53c,#f0c46b);color:#131a1c;font-weight:900;letter-spacing:-.08em;font-size:15px}
.brand-text strong{display:block;color:#f2f3ef!important;opacity:1;font-size:15px;letter-spacing:.13em}
.brand-text span{display:block;color:#7e929c;font-size:10px;letter-spacing:.16em;margin-top:3px}
.data-badge{border:1px solid #33444c;background:#101a20;color:#b8c5c9;border-radius:99px;padding:8px 12px;font-size:10px;letter-spacing:.11em}
.data-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#dfa63f;margin-right:8px}
.hero{display:grid;grid-template-columns:minmax(0,1fr) 230px;gap:24px;align-items:center;background:linear-gradient(115deg,#12242b,#142b31 60%,#17373a);border:1px solid #2b4449;border-radius:18px;padding:26px 30px;margin-bottom:20px;box-shadow:0 12px 36px rgba(0,0,0,.18)}
.hero .eyebrow{color:#e2b55b;font-size:10px;font-weight:800;letter-spacing:.18em;text-transform:uppercase}
.hero h1{color:#f3f4ef;margin:8px 0 7px;font-size:34px;line-height:1.08}
.hero p{color:#bdcbce;margin:0;font-size:15px;max-width:680px}
.hero-stats{border-left:1px solid #3b5558;padding-left:22px;display:grid;grid-template-columns:1fr 1fr;gap:12px}
.hero-stats strong{display:block;color:#f0bb55;font-size:23px;line-height:1.1}
.hero-stats span{display:block;color:#9eb0b5;font-size:10px;letter-spacing:.08em;text-transform:uppercase;margin-top:4px}
[data-testid="stMetric"]{background:linear-gradient(145deg,#121d24,#10181e);border:1px solid #263741;border-radius:13px;padding:14px 16px;box-shadow:0 5px 16px rgba(0,0,0,.14)}
[data-testid="stMetricLabel"]{color:#93a5ac}[data-testid="stMetricValue"]{color:#f1f2ed}[data-testid="stMetricDelta"]{font-size:12px}
[data-testid="stRadio"]>label{display:none}
[data-testid="stRadio"] [role="radiogroup"]{gap:8px;flex-wrap:wrap;margin:4px 0 20px}
[data-testid="stRadio"] label[data-baseweb="radio"]{background:#121d24;border:1px solid #283942;border-radius:9px;padding:8px 13px;margin:0;transition:all .15s ease}
[data-testid="stRadio"] label[data-baseweb="radio"]:hover{border-color:#d6a345}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked){background:#dca640;border-color:#dca640;color:#101619;font-weight:700}
[data-testid="stRadio"] label[data-baseweb="radio"] p{color:inherit}
div.stButton>button[kind="primary"]{background:#dda743;border:1px solid #e8b957;color:#111719;border-radius:10px;font-weight:750;min-height:44px}
div.stButton>button[kind="primary"]:hover{background:#efbd5c;border-color:#efbd5c;color:#101619}
[data-testid="stSelectbox"],[data-testid="stMultiSelect"],[data-testid="stSlider"]{color:#dce5e8}
[data-baseweb="select"]>div{background:#111b22;border-color:#31424b}
[data-testid="stExpander"]{background:#101920;border:1px solid #25353e;border-radius:11px;overflow:hidden}
[data-testid="stAlert"]{background:#111d23;border-color:#34474f;color:#dce5e8}
[data-testid="stDataFrame"]{border:1px solid #263741;border-radius:10px;overflow:hidden}
div[data-testid="stPlotlyChart"]{background:#101920;border:1px solid #25353e;border-radius:13px;padding:8px}
.footer-note{color:#82939a;font-size:11px;letter-spacing:.04em}
@media(max-width:720px){.block-container{padding-left:1rem;padding-right:1rem}.masthead{align-items:flex-start;flex-direction:column}.data-badge{font-size:9px}.hero{grid-template-columns:1fr;padding:22px}.hero h1{font-size:28px}.hero-stats{border-left:0;border-top:1px solid #3b5558;padding:14px 0 0}[data-testid="stRadio"] [role="radiogroup"]{gap:6px}[data-testid="stRadio"] label[data-baseweb="radio"]{padding:7px 9px}}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading the historical dataset…")
def load_data():
    d = pd.read_csv(DATA_FILE, parse_dates=["cac_session_date"], encoding="utf-8-sig").sort_values("cac_session_date").reset_index(drop=True)
    d["month"] = pd.to_numeric(d["month"], errors="coerce").fillna(0).astype(int).map(lambda x: f"{x:02d}")
    d["weekday"] = d["weekday"].astype(str)
    for col in ("season", "moon_phase_8", "nom_vacances"):
        d[col] = d[col].fillna("outside school holidays" if col == "nom_vacances" else "unknown").astype(str)
    return d

@st.cache_data(show_spinner=False)
def load_results():
    d = pd.read_csv(RESULTS_FILE, encoding="utf-8-sig")
    if "choisi_sur_validation" in d:
        d["choisi_sur_validation"] = d["choisi_sur_validation"].astype(str).str.lower().isin({"true", "1", "yes"})
    return d

@st.cache_data(show_spinner=False)
def load_predictions():
    return pd.read_csv(PREDICTIONS_FILE, parse_dates=["date"], encoding="utf-8-sig")

def make_estimator(model_name, features, params):
    categorical = [n for n in features if n in CATEGORICAL]
    numeric = [n for n in features if n not in CATEGORICAL]
    scale = Pipeline([("scale", StandardScaler())]) if model_name == "LASSO" else "passthrough"
    prep = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categorical), ("numeric", scale, numeric)], remainder="drop")
    if model_name == "LASSO":
        model = Lasso(alpha=float(params["alpha"]), max_iter=30000, tol=1e-5)
    elif model_name == "Arbre de décision":
        model = DecisionTreeRegressor(random_state=42, **params)
    elif model_name == "Forêt aléatoire":
        model = RandomForestRegressor(n_estimators=80, n_jobs=1, random_state=42, **params)
    elif model_name == "XGBoost":
        if XGBRegressor is None:
            raise RuntimeError("XGBoost is not installed.")
        model = XGBRegressor(n_estimators=80, learning_rate=float(params["learning_rate"]), max_depth=int(params["max_depth"]),
            min_child_weight=10, subsample=.8, colsample_bytree=.8, reg_lambda=1.0,
            objective="reg:squarederror", eval_metric="rmse", n_jobs=1, random_state=42, verbosity=0)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("preparation", prep), ("model", model)])

@st.cache_resource(show_spinner="Fitting the model on earlier years…")
def fit_for_year(feature_name, model_name, params_json, year):
    d = load_data()
    features = FEATURE_SETS[feature_name]
    train = d.loc[d["cac_session_date"].dt.year < int(year)].dropna(subset=features + [TARGET])
    model = make_estimator(model_name, features, json.loads(params_json))
    model.fit(train[features], train[TARGET])
    return model

def model_display(name):
    return MODEL_NAMES.get(name, name)

def feature_display(name):
    return FEATURE_NAMES.get(name, name)

def header():
    st.markdown("""
    <div class="masthead">
      <div class="brand"><div class="brand-icon">MT</div><div class="brand-text"><strong>THE MOODY TRADER</strong><span>CAC 40 · HISTORICAL MODEL LAB</span></div></div>
      <div class="data-badge"><span class="data-dot"></span>HISTORICAL DATA · 07 AUG 2007 — 31 DEC 2025</div>
    </div>
    <section class="hero">
      <div><div class="eyebrow">FINANCE × EVERYDAY CONTEXT</div><h1>What helps explain<br>the next CAC 40 move?</h1>
      <p>Compare financial signals with weather, calendars and other context — then see whether they improve on a simple baseline.</p></div>
      <div class="hero-stats">
        <div><strong>4,706</strong><span>trading sessions</span></div><div><strong>19</strong><span>financial indicators</span></div>
        <div><strong>7</strong><span>market series</span></div><div><strong>5</strong><span>context families</span></div>
      </div>
    </section>
    """, unsafe_allow_html=True)
def overview(d, results):
    st.subheader("The project in one minute")
    st.write("I test whether financial indicators can estimate the next CAC 40 session return, and whether Paris weather, public holidays, seasons, moon phases or school holidays improve that estimate. These are exploratory predictors: the app tests association, not causation.")
    first, last = d.cac_session_date.min().date(), d.cac_session_date.max().date()
    a,b,c = st.columns(3)
    a.metric("CAC 40 sessions", f"{len(d):,}".replace(",", " "))
    b.metric("Historical coverage", f"{first:%d %b %Y} – {last:%d %b %Y}")
    c.metric("Financial indicators", "19 from 7 series")
    l,r = st.columns([1.2,1])
    with l:
        st.markdown("#### What goes into the study")
        st.markdown("**Financial baseline**  \nCAC 40 returns and volatility, EURO STOXX 50, DAX, VSTOXX, EUR/USD, Brent and gold.  \n\n**Context factors**  \nParis weather, French public holidays, seasons, Zone C school holidays and lunar phases.  \n\n**Models**  \nLASSO regression, decision tree, random forest and XGBoost.")
    with r:
        st.markdown("#### How dates are split")
        st.markdown("- **Train:** through 2018\n- **Validation:** 2019–2020, to choose model settings\n- **Walk-forward backtest:** 2021–2025")
        st.caption("Dates stay in order, so models do not train on future sessions.")
    st.markdown("#### CAC 40 history")
    fig = px.line(d.dropna(subset=["session_close"]), x="cac_session_date", y="session_close", color_discrete_sequence=["#e0ad4a"], template="plotly_dark")
    fig.update_layout(height=330, margin=dict(l=4,r=8,t=8,b=8), xaxis_title="", yaxis_title="CAC 40 closing level", showlegend=False, hovermode="x unified", plot_bgcolor="#101920", paper_bgcolor="#101920", font=dict(color="#c5d0d4"))
    fig.update_traces(line_width=1.5)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
    with st.expander("Data sources and limits"):
        st.markdown("- **Market series:** Yahoo Finance; VSTOXX from STOXX.\n- **Paris weather:** Open-Meteo ERA5 historical reanalysis.\n- **Public holidays:** French government open data.\n- **Moon phases:** US Naval Observatory.\n- **School holidays:** French zone calendar data.\n\nData ends on **31 December 2025**. The app does not download current data. ERA5 is a gridded reanalysis, not a sensor at one exact point in Paris.")
    if not results.empty:
        ref = results.loc[results.modele.eq("Référence · moyenne historique")]
        if not ref.empty:
            score = float(ref.iloc[0].validation_rmse_pct)
            st.info(f"Finding: the historical-mean benchmark has a validation RMSE of {score:.3f}%. No tested model or feature set improves on it for next-session signed returns.")

def comparison(results):
    st.subheader("Which models learned something useful?")
    st.write("The target is the CAC 40 percentage return for a session. Lower RMSE means predictions were closer to observed returns.")
    if results.empty:
        st.error("Model results are missing. Rebuild the course-model comparison first.")
        return
    ref = results.loc[results.modele.eq("Référence · moyenne historique")]
    if ref.empty:
        st.error("The historical-mean benchmark is missing.")
        return
    baseline = float(ref.iloc[0].validation_rmse_pct)
    rows = results.loc[results.modele.isin(MODELS)].copy()
    rows["Model"] = rows.modele.map(model_display)
    rows["Variable set"] = rows.jeu_variables.map(feature_display)
    rf = float(rows.loc[rows.modele.eq("Forêt aléatoire"),"validation_rmse_pct"].min())
    tree = float(rows.loc[rows.modele.eq("Arbre de décision"),"validation_rmse_pct"].min())
    xgb = float(rows.loc[rows.modele.eq("XGBoost"),"validation_rmse_pct"].min())
    a,b,c,e = st.columns(4)
    a.metric("Historical mean",f"{baseline:.3f}%")
    b.metric("LASSO","Same as mean")
    c.metric("Best random forest",f"{rf:.3f}%")
    e.metric("Best XGBoost",f"{xgb:.3f}%")
    st.caption(f"The decision tree scores {tree:.3f}% for every feature set. Lower is better.")
    fig = px.scatter(rows,x="validation_rmse_pct",y="Variable set",color="Model",
        category_orders={"Variable set":[feature_display(n) for n in FEATURE_ORDER],"Model":[model_display(n) for n in MODELS]},
        hover_data={"validation_rmse_pct":":.3f"},labels={"validation_rmse_pct":"Validation RMSE (%)"},template="plotly_dark",
        color_discrete_map={"LASSO regression":"#65cbb7","Decision tree":"#e0ad4a","Random forest":"#86a7d6","XGBoost":"#e68469"})
    fig.add_vline(x=baseline,line_dash="dash",line_color="#142d3c",annotation_text=f"Historical mean {baseline:.3f}%",annotation_position="top")
    fig.update_layout(height=455,margin=dict(l=6,r=14,t=26,b=18),xaxis_title="Validation RMSE (%) · lower is better",yaxis_title="",legend_title="",plot_bgcolor="#101920",paper_bgcolor="#101920",font=dict(color="#c5d0d4"))
    fig.update_xaxes(range=[1.50,1.70],gridcolor="#e8ecea")
    fig.update_yaxes(categoryorder="array",categoryarray=[feature_display(n) for n in FEATURE_ORDER])
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})
    st.caption("LASSO equals the historical mean because every fitted coefficient is zero. The other models use features but none beats the benchmark on validation.")
    with st.expander("Show exact scores"):
        view=rows[["Model","Variable set","validation_rmse_pct","validation_mae_pct","test_rmse_pct","test_mae_pct"]].rename(columns={
            "validation_rmse_pct":"Validation RMSE (%)","validation_mae_pct":"Validation MAE (%)",
            "test_rmse_pct":"Backtest RMSE (%)","test_mae_pct":"Backtest MAE (%)"})
        st.dataframe(view.style.format({c:"{:.3f}" for c in view.columns if " (%)" in c}),hide_index=True,width="stretch")
        st.warning("The 2021–2025 walk-forward period was inspected during earlier project iterations. Treat it as a chronological backtest, not as a fully untouched final test.")

def historical_explorer(d):
    st.subheader("Explore historical situations")
    st.write("Choose conditions and see what happened to the CAC 40 in those sessions. This is a historical comparison, not a forecast or proof of cause and effect.")
    with st.form("historical_filters"):
        a,b,c=st.columns(3)
        season=a.selectbox("Season",["All seasons","Spring","Summer","Autumn","Winter"])
        regime=b.selectbox("Recent market volatility",["Any","Lower third","Middle third","Upper third"])
        rain=c.selectbox("Paris rain on the previous day",["Any","Dry day","Rain"])
        a,b,c=st.columns(3)
        school=a.selectbox("Zone C school holidays",["Any","During a holiday","Outside holidays"])
        holiday=b.selectbox("Public holiday week",["Any","Holiday week","Regular week"])
        phases=["All phases"]+sorted(d.moon_phase_8.dropna().astype(str).unique().tolist())
        moon=c.selectbox("Moon phase",phases)
        submitted=st.form_submit_button("Explore these conditions",type="primary",width="stretch")
    if submitted:
        st.session_state["history_filters"]={"season":season,"vol":regime,"rain":rain,"school":school,"holiday":holiday,"moon":moon}
    filters=st.session_state.get("history_filters")
    if not filters:
        st.info("Choose conditions above, then select “Explore these conditions.”")
        return
    sample=d.copy()
    season_map={"Spring":"printemps","Summer":"ete","Autumn":"automne","Winter":"hiver"}
    if filters["season"]!="All seasons":
        sample=sample.loc[sample.season.eq(season_map[filters["season"]])]
    vol=pd.to_numeric(d.volatility_20sessions_pct,errors="coerce").dropna()
    q1,q2=vol.quantile([1/3,2/3]).tolist()
    v=pd.to_numeric(sample.volatility_20sessions_pct,errors="coerce")
    if filters["vol"]=="Lower third": sample=sample.loc[v.le(q1)]
    elif filters["vol"]=="Middle third": sample=sample.loc[v.gt(q1)&v.le(q2)]
    elif filters["vol"]=="Upper third": sample=sample.loc[v.gt(q2)]
    rainval=pd.to_numeric(sample.rain_mm,errors="coerce").fillna(0)
    if filters["rain"]=="Dry day": sample=sample.loc[rainval.le(.1)]
    elif filters["rain"]=="Rain": sample=sample.loc[rainval.gt(.1)]
    schoolval=pd.to_numeric(sample.school_vacation_day,errors="coerce")
    if filters["school"]=="During a holiday": sample=sample.loc[schoolval.eq(1)]
    elif filters["school"]=="Outside holidays": sample=sample.loc[schoolval.eq(0)]
    holidayval=pd.to_numeric(sample.holiday_week,errors="coerce")
    if filters["holiday"]=="Holiday week": sample=sample.loc[holidayval.eq(1)]
    elif filters["holiday"]=="Regular week": sample=sample.loc[holidayval.eq(0)]
    if filters["moon"]!="All phases": sample=sample.loc[sample.moon_phase_8.astype(str).eq(filters["moon"])]
    sample=sample.dropna(subset=[TARGET])
    full=d.dropna(subset=[TARGET])
    n=len(sample)
    if n==0:
        st.warning("No sessions match these conditions. Remove one or more filters.")
        return
    large=sample[TARGET].abs().ge(1).mean()*100
    full_large=full[TARGET].abs().ge(1).mean()*100
    a,b,c,e=st.columns(4)
    a.metric("Matching sessions",f"{n:,}".replace(",", " "))
    b.metric("Mean return",f"{sample[TARGET].mean():+.3f}%")
    c.metric("Median return",f"{sample[TARGET].median():+.3f}%")
    e.metric("Moves of at least 1%",f"{large:.1f}%",delta=f"{large-full_large:+.1f} pp vs all")
    if n<30: st.warning("Fewer than 30 sessions match. A few observations can change these summaries substantially.")
    st.caption(f"All-session reference: mean {full[TARGET].mean():+.3f}%, median {full[TARGET].median():+.3f}%, large-move share {full_large:.1f}%.")
    chart=pd.concat([pd.DataFrame({"Group":"All sessions","Return (%)":full[TARGET].clip(-5,5)}),pd.DataFrame({"Group":"Selected sessions","Return (%)":sample[TARGET].clip(-5,5)})],ignore_index=True)
    fig=px.violin(chart,x="Group",y="Return (%)",color="Group",box=True,points=False,color_discrete_map={"All sessions":"#8298a7","Selected sessions":"#e0ad4a"},template="plotly_dark")
    fig.add_hline(y=0,line_color="#142d3c",line_dash="dash")
    fig.update_layout(height=380,margin=dict(l=8,r=8,t=14,b=8),showlegend=False,yaxis_title="CAC 40 session return (%)",xaxis_title="",plot_bgcolor="#101920",paper_bgcolor="#101920",font=dict(color="#c5d0d4"))
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})
    st.caption("For readability, this chart clips returns outside ±5%; the metrics use full returns.")
    recent=sample[["cac_session_date","return_pct","rain_mm","volatility_20sessions_pct","season","school_vacation_day","moon_phase_8"]].sort_values("cac_session_date",ascending=False).head(20).rename(columns={
        "cac_session_date":"Session date","return_pct":"Observed return (%)","rain_mm":"Previous-day rain (mm)",
        "volatility_20sessions_pct":"20-session volatility (%)","season":"Season","school_vacation_day":"Zone C holiday (0/1)","moon_phase_8":"Moon phase"})
    with st.expander("View recent matching sessions"):
        st.dataframe(recent.style.format({"Observed return (%)":"{:+.3f}","Previous-day rain (mm)":"{:.1f}","20-session volatility (%)":"{:.3f}"},na_rep="—"),hide_index=True,width="stretch")

def model_sandbox(d, results, predictions):
    st.subheader("Model sandbox: change one input")
    st.write("Replay a historical test-period session, then change one input to see how a trained model responds. This shows model sensitivity, not a live forecast or a causal effect.")
    if results.empty or predictions.empty:
        st.error("Model settings or backtest predictions are missing. Rebuild the model comparison first.")
        return
    a,b,c=st.columns(3)
    feature_name=a.selectbox("Feature set",FEATURE_ORDER,format_func=feature_display,key="lab_set")
    choices=results.loc[results.jeu_variables.eq(feature_name)&results.modele.isin(MODELS)]
    model_name=b.selectbox("Model",choices.modele.tolist(),index=choices.modele.tolist().index("Forêt aléatoire"),format_func=model_display,key="lab_model")
    features=FEATURE_SETS[feature_name]
    candidates=d.loc[d.cac_session_date.dt.year.between(2021,2025)].dropna(subset=features+[TARGET])
    if candidates.empty: st.error("No complete sessions for this feature set in the test period."); return
    dates=candidates.cac_session_date.dt.strftime("%Y-%m-%d").tolist()
    date_text=c.selectbox("Historical session",dates,index=len(dates)-1,key="lab_date")
    selected_date=pd.Timestamp(date_text)
    base=candidates.loc[candidates.cac_session_date.eq(selected_date)].iloc[0].copy()
    setting=choices.loc[choices.modele.eq(model_name)].iloc[0]
    params=json.loads(str(setting.reglage))
    editable=[n for n in features if n in EDIT_LABELS]
    default=next((n for n in ["volatility_20sessions_pct","return_lag1_pct","rain_mm","temperature_mean_c","moon_phase_8"] if n in editable),editable[0])
    variable=st.selectbox("Input to change",editable,index=editable.index(default),format_func=lambda x:EDIT_LABELS.get(x,x),key=f"lab_var_{feature_name}")
    actual_value=base[variable]
    if variable in CATEGORICAL:
        opts=sorted(d[variable].dropna().astype(str).unique().tolist())
        current=str(actual_value)
        if current not in opts: opts.insert(0,current)
        new_value=st.selectbox("What-if value",opts,index=opts.index(current),key=f"lab_val_{feature_name}_{variable}_{date_text}")
    elif variable in {"holiday_week","session_before_holiday","session_after_holiday","school_vacation_day","school_vacation_week","full_moon_window","new_moon_window","school_x_rain","school_x_sun","school_x_full_moon","school_x_public_holiday_week","rain_x_full_moon"}:
        current=int(float(actual_value)) if pd.notna(actual_value) else 0
        new_value=st.selectbox("What-if value",[0,1],index=current,format_func=lambda x:"No (0)" if x==0 else "Yes (1)",key=f"lab_val_{feature_name}_{variable}_{date_text}")
    else:
        prior=d.loc[d.cac_session_date.dt.year.lt(selected_date.year),variable].dropna().astype(float)
        if prior.empty: prior=d[variable].dropna().astype(float)
        lo,hi=prior.quantile([.05,.95]).tolist()
        current=float(actual_value)
        lo,hi=min(float(lo),current),max(float(hi),current)
        if hi-lo<1e-8:
            new_value=st.number_input("What-if value",value=current,format="%.4f",key=f"lab_val_{feature_name}_{variable}_{date_text}")
        else:
            new_value=st.slider("What-if value",min_value=float(lo),max_value=float(hi),value=float(np.clip(current,lo,hi)),step=float(max((hi-lo)/200,.0001)),key=f"lab_val_{feature_name}_{variable}_{date_text}")
    changed=base.copy()
    changed[variable]=new_value
    a,b,c=st.columns(3)
    a.metric("Historical input",str(actual_value)[:18])
    b.metric("What-if input",str(new_value)[:18])
    c.metric("Validation RMSE",f"{float(setting.validation_rmse_pct):.3f}%")
    if st.button("Calculate the model response",type="primary",width="stretch"):
        try:
            model=fit_for_year(feature_name,model_name,json.dumps(params,sort_keys=True),int(selected_date.year))
            original=float(model.predict(pd.DataFrame([{n:base[n] for n in features}]))[0])
            hypothetical=float(model.predict(pd.DataFrame([{n:changed[n] for n in features}]))[0])
            actual=float(base[TARGET])
            delta=hypothetical-original
            a,b,c=st.columns(3)
            a.metric("Output with historical inputs",f"{original:+.3f}%")
            b.metric("Output after the change",f"{hypothetical:+.3f}%",delta=f"{delta:+.3f} pp")
            c.metric("Observed return that session",f"{actual:+.3f}%")
            saved=predictions.loc[predictions.date.eq(selected_date)&predictions.modele.eq(model_name)&predictions.jeu_variables.eq(feature_name)]
            if not saved.empty:
                st.caption(f"Saved walk-forward prediction for the session: {float(saved.iloc[0].rendement_predit_pct):+.3f}%.")
            if abs(delta)<1e-9:
                st.info("The output did not move for this input. The LASSO can be constant because its coefficients are zero; other models may also ignore a particular change.")
            else:
                st.success("The model changed its estimate. This is sensitivity inside the fitted model, not evidence that the factor causes the market move.")
            st.warning(f"This is a replay of {selected_date:%Y}, not a live forecast. The 2021–2025 backtest was inspected during development and is not an untouched final test.")
        except Exception as exc:
            st.error(f"The model could not calculate this scenario: {exc}")

def main():
    if not DATA_FILE.exists() or not RESULTS_FILE.exists():
        st.error("Project data is missing. Keep the dataset and model results next to app.py.")
        st.stop()
    try:
        d=load_data()
        results=load_results()
        predictions=load_predictions() if PREDICTIONS_FILE.exists() else pd.DataFrame()
    except Exception as exc:
        st.error(f"Could not load the project data: {exc}")
        st.stop()
    header()
    page=st.radio(
        "Navigate",
        ["Project overview","Model comparison","Historical explorer","Model sandbox"],
        format_func=lambda value: {
            "Project overview":"01  Overview",
            "Model comparison":"02  Models",
            "Historical explorer":"03  History",
            "Model sandbox":"04  What-if lab",
        }[value],
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation",
    )
    if page=="Project overview": overview(d,results)
    elif page=="Model comparison": comparison(results)
    elif page=="Historical explorer": historical_explorer(d)
    else: model_sandbox(d,results,predictions)
    st.divider()
    st.markdown('<div class="footer-note">THE MOODY TRADER · CAC 40 STUDY, 2007–2025 · HISTORICAL ASSOCIATIONS DO NOT ESTABLISH CAUSATION</div>',unsafe_allow_html=True)
if __name__=="__main__":
    main()
