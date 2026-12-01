import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
from datetime import timedelta

# =========================================================
# WEATHERMIND | Modern Streamlit Website
# Keeps the existing HMM, analytics, comparison and dataset
# features while replacing the old sidebar-first interface.
# =========================================================

st.set_page_config(
    page_title="WeatherMind | Weather Intelligence",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

# GitHub repository currently stores the CSV files in the
# project root. These alternatives also support a data/ folder.
DATA_CANDIDATES = [
    BASE_DIR / "weather_cleaned.csv",
    BASE_DIR / "data" / "weather_cleaned.csv",
    BASE_DIR / "weather_daily.csv",
    BASE_DIR / "data" / "weather_daily.csv",
]
MODEL_PATH = BASE_DIR / "weather_hmm_models.pkl"

FEATURES = [
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

WEATHER_COLORS = {
    "Dry": "#F6C453",
    "Low Rain": "#69C9D0",
    "Rainy": "#8B9CF6",
}

THEMES = {
    "Default": {
        "image": "https://images.unsplash.com/photo-1470770841072-f978cf4d019e",
        "overlay": "rgba(5, 22, 35, .72)",
        "label": "Nature-inspired"
    },
    "Dry": {
        "image": "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee",
        "overlay": "rgba(35, 42, 20, .67)",
        "label": "Sunny landscape"
    },
    "Low Rain": {
        "image": "https://images.unsplash.com/photo-1470770841072-f978cf4d019e",
        "overlay": "rgba(17, 34, 48, .72)",
        "label": "Cloudy mountains"
    },
    "Rainy": {
        "image": "https://images.unsplash.com/photo-1448375240586-882707db888b",
        "overlay": "rgba(4, 22, 30, .76)",
        "label": "Rainforest"
    },
}

if "active_city" not in st.session_state:
    st.session_state.active_city = ""
if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"
if "weather_theme" not in st.session_state:
    st.session_state.weather_theme = "Default"
if "forecast_df" not in st.session_state:
    st.session_state.forecast_df = None
if "forecast_city" not in st.session_state:
    st.session_state.forecast_city = ""


# ------------------------- DESIGN -------------------------

def apply_design():
    theme = THEMES.get(st.session_state.weather_theme, THEMES["Default"])
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {{
            --wm-mint: #8CE2D0;
            --wm-white: #F5FAFC;
            --wm-muted: #B8CBD2;
            --wm-glass: rgba(8, 28, 42, .68);
        }}

        .stApp {{
            background:
                linear-gradient({theme['overlay']}, {theme['overlay']}),
                url("{theme['image']}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            font-family: 'DM Sans', sans-serif;
            color: var(--wm-white);
        }}

        [data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
        [data-testid="stToolbar"] {{ right: 1rem; }}
        [data-testid="stMainBlockContainer"] {{
            padding-top: 1.4rem;
            max-width: 1450px;
        }}

        h1, h2, h3, h4, p, label, span {{
            font-family: 'DM Sans', sans-serif;
        }}
        h1, h2, h3 {{ color: #F5FAFC !important; }}
        p, label {{ color: #D8E6EA; }}

        .wm-brand {{
            font-family: 'Manrope', sans-serif;
            font-size: 29px;
            font-weight: 800;
            letter-spacing: -.8px;
            color: #F6FCFF;
        }}
        .wm-brand span {{ color: var(--wm-mint); }}
        .wm-tagline {{
            color: #C0D5DC;
            font-size: 13px;
            letter-spacing: 1.8px;
            text-transform: uppercase;
        }}
        .wm-hero {{
            padding: clamp(28px, 5vw, 64px);
            border-radius: 28px;
            background:
                linear-gradient(110deg, rgba(4,22,38,.84), rgba(8,66,78,.56)),
                url("https://images.unsplash.com/photo-1534088568595-a066f410bcda");
            background-size: cover;
            background-position: center 48%;
            border: 1px solid rgba(255,255,255,.24);
            box-shadow: 0 22px 70px rgba(0,0,0,.20);
            backdrop-filter: blur(15px);
            animation: riseIn .75s ease both;
            margin: 16px 0 24px 0;
        }}
        .wm-eyebrow {{
            color: #8CE2D0;
            letter-spacing: 3px;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
        }}
        .wm-hero-title {{
            color: #FFFFFF;
            font-family: 'Manrope', sans-serif;
            font-size: clamp(34px, 5vw, 58px);
            font-weight: 800;
            line-height: 1.08;
            margin: 14px 0;
        }}
        .wm-hero-copy {{
            color: #D4E5E9;
            max-width: 720px;
            font-size: 17px;
            line-height: 1.75;
        }}
        .wm-glass {{
            padding: 22px;
            border-radius: 20px;
            background: rgba(7, 28, 43, .70);
            border: 1px solid rgba(255,255,255,.18);
            box-shadow: 0 12px 35px rgba(0,0,0,.16);
            backdrop-filter: blur(14px);
        }}
        .wm-small {{
            color: #B9D0D7;
            font-size: 13px;
        }}
        .wm-big {{
            color: #FFFFFF;
            font-family: 'Manrope', sans-serif;
            font-size: 30px;
            font-weight: 800;
        }}
        .wm-result {{
            padding: 28px;
            border-radius: 22px;
            background: linear-gradient(120deg, rgba(9,45,57,.88), rgba(25,77,78,.70));
            border: 1px solid rgba(255,255,255,.22);
            animation: riseIn .65s ease both;
        }}
        .wm-footer {{
            text-align: center;
            color: #C2D7DE;
            padding: 28px 10px 12px 10px;
            font-size: 13px;
        }}
        div.stButton > button, div.stDownloadButton > button {{
            border: 1px solid rgba(140,226,208,.45);
            border-radius: 13px;
            min-height: 45px;
            color: #F7FFFF;
            background: linear-gradient(100deg, #087E78, #176B88);
            font-weight: 700;
            transition: all .25s ease;
        }}
        div.stButton > button:hover, div.stDownloadButton > button:hover {{
            transform: translateY(-2px);
            border-color: #A6F2E2;
            box-shadow: 0 8px 25px rgba(25,190,170,.20);
            color: white;
        }}
        div[data-testid="stTextInput"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stDateInput"] input {{
            background: rgba(5,25,39,.82);
            color: white;
            border-radius: 12px;
        }}
        div[data-testid="stMetric"] {{
            background: rgba(8,30,45,.72);
            border: 1px solid rgba(255,255,255,.17);
            border-radius: 18px;
            padding: 17px;
            backdrop-filter: blur(12px);
        }}
        div[data-testid="stMetricLabel"] {{ color: #C4D9DF; }}
        div[data-testid="stMetricValue"] {{ color: #FFFFFF; }}
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
            background: rgba(7,25,38,.78);
            border-radius: 14px;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(5, 25, 39, .56);
            border: 1px solid rgba(255,255,255,.18);
            border-radius: 18px;
            padding: 12px;
            box-shadow: 0 12px 32px rgba(0,0,0,.15);
            backdrop-filter: blur(12px);
        }}
        div[data-testid="stPlotlyChart"] {{
            background: rgba(5, 22, 35, .42);
            border: 1px solid rgba(255,255,255,.12);
            border-radius: 14px;
            padding: 8px;
            overflow: hidden;
        }}
        .stRadio > div {{ gap: 8px; }}
        .stRadio label {{
            background: rgba(5,25,39,.55);
            border: 1px solid rgba(255,255,255,.15);
            padding: 8px 14px;
            border-radius: 12px;
            transition: all .2s ease;
        }}
        .stRadio label:hover {{
            background: rgba(18,105,103,.65);
            border-color: #8CE2D0;
        }}
        @keyframes riseIn {{
            from {{ opacity: 0; transform: translateY(16px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @media (max-width: 700px) {{
            [data-testid="stMainBlockContainer"] {{
                padding-left: 1rem; padding-right: 1rem;
            }}
            .wm-hero {{ border-radius: 20px; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_design()


# ---------------------- DATA AND MODELS ----------------------

@st.cache_data(show_spinner="Loading weather dataset...")
def load_data():
    data_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if data_path is None:
        expected = "\n".join(str(p.relative_to(BASE_DIR)) for p in DATA_CANDIDATES)
        raise FileNotFoundError(
            "Weather CSV was not found. Upload weather_cleaned.csv to the same "
            "GitHub folder as app.py, or place it inside data/.\n\nChecked:\n" + expected
        )

    data = pd.read_csv(data_path)
    required = ["date", "city"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["city"] = data["city"].astype(str).str.strip()
    data = data.dropna(subset=["date", "city"])

    for col in FEATURES:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    return data.sort_values(["city", "date"]), data_path.name


@st.cache_resource(show_spinner="Loading trained HMM models...")
def load_models():
    """Load the trained city-wise HMM bundles saved with joblib."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "weather_hmm_models.pkl was not found. Upload it to the same GitHub folder as app.py."
        )

    # This project model file was saved with joblib. Do not fall back to pickle.load().
    loaded = joblib.load(MODEL_PATH)

    if isinstance(loaded, dict) and "models" in loaded:
        loaded = loaded["models"]
    if not isinstance(loaded, dict):
        raise ValueError("Unexpected HMM file format: expected a dictionary of city models.")

    # Validate the saved structure before the app uses it.
    invalid_cities = []
    for city_name, bundle in loaded.items():
        if not isinstance(bundle, dict):
            invalid_cities.append(str(city_name))
            continue
        if not all(key in bundle for key in ("model", "scaler", "features")):
            invalid_cities.append(str(city_name))

    if invalid_cities:
        preview = ", ".join(invalid_cities[:8])
        raise ValueError(
            "Invalid model bundle for: " + preview
            + ". Each city must contain model, scaler and features."
        )

    return loaded


try:
    df, loaded_data_filename = load_data()
    models = load_models()
except Exception as exc:
    st.error(str(exc))
    st.info(
        "GitHub repository-la app.py, weather_cleaned.csv and "
        "weather_hmm_models.pkl same folder-la irukkanum. "
        "CSV data/ folder-la irundhaalum app support pannum."
    )
    st.stop()

cities = sorted(df["city"].dropna().unique().tolist())
if not cities:
    st.error("The dataset does not contain any city names.")
    st.stop()


# ------------------------- HMM HELPERS -------------------------

def get_city_data(city):
    return df[df["city"] == city].copy().sort_values("date")


def get_model_bundle(city):
    if city not in models:
        raise ValueError(f"No trained HMM model found for {city}.")
    bundle = models[city]
    if not isinstance(bundle, dict) or "model" not in bundle or "scaler" not in bundle:
        raise ValueError(f"Invalid HMM bundle for {city}; expected model and scaler.")
    return bundle


def get_weather_state_labels(model, scaler, features):
    means = scaler.inverse_transform(model.means_)
    if "precipitation_sum" not in features:
        raise ValueError("precipitation_sum is missing from the model features.")
    rain_means = means[:, features.index("precipitation_sum")]
    ordered = np.argsort(rain_means)
    labels = {}
    n_states = len(ordered)
    for rank, state in enumerate(ordered):
        ratio = rank / max(n_states - 1, 1)
        if n_states == 1 or ratio < 0.34:
            category = "Dry"
        elif ratio < 0.67:
            category = "Low Rain"
        else:
            category = "Rainy"
        labels[int(state)] = category
    return labels


def get_date_range_prediction(city, start_date, end_date):
    bundle = get_model_bundle(city)
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle.get("features", FEATURES)
    city_data = get_city_data(city)

    missing = [f for f in features if f not in city_data.columns]
    if missing:
        raise ValueError(f"Dataset is missing model features: {missing}")

    city_data = city_data.dropna(subset=features)
    if city_data.empty:
        raise ValueError("No complete historical observations are available for this city.")

    last_date = city_data["date"].max().date()
    if start_date <= last_date:
        raise ValueError(f"Choose a date after the latest dataset date: {last_date}.")
    if end_date < start_date:
        raise ValueError("To Date must be on or after From Date.")
    if (end_date - last_date).days > 90:
        raise ValueError("Please choose a valid future date range.")

    X_scaled = scaler.transform(city_data[features].values)
    state_probability = model.predict_proba(X_scaled)[-1]
    transition_matrix = model.transmat_
    state_labels = get_weather_state_labels(model, scaler, features)

    results = []
    for forecast_date in pd.date_range(last_date + timedelta(days=1), end_date, freq="D"):
        state_probability = state_probability @ transition_matrix
        category_probabilities = {"Dry": 0.0, "Low Rain": 0.0, "Rainy": 0.0}
        for state, probability in enumerate(state_probability):
            category_probabilities[state_labels[int(state)]] += float(probability)

        if forecast_date.date() < start_date:
            continue

        predicted = max(category_probabilities, key=category_probabilities.get)
        results.append({
            "Date": forecast_date,
            "Predicted Weather": predicted,
            "Dry (%)": category_probabilities["Dry"] * 100,
            "Low Rain (%)": category_probabilities["Low Rain"] * 100,
            "Rainy (%)": category_probabilities["Rainy"] * 100,
        })
    return pd.DataFrame(results)


def set_page(page):
    st.session_state.current_page = page


def page_header(eyebrow, title, copy):
    st.markdown(
        f"""
        <div class="wm-hero">
            <div class="wm-eyebrow">{eyebrow}</div>
            <div class="wm-hero-title">{title}</div>
            <div class="wm-hero-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="wm-glass">
            <div class="wm-small">{label}</div>
            <div class="wm-big">{value}</div>
            <div class="wm-small">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------- TOP NAVIGATION -------------------------

top_left, top_right = st.columns([2.2, 1])
with top_left:
    st.markdown(
        '<div class="wm-brand">🌦️ Weather<span>Mind</span></div>'
        '<div class="wm-tagline">Weather intelligence • powered by HMM</div>',
        unsafe_allow_html=True,
    )
with top_right:
    st.markdown(
        f'<div style="text-align:right;padding-top:8px;color:#C8DDE2;">'
        f'{len(cities)} cities&nbsp;&nbsp; · &nbsp;&nbsp;{len(df):,} observations</div>',
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

pages = [
    "Home",
    "Weather Search",
    "Predictions",
    "Analytics",
    "City Comparison",
    "Model Insights",
    "Dataset",
    "About Project",
]
current_index = pages.index(st.session_state.current_page) if st.session_state.current_page in pages else 0
selected_page = st.radio(
    "Main navigation",
    pages,
    index=current_index,
    horizontal=True,
    label_visibility="collapsed",
    key=f"top_navigation_{st.session_state.current_page}",
)
st.session_state.current_page = selected_page
st.markdown("<div style='height:8px;border-bottom:1px solid rgba(255,255,255,.16);margin-bottom:22px'></div>", unsafe_allow_html=True)


# ------------------------- HOME -------------------------

if selected_page == "Home":
    page_header(
        "A smarter view of the sky",
        "Understand the weather.<br>Explore what comes next.",
        "Search for a city to explore historical weather patterns and HMM-based "
        "weather-state probability estimates. Your results appear only after you search.",
    )

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### 📍 Select location and prediction date")
            st.write(
                "Choose a city and a future date. WeatherMind will display the "
                "weather-state probability estimate only after you submit both."
            )

            selected_city = st.selectbox(
                "Location",
                options=cities,
                index=None,
                placeholder="Choose a location...",
                key="home_prediction_city",
            )

            if selected_city:
                selected_city_data = get_city_data(selected_city)
                selected_city_data = selected_city_data.dropna(subset=FEATURES)
                latest_city_date = selected_city_data["date"].max().date()
                first_forecast_date = latest_city_date + timedelta(days=1)
                selected_prediction_date = st.date_input(
                    "Select prediction date",
                    value=first_forecast_date,
                    min_value=first_forecast_date,
                    max_value=latest_city_date + timedelta(days=90),
                    format="DD/MM/YYYY",
                    key="home_prediction_date",
                    help="Choose a date after the latest historical observation for this city.",
                )
            else:
                selected_prediction_date = None
                st.date_input(
                    "Select prediction date",
                    value=pd.Timestamp.today().date(),
                    disabled=True,
                    key="home_prediction_date_disabled",
                    help="Select a location first to enable the date picker.",
                )

            submitted = st.button(
                "Generate weather outlook  →",
                use_container_width=True,
                type="primary",
                disabled=not bool(selected_city),
            )

            if submitted and selected_city and selected_prediction_date:
                try:
                    with st.spinner("Analysing historical weather patterns..."):
                        forecast = get_date_range_prediction(
                            selected_city,
                            selected_prediction_date,
                            selected_prediction_date,
                        )
                    st.session_state.active_city = selected_city
                    st.session_state.forecast_df = forecast
                    st.session_state.forecast_city = selected_city
                    st.session_state.weather_theme = forecast["Predicted Weather"].mode().iloc[0]
                    st.session_state.current_page = "Predictions"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Weather outlook could not be generated: {exc}")

    with right:
        st.markdown(
            """
            <div class="wm-glass" style="height:100%;min-height:230px;">
                <div style="font-size:42px;">🌿</div>
                <div style="font-size:21px;font-weight:800;color:white;margin:12px 0;">Weather, made meaningful.</div>
                <div style="color:#C6DCE1;line-height:1.7;">
                    Explore weather observations, compare locations and understand
                    hidden weather-state transitions through data science.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Explore WeatherMind")
    feature_cols = st.columns(3)
    feature_items = [
        ("🔮", "HMM Predictions", "Choose your own prediction date range.", "Predictions"),
        ("📊", "Weather Analytics", "Explore historical trends and relationships.", "Analytics"),
        ("🌍", "City Comparison", "Compare weather patterns across locations.", "City Comparison"),
    ]
    for col, (icon, title, desc, page) in zip(feature_cols, feature_items):
        with col:
            st.markdown(
                f'<div class="wm-glass" style="min-height:150px;">'
                f'<div style="font-size:28px">{icon}</div>'
                f'<div style="font-size:18px;font-weight:700;color:white;margin:8px 0">{title}</div>'
                f'<div class="wm-small">{desc}</div></div>',
                unsafe_allow_html=True,
            )
            st.button(f"Open {title}", key=f"home_{page}", use_container_width=True,
                      on_click=set_page, args=(page,))


# ------------------------- WEATHER SEARCH / CITY OVERVIEW -------------------------

elif selected_page == "Weather Search":
    page_header(
        "Location report",
        "Your city, in focus.",
        "Select a city from the dataset to view its latest historical observations and weather trends.",
    )
    city_options = cities
    default_city = st.session_state.active_city if st.session_state.active_city in city_options else city_options[0]
    chosen_city = st.selectbox(
        "Choose a city",
        city_options,
        index=city_options.index(default_city),
        key="report_city",
    )
    st.session_state.active_city = chosen_city
    city_data = get_city_data(chosen_city)

    if city_data.empty:
        st.warning("No historical records are available for this city.")
    else:
        latest = city_data.iloc[-1]
        st.markdown(f"## 📍 {chosen_city}")
        st.caption(f"Latest historical observation · {latest['date'].strftime('%d %B %Y')}")
        c1, c2, c3, c4 = st.columns(4)
        values = [
            ("Temperature", latest.get("temperature_2m_mean"), "°C"),
            ("Rainfall", latest.get("precipitation_sum"), "mm"),
            ("Humidity", latest.get("relative_humidity_2m_mean"), "%"),
            ("Wind speed", latest.get("wind_speed_10m_max"), "km/h"),
        ]
        for col, (label, value, unit) in zip([c1, c2, c3, c4], values):
            with col:
                shown = f"{value:.1f} {unit}" if pd.notna(value) else "N/A"
                st.metric(label, shown)

        st.markdown("### Historical weather trends")
        chart1, chart2 = st.columns(2, gap="large")
        with chart1:
            with st.container(border=True):
                if "temperature_2m_mean" in city_data:
                    fig = px.line(
                        city_data, x="date", y="temperature_2m_mean",
                        title="Temperature history", template="plotly_dark"
                    )
                    fig.update_traces(line_color="#F6C453", line_width=2.8)
                    fig.update_layout(
                        height=360, margin=dict(l=18, r=18, t=55, b=18),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#EAF4F6"),
                        title_font=dict(size=17),
                        xaxis_title="Date", yaxis_title="Temperature (°C)",
                    )
                    st.plotly_chart(fig, use_container_width=True)
        with chart2:
            with st.container(border=True):
                if "precipitation_sum" in city_data:
                    fig = px.area(
                        city_data, x="date", y="precipitation_sum",
                        title="Rainfall history", template="plotly_dark"
                    )
                    fig.update_traces(
                        line_color="#69C9D0",
                        fillcolor="rgba(105,201,208,.22)",
                        line_width=2.5,
                    )
                    fig.update_layout(
                        height=360, margin=dict(l=18, r=18, t=55, b=18),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#EAF4F6"),
                        title_font=dict(size=17),
                        xaxis_title="Date", yaxis_title="Rainfall (mm)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        st.info("For date-wise HMM probability estimates, open the Predictions page.")


# ------------------------- PREDICTIONS -------------------------

elif selected_page == "Predictions":
    page_header(
        "HMM forecast lab",
        "Explore future weather patterns.",
        "Choose a city and a future date range. WeatherMind estimates the probability "
        "of Dry, Low Rain and Rainy hidden-state categories using your trained HMM.",
    )

    pred_city = st.selectbox(
        "Select city for prediction",
        cities,
        index=cities.index(st.session_state.active_city)
        if st.session_state.active_city in cities else 0,
        key="prediction_city",
    )
    st.session_state.active_city = pred_city
    pred_data = get_city_data(pred_city)
    latest_date = pred_data["date"].max().date()
    first_date = latest_date + timedelta(days=1)

    st.markdown(
        f'<div class="wm-glass"><div class="wm-small">Historical dataset available until</div>'
        f'<div class="wm-big">{latest_date.strftime("%d %B %Y")}</div>'
        f'<div class="wm-small"></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("### 🔮 Future Weather Outlook")
    st.caption(
        "Select a forecast horizon to view daily HMM-based weather-state probabilities. "
        "The forecast begins after the latest date available in the historical dataset."
    )
    forecast_mode = st.selectbox(
        "Select forecast horizon",
        ["1-day outlook", "7-day outlook", "30-day outlook", "Custom forecast period"],
        key="forecast_period_choice",
    )

    if forecast_mode == "1-day outlook":
        start_date, end_date = first_date, first_date
    elif forecast_mode == "7-day outlook":
        start_date, end_date = first_date, first_date + timedelta(days=6)
    elif forecast_mode == "30-day outlook":
        start_date, end_date = first_date, first_date + timedelta(days=29)
    else:
        date_values = st.date_input(
            "Forecast start and end dates",
            value=(first_date, first_date + timedelta(days=6)),
            min_value=first_date,
            max_value=latest_date + timedelta(days=90),
            format="DD/MM/YYYY",
            key="custom_forecast_dates",
        )
        if isinstance(date_values, (tuple, list)) and len(date_values) == 2:
            start_date, end_date = date_values
        else:
            start_date, end_date = None, None

    if start_date is not None and end_date is not None:
        st.info(f"Forecast period: {start_date:%d %b %Y} — {end_date:%d %b %Y}")
        if st.button("Generate forecast", use_container_width=True):
            try:
                with st.spinner("Calculating HMM state probabilities..."):
                    forecast = get_date_range_prediction(pred_city, start_date, end_date)
                st.session_state.forecast_df = forecast
                st.session_state.forecast_city = pred_city
                dominant = forecast["Predicted Weather"].mode().iloc[0]
                st.session_state.weather_theme = dominant
                st.rerun()
            except Exception as exc:
                st.error(f"Prediction could not be generated: {exc}")
    else:
        st.info("Please select both a forecast start date and an end date.")

    forecast_df = st.session_state.forecast_df
    if forecast_df is not None and st.session_state.forecast_city == pred_city:
        if not forecast_df.empty:
            dominant = forecast_df["Predicted Weather"].mode().iloc[0]
            st.markdown("---")
            st.markdown("## 🌤️ Forecast results")
            a, b, c = st.columns(3)
            a.metric("Forecast days", len(forecast_df))
            b.metric("Dominant weather pattern", dominant)
            c.metric("Selected city", pred_city)

            st.markdown(
                f'<div class="wm-result"><div style="font-size:38px">'
                f'{"☀️" if dominant == "Dry" else "☁️" if dominant == "Low Rain" else "🌧️"}'
                f'</div><div style="font-size:25px;font-weight:800;color:white">'
                f'{dominant} pattern</div><div style="color:#D4E5E9">'
                f'Nature theme: {THEMES[dominant]["label"]}</div></div>',
                unsafe_allow_html=True,
            )

            display = forecast_df.copy()
            display["Date"] = pd.to_datetime(display["Date"]).dt.strftime("%d %b %Y")
            st.markdown("### Daily weather-state probability breakdown")
            st.dataframe(
                display.style.format({
                    "Dry (%)": "{:.2f}%",
                    "Low Rain (%)": "{:.2f}%",
                    "Rainy (%)": "{:.2f}%",
                }),
                use_container_width=True,
                hide_index=True,
            )

            chart_data = forecast_df.melt(
                id_vars=["Date"],
                value_vars=["Dry (%)", "Low Rain (%)", "Rainy (%)"],
                var_name="Weather state",
                value_name="Probability (%)",
            )
            fig = px.line(
                chart_data,
                x="Date",
                y="Probability (%)",
                color="Weather state",
                markers=True,
                color_discrete_map={
                    "Dry (%)": WEATHER_COLORS["Dry"],
                    "Low Rain (%)": WEATHER_COLORS["Low Rain"],
                    "Rainy (%)": WEATHER_COLORS["Rainy"],
                },
                title="Weather-state probability trend",
                template="plotly_dark",
            )
            fig.update_layout(
                height=430, yaxis_range=[0, 100],
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

            first = forecast_df.iloc[0]
            donut = pd.DataFrame({
                "Weather": ["Dry", "Low Rain", "Rainy"],
                "Probability": [first["Dry (%)"], first["Low Rain (%)"], first["Rainy (%)"]],
            })
            pie = px.pie(
                donut, names="Weather", values="Probability", hole=.58,
                color="Weather", color_discrete_map=WEATHER_COLORS,
                title=f"Probability distribution · {pd.to_datetime(first['Date']):%d %b %Y}",
                template="plotly_dark",
            )
            pie.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(pie, use_container_width=True)

            st.download_button(
                "Download prediction CSV",
                forecast_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{pred_city}_weather_prediction.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.warning(
                "These are HMM-based weather-state probability estimates from historical patterns. "
                "They are not live meteorological forecasts and do not predict exact future temperature or rainfall."
            )


# ------------------------- ANALYTICS -------------------------

elif selected_page == "Analytics":
    page_header("Historical intelligence", "Weather analytics.", "Explore distributions, relationships and seasonal temperature patterns.")
    city = st.selectbox("Choose city", cities, index=cities.index(st.session_state.active_city) if st.session_state.active_city in cities else 0, key="analytics_city")
    data = get_city_data(city)
    left, right = st.columns(2)
    with left:
        if "temperature_2m_mean" in data:
            fig = px.histogram(data, x="temperature_2m_mean", nbins=25, title="Temperature distribution", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        if "precipitation_sum" in data:
            fig = px.histogram(data, x="precipitation_sum", nbins=25, title="Rainfall distribution", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
    available = [f for f in FEATURES if f in data.columns]
    if len(available) > 1:
        corr = data[available].corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Weather feature correlation", color_continuous_scale="Tealgrn", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    if "temperature_2m_mean" in data:
        monthly = data.assign(Month=data["date"].dt.month).groupby("Month", as_index=False)["temperature_2m_mean"].mean()
        fig = px.bar(monthly, x="Month", y="temperature_2m_mean", title="Monthly average temperature", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)


# ------------------------- CITY COMPARISON -------------------------

elif selected_page == "City Comparison":
    page_header("Compare locations", "One view. Multiple cities.", "Compare average historical weather conditions across selected cities.")
    chosen = st.multiselect("Select cities", cities, default=cities[:min(3, len(cities))])
    if chosen:
        comparison = df[df["city"].isin(chosen)]
        metrics = [f for f in FEATURES if f in comparison.columns]
        averages = comparison.groupby("city")[metrics].mean(numeric_only=True).reset_index()
        st.dataframe(averages, use_container_width=True, hide_index=True)
        for feature, title, unit in [
            ("temperature_2m_mean", "Average temperature by city", "°C"),
            ("precipitation_sum", "Average rainfall by city", "mm"),
            ("relative_humidity_2m_mean", "Average humidity by city", "%"),
            ("wind_speed_10m_max", "Average wind speed by city", "km/h"),
        ]:
            if feature in averages:
                fig = px.bar(averages, x="city", y=feature, color="city", title=f"{title} ({unit})", template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least one city to compare.")


# ------------------------- MODEL INSIGHTS -------------------------

elif selected_page == "Model Insights":
    page_header("Inside the model", "Understand the HMM.", "Inspect the trained hidden states, transition probabilities and model features.")
    city = st.selectbox("Select model city", sorted(models.keys()), index=sorted(models.keys()).index(st.session_state.active_city) if st.session_state.active_city in models else 0, key="model_city")
    try:
        bundle = get_model_bundle(city)
        model = bundle["model"]
        scaler = bundle["scaler"]
        features = bundle.get("features", FEATURES)
        data = get_city_data(city)
        c1, c2, c3 = st.columns(3)
        c1.metric("Hidden states", model.n_components)
        c2.metric("Input features", len(features))
        c3.metric("Training observations", len(data))
        transition = pd.DataFrame(
            model.transmat_,
            index=[f"State {i}" for i in range(model.n_components)],
            columns=[f"State {i}" for i in range(model.n_components)],
        )
        st.markdown("### HMM transition matrix")
        st.dataframe(transition.style.format("{:.3f}"), use_container_width=True)
        fig = px.imshow(transition, text_auto=".2f", color_continuous_scale="Tealgrn", title="Hidden-state transition probabilities", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("### Model input features")
        st.write(features)
        labels = get_weather_state_labels(model, scaler, features)
        state_info = pd.DataFrame({"Hidden state": list(labels.keys()), "Weather category": list(labels.values())})
        st.dataframe(state_info, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Unable to display model insights: {exc}")


# ------------------------- DATASET -------------------------

elif selected_page == "Dataset":
    page_header("Data explorer", "Explore the dataset.", "Inspect records, filter by city and review missing values.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Cities", len(cities))
    c3.metric("Columns", len(df.columns))
    st.caption(f"Loaded file: {loaded_data_filename}")
    filter_city = st.selectbox("Filter records", ["All cities"] + cities)
    filtered = df if filter_city == "All cities" else df[df["city"] == filter_city]
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    missing = df.isna().sum().rename_axis("Column").reset_index(name="Missing values")
    st.markdown("### Missing values")
    st.dataframe(missing, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered dataset",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="weathermind_dataset.csv",
        mime="text/csv",
    )


# ------------------------- ABOUT -------------------------

elif selected_page == "About Project":
    page_header(
        "Project documentation",
        "About WeatherMind.",
        "A data-driven platform designed to explore historical weather behaviour, "
        "compare locations and interpret weather-state patterns using a Hidden Markov Model.",
    )

    st.markdown("## Project overview")
    st.write(
        "WeatherMind is a weather analysis and prediction-support application built "
        "around historical observations collected across multiple cities. It combines "
        "data preprocessing, feature scaling, Hidden Markov Model (HMM) state inference "
        "and interactive visualisation to help users understand how weather patterns "
        "change over time. Users can explore city-level historical measurements, compare "
        "locations, inspect model behaviour and review probability-based weather-state "
        "estimates for selected future dates."
    )

    st.markdown("## Project objectives")
    objectives = [
        "Organise and analyse historical weather observations from multiple cities.",
        "Identify underlying weather patterns through hidden-state modelling.",
        "Estimate the probabilities of Dry, Low Rain and Rainy weather categories.",
        "Present historical trends and model outputs through clear interactive charts.",
        "Make weather data exploration accessible through a simple web interface.",
    ]
    for item in objectives:
        st.markdown(f"- {item}")

    st.markdown("## Main modules")
    modules = [
        ("📁 Data management", "Loads weather records, validates required fields and prepares city-wise datasets for analysis."),
        ("🧠 HMM analysis", "Uses hidden states and transition probabilities to represent recurring weather patterns."),
        ("🔮 Weather-state estimates", "Calculates daily probabilities for Dry, Low Rain and Rainy categories over a selected date range."),
        ("📊 Historical analytics", "Explores temperature, rainfall distributions, seasonal patterns and relationships between weather variables."),
        ("🌍 City comparison", "Compares historical weather measurements across selected cities."),
        ("🔬 Model insights", "Displays model features, hidden-state categories and the learned transition matrix."),
        ("🗂️ Dataset explorer", "Allows users to inspect records, filter by city and review missing values."),
    ]
    for start_idx in range(0, len(modules), 2):
        cols = st.columns(2, gap="large")
        for col, (heading, desc) in zip(cols, modules[start_idx:start_idx + 2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"### {heading}")
                    st.write(desc)

    st.markdown("## Technology stack")
    tech = [
        ("Programming", "Python"),
        ("Web application", "Streamlit"),
        ("Data processing", "Pandas, NumPy"),
        ("Visualisation", "Plotly"),
        ("Machine learning", "Hidden Markov Model (HMM), scikit-learn"),
        ("Model storage", "Joblib"),
    ]
    tech_cols = st.columns(3)
    for col, (label, value) in zip(tech_cols, tech):
        with col:
            with st.container(border=True):
                st.caption(label)
                st.markdown(f"**{value}**")

    st.markdown("## Methodology")
    st.write(
        "Historical weather data is loaded and prepared for each city. Selected numerical "
        "features are scaled using the saved preprocessing object. The trained HMM infers "
        "hidden weather states from the observations, and the transition matrix is used to "
        "estimate the probability distribution of subsequent states. The inferred states "
        "are mapped to the weather categories used throughout the dashboard."
    )

    st.markdown("## Scope and interpretation")
    st.info(
        "WeatherMind's future outputs are HMM-based weather-state probability estimates "
        "derived from historical patterns. They are not live meteorological forecasts and "
        "do not provide guaranteed future temperature, rainfall, humidity or wind-speed values."
    )

    st.markdown("## Project workflow")
    st.markdown(
        "**Historical data**  →  **Preprocessing**  →  **Feature scaling**  →  "
        "**HMM state inference**  →  **Transition probability calculation**  →  "
        "**Weather category mapping**  →  **Interactive visualisation**"
    )

    

# ------------------------- FOOTER -------------------------

st.markdown(
    """
    <div class="wm-footer">
        🌦️ <b>WeatherMind</b><br>
        Understanding Weather Patterns Through Data Science<br>
        <span style="color:#8CE2D0;letter-spacing:1.5px;">DATA SCIENCE · MACHINE LEARNING · HMM</span><br>
        <span style="color:#D7E7EB;">Developed by Dharan Sanjay M</span>
    </div>
    """,
    unsafe_allow_html=True,
)
