
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.metrics import mean_absolute_error

# PAGE CONFIG
st.set_page_config(
    page_title="AirVision | AQI Intelligence",
    page_icon="🌍",
    layout="wide"
)

# PROFESSIONAL CSS
st.markdown("""
<style>
.stApp {
    background: #081321;
    color: #E8F0F8;
}
[data-testid="stSidebar"] {
    background: #101F32;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(120deg,#102B45,#126B78);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #28566B;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 35px;
}
.hero p {
    color: #C3DCE7;
    font-size: 15px;
}
.kpi {
    background: #13263A;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #29435B;
    min-height: 125px;
}
.kpi-label {
    color: #A9C0D4;
    font-size: 14px;
}
.kpi-value {
    color: white;
    font-size: 27px;
    font-weight: 700;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# LOAD COMPRESSED INDIA DATASET
from pathlib import Path

@st.cache_data
def load_data():
    BASE_DIR = Path(__file__).resolve().parent
    FILE_PATH = BASE_DIR / "cleaned_aqi_small.csv.gz"

    if not FILE_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {FILE_PATH}"
        )

    data = pd.read_csv(FILE_PATH, compression="gzip")

    data.columns = data.columns.str.strip()

    rename_map = {
        "city": "City",
        "date": "Date",
        "aqi": "AQI",
        "state": "State"
    }

    data = data.rename(columns=rename_map)

    required = ["City", "Date", "AQI"]
    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["City"] = data["City"].astype(str).str.strip()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")

    if "State" not in data.columns:
        data["State"] = "Unknown"
    else:
        data["State"] = data["State"].fillna("Unknown").astype(str)

    data = data.dropna(subset=["City", "Date", "AQI"])
    data = data[data["AQI"] >= 0]

    return data.sort_values("Date")

    data.columns = data.columns.str.strip()

    # Standardize column names
    rename_map = {
        "city": "City",
        "date": "Date",
        "aqi": "AQI",
        "state": "State"
    }

    data = data.rename(columns=rename_map)

    required = ["City", "Date", "AQI"]

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["City"] = data["City"].astype(str).str.strip()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")

    if "State" not in data.columns:
        data["State"] = "Unknown"
    else:
        data["State"] = (
            data["State"].fillna("Unknown").astype(str).str.strip()
        )

    data = data.dropna(subset=["City", "Date", "AQI"])
    data = data[data["AQI"] >= 0]
    data = data[data["City"] != ""]

    return data.sort_values("Date")


try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.info(
        "Check that cleaned_aqi_small.csv.gz is uploaded "
        "in the main GitHub repository folder."
    )
    st.stop()


# AQI CATEGORY
def aqi_category(value):
    if value <= 50:
        return "Good"
    elif value <= 100:
        return "Satisfactory"
    elif value <= 200:
        return "Moderate"
    elif value <= 300:
        return "Poor"
    elif value <= 400:
        return "Very Poor"
    return "Severe"


# SIDEBAR
st.sidebar.markdown("## 🌍 AIRVISION")
st.sidebar.caption("INDIA AIR QUALITY INTELLIGENCE")

states = sorted(df["State"].unique())

selected_state = st.sidebar.selectbox(
    "Select State",
    ["All India"] + states
)

if selected_state == "All India":
    filtered_df = df.copy()
else:
    filtered_df = df[df["State"] == selected_state].copy()

cities = sorted(filtered_df["City"].unique())

if not cities:
    st.error("No cities available for this selection.")
    st.stop()

default_city = (
    cities.index("Delhi") if "Delhi" in cities else 0
)

selected_city = st.sidebar.selectbox(
    "Select City",
    cities,
    index=default_city
)

st.sidebar.divider()
st.sidebar.markdown("### About AirVision")
st.sidebar.write(
    "Historical Indian city-level air quality analysis "
    "and AQI forecasting platform."
)
st.sidebar.caption(
    "Historical dataset | Not a live AQI monitoring system"
)


# SELECTED CITY DATA
city_df = filtered_df[
    filtered_df["City"] == selected_city
].copy()

if city_df.empty:
    st.error("No AQI records available for this city.")
    st.stop()

avg_aqi = city_df["AQI"].mean()
max_aqi = city_df["AQI"].max()

latest_row = city_df.sort_values("Date").iloc[-1]
latest_aqi = latest_row["AQI"]
latest_date = latest_row["Date"]

category = aqi_category(latest_aqi)


# HEADER
st.markdown("""
<div class="hero">
    <h1>🌍 AirVision Intelligence</h1>
    <p>INDIA AIR QUALITY ANALYSIS & PREDICTION PLATFORM</p>
    <p>Explore historical pollution patterns, compare cities
    and forecast future AQI.</p>
</div>
""", unsafe_allow_html=True)


# INDIA OVERVIEW
st.markdown("## 🇮🇳 India AQI Overview")

a, b, c, d = st.columns(4)

overview_cards = [
    ("TOTAL RECORDS", f"{len(filtered_df):,}"),
    ("CITIES COVERED", f"{filtered_df['City'].nunique():,}"),
    ("STATES COVERED", f"{filtered_df['State'].nunique():,}"),
    ("DATASET LATEST DATE", filtered_df["Date"].max().strftime("%d %b %Y"))
]

for col, (label, value) in zip([a, b, c, d], overview_cards):
    col.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown(f"## 📍 {selected_city} — Air Quality Overview")

c1, c2, c3, c4 = st.columns(4)

cards = [
    ("LATEST AQI", f"{latest_aqi:.1f}"),
    ("AVERAGE AQI", f"{avg_aqi:.1f}"),
    ("MAXIMUM AQI", f"{max_aqi:.1f}"),
    ("AIR QUALITY", category)
]

for col, (label, value) in zip([c1, c2, c3, c4], cards):
    col.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.caption(
    f"Latest available record: {latest_date.strftime('%d %B %Y')}. "
    "This is historical data, not a live reading."
)


# COMMON CHART THEME
chart_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#101F32",
    plot_bgcolor="#101F32",
    font=dict(color="#E8F0F8"),
    margin=dict(l=20, r=20, t=50, b=30)
)


# TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "🏙️ City Analysis",
    "🌦️ Seasonal Trends",
    "🔮 AQI Forecast",
    "📁 Historical Data"
])


# TAB 1: CITY ANALYSIS
with tab1:

    st.markdown("### City-wise Pollution Comparison")

    city_avg = (
        filtered_df.groupby("City")["AQI"]
        .mean()
        .reset_index()
        .sort_values("AQI", ascending=False)
        .head(15)
    )

    fig1 = px.bar(
        city_avg,
        x="City",
        y="AQI",
        color="AQI",
        color_continuous_scale="Tealgrn",
        title="Top 15 Cities by Average AQI"
    )

    fig1.update_layout(**chart_layout)
    fig1.update_xaxes(tickangle=-35)

    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("### Selected City AQI History")

    history = (
        city_df.groupby("Date", as_index=False)["AQI"]
        .mean()
        .sort_values("Date")
    )

    history_fig = px.line(
        history,
        x="Date",
        y="AQI",
        title=f"{selected_city} Historical AQI"
    )

    history_fig.update_traces(line=dict(width=2))
    history_fig.update_layout(**chart_layout)

    st.plotly_chart(history_fig, use_container_width=True)


# TAB 2: SEASONAL ANALYSIS
with tab2:

    st.markdown("### Seasonal Pollution Patterns")

    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Summer"
        elif month in [6, 7, 8, 9]:
            return "Monsoon"
        return "Post-Monsoon"

    seasonal_df = city_df.copy()

    seasonal_df["Season"] = (
        seasonal_df["Date"].dt.month.apply(get_season)
    )

    season_order = [
        "Winter", "Summer", "Monsoon", "Post-Monsoon"
    ]

    seasonal_avg = (
        seasonal_df.groupby("Season")["AQI"]
        .mean()
        .reindex(season_order)
        .dropna()
        .reset_index()
    )

    fig2 = px.bar(
        seasonal_avg,
        x="Season",
        y="AQI",
        color="AQI",
        color_continuous_scale="Tealgrn",
        title=f"Seasonal AQI – {selected_city}"
    )

    fig2.update_layout(**chart_layout)

    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        seasonal_avg.round(2),
        use_container_width=True,
        hide_index=True
    )


# TAB 3: FORECAST
with tab3:

    st.markdown("### 🔮 7-Day AQI Prediction")

    prophet_data = (
        city_df[["Date", "AQI"]]
        .groupby("Date", as_index=False)["AQI"]
        .mean()
        .rename(columns={"Date": "ds", "AQI": "y"})
        .sort_values("ds")
    )

    if len(prophet_data) >= 30:

        with st.spinner("Training forecasting model..."):

            yearly = (
                prophet_data["ds"].max()
                - prophet_data["ds"].min()
            ).days >= 365

            model = Prophet(
                yearly_seasonality=yearly,
                weekly_seasonality=True,
                daily_seasonality=False
            )

            model.fit(prophet_data)

            future = model.make_future_dataframe(periods=7)
            forecast = model.predict(future)

        future_rows = forecast.tail(7).copy()

        st.info(
            "These are statistical predictions based on historical "
            "records. They are not live AQI measurements."
        )

        st.dataframe(
            future_rows[
                ["ds", "yhat", "yhat_lower", "yhat_upper"]
            ].rename(columns={
                "ds": "Date",
                "yhat": "Predicted AQI",
                "yhat_lower": "Lower Range",
                "yhat_upper": "Upper Range"
            }).round(2),
            use_container_width=True,
            hide_index=True
        )

        fig3 = go.Figure()

        recent = prophet_data.tail(90)

        fig3.add_trace(go.Scatter(
            x=recent["ds"],
            y=recent["y"],
            mode="lines",
            name="Historical AQI"
        ))

        fig3.add_trace(go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat"],
            mode="lines",
            name="Predicted AQI"
        ))

        fig3.add_trace(go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False
        ))

        fig3.add_trace(go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            name="Prediction Range"
        ))

        fig3.update_layout(
            title=f"{selected_city} – Historical & Forecast AQI",
            **chart_layout
        )

        st.plotly_chart(fig3, use_container_width=True)

        # MODEL EVALUATION
        st.markdown("### 📊 Model Performance – MAE")

        split = int(len(prophet_data) * 0.8)

        train = prophet_data.iloc[:split]
        test = prophet_data.iloc[split:]

        if len(train) >= 20 and len(test) > 0:

            with st.spinner("Evaluating model..."):

                eval_model = Prophet(
                    yearly_seasonality=(
                        (train["ds"].max() - train["ds"].min()).days
                        >= 365
                    ),
                    weekly_seasonality=True,
                    daily_seasonality=False
                )

                eval_model.fit(train)

                predicted = eval_model.predict(test[["ds"]])

                mae = mean_absolute_error(
                    test["y"],
                    predicted["yhat"]
                )

            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-label">MEAN ABSOLUTE ERROR</div>
                    <div class="kpi-value">{mae:.2f}</div>
                    <div class="kpi-label">
                        Average absolute difference between
                        actual and predicted AQI in the test data.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:
            st.warning("Not enough testing records for MAE.")

    else:
        st.warning(
            "This city needs at least 30 historical daily records "
            "for forecasting."
        )


# TAB 4: HISTORICAL DATA
with tab4:

    st.markdown("### Historical AQI Records")

    st.write(
        f"Total records for {selected_city}: {len(city_df):,}"
    )

    st.dataframe(
        city_df.sort_values("Date", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    csv_data = city_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download City AQI Data",
        data=csv_data,
        file_name=f"{selected_city}_AQI_History.csv",
        mime="text/csv"
    )


# FOOTER
st.divider()

st.markdown("""
<div style="text-align:center; color:#91A9BD; padding:15px;">
    <b>🌍 AIRVISION INTELLIGENCE</b><br>
    India Air Pollution Analysis & Forecasting System<br>
    <small>Python • Pandas • Plotly • Prophet • Streamlit</small>
</div>
""", unsafe_allow_html=True)
