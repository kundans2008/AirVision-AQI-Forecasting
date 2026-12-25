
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
    color: #FFFFFF;
    font-size: 35px;
    margin-bottom: 5px;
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
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 700;
    margin-top: 10px;
}
.section-title {
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 700;
    margin-top: 20px;
}
div[data-testid="stPlotlyChart"] {
    background: #101F32;
    border-radius: 14px;
    padding: 8px;
}
.stTabs [data-baseweb="tab"] {
    color: #D7E7F2;
}
</style>
""", unsafe_allow_html=True)

# LOAD DATA
@st.cache_data
def load_data():
    data = pd.read_csv("cleaned_aqi.csv")
    data["Date"] = pd.to_datetime(data["Date"])
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")
    data = data.dropna(subset=["City", "Date", "AQI"])
    return data.sort_values("Date")

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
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
st.sidebar.caption("AIR QUALITY INTELLIGENCE")

cities = sorted(df["City"].unique())

selected_city = st.sidebar.selectbox(
    "📍 Select Indian City",
    cities,
    index=cities.index("Delhi") if "Delhi" in cities else 0
)

st.sidebar.divider()
st.sidebar.markdown("### About this project")
st.sidebar.write(
    "Historical air pollution analysis and "
    "machine-learning-based AQI forecasting."
)
st.sidebar.caption("Data source: Kaggle – Air Quality Data in India")

# SELECTED CITY DATA
city_df = df[df["City"] == selected_city].copy()

avg_aqi = city_df["AQI"].mean()
max_aqi = city_df["AQI"].max()
latest_aqi = city_df.sort_values("Date").iloc[-1]["AQI"]
category = aqi_category(latest_aqi)

# HEADER
st.markdown("""
<div class="hero">
    <h1>🌍 AirVision Intelligence</h1>
    <p>INDIA AIR QUALITY ANALYSIS & PREDICTION PLATFORM</p>
    <p>Explore pollution patterns, compare cities and forecast future AQI.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    f"### 📍 {selected_city} — Air Quality Overview"
)

# KPI CARDS
c1, c2, c3, c4 = st.columns(4)

cards = [
    ("LATEST AQI", f"{latest_aqi:.1f}"),
    ("AVERAGE AQI", f"{avg_aqi:.1f}"),
    ("MAXIMUM AQI", f"{max_aqi:.1f}"),
    ("AIR QUALITY", category)
]

for col, (label, value) in zip([c1,c2,c3,c4], cards):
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
    "Latest AQI refers to the last available date in the historical dataset."
)

# TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "🏙️ City Analysis",
    "🌦️ Seasonal Trends",
    "🔮 AQI Forecast",
    "📁 Historical Data"
])

# COMMON CHART THEME
chart_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#101F32",
    plot_bgcolor="#101F32",
    font=dict(color="#E8F0F8"),
    margin=dict(l=20,r=20,t=50,b=30)
)

# TAB 1: CITY COMPARISON
with tab1:
    st.markdown("### City-wise Pollution Comparison")

    city_avg = (
        df.groupby("City")["AQI"]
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

    history_fig = px.line(
        city_df,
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
        if month in [12,1,2]:
            return "Winter"
        elif month in [3,4,5]:
            return "Summer"
        elif month in [6,7,8,9]:
            return "Monsoon"
        return "Post-Monsoon"

    seasonal_df = city_df.copy()
    seasonal_df["Season"] = seasonal_df["Date"].dt.month.apply(get_season)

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
        city_df[["Date","AQI"]]
        .rename(columns={"Date":"ds","AQI":"y"})
        .groupby("ds")["y"]
        .mean()
        .reset_index()
        .sort_values("ds")
    )

    if len(prophet_data) >= 30:

        with st.spinner("Training Prophet forecasting model..."):

            yearly = (
                prophet_data["ds"].max() -
                prophet_data["ds"].min()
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
            "Forecast begins after the last date available "
            "in the historical dataset. It is not a live AQI forecast."
        )

        st.dataframe(
            future_rows[
                ["ds","yhat","yhat_lower","yhat_upper"]
            ].rename(columns={
                "ds":"Date",
                "yhat":"Predicted AQI",
                "yhat_lower":"Lower Range",
                "yhat_upper":"Upper Range"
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
            showlegend=False,
            name="Upper Range"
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

        # MAE EVALUATION
        st.markdown("### 📊 Model Performance – MAE")

        split = int(len(prophet_data) * 0.8)
        train = prophet_data.iloc[:split]
        test = prophet_data.iloc[split:]

        if len(train) >= 20 and len(test) > 0:

            with st.spinner("Evaluating model accuracy..."):

                eval_model = Prophet(
                    yearly_seasonality=(
                        (train["ds"].max()-train["ds"].min()).days >= 365
                    ),
                    weekly_seasonality=True,
                    daily_seasonality=False
                )

                eval_model.fit(train)
                predicted = eval_model.predict(test[["ds"]])

                mae = mean_absolute_error(
                    test["y"], predicted["yhat"]
                )

            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-label">MEAN ABSOLUTE ERROR</div>
                    <div class="kpi-value">{mae:.2f}</div>
                    <div class="kpi-label">
                        Average absolute difference between actual
                        and predicted AQI on the test data.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:
            st.warning("Not enough testing records for MAE evaluation.")

    else:
        st.warning("Not enough historical records for forecasting.")

# TAB 4: HISTORICAL DATA
with tab4:
    st.markdown("### Historical AQI Records")

    st.write(f"Total records for {selected_city}: {len(city_df)}")

    st.dataframe(
        city_df.sort_values("Date", ascending=False),
        use_container_width=True,
        hide_index=True
    )

# FOOTER
st.divider()

st.markdown("""
<div style="text-align:center; color:#91A9BD; padding:15px;">
    <b>🌍 AIRVISION INTELLIGENCE</b><br>
    Air Pollution Analysis & Forecasting System<br>
    <small>Python • Pandas • Plotly • Prophet • Streamlit</small>
</div>
""", unsafe_allow_html=True)
