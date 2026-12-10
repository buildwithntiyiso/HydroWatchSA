from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils.data_generator import generate_water_readings
from models.leak_detector import train_leak_detector, detect_leaks
from models.demand_forecaster import (
    train_forecasting_model,
    forecast_demand
)
from utils.incident_manager import (
    generate_incidents,
    save_incidents
)

# --------------------------------------------------
# HYDROWATCH SA - APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

READINGS_FILE = DATA_DIR / "water_readings.csv"
DETECTIONS_FILE = DATA_DIR / "leak_detection_results.csv"
FORECAST_FILE = DATA_DIR / "demand_forecast.csv"
INCIDENTS_FILE = DATA_DIR / "incidents.csv"

st.set_page_config(
    page_title="HydroWatch SA",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# APPLICATION STYLING
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #F5F8FC;
}

.block-container {
    padding-top: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E3EAF2;
}

div[data-testid="stSidebar"] {
    background-color: #EAF2F8;
}
/* KPI metric cards */
[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #e2e8f0;
    padding: 20px;
    border-radius: 14px;
}

/* KPI labels */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #475569 !important;
    font-weight: 600 !important;
}

/* KPI numbers */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #0f172a !important;
    font-weight: 700 !important;
}

/* KPI supporting text */
[data-testid="stMetricDelta"] {
    color: #475569 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA MANAGEMENT
# --------------------------------------------------

@st.cache_data
def load_readings():

    if not READINGS_FILE.exists():

        data = generate_water_readings()

        data.to_csv(
            READINGS_FILE,
            index=False
        )

    return pd.read_csv(
        READINGS_FILE,
        parse_dates=["timestamp"]
    )


@st.cache_data
def load_detections():

    if not DETECTIONS_FILE.exists():

        readings = load_readings()

        model = train_leak_detector(readings)

        results = detect_leaks(readings, model)

        results.to_csv(
            DETECTIONS_FILE,
            index=False
        )

    return pd.read_csv(
        DETECTIONS_FILE,
        parse_dates=["timestamp"]
    )


@st.cache_data
def load_forecast():

    if not FORECAST_FILE.exists():

        readings = load_readings()

        model, _, _ = train_forecasting_model(readings)

        forecast = forecast_demand(
            readings,
            model,
            hours=72
        )

        forecast.to_csv(
            FORECAST_FILE,
            index=False
        )

    return pd.read_csv(
        FORECAST_FILE,
        parse_dates=["timestamp"]
    )


@st.cache_data
def load_incidents():

    if not INCIDENTS_FILE.exists():

        detections = load_detections()

        incidents = generate_incidents(detections)

        save_incidents(
            incidents,
            INCIDENTS_FILE
        )

    return pd.read_csv(
        INCIDENTS_FILE,
        parse_dates=["timestamp"]
    )


# --------------------------------------------------
# SHARED DATA
# --------------------------------------------------

try:

    readings = load_readings()
    detections = load_detections()
    forecast = load_forecast()
    incidents = load_incidents()

except Exception as error:

    st.error(
        f"Application data could not be loaded: {error}"
    )

    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("HYDROWATCH SA")

st.sidebar.caption(
    "AI-Powered Municipal Water Management"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Dashboard",
        "Water Monitoring",
        "AI Leak Detection",
        "Demand Forecasting",
        "Incident Management",
        "Reports & Analytics"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Prototype Environment\n\n"
    "All current monitoring data is synthetic."
)

if st.sidebar.button(
    "Refresh Application Data",
    use_container_width=True
):

    st.cache_data.clear()

    st.rerun()


# --------------------------------------------------
# PAGE 1 - EXECUTIVE DASHBOARD
# --------------------------------------------------

if page == "Executive Dashboard":

    st.title("HydroWatch SA")

    st.subheader(
        "Municipal Water Management Overview"
    )

    st.caption(
        "AI-supported water infrastructure monitoring"
    )

    st.divider()

    total_usage = readings["flow_rate_lpm"].sum()

    active_zones = readings["zone_id"].nunique()

    potential_leaks = detections["ai_anomaly"].sum()

    open_incidents = (
        incidents["status"] == "Open"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Monitoring Zones",
        active_zones
    )

    col2.metric(
        "Water Readings",
        f"{len(readings):,}"
    )

    col3.metric(
        "Potential Anomalies",
        int(potential_leaks)
    )

    col4.metric(
        "Open Incidents",
        int(open_incidents)
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Water Consumption Trends")

        hourly = (
            readings.groupby("timestamp")["flow_rate_lpm"]
            .sum()
            .reset_index()
        )

        st.line_chart(
            hourly,
            x="timestamp",
            y="flow_rate_lpm"
        )

    with right:

        st.subheader("Incident Priority")

        if not incidents.empty:

            priority_counts = (
                incidents["priority"]
                .value_counts()
                .reindex(
                    ["High", "Medium", "Low"],
                    fill_value=0
                )
            )

            st.bar_chart(priority_counts)

        else:

            st.success(
                "No potential anomalies currently recorded."
            )

    st.divider()

    st.subheader("Recent Potential Incidents")

    if not incidents.empty:

        st.dataframe(
            incidents.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No incidents available.")

    st.caption(
        "All figures are generated from synthetic demonstration data."
    )


# --------------------------------------------------
# PAGE 2 - WATER MONITORING
# --------------------------------------------------

elif page == "Water Monitoring":

    st.title("Water Monitoring")

    st.write(
        "Explore simulated municipal water-flow and "
        "pressure readings across monitoring zones."
    )

    zones = sorted(
        readings["zone_id"].unique()
    )

    selected_zone = st.selectbox(
        "Select monitoring zone",
        zones
    )

    zone_data = readings[
        readings["zone_id"] == selected_zone
    ].copy()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Flow",
        f"{zone_data['flow_rate_lpm'].mean():.2f} L/min"
    )

    col2.metric(
        "Average Pressure",
        f"{zone_data['pressure_bar'].mean():.2f} bar"
    )

    col3.metric(
        "Temperature",
        f"{zone_data['temperature_c'].mean():.1f} °C"
    )

    st.divider()

    st.subheader("Water Flow Over Time")

    st.line_chart(
        zone_data.set_index("timestamp")["flow_rate_lpm"]
    )

    st.subheader("Water Pressure Over Time")

    st.line_chart(
        zone_data.set_index("timestamp")["pressure_bar"]
    )

    st.subheader("Monitoring Records")

    st.dataframe(
        zone_data.tail(100),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# PAGE 3 - AI LEAK DETECTION
# --------------------------------------------------

elif page == "AI Leak Detection":

    st.title("AI Leak Detection")

    st.write(
        "Isolation Forest analyses flow, pressure and "
        "temperature to identify unusual readings."
    )

    anomaly_data = detections[
        detections["ai_anomaly"] == True
    ].copy()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Readings",
        f"{len(detections):,}"
    )

    col2.metric(
        "Potential Anomalies",
        len(anomaly_data)
    )

    col3.metric(
        "Anomaly Percentage",
        f"{len(anomaly_data) / len(detections) * 100:.2f}%"
    )

    st.divider()

    st.subheader("Anomaly Distribution")

    st.bar_chart(
        anomaly_data["zone_id"].value_counts()
    )

    st.subheader("Potential Leak Indicators")

    if not anomaly_data.empty:

        st.dataframe(
            anomaly_data[
                [
                    "timestamp",
                    "zone_id",
                    "flow_rate_lpm",
                    "pressure_bar",
                    "anomaly_score",
                    "alert_level"
                ]
            ].sort_values(
                "anomaly_score",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No potential anomalies identified."
        )

    st.warning(
        "AI anomalies are investigation indicators, not "
        "confirmed water leaks."
    )


# --------------------------------------------------
# PAGE 4 - DEMAND FORECASTING
# --------------------------------------------------

elif page == "Demand Forecasting":

    st.title("Water Demand Forecasting")

    st.write(
        "Random Forest estimates future aggregate water "
        "flow using historical readings."
    )

    forecast_hours = st.selectbox(
        "Forecast horizon",
        [24, 48, 72]
    )

    selected_forecast = forecast.head(
        forecast_hours
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Forecast Hours",
        forecast_hours
    )

    col2.metric(
        "Average Predicted Flow",
        f"{selected_forecast['forecast_flow_lpm'].mean():.2f} L/min"
    )

    col3.metric(
        "Peak Predicted Flow",
        f"{selected_forecast['forecast_flow_lpm'].max():.2f} L/min"
    )

    st.divider()

    st.subheader("Predicted Water Demand")

    st.line_chart(
        selected_forecast.set_index("timestamp")[
            "forecast_flow_lpm"
        ]
    )

    st.subheader("Forecast Records")

    st.dataframe(
        selected_forecast,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Forecast CSV",
        data=selected_forecast.to_csv(index=False),
        file_name="hydrowatch_demand_forecast.csv",
        mime="text/csv"
    )

    st.info(
        "Forecasts are prototype estimates generated from synthetic data."
    )


# --------------------------------------------------
# PAGE 5 - INCIDENT MANAGEMENT
# --------------------------------------------------

elif page == "Incident Management":

    st.title("Incident Management")

    st.write(
        "Review AI-generated potential water infrastructure incidents."
    )

    if incidents.empty:

        st.success(
            "There are currently no incidents to review."
        )

    else:

        status_filter = st.selectbox(
            "Filter by status",
            ["All", "Open", "Under Review", "Resolved"]
        )

        if status_filter == "All":

            filtered_incidents = incidents.copy()

        else:

            filtered_incidents = incidents[
                incidents["status"] == status_filter
            ].copy()

        st.dataframe(
            filtered_incidents,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Review an Incident")

        incident_ids = incidents["incident_id"].tolist()

        selected_incident = st.selectbox(
            "Select incident",
            incident_ids
        )

        incident_index = incidents.index[
            incidents["incident_id"] == selected_incident
        ][0]

        incident = incidents.loc[incident_index]

        st.write(
            f"**Zone:** {incident['zone_id']}"
        )

        st.write(
            f"**Priority:** {incident['priority']}"
        )

        st.write(
            f"**Flow:** {incident['flow_rate_lpm']} L/min"
        )

        st.write(
            f"**Pressure:** {incident['pressure_bar']} bar"
        )

        new_status = st.selectbox(
            "Investigation status",
            ["Open", "Under Review", "Resolved"],
            index=[
                "Open",
                "Under Review",
                "Resolved"
            ].index(incident["status"])
            if incident["status"] in [
                "Open",
                "Under Review",
                "Resolved"
            ] else 0
        )

        review_notes = st.text_area(
            "Investigation notes",
            value=str(incident["review_notes"]),
            placeholder="Record the municipal team's findings..."
        )

        if st.button(
            "Save Incident Review",
            type="primary"
        ):

            incidents.loc[
                incident_index,
                "status"
            ] = new_status

            incidents.loc[
                incident_index,
                "review_notes"
            ] = review_notes

            incidents.to_csv(
                INCIDENTS_FILE,
                index=False
            )

            st.cache_data.clear()

            st.success(
                "Incident review saved successfully."
            )

            st.rerun()


# --------------------------------------------------
# PAGE 6 - REPORTS AND ANALYTICS
# --------------------------------------------------

elif page == "Reports & Analytics":

    st.title("Reports & Analytics")

    st.write(
        "Generate downloadable monitoring and incident reports."
    )

    st.divider()

    st.subheader("Monitoring Summary")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Water Readings",
            f"{len(readings):,}"
        )

        st.metric(
            "Monitoring Zones",
            readings["zone_id"].nunique()
        )

    with col2:

        st.metric(
            "Potential Anomalies",
            int(detections["ai_anomaly"].sum())
        )

        st.metric(
            "Total Incidents",
            len(incidents)
        )

    st.divider()

    st.subheader("Download Project Data")

    st.download_button(
        "Download Water Readings",
        data=readings.to_csv(index=False),
        file_name="hydrowatch_water_readings.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Leak Detection Results",
        data=detections.to_csv(index=False),
        file_name="hydrowatch_leak_results.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Incident Report",
        data=incidents.to_csv(index=False),
        file_name="hydrowatch_incidents.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Full Monitoring Report",
        data=pd.merge(
            readings,
            detections[
                [
                    "timestamp",
                    "zone_id",
                    "ai_anomaly",
                    "anomaly_score",
                    "alert_level"
                ]
            ],
            on=["timestamp", "zone_id"],
            how="left"
        ).to_csv(index=False),
        file_name="hydrowatch_full_report.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Project Information")

    st.markdown("""
    **HydroWatch SA**

    AI-powered municipal water-management decision-support prototype.

    - AI anomaly detection
    - Water demand forecasting
    - Incident prioritisation
    - Municipal monitoring analytics

    This prototype uses synthetic demonstration data and is
    not connected to live municipal infrastructure.
    """)


# --------------------------------------------------
# APPLICATION FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "HydroWatch SA | AI for Social Impact | South Africa"
)