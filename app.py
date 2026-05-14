import os
import serial
import re
import time

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from serial.tools import list_ports
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from streamlit_folium import st_folium


INFLUXDB_URL = os.getenv("INFLUXDB_URL", "https://eu-central-1-1.aws.cloud2.influxdata.com")
INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN", "uZ1qo1ijGi8V6Xhqe8Uyct2OinA8uEt3uI4rNey3NzQNvS9602rcdGgHVFeWufxoYw0hpwu9tKE0KS-fzppiBQ==")
INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "Konark107@gmail.com")
INFLUXDB_BUCKET = os.getenv("INFLUXDB_BUCKET", "RiverMonitor")
DEFAULT_SERIAL_PORT = os.getenv("ESP32_SERIAL_PORT", "COM3")
AMITY_MAP_LAT = 28.544741095981966
AMITY_MAP_LON = 77.33384865122014
AMITY_MAP_LABEL = "Amity University, Noida"
PH_SENSOR_OFFSET = 0.20
TURBIDITY_SENSOR_OFFSET = 1.00


def calculate_wqi(ph, turbidity, tds):
    score = 100
    score -= abs(ph - 7.0) * 10
    score -= turbidity * 0.2
    if tds > 300:
        score -= (tds - 300) * 0.05
    return max(0, min(100, score))


def predict_future(current_ph):
    minutes = np.array([10, 20, 30, 40, 50, 60])
    if current_ph < 6.5:
        trend = current_ph - (minutes * 0.015)
    elif current_ph > 8.5:
        trend = current_ph + (minutes * 0.015)
    else:
        trend = current_ph + np.random.uniform(-0.05, 0.05, size=6)
    return pd.DataFrame({"Minute": minutes, "Predicted pH": trend})


@st.cache_resource
def get_influx_client():
    return InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)


@st.cache_resource
def get_serial_connection(port, baud_rate):
    try:
        return serial.Serial(port, baud_rate, timeout=0.2)
    except Exception:
        return None


@st.cache_data
def detect_serial_ports():
    return [f"{port.device} - {port.description}" for port in list_ports.comports()]


@st.cache_data
def detect_serial_port_devices():
    return [port.device for port in list_ports.comports()]


def choose_default_serial_port():
    ports = list_ports.comports()
    for port in ports:
        description = f"{port.device} {port.description}".lower()
        if any(keyword in description for keyword in ["esp32", "usb serial", "cp210", "ch340", "arduino"]):
            return port.device

    if ports:
        return ports[0].device

    return DEFAULT_SERIAL_PORT


@st.cache_resource
def load_models():
    classifier = None
    anomaly_detector = None
    basic_model = None

    if os.path.exists("classifier_model.pkl"):
        classifier = joblib.load("classifier_model.pkl")
    if os.path.exists("anomaly_model.pkl"):
        anomaly_detector = joblib.load("anomaly_model.pkl")
    if os.path.exists("water_quality_model.pkl"):
        basic_model = joblib.load("water_quality_model.pkl")

    return classifier, anomaly_detector, basic_model


def get_live_data():
    defaults = {"ph": 7.0, "turbidity": 0.0, "tds": 0.0, "temperature": 25.0}
    query = f'''
    from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -30m)
      |> filter(fn: (r) => r["_measurement"] == "river_quality")
      |> last()
    '''

    try:
        tables = get_influx_client().query_api().query(query, org=INFLUXDB_ORG)
    except Exception:
        return defaults

    data = defaults.copy()
    for table in tables:
        for record in table.records:
            field = record.get_field()
            if field in data:
                data[field] = record.get_value()

    if "temp" in data and "temperature" not in data:
        data["temperature"] = data["temp"]

    return data


def get_recent_ph_history(limit=30):
    query = f'''
    from(bucket: "{INFLUXDB_BUCKET}")
      |> range(start: -2h)
      |> filter(fn: (r) => r["_measurement"] == "river_quality" and r["_field"] == "ph")
      |> keep(columns: ["_time", "_value"])
      |> sort(columns: ["_time"])
      |> tail(n: {limit})
    '''

    try:
        tables = get_influx_client().query_api().query(query, org=INFLUXDB_ORG)
    except Exception:
        return pd.DataFrame(columns=["time", "ph"])

    rows = []
    for table in tables:
        for record in table.records:
            rows.append({"time": record.get_time(), "ph": record.get_value()})

    return pd.DataFrame(rows)


def write_sample_data(ph, turbidity, tds, temperature, location="River_Node_01"):
    point = (
        Point("river_quality")
        .tag("location", location)
        .field("ph", float(ph))
        .field("turbidity", int(round(float(turbidity))))
        .field("tds", int(round(float(tds))))
        .field("temperature", float(temperature))
    )
    client = get_influx_client()
    client.write_api(write_options=SYNCHRONOUS).write(bucket=INFLUXDB_BUCKET, org=INFLUXDB_ORG, record=point)


def apply_sensor_adjustments(data):
    adjusted = dict(data)
    if "ph" in adjusted:
        adjusted["ph"] = max(0.0, min(14.0, float(adjusted["ph"]) + PH_SENSOR_OFFSET))
    if "turbidity" in adjusted:
        adjusted["turbidity"] = max(0.0, float(adjusted["turbidity"]) + TURBIDITY_SENSOR_OFFSET)
    return adjusted


def parse_sensor_line(line):
    line = line.strip()
    if not line:
        return None

    if line.startswith("DATA,"):
        parts = line.split(",")
        if len(parts) < 5:
            return None

        try:
            return {
                "ph": float(parts[1]),
                "turbidity": float(parts[2]),
                "tds": float(parts[3]),
                "temperature": float(parts[4]),
            }
        except ValueError:
            return None

    patterns = {
        "temperature": r"\bTEMP\b\s*[:=]?\s*([-+]?\d*\.?\d+)",
        "tds": r"\bTDS\b\s*[:=]?\s*([-+]?\d*\.?\d+)",
        "ph": r"\bPH\b\s*[:=]?\s*([-+]?\d*\.?\d+)",
        "turbidity": r"\bTURB(?:IDITY)?\b\s*[:=]?\s*([-+]?\d*\.?\d+)"
    }

    parsed = {}
    for field, pattern in patterns.items():
        match = re.search(pattern, line, flags=re.IGNORECASE)
        if match:
            parsed[field] = float(match.group(1))

    return parsed or None


def read_serial_data(port, baud_rate=115200):
    connection = get_serial_connection(port, baud_rate)
    if connection is None:
        return None, f"Could not open {port}. Check the COM port and close Arduino Serial Monitor."

    try:
        latest_data = {}
        deadline = time.monotonic() + 0.5

        while time.monotonic() < deadline:
            if connection.in_waiting:
                line = connection.readline().decode("utf-8", errors="ignore").strip()
            else:
                line = connection.readline().decode("utf-8", errors="ignore").strip()

            data = parse_sensor_line(line)
            if data is not None:
                latest_data.update(data)

            if {"ph", "turbidity", "tds", "temperature"}.issubset(latest_data):
                return latest_data, None
    except Exception as exc:
        return None, f"Serial read failed: {exc}"

    return None, f"Waiting for sensor frame on {port}. Expected either DATA,pH,Turbidity,TDS,Temp or TEMP: ... | TDS: ... | PH: ... | TURB: ..."


def infer_status(ph, turbidity, tds, temperature):
    classifier, anomaly_detector, basic_model = load_models()
    status = "SAFE"
    anomaly = False
    model_name = "Rule-based"
    features = pd.DataFrame(
        [[ph, turbidity, tds, temperature]],
        columns=["ph", "turbidity", "tds", "temp"],
    )

    rule_hazard = ph < 6.0 or ph > 8.5 or turbidity > 1000

    if rule_hazard:
        status = "HAZARDOUS"

    if classifier is not None and not rule_hazard:
        status = "SAFE" if int(classifier.predict(features)[0]) == 1 else "HAZARDOUS"
        model_name = "Advanced classifier"
    elif basic_model is not None and not rule_hazard:
        status = "SAFE" if int(basic_model.predict(features)[0]) == 1 else "HAZARDOUS"
        model_name = "Basic classifier"
    elif not rule_hazard:
        status = "SAFE"

    if anomaly_detector is not None:
        anomaly = int(anomaly_detector.predict(features)[0]) == -1

    return status, anomaly, model_name


st.set_page_config(page_title="RiverGuard AI", layout="wide", page_icon="🌊")

st.title("Water Quality Monitoring System")
st.caption("Reads live measurements from ESP32 USB serial or InfluxDB and can write readings back to the same bucket.")

with st.sidebar:
    st.header("ESP32 USB")
    available_ports = detect_serial_ports()
    if available_ports:
        st.caption("Detected ports:\n" + "\n".join(available_ports))

    serial_devices = detect_serial_port_devices()
    if serial_devices:
        default_port = choose_default_serial_port()
        if default_port not in serial_devices:
            default_port = serial_devices[0]
        serial_port = st.selectbox("COM port", serial_devices, index=serial_devices.index(default_port))
    else:
        serial_port = st.text_input("COM port", value=choose_default_serial_port())

    serial_baud = st.number_input("Baud rate", min_value=1200, max_value=1152000, value=115200, step=100)
    auto_write_influx = st.checkbox("Write live serial data to InfluxDB", value=True)

    st.header("InfluxDB")
    st.write(f"Bucket: {INFLUXDB_BUCKET}")
    st.write(f"Org: {INFLUXDB_ORG}")
    st.write("Measurement: river_quality")

    st.subheader("Push a sample reading")
    with st.form("sample_writer"):
        sample_ph = st.number_input("pH", value=7.2, min_value=0.0, max_value=14.0, step=0.1)
        sample_turbidity = st.number_input("Turbidity", value=45.0, min_value=0.0, step=1.0)
        sample_tds = st.number_input("TDS", value=250.0, min_value=0.0, step=1.0)
        sample_temperature = st.number_input("Temperature", value=25.0, min_value=-10.0, step=0.1)
        sample_location = st.text_input("Location tag", value="River_Node_01")
        submit_sample = st.form_submit_button("Send to InfluxDB")

    if submit_sample:
        try:
            write_sample_data(sample_ph, sample_turbidity, sample_tds, sample_temperature, sample_location)
            st.success("Sample reading written to InfluxDB.")
        except Exception as exc:
            st.error(f"Failed to write sample reading: {exc}")

    refresh_seconds = st.slider("Auto refresh seconds", min_value=0, max_value=30, value=1, step=1)
    if st.button("Refresh now"):
        st.rerun()

serial_data, serial_message = read_serial_data(serial_port, int(serial_baud))

if serial_data is not None:
    live_data = apply_sensor_adjustments(serial_data)
    if auto_write_influx:
        try:
            write_sample_data(
                live_data["ph"],
                live_data["turbidity"],
                live_data["tds"],
                live_data["temperature"],
                location="ESP32_USB",
            )
            st.sidebar.success("Live serial reading written to InfluxDB.")
        except Exception as exc:
            st.sidebar.error(f"Could not write to InfluxDB: {exc}")
elif serial_message:
    st.sidebar.info(serial_message)
    live_data = get_live_data()
else:
    live_data = get_live_data()

ph = float(live_data.get("ph", 7.0))
turbidity = float(live_data.get("turbidity", 0.0))
tds = float(live_data.get("tds", 0.0))
temperature = float(live_data.get("temperature", 25.0))

wqi = calculate_wqi(ph, turbidity, tds)
status, anomaly, model_name = infer_status(ph, turbidity, tds, temperature)

col1, col2, col3, col4 = st.columns(4)
col1.metric("pH", f"{ph:.2f}")
col2.metric("Turbidity", f"{turbidity:.1f} NTU")
col3.metric("TDS", f"{tds:.1f} ppm")
col4.metric("Temperature", f"{temperature:.1f} C")

status_col, model_col = st.columns(2)
status_col.metric("Status", status)
model_col.metric("Model", model_name)

if status == "HAZARDOUS":
    st.error("Contamination risk detected.")
elif anomaly:
    st.warning("Anomaly detected in the sensor pattern.")
else:
    st.success("Current reading looks healthy.")

map_col, chart_col = st.columns([2, 1])

with map_col:
    st.subheader("Live Map")
    river_map = folium.Map(location=[AMITY_MAP_LAT, AMITY_MAP_LON], zoom_start=16)
    marker_color = "green"
    if status == "HAZARDOUS":
        marker_color = "red"
    elif anomaly:
        marker_color = "orange"

    folium.Marker(
        [AMITY_MAP_LAT, AMITY_MAP_LON],
        popup=f"{AMITY_MAP_LABEL}\nStatus: {status}\nWQI: {wqi:.0f}",
        icon=folium.Icon(color=marker_color, icon="tint", prefix="fa"),
    ).add_to(river_map)
    st_folium(river_map, height=400, use_container_width=True)

with chart_col:
    st.subheader("1-Hour pH Forecast")
    forecast = predict_future(ph)
    st.line_chart(forecast.set_index("Minute"))
    st.write(f"WQI score: {wqi:.0f}/100")

st.subheader("Recent pH from InfluxDB")
history = get_recent_ph_history()
if history.empty:
    st.info("No recent pH samples found yet. Plug in the ESP32, or use the sidebar form to send a sample.")
else:
    history["time"] = pd.to_datetime(history["time"])
    st.line_chart(history.set_index("time"))

st.markdown("---")
st.caption("Run the dashboard with: streamlit run app.py")

if refresh_seconds > 0:
    time.sleep(refresh_seconds)
    st.rerun()