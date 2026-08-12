import re
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pipe.pkl"
DATA_CSV_PATH = BASE_DIR / "laptop_data.csv"

FEATURE_COLUMNS = [
    "Company",
    "TypeName",
    "Ram",
    "Weight",
    "Touchscreen",
    "Ips",
    "ppi",
    "Cpu brand",
    "HDD",
    "SSD",
    "Gpu brand",
    "os",
]


def fetch_processor(text):
    if text in {"Intel Core i7", "Intel Core i5", "Intel Core i3"}:
        return text
    if str(text).split()[0] == "Intel":
        return "Other Intel Processor"
    return "AMD Processor"


def cat_os(inp):
    if inp in {"Windows 10", "Windows 7", "Windows 10 S"}:
        return "Windows"
    if inp in {"macOS", "Mac OS X"}:
        return "Mac"
    return "Others/No OS/Linux"


def parse_memory_values(raw_memory):
    memory = str(raw_memory).replace('.0', '').strip()
    memory = memory.replace('GB', '').replace('TB', '000')
    parts = memory.split('+', 1)
    first = parts[0].strip()
    second = parts[1].strip() if len(parts) > 1 else "0"

    def quantity(value, label):
        try:
            quantity = int(re.sub(r"\D", "", value) or 0)
        except ValueError:
            quantity = 0
        return quantity if label in value else 0

    return {
        "HDD": quantity(first, "HDD") + quantity(second, "HDD"),
        "SSD": quantity(first, "SSD") + quantity(second, "SSD"),
    }


def preprocess_data(df):
    df = df.copy()
    df["Ram"] = df["Ram"].astype(str).str.replace("GB", "", regex=False)
    df["Weight"] = df["Weight"].astype(str).str.replace("kg", "", regex=False)

    df["Ram"] = pd.to_numeric(df["Ram"], errors="coerce").astype("Int64")
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce").astype("float")

    df["Touchscreen"] = df["ScreenResolution"].astype(str).str.contains(
        "Touchscreen", case=False, na=False
    ).astype(int)
    df["Ips"] = df["ScreenResolution"].astype(str).str.contains(
        "IPS", case=False, na=False
    ).astype(int)

    resolution = df["ScreenResolution"].astype(str).str.split("x", n=1, expand=True)
    df["X_res"] = (
        resolution[0]
        .str.replace(",", "", regex=False)
        .str.extract(r"(\d+\.?\d+)")[0]
        .astype(float)
    )
    df["Y_res"] = (
        resolution[1]
        .str.replace(",", "", regex=False)
        .str.extract(r"(\d+\.?\d+)")[0]
        .astype(float)
    )
    df["ppi"] = (((df["X_res"] ** 2) + (df["Y_res"] ** 2)) ** 0.5 / df["Inches"]).astype(float)

    df["Cpu Name"] = df["Cpu"].astype(str).apply(lambda x: " ".join(x.split()[0:3]))
    df["Cpu brand"] = df["Cpu Name"].apply(fetch_processor)

    memory_values = df["Memory"].apply(parse_memory_values).apply(pd.Series)
    df["HDD"] = memory_values["HDD"].astype(int)
    df["SSD"] = memory_values["SSD"].astype(int)

    df["Gpu brand"] = df["Gpu"].astype(str).apply(lambda x: x.split()[0])
    df = df[df["Gpu brand"] != "ARM"].copy()

    df["os"] = df["OpSys"].apply(cat_os)
    df = df.drop(columns=["Unnamed: 0", "ScreenResolution", "Cpu", "Cpu Name", "Memory", "Gpu", "OpSys", "Inches", "X_res", "Y_res"], errors="ignore")

    return df


@st.cache_resource
def load_artifacts():
    with MODEL_PATH.open("rb") as model_file:
        pipe = pickle.load(model_file)

    laptop_df = preprocess_data(pd.read_csv(DATA_CSV_PATH))
    return pipe, laptop_df


def sorted_unique(laptop_df, column):
    return sorted(laptop_df[column].dropna().unique().tolist())


def calculate_ppi(resolution, screen_size):
    x_res, y_res = resolution.split("x")
    return ((int(x_res) ** 2 + int(y_res) ** 2) ** 0.5) / screen_size


def build_query(
    company,
    laptop_type,
    ram,
    weight,
    touchscreen,
    ips,
    resolution,
    screen_size,
    cpu,
    hdd,
    ssd,
    gpu,
    operating_system,
):
    row = {
        "Company": company,
        "TypeName": laptop_type,
        "Ram": int(ram),
        "Weight": float(weight),
        "Touchscreen": 1 if touchscreen == "Yes" else 0,
        "Ips": 1 if ips == "Yes" else 0,
        "ppi": calculate_ppi(resolution, screen_size),
        "Cpu brand": cpu,
        "HDD": int(hdd),
        "SSD": int(ssd),
        "Gpu brand": gpu,
        "os": operating_system,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def main():
    st.set_page_config(page_title="Laptop Price Predictor")
    st.title("Laptop Price Predictor")

    try:
        pipe, df = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Missing required model file: {exc.filename}")
        st.stop()

    with st.sidebar:
        model = pipe.named_steps.get("step2", pipe)
        st.caption(f"Loaded model: {type(model).__name__}")

    company = st.selectbox("Brand", sorted_unique(df, "Company"))
    laptop_type = st.selectbox("Laptop type", sorted_unique(df, "TypeName"))

    col1, col2 = st.columns(2)
    with col1:
        ram_values = sorted(df["Ram"].dropna().unique().astype(int).tolist())
        ram = st.selectbox("RAM (GB)", ram_values, index=ram_values.index(8))
        touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
        screen_size = st.slider("Screen size (inches)", 10.0, 18.0, 15.6, 0.1)
        cpu = st.selectbox("CPU", sorted_unique(df, "Cpu brand"))
        hdd = st.selectbox("HDD (GB)", [0, 128, 256, 512, 1000, 1024, 2000, 2048])

    with col2:
        weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
        ips = st.selectbox("IPS display", ["No", "Yes"])
        resolution = st.selectbox(
            "Screen resolution",
            [
                "1366x768",
                "1600x900",
                "1920x1080",
                "2304x1440",
                "2560x1440",
                "2560x1600",
                "2880x1800",
                "3200x1800",
                "3840x2160",
            ],
            index=2,
        )
        gpu = st.selectbox("GPU", sorted_unique(df, "Gpu brand"))
        ssd = st.selectbox("SSD (GB)", [0, 8, 128, 256, 512, 1024])

    operating_system = st.selectbox("Operating system", sorted_unique(df, "os"))

    if st.button("Predict Price", type="primary"):
        query = build_query(
            company,
            laptop_type,
            ram,
            weight,
            touchscreen,
            ips,
            resolution,
            screen_size,
            cpu,
            hdd,
            ssd,
            gpu,
            operating_system,
        )

        predicted_log_price = pipe.predict(query)[0]
        predicted_price = int(np.exp(predicted_log_price))

        st.success(f"Predicted laptop price: Rs. {predicted_price:,}")


if __name__ == "__main__":
    main()
