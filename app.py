import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Prediksi Kuat Tekan Beton", page_icon="🏗️", layout="wide")
MODEL_PATH = Path(__file__).with_name("model_concrete_pipeline.pkl")
DATA_PATH = Path(__file__).with_name("concrete_data_5_fitur.csv")

FEATURES = ["cement", "blast_furnace_slag", "water", "superplasticizer", "age"]
LABELS = {
    "cement": "Cement (kg/m³)",
    "blast_furnace_slag": "Blast Furnace Slag (kg/m³)",
    "water": "Water (kg/m³)",
    "superplasticizer": "Superplasticizer (kg/m³)",
    "age": "Age (hari)"
}
RANGES = {
    "cement": (102.0, 540.0),
    "blast_furnace_slag": (0.0, 359.4),
    "water": (121.75, 247.0),
    "superplasticizer": (0.0, 32.2),
    "age": (1.0, 365.0)
}

@st.cache_resource
def load_model(path_string):
    return joblib.load(path_string)

@st.cache_data
def load_dataset(path_string):
    return pd.read_csv(path_string)

st.title("🏗️ Prediksi Kuat Tekan Beton")
st.write("Aplikasi regresi linear berganda untuk memperkirakan kuat tekan beton berdasarkan lima komponen campuran dan umur beton.")
st.info("Satuan input komposisi adalah kg/m³. Hasil prediksi kuat tekan ditampilkan dalam MPa.")

try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH.name}")
    model = load_model(str(MODEL_PATH))
except FileNotFoundError as e:
    st.error(f"Model belum tersedia. Pastikan model_concrete_pipeline.pkl ada di folder aplikasi. Detail: {e}")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat. Periksa file model dan versi library. Detail: {e}")
    st.stop()

try:
    data = load_dataset(str(DATA_PATH))
except Exception as e:
    data = None
    st.warning(f"Dataset ringkasan tidak dapat dimuat: {e}")

st.subheader("Masukkan komposisi beton")
c1, c2 = st.columns(2)
values = {}
with c1:
    values["cement"] = st.number_input("Cement (kg/m³)", min_value=0.0, max_value=1000.0, value=300.0, step=1.0)
    values["blast_furnace_slag"] = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, max_value=1000.0, value=100.0, step=1.0)
    values["water"] = st.number_input("Water (kg/m³)", min_value=0.0, max_value=500.0, value=180.0, step=1.0)
with c2:
    values["superplasticizer"] = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, max_value=100.0, value=8.0, step=0.5)
    values["age"] = st.number_input("Age (hari)", min_value=1, max_value=1000, value=28, step=1)

if st.button("Prediksi Kuat Tekan", type="primary"):
    errors = []
    for feature in FEATURES:
        low, high = RANGES[feature]
        val = float(values[feature])
        if not np.isfinite(val):
            errors.append(f"{LABELS[feature]} harus berupa angka valid.")
        elif val < low or val > high:
            errors.append(f"{LABELS[feature]} di luar rentang dataset ({low}–{high}).")
    if all(float(values[f]) == 0 for f in FEATURES):
        errors.append("Seluruh input tidak boleh bernilai nol.")
    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            input_df = pd.DataFrame([{f: values[f] for f in FEATURES}], columns=FEATURES)
            result = float(model.predict(input_df)[0])
            if not np.isfinite(result):
                raise ValueError("Model menghasilkan nilai prediksi tidak valid.")
            st.success("Prediksi berhasil dilakukan.")
            st.metric("Estimasi kuat tekan beton", f"{result:.2f} MPa")
            st.caption("Hasil merupakan estimasi model, bukan pengganti pengujian laboratorium.")
        except Exception as e:
            st.error(f"Prediksi gagal. Periksa input dan kesesuaian model. Detail: {e}")

st.divider()
st.subheader("Informasi model")
st.write("- Algoritma: Regresi Linear Berganda")
st.write("- Preprocessing: StandardScaler dalam Pipeline")
st.write("- Dataset: Concrete Compressive Strength (UCI)")
st.write("- Fitur: 5 atribut numerik; target: strength (MPa)")
st.write("- Pembagian evaluasi: 80% data latih dan 20% data uji; random_state=42")
st.write("- Library utama: scikit-learn, pandas, numpy, joblib, Streamlit")
st.subheader("Evaluasi model")
st.write("MAE: 8.49 MPa | RMSE: 10.55 MPa | R²: 0.5680")
if data is not None:
    st.write(f"Jumlah baris dataset: {len(data)}")
    st.bar_chart(data[["cement", "blast_furnace_slag", "water", "superplasticizer", "age"]].describe().loc[["mean"]].T)
