# Prediksi Kuat Tekan Beton – Tugas Praktikum Modul 10

Aplikasi Streamlit untuk memprediksi kuat tekan beton (`strength`, MPa) dengan Regresi Linear Berganda.

## Dataset
Concrete Compressive Strength, UCI Machine Learning Repository. File yang digunakan dalam pemodelan adalah `concrete_data_5_fitur.csv` (1.030 baris; 5 fitur dan 1 target). Dataset lengkap delapan fitur juga disertakan sebagai `concrete_data_lengkap_8_fitur.csv`.

## Lima fitur input
1. `cement` – semen (kg/m³)
2. `blast_furnace_slag` – terak tanur tinggi (kg/m³)
3. `water` – air (kg/m³)
4. `superplasticizer` – superplasticizer (kg/m³)
5. `age` – umur beton (hari)

Target: `strength` – kuat tekan beton (MPa).

## Model dan evaluasi
Pipeline: `StandardScaler` + `LinearRegression`. Pembagian evaluasi 80:20, `random_state=42`.
- MAE: 8.4883 MPa
- RMSE: 10.5502 MPa
- R²: 0.5680

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

Pastikan `app.py`, `model_concrete_pipeline.pkl`, dan `concrete_data_5_fitur.csv` berada pada direktori yang sama.

## Deployment
Unggah seluruh file proyek ke repository GitHub publik, lalu pilih `app.py` sebagai Main file path pada Streamlit Community Cloud.
