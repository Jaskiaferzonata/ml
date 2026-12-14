import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Segmen Harga Properti ML", page_icon="🏘️", layout="wide")

base_dir = os.path.dirname(os.path.abspath(__file__))
bundle_path = os.path.join(base_dir, "model_klasifikasi_properti.joblib")
data_path = os.path.join(base_dir, "data.csv")

@st.cache_resource
def load_bundle():
    return joblib.load(bundle_path)

@st.cache_data
def load_reference_data():
    df = pd.read_csv(data_path)
    return df[df["price"] > 0].copy()

st.title("🏘️ Sistem Klasifikasi Segmen Harga Properti Rumah")
st.markdown(
    "Aplikasi Machine Learning berbasis materi perkuliahan (**Decision Tree CART, KNN, Naive Bayes, & SVM RBF Kernel**) "
    "untuk mengklasifikasikan properti rumah ke dalam **Segmen Standar (≤ $465.000)** atau **Segmen Premium (> $465.000)**."
)

if not os.path.exists(bundle_path):
    st.error("File `model_klasifikasi_properti.joblib` belum ditemukan. Jalankan `python train_model.py` terlebih dahulu.")
    st.stop()

bundle = load_bundle()
df_ref = load_reference_data()
all_models = bundle["all_models"]
metrics_df = bundle["metrics_df"]
best_name = bundle["best_model_name"]
threshold_price = bundle["threshold_price"]

# Sidebar: Pilih algoritma materi kuliah yang ingin diuji
st.sidebar.header("⚙️ Pengaturan Model")
model_options = list(all_models.keys())
default_idx = model_options.index(best_name) if best_name in model_options else 0
selected_model_name = st.sidebar.selectbox(
    "Pilih Algoritma Prediksi (Materi Kuliah):",
    options=model_options,
    index=default_idx
)
active_model = all_models[selected_model_name]

st.sidebar.info(
    f"**Model Terbaik (CV F1):** {best_name}\n\n"
    f"**Batas Kelas (Median):** ${threshold_price:,.0f}\n"
    f"- Kelas 0: Standar (≤ ${threshold_price:,.0f})\n"
    f"- Kelas 1: Premium (> ${threshold_price:,.0f})"
)

tab1, tab2 = st.tabs(["🔍 Prediksi Interaktif", "📊 Komparasi Algoritma (Pertemuan 5, 6, 9)"])

with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("1. Spesifikasi Ruangan")
        bedrooms = st.number_input("Jumlah Kamar Tidur", min_value=1, max_value=10, value=3, step=1)
        bathrooms = st.number_input("Jumlah Kamar Mandi", min_value=1, max_value=8, value=2, step=1)
        floors = st.selectbox("Jumlah Lantai", options=[1, 2, 3, 4], index=1)
        condition = st.slider("Kondisi Bangunan (1–5)", min_value=1, max_value=5, value=3)

    with col2:
        st.subheader("2. Luas Area (Sqft)")
        sqft_living = st.number_input("Luas Bangunan Utama (sqft_living)", min_value=300, max_value=15000, value=2100, step=50)
        sqft_lot = st.number_input("Luas Tanah (sqft_lot)", min_value=500, max_value=1000000, value=7500, step=100)
        sqft_basement = st.number_input("Luas Basement (sqft_basement)", min_value=0, max_value=5000, value=0, step=50)
        sqft_above = max(sqft_living - sqft_basement, 0)
        st.caption(f"Luas di atas tanah (sqft_above): **{sqft_above} sqft**")

    with col3:
        st.subheader("3. Lokasi & Riwayat")
        cities = sorted(df_ref["city"].unique().tolist())
        default_city_idx = cities.index("Seattle") if "Seattle" in cities else 0
        city = st.selectbox("Kota (City)", options=cities, index=default_city_idx)

        zips_in_city = sorted(df_ref[df_ref["city"] == city]["statezip"].unique().tolist())
        statezip = st.selectbox("Kode Pos (Statezip)", options=zips_in_city)

        yr_built = st.number_input("Tahun Dibangun", min_value=1900, max_value=2014, value=1990, step=1)
        renovated_opt = st.checkbox("Pernah Direnovasi?")
        waterfront = 1 if st.checkbox("Tepi Perairan (Waterfront)") else 0
        view = st.slider("Kualitas Pemandangan (0–4)", min_value=0, max_value=4, value=0)

    st.divider()

    if st.button("🚀 Klasifikasikan Segmen Properti", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "bedrooms": float(bedrooms),
            "bathrooms": float(bathrooms),
            "sqft_living": int(sqft_living),
            "sqft_lot": int(sqft_lot),
            "floors": float(floors),
            "waterfront": int(waterfront),
            "view": int(view),
            "condition": int(condition),
            "sqft_above": int(sqft_above),
            "sqft_basement": int(sqft_basement),
            "city": city,
            "statezip": statezip,
            "sale_month": 6,
            "sale_dayofweek": 2,
            "house_age": 2014 - int(yr_built),
            "is_renovated": 1 if renovated_opt else 0,
            "basement_ratio": float(sqft_basement) / float(sqft_living) if sqft_living > 0 else 0.0
        }])

        pred_class = int(active_model.predict(input_df)[0])
        proba = active_model.predict_proba(input_df)[0]
        prob_standar, prob_premium = proba[0], proba[1]

        res_c1, res_c2, res_c3 = st.columns(3)
        if pred_class == 1:
            res_c1.success("### SEGMEN PREMIUM (> $465.000)")
        else:
            res_c1.info("### SEGMEN STANDAR (≤ $465.000)")

        res_c2.metric("Probabilitas Segmen Premium", f"{prob_premium:.1%}")
        res_c3.metric("Probabilitas Segmen Standar", f"{prob_standar:.1%}")

        st.subheader("Perbandingan Prediksi Keempat Algoritma pada Input Ini:")
        comp_rows = []
        for m_name, m_est in all_models.items():
            p_c = int(m_est.predict(input_df)[0])
            p_p = m_est.predict_proba(input_df)[0][1]
            comp_rows.append({
                "Algoritma": m_name,
                "Hasil Klasifikasi": "Segmen Premium (> $465k)" if p_c == 1 else "Segmen Standar (≤ $465k)",
                "Probabilitas Premium": f"{p_p:.1%}"
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Evaluasi Komparasi Algoritma (Stratified 5-Fold CV & Test Set)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    c_img1, c_img2 = st.columns(2)
    img1 = os.path.join(base_dir, "assets", "perbandingan_klasifikasi.png")
    img2 = os.path.join(base_dir, "assets", "cm_dan_roc_curve.png")
    if os.path.exists(img1):
        c_img1.image(img1, caption="Perbandingan F1-Score & ROC-AUC", use_container_width=True)
    if os.path.exists(img2):
        c_img2.image(img2, caption="Confusion Matrix SVM & Kurva ROC", use_container_width=True)
