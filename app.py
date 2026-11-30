import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from kmodes.kprototypes import KPrototypes

st.set_page_config(page_title="Telco Customer Segmentation", page_icon="📊", layout="wide")

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]
FEATURES = NUMERIC + CATEGORICAL
REQUIRED = FEATURES + ["customerID"]

st.title("📊 Telco Customer Segmentation Dashboard")
st.caption("Segmentasi pelanggan menggunakan algoritma K-Prototypes | Dataset: Telco Customer Churn")

with st.sidebar:
    st.header("Pengaturan")
    uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"])
    st.caption("Gunakan file WA_Fn-UseC_-Telco-Customer-Churn.csv")
    k_final = st.selectbox("Jumlah cluster final", [3, 2, 4, 5], index=0)
    n_init = st.slider("Jumlah inisialisasi model", 1, 10, 5)
    run = st.button("Jalankan analisis", type="primary", use_container_width=True)

if uploaded is None:
    st.info("Unggah file CSV Telco Customer Churn melalui panel di sebelah kiri untuk memulai dashboard.")
    st.markdown("""
    **Dashboard ini memuat:**
    - Eksplorasi data dan pemeriksaan missing value
    - Elbow method untuk K = 1 sampai 6
    - Clustering K-Prototypes
    - Distribusi dan persentase anggota cluster
    - Prototype serta profil karakteristik setiap cluster
    - Unduhan data yang sudah diberi label cluster
    """)
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"File CSV tidak dapat dibaca: {e}")
    st.stop()

missing_cols = [c for c in REQUIRED if c not in raw.columns]
if missing_cols:
    st.error("Kolom berikut tidak ditemukan: " + ", ".join(missing_cols))
    st.write("Kolom yang tersedia:", list(raw.columns))
    st.stop()

df = raw.copy()
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce"
).fillna(0)

for col in NUMERIC:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df[NUMERIC] = df[NUMERIC].replace([np.inf, -np.inf], np.nan).fillna(0)

work = df[FEATURES].copy()
for col in CATEGORICAL:
    work[col] = work[col].fillna("Unknown").astype(str)

# Standardisasi Z-Score populasi (ddof=0), sesuai notebook
scaled = work.copy()
means, stds = {}, {}
for col in NUMERIC:
    means[col] = scaled[col].mean()
    stds[col] = scaled[col].std(ddof=0)
    if stds[col] == 0 or pd.isna(stds[col]):
        stds[col] = 1.0
    scaled[col] = (scaled[col] - means[col]) / stds[col]

cat_idx = list(range(len(NUMERIC), len(FEATURES)))
mixed = scaled[FEATURES].to_numpy()

# Data overview
st.subheader("1. Eksplorasi Dataset")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah pelanggan", f"{len(df):,}")
m2.metric("Jumlah variabel", len(df.columns))
m3.metric("Variabel clustering", len(FEATURES))
m4.metric("Nilai TotalCharges = 0", f"{(df['TotalCharges'] == 0).sum():,}")

with st.expander("Lihat data awal dan pemeriksaan missing value"):
    st.dataframe(raw.head(10), use_container_width=True)
    miss = raw.isna().sum().rename("Missing Value").to_frame()
    blank_total = (raw["TotalCharges"].astype(str).str.strip() == "").sum()
    st.write(f"Baris TotalCharges kosong/spasi: **{blank_total}**")
    st.dataframe(miss, use_container_width=True)

if not run:
    st.warning("Atur parameter di panel kiri, lalu klik **Jalankan analisis**.")
    st.stop()

if len(df) < k_final:
    st.error("Jumlah baris harus lebih besar atau sama dengan jumlah cluster.")
    st.stop()

with st.spinner("Menghitung elbow method dan membentuk model K-Prototypes..."):
    costs = []
    k_values = list(range(1, 7))
    for k in k_values:
        model_k = KPrototypes(
            n_clusters=k, init="Cao", n_init=1, max_iter=50,
            gamma=0.5, random_state=42
        )
        model_k.fit(mixed, categorical=cat_idx)
        costs.append(float(model_k.cost_))

    model = KPrototypes(
        n_clusters=k_final, init="Cao", n_init=n_init, max_iter=50,
        gamma=0.5, random_state=42
    )
    labels = model.fit_predict(mixed, categorical=cat_idx)

result = df.copy()
result["Cluster"] = labels.astype(int)
counts = result["Cluster"].value_counts().sort_index()
distribution = pd.DataFrame({
    "Cluster": [f"Cluster {i}" for i in counts.index],
    "Jumlah Anggota": counts.values,
    "Persentase (%)": (counts.values / len(result) * 100).round(2)
})

st.subheader("2. Elbow Method")
elbow_df = pd.DataFrame({"Jumlah Cluster (K)": k_values, "Cost": costs})
fig_elbow = px.line(elbow_df, x="Jumlah Cluster (K)", y="Cost", markers=True,
                    title="Elbow Method - K-Prototypes")
fig_elbow.update_layout(height=380)
st.plotly_chart(fig_elbow, use_container_width=True)
st.caption("Notebook awal memilih K = 3 berdasarkan titik siku. Periksa kembali grafik berdasarkan dataset yang diunggah.")

st.subheader("3. Hasil Clustering")
a, b, c = st.columns(3)
a.metric("Jumlah cluster", k_final)
b.metric("Jumlah inisialisasi", n_init)
c.metric("Cost akhir", f"{model.cost_:,.2f}")

left, right = st.columns(2)
with left:
    fig_bar = px.bar(distribution, x="Cluster", y="Jumlah Anggota",
                     text="Jumlah Anggota", title="Jumlah Pelanggan per Cluster")
    st.plotly_chart(fig_bar, use_container_width=True)
with right:
    fig_pie = px.pie(distribution, names="Cluster", values="Jumlah Anggota",
                     hole=0.35, title="Persentase Anggota Cluster")
    st.plotly_chart(fig_pie, use_container_width=True)
st.dataframe(distribution.set_index("Cluster"), use_container_width=True)

st.subheader("4. Prototype Final")
centroids = pd.DataFrame(model.cluster_centroids_, columns=FEATURES)
centroids.index = [f"Cluster {i}" for i in range(k_final)]
st.dataframe(centroids, use_container_width=True)

st.subheader("5. Profil Karakteristik Cluster")
st.caption("Untuk variabel numerik, nilai prototype merupakan Z-Score. Nilai kategorik menunjukkan kategori dominan/prototype hasil K-Prototypes.")
for i in range(k_final):
    with st.expander(f"Cluster {i} — {counts.get(i, 0):,} pelanggan ({counts.get(i, 0)/len(result)*100:.2f}%)"):
        sub = result[result["Cluster"] == i]
        num_profile = sub[NUMERIC].mean().to_frame("Rata-rata aktual")
        st.markdown("**Rata-rata variabel numerik (skala asli)**")
        st.dataframe(num_profile, use_container_width=True)
        cat_profile = []
        for col in CATEGORICAL:
            mode_vals = sub[col].mode(dropna=False)
            cat_profile.append({"Variabel": col, "Kategori terbanyak": str(mode_vals.iloc[0]) if len(mode_vals) else "-"})
        st.markdown("**Kategori terbanyak**")
        st.dataframe(pd.DataFrame(cat_profile).set_index("Variabel"), use_container_width=True)

st.subheader("6. Data Hasil Clustering")
st.dataframe(result.head(100), use_container_width=True)
csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "⬇️ Unduh data hasil clustering (CSV)",
    data=csv_bytes,
    file_name="telco_customer_churn_clustered.csv",
    mime="text/csv"
)
