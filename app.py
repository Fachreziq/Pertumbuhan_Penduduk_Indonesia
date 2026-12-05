"""
TA-09 Praktikum Pemodelan dan Simulasi
Simulator Pertumbuhan Penduduk Indonesia 1960-2017 dengan Metode Euler
Model: Logistik  dP/dt = r*P*(1 - P/K)   dan pembanding Malthus  dP/dt = r*P
Satuan populasi: juta jiwa. Satuan waktu: tahun sejak 1960.
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Simulator Penduduk Indonesia (Euler)", layout="wide")


# ----------------------------------------------------------------------
# 1. MODEL (fungsi slope f(t, y) = dy/dt)
# ----------------------------------------------------------------------
def f_logistik(t, P, r, K):
    """dP/dt = r * P * (1 - P/K)"""
    return r * P * (1 - P / K)


def f_malthus(t, P, r):
    """dP/dt = r * P"""
    return r * P


# ----------------------------------------------------------------------
# 2. METODE EULER (murni, tanpa library solver ODE)
# ----------------------------------------------------------------------
def euler_method(func, t0, y0, h, durasi, params):
    """
    Input : func   = fungsi slope f(t, y, *params)
            t0     = waktu awal
            y0     = nilai awal
            h      = step size
            durasi = lama simulasi (tahun)
            params = tuple parameter model
    Proses: y_{n+1} = y_n + h * f(t_n, y_n)
    Output: array waktu dan array hasil prediksi
    """
    n_langkah = int(np.ceil(durasi / h - 1e-9))
    t = t0 + h * np.arange(n_langkah + 1)
    y = np.zeros(n_langkah + 1)
    y[0] = y0
    for i in range(n_langkah):
        y[i + 1] = y[i] + h * func(t[i], y[i], *params)
    return t, y


# ----------------------------------------------------------------------
# 3. METRIK ERROR
# ----------------------------------------------------------------------
def hitung_mse(t_sim, y_sim, t_data, y_data):
    """MSE antara data asli dan simulasi pada tahun-tahun data
    (simulasi diinterpolasi linear bila h != 1)."""
    y_pada_data = np.interp(t_data, t_sim, y_sim)
    return float(np.mean((y_data - y_pada_data) ** 2))


# ----------------------------------------------------------------------
# 4. LOAD DATA
# ----------------------------------------------------------------------
def cari_file_csv():
    """Cari dataset di folder app.py (nama bebas, huruf besar/kecil tidak masalah)."""
    folder = Path(__file__).resolve().parent
    csvs = sorted(folder.glob("*.csv")) + sorted(folder.glob("*.CSV"))
    for kunci in ("dataset", "population", "penduduk"):
        for f in csvs:
            if kunci in f.name.lower():
                return f
    return csvs[0] if csvs else None


@st.cache_data
def load_data(path="dataset.csv"):
    """Baca dataset dengan toleran terhadap nama kolom (huruf besar/kecil, spasi)
    dan otomatis memfilter Indonesia bila ada kolom negara."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    kolom_negara = [c for c in ("country_name", "country", "negara") if c in df.columns]
    if kolom_negara:
        df = df[df[kolom_negara[0]].astype(str).str.strip().str.lower() == "indonesia"]

    if not {"year", "count"}.issubset(df.columns):
        raise ValueError(f"Kolom year/count tidak ditemukan. Kolom di file: {list(df.columns)}")

    df = df[["year", "count"]].apply(pd.to_numeric, errors="coerce").dropna()
    if df.empty:
        raise ValueError("Data Indonesia tidak ditemukan di dataset.csv")
    df = df.sort_values("year").reset_index(drop=True)
    df["pop_juta"] = df["count"] / 1e6
    df["t"] = df["year"] - df["year"].iloc[0]
    return df


# ----------------------------------------------------------------------
# 5. ESTIMASI PARAMETER AWAL (grid search sederhana, meminimalkan MSE)
# ----------------------------------------------------------------------
@st.cache_data
def cari_parameter_terbaik(t_data, p_data):
    t_data = np.asarray(t_data)
    p_data = np.asarray(p_data)
    P0, durasi = p_data[0], t_data[-1]

    def grid(r_vals, K_vals):
        best = (np.inf, None, None)
        for K in K_vals:
            for r in r_vals:
                t, y = euler_method(f_logistik, 0, P0, 1.0, durasi, (r, K))
                m = hitung_mse(t, y, t_data, p_data)
                if m < best[0]:
                    best = (m, r, K)
        return best

    # tahap kasar
    m, r, K = grid(np.linspace(0.005, 0.10, 60), np.linspace(p_data.max() * 1.02, 1500, 80))
    # tahap halus di sekitar hasil kasar
    m, r, K = grid(np.linspace(max(r - 0.004, 0.001), r + 0.004, 40),
                   np.linspace(max(K - 40, p_data.max() * 1.01), K + 40, 40))

    # Malthus: r dari regresi linear ln(P) terhadap t
    r_malthus = float(np.polyfit(t_data, np.log(p_data), 1)[0])
    return float(r), float(K), r_malthus


# ----------------------------------------------------------------------
# 6. ANTARMUKA STREAMLIT
# ----------------------------------------------------------------------
st.title("Simulator Pertumbuhan Penduduk Indonesia (1960-2017)")
st.caption("Metode Euler untuk model Logistik dan Malthus | Praktikum Pemodelan dan Simulasi - TA-09")

file_data = cari_file_csv()
if file_data is None:
    st.warning("dataset.csv tidak ditemukan di folder aplikasi. Unggah file CSV data Indonesia "
               "(kolom: year, count) di bawah ini, atau tambahkan dataset.csv ke root repositori GitHub.")
    file_data = st.file_uploader("Unggah dataset (CSV)", type="csv")
    if file_data is None:
        folder = Path(__file__).resolve().parent
        st.caption("File yang terlihat di folder aplikasi: " + ", ".join(sorted(p.name for p in folder.iterdir())))
        st.stop()

try:
    df = load_data(file_data)
except ValueError as e:
    st.error(f"Dataset tidak bisa dibaca: {e}")
    st.stop()

tahun0 = int(df["year"].iloc[0])
P0 = float(df["pop_juta"].iloc[0])
durasi_data = float(df["t"].iloc[-1])
r_opt, K_opt, r_mal_opt = cari_parameter_terbaik(df["t"].values, df["pop_juta"].values)

# ---- Sidebar: input parameter ----
st.sidebar.header("Parameter Simulasi")
model_pilihan = st.sidebar.radio("Model", ["Logistik", "Malthus", "Keduanya"], index=2)
r = st.sidebar.slider("Laju pertumbuhan r (per tahun)", 0.001, 0.100,
                      float(round(r_opt, 4)), 0.0005, format="%.4f")
K = st.sidebar.slider("Kapasitas dukung K (juta jiwa)", float(df["pop_juta"].max()),
                      1500.0, float(round(K_opt, 1)), 5.0)
r_mal = st.sidebar.slider("Laju Malthus r (per tahun)", 0.001, 0.100,
                          float(round(r_mal_opt, 4)), 0.0005, format="%.4f")
h = st.sidebar.select_slider("Step size h (tahun)", options=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0], value=1.0)
proyeksi = st.sidebar.slider("Proyeksi ke depan (tahun setelah data)", 0, 50, 0)
st.sidebar.info(f"Nilai awal P0 (tahun {tahun0}) = {P0:.2f} juta jiwa, diambil dari data.")
st.sidebar.write(f"Parameter terbaik otomatis (Logistik, h=1): r = {r_opt:.4f}, K = {K_opt:.1f}")

# ---- Simulasi ----
durasi_total = durasi_data + proyeksi
t_log, P_log = euler_method(f_logistik, 0, P0, h, durasi_total, (r, K))
t_mal, P_mal = euler_method(f_malthus, 0, P0, h, durasi_total, (r_mal,))

# ---- Metrik error (real-time) ----
mse_log = hitung_mse(t_log, P_log, df["t"].values, df["pop_juta"].values)
mse_mal = hitung_mse(t_mal, P_mal, df["t"].values, df["pop_juta"].values)

kol = st.columns(4)
kol[0].metric("MSE Logistik", f"{mse_log:,.2f}")
kol[1].metric("RMSE Logistik", f"{np.sqrt(mse_log):,.2f} juta")
kol[2].metric("MSE Malthus", f"{mse_mal:,.2f}")
kol[3].metric("RMSE Malthus", f"{np.sqrt(mse_mal):,.2f} juta")

# ---- Grafik: data asli vs simulasi Euler (Altair, sudah termasuk dalam Streamlit) ----
bagian = [pd.DataFrame({"Tahun": df["year"], "Populasi": df["pop_juta"], "Seri": "Data asli"})]
if model_pilihan in ("Logistik", "Keduanya"):
    bagian.append(pd.DataFrame({"Tahun": tahun0 + t_log, "Populasi": P_log,
                                "Seri": f"Euler Logistik (r={r:.4f}, K={K:.0f}, h={h})"}))
if model_pilihan in ("Malthus", "Keduanya"):
    bagian.append(pd.DataFrame({"Tahun": tahun0 + t_mal, "Populasi": P_mal,
                                "Seri": f"Euler Malthus (r={r_mal:.4f}, h={h})"}))
long_df = pd.concat(bagian, ignore_index=True)

dasar = alt.Chart(long_df).encode(
    x=alt.X("Tahun:Q", axis=alt.Axis(format="d"), scale=alt.Scale(zero=False)),
    y=alt.Y("Populasi:Q", title="Jumlah penduduk (juta jiwa)", scale=alt.Scale(zero=False)),
    color=alt.Color("Seri:N", legend=alt.Legend(orient="bottom", title=None)),
    tooltip=["Seri", "Tahun", alt.Tooltip("Populasi:Q", format=".2f")],
)
garis = dasar.mark_line(strokeWidth=2.5).transform_filter(alt.datum.Seri != "Data asli")
titik = dasar.mark_point(filled=True, size=40).transform_filter(alt.datum.Seri == "Data asli")
st.altair_chart((garis + titik).properties(height=450, title="Data Asli vs Simulasi Metode Euler - Penduduk Indonesia"))

# ---- Tabel ringkas ----
with st.expander("Lihat tabel data vs simulasi pada tahun data"):
    tabel = pd.DataFrame({
        "Tahun": df["year"],
        "Data (juta)": df["pop_juta"].round(2),
        "Euler Logistik": np.interp(df["t"], t_log, P_log).round(2),
        "Euler Malthus": np.interp(df["t"], t_mal, P_mal).round(2),
    })
    st.dataframe(tabel)

if proyeksi > 0:
    st.info(f"Proyeksi Euler Logistik tahun {int(tahun0 + durasi_total)}: "
            f"{np.interp(durasi_total, t_log, P_log):,.1f} juta jiwa. "
            "Proyeksi hanya ilustrasi model, bukan prediksi resmi.")
