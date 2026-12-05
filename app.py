
"""
TA-09 Praktikum Pemodelan dan Simulasi
Simulator Pertumbuhan Penduduk Indonesia 1960-2017
Metode Euler: Model Logistik dan Malthus
Satuan populasi: juta jiwa
"""

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st


# ==========================================================
# 1. KONFIGURASI HALAMAN
# ==========================================================

st.set_page_config(
    page_title="Simulator Penduduk Indonesia",
    page_icon="📊",
    layout="wide"
)


# ==========================================================
# 2. MODEL PERTUMBUHAN PENDUDUK
# ==========================================================

def f_logistik(t, P, r, K):
    return r * P * (1 - P / K)


def f_malthus(t, P, r):
    return r * P


# ==========================================================
# 3. METODE EULER
# ==========================================================

def euler_method(func, t0, y0, h, durasi, params):

    n_langkah = int(np.ceil(durasi / h - 1e-9))

    t = t0 + h * np.arange(n_langkah + 1)
    y = np.zeros(n_langkah + 1)

    y[0] = y0

    for i in range(n_langkah):
        y[i + 1] = y[i] + h * func(
            t[i], y[i], *params
        )

    return t, y


# ==========================================================
# 4. PERHITUNGAN ERROR
# ==========================================================

def hitung_mse(t_sim, y_sim, t_data, y_data):

    y_prediksi = np.interp(t_data, t_sim, y_sim)

    return float(
        np.mean((y_data - y_prediksi) ** 2)
    )


# ==========================================================
# 5. MEMBACA DATASET
# ==========================================================

@st.cache_data
def load_data():

    df = pd.read_csv("population_total_long.csv")

    df.columns = df.columns.str.strip()

    # Menyesuaikan nama kolom dataset
    aliases = {
        "Entity": "country",
        "Country": "country",
        "Year": "year",
        "Population": "count",
        "Population (historical)": "count"
    }

    df = df.rename(columns=aliases)

    # Memastikan kolom tersedia
    required = ["country", "year", "count"]

    if not all(col in df.columns for col in required):
        raise ValueError(
            f"Kolom dataset tidak sesuai. "
            f"Kolom ditemukan: {list(df.columns)}"
        )

    # Mengambil data Indonesia
    df = df[
        df["country"].astype(str).str.strip() == "Indonesia"
    ].copy()

    # Mengubah tipe data
    df["year"] = pd.to_numeric(
        df["year"], errors="coerce"
    )

    df["count"] = pd.to_numeric(
        df["count"], errors="coerce"
    )

    df = df.dropna(subset=["year", "count"])

    # Mengambil data tahun 1960-2017
    df = df[
        (df["year"] >= 1960) &
        (df["year"] <= 2017)
    ]

    df = df.sort_values("year").reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "Data Indonesia tahun 1960-2017 tidak ditemukan."
        )

    # Mengubah populasi menjadi juta jiwa
    df["pop_juta"] = df["count"] / 1_000_000

    # Waktu dimulai dari tahun 1960
    df["t"] = df["year"] - df["year"].iloc[0]

    return df


# ==========================================================
# 6. ESTIMASI PARAMETER TERBAIK
# ==========================================================

@st.cache_data
def cari_parameter_terbaik(t_data, p_data):

    t_data = np.asarray(t_data)
    p_data = np.asarray(p_data)

    P0 = p_data[0]
    durasi = t_data[-1]

    def grid(r_vals, K_vals):

        best = (np.inf, None, None)

        for K in K_vals:
            for r in r_vals:

                t, y = euler_method(
                    f_logistik,
                    0,
                    P0,
                    1.0,
                    durasi,
                    (r, K)
                )

                mse = hitung_mse(
                    t, y, t_data, p_data
                )

                if mse < best[0]:
                    best = (mse, r, K)

        return best

    # Pencarian parameter kasar
    m, r, K = grid(
        np.linspace(0.005, 0.10, 60),
        np.linspace(p_data.max() * 1.02, 1500, 80)
    )

    # Pencarian parameter lebih detail
    m, r, K = grid(
        np.linspace(max(r - 0.004, 0.001), r + 0.004, 40),
        np.linspace(
            max(K - 40, p_data.max() * 1.01),
            K + 40,
            40
        )
    )

    # Parameter model Malthus
    r_malthus = float(
        np.polyfit(t_data, np.log(p_data), 1)[0]
    )

    return float(r), float(K), r_malthus


# ==========================================================
# 7. TAMPILAN APLIKASI
# ==========================================================

st.title("📊 Simulator Pertumbuhan Penduduk Indonesia")

st.caption(
    "Periode 1960-2017 | Metode Euler | "
    "Model Logistik dan Malthus"
)

# Membaca dataset
try:

    df = load_data()

except FileNotFoundError:

    st.error(
        "File population_total_long.csv tidak ditemukan. "
        "Pastikan file berada satu folder dengan app.py."
    )

    st.stop()

except Exception as e:

    st.error(f"Terjadi kesalahan membaca dataset: {e}")

    st.stop()


# ==========================================================
# 8. DATA AWAL DAN PARAMETER
# ==========================================================

tahun0 = int(df["year"].iloc[0])

P0 = float(df["pop_juta"].iloc[0])

durasi_data = float(df["t"].iloc[-1])

r_opt, K_opt, r_mal_opt = cari_parameter_terbaik(
    df["t"].values,
    df["pop_juta"].values
)


# ==========================================================
# 9. SIDEBAR PARAMETER SIMULASI
# ==========================================================

st.sidebar.header("⚙️ Parameter Simulasi")

model_pilihan = st.sidebar.radio(
    "Pilih Model",
    ["Logistik", "Malthus", "Keduanya"],
    index=2
)

r = st.sidebar.slider(
    "Laju pertumbuhan Logistik (r)",
    0.001,
    0.100,
    float(round(r_opt, 4)),
    0.0005,
    format="%.4f"
)

K = st.sidebar.slider(
    "Kapasitas dukung K (juta jiwa)",
    float(df["pop_juta"].max()),
    1500.0,
    float(round(K_opt, 1)),
    5.0
)

r_mal = st.sidebar.slider(
    "Laju pertumbuhan Malthus (r)",
    0.001,
    0.100,
    float(round(r_mal_opt, 4)),
    0.0005,
    format="%.4f"
)

h = st.sidebar.select_slider(
    "Step Size (h)",
    options=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
    value=1.0
)

proyeksi = st.sidebar.slider(
    "Proyeksi ke depan (tahun)",
    0,
    50,
    0
)

st.sidebar.info(
    f"Populasi awal tahun {tahun0}: "
    f"{P0:.2f} juta jiwa"
)

st.sidebar.write(
    f"Parameter Logistik otomatis: "
    f"r = {r_opt:.4f}, K = {K_opt:.1f}"
)


# ==========================================================
# 10. PROSES SIMULASI
# ==========================================================

durasi_total = durasi_data + proyeksi

t_log, P_log = euler_method(
    f_logistik,
    0,
    P0,
    h,
    durasi_total,
    (r, K)
)

t_mal, P_mal = euler_method(
    f_malthus,
    0,
    P0,
    h,
    durasi_total,
    (r_mal,)
)


# ==========================================================
# 11. PERHITUNGAN MSE DAN RMSE
# ==========================================================

mse_log = hitung_mse(
    t_log,
    P_log,
    df["t"].values,
    df["pop_juta"].values
)

mse_mal = hitung_mse(
    t_mal,
    P_mal,
    df["t"].values,
    df["pop_juta"].values
)

kol = st.columns(4)

kol[0].metric(
    "MSE Logistik",
    f"{mse_log:,.2f}"
)

kol[1].metric(
    "RMSE Logistik",
    f"{np.sqrt(mse_log):,.2f} juta"
)

kol[2].metric(
    "MSE Malthus",
    f"{mse_mal:,.2f}"
)

kol[3].metric(
    "RMSE Malthus",
    f"{np.sqrt(mse_mal):,.2f} juta"
)


# ==========================================================
# 12. GRAFIK PERTUMBUHAN PENDUDUK
# ==========================================================

bagian = [
    pd.DataFrame({
        "Tahun": df["year"],
        "Populasi": df["pop_juta"],
        "Seri": "Data Asli"
    })
]

if model_pilihan in ("Logistik", "Keduanya"):

    bagian.append(
        pd.DataFrame({
            "Tahun": tahun0 + t_log,
            "Populasi": P_log,
            "Seri": f"Euler Logistik (r={r:.4f}, K={K:.0f})"
        })
    )

if model_pilihan in ("Malthus", "Keduanya"):

    bagian.append(
        pd.DataFrame({
            "Tahun": tahun0 + t_mal,
            "Populasi": P_mal,
            "Seri": f"Euler Malthus (r={r_mal:.4f})"
        })
    )

long_df = pd.concat(
    bagian,
    ignore_index=True
)

dasar = alt.Chart(long_df).encode(
    x=alt.X(
        "Tahun:Q",
        axis=alt.Axis(format="d"),
        scale=alt.Scale(zero=False)
    ),

    y=alt.Y(
        "Populasi:Q",
        title="Jumlah Penduduk (juta jiwa)",
        scale=alt.Scale(zero=False)
    ),

    color=alt.Color(
        "Seri:N",
        legend=alt.Legend(
            orient="bottom",
            title=None
        )
    ),

    tooltip=[
        "Seri",
        "Tahun",
        alt.Tooltip(
            "Populasi:Q",
            format=".2f"
        )
    ]
)

garis = dasar.mark_line(
    strokeWidth=2.5
).transform_filter(
    alt.datum.Seri != "Data Asli"
)

titik = dasar.mark_point(
    filled=True,
    size=40
).transform_filter(
    alt.datum.Seri == "Data Asli"
)

grafik = (
    garis + titik
).properties(
    height=450,
    title="Data Asli vs Simulasi Metode Euler"
)

st.altair_chart(
    grafik,
    use_container_width=True
)


# ==========================================================
# 13. TABEL DATA DAN HASIL SIMULASI
# ==========================================================

with st.expander("📋 Lihat Tabel Data vs Simulasi"):

    tabel = pd.DataFrame({

        "Tahun": df["year"],

        "Data Asli (juta)": df["pop_juta"].round(2),

        "Euler Logistik": np.interp(
            df["t"],
            t_log,
            P_log
        ).round(2),

        "Euler Malthus": np.interp(
            df["t"],
            t_mal,
            P_mal
        ).round(2)

    })

    st.dataframe(
        tabel,
        use_container_width=True
    )


# ==========================================================
# 14. HASIL PROYEKSI
# ==========================================================

if proyeksi > 0:

    hasil_log = np.interp(
        durasi_total,
        t_log,
        P_log
    )

    hasil_mal = np.interp(
        durasi_total,
        t_mal,
        P_mal
    )

    st.subheader("🔮 Hasil Proyeksi Penduduk")

    tahun_proyeksi = tahun0 + durasi_total

    c1, c2 = st.columns(2)

    c1.metric(
        f"Proyeksi Logistik {int(tahun_proyeksi)}",
        f"{hasil_log:,.2f} juta jiwa"
    )

    c2.metric(
        f"Proyeksi Malthus {int(tahun_proyeksi)}",
        f"{hasil_mal:,.2f} juta jiwa"
    )

    st.info(
        "Hasil proyeksi merupakan simulasi matematis "
        "berdasarkan model Logistik dan Malthus, "
        "bukan angka prediksi resmi."
    )


# ==========================================================
# 15. INFORMASI APLIKASI
# ==========================================================

st.divider()

st.caption(
    "TA-09 Praktikum Pemodelan dan Simulasi | "
    "Simulator Pertumbuhan Penduduk Indonesia | "
    "Metode Euler"
)
