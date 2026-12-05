# Simulator Pertumbuhan Penduduk Indonesia (Metode Euler) - TA-09

Praktikum Pemodelan dan Simulasi | Fadhly Muhammad Fachrezi | NIM 301240001

Aplikasi Streamlit yang membandingkan **data asli penduduk Indonesia 1960-2018** (World Bank via Kaggle)
dengan hasil simulasi **Metode Euler** untuk model Logistik `dP/dt = rP(1 - P/K)` dan pembanding Malthus `dP/dt = rP`.
Euler diimplementasikan manual (loop `for`), tanpa `odeint`/`solve_ivp`.

## Fitur
- Slider `r`, `K`, `h` (step size), r Malthus, dan proyeksi ke depan
- Grafik data asli vs simulasi Euler
- MSE dan RMSE real-time
- Parameter terbaik dicari otomatis (grid search) sebagai nilai awal slider

## Isi Repositori
| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `dataset.csv` | Data Indonesia (kolom `year`, `count`) hasil filter dari Kaggle |
| `requirements.txt` | Daftar library |
| `TA09_Simulasi_Euler_Penduduk_Indonesia.ipynb` | Notebook proses lengkap |

## Cara Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pastikan `dataset.csv` berada satu folder dengan `app.py`.

## Sumber Data
https://www.kaggle.com/datasets/imdevskp/world-population-19602018 (file `population_total_long.csv`, filter `country_name = Indonesia`)
