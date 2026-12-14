# =============================================================
#  UAS PRAKTIKUM MACHINE LEARNING - ANTARMUKA (STREAMLIT)
#  File    : app_streamlit.py
#  Kelompok: 5 (TI-C5) - Muhammad Irfan Nuha (434241079)
#                        Bunga Lala Sal Sabila (434241066)
#  Fungsi  : deteksi kejang epilepsi dari sinyal EEG memakai
#            model 1D-CNN terbaik dari 6 skenario
#  Jalankan: streamlit run app_streamlit.py
# =============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
FITUR = [f"X{i}" for i in range(1, 179)]

st.set_page_config(page_title="Deteksi Kejang EEG", page_icon=":brain:", layout="wide")


# 1. Muat model terbaik, scaler, selektor chi-square, dan metadata
@st.cache_resource
def muat_model():
    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "model_cnn_eeg.keras"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    selektor = joblib.load(os.path.join(MODEL_DIR, "selektor_chi2.pkl"))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json")))
    model.predict(np.zeros((1, meta["jumlah_fitur"], 1)), verbose=0)   # pemanasan model
    return model, scaler, selektor, meta


@st.cache_data
def muat_contoh():
    return pd.read_csv(os.path.join(BASE_DIR, "data", "contoh_sinyal_uji.csv"))


# 2. Pipeline prediksi: MinMaxScaler -> (Chi-square) -> 1D-CNN
def prediksi(sinyal):
    x = np.clip(scaler.transform(np.asarray(sinyal, dtype="float32")), 0, 1)
    if selektor is not None:
        x = selektor.transform(x)
    t0 = time.perf_counter()
    prob = model.predict(x[..., None], verbose=0).ravel()
    return prob, time.perf_counter() - t0


def gambar_sinyal(s, kejang):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(range(1, 179), s, color="#c0392b" if kejang else "#2471a3", linewidth=1.4)
    ax.set_xlabel("Titik waktu (X1-X178, sekitar 1 detik rekaman)")
    ax.set_ylabel("Amplitudo (µV)")
    ax.grid(alpha=0.3)
    ax.set_xlim(1, 178)
    fig.tight_layout()
    return fig


model, scaler, selektor, meta = muat_model()

# 3. Sidebar: informasi model terbaik
with st.sidebar:
    st.header("Model yang dipakai")
    st.markdown(f"**{meta['skenario']}: {meta['metode']}**")
    st.caption(f"1D-CNN, {meta['jumlah_fitur']} fitur masukan, kernel {meta['kernel']}, "
               f"dropout {meta['dropout']}")
    m = meta["metrik"]
    c1, c2 = st.columns(2)
    c1.metric("Akurasi", f"{m['Akurasi'] * 100:.2f}%")
    c2.metric("AUC", f"{m['AUC']:.4f}")
    c1.metric("Presisi", f"{m['Presisi'] * 100:.2f}%")
    c2.metric("Recall", f"{m['Recall'] * 100:.2f}%")
    st.divider()
    st.subheader("Perbandingan 6 skenario")
    baris = ["| | Metode | Akurasi |", "|---|---|---|"]
    for r in meta["semua_skenario"]:
        tanda = " :star:" if r["Skenario"] == meta["skenario"] else ""
        baris.append(f"| {r['Skenario'].replace('Skenario ', 'S')} | {r['Metode']}{tanda} | "
                     f"{r['Akurasi'] * 100:.2f}% |")
    st.markdown("\n".join(baris))
    st.caption("Kelompok 5 TI-C5 · UAS Praktikum Machine Learning")

# 4. Halaman utama
st.title(":brain: Deteksi Kejang Epilepsi dari Sinyal EEG")
st.write("Masukkan satu potongan sinyal EEG (178 titik, sekitar 1 detik rekaman). Model 1D-CNN akan "
         "menentukan apakah potongan itu direkam **saat kejang** atau **tidak**.")

qp = st.query_params
mode = st.radio("Sumber sinyal", ["Sinyal contoh dari data uji", "Upload file CSV"], horizontal=True,
                index=1 if qp.get("mode") == "upload" else 0)

if mode == "Sinyal contoh dari data uji":
    contoh = muat_contoh()
    pilihan = [f"Sinyal #{i + 1} (label asli: {lab})" for i, lab in enumerate(contoh["label_asli"])]
    awal = min(int(qp.get("sampel", 1)) - 1, len(pilihan) - 1)
    nomor = st.selectbox("Pilih sinyal", range(len(pilihan)), index=awal, format_func=lambda i: pilihan[i])
    sinyal = contoh.loc[nomor, FITUR].values.astype(float)
    prob, dt = prediksi(sinyal[None, :])
    p = float(prob[0])
    kejang = p >= 0.5

    kiri, kanan = st.columns([2.2, 1])
    with kiri:
        st.pyplot(gambar_sinyal(sinyal, kejang))
    with kanan:
        if kejang:
            st.error("### :warning: KEJANG terdeteksi")
        else:
            st.success("### :white_check_mark: Tidak ada kejang")
        st.metric("Probabilitas kejang", f"{p * 100:.2f}%")
        st.progress(p)
        st.write(f"Label asli: **{contoh.loc[nomor, 'label_asli']}**")
        st.caption(f"Waktu prediksi: {dt * 1000:.1f} ms")
    c1, c2, c3 = st.columns(3)
    c1.metric("Amplitudo minimum", f"{sinyal.min():.0f} µV")
    c2.metric("Amplitudo maksimum", f"{sinyal.max():.0f} µV")
    c3.metric("Simpangan baku", f"{sinyal.std():.1f} µV")
else:
    st.write("Format file: satu baris = satu potongan sinyal, dengan kolom **X1 sampai X178**. "
             "Kolom lain (misalnya label) diabaikan.")
    berkas = st.file_uploader("Upload file CSV", type="csv")
    pakai_contoh = st.checkbox("Gunakan file contoh (data/contoh_sinyal_uji.csv)",
                               value=qp.get("mode") == "upload" and berkas is None)
    data = pd.read_csv(berkas) if berkas is not None else (muat_contoh() if pakai_contoh else None)
    if data is not None:
        kurang = [c for c in FITUR if c not in data.columns]
        if kurang:
            st.error(f"Kolom berikut tidak ditemukan: {', '.join(kurang[:5])} ...")
        else:
            prob, dt = prediksi(data[FITUR].values)
            hasil = pd.DataFrame({"No": range(1, len(data) + 1),
                                  "Prediksi": np.where(prob >= 0.5, "Kejang", "Non-kejang"),
                                  "Probabilitas kejang (%)": np.round(prob * 100, 2)})
            if "label_asli" in data.columns:
                hasil["Label asli"] = data["label_asli"].values
                hasil["Benar?"] = np.where(hasil["Prediksi"] == hasil["Label asli"], "Ya", "Tidak")
            c1, c2, c3 = st.columns(3)
            c1.metric("Jumlah sinyal", len(hasil))
            c2.metric("Terdeteksi kejang", int((prob >= 0.5).sum()))
            c3.metric("Waktu prediksi", f"{dt * 1000:.1f} ms")
            st.dataframe(hasil, hide_index=True, use_container_width=True, height=360)
            st.download_button("Download hasil prediksi (CSV)", hasil.to_csv(index=False),
                               "hasil_prediksi_eeg.csv", "text/csv")
