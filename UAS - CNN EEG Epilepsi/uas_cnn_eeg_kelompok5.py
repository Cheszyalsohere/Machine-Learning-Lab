# =============================================================
#  UAS PRAKTIKUM MACHINE LEARNING - BAGIAN II (CNN)
#  File    : uas_cnn_eeg_kelompok5.py
#  Kelompok: 5 (TI-C5) - Muhammad Irfan Nuha (434241079)
#                        Bunga Lala Sal Sabila (434241066)
#  Kasus   : Deteksi kejang epilepsi dari sinyal EEG
#  Dataset : Epileptic Seizure Recognition (11.500 potongan EEG,
#            178 titik sinyal per potongan)
#            https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
#  Metode  : 1D-CNN + Chi-square + SMOTE + Random Under-Sampling
# =============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"        # sembunyikan log internal TensorFlow
import json
import time
import warnings
warnings.filterwarnings("ignore")

# 1. Import library
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

tf.config.experimental.enable_op_determinism()   # agar hasil training bisa diulang

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE_DIR, "data", "epileptic_seizure_recognition.csv")
OUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
KELAS = ["Non-kejang", "Kejang"]
SEED = 42


def judul(teks):
    print("\n" + "=" * 66)
    print(f"  {teks}")
    print("=" * 66)


def simpan_dan_tampilkan(nama_file):
    plt.savefig(os.path.join(OUT_DIR, nama_file), dpi=110, bbox_inches="tight")
    plt.show()
    plt.close()


# 2. Load dataset
judul("2. LOAD DATASET")
df = pd.read_csv(DATA)
print(f"Ukuran data : {df.shape[0]} baris x {df.shape[1]} kolom")
print(f"Kolom       : {df.columns[0]}, {df.columns[1]} ... {df.columns[-2]}, {df.columns[-1]}")
print(df.iloc[:5, [0, 1, 2, 3, -2, -1]].to_string())
print("\nKelas asli (y):")
print(df["y"].value_counts().sort_index().to_string())

# kelas 1 = rekaman saat kejang, kelas 2-5 = rekaman tanpa kejang
df = df.drop(columns=["Unnamed"])
df["target"] = (df["y"] == 1).astype(int)
df = df.drop(columns=["y"])
FITUR = [c for c in df.columns if c != "target"]
print(f"\nTarget biner : 1 = Kejang, 0 = Non-kejang")
print(df["target"].value_counts().rename(index={0: "Non-kejang (0)", 1: "Kejang (1)"}).to_string())
print(f"Rasio kelas  : {df['target'].mean() * 100:.1f}% kejang (data tidak seimbang)")

# contoh sinyal EEG per kelas
plt.figure(figsize=(12, 4))
for i, (lab, warna) in enumerate([(0, "tab:blue"), (1, "tab:red")]):
    plt.subplot(1, 2, i + 1)
    contoh = df[df["target"] == lab][FITUR].iloc[:3].values
    for s in contoh:
        plt.plot(s, color=warna, alpha=0.7, linewidth=1)
    plt.title(f"Contoh sinyal EEG - {KELAS[lab]}")
    plt.xlabel("Titik waktu (X1-X178)")
    plt.ylabel("Amplitudo (uV)")
plt.tight_layout()
simpan_dan_tampilkan("uas_1_contoh_sinyal.png")

# 3. Pre-processing: cek missing value dan duplikat
judul("3. PRE-PROCESSING: CEK MISSING VALUE")
n_missing = int(df.isna().sum().sum())
n_duplikat = int(df.duplicated().sum())
print(f"Total missing value : {n_missing}")
print(f"Baris duplikat      : {n_duplikat}")
print(f"Tipe data fitur     : {df[FITUR].dtypes.unique().tolist()}")
print(f"Rentang amplitudo   : {df[FITUR].values.min()} s/d {df[FITUR].values.max()}")

X = df[FITUR].values.astype("float32")
y = df["target"].values

# 4. Split data 80% training : 20% testing
judul("4. SPLIT DATA 80:20")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
# 10% dari data training disisihkan sebagai validasi (EarlyStopping & tuning)
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=SEED)
print(f"Training : {len(X_train)} data ({y_train.mean() * 100:.1f}% kejang)")
print(f"  - fit      : {len(X_fit)} data")
print(f"  - validasi : {len(X_val)} data")
print(f"Testing  : {len(X_test)} data ({y_test.mean() * 100:.1f}% kejang)")

# 5. Normalisasi MinMaxScaler (fit hanya di data training)
judul("5. NORMALISASI MINMAXSCALER")
scaler = MinMaxScaler()
scaler.fit(X_fit)
X_fit_s = scaler.transform(X_fit)
X_val_s = np.clip(scaler.transform(X_val), 0, 1)     # chi-square butuh nilai >= 0
X_test_s = np.clip(scaler.transform(X_test), 0, 1)
print(f"Sebelum : min {X_fit.min():.0f}, max {X_fit.max():.0f}")
print(f"Sesudah : min {X_fit_s.min():.2f}, max {X_fit_s.max():.2f}")
print("Contoh 5 titik pertama (data fit ke-1):")
print(f"  asli   : {np.round(X_fit[0, :5], 0)}")
print(f"  scaled : {np.round(X_fit_s[0, :5], 4)}")


# 6. Arsitektur 1D-CNN
def bangun_cnn(n_fitur, kernel=5, dropout=0.3, lr=1e-3):
    tf.keras.utils.set_random_seed(SEED)
    masukan = layers.Input(shape=(n_fitur, 1), name="sinyal_eeg")
    x = masukan
    for filter_ in [32, 64, 128]:                     # 3 blok konvolusi
        x = layers.Conv1D(filter_, kernel, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    keluaran = layers.Dense(1, activation="sigmoid", name="prob_kejang")(x)
    model = models.Model(masukan, keluaran, name="CNN1D_EEG")
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model


def latih(model, Xa, ya, Xv, yv, epochs=60):
    # EarlyStopping baru memantau setelah epoch 5 karena statistik BatchNorm belum stabil di awal
    cb = [callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True,
                                  start_from_epoch=5),
          callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5)]
    t0 = time.perf_counter()
    h = model.fit(Xa[..., None], ya, validation_data=(Xv[..., None], yv),
                  epochs=epochs, batch_size=64, callbacks=cb, verbose=0)
    return h, time.perf_counter() - t0


judul("6. ARSITEKTUR 1D-CNN")
bangun_cnn(len(FITUR)).summary()

# 7. Hyperparameter tuning (data validasi, tanpa menyentuh data testing)
judul("7. HYPERPARAMETER TUNING")
print("a) Ukuran kernel dan dropout (178 fitur, tanpa resampling)")
hasil_tuning = []
for kernel in [3, 5, 7]:
    for dropout in [0.3, 0.5]:
        m = bangun_cnn(len(FITUR), kernel, dropout)
        h, t = latih(m, X_fit_s, y_fit, X_val_s, y_val, epochs=40)
        p = m.predict(X_val_s[..., None], verbose=0).ravel()
        acc = accuracy_score(y_val, p >= 0.5)
        auc = roc_auc_score(y_val, p)
        hasil_tuning.append({"kernel": kernel, "dropout": dropout, "epoch": len(h.history["loss"]),
                             "val_akurasi": acc, "val_auc": auc, "waktu_s": t})
        print(f"   kernel={kernel} dropout={dropout} -> val_akurasi {acc:.4f}, "
              f"val_AUC {auc:.4f}, {len(h.history['loss'])} epoch, {t:.1f} s")
tuning = pd.DataFrame(hasil_tuning).sort_values(["val_akurasi", "val_auc"], ascending=False)
KERNEL, DROPOUT = int(tuning.iloc[0]["kernel"]), float(tuning.iloc[0]["dropout"])
print(f"   => terbaik: kernel={KERNEL}, dropout={DROPOUT}")
tuning.to_csv(os.path.join(OUT_DIR, "hasil_tuning_cnn.csv"), index=False)

# 8. Seleksi fitur Chi-square
judul("8. SELEKSI FITUR CHI-SQUARE")
skor_chi, p_chi = chi2(X_fit_s, y_fit)
urut = np.argsort(skor_chi)[::-1]
print("10 titik sinyal dengan skor chi-square tertinggi:")
for i in urut[:10]:
    print(f"   {FITUR[i]:>5} : skor {skor_chi[i]:7.2f}  (p-value {p_chi[i]:.2e})")
print(f"Skor terendah : {FITUR[urut[-1]]} = {skor_chi[urut[-1]]:.2f}")

plt.figure(figsize=(12, 3.6))
plt.bar(range(1, len(FITUR) + 1), skor_chi, color="tab:purple")
plt.xlabel("Titik waktu (X1-X178)")
plt.ylabel("Skor chi-square")
plt.title("Skor chi-square tiap titik sinyal EEG")
plt.xlim(0, len(FITUR) + 1)
simpan_dan_tampilkan("uas_2_skor_chi_square.png")

print("\nb) Tuning jumlah fitur k (kernel & dropout terbaik)")
hasil_k = []
for k in [45, 89, 134]:
    sel = SelectKBest(chi2, k=k).fit(X_fit_s, y_fit)
    m = bangun_cnn(k, KERNEL, DROPOUT)
    h, t = latih(m, sel.transform(X_fit_s), y_fit, sel.transform(X_val_s), y_val, epochs=40)
    p = m.predict(sel.transform(X_val_s)[..., None], verbose=0).ravel()
    acc, auc = accuracy_score(y_val, p >= 0.5), roc_auc_score(y_val, p)
    hasil_k.append({"k": k, "val_akurasi": acc, "val_auc": auc, "waktu_s": t})
    print(f"   k={k:>3} fitur -> val_akurasi {acc:.4f}, val_AUC {auc:.4f}, {t:.1f} s")
tuning_k = pd.DataFrame(hasil_k).sort_values(["val_akurasi", "val_auc"], ascending=False)
K_TERBAIK = int(tuning_k.iloc[0]["k"])
print(f"   => terbaik: k={K_TERBAIK} fitur dari {len(FITUR)}")
tuning_k.to_csv(os.path.join(OUT_DIR, "hasil_tuning_k.csv"), index=False)

selektor = SelectKBest(chi2, k=K_TERBAIK).fit(X_fit_s, y_fit)
FITUR_TERPILIH = [FITUR[i] for i in selektor.get_support(indices=True)]
print(f"Fitur terpilih ({K_TERBAIK}) : {', '.join(FITUR_TERPILIH[:8])}, ...")

# 9. Penanganan imbalanced data: SMOTE dan Random Under-Sampling
judul("9. PENANGANAN IMBALANCED DATA")


def resample(nama, Xa, ya):
    if nama == "SMOTE":
        return SMOTE(random_state=SEED).fit_resample(Xa, ya)
    if nama == "RUS":
        return RandomUnderSampler(random_state=SEED).fit_resample(Xa, ya)
    return Xa, ya


for nama in ["Tanpa resampling", "SMOTE", "RUS"]:
    _, yr = resample(nama, X_fit_s, y_fit)
    print(f"{nama:<17}: Non-kejang {np.sum(yr == 0):>5} | Kejang {np.sum(yr == 1):>5} | total {len(yr)}")

# 10. Training dan testing 6 skenario
judul("10. TRAINING & TESTING 6 SKENARIO")
SKENARIO = [
    ("Skenario 1", "Baseline", False, None),
    ("Skenario 2", "Chi-square", True, None),
    ("Skenario 3", "SMOTE", False, "SMOTE"),
    ("Skenario 4", "RUS", False, "RUS"),
    ("Skenario 5", "Chi-square + SMOTE", True, "SMOTE"),
    ("Skenario 6", "Chi-square + RUS", True, "RUS"),
]
hasil, prob_uji, riwayat, model_skenario = [], {}, {}, {}
for kode, nama, pakai_chi, metode in SKENARIO:
    Xa, Xv, Xt = X_fit_s, X_val_s, X_test_s
    if pakai_chi:
        Xa, Xv, Xt = selektor.transform(Xa), selektor.transform(Xv), selektor.transform(Xt)
    t0 = time.perf_counter()
    Xa, ya = resample(metode, Xa, y_fit)
    t_resample = time.perf_counter() - t0

    model = bangun_cnn(Xa.shape[1], KERNEL, DROPOUT)
    h, t_fit = latih(model, Xa, ya, Xv, y_val)
    t_train = t_resample + t_fit

    t0 = time.perf_counter()
    p = model.predict(Xt[..., None], batch_size=256, verbose=0).ravel()
    t_test = time.perf_counter() - t0
    pred = (p >= 0.5).astype(int)

    r = {"Skenario": kode, "Metode": nama, "Fitur": Xa.shape[1], "Data latih": len(ya),
         "Akurasi": accuracy_score(y_test, pred), "Presisi": precision_score(y_test, pred),
         "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
         "AUC": roc_auc_score(y_test, p), "Epoch": len(h.history["loss"]),
         "Waktu training (s)": t_train, "Waktu testing (s)": t_test}
    hasil.append(r)
    prob_uji[kode], riwayat[kode], model_skenario[kode] = p, h.history, model
    print(f"{kode} ({nama})")
    print(f"   fitur {r['Fitur']}, data latih {r['Data latih']}, {r['Epoch']} epoch")
    print(f"   akurasi {r['Akurasi']:.4f} | presisi {r['Presisi']:.4f} | recall {r['Recall']:.4f} "
          f"| AUC {r['AUC']:.4f}")
    print(f"   waktu training {t_train:.2f} s | waktu testing {t_test:.3f} s")

# 11. Tabel perbandingan skenario
judul("11. PERBANDINGAN SKENARIO 1-6")
tabel = pd.DataFrame(hasil)
tabel["Skor rata-rata"] = tabel[["Akurasi", "Presisi", "Recall", "AUC"]].mean(axis=1)
tabel.to_csv(os.path.join(OUT_DIR, "perbandingan_skenario.csv"), index=False)
tampil = tabel[["Skenario", "Metode", "Akurasi", "Presisi", "Recall", "AUC",
                "Waktu training (s)", "Waktu testing (s)"]].copy()
tampil.columns = ["Skenario", "Metode", "Akurasi", "Presisi", "Recall", "AUC", "Train(s)", "Test(s)"]
print(tampil.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
terbaik = tabel.sort_values(["Skor rata-rata", "AUC"], ascending=False).iloc[0]
print(f"\nModel terbaik (rata-rata akurasi, presisi, recall, AUC tertinggi):")
print(f"   {terbaik['Skenario']} - {terbaik['Metode']} (skor {terbaik['Skor rata-rata']:.4f})")

# grafik perbandingan metrik dan waktu
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
tabel.set_index("Skenario")[["Akurasi", "Presisi", "Recall", "AUC"]].plot.bar(ax=ax[0], rot=0, width=0.8)
ax[0].set_ylim(np.floor(tabel[["Akurasi", "Presisi", "Recall", "AUC"]].values.min() * 20) / 20 - 0.02, 1.0)
ax[0].set_title("Metrik evaluasi per skenario")
ax[0].legend(loc="lower right", fontsize=8)
tabel.set_index("Skenario")[["Waktu training (s)"]].plot.bar(ax=ax[1], rot=0, color="tab:orange", legend=False)
ax[1].set_title("Waktu training per skenario (detik)")
plt.tight_layout()
simpan_dan_tampilkan("uas_3_perbandingan.png")

# kurva ROC
plt.figure(figsize=(6.5, 5))
for kode, nama, _, _ in SKENARIO:
    fpr, tpr, _ = roc_curve(y_test, prob_uji[kode])
    plt.plot(fpr, tpr, label=f"{kode} ({nama}) AUC={roc_auc_score(y_test, prob_uji[kode]):.4f}")
plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Kurva ROC data uji")
plt.legend(fontsize=7.5, loc="lower right")
simpan_dan_tampilkan("uas_4_roc.png")

# confusion matrix tiap skenario
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
for a, (kode, nama, _, _) in zip(ax.ravel(), SKENARIO):
    cm = confusion_matrix(y_test, (prob_uji[kode] >= 0.5).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=KELAS, yticklabels=KELAS)
    a.set_title(f"{kode}: {nama}", fontsize=10)
    a.set_xlabel("Prediksi")
    a.set_ylabel("Aktual")
plt.tight_layout()
simpan_dan_tampilkan("uas_5_confusion_matrix.png")

# kurva loss validasi
plt.figure(figsize=(12, 4))
for i, m in enumerate(["loss", "val_loss"]):
    plt.subplot(1, 2, i + 1)
    for kode, nama, _, _ in SKENARIO:
        plt.plot(range(1, len(riwayat[kode][m]) + 1), riwayat[kode][m], label=f"{kode}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss training" if m == "loss" else "Loss validasi")
    plt.legend(fontsize=8)
plt.tight_layout()
simpan_dan_tampilkan("uas_6_kurva_loss.png")

# 12. Simpan model terbaik untuk antarmuka Streamlit
judul("12. SIMPAN MODEL TERBAIK")
kode_terbaik = terbaik["Skenario"]
pakai_chi = next(s[2] for s in SKENARIO if s[0] == kode_terbaik)
model_skenario[kode_terbaik].save(os.path.join(MODEL_DIR, "model_cnn_eeg.keras"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(selektor if pakai_chi else None, os.path.join(MODEL_DIR, "selektor_chi2.pkl"))
meta = {"skenario": kode_terbaik, "metode": terbaik["Metode"], "pakai_chi_square": bool(pakai_chi),
        "jumlah_fitur": int(terbaik["Fitur"]), "kernel": KERNEL, "dropout": DROPOUT,
        "metrik": {k: round(float(terbaik[k]), 4) for k in ["Akurasi", "Presisi", "Recall", "F1", "AUC"]},
        "semua_skenario": tabel.round(4).to_dict(orient="records")}
json.dump(meta, open(os.path.join(MODEL_DIR, "meta.json"), "w"), indent=2)

# contoh sinyal data uji untuk dicoba di antarmuka
idx = np.r_[np.where(y_test == 1)[0][:10], np.where(y_test == 0)[0][:10]]
contoh = pd.DataFrame(X_test[idx].astype(int), columns=FITUR)
contoh.insert(0, "label_asli", [KELAS[v] for v in y_test[idx]])
contoh.to_csv(os.path.join(BASE_DIR, "data", "contoh_sinyal_uji.csv"), index=False)
for f in sorted(os.listdir(MODEL_DIR)):
    print(f"   model/{f:<22} {os.path.getsize(os.path.join(MODEL_DIR, f)) / 1024:8.1f} KB")
print(f"   data/contoh_sinyal_uji.csv     {len(contoh)} sinyal contoh")
