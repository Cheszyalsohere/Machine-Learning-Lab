# =============================================================
#  TUGAS LSTM - MACHINE LEARNING (Pertemuan 13)
#  File    : lstm_kelompok5.py
#  Kelompok: 5 (TI-C5) - Muhammad Irfan Nuha (434241079)
#                        Bunga Lala Sal Sabila (434241066)
#  Dataset : SmSA (IndoNLU) - 12.260 ulasan berbahasa Indonesia
#            berlabel sentimen positive / neutral / negative
#            https://github.com/IndoNLP/indonlu
#  Model   : Embedding -> LSTM (128 unit, return_sequences)
#            -> Global Max Pooling -> Dense -> softmax 3 kelas
# =============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"        # sembunyikan log internal TensorFlow
import re
import time
import warnings
warnings.filterwarnings("ignore")

# 1. Import library
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

tf.keras.utils.set_random_seed(42)               # agar hasil training bisa diulang

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)
KELAS = ["negative", "neutral", "positive"]
MAX_KATA = 10000                                 # ukuran kosakata
PANJANG = 80                                     # panjang sequence (kata)


def judul(teks):
    print("\n" + "=" * 62)
    print(f"  {teks}")
    print("=" * 62)


def simpan_dan_tampilkan(nama_file):
    plt.savefig(os.path.join(OUT_DIR, nama_file), dpi=110, bbox_inches="tight")
    plt.show()
    plt.close()


# 2. Load dataset
judul("2. LOAD DATASET")
bagian = []
for f in ["train_preprocess.tsv", "valid_preprocess.tsv"]:
    bagian.append(pd.read_csv(os.path.join(BASE_DIR, f), sep="\t", header=None,
                              names=["teks", "label"], quoting=3))
df = pd.concat(bagian, ignore_index=True)
print(f"Ukuran data : {df.shape[0]} baris x {df.shape[1]} kolom")
print(df.sample(5, random_state=1).assign(teks=lambda d: d.teks.str[:70]).to_string(index=False))
print("\nDistribusi label:")
for k, n in df["label"].value_counts().items():
    print(f"   {k:<9}: {n:5d} ({n / len(df) * 100:4.1f}%)")

# 3. Preprocessing teks
judul("3. PREPROCESSING TEKS")
print(f">> Missing value : {int(df.isna().sum().sum())} sel")
dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f">> Duplikasi     : {dup} baris dihapus, sisa {len(df)} baris")


def bersihkan(teks):
    teks = teks.lower()
    teks = re.sub(r"(.)\1{2,}", r"\1\1", teks)       # "bagusss" -> "baguss"
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)         # buang tanda baca & simbol
    return re.sub(r"\s+", " ", teks).strip()


df["bersih"] = df["teks"].apply(bersihkan)
print(">> Contoh pembersihan:")
beda = df[df["teks"] != df["bersih"]]
contoh = beda.loc[beda["teks"].str.len().idxmin()]               # contoh terpendek yang berubah
print(f"   sebelum : {contoh['teks']}")
print(f"   sesudah : {contoh['bersih']}")
print(f"   {len(beda)} ulasan berubah setelah dibersihkan")
df["jumlah_kata"] = df["bersih"].str.split().str.len()
print(f">> Panjang ulasan: rata-rata {df['jumlah_kata'].mean():.1f} kata, "
      f"maksimum {df['jumlah_kata'].max()} kata")
print(f"   {(df['jumlah_kata'] <= PANJANG).mean() * 100:.1f}% ulasan <= {PANJANG} kata "
      f"-> panjang sequence = {PANJANG}")
df["y"] = df["label"].map({k: i for i, k in enumerate(KELAS)})   # label encoding

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
df["label"].value_counts().reindex(KELAS).plot(kind="bar", ax=ax[0], color=["#c0504d", "#9e9e9e", "#4f81bd"])
ax[0].set_title("Distribusi label sentimen")
ax[0].set_ylabel("Jumlah ulasan")
ax[0].tick_params(axis="x", rotation=0)
ax[1].hist(df["jumlah_kata"], bins=40, color="#4f81bd")
ax[1].axvline(PANJANG, color="red", ls="--", label=f"panjang sequence = {PANJANG}")
ax[1].set_title("Panjang ulasan (jumlah kata)")
ax[1].set_xlabel("Jumlah kata")
ax[1].legend()
plt.tight_layout()
simpan_dan_tampilkan("lstm_1_eksplorasi.png")

# 4. Split data (training 70%, validasi 15%, testing 15%)
judul("4. SPLIT DATA 70% TRAIN / 15% VALIDASI / 15% TEST")
X_train, X_sisa, y_train, y_sisa = train_test_split(df["bersih"].values, df["y"].values,
                                                    test_size=0.30, random_state=42, stratify=df["y"])
X_val, X_test, y_val, y_test = train_test_split(X_sisa, y_sisa, test_size=0.50, random_state=42, stratify=y_sisa)
print(f"   Training : {len(X_train)} ulasan")
print(f"   Validasi : {len(X_val)} ulasan")
print(f"   Testing  : {len(X_test)} ulasan")

# 5. Tokenisasi dan padding
judul("5. TOKENISASI DAN PADDING")
vektorisasi = layers.TextVectorization(max_tokens=MAX_KATA, output_sequence_length=PANJANG)
vektorisasi.adapt(X_train)                       # kosakata hanya dari data training
kosakata = vektorisasi.get_vocabulary()
print(f"   Ukuran kosakata : {len(kosakata)} kata (0 = padding, 1 = kata tidak dikenal)")
print(f"   10 kata teratas : {[str(k) for k in kosakata[2:12]]}")
contoh_seq = vektorisasi([X_train[0]]).numpy()[0]
print(f"   Contoh teks     : {X_train[0][:60]}...")
print(f"   Hasil sequence  : {contoh_seq[:12]} ... (panjang {len(contoh_seq)})")
X_train_seq = vektorisasi(X_train)
X_val_seq = vektorisasi(X_val)
X_test_seq = vektorisasi(X_test)

bobot = compute_class_weight("balanced", classes=np.arange(3), y=y_train)
bobot_kelas = dict(enumerate(bobot))             # kelas minoritas diberi bobot lebih besar
print("   Bobot kelas     : " + ", ".join(f"{KELAS[i]} {b:.2f}" for i, b in bobot_kelas.items()))

# 6. Bangun arsitektur LSTM
judul("6. ARSITEKTUR LSTM")
model = models.Sequential([
    layers.Input(shape=(PANJANG,), dtype="int64"),
    layers.Embedding(MAX_KATA, 128, mask_zero=True),     # kata -> vektor 128 dimensi
    layers.SpatialDropout1D(0.3),
    layers.LSTM(128, return_sequences=True, dropout=0.2),  # baca ulasan kata demi kata
    layers.GlobalMaxPooling1D(),                         # ambil sinyal terkuat di sepanjang kalimat
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(KELAS), activation="softmax"),      # probabilitas 3 sentimen
], name="lstm_sentimen")
model.summary()

# 7. Compile dan train
judul("7. COMPILE DAN TRAIN")
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
henti = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
mulai = time.time()
history = model.fit(X_train_seq, y_train, validation_data=(X_val_seq, y_val), epochs=20,
                    batch_size=64, class_weight=bobot_kelas, callbacks=[henti], verbose=2)
print(f"\nTraining selesai: {len(history.history['loss'])} epoch, {time.time() - mulai:.0f} detik")
print(f"Bobot terbaik dari epoch {int(np.argmin(history.history['val_loss'])) + 1} dipakai (EarlyStopping)")

plt.figure(figsize=(12, 4))
for i, (m, nama) in enumerate([("accuracy", "Akurasi"), ("loss", "Loss")], 1):
    plt.subplot(1, 2, i)
    plt.plot(range(1, len(history.history[m]) + 1), history.history[m], "o-", label="training")
    plt.plot(range(1, len(history.history[m]) + 1), history.history["val_" + m], "o-", label="validasi")
    plt.xticks(range(1, len(history.history[m]) + 1))
    plt.xlabel("Epoch")
    plt.ylabel(nama)
    plt.title(f"{nama} per epoch")
    plt.legend()
plt.tight_layout()
simpan_dan_tampilkan("lstm_2_history.png")

# 8. Evaluasi
judul("8. EVALUASI DATA TEST")
loss, acc = model.evaluate(X_test_seq, y_test, verbose=0)
y_prob = model.predict(X_test_seq, verbose=0)
y_pred = y_prob.argmax(axis=1)
print(f"Akurasi di data uji : {acc * 100:.2f}%")
print(f"Loss di data uji    : {loss:.4f}")
print(f"F1-score macro      : {f1_score(y_test, y_pred, average='macro'):.4f}")

# 9. Confusion matrix
judul("9. CONFUSION MATRIX")
cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm, index=KELAS, columns=KELAS).to_string())
plt.figure(figsize=(6, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=KELAS, yticklabels=KELAS)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix LSTM Sentimen")
simpan_dan_tampilkan("lstm_3_confusion_matrix.png")

# 10. Laporan klasifikasi
judul("10. LAPORAN KLASIFIKASI")
print(classification_report(y_test, y_pred, target_names=KELAS, digits=4))

salah = pd.DataFrame({"teks": X_test, "asli": [KELAS[i] for i in y_test],
                      "prediksi": [KELAS[i] for i in y_pred], "yakin": y_prob.max(axis=1)})
salah = salah[salah.asli != salah.prediksi].sort_values("yakin", ascending=False)
print("Contoh ulasan yang salah ditebak (paling yakin):")
for _, r in salah.head(4).iterrows():
    print(f"   [{r.asli} -> {r.prediksi} {r.yakin * 100:.0f}%] {r.teks[:75]}")

# 11. Prediksi ulasan baru
judul("11. PREDIKSI ULASAN BARU")
ulasan_baru = [
    "makanannya enak banget dan pelayanannya ramah, pasti balik lagi",
    "pesanan datang terlambat satu jam dan makanannya sudah dingin",
    "aplikasinya sering error dan customer service tidak membantu sama sekali",
    "hotel ini berada di dekat stasiun dan buka 24 jam",
    "harganya agak mahal tapi rasanya sepadan dengan kualitasnya",
]
prob_baru = model.predict(vektorisasi([bersihkan(t) for t in ulasan_baru]), verbose=0)
for t, p in zip(ulasan_baru, prob_baru):
    print(f"   {KELAS[p.argmax()]:<8} ({p.max() * 100:5.1f}%) | {t}")

# 12. Simpan model (lapisan TextVectorization ikut disimpan agar bisa menerima teks mentah)
model_akhir = models.Sequential([layers.Input(shape=(1,), dtype="string"), vektorisasi, model])
model_akhir.save(os.path.join(OUT_DIR, "model_lstm_sentimen.keras"))
print("\nModel disimpan -> output/model_lstm_sentimen.keras")
