# UAS Praktikum Machine Learning – Bagian II (CNN)

**Deteksi Kejang Epilepsi dari Sinyal EEG dengan 1D-CNN + Chi-square + SMOTE + RUS**

Kelompok 5 (TI-C5)
- Muhammad Irfan Nuha (434241079)
- Bunga Lala Sal Sabila (434241066)

## Isi folder

| File | Keterangan |
|---|---|
| `uas_cnn_eeg_kelompok5.py` | Program utama: pre-processing, hyperparameter tuning, Chi-square, SMOTE, RUS, 6 skenario, evaluasi, simpan model terbaik |
| `app_streamlit.py` | Antarmuka Streamlit memakai model terbaik |
| `model/` | Model terbaik (`model_cnn_eeg.keras`), `scaler.pkl`, `selektor_chi2.pkl`, `meta.json` |
| `data/contoh_sinyal_uji.csv` | 20 sinyal contoh dari data uji untuk dicoba di antarmuka |
| `Laporan UAS_Kelompok 5.pdf` | Laporan analisis |

## Cara menjalankan

1. Install library:
   ```
   pip install -r requirements.txt
   ```
2. Unduh dataset dari https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
   lalu simpan sebagai `data/epileptic_seizure_recognition.csv`.
3. Jalankan program utama (sekitar 15–20 menit di CPU):
   ```
   python uas_cnn_eeg_kelompok5.py
   ```
4. Jalankan antarmuka (cukup folder `model/` dan `data/contoh_sinyal_uji.csv`, tanpa dataset lengkap):
   ```
   streamlit run app_streamlit.py
   ```
