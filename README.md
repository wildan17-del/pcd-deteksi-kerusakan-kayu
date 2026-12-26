# Deteksi Kerusakan Permukaan Kayu — Streamlit

Aplikasi web untuk Final Project Pengolahan Citra Digital: klasifikasi citra close-up permukaan kayu menjadi
**Normal**, **Retak**, atau **Berlubang** memakai pipeline dari notebook V3 (segmentasi, deteksi tepi Canny,
tekstur GLCM, fitur bentuk, dan aturan keputusan yang ambangnya dikalibrasi dari data pengembangan).

- Metode: *rule-based*, tanpa deep learning
- Konfigurasi: K1 (Otsu global), K2 (CLAHE + kontras lokal jendela 51), K3 (CLAHE + resize 800 px + jendela 151) — terpilih K3
- Data: 10 citra pengembangan (kalibrasi & eksperimen) dan 5 citra uji (pengujian akhir)

## Fitur Aplikasi

1. **Deteksi Citra** — unggah citra JPG/PNG atau coba contoh citra uji; menampilkan hasil kelas, mask kerusakan,
   tepi Canny, kotak komponen, rincian fitur, aturan keputusan, dan unduh CSV.
2. **Eksperimen Pengembangan** — ringkasan akurasi & waktu K1–K3, grafik, confusion matrix, metrik per kelas,
   akurasi per kondisi cahaya, tabel 30 pengujian, perbandingan mask, dan unduh CSV.
3. **Pengujian Akhir (Uji)** — hasil konfigurasi terpilih pada 5 citra uji tanpa kalibrasi ulang, lengkap dengan
   galeri citra & mask, metrik per kelas, confusion matrix, analisis kesalahan, dan unduh CSV.
4. **Tentang Pipeline** — penjelasan tahap pipeline, konfigurasi, aturan keputusan, dataset, dan batasan.

## Struktur Proyek

```
.
├── app.py                  # aplikasi Streamlit (tampilan & interaksi)
├── pcd_core.py             # fungsi inti pipeline (sama dengan notebook V3)
├── requirements.txt
├── .streamlit/config.toml  # tema aplikasi
├── dataset/
│   ├── labels.csv          # ground truth 15 citra
│   ├── pengembangan/       # 10 citra yang dirujuk labels.csv
│   └── uji/                # 5 citra yang dirujuk labels.csv
└── README.md
```

## Jalankan di Komputer Lokal

Prasyarat: Python 3.10–3.13.

```powershell
# dari folder proyek
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat yang muncul di terminal (biasanya `http://localhost:8501`).

## Deploy ke Streamlit Community Cloud

1. Pastikan proyek sudah di-push ke repo GitHub (branch `main`).
2. Buka <https://share.streamlit.io> lalu masuk dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub** (atau pilih **Yup, I have an app**).
4. Isi:
   - **Repository:** `wildan17-del/pcd-deteksi-kerusakan-kayu`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Klik **Deploy!** dan tunggu proses build selesai (± 1–3 menit).

Catatan:
- Semua dependensi ada di `requirements.txt`; OpenCV memakai `opencv-python-headless` agar cocok dengan server Linux.
- Dataset sudah disertakan di repo (± 4,5 MB) sehingga fitur eksperimen dan pengujian akhir langsung berjalan.
- Eksperimen dihitung sekali saat aplikasi pertama dibuka lalu di-cache (`st.cache_data`).
- Ambang dan jumlah data pada halaman Eksperimen/Uji dihitung ulang dari dataset saat aplikasi dijalankan, jadi angka
  waktu komputasi bisa sedikit berbeda dari laporan notebook karena beda perangkat.

## Alur Pipeline Singkat

| Tahap | Keterangan (K3, konfigurasi terpilih) |
|---|---|
| Preprocessing | Resize lebar 800 px (jaga rasio aspek), grayscale, CLAHE clip 2,0 tile 8×8, Gaussian blur 5×5 |
| Segmentasi | Kontras lokal: piksel lebih gelap dari Gaussian blur jendela 151 lebih dari 45 → mask 255 |
| Deteksi tepi | Canny (50, 150), dicatat kepadatan tepi sebagai fitur pendukung |
| Tekstur | GLCM 8 level, jarak 1, sudut 0°/45°/90°/135° (kontras, homogenitas, energi, korelasi) |
| Bentuk | Komponen terhubung konektivitas 8; lolos filter bila luas ≥ 0,04% ROI dan ≥ 30 piksel; bulat bila rasio sisi < 3,0 dan fill ratio ≥ 0,25 |
| Keputusan | `luas_komponen < T_RUSAK` → Normal; `dominansi_lubang ≥ T_LUBANG` → Berlubang; selain itu Retak |

Ambang dari data pengembangan:

| Konfigurasi | T_RUSAK | T_LUBANG | Akurasi pengembangan |
|---|---|---|---|
| K1 | 0,12249 | 0,89268 | 5/10 = 50% |
| K2 | 0,00538 | 0,00964 | 8/10 = 80% |
| K3 (terpilih) | 0,00815 | 0,02865 | 9/10 = 90% |

Hasil pengujian akhir K3 pada data uji: **4/5 = 80%** (kesalahan: `cahaya_alami_berlubang_02.jpg` terbaca normal
karena luas komponen 0,0068 < T_RUSAK 0,00815).

## Sumber

Notebook asli: `Final_Project_PCD_Deteksi_Kerusakan_Kayu_V3_(1).ipynb`.

Penyusun: **Muhammad Wildan Ashidiqi** — NIM 24.0504.0010 — Kelas 5A — Teknik Informatika,
Universitas Muhammadiyah Magelang.
