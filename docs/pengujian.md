# Dokumentasi Pengujian RoadScan

> Semua kolom hasil dikosongkan dan diisi setelah pengujian dilakukan secara langsung pada perangkat dan model terlatih.

## Informasi Lingkungan Uji

| Komponen | Keterangan |
| --- | --- |
| Tanggal pengujian | |
| Perangkat server (CPU/GPU, OS) | |
| Perangkat klien (HP/laptop, browser) | |
| Bobot model | `models/best.pt` |
| Ambang confidence (`CONF_THRESHOLD`) | `0.5` |
| Radius deduplikasi (`RADIUS_DUPLIKAT_M`) | `10 m` |

---

## 1. Pengujian Fungsional

| No | Skenario | Langkah | Hasil yang diharapkan | Hasil | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | Buka kamera | Buka `/` di browser, klik **Mulai Deteksi**, lalu setujui izin kamera dan GPS. | Tampilan kamera belakang muncul di layar, tombol berubah menjadi **Berhenti**, dan koordinat serta akurasi GPS tampil. | | |
| 2 | Izin kamera ditolak | Buka `/`, klik **Mulai Deteksi**, lalu pilih **Tolak/Block** pada permintaan izin kamera. | Muncul pesan peringatan jelas bahwa izin kamera ditolak; proses pengiriman frame tidak berjalan. | | |
| 3 | Izin GPS ditolak | Buka `/`, izinkan kamera, lalu pilih **Tolak/Block** pada permintaan izin lokasi/GPS. | Muncul pesan peringatan bahwa izin GPS ditolak; frame tidak dikirim ke `/detect` dan muncul pesan menunggu GPS. | | |
| 4 | Deteksi lubang menghasilkan laporan | Arahkan kamera ke jalan berlubang dengan GPS aktif hingga terdeteksi dengan confidence ≥ 0,5. | Kotak deteksi berlabel muncul di overlay, penghitung laporan baru bertambah, foto bukti tersimpan di `reports/`, dan baris baru berstatus `Baru` ditambahkan ke `reports.csv`. | | |
| 5 | Lubang yang sama tidak tercatat dua kali | Tetap arahkan kamera ke lubang yang sama pada posisi GPS yang sama (jarak ≤ 10 meter) selama beberapa detik. | Kotak deteksi tetap tampil di overlay, tetapi `laporan_baru` bernilai `0` dan tidak ada baris/foto bukti duplikat baru di `reports.csv` maupun `reports/`. | | |
| 6 | Peta menampilkan titik | Klik tautan **Peta Laporan** (`/peta`), lalu klik salah satu penanda di peta. | Peta OpenStreetMap menampilkan titik sesuai warna status; popup menampilkan foto bukti, jenis kerusakan, confidence, waktu, dropdown status, dan tautan **Buka di Google Maps**. | | |
| 7 | Ubah status laporan | Pada popup salah satu titik di `/peta`, ubah dropdown status dari `Baru` ke `Terverifikasi` atau `Diperbaiki`, lalu muat ulang halaman. | Warna penanda dan angka ringkasan di atas peta langsung berubah; setelah halaman dimuat ulang, status baru tetap tersimpan di `reports.csv`. | | |
| 8 | Unduh CSV | Pada halaman `/peta`, klik tombol **Unduh CSV**. | Browser mengunduh file `reports.csv` dengan kolom lengkap (`id, waktu, lat, lon, akurasi_gps, kelas, confidence, file_gambar, status`) dan seluruh data laporan sesuai isi terkini. | | |
| 9 | Unggah video | Pada bagian **Mode Cadangan: Unggah Video** di `/`, pilih berkas video jalan (dengan atau tanpa input `lat`/`lon`), lalu klik **Proses Video**. | Server memproses tiap N frame, menampilkan jumlah frame diproses, deteksi, dan laporan baru; foto bukti dan baris laporan baru tercatat di `reports.csv`. | | |

---

## 2. Hasil Evaluasi Model (YOLO11)

### Metrik Keseluruhan (Data Validasi)

| Metrik | Nilai |
| --- | --- |
| mAP@0.5 | |
| Precision | |
| Recall | |

### mAP@0.5 per Kelas

| Kelas (sesuai `dataset/data.yaml`) | mAP@0.5 |
| --- | --- |
| *(isi sesuai output `train.py`)* | |
| | |
| | |

---

## 3. Uji Kecepatan Endpoint `/detect` (ms per frame)

| Percobaan | Ukuran Frame (px) | Jumlah Deteksi | Waktu Proses `/detect` (ms/frame) | Catatan |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| **Rata-rata** | | | | |
| **Minimum** | | | | |
| **Maksimum** | | | | |
