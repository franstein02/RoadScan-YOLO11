Rencana Lengkap Project UAS Kecerdasan Buatan
1. Ringkasan
Item	Isi
Judul	RoadScan: Deteksi dan Pemetaan Lokasi Kerusakan Jalan Menggunakan YOLO11
Topik soal	Deteksi Objek (YOLO), soal nomor 6
Model	YOLO11s (Ultralytics), transfer learning dari bobot COCO
Platform	Aplikasi web Flask, soal nomor 7
Pengguna	Petugas dinas, pengendara, atau warga yang ingin melaporkan jalan rusak tanpa memasang aplikasi
Kelas deteksi	Berlubang (utama), retak buaya, retak panjang (menyesuaikan dataset)

Pemilihan model: dokumentasi Ultralytics menyebut YOLO26 dan YOLO11 sama-sama direkomendasikan untuk beban kerja produksi yang stabil. YOLO11 dipilih karena sudah lebih lama beredar, sehingga referensinya lebih banyak. Ukuran s dipilih sebagai keseimbangan akurasi dan kecepatan. 
ultralytics

2. Inovasi (jawaban soal nomor 8)
Masalah: inspeksi kondisi jalan di Indonesia masih banyak dilakukan manual, sehingga subjektif, memakan waktu, dan mahal. 
umsida
Solusi: kamera HP merekam jalan sambil berkendara dan GPS tetap aktif. Setiap lubang yang terdeteksi otomatis ditangkap gambarnya dan dicatat koordinatnya, lalu ditampilkan di peta.
Beda dengan solusi sejenis:
Petugas tidak perlu berhenti memotret satu per satu.
Berbasis web, cukup buka browser tanpa instal aplikasi.
Deteksi memakai kamera (visual), bukan hanya sensor getar. Hasilnya berupa foto bukti dan jenis kerusakan.
Dilatih dengan data tambahan dari jalan sekitar Kediri.
Keterbatasan: akurasi GPS HP beberapa meter, video buram saat melaju cepat, performa turun saat malam atau hujan, dan browser butuh HTTPS serta layar tetap menyala.
Rencana pengembangan: estimasi tingkat keparahan kerusakan, segmentasi luas lubang, aplikasi Android dengan model lokal (TFLite), login pelapor, ekspor laporan ke dinas, dan deteksi malam hari.
3. Dataset (sumber dan karakteristik)
Sumber	Isi	Catatan
Roboflow ROAD DAMAGE INDONESIA	3 kelas: berlubang, retak_buaya, retak_panjang	Jumlah gambar belum saya verifikasi, cek dulu. https://universe.roboflow.com/capstone-rdh7q/road-damage-indonesia-sd5pg-8miqu
Mendeley road damage	1.075 gambar RGB beranotasi untuk YOLO	https://data.mendeley.com/datasets/s3k75x9zf4
Data sendiri	Rekaman dari holder HP di jalan Kediri, ambil beberapa ratus frame lalu anotasi	Memenuhi kriteria anotasi dan menjadi nilai tambah 
roboflow
mendeley

Hal yang harus dijaga:

Jika menggabung dataset, nama kelas harus diseragamkan (misalnya semua jadi berlubang).
Pembagian data train / validation tidak boleh memuat gambar yang sama di kedua bagian.
Tambahkan gambar negatif (jalan mulus, bayangan, genangan air) agar false positive berkurang.
Format YOLOv8 dari Roboflow tetap kompatibel dengan YOLO11.
4. Alur sistem
Browser (kamera + GPS)
   │ tiap ±1 detik: 1 frame JPEG + lat, lon
   ▼
Flask /detect → YOLO11 (best.pt)
   │ ada lubang (conf ≥ 0,5)?
   ▼
Cek duplikat (jarak < ±10 m dari catatan lama, kelas sama?) → jika baru:
   simpan gambar ke reports/ + catat ke reports.csv
   ▼
Halaman peta (Leaflet) menampilkan semua titik + tombol unduh CSV

Karena frame dikirim terpisah tiap detik, pencegahan duplikat paling praktis memakai jarak GPS (rumus Haversine), bukan tracking antar-frame.

5. Pemetaan ke kriteria soal
Kriteria	Dipenuhi lewat
Sumber dan karakteristik dataset	Bagian 3, dijelaskan di README dan laporan
Anotasi dan pembagian train/val	Dataset Roboflow + anotasi data sendiri
Melatih YOLO (Ultralytics)	train.py
mAP@0.5, Precision, Recall + contoh deteksi benar dan salah	Evaluasi di train.py, gambar val_batch*_pred.jpg
Pengujian citra/video/webcam baru	test.py dan menu webcam di aplikasi
Web Flask: input kamera/unggah, panggil model, tampil hasil	app.py + index.html
Inovasi	Bagian 2
Luaran: GitHub, aplikasi, dokumen pengujian	Bagian 9
6. Kebutuhan file
roadscan/
├── dataset/                 # data.yaml, train/, valid/ (format YOLO)
├── models/best.pt           # hasil training
├── reports/                 # gambar lubang yang tertangkap (otomatis)
├── static/                  # css/js, jika dipisah
├── templates/
│   ├── index.html           # halaman deteksi (kamera + GPS)
│   └── peta.html            # halaman peta laporan
├── train.py                 # sudah dibuat (yolo11s.pt)
├── test.py                  # uji gambar/video baru
├── app.py                   # aplikasi Flask
├── reports.csv              # log lokasi (otomatis)
├── requirements.txt         # ultralytics, flask, opencv-python
└── README.md                # deskripsi, tautan dataset, cara menjalankan

Isi app.py:

GET / halaman deteksi, GET /peta halaman peta
POST /detect terima frame + koordinat, jalankan YOLO, kembalikan kotak deteksi dan status "tercatat/duplikat"
GET /api/reports data titik untuk peta, GET /download unduh CSV
POST /upload-video (mode cadangan) proses video per N frame

Kolom reports.csv: id, waktu, lat, lon, kelas, confidence, file_gambar

Isi index.html: getUserMedia untuk kamera belakang, watchPosition untuk GPS, canvas untuk mengambil frame, fetch ke /detect tiap detik. Opsional pakai Screen Wake Lock agar layar tidak mati.

7. Tahapan pengerjaan (lokal dulu)
Tahap	Pekerjaan	Hasil
1	Unduh dataset, cek dan seragamkan kelas	dataset/ siap
2	Rekam video sendiri, ambil frame, anotasi	Data tambahan
3	Training (Colab GPU) dengan train.py (pip install -U ultralytics dulu)	best.pt + kurva + metrik
4	Analisis hasil, pilih contoh benar dan salah	Bahan laporan
5	test.py pada gambar, video, webcam baru	Hasil uji
6	app.py + halaman deteksi	Aplikasi lokal jalan
7	Logika duplikat + peta + CSV	Fitur inti selesai
8	Uji fungsional di laptop dan HP (HP lewat tunnel sementara)	Dokumen pengujian
9	README, GitHub, video demo	Siap kumpul
10	Deploy permanen (dikerjakan paling akhir)	Link web

Catatan uji lokal: di laptop, kamera dan GPS browser tetap jalan di localhost, tetapi lokasi laptop biasanya kurang akurat (berbasis Wi-Fi). Untuk uji di HP, gunakan Cloudflare Quick Tunnel sementara (cloudflared tunnel --url http://localhost:5000).

Pembagian dua orang: satu orang memegang model (tahap 1-5), satu orang memegang web (tahap 6-7), lalu gabung di tahap 8.

Opsional untuk menambah bobot analisis: latih juga yolo26s.pt pada dataset yang sama, lalu bandingkan mAP@0.5, Precision, Recall, dan kecepatan inferensi dengan YOLO11s dalam satu tabel. Kerjakan hanya jika versi utama sudah selesai.

8. Rancangan pengujian (dokumen hasil pengujian)
Evaluasi model: tabel mAP@0.5, Precision, Recall (total dan per kelas), kurva loss/mAP, dan confusion matrix.
Contoh deteksi: minimal 3 benar dan 3 salah (lubang terlewat, genangan air terdeteksi sebagai lubang, bayangan, dll.) dengan penjelasan penyebabnya.
Uji data baru: foto/video jalan di Kediri yang tidak ada di dataset.
Uji fungsional aplikasi: tabel skenario (buka kamera, izin GPS ditolak, lubang terdeteksi, lubang yang sama tidak tercatat dua kali, unduh CSV, peta muncul) dengan hasil Berhasil/Gagal dan tangkapan layar.
Uji kecepatan: waktu respons /detect per frame (milidetik).
9. Luaran yang dikumpulkan
[ ] Repository GitHub: kode, README, tautan dataset
[ ] Aplikasi: tautan web (butuh hosting HTTPS yang menyala saat dinilai)
[ ] Dokumen hasil pengujian
[ ] Cadangan: video rekaman layar demo
10. Risiko dan antisipasi
Risiko	Antisipasi
Training lambat	Pakai Colab GPU
Banyak false positive (genangan, bayangan)	Tambah data negatif dari jalan mulus, naikkan ambang confidence
Lubang tercatat berulang	Dedup jarak 10 m, bisa diatur
GPS tidak akurat atau ditolak	Tampilkan akurasi GPS, sediakan input koordinat manual
Demo gagal saat presentasi	Siapkan mode unggah video dan video rekaman cadangan
Link web mati saat dinilai	Rencanakan hosting permanen di tahap 10, jangan hanya mengandalkan laptop
11. Deploy (tahap terakhir)
Presentasi langsung: laptop + Cloudflare Quick Tunnel. Link-nya berubah setiap kali tunnel dibuat dan berhenti berfungsi begitu prosesnya dihentikan. 
cloudflare
Link pengumpulan: perlu hosting permanen. PythonAnywhere gratis kemungkinan tidak muat karena kuota disk akun gratis 512 MiB. Kandidat lain adalah Hugging Face Spaces, yang perlu dicek dulu saat tahap ini tiba. 
pythonanywhere
12. Pertanyaan yang mungkin diajukan dosen
Kenapa YOLO, bukan CNN klasifikasi? Karena yang dibutuhkan adalah lokasi lubang di dalam gambar, bukan sekadar label seluruh gambar.
Kenapa transfer learning? Data kita terbatas, dan model COCO sudah mengenali tepi dan tekstur.
Kenapa YOLO11, bukan versi lain? Dokumentasi Ultralytics merekomendasikannya untuk beban kerja stabil, dan ukuran s menyeimbangkan akurasi dan kecepatan.
Apa arti mAP@0.5? Rata-rata ketepatan deteksi dengan syarat tumpang tindih kotak minimal 50%.
Bagaimana mencegah laporan ganda? Lewat jarak GPS minimal antar catatan.
Apa kelemahan sistem? Akurasi GPS, kondisi cahaya, dan kualitas video saat melaju.