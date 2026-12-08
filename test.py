# ==============================================================
# TEST.PY - Pengujian Model YOLO11 (Gambar, Video, Webcam)
# Jalankan : python test.py --source gambar.jpg --conf 0.5
# ==============================================================

import argparse
import os
from ultralytics import YOLO

# ==============================================================
# 1. KONFIGURASI
# ==============================================================
PATH_MODEL = "models/best.pt"
FOLDER_HASIL = "hasil_uji"
CONF_DEFAULT = 0.5

parser = argparse.ArgumentParser(description="Uji model YOLO11 (gambar, video, atau webcam).")
parser.add_argument("--source", required=True, help="Path gambar/video atau 0 untuk webcam")
parser.add_argument("--conf", type=float, default=CONF_DEFAULT, help="Ambang confidence (default: 0.5)")
args = parser.parse_args()

# Angka seperti "0" diperlakukan sebagai indeks webcam
sumber = int(args.source) if args.source.isdigit() else args.source
mode_webcam = isinstance(sumber, int)

# ==============================================================
# 2. MUAT MODEL DAN CEK SUMBER
# ==============================================================
if not os.path.exists(PATH_MODEL):
    raise FileNotFoundError(f"Model {PATH_MODEL} tidak ditemukan!")
if not mode_webcam and not os.path.exists(sumber):
    raise FileNotFoundError(f"Sumber {sumber} tidak ditemukan!")

model = YOLO(PATH_MODEL)

print("=" * 60)
print("PENGUJIAN MODEL YOLO11")
print("=" * 60)
print(f"Model      : {PATH_MODEL}")
print(f"Sumber     : {sumber}")
print(f"Confidence : {args.conf}")

# ==============================================================
# 3. INFERENSI DAN HITUNG DETEKSI PER KELAS
# ==============================================================
hitung_kelas = {nama: 0 for nama in model.names.values()}
jumlah_frame = 0

# stream=True agar pemakaian memori stabil pada video panjang/webcam
hasil = model.predict(
    source=sumber, conf=args.conf, save=True, show=mode_webcam,
    stream=True, project=os.getcwd(), name=FOLDER_HASIL, exist_ok=True,
)
try:
    for r in hasil:
        jumlah_frame += 1
        for cls_id in r.boxes.cls.tolist():
            hitung_kelas[model.names[int(cls_id)]] += 1
except KeyboardInterrupt:
    pass

# ==============================================================
# 4. RINGKASAN HASIL
# ==============================================================
print("\n" + "=" * 60)
print("RINGKASAN DETEKSI")
print("=" * 60)
print(f"Total frame   : {jumlah_frame}")
print(f"Total deteksi : {sum(hitung_kelas.values())}")
for nama, jumlah in hitung_kelas.items():
    print(f"  {nama:<15}: {jumlah}")
print(f"Hasil anotasi : {FOLDER_HASIL}/")
