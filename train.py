# ==============================================================
# TRAIN.PY - Pelatihan YOLO11 untuk Deteksi Kerusakan Jalan
# Mata Kuliah : Kecerdasan Buatan (UAS)
# Instal      : pip install -U ultralytics
# ==============================================================

import os
import shutil
from ultralytics import YOLO

# ==============================================================
# 1. KONFIGURASI
# ==============================================================
DATA_YAML = "dataset/data.yaml"   # file konfigurasi dataset (hasil unduh Roboflow)
MODEL_AWAL = "yolo11s.pt"         # model pre-trained COCO (s = small, seimbang akurasi-kecepatan)
EPOCHS = 50                       # jumlah putaran training
IMG_SIZE = 640                    # ukuran gambar masukan
BATCH = 16                        # turunkan ke 8 jika GPU kehabisan memori
NAMA_RUN = "pothole"              # hasil disimpan di runs/detect/pothole

print("=" * 60)
print("KONFIGURASI TRAINING")
print("=" * 60)
print(f"Dataset      : {DATA_YAML}")
print(f"Model awal   : {MODEL_AWAL}")
print(f"Epoch        : {EPOCHS}")
print(f"Ukuran gambar: {IMG_SIZE}")
print(f"Batch        : {BATCH}")

# ==============================================================
# 2. CEK DATASET
# ==============================================================
print("\n" + "=" * 60)
print("CEK DATASET")
print("=" * 60)

if not os.path.exists(DATA_YAML):
    raise FileNotFoundError(f"File {DATA_YAML} tidak ditemukan!")

# Hitung jumlah gambar pada folder train dan valid
for split in ["train", "valid"]:
    folder = os.path.join("dataset", split, "images")
    if os.path.isdir(folder):
        print(f"Jumlah gambar {split:<6}: {len(os.listdir(folder))}")
    else:
        print(f"Folder {folder} tidak ditemukan (cek struktur dataset)")

# ==============================================================
# 3. TRAINING MODEL (TRANSFER LEARNING DARI YOLO11 COCO)
# ==============================================================
print("\n" + "=" * 60)
print("MULAI TRAINING")
print("=" * 60)

model = YOLO(MODEL_AWAL)
model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH,
    name=NAMA_RUN,
    patience=15,     # berhenti lebih awal jika tidak membaik selama 15 epoch
    seed=42,         # agar hasil bisa diulang
    exist_ok=True,   # timpa folder run lama dengan nama sama
)

# ==============================================================
# 4. EVALUASI MODEL PADA DATA VALIDASI
# ==============================================================
print("\n" + "=" * 60)
print("EVALUASI MODEL (DATA VALIDASI)")
print("=" * 60)

path_terbaik = os.path.join("runs", "detect", NAMA_RUN, "weights", "best.pt")
model_terbaik = YOLO(path_terbaik)
metrik = model_terbaik.val(data=DATA_YAML)

print(f"mAP@0.5   : {metrik.box.map50:.4f}")
print(f"Precision : {metrik.box.mp:.4f}")
print(f"Recall    : {metrik.box.mr:.4f}")

# Hasil per kelas (berlubang, retak buaya, dst.)
print("\nmAP@0.5 per kelas:")
for idx, ap in zip(metrik.box.ap_class_index, metrik.box.ap50):
    print(f"  {model_terbaik.names[int(idx)]:<15}: {ap:.4f}")

# ==============================================================
# 5. SIMPAN MODEL UNTUK APLIKASI FLASK
# ==============================================================
os.makedirs("models", exist_ok=True)
shutil.copy(path_terbaik, "models/best.pt")

print("\n" + "=" * 60)
print("SELESAI")
print("=" * 60)
print("Model tersimpan di : models/best.pt")
print(f"Kurva & confusion matrix : runs/detect/{NAMA_RUN}/")
print(f"Contoh prediksi (val_batch*_pred.jpg) : runs/detect/{NAMA_RUN}/")