# ==============================================================
# APP.PY - Server Web Flask RoadScan (Deteksi Kerusakan Jalan)
# Jalankan : python app.py
# ==============================================================

import os
import sys
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

# ==============================================================
# 1. KONFIGURASI
# ==============================================================
PATH_MODEL = "models/best.pt"   # bobot model YOLO11 hasil training
CONF_THRESHOLD = 0.5            # ambang confidence minimum deteksi
MAX_UPLOAD_MB = 50              # batas ukuran unggahan (MB)
HOST = "0.0.0.0"
PORT = 5000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# ==============================================================
# 2. MUAT MODEL YOLO11
# ==============================================================
if not os.path.exists(PATH_MODEL):
    print(f"[ERROR] Model tidak ditemukan di: {PATH_MODEL}")
    print("        Letakkan file best.pt hasil training ke folder models/ terlebih dahulu.")
    sys.exit(1)

model = YOLO(PATH_MODEL)

print("=" * 60)
print("ROADSCAN - SERVER DETEKSI KERUSAKAN JALAN")
print("=" * 60)
print(f"Model  : {PATH_MODEL}")
print(f"Kelas  : {', '.join(model.names.values())}")
print(f"Conf   : {CONF_THRESHOLD}")
print(f"Server : http://{HOST}:{PORT}")

# ==============================================================
# 3. FUNGSI DETEKSI
# ==============================================================
def jalankan_deteksi(frame):
    """Jalankan YOLO11 pada frame BGR dan kembalikan daftar deteksi."""
    hasil = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    deteksi = []
    for box in hasil.boxes:
        deteksi.append({
            "kelas": model.names[int(box.cls[0])],
            "conf": round(float(box.conf[0]), 4),
            "kotak": [int(v) for v in box.xyxy[0].tolist()],
        })
    return deteksi

# ==============================================================
# 4. RUTE APLIKASI
# ==============================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    berkas = request.files.get("image")
    if berkas is None:
        return jsonify({"error": "File gambar (image) wajib dikirim."}), 400

    try:
        lat = float(request.form["lat"])
        lon = float(request.form["lon"])
    except (KeyError, ValueError):
        return jsonify({"error": "Koordinat lat dan lon wajib berupa angka valid."}), 400
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return jsonify({"error": "Koordinat lat/lon di luar jangkauan."}), 400

    # Decode gambar JPEG langsung dari memori tanpa memakai nama file pengguna
    buf = np.frombuffer(berkas.read(), np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if frame is None:
        return jsonify({"error": "File gambar tidak dapat dibaca."}), 400

    deteksi = jalankan_deteksi(frame)
    return jsonify({"deteksi": deteksi, "laporan_baru": 0})

# ==============================================================
# 5. JALANKAN SERVER
# ==============================================================
if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
