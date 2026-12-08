# ==============================================================
# APP.PY - Server Web Flask RoadScan (Deteksi Kerusakan Jalan)
# Jalankan : python app.py
# ==============================================================

import os
import sys
from flask import Flask, render_template
from ultralytics import YOLO

# ==============================================================
# 1. KONFIGURASI
# ==============================================================
PATH_MODEL = "models/best.pt"   # bobot model YOLO11 hasil training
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
print(f"Server : http://{HOST}:{PORT}")

# ==============================================================
# 3. RUTE HALAMAN
# ==============================================================
@app.route("/")
def index():
    return render_template("index.html")

# ==============================================================
# 4. JALANKAN SERVER
# ==============================================================
if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
