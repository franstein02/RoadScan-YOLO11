# ==============================================================
# APP.PY - Server Web Flask RoadScan (Deteksi Kerusakan Jalan)
# Jalankan : python app.py
# ==============================================================

import csv
import math
import os
import sys
import threading
import uuid
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO

# ==============================================================
# 1. KONFIGURASI
# ==============================================================
PATH_MODEL = "models/best.pt"   # bobot model YOLO11 hasil training
CONF_THRESHOLD = 0.5            # ambang confidence minimum deteksi
RADIUS_DUPLIKAT_M = 10          # radius cek duplikat kelas sama (meter)
FOLDER_LAPORAN = "reports"      # folder foto bukti laporan
FILE_CSV = "reports.csv"        # berkas penyimpanan laporan
KOLOM_CSV = ["id", "waktu", "lat", "lon", "akurasi_gps", "kelas", "confidence", "file_gambar", "status"]
STATUS_VALID = ("Baru", "Terverifikasi", "Diperbaiki")
MAX_UPLOAD_MB = 50              # batas ukuran unggahan (MB)
HOST = "0.0.0.0"
PORT = 5000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
csv_lock = threading.Lock()
os.makedirs(FOLDER_LAPORAN, exist_ok=True)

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
print(f"Conf   : {CONF_THRESHOLD} | Radius duplikat: {RADIUS_DUPLIKAT_M} m")
print(f"Server : http://{HOST}:{PORT}")

# ==============================================================
# 3. FUNGSI DETEKSI DAN PENCATATAN LAPORAN
# ==============================================================
def jalankan_deteksi(frame):
    """Jalankan YOLO11 pada frame BGR; kembalikan daftar deteksi dan frame beranotasi."""
    hasil = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    deteksi = [{
        "kelas": model.names[int(b.cls[0])],
        "conf": round(float(b.conf[0]), 4),
        "kotak": [int(v) for v in b.xyxy[0].tolist()],
    } for b in hasil.boxes]
    return deteksi, (hasil.plot() if deteksi else frame)


def jarak_haversine(lat1, lon1, lat2, lon2):
    """Hitung jarak (meter) antara dua koordinat GPS."""
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
    return 2 * 6371000 * math.asin(math.sqrt(a))


def baca_laporan():
    if not os.path.exists(FILE_CSV):
        return []
    with open(FILE_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tulis_csv(daftar):
    with open(FILE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=KOLOM_CSV)
        writer.writeheader()
        writer.writerows(daftar)


def duplikat_dekat(daftar, kelas, lat, lon):
    if lat is None or lon is None:
        return False
    return any(
        r["kelas"] == kelas and r["lat"] and r["lon"]
        and jarak_haversine(lat, lon, float(r["lat"]), float(r["lon"])) <= RADIUS_DUPLIKAT_M
        for r in daftar
    )


def catat_laporan(frame, deteksi, lat, lon, acc=""):
    """Simpan foto bukti dan baris CSV untuk deteksi baru di luar radius duplikat."""
    if not deteksi:
        return 0
    with csv_lock:
        lama = baca_laporan()
        next_id = max((int(r["id"]) for r in lama), default=0) + 1
        baru, nama_file = [], None
        waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for d in deteksi:
            if d["conf"] < CONF_THRESHOLD or duplikat_dekat(lama + baru, d["kelas"], lat, lon):
                continue
            if nama_file is None:
                nama_file = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
                cv2.imwrite(os.path.join(FOLDER_LAPORAN, nama_file), frame)
            baru.append({
                "id": next_id, "waktu": waktu,
                "lat": f"{lat:.6f}" if lat is not None else "",
                "lon": f"{lon:.6f}" if lon is not None else "",
                "akurasi_gps": acc, "kelas": d["kelas"],
                "confidence": f"{d['conf']:.4f}",
                "file_gambar": nama_file, "status": "Baru",
            })
            next_id += 1
        if baru:
            tulis_csv(lama + baru)
        return len(baru)

# ==============================================================
# 4. RUTE APLIKASI
# ==============================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/peta")
def peta():
    return render_template("peta.html")


@app.route("/api/reports")
def api_reports():
    with csv_lock:
        return jsonify(baca_laporan())


@app.route("/api/summary")
def api_summary():
    with csv_lock:
        daftar = baca_laporan()
    per_kelas = {nama: 0 for nama in model.names.values()}
    per_status = {s: 0 for s in STATUS_VALID}
    for r in daftar:
        per_kelas[r["kelas"]] = per_kelas.get(r["kelas"], 0) + 1
        per_status[r["status"]] = per_status.get(r["status"], 0) + 1
    return jsonify({"total": len(daftar), "per_kelas": per_kelas, "per_status": per_status})


@app.route("/api/reports/<int:report_id>/status", methods=["POST"])
def ubah_status(report_id):
    data = request.get_json(silent=True) or request.form
    status_baru = (data.get("status") or "").strip()
    if status_baru not in STATUS_VALID:
        return jsonify({"error": f"Status harus salah satu dari: {', '.join(STATUS_VALID)}."}), 400
    with csv_lock:
        daftar = baca_laporan()
        target = next((r for r in daftar if str(r["id"]) == str(report_id)), None)
        if target is None:
            return jsonify({"error": "Laporan tidak ditemukan."}), 404
        target["status"] = status_baru
        tulis_csv(daftar)
    return jsonify({"id": report_id, "status": status_baru})


@app.route("/download")
def download_csv():
    with csv_lock:
        if os.path.exists(FILE_CSV):
            with open(FILE_CSV, encoding="utf-8") as f:
                isi = f.read()
        else:
            isi = ",".join(KOLOM_CSV) + "\n"
    return Response(isi, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=reports.csv"})


@app.route("/reports/<path:nama_file>")
def foto_laporan(nama_file):
    return send_from_directory(FOLDER_LAPORAN, nama_file)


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

    acc_raw = request.form.get("acc", "").strip()
    try:
        acc_val = float(acc_raw) if acc_raw else None
        acc = f"{acc_val:.1f}" if acc_val is not None and math.isfinite(acc_val) else ""
    except ValueError:
        acc = ""

    # Decode gambar JPEG langsung dari memori tanpa memakai nama file pengguna
    buf = np.frombuffer(berkas.read(), np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if frame is None:
        return jsonify({"error": "File gambar tidak dapat dibaca."}), 400

    deteksi, frame_anotasi = jalankan_deteksi(frame)
    laporan_baru = catat_laporan(frame_anotasi, deteksi, lat, lon, acc)
    return jsonify({"deteksi": deteksi, "laporan_baru": laporan_baru})

# ==============================================================
# 5. JALANKAN SERVER
# ==============================================================
if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
