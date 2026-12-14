# ==============================================================
# APP.PY - Server Web Flask RoadScan (Deteksi Kerusakan Jalan)
# Jalankan : python app.py
# ==============================================================

import base64, csv, math, os, sys, tempfile, threading, uuid
from datetime import datetime
import cv2, numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO

# ==============================================================
# 1. KONFIGURASI
# ==============================================================
PATH_MODEL = "models/best.pt"   # bobot model YOLO11 hasil training
CONF_THRESHOLD = 0.35           # ambang confidence minimum deteksi (sesuai puncak F1 model)
RADIUS_DUPLIKAT_M = 10          # radius cek duplikat kelas sama (meter)
VIDEO_FRAME_STEP = 15           # proses 1 frame tiap N frame pada unggah video (~2 fps)
MAKS_PREVIEW_VIDEO = 12         # maks jumlah frame terdeteksi yang dikirim untuk pratinjau
FOLDER_LAPORAN = "reports"      # folder foto bukti laporan
FILE_CSV = "reports.csv"        # berkas penyimpanan laporan
KOLOM_CSV = ["id", "waktu", "lat", "lon", "akurasi_gps", "kelas", "confidence", "file_gambar", "status"]
STATUS_VALID = ("Baru", "Terverifikasi", "Diperbaiki")
EKSTENSI_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 50              # batas ukuran unggahan (MB)
HOST, PORT = "0.0.0.0", 5000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
csv_lock = threading.Lock()
os.makedirs(FOLDER_LAPORAN, exist_ok=True)

# ==============================================================
# 2. MUAT MODEL YOLO11
# ==============================================================
if not os.path.exists(PATH_MODEL):
    print(f"[ERROR] Model tidak ditemukan di: {PATH_MODEL}\n        Letakkan best.pt ke folder models/.")
    sys.exit(1)

model = YOLO(PATH_MODEL)
print("=" * 60 + "\nROADSCAN - SERVER DETEKSI KERUSAKAN JALAN\n" + "=" * 60)
print(f"Model  : {PATH_MODEL}\nKelas  : {', '.join(model.names.values())}")
print(f"Conf   : {CONF_THRESHOLD} | Radius duplikat: {RADIUS_DUPLIKAT_M} m\nServer : http://{HOST}:{PORT}")

# ==============================================================
# 3. FUNGSI DETEKSI DAN PENCATATAN LAPORAN
# ==============================================================
def jalankan_deteksi(frame):
    """Jalankan YOLO11 pada frame BGR; kembalikan daftar deteksi dan frame beranotasi."""
    hasil = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    deteksi = [{"kelas": model.names[int(b.cls[0])], "conf": round(float(b.conf[0]), 4),
                "kotak": [int(v) for v in b.xyxy[0].tolist()]} for b in hasil.boxes]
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
        w = csv.DictWriter(f, fieldnames=KOLOM_CSV)
        w.writeheader(); w.writerows(daftar)

def duplikat_dekat(daftar, kelas, lat, lon):
    if lat is None or lon is None:
        return False
    return any(r["kelas"] == kelas and r["lat"] and r["lon"]
               and jarak_haversine(lat, lon, float(r["lat"]), float(r["lon"])) <= RADIUS_DUPLIKAT_M
               for r in daftar)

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
                "id": next_id, "waktu": waktu, "akurasi_gps": acc, "kelas": d["kelas"],
                "lat": f"{lat:.6f}" if lat is not None else "", "lon": f"{lon:.6f}" if lon is not None else "",
                "confidence": f"{d['conf']:.4f}", "file_gambar": nama_file, "status": "Baru",
            })
            next_id += 1
        if baru:
            tulis_csv(lama + baru)
        return len(baru)

def frame_ke_b64(frame, lebar_maks=720):
    """Ubah frame BGR menjadi JPEG base64 agar bisa langsung ditampilkan di browser."""
    h, w = frame.shape[:2]
    if w > lebar_maks:
        frame = cv2.resize(frame, (lebar_maks, int(h * lebar_maks / w)))
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""

def parse_koordinat(form, wajib=True):
    """Validasi pasangan lat/lon dari form; boleh kosong jika wajib=False."""
    lat_s, lon_s = form.get("lat", "").strip(), form.get("lon", "").strip()
    if not lat_s and not lon_s:
        return None, None, ("Koordinat lat dan lon wajib diisi." if wajib else None)
    try:
        lat, lon = float(lat_s), float(lon_s)
    except ValueError:
        return None, None, "Koordinat lat dan lon harus berupa angka valid."
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, None, "Koordinat lat/lon di luar jangkauan."
    return lat, lon, None

# ==============================================================
# 4. RUTE APLIKASI
# ==============================================================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/peta")
def peta():
    return render_template("peta.html")

@app.route("/reports/<path:nama_file>")
def foto_laporan(nama_file):
    return send_from_directory(FOLDER_LAPORAN, nama_file)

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
    status_baru = ((request.get_json(silent=True) or request.form).get("status") or "").strip()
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
    isi = ",".join(KOLOM_CSV) + "\n"
    with csv_lock:
        if os.path.exists(FILE_CSV):
            with open(FILE_CSV, encoding="utf-8") as f:
                isi = f.read()
    return Response(isi, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=reports.csv"})

@app.route("/detect", methods=["POST"])
def detect():
    berkas = request.files.get("image")
    if berkas is None:
        return jsonify({"error": "File gambar (image) wajib dikirim."}), 400
    lat, lon, err = parse_koordinat(request.form, wajib=True)
    if err:
        return jsonify({"error": err}), 400
    try:
        val = float(request.form.get("acc", "").strip())
        acc = f"{val:.1f}" if math.isfinite(val) else ""
    except ValueError:
        acc = ""
    # Decode gambar JPEG langsung dari memori tanpa memakai nama file pengguna
    buf = np.frombuffer(berkas.read(), np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if frame is None:
        return jsonify({"error": "File gambar tidak dapat dibaca."}), 400
    deteksi, frame_anotasi = jalankan_deteksi(frame)
    return jsonify({"deteksi": deteksi, "laporan_baru": catat_laporan(frame_anotasi, deteksi, lat, lon, acc)})

@app.route("/upload-photo", methods=["POST"])
def upload_photo():
    berkas = request.files.get("image")
    if berkas is None:
        return jsonify({"error": "File foto (image) wajib diunggah."}), 400
    lat, lon, err = parse_koordinat(request.form, wajib=False)
    if err:
        return jsonify({"error": err}), 400
    buf = np.frombuffer(berkas.read(), np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if frame is None:
        return jsonify({"error": "File foto tidak dapat dibaca."}), 400
    deteksi, frame_anotasi = jalankan_deteksi(frame)
    laporan_baru = catat_laporan(frame_anotasi, deteksi, lat, lon)
    return jsonify({"deteksi": deteksi, "laporan_baru": laporan_baru, "gambar": frame_ke_b64(frame_anotasi)})

@app.route("/upload-video", methods=["POST"])
def upload_video():
    berkas = request.files.get("video")
    if berkas is None or not berkas.filename:
        return jsonify({"error": "File video wajib diunggah."}), 400
    lat, lon, err = parse_koordinat(request.form, wajib=False)
    if err:
        return jsonify({"error": err}), 400
    # Simpan sementara memakai nama acak (tidak memakai nama file pengguna)
    ext = os.path.splitext(berkas.filename)[1].lower()
    tmp_path = os.path.join(tempfile.gettempdir(), f"roadscan_{uuid.uuid4().hex}{ext if ext in EKSTENSI_VIDEO else '.mp4'}")
    berkas.save(tmp_path)
    cap = cv2.VideoCapture(tmp_path)
    hasil_frame = []
    try:
        if not cap.isOpened():
            return jsonify({"error": "File video tidak dapat dibaca."}), 400
        idx = diproses = total_deteksi = laporan_baru = 0
        while (res := cap.read())[0]:
            if idx % VIDEO_FRAME_STEP == 0:
                diproses += 1
                deteksi, frame_anotasi = jalankan_deteksi(res[1])
                total_deteksi += len(deteksi)
                laporan_baru += catat_laporan(frame_anotasi, deteksi, lat, lon)
                if deteksi and len(hasil_frame) < MAKS_PREVIEW_VIDEO:
                    hasil_frame.append({"frame": idx, "deteksi": deteksi, "gambar": frame_ke_b64(frame_anotasi, 480)})
            idx += 1
    finally:
        cap.release()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return jsonify({
        "frame_diproses": diproses, "total_deteksi": total_deteksi,
        "laporan_baru": laporan_baru, "hasil_frame": hasil_frame,
    })

# ==============================================================
# 5. JALANKAN SERVER
# ==============================================================
if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
