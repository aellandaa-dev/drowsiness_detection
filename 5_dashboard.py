import glob
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from database import (
    init_db,
    create_session,
    add_detection_event,
    finish_session,
    get_recent_events,
    get_recent_sessions
)

from drowsy_common import (L_EYE, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, R_EYE,
                           fill_gaps, frame_signals, make_landmarker, window_features)

GREEN, RED, ORANGE = (60, 160, 40), (40, 40, 200), (0, 140, 255)   # BGR
_alarm_thread = None


def mouth_cycles(mar, hi, lo):
    """Jumlah siklus buka-tutup mulut dalam satu window (dengan histeresis agar tidak terpengaruh jitter).
    Bicara/bernyanyi = banyak siklus kecil; menguap = satu bukaan lebar yang lama (1 siklus)."""
    n, is_open = 0, False
    for v in mar:
        if np.isnan(v):
            continue
        if not is_open and v > hi:
            is_open, n = True, n + 1
        elif is_open and v < lo:
            is_open = False
    return n


def play_alarm():
    """Bunyi peringatan (Windows: winsound; lainnya: bel terminal).
    Dijalankan di thread terpisah agar video tidak tersendat, dan tidak menumpuk."""
    global _alarm_thread
    if _alarm_thread is not None and _alarm_thread.is_alive():
        return

    def _run():
        try:
            import winsound
            for _ in range(3):
                winsound.Beep(1300, 220)
                winsound.Beep(900, 220)
        except Exception:
            print("\a", end="", flush=True)

    _alarm_thread = threading.Thread(target=_run, daemon=True)
    _alarm_thread.start()


def handle_detection_toggle():
    """Menutup sesi aktif ketika pengguna mematikan toggle deteksi."""
    if st.session_state.get("run_detection", False):
        return

    active_id = st.session_state.get("active_session_id")
    if active_id is not None:
        finish_session(active_id, status="completed")
        st.session_state["active_session_id"] = None

st.set_page_config(page_title="Deteksi Kantuk Pengemudi", layout="wide")
# Inisialisasi database
init_db()
st.title("Sistem Deteksi Kantuk Pengemudi")
st.caption("Webcam → MediaPipe Face Landmarker (facial landmark) → fitur EAR dan MAR "
           "→ Random Forest → status kewaspadaan")

with st.sidebar:
    st.header("Pengaturan")
    # hanya model yang kompatibel dengan dashboard: fitur --baseline first --calib-sec 60, window 10 detik
    _default = os.path.normpath("results_first60_w10_nopitch/rf_drowsiness.joblib")
    _found = sorted(os.path.normpath(f) for f in glob.glob("results_first60_w10*/rf_drowsiness.joblib"))
    if _found:
        model_path = st.selectbox(
            "Model Random Forest", _found, index=_found.index(_default) if _default in _found else 0,
            help="Model hasil pelatihan (folder results_first60_w10*). Model tanpa statistik mulut (mis. 'nomarstats') "
                 "lebih tahan terhadap bicara, tetapi tidak memakai petunjuk gerakan mulut.")
    else:
        model_path = st.text_input("File model Random Forest", _default)
    cam = st.number_input("Indeks kamera", 0, 5, 0)
    window = st.number_input("Window (detik)", 5, 30, 10)
    calib = st.number_input("Kalibrasi awal (detik)", 10, 180, 60)
    smooth_n = st.slider("Perataan: jumlah prediksi terakhir", 1, 10, 8,
                         help="Prediksi dibuat tiap ~1 detik. Peluang kantuk dirata-ratakan agar satu lonjakan sesaat tidak memicu alarm.")
    p_thr = st.slider("Ambang peluang kantuk untuk alarm", 0.50, 0.95, 0.75, 0.05)
    yaw_max = st.slider("Batas toleransi menoleh", 0.05, 0.50, 0.25, 0.01,
                        help="Angka 'menoleh' tampil di pojok video (0 = menghadap lurus). Jika melebihi batas, "
                             "frame diabaikan karena EAR/MAR tidak valid saat wajah menoleh jauh.")
    gate_k = st.slider("Toleransi gerak/postur (kali)", 0.5, 3.0, 1.0, 0.1,
                       help="Batas gerakan kepala dan perubahan postur dihitung otomatis dari kalibrasi, lalu dikali angka ini. "
                            "Naikkan jika terlalu sering muncul 'Tidak fokus'; turunkan jika gerakan besar masih memicu alarm kantuk.")
    talk_cycles = st.slider("Deteksi bicara: siklus buka-tutup mulut per window", 2, 8, 3, 1,
                            help="Jika mulut membuka-menutup sebanyak ini dalam satu window, dianggap sedang berbicara: "
                                 "kantuk tidak dinilai dan alarm tidak berbunyi. Naikkan jika gerak mulut biasa terbaca sebagai bicara; "
                                 "turunkan jika bicara masih memicu alarm.")
    yawn_thr = st.slider("Ambang menguap (bukaan mulut / MAR)", 0.20, 0.80, 0.40, 0.05,
                         help="Nilai 'mulut' tampil di pojok video. Menguap terdeteksi jika melebihi ambang ini selama durasi minimal. "
                              "Turunkan jika menguap tidak terdeteksi; naikkan jika bicara/tertawa dianggap menguap.")
    yawn_min = st.slider("Durasi minimal menguap (detik)", 0.5, 3.0, 1.0, 0.1,
                         help="Semakin kecil, semakin cepat terdeteksi, tetapi bukaan mulut singkat (misalnya kaget) bisa ikut terhitung.")
    sound_on = st.checkbox("Bunyi alarm", value=True)
    if st.button("Tes suara alarm"):
        play_alarm()
    st.caption("Tes suara dilakukan sebelum mulai deteksi (menekan tombol ini saat deteksi berjalan akan mengulang kalibrasi).")
    run = st.toggle(
        "Mulai deteksi",
        key="run_detection",
        on_change=handle_detection_toggle
    )
    st.info("Saat kalibrasi, duduk normal dan terjaga, menghadap kamera.")

with st.expander("Tentang sistem"):
    st.markdown(
        "- **Alur:** kamera → MediaPipe Face Landmarker (478 landmark) → EAR dan MAR per frame "
        "→ fitur per window (PERCLOS, kedipan, menguap) → Random Forest → status.\n"
        "- **Model:** Random Forest dilatih pada dataset UTA-RLDD (60 partisipan), kelas waspada vs mengantuk.\n"
        "- **Hasil validasi silang lintas subjek:** akurasi sekitar 64-70% tergantung protokol normalisasi "
        "(angka pasti model ini ada di hasil pelatihan, cv_summary.csv).\n"
        "- **Keterbatasan:** dataset bukan data berkendara; pencahayaan, kacamata, dan sudut kamera "
        "memengaruhi hasil. Sistem ini alat bantu, bukan pengganti kewaspadaan pengemudi.")

col_v, col_m = st.columns([3, 2])
video = col_v.empty()
status_ph, prog_ph, gate_ph = col_m.empty(), col_m.empty(), col_m.empty()
r1, r2, r3 = col_m.columns(2), col_m.columns(2), col_m.columns(2)
metric_ph = [r1[0].empty(), r1[1].empty(), r2[0].empty(), r2[1].empty()]
yawn_ph = r3[0].empty()
chart_ph = col_m.empty()
col_m.subheader("Riwayat peringatan")
log_ph = col_m.empty()


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def draw_overlay(frame, lm, label, color):
    """Gambar titik landmark mata & mulut dan banner status di atas video."""
    h, w = frame.shape[:2]
    if lm is not None:
        for i in R_EYE + L_EYE + [MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT]:
            cv2.circle(frame, (int(lm[i].x * w), int(lm[i].y * h)), 2, (0, 255, 255), -1)
    cv2.rectangle(frame, (0, 0), (w, 42), color, -1)
    cv2.putText(frame, label, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)



if not run:
    video.info("Aktifkan **Mulai deteksi** di sidebar untuk memulai.")

    st.subheader("Riwayat Peringatan Tersimpan")

    recent_events = get_recent_events(20)

    if recent_events:
        display_events = []

        for event in recent_events:
            if event["jenis_kejadian"] == "drowsiness_alarm":
                jenis = "Alarm Kantuk"
            else:
                jenis = "Menguap"

            probability = event["peluang_kantuk"]

            display_events.append({
                "ID Sesi": event["id_session"],
                "Waktu": event["waktu_kejadian"],
                "Kejadian": jenis,
                "Peluang Kantuk": (
                    f"{probability:.0%}"
                    if probability is not None else "-"
                )
            })

        st.dataframe(
            pd.DataFrame(display_events),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Belum ada riwayat deteksi tersimpan.")

    with st.expander("Lihat Riwayat Sesi"):
        sessions = get_recent_sessions(10)

        if sessions:
            session_data = []

            for session in sessions:
                session_data.append({
                    "ID Sesi": session["id_session"],
                    "Waktu Mulai": session["waktu_mulai"],
                    "Waktu Selesai": (
                        session["waktu_selesai"] or "-"
                    ),
                    "Model": session["nama_model"],
                    "Status": session["status"]
                })

            st.dataframe(
                pd.DataFrame(session_data),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Belum ada sesi tersimpan.")

    st.stop()


try:
    bundle = load_model(model_path)
except Exception as e:
    st.error(f"Model tidak dapat dibuka: {e}")
    st.markdown("Latih model dulu (tanpa fitur pose kepala) dengan perintah:")
    st.code("python 3_train_rf.py --csv features_first60.csv --out results_first60_w10_nopitch --drop pitch",
            language="powershell")
    st.stop()
model, cols, classes = bundle["model"], bundle["features"], bundle["classes"]
drowsy_idx = len(classes) - 1

# Jika Streamlit melakukan rerun saat toggle tetap ON (misalnya pengaturan berubah),
# tutup sesi sebelumnya sebagai interrupted sebelum membuat sesi baru.
previous_session_id = st.session_state.get("active_session_id")
if previous_session_id is not None:
    finish_session(previous_session_id, status="interrupted")
    st.session_state["active_session_id"] = None

cap = cv2.VideoCapture(int(cam))

# Pastikan kamera berhasil dibuka.
if not cap.isOpened():
    cap.release()
    st.error("Kamera tidak dapat dibuka. Periksa indeks kamera.")
    st.stop()

# Membuat sesi baru pada database.
session_id = create_session(
    nama_model=os.path.basename(model_path),
    indeks_kamera=int(cam),
    window_seconds=float(window),
    calibration_seconds=float(calib),
    smoothing_count=int(smooth_n),
    alarm_threshold=float(p_thr)
)
st.session_state["active_session_id"] = session_id

# Status awal dianggap terputus sampai proses selesai secara normal.
session_status = "interrupted"

buf, calib_sig, base = deque(), [], None
t0, last_ui, alarm_on = time.time(), 0.0, False
p_hist, last_sound, last_turn = deque(maxlen=int(smooth_n)), 0.0, -1e9
last_proc = 0.0   # batasi pemrosesan ~15 fps (sama dengan saat pelatihan)
ear_hist, events = deque(maxlen=120), []
open_start, yawn_active, yawn_total, yawn_badge_until = None, False, 0, 0.0
yawn_ph.metric("Menguap (sesi ini)", 0)
label, color = "Kalibrasi", ORANGE
try:
    with make_landmarker() as fm:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                st.error("Kamera tidak terbaca.")
                break
            if time.time() - last_proc < 1 / 15:     # lewati frame agar laju ~15 fps seperti data latih
                continue
            last_proc = time.time()
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
            now, (h, w) = time.time(), frame.shape[:2]
            lm = fm.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (now - t0) * 1000)
            sig = frame_signals(lm, w, h) if lm is not None else (np.nan,) * 3
            # proksi menoleh: posisi hidung (1) di antara tepi wajah kiri (234) dan kanan (454); 0 = menghadap lurus
            yaw_dev = abs((lm[1].x - lm[234].x) / (lm[454].x - lm[234].x + 1e-9) - 0.5) if lm is not None else 0.0
            if lm is not None and yaw_dev > yaw_max:    # wajah menoleh: EAR/MAR tidak valid, abaikan frame ini
                sig = (np.nan,) * 3
                last_turn = now

            if base is None:                                   # ---- fase kalibrasi ----
                if not np.isnan(sig[0]):
                    calib_sig.append(sig)
                left = max(0, int(calib - (now - t0)))
                label, color = f"Kalibrasi {left} dtk: duduk normal", ORANGE
                if now - last_ui >= 1.0:
                    last_ui = now
                    status_ph.markdown("### :orange[Kalibrasi]")
                    prog_ph.progress(min(1.0, (now - t0) / calib), text="Mempelajari kondisi normal pengguna")
                if now - t0 >= calib and len(calib_sig) > 30:
                    arr = np.array(calib_sig)
                    base = (np.nanmedian(arr[:, 0]), np.nanmedian(arr[:, 2]))   # EAR, pitch
                    pit_sd = float(np.nanstd(arr[:, 2]))          # variasi postur alami saat kalibrasi
                    dev_thr = max(0.05, 4 * pit_sd) * gate_k      # batas deviasi postur (menunduk/mendongak)
                    mv_thr = max(0.03, 3 * pit_sd) * gate_k       # batas gerakan kepala dalam satu window
                    mar_hi = max(0.08, float(np.nanmedian(arr[:, 1]) + 5 * np.nanstd(arr[:, 1])))   # mulut dianggap terbuka (bicara)
                    prog_ph.empty()
                    label, color = "Waspada", GREEN
            else:                                              # ---- fase deteksi ----
                buf.append((now, *sig))
                while now - buf[0][0] > window:
                    buf.popleft()
                if now - last_ui >= 1.0 and now - buf[0][0] >= 0.9 * window:
                    last_ui = now
                    a = np.array(buf)
                    fps = (len(a) - 1) / (a[-1, 0] - a[0, 0])
                    ear = fill_gaps(a[:, 1] / base[0], fps)
                    mar = fill_gaps(a[:, 2], fps)
                    pit = fill_gaps(a[:, 3] - base[1], fps)
                    face_ok = np.isnan(ear).mean() <= 0.3
                    dev_now = float(abs(np.nanmean(pit))) if face_ok else 0.0
                    mv_now = float(np.nanstd(pit)) if face_ok else 0.0
                    unstable = face_ok and (dev_now > dev_thr or mv_now > mv_thr)
                    cyc = mouth_cycles(mar, mar_hi, 0.6 * mar_hi) if face_ok else 0
                    talking = face_ok and cyc >= talk_cycles
                    gate_ph.caption(f"Postur: {dev_now:.3f} (batas {dev_thr:.3f}) | Gerak: {mv_now:.3f} (batas {mv_thr:.3f}) | "
                                    f"Mulut: {cyc} siklus (bicara bila >= {talk_cycles})")
                    if face_ok and not unstable and not talking:
                        f = window_features(ear, mar, pit, fps)
                        x = np.array([[f[c] for c in cols]])
                        p = float(model.predict_proba(x)[0][drowsy_idx])
                        p_hist.append(p)
                        p_avg = float(np.mean(p_hist))
                        new_alarm = len(p_hist) >= smooth_n and p_avg >= p_thr
                        
                        if new_alarm and not alarm_on:

                            # Simpan alarm kantuk ke database.
                            add_detection_event(
                                id_session=session_id,
                                jenis_kejadian="drowsiness_alarm",
                                peluang_kantuk=p_avg
                            )

                            # Tetap pertahankan riwayat sementara untuk tampilan live.
                            events.insert(0, {
                                "waktu": datetime.now().strftime("%H:%M:%S"),
                                "kejadian": "Alarm kantuk",
                                "peluang kantuk": f"{p_avg:.0%}"
                            })

                        alarm_on = new_alarm
                        if alarm_on and sound_on and now - last_sound > 3:
                            play_alarm()
                            last_sound = now
                        label, color = ("MENGANTUK, WASPADALAH!", RED) if alarm_on else ("Waspada", GREEN)
                        status_ph.markdown("### :red[MENGANTUK]" if alarm_on else "### :green[WASPADA]")
                        ear_hist.append(f["ear_mean"])
                        metric_ph[0].metric("EAR rata-rata (relatif)", f"{f['ear_mean']:.2f}")
                        metric_ph[1].metric("PERCLOS (ambang 0,9)", f"{f['perclos_90']:.0%}")
                        metric_ph[2].metric("Kedipan / window", f"{f['blink_count']}")
                        metric_ph[3].metric("Peluang kantuk (rata-rata)", f"{p_avg:.0%}")
                        chart_ph.line_chart(pd.DataFrame({"EAR relatif": list(ear_hist)}), height=160)
                        if events:
                            log_ph.dataframe(pd.DataFrame(events[:10]), hide_index=True)
                    else:
                        p_hist.clear()
                        alarm_on = False
                        if unstable:
                            label, color = "Tidak fokus / banyak gerakan", ORANGE
                            status_ph.markdown("### :orange[Tidak fokus / banyak gerakan]")
                        elif talking:
                            label, color = "Sedang berbicara", ORANGE
                            status_ph.markdown("### :blue[Sedang berbicara (kantuk tidak dinilai)]")
                        elif now - last_turn < 3:
                            label, color = "Hadapkan wajah ke kamera", ORANGE
                            status_ph.markdown("### :orange[Hadapkan wajah ke kamera]")
                        else:
                            label, color = "Wajah tidak terdeteksi", ORANGE
                            status_ph.markdown("### :orange[Wajah tidak terdeteksi]")

            # ---- deteksi menguap real-time: per frame, tidak menunggu window 10 detik ----
            mar_now = sig[1]
            if base is not None and not np.isnan(mar_now):
                if mar_now > yawn_thr:
                    if open_start is None:
                        open_start = now
                    elif not yawn_active and now - open_start >= yawn_min:
                        yawn_active = True
                        yawn_total += 1
                        yawn_badge_until = now + 4

                        # Simpan kejadian menguap ke database.
                        add_detection_event(
                            id_session=session_id,
                            jenis_kejadian="yawn",
                            peluang_kantuk=None
                        )

                        # Pertahankan tampilan riwayat live.
                        events.insert(0, {
                            "waktu": datetime.now().strftime("%H:%M:%S"),
                            "kejadian": "Menguap",
                            "peluang kantuk": "-"
                        })
                        log_ph.dataframe(pd.DataFrame(events[:10]), hide_index=True)
                        yawn_ph.metric("Menguap (sesi ini)", yawn_total)
                elif mar_now < 0.8 * yawn_thr:                  # histeresis: mulut sudah menutup
                    open_start, yawn_active = None, False

            draw_overlay(frame, lm, label, color)
            if now < yawn_badge_until:
                cv2.rectangle(frame, (0, 42), (w, 74), (0, 200, 255), -1)
                cv2.putText(frame, "MENGUAP TERDETEKSI", (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            mar_txt = "-" if np.isnan(mar_now) else f"{mar_now:.2f}"
            cv2.putText(frame, f"mulut {mar_txt} (menguap bila > {yawn_thr:.2f} selama {yawn_min:.1f} dtk)", (12, h - 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, f"menoleh {yaw_dev:.2f} (batas {yaw_max:.2f})", (12, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            video.image(frame, channels="BGR")
        else:
            session_status = "completed"

    # Simpan status jika loop selesai atau berhenti membaca frame secara normal.
    # Saat toggle OFF, callback sudah menyelesaikan sesi dan mengosongkan active_session_id.
    active_id = st.session_state.get("active_session_id")
    if active_id == session_id:
        finish_session(session_id, status=session_status)
        st.session_state["active_session_id"] = None

except Exception:
    active_id = st.session_state.get("active_session_id")
    if active_id == session_id:
        finish_session(session_id, status="interrupted")
        st.session_state["active_session_id"] = None
    raise

finally:
    cap.release()
