"""Fungsi bersama: sinyal wajah dari MediaPipe Face Mesh + fitur per window."""
import os
import urllib.request

import numpy as np
import pandas as pd

# ---- Indeks landmark MediaPipe Face Mesh ----
R_EYE = [33, 160, 158, 133, 153, 144]    # p1..p6 mata kanan
L_EYE = [362, 385, 387, 263, 373, 380]   # p1..p6 mata kiri
MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 61, 291
NOSE, CHIN = 1, 152

# ---- Ambang (tuning setelah melihat plot sinyal dari data kalian) ----
EAR_CLOSED = 0.70      # ambang untuk mendeteksi EVENT kedipan/penutupan mata (durasi, jumlah)
PERCLOS_THRS = (0.6, 0.7, 0.8, 0.9)   # ambang-ambang PERCLOS (proporsi waktu EAR ternormalisasi < ambang)
MAR_OPEN = 0.50        # MAR mentah > ini => mulut terbuka lebar
YAWN_MIN_SEC = 1.0     # mulut terbuka lebar minimal selama ini => dihitung menguap
BLINK_MIN_SEC, BLINK_MAX_SEC = 0.05, 0.8   # penutupan mata di luar rentang ini bukan kedipan biasa

FEATURE_COLS = (
    ["ear_mean", "ear_std", "ear_min"]
    + [f"perclos_{round(t * 100)}" for t in PERCLOS_THRS]
    + [
    "blink_count", "blink_dur_mean", "closure_max",
    "mar_mean", "mar_std", "mar_max", "mouth_open_frac", "yawn_count",
    "pitch_mean", "pitch_std",
    ]
)


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def ensure_model(path=MODEL_PATH):
    """Unduh model Face Landmarker (sekali saja) jika belum ada di folder proyek."""
    if not os.path.exists(path):
        print(f"Mengunduh model MediaPipe ke {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path + ".part")
        os.replace(path + ".part", path)
    return path


class FaceLandmarkExtractor:
    """Pembungkus MediaPipe Face Landmarker (Tasks API, mode VIDEO).
    detect(rgb_frame, timestamp_ms) -> daftar 478 landmark, atau None jika wajah tidak terdeteksi."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, rgb, timestamp_ms):
        ts = int(timestamp_ms)
        if ts <= self._last_ts:            # timestamp wajib naik terus
            ts = self._last_ts + 1
        self._last_ts = ts
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(img, ts)
        return res.face_landmarks[0] if res.face_landmarks else None

    def close(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_landmarker():
    return FaceLandmarkExtractor()


def _d(a, b):
    return float(np.linalg.norm(a - b))


def _ear(p):
    # p: 6 titik (p1..p6). EAR = (|p2-p6| + |p3-p5|) / (2*|p1-p4|)
    return (_d(p[1], p[5]) + _d(p[2], p[4])) / (2 * _d(p[0], p[3]) + 1e-9)


def frame_signals(lm, w, h):
    """lm: list landmark MediaPipe (koordinat ternormalisasi). Return (EAR, MAR, pitch_proxy)."""
    def pts(idx):
        return np.array([[lm[i].x * w, lm[i].y * h] for i in idx])

    ear = (_ear(pts(R_EYE)) + _ear(pts(L_EYE))) / 2
    top, bot, left, right = pts([MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT])
    mar = _d(top, bot) / (_d(left, right) + 1e-9)
    # Proxy pitch: posisi hidung relatif terhadap garis mata -> dagu (naik/turun saat kepala mengangguk)
    nose, chin, r_eye, l_eye = pts([NOSE, CHIN, 33, 263])
    eye_y = (r_eye[1] + l_eye[1]) / 2
    pitch = (nose[1] - eye_y) / max(chin[1] - eye_y, 1e-6)
    return ear, mar, pitch


def fill_gaps(x, fps, max_gap_sec=0.5):
    """Interpolasi linear untuk gap pendek (wajah tak terdeteksi sesaat)."""
    s = pd.Series(np.asarray(x, dtype=float))
    limit = max(1, int(max_gap_sec * fps))
    return s.interpolate(limit=limit, limit_area="inside").to_numpy()


def run_lengths(mask):
    """Panjang (jumlah frame) setiap rentetan True berurutan."""
    m = np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]])
    d = np.diff(m)
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def window_features(ear_n, mar, pitch, fps):
    """Hitung fitur untuk satu window.
    ear_n : EAR ternormalisasi per subjek, mar : MAR mentah, pitch : proxy pitch (relatif baseline)."""
    valid = ~np.isnan(ear_n)
    n_valid = max(int(valid.sum()), 1)

    closed = (ear_n < EAR_CLOSED) & valid
    durs = run_lengths(closed) / fps
    blinks = durs[(durs >= BLINK_MIN_SEC) & (durs <= BLINK_MAX_SEC)]

    opened = (mar > MAR_OPEN) & ~np.isnan(mar)
    yawns = run_lengths(opened) / fps

    return {
        "ear_mean": np.nanmean(ear_n),
        "ear_std": np.nanstd(ear_n),
        "ear_min": np.nanmin(ear_n),
        **{f"perclos_{round(t * 100)}": float(((ear_n < t) & valid).sum() / n_valid) for t in PERCLOS_THRS},
        "blink_count": int(len(blinks)),
        "blink_dur_mean": float(blinks.mean()) if len(blinks) else 0.0,
        "closure_max": float(durs.max()) if len(durs) else 0.0,
        "mar_mean": np.nanmean(mar),
        "mar_std": np.nanstd(mar),
        "mar_max": np.nanmax(mar),
        "mouth_open_frac": opened.sum() / n_valid,
        "yawn_count": int((yawns >= YAWN_MIN_SEC).sum()),
        "pitch_mean": np.nanmean(pitch),
        "pitch_std": np.nanstd(pitch),
    }
