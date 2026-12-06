import argparse
import time
from collections import deque

import cv2
import joblib
import numpy as np

from drowsy_common import make_landmarker, frame_signals, window_features, fill_gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/rf_drowsiness.joblib")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--calib", type=float, default=20.0, help="durasi kalibrasi awal (detik)")
    ap.add_argument("--alarm-after", type=int, default=2, help="jumlah prediksi 'kantuk' berturut-turut sebelum alarm")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, cols, classes = bundle["model"], bundle["features"], bundle["classes"]
    drowsy_idx = len(classes) - 1

    cap = cv2.VideoCapture(args.camera)
    buf, calib, base = deque(), [], None
    t0, last_pred, streak = time.time(), 0.0, 0
    status, color = "", (0, 255, 0)

    with make_landmarker() as fm:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            h, w = frame.shape[:2]
            lm = fm.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (now - t0) * 1000)
            sig = (np.nan,) * 3
            if lm is not None:
                sig = frame_signals(lm, w, h)

            if base is None:  # ---- fase kalibrasi ----
                if not np.isnan(sig[0]):
                    calib.append(sig)
                if now - t0 >= args.calib and len(calib) > 30:
                    arr = np.array(calib)
                    base = (np.nanmedian(arr[:, 0]), np.nanmedian(arr[:, 2]))  # EAR, pitch
                status, color = f"Kalibrasi {max(0, int(args.calib - (now - t0)))} dtk - mata terbuka, lihat ke depan", (0, 255, 255)
            else:             # ---- fase deteksi ----
                buf.append((now, *sig))
                while buf and now - buf[0][0] > args.window:
                    buf.popleft()
                if now - last_pred >= 1.0 and now - buf[0][0] >= 0.9 * args.window:
                    last_pred = now
                    a = np.array(buf)
                    fps = (len(a) - 1) / (a[-1, 0] - a[0, 0])
                    ear = fill_gaps(a[:, 1] / base[0], fps)
                    mar = fill_gaps(a[:, 2], fps)
                    pit = fill_gaps(a[:, 3] - base[1], fps)
                    if np.isnan(ear).mean() <= 0.3:
                        f = window_features(ear, mar, pit, fps)
                        pred = int(model.predict(np.array([[f[c] for c in cols]]))[0])
                        streak = streak + 1 if pred == drowsy_idx else 0
                        status = f"{classes[pred]}  | PERCLOS {f['perclos_80']:.2f}  kedip {f['blink_count']}"
                        color = (0, 0, 255) if pred == drowsy_idx else (0, 255, 0)
                    else:
                        status, color = "Wajah tidak terdeteksi", (0, 165, 255)
                if streak >= args.alarm_after:
                    cv2.putText(frame, "AWAS: PENGEMUDI MENGANTUK!", (20, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("Deteksi Kantuk", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
