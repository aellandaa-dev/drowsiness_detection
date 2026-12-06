import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from drowsy_common import make_landmarker, frame_signals

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def parse_meta(path: Path):
    """Ambil label, fold, subjek dari struktur folder.
    ASUMSI: .../<FoldX>/<id_subjek>/<label>.mp4 (label = 0, 5, atau 10).
    Sesuaikan fungsi ini kalau struktur folder dataset kamu berbeda."""
    m = re.search(r"\d+", path.stem)
    label = int(m.group()) if m else -1
    # sisa nama file setelah angka label, mis. "10_1" -> "_1" (agar video berlabel sama tidak saling timpa)
    suffix = re.sub(r"[^A-Za-z0-9]+", "_", path.stem[m.end():]) if m else ""
    part = next((p for p in path.parts if re.match(r"(?i)fold\d+", p)), "NA")   # mis. "Fold1_part1"
    fm = re.match(r"(?i)(fold\d+)", part)
    fold = fm.group(1).capitalize() if fm else part      # Fold1_part1 & Fold1_part2 -> "Fold1"
    subject = f"{part}_{path.parent.name}".replace(" ", "")
    return subject, fold, label, suffix


def process(video: Path, target_fps: float, max_width: int):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / target_fps))
    eff_fps = fps / step
    ear, mar, pit = [], [], []
    i = 0
    with make_landmarker() as fm:
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if w > max_width:
                    s = max_width / w
                    frame = cv2.resize(frame, (max_width, int(h * s)))
                    h, w = frame.shape[:2]
                lm = fm.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), len(ear) * 1000.0 / eff_fps)
                if lm is not None:
                    e, m, p = frame_signals(lm, w, h)
                else:
                    e = m = p = np.nan   # wajah tidak terdeteksi
                ear.append(e); mar.append(m); pit.append(p)
            i += 1
    cap.release()
    return np.array(ear), np.array(mar), np.array(pit), eff_fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder utama dataset UTA-RLDD")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--target-fps", type=float, default=15.0,
                    help="frame yang diproses per detik (lebih tinggi = kedipan lebih akurat, tapi lebih lambat)")
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="proses N video pertama saja (untuk uji coba)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in Path(args.root).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if args.limit:
        videos = videos[:args.limit]
    print(f"{len(videos)} video ditemukan")

    for v in tqdm(videos):
        subject, fold, label, suffix = parse_meta(v)
        if label not in (0, 5, 10):
            print(f"[skip] label tidak dikenali: {v}")
            continue
        dst = out / f"{subject}_{label}{suffix}.npz"
        if dst.exists():
            continue
        ear, mar, pit, fps = process(v, args.target_fps, args.max_width)
        np.savez_compressed(dst, ear=ear, mar=mar, pitch=pit, fps=fps,
                            subject=subject, fold=fold, label=label, video=str(v))
        miss = np.isnan(ear).mean() * 100 if len(ear) else 100
        tqdm.write(f"{v.name}: {len(ear)} frame, wajah hilang {miss:.1f}%")


if __name__ == "__main__":
    main()
