import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from drowsy_common import window_features, fill_gaps, FEATURE_COLS


def norm_fold(s):
    """Fold1_part1 & Fold1_part2 -> Fold1 (fold resmi dataset)."""
    m = re.match(r"(?i)(fold\d+)", s)
    return m.group(1).capitalize() if m else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="features.csv")
    ap.add_argument("--window", type=float, default=5.0, help="panjang window (detik)")
    ap.add_argument("--step", type=float, default=2.5, help="geser window (detik)")
    ap.add_argument("--max-missing", type=float, default=0.3,
                    help="window dibuang jika frame tanpa wajah > proporsi ini")
    ap.add_argument("--classes", choices=["binary", "three"], default="binary",
                    help="binary: alert(0) vs drowsy(1), low-vigilant dibuang | three: 3 kelas")
    ap.add_argument("--baseline", choices=["alert", "all", "first"], default="alert",
                    help="alert: median video alert subjek | all: median semua video subjek | "
                         "first: median N detik PERTAMA video itu sendiri (meniru kalibrasi awal sesi, "
                         "sesuai dashboard; segmen kalibrasi tidak ikut dievaluasi)")
    ap.add_argument("--calib-sec", type=float, default=20.0,
                    help="durasi kalibrasi (detik) untuk --baseline first")
    args = ap.parse_args()

    recs = []
    for f in sorted(Path(args.cache).glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        recs.append(dict(subject=str(d["subject"]), fold=norm_fold(str(d["fold"])), label=int(d["label"]),
                         fps=float(d["fps"]), video=str(d["video"]),
                         ear=d["ear"], mar=d["mar"], pitch=d["pitch"]))
    df = pd.DataFrame(recs)
    print(f"{len(df)} video, {df.subject.nunique()} subjek")

    label_map = {0: 0, 10: 1} if args.classes == "binary" else {0: 0, 5: 1, 10: 2}

    # Baseline per subjek (median EAR & pitch) -> mengatasi perbedaan bentuk mata antar orang
    base = {}
    for subj, g in (df.groupby("subject") if args.baseline != "first" else []):
        pool = g[g.label == 0] if (args.baseline == "alert" and (g.label == 0).any()) else g
        e = np.nanmedian(np.concatenate(pool.ear.tolist()))
        p = np.nanmedian(np.concatenate(pool.pitch.tolist()))
        base[subj] = (e, p)

    rows = []
    for _, r in df.iterrows():
        if r.label not in label_map:
            continue
        fps = r.fps
        start = 0
        if args.baseline == "first":     # kalibrasi dari N detik pertama video itu sendiri
            n0 = int(args.calib_sec * fps)
            b_e, b_p = np.nanmedian(r.ear[:n0]), np.nanmedian(r.pitch[:n0])
            start = n0                   # segmen kalibrasi tidak ikut dievaluasi
            if np.isnan(b_e):
                print(f"[skip] kalibrasi gagal (wajah tidak terdeteksi): {r.video}")
                continue
        else:
            b_e, b_p = base[r.subject]
        ear = fill_gaps(r.ear / b_e, fps)
        mar = fill_gaps(r.mar, fps)
        pit = fill_gaps(r.pitch - b_p, fps)
        W, S = int(args.window * fps), max(1, int(args.step * fps))
        for s in range(start, len(ear) - W + 1, S):
            e, m, p = ear[s:s + W], mar[s:s + W], pit[s:s + W]
            if np.isnan(e).mean() > args.max_missing:
                continue
            row = window_features(e, m, p, fps)
            row.update(subject=r.subject, fold=r.fold, video=r.video,
                       t_start=round(s / fps, 2), label=label_map[r.label])
            rows.append(row)

    out = pd.DataFrame(rows)[["subject", "fold", "video", "t_start"] + FEATURE_COLS + ["label"]]
    out.to_csv(args.out, index=False)
    print(f"{len(out)} window disimpan ke {args.out}")
    print("Distribusi kelas:\n", out.label.value_counts().sort_index())


if __name__ == "__main__":
    main()
