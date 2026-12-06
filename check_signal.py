"""Cek cepat hasil tahap 1: statistik + plot EAR/MAR dari file cache (.npz).

Contoh (bandingkan alert vs low vigilant vs drowsy milik satu subjek):
    python check_signal.py cache/Fold1_part1_01_0.npz cache/Fold1_part1_01_5.npz cache/Fold1_part1_01_10.npz
Opsi: --start 120 --seconds 60  (plot 60 detik mulai detik ke-120)
Hasil gambar: check_signal.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drowsy_common import fill_gaps, run_lengths, EAR_CLOSED, MAR_OPEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--start", type=float, default=60.0, help="mulai plot dari detik ke-... ")
    ap.add_argument("--seconds", type=float, default=60.0, help="panjang plot (detik)")
    ap.add_argument("--out", default="check_signal.png")
    ap.add_argument("--thresholds", default="0.6,0.7,0.8,0.9",
                    help="ambang EAR ternormalisasi yang dicoba untuk PERCLOS (pisahkan dengan koma)")
    args = ap.parse_args()

    data = [np.load(f, allow_pickle=False) for f in args.files]
    labels = [int(d["label"]) for d in data]
    # baseline EAR: dari video alert (label 0) kalau ikut diberikan, jika tidak dari video itu sendiri
    alert = [d for d, l in zip(data, labels) if l == 0]
    base_all = np.nanmedian(alert[0]["ear"]) if alert else None

    n = len(data)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 6), squeeze=False, sharey="row")
    rows = []
    print(f"{'file':34s} lbl  fps  menit  hilang%  EARmed  PERCLOS  tutup/mnt  durasi_rata(dtk)  MARp95")
    for j, (f, d, lab) in enumerate(zip(args.files, data, labels)):
        fps, ear, mar = float(d["fps"]), d["ear"], d["mar"]
        base = base_all if base_all is not None else np.nanmedian(ear)
        ear_n = fill_gaps(ear / base, fps)
        rows.append((Path(f).name, lab, ear_n))
        closed = (ear_n < EAR_CLOSED) & ~np.isnan(ear_n)
        durs = run_lengths(closed) / fps
        minutes = len(ear) / fps / 60
        print(f"{Path(f).name:34s} {lab:3d} {fps:4.1f} {minutes:5.1f}  {np.isnan(ear).mean()*100:6.1f}  "
              f"{np.nanmedian(ear):6.3f}  {closed.mean():7.3f}  {len(durs)/minutes:9.1f}  "
              f"{(durs.mean() if len(durs) else 0):16.2f}  {np.nanpercentile(mar, 95):6.3f}")

        a, b = int(args.start * fps), int((args.start + args.seconds) * fps)
        t = np.arange(len(ear))[a:b] / fps
        ax = axes[0, j]; ax.plot(t, ear_n[a:b], lw=0.8); ax.axhline(EAR_CLOSED, color="r", ls="--", lw=0.8)
        ax.set_title(f"{Path(f).stem}  (label {lab})", fontsize=9); ax.set_ylabel("EAR ternormalisasi")
        ax = axes[1, j]; ax.plot(t, mar[a:b], lw=0.8, color="tab:green"); ax.axhline(MAR_OPEN, color="r", ls="--", lw=0.8)
        ax.set_ylabel("MAR"); ax.set_xlabel("detik")
    thrs = [float(x) for x in args.thresholds.split(",")]
    print("\nPERCLOS (proporsi waktu EAR ternormalisasi di bawah ambang):")
    print(f"{'file':34s} lbl " + " ".join(f"<{t:.2f}".rjust(8) for t in thrs) + "   EAR_mean  EAR_std")
    for name, lab, e in rows:
        v = e[~np.isnan(e)]
        print(f"{name:34s} {lab:3d} " + " ".join(f"{(v < t).mean():8.3f}" for t in thrs)
              + f"   {v.mean():8.3f}  {v.std():7.3f}")
    fig.tight_layout(); fig.savefig(args.out, dpi=150)
    print(f"\nGambar disimpan: {args.out}")


if __name__ == "__main__":
    main()
