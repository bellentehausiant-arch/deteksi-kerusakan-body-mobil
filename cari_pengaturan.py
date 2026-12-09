#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARI PENGATURAN TERBAIK untuk deteksi_kerusakan_mobil.py

Mencoba beberapa kombinasi pengaturan sekaligus pada satu folder dataset, lalu menampilkan
tabel perbandingannya (diurutkan dari F1 tertinggi). Letakkan di folder yang sama dengan
deteksi_kerusakan_mobil.py dan evaluasi.py.

Aturan main supaya angkanya jujur:
  1. Cari pengaturan di folder TRAIN :   python cari_pengaturan.py --dataset train --maks 40
  2. Ukur hasil akhirnya di folder TEST memakai pengaturan pemenang (lewat evaluasi.py).
     Jangan memilih pengaturan berdasarkan folder test, karena angkanya jadi terlalu optimistis.

Ukuran yang dipakai: IoU >= 0.3, semua jenis. Dua tabel:
  B = label digabung (kotak label yang bersebelahan dianggap satu area)  <- patokan utama
  A = label asli (satu kotak label = satu objek)
"""
import argparse
import csv
import itertools
import os
import sys
import time

import deteksi_kerusakan_mobil as dk
import evaluasi as ev


def muat_data(dataset, path_yaml, maks):
    folder_img = os.path.join(dataset, "images")
    folder_lbl = os.path.join(dataset, "labels")
    if not os.path.isdir(folder_img):
        print(f"Folder tidak ditemukan: {folder_img}")
        sys.exit(1)
    yaml = path_yaml or os.path.join(os.path.dirname(os.path.abspath(dataset)), "data.yaml")
    kelas = ev.baca_nama_kelas(yaml)
    jenis_dataset = {ev.jenis_dari_nama(n) for n in kelas.values()}
    daftar = sorted(f for f in os.listdir(folder_img)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    if maks > 0:
        daftar = daftar[:maks]
    data = []
    for nama in daftar:
        citra = dk.muat_citra(os.path.join(folder_img, nama))
        h, w = dk.ubah_ukuran(citra).shape[:2]
        gt = ev.baca_label(os.path.join(folder_lbl, os.path.splitext(nama)[0] + ".txt"), kelas, w, h)
        data.append((nama, citra, gt, ev.gabung_label(gt)))
    return data, jenis_dataset


def skor(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def jalankan(data, jenis_dataset, cfg):
    dk.MODE_MASK = cfg["mask"]
    dk.GORESAN_REL = cfg["rel"]
    dk.AKTIF["penyok"] = cfg["penyok"]
    tot = {"A": [0, 0, 0], "B": [0, 0, 0]}
    n_pred = 0
    for nama, citra, gt, gt_g in data:
        try:
            hasil = dk.proses(citra)
        except Exception as e:
            print(f"   [GAGAL] {nama}: {e}")
            continue
        pred = []
        for d in hasil["deteksi"]:
            if jenis_dataset and d["jenis"] not in jenis_dataset:
                continue
            x, y, bw, bh = dk.cv2.boundingRect(d["kontur"])
            pred.append((d["jenis"], (x, y, x + bw, y + bh)))
        n_pred += len(pred)
        for kunci, g in (("A", gt), ("B", gt_g)):
            tp, fp, fn = ev.cocokkan(g, pred, "iou", 0.3, False)
            t = tot[kunci]
            t[0] += tp
            t[1] += fp
            t[2] += fn
    return tot, n_pred


def main():
    ap = argparse.ArgumentParser(description="Cari pengaturan terbaik deteksi kerusakan")
    ap.add_argument("--dataset", required=True, help="folder split, mis. train (berisi images/ dan labels/)")
    ap.add_argument("--yaml", help="path data.yaml (default: cari di folder induk)")
    ap.add_argument("--maks", type=int, default=40, help="jumlah foto yang dipakai (default 40)")
    ap.add_argument("--grabcut", action="store_true", help="ikut mencoba mask grabcut (lebih lambat)")
    ap.add_argument("--output", default="hasil_pencarian.csv")
    args = ap.parse_args()

    asli = (dk.MODE_MASK, dk.GORESAN_REL, dk.AKTIF["penyok"])
    data, jenis_dataset = muat_data(args.dataset, args.yaml, args.maks)
    n_lbl = sum(len(g) for _, _, g, _ in data)
    print(f"{len(data)} foto, {n_lbl} label, jenis: {sorted(jenis_dataset)}")

    masks = ["warna", "none"] + (["grabcut"] if args.grabcut else [])
    kombinasi = [{"mask": m, "penyok": p, "rel": r}
                 for m, p, r in itertools.product(masks, (False, True), (0.5, 0.25, 0.0))]
    print(f"Mencoba {len(kombinasi)} kombinasi, mohon tunggu...\n")

    baris = []
    t0 = time.time()
    for i, cfg in enumerate(kombinasi, 1):
        tot, n_pred = jalankan(data, jenis_dataset, cfg)
        pB, rB, fB = skor(*tot["B"])
        pA, rA, fA = skor(*tot["A"])
        baris.append({**cfg, "prediksi": n_pred, "B_tp": tot["B"][0], "B_prec": pB, "B_rec": rB,
                      "B_f1": fB, "A_f1": fA})
        print(f"  [{i}/{len(kombinasi)}] mask={cfg['mask']:<8s} penyok={'on ' if cfg['penyok'] else 'off'} "
              f"rel={cfg['rel']:<4} -> F1(B)={fB:.3f}  ({time.time() - t0:.0f} detik)")

    dk.MODE_MASK, dk.GORESAN_REL, dk.AKTIF["penyok"] = asli

    baris.sort(key=lambda r: r["B_f1"], reverse=True)
    print("\n=== PERINGKAT (label digabung, IoU >= 0.3) ===")
    print(f"{'No':>2} {'mask':<8s} {'penyok':<6s} {'rel':<5s} {'pred':>5s} {'TP':>4s} "
          f"{'Prec':>6s} {'Rec':>6s} {'F1(B)':>6s} {'F1(A)':>6s}")
    for no, r in enumerate(baris, 1):
        print(f"{no:>2} {r['mask']:<8s} {'on' if r['penyok'] else 'off':<6s} {r['rel']:<5} "
              f"{r['prediksi']:5d} {r['B_tp']:4d} {r['B_prec']:6.3f} {r['B_rec']:6.3f} "
              f"{r['B_f1']:6.3f} {r['A_f1']:6.3f}")

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mask", "penyok", "rel", "prediksi", "B_tp", "B_prec", "B_rec", "B_f1", "A_f1"])
        for r in baris:
            w.writerow([r["mask"], int(r["penyok"]), r["rel"], r["prediksi"], r["B_tp"],
                        f"{r['B_prec']:.3f}", f"{r['B_rec']:.3f}", f"{r['B_f1']:.3f}", f"{r['A_f1']:.3f}"])
    b = baris[0]
    print(f"\nTabel tersimpan di: {args.output}")
    print("Pengaturan terbaik di dataset ini -> jalankan evaluasi di folder test dengan:")
    print(f"  python evaluasi.py --dataset test --maks 30 --mask {b['mask']} "
          f"--penyok {'on' if b['penyok'] else 'off'} --rel {b['rel']} --output eval_final")


if __name__ == "__main__":
    main()
