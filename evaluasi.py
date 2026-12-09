#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EVALUASI hasil deteksi_kerusakan_mobil.py terhadap label dataset Roboflow (format YOLO).

Cara pakai (jalankan di folder yang sama dengan deteksi_kerusakan_mobil.py):
    python evaluasi.py --dataset test
    python evaluasi.py --dataset test --maks 30 --visual 15
    python evaluasi.py --dataset test --maks 30 --mask grabcut --goresan garis   # bandingkan versi lama

Struktur --dataset:   <dataset>/images/*.jpg  dan  <dataset>/labels/*.txt
Nama kelas dibaca dari data.yaml (di folder induk dataset, atau pakai --yaml).

Dua blok hasil:
  A. Label asli          : satu kotak label = satu objek.
  B. Label digabung      : kotak label sejenis yang bersebelahan/bertumpuk dianggap SATU area
                           kerusakan (pada dataset ini satu goresan panjang sering dipecah
                           menjadi beberapa kotak berjajar).
Metrik:
  IoU : tumpang tindih / gabungan kotak (ketat).
  IoP : porsi kotak prediksi yang berada di dalam kotak label (lebih longgar; adil bila
        kontur hasil deteksi lebih kecil daripada kotak label).
"""
import argparse
import os
import re
import sys

import cv2
import numpy as np

import deteksi_kerusakan_mobil as dk

PEMETAAN = {"scratch": "goresan", "gores": "goresan", "dent": "penyok",
            "penyok": "penyok", "rust": "karat", "karat": "karat"}
JARAK_GABUNG = 8   # px: kotak label sejenis yang berjarak <= ini dianggap satu area


def baca_nama_kelas(path_yaml):
    if not path_yaml or not os.path.isfile(path_yaml):
        return {}
    teks = open(path_yaml, encoding="utf-8").read()
    m = re.search(r"names\s*:\s*\[(.*?)\]", teks, re.S)
    if m:
        nama = [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    else:
        m = re.search(r"names\s*:\s*\n((?:\s*-\s*.+\n?)+)", teks)
        nama = [re.sub(r"^\s*-\s*", "", s).strip().strip("'\"")
                for s in m.group(1).splitlines()] if m else []
    return {i: n for i, n in enumerate(nama)}


def jenis_dari_nama(nama):
    n = nama.lower()
    for kunci, jenis in PEMETAAN.items():
        if kunci in n:
            return jenis
    return nama.lower()


def baca_label(path, kelas, w, h):
    """Mengembalikan list (jenis, (x1,y1,x2,y2)) dalam piksel citra."""
    hasil = []
    if not os.path.isfile(path):
        return hasil
    for baris in open(path, encoding="utf-8").read().splitlines():
        p = baris.split()
        if len(p) < 5:
            continue
        cid = int(float(p[0]))
        nilai = list(map(float, p[1:]))
        if len(nilai) == 4:                       # format kotak: xc yc w h
            xc, yc, bw, bh = nilai
            x1, y1, x2, y2 = (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h
        else:                                     # format poligon (segmentasi): x1 y1 x2 y2 ...
            xs, ys = np.array(nilai[0::2]) * w, np.array(nilai[1::2]) * h
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        hasil.append((jenis_dari_nama(kelas.get(cid, str(cid))), (x1, y1, x2, y2)))
    return hasil


def gabung_label(gt):
    """Gabungkan kotak label sejenis yang bersebelahan/bertumpuk menjadi satu area."""
    n = len(gt)
    induk = list(range(n))

    def cari(a):
        while induk[a] != a:
            induk[a] = induk[induk[a]]
            a = induk[a]
        return a

    def dekat(a, b):
        return not (a[2] + JARAK_GABUNG < b[0] or b[2] + JARAK_GABUNG < a[0] or
                    a[3] + JARAK_GABUNG < b[1] or b[3] + JARAK_GABUNG < a[1])

    for i in range(n):
        for j in range(i + 1, n):
            if gt[i][0] == gt[j][0] and dekat(gt[i][1], gt[j][1]):
                induk[cari(i)] = cari(j)

    grup = {}
    for i in range(n):
        grup.setdefault(cari(i), []).append(i)
    hasil = []
    for idx in grup.values():
        kotak = [gt[i][1] for i in idx]
        hasil.append((gt[idx[0]][0], (min(b[0] for b in kotak), min(b[1] for b in kotak),
                                      max(b[2] for b in kotak), max(b[3] for b in kotak))))
    return hasil


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def iop(gt_box, pred_box):
    """Intersection over Prediction: porsi kotak prediksi yang berada di dalam kotak label."""
    ix1, iy1 = max(gt_box[0], pred_box[0]), max(gt_box[1], pred_box[1])
    ix2, iy2 = min(gt_box[2], pred_box[2]), min(gt_box[3], pred_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    luas_pred = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
    return inter / luas_pred if luas_pred > 0 else 0.0


def cocokkan(gt, pred, metrik, ambang, per_kelas):
    """Greedy matching satu-ke-satu berdasar skor tertinggi. Mengembalikan (tp, fp, fn)."""
    pasangan = []
    for i, (jg, bg) in enumerate(gt):
        for j, (jp, bp) in enumerate(pred):
            if per_kelas and jg != jp:
                continue
            v = iou(bg, bp) if metrik == "iou" else iop(bg, bp)
            if v >= ambang:
                pasangan.append((v, i, j))
    pasangan.sort(reverse=True)
    pakai_g, pakai_p, tp = set(), set(), 0
    for _, i, j in pasangan:
        if i in pakai_g or j in pakai_p:
            continue
        pakai_g.add(i)
        pakai_p.add(j)
        tp += 1
    return tp, len(pred) - tp, len(gt) - tp


# (metrik, ambang, per_kelas)
SKEMA = [("iou", 0.1, False), ("iou", 0.3, False), ("iop", 0.5, False), ("iop", 0.5, True)]


def nama_skema(s):
    metrik, ambang, per_kelas = s
    return f"{'IoU' if metrik == 'iou' else 'IoP'} {ambang} | {'per-kelas' if per_kelas else 'semua'}"


def main():
    ap = argparse.ArgumentParser(description="Evaluasi deteksi terhadap label YOLO")
    ap.add_argument("--dataset", required=True, help="folder split, mis. test (berisi images/ dan labels/)")
    ap.add_argument("--yaml", help="path data.yaml (default: cari di folder induk)")
    ap.add_argument("--output", default="hasil_evaluasi")
    ap.add_argument("--maks", type=int, default=0)
    ap.add_argument("--visual", type=int, default=0,
                    help="simpan N gambar perbandingan (hijau=label, kuning=label digabung, merah=prediksi)")
    dk.tambah_argumen_umum(ap)
    args = ap.parse_args()
    dk.terapkan_opsi(args)

    folder_img = os.path.join(args.dataset, "images")
    folder_lbl = os.path.join(args.dataset, "labels")
    if not os.path.isdir(folder_img):
        print(f"Folder tidak ditemukan: {folder_img}")
        sys.exit(1)

    path_yaml = args.yaml or os.path.join(os.path.dirname(os.path.abspath(args.dataset)), "data.yaml")
    kelas = baca_nama_kelas(path_yaml)
    print("Kelas dari data.yaml:", kelas if kelas else "(tidak ditemukan, semua dianggap kelas apa adanya)")
    jenis_dataset = {jenis_dari_nama(n) for n in kelas.values()}
    print("Jenis yang dievaluasi:", sorted(jenis_dataset) if jenis_dataset else "semua")

    ekstensi = (".jpg", ".jpeg", ".png", ".bmp")
    daftar = sorted(f for f in os.listdir(folder_img) if f.lower().endswith(ekstensi))
    if args.maks > 0:
        daftar = daftar[:args.maks]

    os.makedirs(os.path.join(args.output, "visual"), exist_ok=True)
    total = {(g, s): [0, 0, 0] for g in (False, True) for s in SKEMA}
    jml_gt = jml_gt_gabung = jml_pred = 0
    # rincian per jenis (label asli): [jumlah label, jumlah prediksi, TP@IoU0.1, TP@IoP0.5]
    per_jenis = {j: [0, 0, 0, 0] for j in sorted(jenis_dataset)}

    for n, nama in enumerate(daftar, 1):
        citra_asli = dk.muat_citra(os.path.join(folder_img, nama))
        try:
            hasil = dk.proses(citra_asli)
        except Exception as e:
            print(f"[GAGAL] {nama}: {e}")
            continue
        h, w = hasil["citra"].shape[:2]
        lbl = os.path.join(folder_lbl, os.path.splitext(nama)[0] + ".txt")
        gt = baca_label(lbl, kelas, w, h)
        gt_g = gabung_label(gt)
        pred = []
        for d in hasil["deteksi"]:
            # jenis yang tidak ada di dataset (mis. karat) tidak ikut dievaluasi
            if jenis_dataset and d["jenis"] not in jenis_dataset:
                continue
            x, y, bw, bh = cv2.boundingRect(d["kontur"])
            pred.append((d["jenis"], (x, y, x + bw, y + bh)))
        for j, acc in per_jenis.items():
            gt_j = [g for g in gt if g[0] == j]
            pr_j = [p for p in pred if p[0] == j]
            acc[0] += len(gt_j)
            acc[1] += len(pr_j)
            acc[2] += cocokkan(gt_j, pr_j, "iou", 0.1, False)[0]
            acc[3] += cocokkan(gt_j, pr_j, "iop", 0.5, False)[0]
        jml_gt += len(gt)
        jml_gt_gabung += len(gt_g)
        jml_pred += len(pred)
        for g in (False, True):
            for s in SKEMA:
                tp, fp, fn = cocokkan(gt_g if g else gt, pred, *s)
                t = total[(g, s)]
                t[0] += tp
                t[1] += fp
                t[2] += fn

        if n <= args.visual:
            gbr = hasil["citra"].copy()
            for _, (x1, y1, x2, y2) in gt_g:
                cv2.rectangle(gbr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 1)
            for _, (x1, y1, x2, y2) in gt:
                cv2.rectangle(gbr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            for _, (x1, y1, x2, y2) in pred:
                cv2.rectangle(gbr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.imwrite(os.path.join(args.output, "visual", nama.rsplit(".", 1)[0] + ".png"), gbr)
        if n % 10 == 0 or n == len(daftar):
            print(f"  {n}/{len(daftar)} foto")

    aktif = ",".join(k for k, v in dk.AKTIF.items() if v)
    pengaturan = (f"mask={dk.MODE_MASK} goresan={dk.GORESAN_MODE} "
                  f"topk={dk.TOPK['goresan']}/{dk.TOPK['penyok']}/{dk.TOPK['karat']} "
                  f"rel={dk.GORESAN_REL} aktif={aktif} "
                  f"gabung={getattr(dk, 'GABUNG_IOU', '-')} dalam={getattr(dk, 'GABUNG_DALAM', '-')} "
                  f"rel_luas={getattr(dk, 'MIN_REL_LUAS', '-')}")
    baris = [f"Pengaturan: {pengaturan}",
             f"Foto: {len(daftar)} | label asli: {jml_gt} | label digabung: {jml_gt_gabung} "
             f"| prediksi: {jml_pred}"]
    for g, judul in ((False, "A. LABEL ASLI (satu kotak = satu objek)"),
                     (True, "B. LABEL DIGABUNG (kotak berdekatan = satu area)")):
        baris += ["", judul,
                  f"{'Skema':22s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s}"]
        for s in SKEMA:
            tp, fp, fn = total[(g, s)]
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            baris.append(f"{nama_skema(s):22s} {tp:5d} {fp:5d} {fn:5d} {prec:6.3f} {rec:6.3f} {f1:6.3f}")
    if per_jenis:
        baris += ["", "C. RINCIAN PER JENIS (label asli)",
                  f"{'Jenis':12s} {'Label':>6s} {'Prediksi':>9s} {'Kena IoU0.1':>12s} {'Kena IoP0.5':>12s}"]
        for j, (n_gt, n_pr, tp1, tp2) in per_jenis.items():
            baris.append(f"{j:12s} {n_gt:6d} {n_pr:9d} {tp1:12d} {tp2:12d}")
    teks = "\n".join(baris)
    print("\n=== HASIL EVALUASI ===\n" + teks)
    with open(os.path.join(args.output, "evaluasi.txt"), "w", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(f"\nTersimpan di: {os.path.join(args.output, 'evaluasi.txt')}")


if __name__ == "__main__":
    main()
