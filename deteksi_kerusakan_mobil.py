#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DETEKSI KERUSAKAN BODY MOBIL BERBASIS PENGOLAHAN CITRA
(OpenCV + NumPy, metode pengolahan citra klasik, tanpa deep learning)

Jenis kerusakan yang dideteksi:
  1. Goresan (scratch)  -> kelompok struktur tipis      (Black-Hat/Top-Hat + Canny + penggabungan)
  2. Penyok  (dent)     -> anomali pencahayaan lokal    (koreksi iluminasi + z-score NumPy)
  3. Karat   (rust)     -> warna oranye-coklat          (segmentasi HSV)

Pipeline:
  Citra -> Resize -> Segmentasi area body (warna dominan / GrabCut)
        -> Praproses (grayscale, CLAHE, Gaussian blur)
        -> Deteksi tiap kerusakan -> Morfologi -> Filter kontur
        -> Pemeringkatan (top-K per jenis) -> Anotasi & laporan

Cara pakai:
  python deteksi_kerusakan_mobil.py --demo
  python deteksi_kerusakan_mobil.py --input mobil.jpg --tampilkan
  python deteksi_kerusakan_mobil.py --folder dataset --maks 10
  python deteksi_kerusakan_mobil.py --input mobil.jpg --mask grabcut      # cara membatasi body
  python deteksi_kerusakan_mobil.py --input mobil.jpg --goresan garis     # mode goresan versi lama
  python deteksi_kerusakan_mobil.py --folder dataset --penyok on --rel 0   # perilaku lengkap (precision lebih rendah)

Kebutuhan:  pip install opencv-python numpy
"""

import argparse
import os
import sys

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# KONFIGURASI (silakan disesuaikan dengan kondisi foto)
# ----------------------------------------------------------------------------
LEBAR_KERJA = 900            # citra di-resize ke lebar ini agar parameter konsisten

# Pembatasan area body: "warna" (warna dominan), "grabcut", atau "none" (seluruh citra)
MODE_MASK = "warna"
EROSI_MASK = {"none": 0, "grabcut": 12, "warna": 10}   # px, menjauhkan deteksi dari tepi mask
JARAK_WARNA = 28             # toleransi kemiripan warna body (Lab berbobot); naik = mask lebih luas
LUBANG_MAKS = 0.015          # lubang di dalam mask (goresan, stiker) < sekian bagian citra ikut diisi

# Goresan
GORESAN_MODE = "kelompok"    # "kelompok" (gerombolan goresan) atau "garis" (satu garis lurus, versi lama)
GORESAN_KERNEL = 15          # ukuran kernel Black-Hat (harus > lebar goresan)
GORESAN_THRESH = 25          # ambang respon Black-Hat
GORESAN_MIN_PANJANG = 25     # sisi terpanjang minimum (piksel)
GORESAN_GABUNG = 25          # jarak penggabungan goresan berdekatan (mode kelompok)
GORESAN_MIN_PIKSEL = 60      # jumlah piksel garis minimum dalam satu kelompok
GORESAN_MIN_RASIO = 3.0      # rasio panjang/lebar minimum (hanya mode garis)
PECAH_LUAS = 0.0             # kelompok goresan yang kotaknya > sekian bagian luas citra dipecah ulang dengan
                             # kernel penggabung lebih kecil (0 = nonaktif). Mencegah goresan menyatu dengan ban/velg/latar

# Penyok
PENYOK_SIGMA_BG = 45         # sigma Gaussian untuk estimasi iluminasi latar
PENYOK_Z = 2.2               # ambang z-score anomali
PENYOK_MIN_LUAS = 600        # luas minimum (piksel^2)
PENYOK_MAX_LUAS_RASIO = 0.15 # luas maksimum terhadap luas body

# Karat
KARAT_HSV_BAWAH = np.array([5, 90, 50], dtype=np.uint8)
KARAT_HSV_ATAS = np.array([22, 255, 200], dtype=np.uint8)
KARAT_MIN_LUAS = 150

# Pengecualian objek yang jelas bukan cat (lampu, tangan, ban, lubang roda)
KECUALI_NON_CAT = True       # False = perilaku lama (semua yang masuk mask body dianalisis)
NETRAL_S_MAKS = 60           # cat dianggap netral (perak/putih/abu/hitam) bila median saturasi body < ini
SATURASI_LEBIH = 55          # piksel yang saturasinya > saturasi body + ini dianggap bukan cat (hanya cat netral)
GELAP_REL = 0.5              # piksel yang kecerahannya < sekian x kecerahan body dianggap bukan cat (ban, lubang roda)
JARAK_KECUALI = 15           # px, area bukan-cat diperluas sekian agar tepinya (sumber goresan palsu) ikut dibuang
FOKUS_SATU = False           # True = tampilkan hanya satu kerusakan terkuat per foto (dipakai aplikasi web)
LAMPU_MIN_LUAS = 0.002      # gumpalan jenuh/merah yang luasnya >= sekian bagian citra dianggap lampu atau objek besar
KARAT_KULIT_V = 150         # gumpalan karat dengan median V di atas ini DAN S di bawah KARAT_KULIT_S dianggap kulit/pantulan
KARAT_KULIT_S = 150

# Jumlah deteksi terkuat yang dipertahankan per foto untuk tiap jenis (0 = tanpa batas)
TOPK ={"goresan": 2, "penyok": 1, "karat": 3}

# Penyaringan tambahan (hasil evaluasi: menaikkan precision tanpa mengubah deteksi dasar)
GORESAN_REL = 0.5            # buang goresan dengan skor < GORESAN_REL x skor goresan terkuat di foto (0 = nonaktif)
AKTIF = {"goresan": True,    # jenis kerusakan yang dijalankan
         "penyok": False,    # detektor penyok masih lemah (F1 < 0.1 pada dataset Roboflow) -> aktifkan dgn --penyok on
         "karat": True}

# Pembersihan kotak ganda & remah (hasil evaluasi: banyak kotak salah berupa kotak kembar,
# kotak kecil di dalam kotak besar, dan bintik air/debu di sebelah goresan utama)
GABUNG_IOU = 0.4             # kotak sejenis yang tumpang tindih >= ini dianggap kembar, sisakan skor tertinggi (0 = nonaktif)
GABUNG_DALAM = 0.8           # kotak sejenis yang >= sekian bagian luasnya berada di dalam kotak lain dibuang (0 = nonaktif)
MIN_REL_LUAS = 0.1           # buang kotak yang luasnya < sekian x kotak terbesar sejenis di foto yang sama (0 = nonaktif)

WARNA = {                    # BGR
    "goresan": (0, 0, 255),    # merah
    "penyok": (0, 200, 255),   # kuning
    "karat": (0, 128, 255),    # oranye
}


# ----------------------------------------------------------------------------
# OPSI BARIS PERINTAH (dipakai bersama oleh program ini dan evaluasi.py)
# ----------------------------------------------------------------------------
def tambah_argumen_umum(ap):
    ap.add_argument("--mask", choices=["warna", "grabcut", "none"], default=None,
                    help="cara membatasi area body: warna (default), grabcut, atau none")
    ap.add_argument("--no-grabcut", action="store_true", help="sama dengan --mask none")
    ap.add_argument("--goresan", choices=["kelompok", "garis"], default=None,
                    help="mode goresan: kelompok (default) atau garis (versi lama)")
    ap.add_argument("--topk", type=int, default=-1,
                    help="deteksi terkuat per jenis per foto (0 = tanpa batas; default 2 goresan, 1 penyok, 3 karat)")
    ap.add_argument("--rel", type=float, default=-1,
                    help="ambang skor relatif goresan terhadap goresan terkuat (default 0.5; 0 = nonaktif)")
    ap.add_argument("--gabung", type=float, default=-1,
                    help="ambang IoU kotak kembar yang digabung (default 0.4; 0 = nonaktif)")
    ap.add_argument("--dalam", type=float, default=-1,
                    help="kotak kecil yang sekian bagiannya ada di dalam kotak lain dibuang (default 0.8; 0 = nonaktif)")
    ap.add_argument("--rel-luas", type=float, default=-1, dest="rel_luas",
                    help="buang kotak yang luasnya < sekian x kotak terbesar sejenis (default 0.1; 0 = nonaktif)")
    ap.add_argument("--pecah-luas", type=float, default=-1, dest="pecah_luas",
                    help="pecah ulang kelompok goresan yang kotaknya > sekian bagian luas citra "
                         "(mis. 0.2; default 0 = nonaktif)")
    ap.add_argument("--penyok", choices=["on", "off"], default=None,
                    help="aktifkan/nonaktifkan detektor penyok (default off)")
    ap.add_argument("--karat", choices=["on", "off"], default=None,
                    help="aktifkan/nonaktifkan detektor karat (default on)")
    ap.add_argument("--fokus", choices=["on", "off"], default=None,
                    help="hanya tampilkan satu kerusakan terkuat per foto (default off)")
    ap.add_argument("--kecuali", choices=["on", "off"], default=None,
                    help="buang lampu, tangan, ban dari area analisis (default on; off = perilaku lama, untuk pembanding)")


def terapkan_opsi(args):
    global MODE_MASK, GORESAN_MODE, GORESAN_REL, GABUNG_IOU, GABUNG_DALAM, MIN_REL_LUAS, PECAH_LUAS
    global KECUALI_NON_CAT, FOKUS_SATU
    if args.fokus:
        FOKUS_SATU = args.fokus == "on"
    if args.kecuali:
        KECUALI_NON_CAT = args.kecuali == "on"
    if args.mask:
        MODE_MASK = args.mask
    if args.no_grabcut:
        MODE_MASK = "none"
    if args.goresan:
        GORESAN_MODE = args.goresan
    if args.topk >= 0:
        for k in TOPK:
            TOPK[k] = args.topk
    if args.rel >= 0:
        GORESAN_REL = args.rel
    if args.gabung >= 0:
        GABUNG_IOU = args.gabung
    if args.dalam >= 0:
        GABUNG_DALAM = args.dalam
    if args.rel_luas >= 0:
        MIN_REL_LUAS = args.rel_luas
    if args.pecah_luas >= 0:
        PECAH_LUAS = args.pecah_luas
    if args.penyok:
        AKTIF["penyok"] = args.penyok == "on"
    if args.karat:
        AKTIF["karat"] = args.karat == "on"
    aktif = ",".join(k for k, v in AKTIF.items() if v)
    print(f"Pengaturan: mask={MODE_MASK}, goresan={GORESAN_MODE}, topk={TOPK}, rel={GORESAN_REL}, aktif={aktif}, "
          f"gabung={GABUNG_IOU}, dalam={GABUNG_DALAM}, rel_luas={MIN_REL_LUAS}, pecah_luas={PECAH_LUAS}")


# ----------------------------------------------------------------------------
# UTILITAS
# ----------------------------------------------------------------------------
def muat_citra(path):
    citra = cv2.imread(path)
    if citra is None:
        raise FileNotFoundError(f"Citra tidak dapat dibaca: {path}")
    return citra


def ubah_ukuran(citra, lebar=LEBAR_KERJA):
    h, w = citra.shape[:2]
    if w == lebar:
        return citra
    skala = lebar / float(w)
    return cv2.resize(citra, (lebar, int(h * skala)), interpolation=cv2.INTER_AREA)


def buat_citra_demo():
    """Membuat citra body mobil sintetis + goresan, penyok, karat untuk uji coba."""
    h, w = 600, 900
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    # gradasi pencahayaan halus pada body berwarna biru
    shading = 0.75 + 0.25 * np.cos((x - w / 2) / w * np.pi) * np.cos((y - h / 2) / h * np.pi)
    citra = np.zeros((h, w, 3), np.float32)
    citra[..., 0] = 170 * shading   # B
    citra[..., 1] = 90 * shading    # G
    citra[..., 2] = 40 * shading    # R
    citra = np.clip(citra, 0, 255).astype(np.uint8)

    # goresan tipis
    cv2.line(citra, (150, 220), (330, 260), (225, 215, 205), 2, cv2.LINE_AA)
    cv2.line(citra, (500, 400), (640, 360), (220, 210, 200), 2, cv2.LINE_AA)

    # penyok: gradien terang-gelap lokal
    penyok = np.zeros((h, w), np.float32)
    cv2.circle(penyok, (620, 200), 55, 1.0, -1)
    penyok = cv2.GaussianBlur(penyok, (0, 0), 18)
    geser = np.roll(penyok, 12, axis=1) - penyok
    for c in range(3):
        citra[..., c] = np.clip(citra[..., c].astype(np.float32) + geser * 260, 0, 255).astype(np.uint8)

    # karat
    cv2.ellipse(citra, (260, 470), (35, 20), 20, 0, 360, (30, 80, 150), -1)
    cv2.ellipse(citra, (275, 480), (15, 9), 0, 0, 360, (20, 60, 120), -1)

    # noise kamera
    noise = np.random.default_rng(0).normal(0, 3, citra.shape)
    return np.clip(citra.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# TAHAP 1: SEGMENTASI AREA BODY
# ----------------------------------------------------------------------------
def segmentasi_grabcut(citra):
    h, w = citra.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.03), int(h * 0.05), int(w * 0.94), int(h * 0.90))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(citra, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.full((h, w), 255, np.uint8)

    hasil = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if hasil.sum() / 255 < 0.2 * h * w:     # segmentasi gagal -> pakai seluruh citra
        return np.full((h, w), 255, np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.morphologyEx(hasil, cv2.MORPH_CLOSE, k, iterations=2)


def segmentasi_warna(citra, k=5):
    """
    Mengambil area dengan warna dominan di bagian tengah foto (diasumsikan cat body).
    Ban, velg, jalan, dan latar yang warnanya berbeda tersingkir; goresan/stiker kecil
    di dalam body (lubang kecil) diisi kembali agar tetap bisa dideteksi.
    """
    h, w = citra.shape[:2]
    lebar_k = 160
    kecil = cv2.resize(citra, (lebar_k, max(1, int(h * lebar_k / w))), interpolation=cv2.INTER_AREA)
    kecil = cv2.GaussianBlur(kecil, (5, 5), 0)
    lab = cv2.cvtColor(kecil, cv2.COLOR_BGR2LAB).astype(np.float32)
    hk, wk = lab.shape[:2]

    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(0)
    _, label, pusat = cv2.kmeans(lab.reshape(-1, 3), k, None, kriteria, 3, cv2.KMEANS_PP_CENTERS)
    label = label.reshape(hk, wk)

    # kluster body = yang terbanyak di jendela tengah
    tengah = label[int(hk * 0.25):int(hk * 0.75), int(wk * 0.25):int(wk * 0.75)]
    utama = int(np.argmax(np.bincount(tengah.ravel(), minlength=k)))

    # gabungkan kluster yang mirip (variasi bayangan/kilap pada cat yang sama)
    selisih = pusat - pusat[utama]
    jarak = np.sqrt(0.35 * selisih[:, 0] ** 2 + selisih[:, 1] ** 2 + selisih[:, 2] ** 2)
    anggota = np.where(jarak < JARAK_WARNA)[0]
    mask = np.isin(label, anggota).astype(np.uint8) * 255

    ukuran = max(5, int(wk * 0.04)) | 1
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ukuran, ukuran))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kk)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kk)

    # isi lubang kecil yang tidak menyentuh tepi citra (goresan, stiker, pantulan)
    n, lbl, stat, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask), connectivity=4)
    for i in range(1, n):
        x, y, bw, bh, luas = stat[i]
        menyentuh_tepi = x == 0 or y == 0 or x + bw >= wk or y + bh >= hk
        if not menyentuh_tepi and luas < LUBANG_MAKS * hk * wk:
            mask[lbl == i] = 255

    # pertahankan komponen terbesar saja
    n, lbl, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        terbesar = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
        mask = np.where(lbl == terbesar, 255, 0).astype(np.uint8)

    if mask.sum() / 255 < 0.15 * hk * wk:            # gagal -> seluruh citra
        return np.full((h, w), 255, np.uint8)

    besar = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.where(besar > 127, 255, 0).astype(np.uint8)


def segmentasi_body(citra, mode):
    h, w = citra.shape[:2]
    if mode == "grabcut":
        return segmentasi_grabcut(citra)
    if mode == "warna":
        try:
            return segmentasi_warna(citra)
        except cv2.error:
            return np.full((h, w), 255, np.uint8)
    return np.full((h, w), 255, np.uint8)


# ----------------------------------------------------------------------------
# TAHAP 2: PRAPROSES
# ----------------------------------------------------------------------------
def praproses(citra):
    abu = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    abu_clahe = clahe.apply(abu)
    abu_halus = cv2.GaussianBlur(abu_clahe, (5, 5), 0)
    hsv = cv2.cvtColor(citra, cv2.COLOR_BGR2HSV)
    return abu, abu_halus, hsv


def erosi_mask(mask, piksel):
    """Mengecilkan mask body agar tepi objek (ban, bayangan, pinggir) tidak terdeteksi."""
    if piksel <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * piksel + 1, 2 * piksel + 1))
    return cv2.erode(mask, k)


def kecualikan_non_cat(hsv, mask_aman):
    """
    Membuang bagian di dalam mask yang jelas bukan cat. Mask warna sering ikut memasukkan
    lampu, tangan, dan ban pada mobil berwarna netral, lalu tepinya terbaca sebagai goresan.
    Acuan dibandingkan dengan statistik body sendiri (median S dan V di dalam mask):
      - cat netral (S rendah): piksel jenuh (lampu merah, kulit) dibuang
      - cat terang: gumpalan gelap lebar (ban, lubang roda) dibuang; garis gelap tipis (goresan) tidak
    Mengembalikan (mask untuk goresan & penyok, mask untuk karat). Karat sendiri jenuh,
    jadi mask karat hanya membuang gumpalan gelap.
    """
    area = mask_aman > 0
    if not KECUALI_NON_CAT or area.sum() < 100:
        return mask_aman, mask_aman
    s, v = hsv[..., 1], hsv[..., 2]
    s_med = float(np.median(s[area]))
    v_med = float(np.median(v[area]))
    nol = np.zeros(mask_aman.shape, np.uint8)

    gelap = nol
    if v_med > 100:
        gelap = (v < GELAP_REL * v_med).astype(np.uint8) * 255
        gelap = cv2.morphologyEx(gelap, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    jenuh = nol
    if s_med < NETRAL_S_MAKS:
        jenuh = ((s > s_med + SATURASI_LEBIH) & (v > 40)).astype(np.uint8) * 255
        jenuh = cv2.morphologyEx(jenuh, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    def perluas(m, r):
        return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))

    def cangkang(m):
        """Isi cangkang cembung tiap gumpalan besar: rim merah lampu ikut menutup kaca bening di dalamnya."""
        hasil = np.zeros_like(m)
        kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        batas = LAMPU_MIN_LUAS * m.shape[0] * m.shape[1]
        for c in kontur:
            if cv2.contourArea(c) >= batas:
                cv2.drawContours(hasil, [cv2.convexHull(c)], -1, 255, -1)
        return hasil

    merah = nol
    if s_med < NETRAL_S_MAKS:
        h = hsv[..., 0]
        merah = (((h <= 4) | (h >= 165)) & (s > 110) & (v > 60)).astype(np.uint8) * 255
        merah = cv2.morphologyEx(merah, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        merah = cangkang(merah)

    buang = perluas(cv2.bitwise_or(cv2.bitwise_or(gelap, cangkang(jenuh)), merah), JARAK_KECUALI)
    mask_gp = cv2.bitwise_and(mask_aman, cv2.bitwise_not(buang))
    mask_k = cv2.bitwise_and(mask_aman, cv2.bitwise_not(perluas(cv2.bitwise_or(gelap, merah), 5)))
    return mask_gp, mask_k


# ----------------------------------------------------------------------------
# TAHAP 3A: DETEKSI GORESAN
# ----------------------------------------------------------------------------
def _goresan_garis(kandidat, respon, abu_halus):
    """Versi lama: satu garis lurus memanjang (filter rasio panjang/lebar)."""
    kandidat = cv2.morphologyEx(kandidat, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    kontur, _ = cv2.findContours(kandidat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hasil, mask_hasil = [], np.zeros_like(abu_halus)
    for c in kontur:
        if len(c) < 5:
            continue
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        panjang, lebar = max(a, b), max(min(a, b), 1.0)
        if panjang >= GORESAN_MIN_PANJANG and panjang / lebar >= GORESAN_MIN_RASIO:
            m = np.zeros_like(abu_halus)
            cv2.drawContours(m, [c], -1, 255, -1)
            skor = float(panjang * respon[m > 0].mean())
            hasil.append({"jenis": "goresan", "kontur": c, "skor": skor,
                          "ukuran": f"panjang {panjang:.0f}px"})
            cv2.drawContours(mask_hasil, [c], -1, 255, -1)
    return hasil, mask_hasil


def _kelompokkan(kandidat, ukuran):
    """Tutup celah antar fragmen dengan kernel elips lalu ambil kontur luarnya."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ukuran, ukuran))
    tutup = cv2.morphologyEx(kandidat, cv2.MORPH_CLOSE, k)
    kontur, _ = cv2.findContours(tutup, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return kontur


def _goresan_kelompok(kandidat, respon, abu_halus):
    """
    Goresan pada body sering berupa gerombolan garis halus yang melengkung, bukan satu
    garis lurus. Fragmen yang berdekatan digabung menjadi satu kelompok, lalu kelompok
    dinilai dari jumlah piksel garis dan kekuatan kontrasnya.

    Bila PECAH_LUAS > 0, kelompok yang kotaknya terlalu besar (biasanya goresan yang ikut
    menyatu dengan tekstur ban, velg, atau latar) dipecah ulang dengan kernel penggabung
    yang diperkecil bertahap, sehingga kotak mengikuti gerombolan garis yang rapat.
    """
    tinggi, lebar = kandidat.shape[:2]
    batas = PECAH_LUAS * tinggi * lebar
    antrian = [(c, GORESAN_GABUNG) for c in _kelompokkan(kandidat, GORESAN_GABUNG)]
    kontur = []
    while antrian:
        c, ukuran = antrian.pop()
        _, _, bw, bh = cv2.boundingRect(c)
        if batas > 0 and bw * bh > batas and ukuran > 7:
            m = np.zeros_like(abu_halus)
            cv2.drawContours(m, [c], -1, 255, -1)
            baru = max(5, int(ukuran * 0.7))
            for anak in _kelompokkan(cv2.bitwise_and(kandidat, m), baru):
                antrian.append((anak, baru))
        else:
            kontur.append(c)

    hasil, mask_hasil = [], np.zeros_like(abu_halus)
    for c in kontur:
        x, y, bw, bh = cv2.boundingRect(c)
        if max(bw, bh) < GORESAN_MIN_PANJANG:
            continue
        m = np.zeros_like(abu_halus)
        cv2.drawContours(m, [c], -1, 255, -1)
        garis = cv2.bitwise_and(kandidat, m)
        n_garis = cv2.countNonZero(garis)
        if n_garis < GORESAN_MIN_PIKSEL:
            continue
        skor = float(n_garis * respon[garis > 0].mean())
        hasil.append({"jenis": "goresan", "kontur": c, "skor": skor,
                      "ukuran": f"{bw}x{bh}px, {n_garis} piksel garis"})
        cv2.drawContours(mask_hasil, [c], -1, 255, -1)
    return hasil, mask_hasil


def deteksi_goresan(abu_halus, mask_body):
    """
    Goresan = struktur tipis yang kontras dengan sekitarnya (terang atau gelap).
    Black-Hat menangkap garis gelap, Top-Hat menangkap garis terang.
    Dikombinasikan dengan Canny agar hanya struktur bertepi yang lolos.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GORESAN_KERNEL, GORESAN_KERNEL))
    blackhat = cv2.morphologyEx(abu_halus, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(abu_halus, cv2.MORPH_TOPHAT, kernel)
    respon = np.maximum(blackhat, tophat)

    _, biner = cv2.threshold(respon, GORESAN_THRESH, 255, cv2.THRESH_BINARY)
    tepi = cv2.Canny(abu_halus, 40, 120)
    tepi = cv2.dilate(tepi, np.ones((3, 3), np.uint8), iterations=1)
    kandidat = cv2.bitwise_and(biner, tepi)
    kandidat = cv2.bitwise_and(kandidat, mask_body)

    if GORESAN_MODE == "garis":
        return _goresan_garis(kandidat, respon, abu_halus)
    return _goresan_kelompok(kandidat, respon, abu_halus)


# ----------------------------------------------------------------------------
# TAHAP 3B: DETEKSI PENYOK
# ----------------------------------------------------------------------------
def deteksi_penyok(abu_halus, mask_body):
    """
    Penyok mengubah arah pantulan cahaya sehingga muncul anomali kecerahan lokal
    (pasangan area terang-gelap). Langkah:
      1. estimasi iluminasi latar dengan Gaussian sigma besar
      2. residu = citra - latar (menghilangkan gradasi pencahayaan global)
      3. standarisasi z-score dengan NumPy (hanya piksel body)
      4. |z| besar yang menyatu dalam blob luas -> kandidat penyok
    """
    f = abu_halus.astype(np.float32)
    latar = cv2.GaussianBlur(f, (0, 0), PENYOK_SIGMA_BG)
    residu = cv2.GaussianBlur(f - latar, (0, 0), 6)       # fokus pada perubahan berskala sedang

    area = mask_body > 0
    if area.sum() < 100:
        return [], np.zeros_like(abu_halus)
    mu = residu[area].mean()
    sd = residu[area].std() + 1e-6
    z = np.zeros_like(residu)
    z[area] = (residu[area] - mu) / sd

    anomali = (np.abs(z) > PENYOK_Z).astype(np.uint8) * 255
    anomali = cv2.bitwise_and(anomali, mask_body)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    anomali = cv2.morphologyEx(anomali, cv2.MORPH_CLOSE, k, iterations=2)
    anomali = cv2.morphologyEx(anomali, cv2.MORPH_OPEN, k, iterations=1)

    luas_body = float(area.sum())
    kontur, _ = cv2.findContours(anomali, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hasil, mask_hasil = [], np.zeros_like(abu_halus)
    for c in kontur:
        luas = cv2.contourArea(c)
        if luas < PENYOK_MIN_LUAS or luas > PENYOK_MAX_LUAS_RASIO * luas_body:
            continue
        keliling = cv2.arcLength(c, True)
        sirkular = 4 * np.pi * luas / (keliling ** 2 + 1e-6)   # 1.0 = lingkaran sempurna
        if sirkular < 0.25:        # buang bentuk terlalu memanjang (bukan penyok)
            continue
        m = np.zeros_like(abu_halus)
        cv2.drawContours(m, [c], -1, 255, -1)
        skor = float(luas * np.abs(z[m > 0]).mean())       # luas x kekuatan anomali
        hasil.append({"jenis": "penyok", "kontur": c, "skor": skor,
                      "ukuran": f"luas {luas:.0f}px²"})
        cv2.drawContours(mask_hasil, [c], -1, 255, -1)
    return hasil, mask_hasil


# ----------------------------------------------------------------------------
# TAHAP 3C: DETEKSI KARAT
# ----------------------------------------------------------------------------
def deteksi_karat(hsv, mask_body):
    mask = cv2.inRange(hsv, KARAT_HSV_BAWAH, KARAT_HSV_ATAS)
    mask = cv2.bitwise_and(mask, mask_body)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hasil, mask_hasil = [], np.zeros(mask.shape, np.uint8)
    for c in kontur:
        luas = cv2.contourArea(c)
        if luas >= KARAT_MIN_LUAS:
            m = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            s_med = float(np.median(hsv[..., 1][m > 0]))
            v_med = float(np.median(hsv[..., 2][m > 0]))
            if KECUALI_NON_CAT and v_med > KARAT_KULIT_V and s_med < KARAT_KULIT_S:
                continue          # terlalu terang dan pucat untuk karat: kulit tangan atau pantulan
            hasil.append({"jenis": "karat", "kontur": c, "skor": float(luas),
                          "ukuran": f"luas {luas:.0f}px²"})
            cv2.drawContours(mask_hasil, [c], -1, 255, -1)
    return hasil, mask_hasil


# ----------------------------------------------------------------------------
# TAHAP 4: ANOTASI & LAPORAN
# ----------------------------------------------------------------------------
def anotasi(citra, deteksi):
    out = citra.copy()
    cacah = {"goresan": 0, "penyok": 0, "karat": 0}
    for d in deteksi:
        cacah[d["jenis"]] += 1
        warna = WARNA[d["jenis"]]
        x, y, w, h = cv2.boundingRect(d["kontur"])
        cv2.drawContours(out, [d["kontur"]], -1, warna, 2)
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), warna, 1)
        label = f'{d["jenis"]} #{cacah[d["jenis"]]}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x - 3, y - th - 10), (x + tw + 3, y - 3), warna, -1)
        cv2.putText(out, label, (x, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out, cacah


def tentukan_tingkat(cacah, mask_total, mask_body):
    """Skor sederhana berdasar jumlah dan luas area rusak."""
    luas_body = max(int((mask_body > 0).sum()), 1)
    persen = 100.0 * int((mask_total > 0).sum()) / luas_body
    skor = cacah["goresan"] * 1 + cacah["penyok"] * 3 + cacah["karat"] * 2 + persen
    if skor == 0:
        return "TIDAK ADA KERUSAKAN TERDETEKSI", persen
    if skor < 5:
        return "RUSAK RINGAN", persen
    if skor < 12:
        return "RUSAK SEDANG", persen
    return "RUSAK BERAT", persen


def _irisan(a, b):
    """Luas irisan dua kotak (x, y, w, h)."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def bersihkan_kotak(daftar):
    """
    Membersihkan deteksi SEJENIS pada satu foto (daftar sudah urut skor menurun):
      1. kotak kembar (IoU tinggi)            -> sisakan yang skornya tertinggi
      2. kotak kecil di dalam kotak yang besar -> buang yang kecil
      3. kotak remah (luas jauh lebih kecil dari kotak terbesar) -> buang
    """
    if not daftar:
        return daftar
    kotak = [cv2.boundingRect(d["kontur"]) for d in daftar]
    luas = [max(b[2] * b[3], 1) for b in kotak]

    # 1. kotak kembar
    simpan = []
    for i in range(len(daftar)):
        kembar = False
        if GABUNG_IOU > 0:
            for j in simpan:
                irisan = _irisan(kotak[i], kotak[j])
                if irisan / float(luas[i] + luas[j] - irisan) >= GABUNG_IOU:
                    kembar = True
                    break
        if not kembar:
            simpan.append(i)

    # 2. kotak kecil di dalam kotak besar
    if GABUNG_DALAM > 0:
        simpan2 = []
        for i in simpan:
            di_dalam = any(luas[j] > luas[i] and
                           _irisan(kotak[i], kotak[j]) / float(luas[i]) >= GABUNG_DALAM
                           for j in simpan if j != i)
            if not di_dalam:
                simpan2.append(i)
        simpan = simpan2

    # 3. kotak remah
    if MIN_REL_LUAS > 0 and simpan:
        terbesar = max(luas[i] for i in simpan)
        simpan = [i for i in simpan if luas[i] >= MIN_REL_LUAS * terbesar]

    return [daftar[i] for i in simpan]


def proses(citra_asli, mode=None):
    """mode: "warna", "grabcut", atau "none". Bila None dipakai MODE_MASK."""
    mode = mode or MODE_MASK
    citra = ubah_ukuran(citra_asli)
    mask_body = segmentasi_body(citra, mode)
    mask_aman = erosi_mask(mask_body, EROSI_MASK.get(mode, 0))

    abu, abu_halus, hsv = praproses(citra)

    mask_gp, mask_karat = kecualikan_non_cat(hsv, mask_aman)

    d_goresan = deteksi_goresan(abu_halus, mask_gp)[0] if AKTIF["goresan"] else []
    d_penyok = deteksi_penyok(abu_halus, mask_gp)[0] if AKTIF["penyok"] else []
    d_karat = deteksi_karat(hsv, mask_karat)[0] if AKTIF["karat"] else []

    # pemeringkatan: pertahankan hanya TOPK kandidat dengan skor tertinggi per jenis
    semua = []
    for daftar in (d_goresan, d_penyok, d_karat):
        daftar = sorted(daftar, key=lambda d: d["skor"], reverse=True)
        if daftar and daftar[0]["jenis"] == "goresan" and GORESAN_REL > 0:
            batas = GORESAN_REL * daftar[0]["skor"]          # buang goresan yang jauh lebih lemah dari yang terkuat
            daftar = [d for d in daftar if d["skor"] >= batas]
        daftar = bersihkan_kotak(daftar)
        if daftar and TOPK.get(daftar[0]["jenis"], 0) > 0:
            daftar = daftar[:TOPK[daftar[0]["jenis"]]]
        semua += daftar

    # mode fokus: hanya satu kerusakan terkuat per foto (penyok diutamakan, lalu karat, lalu goresan)
    if FOKUS_SATU and semua:
        urutan = {"penyok": 0, "karat": 1, "goresan": 2}
        semua = sorted(semua, key=lambda d: (urutan[d["jenis"]], -d["skor"]))[:1]
    hasil_anotasi, cacah = anotasi(citra, semua)

    mask_total = np.zeros(abu.shape, np.uint8)
    for d in semua:
        cv2.drawContours(mask_total, [d["kontur"]], -1, 255, -1)
    tingkat, persen = tentukan_tingkat(cacah, mask_total, mask_body)

    # panel ringkasan di pojok citra
    baris = [f"Goresan: {cacah['goresan']}", f"Penyok : {cacah['penyok']}",
             f"Karat  : {cacah['karat']}", f"Area rusak: {persen:.2f}%", tingkat]
    cv2.rectangle(hasil_anotasi, (8, 8), (330, 14 + 22 * len(baris)), (0, 0, 0), -1)
    for i, t in enumerate(baris):
        cv2.putText(hasil_anotasi, t, (14, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return {
        "citra": citra, "mask_body": mask_body, "abu_halus": abu_halus,
        "mask_total": mask_total, "anotasi": hasil_anotasi,
        "cacah": cacah, "persen": persen, "tingkat": tingkat, "deteksi": semua,
    }


def simpan_hasil(hasil, folder):
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, "1_asli.png"), hasil["citra"])
    cv2.imwrite(os.path.join(folder, "2_mask_body.png"), hasil["mask_body"])
    cv2.imwrite(os.path.join(folder, "3_praproses.png"), hasil["abu_halus"])
    cv2.imwrite(os.path.join(folder, "4_mask_kerusakan.png"), hasil["mask_total"])
    cv2.imwrite(os.path.join(folder, "5_hasil_deteksi.png"), hasil["anotasi"])

    with open(os.path.join(folder, "laporan.txt"), "w", encoding="utf-8") as f:
        f.write("LAPORAN DETEKSI KERUSAKAN BODY MOBIL\n" + "=" * 40 + "\n")
        f.write(f"Goresan     : {hasil['cacah']['goresan']}\n")
        f.write(f"Penyok      : {hasil['cacah']['penyok']}\n")
        f.write(f"Karat       : {hasil['cacah']['karat']}\n")
        f.write(f"Area rusak  : {hasil['persen']:.2f}% dari body\n")
        f.write(f"Kesimpulan  : {hasil['tingkat']}\n\nDetail:\n")
        for i, d in enumerate(hasil["deteksi"], 1):
            x, y, w, h = cv2.boundingRect(d["kontur"])
            f.write(f"  {i}. {d['jenis']:8s} posisi=({x},{y}) {w}x{h}  {d['ukuran']}\n")


def tampilkan(hasil):
    gabung = np.hstack([hasil["citra"], hasil["anotasi"]])
    skala = min(1.0, 1600 / gabung.shape[1])
    if skala < 1.0:
        gabung = cv2.resize(gabung, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    cv2.imshow("Asli | Hasil Deteksi (tekan tombol apa saja untuk menutup)", gabung)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def proses_folder(folder, keluaran, maks=0):
    """Mode batch: memproses semua foto (jpg/jpeg/png/bmp) dalam satu folder dataset."""
    ekstensi = (".jpg", ".jpeg", ".png", ".bmp")
    if not os.path.isdir(folder):
        print(f"Folder tidak ditemukan: {folder}")
        sys.exit(1)

    # baca rekursif (mis. train/images, valid/images, test/images pada dataset Roboflow)
    daftar = []
    for akar, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d.lower() != "labels"]
        for f in files:
            if f.lower().endswith(ekstensi):
                daftar.append(os.path.relpath(os.path.join(akar, f), folder))
    daftar.sort()
    if not daftar:
        print(f"Tidak ada foto (jpg/png/bmp) di folder: {folder}")
        sys.exit(1)
    if maks and maks > 0:
        daftar = daftar[:maks]
    print(f"Memproses {len(daftar)} foto...")

    os.makedirs(keluaran, exist_ok=True)
    ringkasan = []
    for nama in daftar:
        try:
            hasil = proses(muat_citra(os.path.join(folder, nama)))
        except Exception as e:  # satu foto bermasalah tidak menghentikan yang lain
            print(f"[GAGAL] {nama}: {e}")
            continue
        nama_aman = os.path.splitext(nama)[0].replace(os.sep, "_").replace("/", "_")
        simpan_hasil(hasil, os.path.join(keluaran, nama_aman))
        c = hasil["cacah"]
        ringkasan.append((nama, c["goresan"], c["penyok"], c["karat"], hasil["persen"], hasil["tingkat"]))
        print(f"{nama:30s} goresan={c['goresan']} penyok={c['penyok']} karat={c['karat']} "
              f"area={hasil['persen']:.2f}%  -> {hasil['tingkat']}")

    # rekap CSV untuk seluruh dataset
    with open(os.path.join(keluaran, "rekap.csv"), "w", encoding="utf-8") as f:
        f.write("file,goresan,penyok,karat,area_rusak_persen,kesimpulan\n")
        for r in ringkasan:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.2f},{r[5]}\n")
    print(f"\nSelesai: {len(ringkasan)} foto diproses. Rekap: {os.path.join(keluaran, 'rekap.csv')}")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Deteksi kerusakan body mobil (OpenCV + NumPy)")
    ap.add_argument("--input", "-i", help="path citra mobil")
    ap.add_argument("--folder", "-f", help="folder dataset berisi banyak foto (mode batch)")
    ap.add_argument("--output", "-o", default="hasil", help="folder keluaran (default: hasil)")
    ap.add_argument("--maks", type=int, default=0,
                    help="batasi jumlah foto yang diproses (0 = semua), berguna untuk uji cepat")
    ap.add_argument("--demo", action="store_true", help="gunakan citra sintetis")
    ap.add_argument("--tampilkan", action="store_true", help="tampilkan jendela hasil")
    tambah_argumen_umum(ap)
    args = ap.parse_args()
    terapkan_opsi(args)

    if args.folder:
        proses_folder(args.folder, args.output, args.maks)
        return

    mode = None
    if args.demo:
        citra = buat_citra_demo()
        mode = "none"
        AKTIF["penyok"] = True          # citra sintetis memuat penyok -> tampilkan semua detektor
    elif args.input:
        citra = muat_citra(args.input)
    else:
        ap.print_help()
        sys.exit(1)

    hasil = proses(citra, mode)
    simpan_hasil(hasil, args.output)

    print("=== HASIL DETEKSI ===")
    print(f"Goresan    : {hasil['cacah']['goresan']}")
    print(f"Penyok     : {hasil['cacah']['penyok']}")
    print(f"Karat      : {hasil['cacah']['karat']}")
    print(f"Area rusak : {hasil['persen']:.2f}%")
    print(f"Kesimpulan : {hasil['tingkat']}")
    print(f"File hasil disimpan di folder: {args.output}/")

    if args.tampilkan:
        tampilkan(hasil)


if __name__ == "__main__":
    main()
