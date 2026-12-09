"""
app_mobil.py
Web lokal untuk mendeteksi kerusakan body mobil (goresan, penyok, karat) memakai
pipeline pengolahan citra di deteksi_kerusakan_mobil.py (tanpa deep learning).

Jalankan:  python app_mobil.py        lalu buka http://127.0.0.1:5001   (kamera laptop/webcam)
           python app_mobil.py --hp   agar bisa dibuka dari HP di Wi-Fi yang sama (kamera HP)
Letakkan file ini sefolder dengan deteksi_kerusakan_mobil.py.
"""

import base64
import socket
import sys
import threading

import cv2
import numpy as np
from flask import Flask, render_template_string, request

import deteksi_kerusakan_mobil as dm

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
LOCK = threading.Lock()   # modul deteksi memakai variabel global, jadi proses satu per satu

# nilai bawaan dari modul (dicatat sekali agar tiap permintaan mulai dari kondisi yang sama)
DEF = {"mask": dm.MODE_MASK, "mode": dm.GORESAN_MODE, "rel": dm.GORESAN_REL,
       "topk": dict(dm.TOPK), "aktif": dict(dm.AKTIF)}

WARNA_TINGKAT = {"TIDAK": "ok", "RINGAN": "yl", "SEDANG": "or", "BERAT": "rd"}


def data_uri(img, max_width=None):
    if max_width and img.shape[1] > max_width:
        s = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def ambil_roi(img, teks):
    """teks = 'x0,y0,x1,y1' (pecahan 0-1). Mengembalikan (citra terpotong, kotak piksel) atau (img, None)."""
    try:
        x0, y0, x1, y1 = [float(v) for v in (teks or "").split(",")]
    except ValueError:
        return img, None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return img, None
    H, W = img.shape[:2]
    a, b, c, d = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
    if c - a < 80 or d - b < 80:
        raise ValueError("Area yang dipilih terlalu kecil. Pilih area yang lebih luas.")
    return img[b:d, a:c], (a, b, c, d)


def tampilan_roi(img, kotak):
    """Foto asli dengan bagian di luar area dipilih digelapkan."""
    a, b, c, d = kotak
    vis = (img * 0.35).astype(np.uint8)
    vis[b:d, a:c] = img[b:d, a:c]
    cv2.rectangle(vis, (a, b), (c - 1, d - 1), (212, 184, 45), max(2, img.shape[1] // 300))
    return vis


def jalankan(citra, f):
    """Terapkan pengaturan dari form ke modul, lalu proses satu foto."""
    with LOCK:
        dm.MODE_MASK = f.get("mask") if f.get("mask") in ("warna", "grabcut", "none") else DEF["mask"]
        dm.GORESAN_MODE = f.get("mode") if f.get("mode") in ("kelompok", "garis") else DEF["mode"]
        try:
            dm.GORESAN_REL = float(f.get("rel", "").replace(",", "."))
        except ValueError:
            dm.GORESAN_REL = DEF["rel"]
        dm.AKTIF["goresan"] = True
        dm.AKTIF["penyok"] = f.get("penyok") == "on"
        dm.AKTIF["karat"] = f.get("karat") == "on"
        dm.FOKUS_SATU = f.get("fokus") == "on"
        try:
            k = int(f.get("topk", ""))
            dm.TOPK.update({j: k for j in dm.TOPK})
        except ValueError:
            dm.TOPK.update(DEF["topk"])

        metode = "klasik" if dm.AKTIF["penyok"] else "nonaktif"
        return dm.proses(citra), metode


PAGE = """<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deteksi Kerusakan Mobil</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@700;800;900&family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
 :root{color-scheme:light dark;
  --kertas:#E6E9EC;--lembar:#F9FAFB;--tinta:#1B2228;--pudar:#56616A;--garis:#CBD1D6;
  --aksen:#1F58F2;--di-aksen:#fff;
  --goresan:#D63A2F;--penyok:#E0A000;--karat:#E8651A;
  --aman:#2C9A5C;--ringan:#D9A400;--sedang:#E8651A;--berat:#D63A2F;
  --t-aman:#1E7A45;--t-ringan:#8F6700;--t-sedang:#B84A0A;--t-berat:#B8281F;
  --r:5px;--judul:'Big Shoulders Display','Arial Narrow',Impact,sans-serif;--teks:'Instrument Sans',system-ui,'Segoe UI',Arial,sans-serif}
 @media (prefers-color-scheme:dark){:root{--kertas:#10151A;--lembar:#182026;--tinta:#E9EDF0;--pudar:#98A4AD;--garis:#2B353D;--aksen:#7B9BFF;--di-aksen:#0E1520;--ringan:#F0B90B;--t-aman:#4CC585;--t-ringan:#F0B90B;--t-sedang:#FF8A4C;--t-berat:#FF6B5E}}
 *{box-sizing:border-box}
 html{scroll-padding-top:16px}
 body{margin:0;background:var(--kertas);color:var(--tinta);font-family:var(--teks);font-size:16px;line-height:1.55}
 .bungkus{max-width:1040px;margin:0 auto;padding:0 20px}
 :focus-visible{outline:3px solid var(--aksen);outline-offset:3px}

 .atas-halaman{padding:18px 0 0}
 .atas-halaman .bungkus{display:flex;align-items:center;gap:10px;font-weight:600;font-size:15px}
 .atas-halaman svg{width:26px;height:26px;color:var(--aksen)}

 .hero{padding:34px 0 40px}
 .hero-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:36px;align-items:center}
 h1{margin:0 0 16px;font-family:var(--judul);font-weight:800;font-size:clamp(42px,6.2vw,84px);line-height:.94;letter-spacing:-.01em}
 .lead{margin:0 0 20px;max-width:46ch;font-size:18px;color:var(--pudar)}
 .legenda{display:flex;flex-wrap:wrap;gap:8px 22px;margin:0;padding:0;list-style:none;font-weight:600;font-size:15px}
 .legenda li{display:flex;align-items:center;gap:8px}
 .legenda i{width:12px;height:12px;border-radius:50%;background:var(--c)}
 .diagram{margin:0;background-color:var(--lembar);border:1px solid var(--garis);border-radius:var(--r);padding:16px 16px 12px;
  background-image:linear-gradient(color-mix(in srgb,var(--garis) 55%,transparent) 1px,transparent 1px),linear-gradient(90deg,color-mix(in srgb,var(--garis) 55%,transparent) 1px,transparent 1px);
  background-size:28px 28px}
 .diagram svg{display:block;width:100%;height:auto}
 .diagram figcaption{margin-top:6px;font-size:13px;color:var(--pudar)}
 .gambar{fill:none;stroke-dasharray:1;stroke-dashoffset:1;animation:tarik 1.1s cubic-bezier(.5,.1,.2,1) forwards;animation-delay:var(--t,0s)}
 .muncul{opacity:0;animation:muncul .5s ease forwards;animation-delay:var(--t,0s)}
 @keyframes tarik{to{stroke-dashoffset:0}}
 @keyframes muncul{to{opacity:1}}
 @media (prefers-reduced-motion:reduce){.gambar{animation:none;stroke-dashoffset:0}.muncul{animation:none;opacity:1}}

 .lembar{background:var(--lembar);border:1px solid var(--garis);border-top:4px solid var(--tinta);border-radius:var(--r);padding:28px}
 .langkah{display:flex;align-items:center;gap:12px;margin:0 0 14px;font-family:var(--judul);font-weight:800;font-size:28px;line-height:1}
 .langkah i{display:grid;place-items:center;width:30px;height:30px;border-radius:50%;background:var(--tinta);color:var(--lembar);font:700 15px var(--teks);font-style:normal}
 .langkah em{font:500 15px var(--teks);color:var(--pudar);font-style:normal}
 .sekat{border:0;border-top:1px solid var(--garis);margin:26px 0}

 .drop{position:relative;display:block;padding:46px 20px;text-align:center;cursor:pointer;margin:0 0 14px;
  background-color:color-mix(in srgb,var(--aksen) 5%,var(--lembar));
  background-repeat:no-repeat;
  background-image:linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen)),linear-gradient(var(--aksen),var(--aksen));
  background-size:28px 3px,3px 28px,28px 3px,3px 28px,28px 3px,3px 28px,28px 3px,3px 28px;
  background-position:0 0,0 0,100% 0,100% 0,0 100%,0 100%,100% 100%,100% 100%;transition:background-color .15s}
 .drop:hover,.drop.over{background-color:color-mix(in srgb,var(--aksen) 13%,var(--lembar))}
 .drop:focus-within{outline:3px solid var(--aksen);outline-offset:3px}
 .drop svg{width:48px;height:48px;color:var(--aksen);margin:0 auto 8px;display:block}
 .drop b{display:block;font-size:18px}
 .drop small{color:var(--pudar)}
 .drop input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
 .sumber{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 14px}
 .sumber .teks-tombol{flex:1 1 200px;text-align:center;padding:12px 14px;font-size:15px}
 .sumber-info{flex-basis:100%;margin:0;font-size:13px;color:var(--pudar);display:none}
 #kamera{background:var(--lembar);color:var(--tinta);border:1px solid var(--garis);border-radius:var(--r);padding:16px;width:min(720px,94vw);max-width:94vw}
 #kamera::backdrop{background:rgba(8,12,16,.82)}
 .kam video{display:block;width:100%;max-height:70vh;background:#000;border-radius:var(--r);object-fit:contain}
 .kam-tombol{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;align-items:center}
 .kam-tombol .kirim{flex:1 1 160px;width:auto;padding:13px}
 .kpesan{margin:8px 0 0;color:var(--t-berat);font-size:14px}
 .roihint{font-size:14px;color:var(--pudar);margin:0 0 8px;display:none;max-width:70ch}
 .pv{position:relative;display:none;width:fit-content;max-width:100%;margin:0 auto 8px;overflow:hidden;touch-action:none;cursor:crosshair;user-select:none;border:1px solid var(--garis);border-radius:var(--r)}
 .pv img{display:block;max-width:100%;max-height:380px;pointer-events:none;-webkit-user-drag:none}
 #roi{position:absolute;display:none;border:2px dashed var(--di-aksen);outline:2px solid var(--aksen);background:color-mix(in srgb,var(--aksen) 18%,transparent);box-shadow:0 0 0 9999px rgba(10,14,18,.55);pointer-events:none}
 .roibar{display:none;align-items:center;justify-content:space-between;gap:10px;font-size:14px;margin:0 0 4px;color:var(--pudar)}
 .teks-tombol{background:none;border:1px solid var(--garis);color:var(--tinta);border-radius:var(--r);padding:6px 14px;font:600 14px var(--teks);cursor:pointer;text-decoration:none;display:inline-block}
 .teks-tombol:hover{border-color:var(--aksen);color:var(--aksen)}

 .sakelar-baris{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px 24px;margin:0 0 16px}
 .sakelar{display:flex;gap:12px;align-items:flex-start;cursor:pointer;position:relative}
 .sakelar input{position:absolute;opacity:0;width:44px;height:26px;margin:0;cursor:pointer}
 .geser{flex:none;width:44px;height:26px;border-radius:13px;background:var(--garis);position:relative;transition:background .15s;margin-top:1px}
 .geser::after{content:"";position:absolute;top:3px;left:3px;width:20px;height:20px;border-radius:50%;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.3);transition:transform .15s}
 .sakelar input:checked + .geser{background:var(--aksen)}
 .sakelar input:checked + .geser::after{transform:translateX(18px)}
 .sakelar input:focus-visible + .geser{outline:3px solid var(--aksen);outline-offset:3px}
 .sakelar b{display:block;line-height:1.3}
 .sakelar small{display:block;color:var(--pudar);font-size:13px;line-height:1.35}
 details{margin:0 0 22px}
 summary{cursor:pointer;font-weight:600;color:var(--aksen);padding:4px 0}
 .params{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:14px;margin:12px 0 0}
 .params label{font-size:13px;color:var(--pudar);font-weight:600}
 .params input[type=number],.params select{display:block;width:100%;margin-top:4px;padding:9px 10px;border:1px solid var(--garis);border-radius:var(--r);background:var(--kertas);color:var(--tinta);font:inherit}
 .kirim{display:flex;width:100%;align-items:center;justify-content:center;gap:10px;background:var(--tinta);color:var(--lembar);border:0;border-radius:var(--r);padding:17px;font:700 18px var(--teks);cursor:pointer;transition:background .15s}
 .kirim:hover{background:var(--aksen);color:var(--di-aksen)}
 .kirim:disabled{opacity:.75;cursor:wait}
 .spin{width:16px;height:16px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:s .7s linear infinite}
 @keyframes s{to{transform:rotate(360deg)}}

 .err{margin:22px 0 0;padding:14px 16px;border-left:5px solid var(--berat);background:color-mix(in srgb,var(--berat) 10%,var(--lembar));border-radius:0 var(--r) var(--r) 0}
 .err b{display:block}

 .hasil{margin-top:34px;background:var(--lembar);border:1px solid var(--garis);border-top:4px solid var(--tinta);border-radius:var(--r);padding:28px}
 .hasil-kepala{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:16px 32px;align-items:end;margin-bottom:22px}
 .hasil h2{margin:0 0 4px;font-family:var(--judul);font-weight:800;font-size:clamp(34px,5vw,52px);line-height:1}
 .vonis{margin:0;font-weight:600}
 .vonis.ok{color:var(--t-aman)}.vonis.yl{color:var(--t-ringan)}.vonis.or{color:var(--t-sedang)}.vonis.rd{color:var(--t-berat)}
 .meter{display:grid;grid-template-columns:repeat(3,92px);gap:6px;text-align:center;font-size:13px;color:var(--pudar)}
 .meter span{display:block;height:12px;background:var(--garis);border-radius:2px;margin-bottom:5px}
 .meter.yl span.on{background:var(--ringan)}.meter.or span.on{background:var(--sedang)}.meter.rd span.on{background:var(--berat)}
 .angka{display:grid;grid-template-columns:repeat(4,1fr);border-top:1px solid var(--garis);border-bottom:1px solid var(--garis);margin-bottom:24px}
 .angka div{padding:16px 18px;border-left:1px solid var(--garis)}
 .angka div:first-child{border-left:0;padding-left:0}
 .angka b{display:block;font-family:var(--judul);font-weight:800;font-size:54px;line-height:1}
 .angka span{display:flex;align-items:center;gap:8px;color:var(--pudar);font-size:14px;margin-top:4px}
 .angka i{width:10px;height:10px;border-radius:50%;background:var(--c)}

 .banding{position:relative;overflow:hidden;border:1px solid var(--garis);border-radius:var(--r);--p:50%;touch-action:pan-y;background:var(--kertas)}
 .banding img{display:block;width:100%;height:auto}
 .banding .atas{position:absolute;inset:0;clip-path:inset(0 calc(100% - var(--p)) 0 0)}
 .banding .garis{position:absolute;top:0;bottom:0;left:var(--p);width:3px;margin-left:-1.5px;background:#fff;box-shadow:0 0 0 1px rgba(0,0,0,.35);pointer-events:none}
 .banding .garis::after{content:"";position:absolute;top:50%;left:50%;width:38px;height:38px;margin:-19px 0 0 -19px;border-radius:50%;background:#fff;box-shadow:0 0 0 1px rgba(0,0,0,.35),0 2px 8px rgba(0,0,0,.35)}
 .banding .garis::before{content:"";position:absolute;z-index:1;top:50%;left:50%;width:24px;height:12px;margin:-6px 0 0 -12px;background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 12'%3E%3Cpath d='M7 1L1 6l6 5zM17 1l6 5-6 5z' fill='%23222'/%3E%3C/svg%3E") center/24px 12px no-repeat}
 .banding .tag{position:absolute;top:10px;padding:4px 10px;border-radius:3px;background:rgba(15,20,25,.78);color:#fff;font-size:13px;font-weight:600;pointer-events:none}
 .banding .kiri{left:10px}.banding .kanan{right:10px}
 .banding input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize}
 .banding:focus-within{outline:3px solid var(--aksen);outline-offset:3px}
 .dua{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
 .dua figure{margin:0}.dua figcaption{font-weight:600;margin-bottom:6px}
 .dua img{display:block;width:100%;height:auto;border:1px solid var(--garis);border-radius:var(--r)}
 .alat{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin:12px 0 0}
 .alat .legenda{font-size:14px}

 .tabel-bungkus{overflow-x:auto;margin-top:26px}
 table{border-collapse:collapse;width:100%;font-size:15px}
 th,td{padding:11px 12px 11px 0;border-bottom:1px solid var(--garis);text-align:left;white-space:nowrap}
 th{color:var(--pudar);font-weight:600;font-size:14px}
 td:last-child{white-space:normal}
 .titik{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}
 .kosong{margin:24px 0 0;padding:14px 16px;border-left:5px solid var(--aman);background:color-mix(in srgb,var(--aman) 10%,var(--lembar));border-radius:0 var(--r) var(--r) 0}
 .catatan{margin:18px 0 0;font-size:14px;color:var(--pudar);max-width:80ch}

 .tahap{margin-top:34px;padding-top:26px;border-top:1px solid var(--garis)}
 .tahap h3{margin:0 0 14px;font-family:var(--judul);font-weight:800;font-size:28px;line-height:1}
 .tahap-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}
 .tahap figure{margin:0}
 .tahap figcaption{font-size:14px;font-weight:600;margin-bottom:6px}
 .tahap img{display:block;width:100%;height:auto;border:1px solid var(--garis);border-radius:var(--r);cursor:zoom-in}
 dialog{border:0;padding:0;background:transparent;max-width:92vw;max-height:92vh}
 dialog::backdrop{background:rgba(8,12,16,.82)}
 dialog img{display:block;max-width:92vw;max-height:90vh;border-radius:var(--r);cursor:zoom-out}

 footer{max-width:1040px;margin:0 auto;padding:30px 20px 44px;color:var(--pudar);font-size:14px}
 footer p{margin:0 0 4px}

 @media (max-width:820px){
  .hero-grid{grid-template-columns:1fr}
  .angka{grid-template-columns:repeat(2,1fr)}
  .angka div:nth-child(3){border-left:0;padding-left:0}
  .angka div:nth-child(n+3){border-top:1px solid var(--garis)}
  .hasil-kepala{grid-template-columns:1fr}
 }
 @media (max-width:520px){
  .lembar,.hasil{padding:20px 16px}
  .meter{grid-template-columns:repeat(3,1fr)}
 }
</style></head><body>

<header class="atas-halaman"><div class="bungkus">
 <svg viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="square" aria-hidden="true"><path d="M3 9V3h6M17 3h6v6M23 17v6h-6M9 23H3v-6"/><circle cx="13" cy="13" r="3" fill="currentColor" stroke="none"/></svg>
 Inspeksi body mobil
</div></header>

<section class="hero"><div class="bungkus hero-grid">
 <div>
  <h1>Deteksi kerusakan body mobil dari satu foto</h1>
  <p class="lead">Unggah foto mobil atau ambil foto langsung dari kamera. Goresan, penyok, dan karat ditandai otomatis dengan pengolahan citra klasik.</p>
  <ul class="legenda">
   <li style="--c:var(--goresan)"><i></i>Goresan</li>
   <li style="--c:var(--penyok)"><i></i>Penyok</li>
   <li style="--c:var(--karat)"><i></i>Karat</li>
  </ul>
 </div>
 <figure class="diagram">
  <svg viewBox="0 0 560 250" role="img" aria-label="Sketsa mobil dengan tanda goresan, penyok, dan karat" font-family="Instrument Sans,system-ui,sans-serif">
   <line x1="12" y1="214" x2="548" y2="214" stroke="currentColor" stroke-opacity=".35" stroke-width="2"/>
   <g stroke="currentColor" stroke-width="3" stroke-linejoin="round" stroke-linecap="round">
    <path class="gambar" pathLength="1" style="--t:.1s" d="M44 190 L44 150 Q44 134 62 131 L112 126 Q134 78 196 68 L336 68 Q398 72 436 112 L490 122 Q524 128 528 154 L528 190 Z"/>
    <path class="gambar" pathLength="1" style="--t:.5s" d="M156 120 Q172 84 204 80 L258 80 L258 120 Z"/>
    <path class="gambar" pathLength="1" style="--t:.6s" d="M270 80 L334 80 Q374 84 402 120 L270 120 Z"/>
    <path class="gambar" pathLength="1" style="--t:.8s" d="M264 80 L264 188 M296 144 L322 144"/>
    <path class="gambar" pathLength="1" style="--t:.9s" d="M500 136 L526 136 M44 140 L56 140"/>
    <circle class="gambar" pathLength="1" style="--t:.7s" cx="146" cy="192" r="32" fill="none"/>
    <circle class="gambar" pathLength="1" style="--t:.85s" cx="438" cy="192" r="32" fill="none"/>
    <circle class="gambar" pathLength="1" style="--t:1s" cx="146" cy="192" r="12"/>
    <circle class="gambar" pathLength="1" style="--t:1.1s" cx="438" cy="192" r="12"/>
   </g>
   <path class="gambar" pathLength="1" style="--t:1.5s" stroke="#D63A2F" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" d="M300 164 L316 152 L330 166 L346 153 L360 167"/>
   <circle class="gambar" pathLength="1" style="--t:2.1s" cx="92" cy="152" r="26" stroke="#E0A000" stroke-width="5" stroke-dasharray="1" fill="none"/>
   <path class="muncul" style="--t:2.6s" fill="#E8651A" d="M452 140 q10 -10 22 -4 q14 -2 16 10 q8 8 -2 16 q-8 10 -22 6 q-16 2 -18 -12 q-6 -8 4 -16z"/>
   <g class="muncul" style="--t:1.9s" font-size="20" font-weight="700">
    <path d="M330 168 L330 204" stroke="#D63A2F" stroke-width="2"/><text x="336" y="240" text-anchor="middle" fill="#D63A2F">goresan</text>
   </g>
   <g class="muncul" style="--t:2.4s" font-size="20" font-weight="700">
    <path d="M92 178 L92 214" stroke="#E0A000" stroke-width="2"/><text x="92" y="240" text-anchor="middle" fill="#E0A000">penyok</text>
   </g>
   <g class="muncul" style="--t:2.9s" font-size="20" font-weight="700">
    <path d="M472 170 L472 214" stroke="#E8651A" stroke-width="2"/><text x="494" y="240" text-anchor="middle" fill="#E8651A">karat</text>
   </g>
  </svg>
  <figcaption>Tiap temuan ditandai dan diberi label langsung pada foto Anda.</figcaption>
 </figure>
</div></section>

<main class="bungkus">
<form class="lembar" method="post" enctype="multipart/form-data" id="f">
 <h2 class="langkah"><i>1</i>Pilih foto mobil</h2>
 <label class="drop" id="drop">
  <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 15a3 3 0 0 1 3-3h6l3-4h12l3 4h6a3 3 0 0 1 3 3v21a3 3 0 0 1-3 3H9a3 3 0 0 1-3-3z"/><circle cx="24" cy="25" r="7.5"/></svg>
  <b id="fname">Klik atau seret foto mobil ke sini</b>
  <small>JPG atau PNG, maksimal 16 MB</small>
  <input type="file" name="foto" id="foto" accept="image/*" required>
 </label>
 <div class="sumber">
  <button type="button" class="teks-tombol" id="btnHp">Foto langsung (kamera HP)</button>
  <button type="button" class="teks-tombol" id="btnWeb">Kamera laptop / webcam</button>
  <input type="file" id="fotoHp" accept="image/*" capture="environment" hidden>
  <p class="sumber-info" id="infoWeb">Kamera laptop hanya aktif lewat alamat http://127.0.0.1:5001 (di laptop itu sendiri) atau lewat https. Di HP, pakai tombol "Foto langsung".</p>
 </div>
 <div class="roihint" id="roihint"><b>Opsional:</b> seret pada foto untuk memilih bagian yang dianalisis, misalnya hanya panel yang rusak tanpa lampu atau tangan.</div>
 <div class="pv" id="pv"><img id="prev" alt="Pratinjau foto"><div id="roi"></div></div>
 <div class="roibar" id="roibar"><span id="roitxt">Seluruh foto dianalisis</span><button type="button" class="teks-tombol" id="roireset">Atur ulang area</button></div>
 <input type="hidden" name="roi" id="roival">

 <hr class="sekat">
 <h2 class="langkah"><i>2</i>Pengaturan <em>(opsional)</em></h2>
 <div class="sakelar-baris">
  <label class="sakelar"><input type="checkbox" name="karat" {{ 'checked' if s.karat }}><span class="geser"></span><span><b>Deteksi karat</b><small>Bercak oranye-cokelat pada cat</small></span></label>
  <label class="sakelar"><input type="checkbox" name="penyok" {{ 'checked' if s.penyok }}><span class="geser"></span><span><b>Deteksi penyok</b><small>Metode klasik, masih lemah</small></span></label>
  <label class="sakelar"><input type="checkbox" name="fokus" {{ 'checked' if s.fokus }}><span class="geser"></span><span><b>Fokus satu kerusakan</b><small>Tampilkan hanya temuan terkuat</small></span></label>
 </div>
 <details><summary>Pengaturan lanjutan</summary>
  <div class="params">
   <label>Pembatas area body
    <select name="mask">{% for v in ['warna','grabcut','none'] %}<option value="{{ v }}" {{ 'selected' if v == s.mask }}>{{ v }}</option>{% endfor %}</select></label>
   <label>Mode goresan
    <select name="mode">{% for v in ['kelompok','garis'] %}<option value="{{ v }}" {{ 'selected' if v == s.mode }}>{{ v }}</option>{% endfor %}</select></label>
   <label>Ambang skor relatif goresan <input type="number" name="rel" step="0.05" min="0" max="1" value="{{ s.rel }}"></label>
   <label>Maks deteksi per jenis (0 = bebas) <input type="number" name="topk" min="0" placeholder="bawaan"></label>
  </div>
 </details>
 <button type="submit" class="kirim" id="btn">Analisis kerusakan</button>
</form>

{% if error %}<div class="err" role="alert"><b>Foto belum bisa dianalisis</b>{{ error }}</div>{% endif %}

{% if r %}
{% set lvl = {'ok':0,'yl':1,'or':2,'rd':3}[r.kelas] %}
<section class="hasil" id="hasil">
 <div class="hasil-kepala">
  <div>
   <h2>Hasil analisis</h2>
   <p class="vonis {{ r.kelas }}">{{ r.tingkat|capitalize }}</p>
  </div>
  <div class="meter {{ r.kelas }}" role="img" aria-label="Tingkat kerusakan: {{ r.tingkat|capitalize }}">
   {% for nama in ['Ringan','Sedang','Berat'] %}<div><span class="{{ 'on' if loop.index0 < lvl }}"></span>{{ nama }}</div>{% endfor %}
  </div>
 </div>

 <div class="angka">
  <div><b>{{ r.cacah.goresan }}</b><span style="--c:var(--goresan)"><i></i>goresan</span></div>
  <div><b>{{ r.cacah.penyok }}</b><span style="--c:var(--penyok)"><i></i>penyok</span></div>
  <div><b>{{ r.cacah.karat }}</b><span style="--c:var(--karat)"><i></i>karat</span></div>
  <div><b>{{ r.persen }}%</b><span style="--c:var(--aksen)"><i></i>area rusak dari body</span></div>
 </div>

 {% if r.asli_judul == 'Foto asli' %}
 <div class="banding" id="banding">
  <img src="{{ r.anotasi }}" alt="Hasil deteksi">
  <img class="atas" src="{{ r.asli }}" alt="Foto asli">
  <span class="tag kiri">Foto asli</span><span class="tag kanan">Hasil deteksi</span>
  <div class="garis"></div>
  <input type="range" min="0" max="100" value="50" aria-label="Geser untuk membandingkan foto asli dan hasil deteksi">
 </div>
 {% else %}
 <div class="dua">
  <figure><figcaption>{{ r.asli_judul }}</figcaption><img src="{{ r.asli }}" alt="{{ r.asli_judul }}"></figure>
  <figure><figcaption>Hasil deteksi (hanya area dipilih)</figcaption><img src="{{ r.anotasi }}" alt="Hasil deteksi"></figure>
 </div>
 {% endif %}
 <div class="alat">
  <ul class="legenda">
   <li style="--c:var(--goresan)"><i></i>Goresan</li>
   <li style="--c:var(--penyok)"><i></i>Penyok</li>
   <li style="--c:var(--karat)"><i></i>Karat</li>
  </ul>
  <a class="teks-tombol" href="{{ r.anotasi }}" download="hasil-deteksi.jpg">Unduh gambar hasil</a>
 </div>

 {% if r.dets %}
 <div class="tabel-bungkus"><table><tr><th>No</th><th>Jenis</th><th>Posisi (x, y)</th><th>Ukuran</th><th>Keterangan</th></tr>
 {% for d in r.dets %}<tr><td>{{ loop.index }}</td><td><span class="titik" style="background:{{ d.warna }}"></span>{{ d.jenis }}</td>
  <td>{{ d.pos }}</td><td>{{ d.wh }}</td><td>{{ d.ket }}</td></tr>{% endfor %}
 </table></div>
 {% else %}<p class="kosong"><b>Tidak ada kerusakan terdeteksi pada pengaturan ini.</b><br>Coba pilih area yang lebih dekat ke bagian yang rusak, atau matikan Fokus satu kerusakan.</p>{% endif %}
 <p class="catatan">Penyok: {{ 'memakai metode klasik (lemah).' if r.metode == 'klasik' else 'tidak dijalankan.' }} Tingkat kerusakan adalah skor sederhana dari jumlah dan luas area terdeteksi, bukan penilaian teknisi.</p>

 <div class="tahap">
  <h3>Tahapan pengolahan citra</h3>
  <div class="tahap-grid">
   {% for t, src in r.stages %}<figure><figcaption>{{ t }}</figcaption><img src="{{ src }}" alt="{{ t }}" data-zoom></figure>{% endfor %}
  </div>
 </div>
</section>
{% endif %}
</main>

<footer>
 <p>Pengolahan citra klasik (OpenCV + NumPy), tanpa deep learning.</p>
 <p>Metode: Black-Hat dan Top-Hat, Canny, CLAHE, HSV, morfologi, z-score.</p>
</footer>
<dialog id="zoom"><img alt="Tampilan diperbesar"></dialog>
<dialog id="kamera">
 <div class="kam">
  <video id="vid" playsinline muted></video>
  <p id="kpesan" class="kpesan" role="alert"></p>
  <div class="kam-tombol">
   <button type="button" class="kirim" id="kJepret">Ambil foto</button>
   <button type="button" class="teks-tombol" id="kBalik">Balik kamera</button>
   <button type="button" class="teks-tombol" id="kTutup">Tutup</button>
  </div>
 </div>
</dialog>

<script>
 const foto=document.getElementById('foto'),drop=document.getElementById('drop'),prev=document.getElementById('prev');
 const pv=document.getElementById('pv'),roi=document.getElementById('roi'),roival=document.getElementById('roival'),
  roitxt=document.getElementById('roitxt'),roibar=document.getElementById('roibar'),roihint=document.getElementById('roihint');
 function resetRoi(){roi.style.display='none';roival.value='';roitxt.textContent='Seluruh foto dianalisis';}
 function drawRoi(x0,y0,x1,y1){
  if(x1-x0<0.03||y1-y0<0.03){resetRoi();return;}
  roi.style.display='block';roi.style.left=x0*100+'%';roi.style.top=y0*100+'%';
  roi.style.width=(x1-x0)*100+'%';roi.style.height=(y1-y0)*100+'%';
  roival.value=[x0,y0,x1,y1].map(v=>v.toFixed(4)).join(',');
  roitxt.textContent='Area dipilih: '+Math.round((x1-x0)*100)+'% x '+Math.round((y1-y0)*100)+'% dari foto';}
 let st=null;const cl=v=>Math.max(0,Math.min(1,v));
 function pos(e){const b=pv.getBoundingClientRect();return {x:cl((e.clientX-b.left)/b.width),y:cl((e.clientY-b.top)/b.height)};}
 pv.addEventListener('pointerdown',e=>{st=pos(e);pv.setPointerCapture(e.pointerId);});
 pv.addEventListener('pointermove',e=>{if(!st)return;const p=pos(e);drawRoi(Math.min(st.x,p.x),Math.min(st.y,p.y),Math.max(st.x,p.x),Math.max(st.y,p.y));});
 pv.addEventListener('pointerup',()=>{st=null;});
 document.getElementById('roireset').addEventListener('click',resetRoi);
 function show(){const f=foto.files[0];if(!f)return;document.getElementById('fname').textContent=f.name;
  prev.src=URL.createObjectURL(f);pv.style.display='block';roibar.style.display='flex';roihint.style.display='block';resetRoi();}
 foto.addEventListener('change',show);
 ['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
 ['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
 drop.addEventListener('drop',ev=>{if(ev.dataTransfer.files.length){foto.files=ev.dataTransfer.files;show();}});
 document.getElementById('f').addEventListener('submit',()=>{const b=document.getElementById('btn');
  b.disabled=true;b.innerHTML='<span class="spin"></span>Menganalisis...';});

 // ---- ambil foto langsung dari kamera ----
 function pakaiFile(f){const dt=new DataTransfer();dt.items.add(f);foto.files=dt.files;show();}
 const fotoHp=document.getElementById('fotoHp');
 document.getElementById('btnHp').addEventListener('click',()=>fotoHp.click());
 fotoHp.addEventListener('change',()=>{if(fotoHp.files[0])pakaiFile(fotoHp.files[0]);});

 const dlg=document.getElementById('kamera'),vid=document.getElementById('vid'),kpesan=document.getElementById('kpesan'),
  btnWeb=document.getElementById('btnWeb');
 let strm=null,hadap='environment';
 function stopKamera(){if(strm){strm.getTracks().forEach(t=>t.stop());strm=null;}vid.srcObject=null;}
 async function bukaKamera(){
  stopKamera();kpesan.textContent='';
  try{
   strm=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:hadap},width:{ideal:1920},height:{ideal:1080}},audio:false});
   vid.srcObject=strm;await vid.play();
  }catch(err){
   kpesan.textContent=(err&&err.name==='NotAllowedError')
    ?'Izin kamera ditolak. Izinkan kamera di pengaturan browser, lalu coba lagi.'
    :'Kamera tidak bisa dibuka: '+((err&&err.message)||err);
  }}
 if(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&window.isSecureContext){
  btnWeb.addEventListener('click',()=>{dlg.showModal();bukaKamera();});
 }else{
  btnWeb.disabled=true;btnWeb.style.opacity='.5';btnWeb.style.cursor='not-allowed';
  document.getElementById('infoWeb').style.display='block';
 }
 document.getElementById('kBalik').addEventListener('click',()=>{hadap=hadap==='environment'?'user':'environment';bukaKamera();});
 document.getElementById('kTutup').addEventListener('click',()=>dlg.close());
 dlg.addEventListener('close',stopKamera);
 document.getElementById('kJepret').addEventListener('click',()=>{
  if(!vid.videoWidth)return;
  const c=document.createElement('canvas');c.width=vid.videoWidth;c.height=vid.videoHeight;
  c.getContext('2d').drawImage(vid,0,0);
  c.toBlob(b=>{if(!b)return;pakaiFile(new File([b],'kamera-'+Date.now()+'.jpg',{type:'image/jpeg'}));dlg.close();},'image/jpeg',0.92);
 });

 const ban=document.getElementById('banding');
 if(ban){const rg=ban.querySelector('input');rg.addEventListener('input',()=>ban.style.setProperty('--p',rg.value+'%'));}
 const zm=document.getElementById('zoom');
 document.querySelectorAll('img[data-zoom]').forEach(im=>im.addEventListener('click',()=>{zm.querySelector('img').src=im.src;zm.showModal();}));
 zm.addEventListener('click',()=>zm.close());
 const hasil=document.getElementById('hasil');
 if(hasil){hasil.scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'});}
</script>
</body></html>"""


def hex_warna(bgr):
    return "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


@app.route("/", methods=["GET", "POST"])
def index():
    r, error = None, None
    s = {"mask": DEF["mask"], "mode": DEF["mode"], "rel": DEF["rel"],
         "karat": DEF["aktif"]["karat"], "penyok": True, "fokus": True}
    if request.method == "POST":
        f = request.files.get("foto")
        data = np.frombuffer(f.read(), np.uint8) if f else None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None and data.size else None
        if img is None:
            error = "File tidak bisa dibaca sebagai gambar. Pakai JPG atau PNG."
        else:
            s = {"mask": request.form.get("mask", s["mask"]), "mode": request.form.get("mode", s["mode"]),
                 "rel": request.form.get("rel", s["rel"]),
                 "karat": request.form.get("karat") == "on", "penyok": request.form.get("penyok") == "on",
                 "fokus": request.form.get("fokus") == "on"}
            kotak = None
            try:
                asli = img
                img, kotak = ambil_roi(img, request.form.get("roi", ""))
                h, metode = jalankan(img, request.form)
            except Exception as e:  # tampilkan pesan, jangan biarkan server error 500
                error = f"Gagal memproses gambar: {e}"
                h, metode = None, None
            if h:
                dets = []
                for d in h["deteksi"]:
                    x, y, w, hh = cv2.boundingRect(d["kontur"])
                    dets.append({"jenis": d["jenis"], "warna": hex_warna(dm.WARNA[d["jenis"]]),
                                 "pos": f"({x}, {y})", "wh": f"{w} x {hh}", "ket": d["ukuran"]})
                kunci = h["tingkat"].split()[-1]
                r = {"metode": metode, "tingkat": h["tingkat"], "kelas": WARNA_TINGKAT.get(kunci, "ok"),
                     "cacah": h["cacah"], "persen": f"{h['persen']:.2f}", "dets": dets,
                     "asli_judul": "Area yang dianalisis" if kotak else "Foto asli",
                     "asli": data_uri(tampilan_roi(asli, kotak) if kotak else h["citra"], 700),
                     "anotasi": data_uri(h["anotasi"], 700),
                     "stages": [("Area body (mask)", data_uri(h["mask_body"], 420)),
                                ("Praproses (CLAHE + blur)", data_uri(h["abu_halus"], 420)),
                                ("Mask kerusakan", data_uri(h["mask_total"], 420))]}
    return render_template_string(PAGE, r=r, error=error, s=s)


def ip_lan():
    """Alamat IP laptop di jaringan lokal (untuk dibuka dari HP)."""
    soket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        soket.connect(("10.255.255.255", 1))
        return soket.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        soket.close()


if __name__ == "__main__":
    PORT = 5001
    if "--hp" in sys.argv:
        # terbuka untuk perangkat di jaringan yang sama (tanpa login), pakai hanya di Wi-Fi tepercaya
        print(f"\nBuka dari HP (Wi-Fi yang sama): http://{ip_lan()}:{PORT}\n")
        app.run(host="0.0.0.0", port=PORT, debug=False)
    else:
        app.run(host="127.0.0.1", port=PORT, debug=False)
