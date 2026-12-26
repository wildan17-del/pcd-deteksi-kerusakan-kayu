"""Inti pengolahan citra Final Project PCD V3 - Deteksi Kerusakan Permukaan Kayu.

Modul ini memuat fungsi yang sama dengan notebook
``Final_Project_PCD_Deteksi_Kerusakan_Kayu_V3_(1).ipynb`` (preprocessing,
segmentasi, deteksi tepi, GLCM, fitur bentuk, kalibrasi ambang, aturan
keputusan, pipeline, eksperimen, dan evaluasi). Perbedaan hanya pada
penghilangan ketergantungan Google Colab/ipywidgets dan pengaturan folder
dataset agar dapat dipakai ulang oleh aplikasi Streamlit.
"""
from __future__ import annotations

import copy
import csv
import math
import os
import re
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

KELAS = ["normal", "retak", "berlubang"]

# ---------------------------------------------------------------------------
# Parameterisasi (sama dengan notebook V3, sel 9)
# ---------------------------------------------------------------------------
CFG_DASAR = dict(
    preprocessing=dict(clahe=False, clip=2.0, tile=(8, 8), gauss=(5, 5), lebar_tetap=None),
    segmentasi=dict(metode="otsu", delta=45, jendela=51),
    tepi=dict(lo=50, hi=150),
    tekstur=dict(levels=8, jarak=1, sudut=(0, 45, 90, 135)),
    bentuk=dict(luas_min_rel=0.0004, luas_min_px=30, rasio_bulat_maks=3.0, fill_min=0.25),
)


def buat_konfig(**ubah):
    """Salin konfigurasi dasar lalu timpa parameter tahap tertentu."""
    cfg = copy.deepcopy(CFG_DASAR)
    for tahap, nilai in ubah.items():
        cfg[tahap].update(nilai)
    return cfg


KONFIG = {
    "K1": buat_konfig(),
    "K2": buat_konfig(preprocessing=dict(clahe=True), segmentasi=dict(metode="lokal")),
    "K3": buat_konfig(
        preprocessing=dict(clahe=True, lebar_tetap=800),
        segmentasi=dict(metode="lokal", jendela=151),
    ),
}

DESKRIPSI_KONFIG = {
    "K1": "Otsu global (baseline)",
    "K2": "CLAHE + kontras lokal jendela 51",
    "K3": "CLAHE + resize 800 px + jendela 151 (terpilih)",
}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def muat_dataset(subset: str, base_dir: str = DATASET_DIR) -> list[dict]:
    """Baca labels.csv dan kembalikan baris untuk satu subset."""
    with open(os.path.join(base_dir, "labels.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["subset"] == subset]


def kondisi_citra(nama: str) -> str:
    """Kondisi pencahayaan dari nama file: cahaya_<kondisi>_<kelas>_<no>.jpg."""
    m = re.search(r"cahaya_([a-z]+)_", nama)
    return m.group(1) if m else "lain"


def load_image(nama: str, subset: str = "pengembangan", base_dir: str = DATASET_DIR) -> np.ndarray:
    """Baca satu citra BGR dari folder dataset/<subset>/<nama>."""
    bgr = cv2.imread(os.path.join(base_dir, subset, nama))
    if bgr is None:
        raise FileNotFoundError(nama)
    return bgr


# ---------------------------------------------------------------------------
# Tahap pipeline (sama dengan notebook V3, sel 13-37)
# ---------------------------------------------------------------------------
def preprocessing(bgr: np.ndarray, p: dict) -> np.ndarray:
    if p.get("lebar_tetap"):  # normalisasi resolusi (jaga rasio aspek)
        h, w = bgr.shape[:2]
        interp = cv2.INTER_AREA if w > p["lebar_tetap"] else cv2.INTER_LINEAR
        bgr = cv2.resize(
            bgr,
            (p["lebar_tetap"], max(1, round(h * p["lebar_tetap"] / w))),
            interpolation=interp,
        )
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if p["clahe"]:
        g = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=p["tile"]).apply(g)
    if p["gauss"]:
        g = cv2.GaussianBlur(g, p["gauss"], 0)
    return g


def segmentasi(g: np.ndarray, s: dict) -> np.ndarray:
    if s["metode"] == "otsu":
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return m
    if s["metode"] == "lokal":
        lok = cv2.GaussianBlur(g.astype(np.float32), (s["jendela"], s["jendela"]), 0)
        return (((lok - g.astype(np.float32)) > s["delta"]).astype(np.uint8)) * 255
    raise ValueError("metode segmentasi tidak dikenal: " + s["metode"])


def ekstraksi_tepi(g: np.ndarray, t: dict) -> tuple[np.ndarray, float]:
    tepi = cv2.Canny(g, t["lo"], t["hi"])
    return tepi, float(np.count_nonzero(tepi)) / tepi.size


_OFFSET = {0: (0, 1), 45: (-1, 1), 90: (1, 0), 135: (1, 1)}  # (dy, dx) per sudut


def ekstraksi_tekstur(g: np.ndarray, t: dict) -> dict:
    L = t["levels"]
    q = (g.astype(np.int32) * L) // 256
    h, w = q.shape
    glcm = np.zeros((L, L), dtype=np.float64)
    for sdt in t["sudut"]:
        dy, dx = (v * t["jarak"] for v in _OFFSET[sdt])
        a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        b = q[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
        glcm += np.bincount((a * L + b).ravel(), minlength=L * L).reshape(L, L)
    p = glcm / glcm.sum()
    I, J = np.indices((L, L))
    mu_i, mu_j = (p * I).sum(), (p * J).sum()
    sd_i = math.sqrt(max((p * (I - mu_i) ** 2).sum(), 1e-9))
    sd_j = math.sqrt(max((p * (J - mu_j) ** 2).sum(), 1e-9))
    return {
        "kontras": float((p * (I - J) ** 2).sum()),
        "homogenitas": float((p / (1 + np.abs(I - J))).sum()),
        "energi": float((p ** 2).sum()),
        "korelasi": float(((I - mu_i) * (J - mu_j) * p).sum() / (sd_i * sd_j)),
    }


def ekstraksi_bentuk(mask: np.ndarray, b: dict) -> tuple[dict, list[tuple[int, int, int, int, str]]]:
    h, w = mask.shape
    total = h * w
    luas_min = max(b["luas_min_rel"] * total, b["luas_min_px"])  # relatif terhadap ukuran citra
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lubang = retak = lubang_maks = 0.0
    komponen = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < luas_min:
            continue
        fill = area / max(bw * bh, 1)
        rasio = max(bw, bh) / max(min(bw, bh), 1)
        if rasio < b["rasio_bulat_maks"] and fill >= b["fill_min"]:
            lubang += area
            lubang_maks = max(lubang_maks, area)
            jenis = "lubang"
        else:
            retak += area
            jenis = "retak"
        komponen.append((int(x), int(y), int(bw), int(bh), jenis))
    luas_komp = (lubang + retak) / total
    fitur = {
        "luas_kerusakan": float(np.count_nonzero(mask)) / total,
        "rasio_lubang": lubang / total,
        "rasio_retak": retak / total,
        "luas_komponen": luas_komp,
        "lubang_maks": lubang_maks / total,
        "dominansi_lubang": (lubang_maks / total) / luas_komp if luas_komp > 0 else 0.0,
        "n_komponen": len(komponen),
    }
    return fitur, komponen


# ---------------------------------------------------------------------------
# Kalibrasi ambang dan aturan keputusan (sama dengan notebook V3, sel 33)
# ---------------------------------------------------------------------------
def ambang_terbaik(nilai_neg, nilai_pos):
    """Cari t sehingga 'pos' jika nilai >= t. Maksimalkan akurasi; seri -> tengah celah terlebar."""
    semua = sorted(set(nilai_neg) | set(nilai_pos))
    kandidat = [(semua[0] - 1e-9, 0.0)] + [
        ((a + b) / 2, b - a) for a, b in zip(semua, semua[1:])
    ] + [(semua[-1] + 1e-9, 0.0)]

    def benar(t):
        return sum(v < t for v in nilai_neg) + sum(v >= t for v in nilai_pos)

    t, _ = max(kandidat, key=lambda k: (benar(k[0]), k[1]))
    return float(t), benar(t) < len(nilai_neg) + len(nilai_pos)


def kalibrasi(hasil_dev: list[dict]) -> dict:
    """Hitung T_RUSAK dan T_LUBANG HANYA dari hasil data pengembangan."""
    normal = [h for h in hasil_dev if h["acuan"] == "normal"]
    retak = [h for h in hasil_dev if h["acuan"] == "retak"]
    lubang = [h for h in hasil_dev if h["acuan"] == "berlubang"]
    assert normal and retak and lubang, "Data pengembangan harus memuat ketiga kelas."
    t_rusak, tp1 = ambang_terbaik(
        [h["luas_komponen"] for h in normal],
        [h["luas_komponen"] for h in retak + lubang],
    )
    t_lubang, tp2 = ambang_terbaik(
        [h["dominansi_lubang"] for h in retak],
        [h["dominansi_lubang"] for h in lubang],
    )
    return {"T_RUSAK": t_rusak, "T_LUBANG": t_lubang, "tumpang": bool(tp1 or tp2)}


def pengambilan_keputusan(f: dict, ambang: dict) -> str:
    if f["luas_komponen"] < ambang["T_RUSAK"]:
        return "normal"
    if f["dominansi_lubang"] >= ambang["T_LUBANG"]:
        return "berlubang"
    return "retak"


def jejak_keputusan(f: dict, ambang: dict) -> list[dict]:
    """Rincian langkah aturan keputusan untuk ditampilkan di antarmuka."""
    langkah = []
    cek1 = f["luas_komponen"] < ambang["T_RUSAK"]
    langkah.append({
        "aturan": "luas_komponen < T_RUSAK",
        "nilai": f"{f['luas_komponen']:.5f} < {ambang['T_RUSAK']:.5f}",
        "hasil": "Ya -> normal" if cek1 else "Tidak -> lanjut",
        "berhenti": cek1,
    })
    if not cek1:
        cek2 = f["dominansi_lubang"] >= ambang["T_LUBANG"]
        langkah.append({
            "aturan": "dominansi_lubang >= T_LUBANG",
            "nilai": f"{f['dominansi_lubang']:.4f} >= {ambang['T_LUBANG']:.5f}",
            "hasil": "Ya -> berlubang" if cek2 else "Tidak -> retak",
            "berhenti": True,
        })
    return langkah


# ---------------------------------------------------------------------------
# Pipeline, eksperimen, evaluasi (sama dengan notebook V3, sel 37-50)
# ---------------------------------------------------------------------------
def pipeline(bgr: np.ndarray, cfg: dict, ambang: dict | None = None) -> dict:
    t0 = time.perf_counter()
    g = preprocessing(bgr, cfg["preprocessing"])
    mask = segmentasi(g, cfg["segmentasi"])
    tepi, kepadatan_tepi = ekstraksi_tepi(g, cfg["tepi"])
    tekstur = ekstraksi_tekstur(g, cfg["tekstur"])
    bentuk, komponen = ekstraksi_bentuk(mask, cfg["bentuk"])
    fitur = {**bentuk, "kepadatan_tepi": kepadatan_tepi, **tekstur}
    label = pengambilan_keputusan(fitur, ambang) if ambang else None
    return {
        "label": label,
        "fitur": fitur,
        "waktu": time.perf_counter() - t0,
        "antara": {"gray": g, "mask": mask, "tepi": tepi, "komponen": komponen},
    }


def eksperimen(daftar_citra: list[dict], konfigurasi: dict) -> tuple[dict, dict]:
    """Jalankan semua konfigurasi pada semua citra. Mengembalikan (hasil, ambang)."""
    hasil, ambang = {}, {}
    for kn, cfg in konfigurasi.items():
        baris = []
        for r in daftar_citra:
            out = pipeline(load_image(r["nama_file"], "pengembangan"), cfg)
            baris.append(dict(
                nama=r["nama_file"], kondisi=kondisi_citra(r["nama_file"]), konfigurasi=kn,
                acuan=r["label"], pred=None, waktu=out["waktu"], **out["fitur"],
            ))
        ambang[kn] = kalibrasi(baris)  # ambang HANYA dari data pengembangan
        for h in baris:
            t0 = time.perf_counter()
            h["pred"] = pengambilan_keputusan(h, ambang[kn])
            h["waktu"] += time.perf_counter() - t0
        hasil[kn] = baris
    return hasil, ambang


def evaluasi(hasil: list[dict]) -> dict:
    n = len(hasil)
    benar = sum(h["pred"] == h["acuan"] for h in hasil)
    per_kelas = {}
    for k in KELAS:
        tp = sum(h["acuan"] == k and h["pred"] == k for h in hasil)
        fp = sum(h["acuan"] != k and h["pred"] == k for h in hasil)
        fn = sum(h["acuan"] == k and h["pred"] != k for h in hasil)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per_kelas[k] = dict(presisi=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)
    conf = np.array([
        [sum(h["acuan"] == a and h["pred"] == p for h in hasil) for p in KELAS]
        for a in KELAS
    ])
    kond = {}
    for c in sorted({h["kondisi"] for h in hasil}):
        sub = [h for h in hasil if h["kondisi"] == c]
        kond[c] = sum(h["pred"] == h["acuan"] for h in sub) / len(sub)
    waktu = [h["waktu"] for h in hasil]
    return dict(
        akurasi=benar / n, benar=benar, n=n, per_kelas=per_kelas, conf=conf,
        per_kondisi=kond, waktu_rata=float(np.mean(waktu)), waktu_maks=float(np.max(waktu)),
    )


def pilih_terbaik(ringkasan: dict) -> list[str]:
    return sorted(
        ringkasan,
        key=lambda k: (
            -ringkasan[k]["akurasi"],
            -min(ringkasan[k]["per_kondisi"].values()),
            ringkasan[k]["waktu_rata"],
        ),
    )


def pengujian_akhir(daftar_uji: list[dict], cfg: dict, ambang: dict, kn: str) -> list[dict]:
    """Jalankan konfigurasi terpilih pada data uji tanpa kalibrasi ulang."""
    hasil = []
    for r in daftar_uji:
        bgr = load_image(r["nama_file"], "uji")
        out = pipeline(bgr, cfg, ambang)
        hasil.append(dict(
            nama=r["nama_file"], kondisi=kondisi_citra(r["nama_file"]), konfigurasi=kn,
            acuan=r["label"], pred=out["label"], waktu=out["waktu"],
            mask=out["antara"]["mask"], tepi=out["antara"]["tepi"],
            komponen=out["antara"]["komponen"], **out["fitur"],
        ))
    return hasil


def jalankan_semua(base_dir: str = DATASET_DIR) -> dict:
    """Hitung eksperimen pengembangan, pemilihan konfigurasi, dan pengujian akhir."""
    dev = muat_dataset("pengembangan", base_dir)
    uji = muat_dataset("uji", base_dir)
    hasil, ambang = eksperimen(dev, KONFIG)
    ringkasan = {kn: evaluasi(hasil[kn]) for kn in KONFIG}
    urut = pilih_terbaik(ringkasan)
    terpilih = urut[0]
    hasil_uji = pengujian_akhir(uji, KONFIG[terpilih], ambang[terpilih], terpilih)
    ringkasan_uji = evaluasi(hasil_uji)
    return {
        "dev": dev,
        "uji": uji,
        "hasil": hasil,
        "ambang": ambang,
        "ringkasan": ringkasan,
        "urut": urut,
        "terpilih": terpilih,
        "hasil_uji": hasil_uji,
        "ringkasan_uji": ringkasan_uji,
    }
