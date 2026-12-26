"""Aplikasi Streamlit - Deteksi Kerusakan Permukaan Kayu (Final Project PCD V3).

Menjalankan lokal:  streamlit run app.py
"""
from __future__ import annotations

import io
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import pcd_core as core

# ---------------------------------------------------------------------------
# Konstanta tampilan
# ---------------------------------------------------------------------------
NAVY = "#1F3A5F"
AMBER = "#C87533"
LABEL_ID = {"normal": "Normal", "retak": "Retak", "berlubang": "Berlubang"}
KONDISI_ID = {"alami": "Alami", "lampu": "Lampu", "redup": "Redup"}
KONFIG_LABEL = {
    "K1": "K1 — Otsu global (baseline)",
    "K2": "K2 — CLAHE + kontras lokal (jendela 51)",
    "K3": "K3 — CLAHE + resize 800 px + jendela 151 (terpilih)",
}
KELAS_ID = [LABEL_ID[k] for k in core.KELAS]

st.set_page_config(
    page_title="Deteksi Kerusakan Permukaan Kayu | Final Project PCD",
    page_icon="🪵",
    layout="wide",
    initial_sidebar_state="expanded",
)

_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])


def show_image(img, caption=None):
    """Tampilkan gambar dengan API yang sesuai versi Streamlit."""
    if _ST_VER >= (1, 49):
        st.image(img, caption=caption, width="stretch")
    else:
        st.image(img, caption=caption, use_container_width=True)


def show_df(df, **kwargs):
    """Tampilkan dataframe selebar kontainer sesuai versi Streamlit."""
    if _ST_VER >= (1, 49):
        st.dataframe(df, width="stretch", **kwargs)
    else:
        st.dataframe(df, use_container_width=True, **kwargs)


def fmt(x: float, n: int = 4) -> str:
    return f"{x:.{n}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
.stApp { background: #F7F9FC; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1260px; }
h1, h2, h3, h4 { color: #1F3A5F !important; }

/* Hero */
.hero {
  background: linear-gradient(135deg, #1F3A5F 0%, #2E527F 60%, #3D6394 100%);
  color: #fff; border-radius: 20px; padding: 26px 32px; margin-bottom: 16px;
  box-shadow: 0 12px 28px rgba(31, 58, 95, .20);
}
.hero .kicker { font-size: .74rem; letter-spacing: .16em; font-weight: 800; color: #F5C08A; text-transform: uppercase; margin-bottom: 8px; }
.hero h1 { color: #fff !important; font-size: 2rem; margin: 0 0 8px 0; padding: 0; line-height: 1.15; font-weight: 800; }
.hero p { color: #DCE6F3; margin: 0; font-size: .96rem; line-height: 1.55; max-width: 820px; }
.hero .chips { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
.hero .chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.24); color: #fff; padding: 4px 11px; border-radius: 999px; font-size: .76rem; font-weight: 600; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #E9EEF6; padding: 6px; border-radius: 12px; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 14px; font-weight: 600; color: #3B4B60; }
.stTabs [aria-selected="true"] { background: #FFFFFF !important; color: #1F3A5F !important; box-shadow: 0 1px 3px rgba(16,24,40,.10); }
.stTabs [data-baseweb="tab-highlight"] { background-color: #C87533; height: 3px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* Metric bawaan Streamlit */
[data-testid="stMetric"] { background: #fff; border: 1px solid #DCE3EC; border-radius: 14px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
[data-testid="stMetricLabel"] p { font-size: .78rem !important; color: #5B6573 !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #1F3A5F; font-size: 1.45rem; }

/* Kartu konfigurasi */
.cfg-card { background: #fff; border: 1px solid #DCE3EC; border-radius: 16px; padding: 18px 20px; min-height: 258px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.cfg-card.win { border: 2px solid #C87533; background: #FFFBF5; }
.cfg-card .tag { display: inline-block; font-size: .68rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; padding: 3px 9px; border-radius: 999px; background: #EEF2F8; color: #1F3A5F; }
.cfg-card.win .tag { background: #FCEBD8; color: #8A4B12; }
.cfg-card .big { font-size: 2.05rem; font-weight: 800; color: #1F3A5F; line-height: 1.1; margin-top: 10px; }
.cfg-card .muted { color: #5B6573; font-size: .84rem; line-height: 1.55; }
.cfg-card .win-note { color: #8A4B12; font-weight: 700; font-size: .8rem; }

/* Kartu statistik */
.stat-card { background: #fff; border: 1px solid #DCE3EC; border-radius: 14px; padding: 14px 16px; height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.stat-card .t { font-size: .74rem; font-weight: 700; color: #5B6573; letter-spacing: .04em; text-transform: uppercase; }
.stat-card .v { font-size: 1.38rem; font-weight: 800; color: #1F3A5F; line-height: 1.25; margin-top: 2px; }
.stat-card .s { font-size: .78rem; color: #5B6573; line-height: 1.4; }

/* Verdict */
.verdict { border-radius: 16px; padding: 18px 22px; margin: 6px 0 14px 0; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px; border: 1px solid; }
.verdict.normal { background: #EAF7EF; border-color: #B9E2C8; }
.verdict.retak { background: #FFF5E6; border-color: #F2D2A5; }
.verdict.berlubang { background: #FDECEA; border-color: #F2B8B2; }
.verdict.normal .value { color: #1E7A46; }
.verdict.retak .value { color: #A85A12; }
.verdict.berlubang .value { color: #B42318; }
.verdict .label { font-size: .72rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; color: #5B6573; }
.verdict .value { font-size: 2rem; font-weight: 800; line-height: 1.15; }
.verdict .meta { font-size: .84rem; color: #3F4B5B; }
.pill { display: inline-block; padding: 6px 13px; border-radius: 999px; font-size: .8rem; font-weight: 800; letter-spacing: .03em; }
.pill.ok { background: #1E7A46; color: #fff; }
.pill.bad { background: #B42318; color: #fff; }
.pill.neutral { background: #E9EEF6; color: #1F3A5F; }

/* Catatan */
.note { background: #F4F7FB; border-left: 4px solid #1F3A5F; padding: 12px 16px; border-radius: 10px; font-size: .88rem; color: #2B3A4A; line-height: 1.55; margin: 6px 0 12px 0; }
.note.warn { background: #FFF8EC; border-left-color: #C87533; }

/* Langkah pipeline */
.step { background: #fff; border: 1px solid #DCE3EC; border-top: 4px solid #C87533; border-radius: 12px; padding: 14px 14px 12px 14px; min-height: 228px; height: 100%; }
.step .num { font-size: .68rem; font-weight: 800; color: #C87533; letter-spacing: .1em; }
.step .name { font-weight: 700; color: #1F3A5F; margin: 4px 0 5px 0; font-size: .93rem; }
.step .desc { color: #5B6573; font-size: .79rem; line-height: 1.45; }

/* Aturan keputusan */
.trace { background: #fff; border: 1px solid #DCE3EC; border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; }
.trace .row { display: flex; gap: 10px; align-items: baseline; padding: 5px 0; border-bottom: 1px dashed #E3E9F1; font-size: .86rem; }
.trace .row:last-child { border-bottom: none; }
.trace .ico { font-weight: 800; width: 18px; flex: 0 0 18px; }
.trace .ok { color: #1E7A46; }
.trace .no { color: #B42318; }
.trace .next { color: #5B6573; }

/* Sidebar */
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E3E9F1; }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
.side-title { font-weight: 800; color: #1F3A5F; font-size: 1.05rem; line-height: 1.25; margin-bottom: 2px; }
.side-sub { color: #5B6573; font-size: .78rem; margin-bottom: 12px; }
.side-box { background: #F4F7FB; border: 1px solid #DCE3EC; border-radius: 12px; padding: 12px 14px; margin-top: 8px; font-size: .82rem; color: #2B3A4A; line-height: 1.55; }
.side-box b { color: #1F3A5F; }
.side-box .row { display: flex; justify-content: space-between; gap: 10px; padding: 2px 0; }
.side-box .row span:last-child { font-weight: 700; color: #1F3A5F; font-variant-numeric: tabular-nums; }
.side-credit { color: #7A8697; font-size: .74rem; line-height: 1.5; margin-top: 14px; }

/* Gallery */
.uji-title { font-weight: 800; color: #1F3A5F; font-size: 1rem; margin-bottom: 2px; }
.uji-sub { color: #5B6573; font-size: .8rem; margin-bottom: 6px; }

/* Tabel pandas */
[data-testid="stDataFrame"] { border: 1px solid #DCE3EC; border-radius: 12px; overflow: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data (dihitung sekali, lalu di-cache)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Menjalankan pipeline pada data pengembangan dan data uji...")
def muat_semua() -> dict:
    return core.jalankan_semua()


data = muat_semua()
DEV = data["dev"]
UJI = data["uji"]
HASIL = data["hasil"]
AMBANG = data["ambang"]
RINGKASAN = data["ringkasan"]
URUT = data["urut"]
TERPILIH = data["terpilih"]
HASIL_UJI = data["hasil_uji"]
RINGKASAN_UJI = data["ringkasan_uji"]


# ---------------------------------------------------------------------------
# Helper visual
# ---------------------------------------------------------------------------
def resize_seperti_pipeline(bgr: np.ndarray, cfg: dict) -> np.ndarray:
    lebar = cfg["preprocessing"].get("lebar_tetap")
    if not lebar:
        return bgr
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if w > lebar else cv2.INTER_LINEAR
    return cv2.resize(bgr, (lebar, max(1, round(h * lebar / w))), interpolation=interp)


def gambar_komponen(bgr: np.ndarray, cfg: dict, komponen: list) -> np.ndarray:
    """Citra RGB dengan kotak pembatas komponen (merah = lubang, jingga = retak)."""
    vis = cv2.cvtColor(resize_seperti_pipeline(bgr, cfg), cv2.COLOR_BGR2RGB).copy()
    for x, y, bw, bh, jenis in komponen:
        warna = (220, 38, 38) if jenis == "lubang" else (245, 158, 11)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), warna, 3)
    return vis


def stat_card(title: str, value: str, sub: str) -> str:
    return (
        f'<div class="stat-card"><div class="t">{title}</div>'
        f'<div class="v">{value}</div><div class="s">{sub}</div></div>'
    )


def fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def fig_ringkasan_eksperimen(ringkasan: dict) -> bytes:
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    kn_list = ["K1", "K2", "K3"]
    akurasi = [ringkasan[k]["akurasi"] * 100 for k in kn_list]
    waktu = [ringkasan[k]["waktu_rata"] * 1000 for k in kn_list]
    ax[0].bar(kn_list, akurasi, color=["#9DB2CC", "#5C82B5", NAVY], width=0.58)
    ax[0].axhline(80, color="#C0392B", ls="--", lw=1.2, label="Target 80%")
    ax[0].set_ylim(0, 108)
    ax[0].set_ylabel("Akurasi (%)")
    ax[0].set_title("Kualitas hasil (data pengembangan)", fontsize=11, color=NAVY, fontweight="bold")
    ax[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    for i, k in enumerate(kn_list):
        ax[0].text(i, akurasi[i] + 2, f"{ringkasan[k]['akurasi']:.0%}", ha="center", fontsize=9, fontweight="bold")
    ax[1].bar(kn_list, waktu, color=["#F2C9A2", "#E29A5B", AMBER], width=0.58)
    ax[1].set_ylabel("Waktu rata-rata (ms/citra)")
    ax[1].set_title("Waktu komputasi", fontsize=11, color=NAVY, fontweight="bold")
    for i, k in enumerate(kn_list):
        ax[1].text(i, waktu[i] + max(waktu) * 0.02, f"{waktu[i]:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax[1].set_ylim(0, max(waktu) * 1.18)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=9)
    fig.tight_layout()
    return fig_png(fig)


def fig_confusion(confs: dict, akurasi: dict, judul: str = "") -> bytes:
    keys = list(confs)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.25 * len(keys), 3.6))
    axes = np.atleast_1d(axes)
    for ax, kn in zip(axes, keys):
        conf = confs[kn]
        vmax = max(int(conf.max()), 1)
        ax.imshow(conf, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(conf.shape[0]):
            for j in range(conf.shape[1]):
                val = int(conf[i, j])
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > vmax * 0.55 else NAVY, fontsize=11, fontweight="bold")
        ax.set_xticks(range(3), KELAS_ID, fontsize=8.5)
        ax.set_yticks(range(3), KELAS_ID, fontsize=8.5)
        ax.set_xlabel("Prediksi", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("Acuan", fontsize=9)
        ax.set_title(f"{kn} — akurasi {akurasi[kn]:.0%}", fontsize=10, color=NAVY, fontweight="bold")
    if judul:
        fig.suptitle(judul, fontsize=11.5, color=NAVY, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig_png(fig)


@st.cache_data(show_spinner=False)
def komparasi_mask_png(nama: str) -> bytes:
    """Gambar perbandingan citra asli + mask K1/K2/K3 untuk satu citra pengembangan."""
    bgr = core.load_image(nama, "pengembangan")
    acuan = next(r["label"] for r in DEV if r["nama_file"] == nama)
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6))
    axes[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"{nama}\nAcuan: {LABEL_ID[acuan]}", fontsize=8.5)
    for col, kn in enumerate(("K1", "K2", "K3"), start=1):
        out = core.pipeline(bgr, core.KONFIG[kn], AMBANG[kn])
        axes[col].imshow(out["antara"]["mask"], cmap="gray")
        benar = out["label"] == acuan
        axes[col].set_title(
            f"{kn}: prediksi {LABEL_ID[out['label']]} ({'benar' if benar else 'salah'})",
            fontsize=9, color="#1E7A46" if benar else "#B42318", fontweight="bold",
        )
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    return fig_png(fig)


def buat_kondisi_chips(hasil: list[dict]) -> str:
    kondisi = sorted({h["kondisi"] for h in hasil})
    chips = []
    for c in kondisi:
        sub = [h for h in hasil if h["kondisi"] == c]
        benar = sum(h["pred"] == h["acuan"] for h in sub)
        chips.append(
            f'<span class="pill neutral" style="font-weight:700;">{KONDISI_ID.get(c, c)}: '
            f'{benar}/{len(sub)} = {benar / len(sub):.0%}</span>'
        )
    return '<div style="display:flex; flex-wrap:wrap; gap:8px; margin:2px 0 12px 0;">' + "".join(chips) + "</div>"


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <div class="kicker">Final Project Pengolahan Citra Digital · Notebook V3</div>
  <h1>Deteksi Kerusakan Permukaan Kayu</h1>
  <p>Klasifikasi citra close-up permukaan kayu ke dalam tiga kelas—<b>Normal</b>, <b>Retak</b>, dan <b>Berlubang</b>—menggunakan segmentasi, deteksi tepi Canny, tekstur GLCM, fitur bentuk, dan aturan keputusan yang ambangnya dikalibrasi dari data pengembangan.</p>
  <div class="chips">
    <span class="chip">Rule-based · tanpa deep learning</span>
    <span class="chip">3 konfigurasi (K1–K3)</span>
    <span class="chip">10 citra pengembangan · 5 citra uji</span>
    <span class="chip">Target akurasi ≥ 80% · waktu ≤ 1 detik/citra</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">🪵 Panel Deteksi</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-sub">Pilih konfigurasi pipeline untuk klasifikasi citra.</div>', unsafe_allow_html=True)
    kn = st.selectbox(
        "Konfigurasi pipeline",
        options=["K1", "K2", "K3"],
        index=2,
        format_func=lambda k: KONFIG_LABEL[k],
    )
    if kn != TERPILIH:
        st.caption(f"ℹ️ Konfigurasi terpilih dari data pengembangan adalah **{TERPILIH}**; pilihan Anda saat ini **{kn}**.")
    else:
        st.caption(f"✅ Konfigurasi terpilih dari data pengembangan: **{TERPILIH}**.")

    amb = AMBANG[kn]
    cfg = core.KONFIG[kn]
    st.markdown(
        f"""
<div class="side-box">
  <div style="font-weight:700;color:#1F3A5F;margin-bottom:4px;">Ambang kalibrasi {kn}</div>
  <div class="row"><span>T_RUSAK</span><span>{fmt(amb['T_RUSAK'], 5)}</span></div>
  <div class="row"><span>T_LUBANG</span><span>{fmt(amb['T_LUBANG'], 5)}</span></div>
  <div class="row"><span>Kelas tumpang tindih</span><span>{'Ya' if amb['tumpang'] else 'Tidak'}</span></div>
  <div style="margin-top:6px;color:#5B6573;font-size:.76rem;">Ambang dihitung dari 10 citra pengembangan dengan aturan <i>ambang_terbaik</i>.</div>
</div>
""",
        unsafe_allow_html=True,
    )
    with st.expander("Parameter konfigurasi", expanded=False):
        st.write(
            {
                "CLAHE": cfg["preprocessing"]["clahe"],
                "Resize lebar": cfg["preprocessing"]["lebar_tetap"] or "tidak",
                "Segmentasi": cfg["segmentasi"]["metode"],
                "Jendela kontras lokal": cfg["segmentasi"]["jendela"],
                "Delta": cfg["segmentasi"]["delta"],
                "Canny": cfg["tepi"],
                "GLCM": f"{cfg['tekstur']['levels']} level, jarak {cfg['tekstur']['jarak']}",
                "Luas min (relatif)": cfg["bentuk"]["luas_min_rel"],
                "Luas min (px)": cfg["bentuk"]["luas_min_px"],
                "Rasio bulat maks": cfg["bentuk"]["rasio_bulat_maks"],
                "Fill min": cfg["bentuk"]["fill_min"],
            }
        )
    st.markdown(
        """
<div class="side-credit">
  <b>Muhammad Wildan Ashidiqi</b><br>
  NIM 24.0504.0010 · Kelas 5A<br>
  Teknik Informatika — Universitas Muhammadiyah Magelang
</div>
""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Tabs (urutan tampilan: Deteksi, Eksperimen, Uji, Tentang)
# ---------------------------------------------------------------------------
tab_deteksi, tab_eksperimen, tab_uji, tab_tentang = st.tabs(
    ["🔍 Deteksi Citra", "📊 Eksperimen Pengembangan", "🎯 Pengujian Akhir (Uji)", "ℹ️ Tentang Pipeline"]
)

# ===========================================================================
# TAB 2 - EKSPERIMEN PENGEMBANGAN
# ===========================================================================
with tab_eksperimen:
    st.markdown("### Eksperimen tiga konfigurasi pada data pengembangan")
    st.caption(
        "10 citra pengembangan × 3 konfigurasi = 30 pengujian. Setiap konfigurasi memakai ambang yang "
        "dikalibrasi dari data pengembangan itu sendiri (data uji tidak dipakai di sini)."
    )

    cols = st.columns(3)
    for col, k in zip(cols, ["K1", "K2", "K3"]):
        s = RINGKASAN[k]
        win = k == TERPILIH
        with col:
            tag = f"Terpilih · {k}" if win else f"Konfigurasi · {k}"
            extra = '<div class="win-note" style="margin-top:8px;">★ Konfigurasi terbaik menurut kriteria berurutan</div>' if win else ""
            st.markdown(
                f"""
<div class="cfg-card {'win' if win else ''}">
  <span class="tag">{tag}</span>
  <div class="big">{s['akurasi']:.0%}</div>
  <div class="muted">{s['benar']}/{s['n']} citra benar · {core.DESKRIPSI_KONFIG[k]}</div>
  <div class="muted" style="margin-top:8px;">
    Waktu rata-rata <b>{s['waktu_rata'] * 1000:.1f} ms</b> · maks <b>{s['waktu_maks'] * 1000:.1f} ms</b><br>
    Konsistensi kondisi terendah <b>{min(s['per_kondisi'].values()):.0%}</b>
  </div>
  {extra}
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown("#### Grafik akurasi dan waktu")
    show_image(fig_ringkasan_eksperimen(RINGKASAN))

    kiri, kanan = st.columns([1.0, 1.0])
    with kiri:
        st.markdown("##### Ambang hasil kalibrasi data pengembangan")
        df_amb = pd.DataFrame(
            [
                {
                    "Konfigurasi": k,
                    "T_RUSAK": fmt(AMBANG[k]["T_RUSAK"], 5),
                    "T_LUBANG": fmt(AMBANG[k]["T_LUBANG"], 5),
                    "Kelas tumpang tindih": "Ya" if AMBANG[k]["tumpang"] else "Tidak",
                }
                for k in ["K1", "K2", "K3"]
            ]
        )
        show_df(df_amb, hide_index=True)
        st.caption("Kelas tumpang tindih berarti masih ada citra pengembangan yang posisi fiturnya berada di sisi ambang yang salah.")
    with kanan:
        st.markdown("##### Akurasi per kondisi cahaya")
        kondisi = sorted({h["kondisi"] for h in HASIL["K1"]})
        df_kond = pd.DataFrame(
            [
                {"Konfigurasi": k, **{KONDISI_ID.get(c, c): f"{RINGKASAN[k]['per_kondisi'][c]:.0%}" for c in kondisi}}
                for k in ["K1", "K2", "K3"]
            ]
        )
        show_df(df_kond, hide_index=True)
        st.caption("Konsistensi = akurasi pada kondisi cahaya terendah.")

    st.markdown("#### Confusion matrix")
    show_image(
        fig_confusion(
            {k: RINGKASAN[k]["conf"] for k in ["K1", "K2", "K3"]},
            {k: RINGKASAN[k]["akurasi"] for k in ["K1", "K2", "K3"]},
        )
    )
    st.caption("Baris = label acuan (ground truth), kolom = hasil prediksi. Angka diagonal adalah prediksi benar.")

    st.markdown("#### Metrik per kelas")
    rows_kelas = []
    for k in ["K1", "K2", "K3"]:
        for kel in core.KELAS:
            m = RINGKASAN[k]["per_kelas"][kel]
            rows_kelas.append(
                {
                    "Konfigurasi": k,
                    "Kelas": LABEL_ID[kel],
                    "Presisi": round(m["presisi"], 2),
                    "Recall": round(m["recall"], 2),
                    "F1-score": round(m["f1"], 2),
                }
            )
    show_df(pd.DataFrame(rows_kelas), hide_index=True, height=330)

    st.markdown("#### Rincian 30 pengujian per citra")
    pilih_kn = st.radio("Tampilkan rincian konfigurasi:", ["K1", "K2", "K3"], horizontal=True, key="rincian_cfg")
    baris_kn = HASIL[pilih_kn]
    df_rinci = pd.DataFrame(
        [
            {
                "Citra": h["nama"],
                "Kondisi": KONDISI_ID.get(h["kondisi"], h["kondisi"]),
                "Acuan": LABEL_ID[h["acuan"]],
                "Prediksi": LABEL_ID[h["pred"]],
                "Status": "Benar" if h["pred"] == h["acuan"] else "Salah",
                "Waktu (ms)": round(h["waktu"] * 1000, 1),
                "Luas komponen": round(h["luas_komponen"], 4),
                "Dominansi lubang": round(h["dominansi_lubang"], 3),
                "Luas mask": f"{h['luas_kerusakan'] * 100:.2f}%",
                "Kepadatan tepi": round(h["kepadatan_tepi"], 4),
            }
            for h in baris_kn
        ]
    )
    show_df(df_rinci, hide_index=True, height=400)

    semua_baris = []
    for k in ["K1", "K2", "K3"]:
        for h in HASIL[k]:
            row = {
                "citra": h["nama"], "kondisi": h["kondisi"], "konfigurasi": k,
                "acuan": h["acuan"], "prediksi": h["pred"],
                "benar": int(h["pred"] == h["acuan"]), "waktu_ms": round(h["waktu"] * 1000, 2),
            }
            for fk in ["luas_kerusakan", "luas_komponen", "dominansi_lubang", "lubang_maks",
                       "rasio_lubang", "rasio_retak", "n_komponen", "kepadatan_tepi",
                       "kontras", "homogenitas", "energi", "korelasi"]:
                row[fk] = round(h[fk], 6) if isinstance(h[fk], float) else h[fk]
            semua_baris.append(row)
    st.download_button(
        "⬇️ Unduh 30 baris hasil eksperimen (CSV)",
        data=pd.DataFrame(semua_baris).to_csv(index=False).encode("utf-8"),
        file_name="eksperimen_v3.csv",
        mime="text/csv",
    )

    st.markdown("#### Perbandingan mask K1, K2, K3 pada satu citra")
    nama_dev = st.selectbox(
        "Pilih citra pengembangan",
        [r["nama_file"] for r in DEV],
        format_func=lambda n: f"{n} · acuan {LABEL_ID[next(r['label'] for r in DEV if r['nama_file'] == n)]}",
    )
    show_image(komparasi_mask_png(nama_dev))
    st.caption("Warna judul hijau berarti prediksi benar dan merah berarti salah.")

# ===========================================================================
# TAB 3 - PENGUJIAN AKHIR (DATA UJI)
# ===========================================================================
with tab_uji:
    st.markdown("### Pengujian akhir pada 5 citra uji")
    st.caption(
        f"Konfigurasi terpilih **{TERPILIH}** dengan ambang dari data pengembangan dijalankan pada data uji "
        "tanpa kalibrasi ulang."
    )
    S = RINGKASAN_UJI
    target_ok = S["akurasi"] >= 0.80 and S["waktu_rata"] <= 1.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi data uji", f"{S['benar']}/{S['n']} = {S['akurasi']:.0%}")
    m2.metric("Waktu rata-rata", f"{S['waktu_rata'] * 1000:.1f} ms")
    m3.metric("Waktu maksimum", f"{S['waktu_maks'] * 1000:.1f} ms")
    m4.metric("Target (≥ 80%, ≤ 1 dtk)", "Tercapai" if target_ok else "Belum")

    st.markdown(
        f'<div class="note warn"><b>Ambang final (dari data pengembangan, tidak diubah):</b> '
        f'T_RUSAK = {fmt(AMBANG[TERPILIH]["T_RUSAK"], 5)} · T_LUBANG = {fmt(AMBANG[TERPILIH]["T_LUBANG"], 5)} · '
        f'konfigurasi {TERPILIH}. Data uji tidak dipakai untuk menentukan ambang.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(buat_kondisi_chips(HASIL_UJI), unsafe_allow_html=True)

    df_uji = pd.DataFrame(
        [
            {
                "Citra": h["nama"],
                "Kondisi": KONDISI_ID.get(h["kondisi"], h["kondisi"]),
                "Acuan": LABEL_ID[h["acuan"]],
                "Prediksi": LABEL_ID[h["pred"]],
                "Status": "Benar" if h["pred"] == h["acuan"] else "Salah",
                "Waktu (ms)": round(h["waktu"] * 1000, 1),
                "Luas komponen": round(h["luas_komponen"], 4),
                "Dominansi lubang": round(h["dominansi_lubang"], 3),
            }
            for h in HASIL_UJI
        ]
    )
    st.markdown("#### Hasil per citra uji")
    show_df(df_uji, hide_index=True)

    kiri, kanan = st.columns([1.0, 1.05])
    with kiri:
        st.markdown("##### Metrik per kelas")
        rows_uk = []
        for kel in core.KELAS:
            m = S["per_kelas"][kel]
            rows_uk.append(
                {
                    "Kelas": LABEL_ID[kel],
                    "Presisi": round(m["presisi"], 2),
                    "Recall": round(m["recall"], 2),
                    "F1-score": round(m["f1"], 2),
                }
            )
        show_df(pd.DataFrame(rows_uk), hide_index=True)
        st.caption("Metrik dihitung dari 5 citra uji dengan label acuan dari labels.csv.")
    with kanan:
        st.markdown("##### Confusion matrix data uji")
        show_image(fig_confusion({TERPILIH: S["conf"]}, {TERPILIH: S["akurasi"]}))

    st.markdown("#### Galeri citra uji, mask, dan hasil")
    for h in HASIL_UJI:
        bgr_uji = core.load_image(h["nama"], "uji")
        benar = h["pred"] == h["acuan"]
        with st.container(border=True):
            ck, ci, cm = st.columns([1.05, 1.0, 1.0], vertical_alignment="center")
            with ck:
                pill = (
                    '<span class="pill ok">✓ BENAR</span>' if benar else '<span class="pill bad">✕ SALAH</span>'
                )
                st.markdown(
                    f'<div class="uji-title">{h["nama"]}</div>'
                    f'<div class="uji-sub">kondisi {KONDISI_ID.get(h["kondisi"], h["kondisi"])} · acuan '
                    f'<b>{LABEL_ID[h["acuan"]]}</b> · prediksi <b>{LABEL_ID[h["pred"]]}</b></div>'
                    f'{pill}'
                    f'<div class="uji-sub" style="margin-top:8px;">waktu <b>{h["waktu"] * 1000:.1f} ms</b> · '
                    f'luas komponen <b>{fmt(h["luas_komponen"], 4)}</b> · dominansi lubang '
                    f'<b>{fmt(h["dominansi_lubang"], 3)}</b></div>',
                    unsafe_allow_html=True,
                )
                if not benar:
                    if h["luas_komponen"] < AMBANG[TERPILIH]["T_RUSAK"] and h["dominansi_lubang"] >= AMBANG[TERPILIH]["T_LUBANG"]:
                        st.caption(
                            "Analisis: komponen bulat terdeteksi (dominansi lubang ≥ T_LUBANG), tetapi luas "
                            "komponen masih di bawah T_RUSAK sehingga aturan pertama memutuskan normal."
                        )
                    else:
                        st.caption(
                            "Analisis: kombinasi luas komponen dan dominansi lubang berada di sisi aturan keputusan "
                            "yang salah untuk citra ini."
                        )
            with ci:
                show_image(cv2.cvtColor(bgr_uji, cv2.COLOR_BGR2RGB), "Citra uji")
            with cm:
                show_image(h["mask"], "Mask kerusakan K3")

    df_uji_unduh = pd.DataFrame(
        [
            {
                "citra": h["nama"], "kondisi": h["kondisi"], "konfigurasi": TERPILIH,
                "acuan": h["acuan"], "prediksi": h["pred"], "benar": int(h["pred"] == h["acuan"]),
                "waktu_ms": round(h["waktu"] * 1000, 2),
                "luas_komponen": round(h["luas_komponen"], 6),
                "dominansi_lubang": round(h["dominansi_lubang"], 6),
                "luas_kerusakan": round(h["luas_kerusakan"], 6),
                "kepadatan_tepi": round(h["kepadatan_tepi"], 6),
                "kontras": round(h["kontras"], 6), "homogenitas": round(h["homogenitas"], 6),
                "energi": round(h["energi"], 6), "korelasi": round(h["korelasi"], 6),
            }
            for h in HASIL_UJI
        ]
    )
    st.download_button(
        "⬇️ Unduh hasil pengujian akhir (CSV)",
        data=df_uji_unduh.to_csv(index=False).encode("utf-8"),
        file_name="hasil_uji_akhir.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 4 - TENTANG PIPELINE
# ===========================================================================
with tab_tentang:
    st.markdown("### Alur pipeline")
    st.caption("Satu citra diproses melewati lima tahap utama, lalu diputuskan dengan aturan berurutan.")
    langkah_kartu = [
        ("01", "Preprocessing", "Resize lebar 800 px (K3), grayscale, CLAHE clip 2,0 tile 8×8, Gaussian blur 5×5."),
        ("02", "Segmentasi", "Kontras lokal: piksel lebih gelap dari Gaussian blur jendela 151 (K3) lebih dari delta 45 → mask 255."),
        ("03", "Deteksi tepi", "Canny ambang (50, 150) pada grayscale; kepadatan tepi dicatat sebagai fitur pendukung."),
        ("04", "Tekstur & bentuk", "GLCM 8 level jarak 1 empat sudut (kontras, homogenitas, energi, korelasi) + komponen terhubung konektivitas 8."),
        ("05", "Aturan keputusan", "luas komponen < T_RUSAK → Normal; dominansi lubang ≥ T_LUBANG → Berlubang; selain itu Retak."),
    ]
    kartu_cols = st.columns(5)
    for col, (no, nama, desc) in zip(kartu_cols, langkah_kartu):
        with col:
            st.markdown(
                f'<div class="step"><div class="num">{no}</div><div class="name">{nama}</div>'
                f'<div class="desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("#### Konfigurasi yang diuji")
    df_cfg = pd.DataFrame(
        [
            {"Komponen": "Preprocessing", "K1": "Grayscale + Gaussian 5×5", "K2": "Grayscale + CLAHE + Gaussian 5×5", "K3": "Sama dengan K2 + resize lebar 800 px"},
            {"Komponen": "Segmentasi", "K1": "Otsu global (inverse)", "K2": "Kontras lokal, jendela 51, delta 45", "K3": "Kontras lokal, jendela 151, delta 45"},
            {"Komponen": "Deteksi tepi", "K1": "Canny (50, 150)", "K2": "Canny (50, 150)", "K3": "Canny (50, 150)"},
            {"Komponen": "Tekstur", "K1": "GLCM 8 level, jarak 1, 4 sudut (pendukung)", "K2": "Sama", "K3": "Sama"},
            {"Komponen": "Bentuk", "K1": "Luas komponen, rasio sisi, fill ratio", "K2": "Sama", "K3": "Sama"},
            {"Komponen": "Keputusan", "K1": "Aturan berurutan, ambang dikalibrasi", "K2": "Sama", "K3": "Sama"},
            {"Komponen": "Status", "K1": "Baseline", "K2": "Akurasi 80%", "K3": "Terpilih — akurasi 90%"},
        ]
    )
    show_df(df_cfg, hide_index=True)
    st.caption("Morfologi dan fitur warna tidak digunakan. Tanda '-' pada tabel konfigurasi notebook berarti tahap dilewati.")

    kiri, kanan = st.columns([1.15, 1.0])
    with kiri:
        st.markdown("#### Aturan keputusan")
        st.code(
            "if luas_komponen < T_RUSAK:\n"
            "    return \"normal\"\n"
            "if dominansi_lubang >= T_LUBANG:\n"
            "    return \"berlubang\"\n"
            "return \"retak\"",
            language="python",
        )
        st.markdown(
            "**Dominansi lubang** = luas komponen bulat terbesar ÷ luas seluruh komponen yang lolos filter. "
            "Komponen dianggap bulat bila rasio sisi terpanjang/terpendek < 3,0 dan fill ratio ≥ 0,25. "
            "Ambang T_RUSAK dan T_LUBANG dipilih dari nilai yang memaksimalkan akurasi pemisahan pada data pengembangan."
        )
        st.markdown("#### Dataset")
        st.markdown(
            f"""
- **Pengembangan:** {len(DEV)} citra (4 normal, 3 retak, 3 berlubang) — dipakai untuk kalibrasi ambang dan eksperimen K1–K3.
- **Uji:** {len(UJI)} citra (1 normal, 2 retak, 2 berlubang) — hanya dipakai sekali pada pengujian akhir.
- **Kondisi cahaya:** alami, lampu, redup; dibaca dari nama berkas `cahaya_<kondisi>_<kelas>_<no>.jpg`.
- Label acuan berasal dari `dataset/labels.csv`.
"""
        )
    with kanan:
        st.markdown("#### Catatan dan batasan")
        st.markdown(
            f"""
<div class="note">
<ul style="margin:0;padding-left:18px;">
  <li>Metode sepenuhnya <b>rule-based</b> (segmentasi, Canny, GLCM, fitur bentuk) tanpa deep learning.</li>
  <li>Ambang dikalibrasi hanya dari <b>10 citra pengembangan</b>; data uji tidak boleh dipakai menyetel ambang.</li>
  <li>Hasil data pengembangan: K1 {RINGKASAN['K1']['akurasi']:.0%}, K2 {RINGKASAN['K2']['akurasi']:.0%}, K3 {RINGKASAN['K3']['akurasi']:.0%}.
      Hasil data uji K3: {RINGKASAN_UJI['benar']}/{RINGKASAN_UJI['n']} = {RINGKASAN_UJI['akurasi']:.0%}.</li>
  <li>Kesalahan yang tercatat pada data uji: <b>cahaya_alami_berlubang_02.jpg</b> (berlubang → normal) karena
      luas komponen 0,0068 &lt; T_RUSAK 0,00815 meskipun komponen bulat terdeteksi.</li>
  <li>Waktu komputasi dapat berbeda antar perangkat dan eksekusi.</li>
  <li>Model dirancang untuk citra close-up permukaan kayu dengan pencahayaan wajar; hasil pada kondisi ekstrem,
      objek lain, atau kayu dengan tekstur sangat berbeda dapat menurun.</li>
</ul>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
<div class="note warn">
<b>Sumber:</b> <code>Final_Project_PCD_Deteksi_Kerusakan_Kayu_V3_(1).ipynb</code> — Final Project Pengolahan Citra Digital.<br>
<b>Penyusun:</b> Muhammad Wildan Ashidiqi · NIM 24.0504.0010 · Kelas 5A · Teknik Informatika, Universitas Muhammadiyah Magelang.
</div>
""",
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 1 - DETEKSI CITRA (ditulis terakhir agar kondisi tanpa berkas tidak
# menghentikan render tab lain)
# ===========================================================================
with tab_deteksi:
    st.markdown("### Deteksi satu citra")
    st.caption(
        "Unggah citra permukaan kayu (JPG/PNG) atau coba salah satu citra uji. "
        "Sistem menjalankan pipeline konfigurasi terpilih di sidebar, menampilkan mask, tepi Canny, "
        "fitur, dan hasil klasifikasi."
    )
    c_sumber, c_input = st.columns([1.0, 1.6], vertical_alignment="bottom")
    with c_sumber:
        sumber = st.radio("Sumber citra", ["Contoh citra uji", "Unggah berkas"], horizontal=True)
    bytes_data, acuan, nama_tampil, kondisi_tampil = None, None, None, None
    with c_input:
        if sumber == "Contoh citra uji":
            opsi_uji = [r["nama_file"] for r in UJI]
            label_uji = {r["nama_file"]: r["label"] for r in UJI}
            contoh = st.selectbox(
                "Pilih contoh citra uji",
                opsi_uji,
                index=1,
                format_func=lambda n: f"{n} · acuan {LABEL_ID[label_uji[n]]} ({KONDISI_ID.get(core.kondisi_citra(n), core.kondisi_citra(n))})",
            )
            bytes_data = open(os.path.join(core.DATASET_DIR, "uji", contoh), "rb").read()
            acuan = label_uji[contoh]
            nama_tampil = contoh
            kondisi_tampil = core.kondisi_citra(contoh)
        else:
            up = st.file_uploader("Unggah citra kayu (JPG/JPEG/PNG)", type=["jpg", "jpeg", "png"])
            pilih_acuan = st.selectbox(
                "Acuan ground truth (opsional)", ["(tidak diketahui)", "normal", "retak", "berlubang"]
            )
            if up is not None:
                bytes_data = up.getvalue()
                nama_tampil = up.name
                acuan = None if pilih_acuan.startswith("(") else pilih_acuan
            else:
                st.info("Belum ada berkas diunggah. Pilih **Contoh citra uji** atau unggah citra sendiri.")

    if bytes_data is not None:
        bgr = cv2.imdecode(np.frombuffer(bytes_data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Gagal membaca citra. Pastikan berkas berformat JPG/JPEG/PNG dan tidak rusak.")
        else:
            out = core.pipeline(bgr, cfg, amb)
            f = out["fitur"]
            pred = out["label"]
            waktu_ms = out["waktu"] * 1000
            h0, w0 = bgr.shape[:2]
            komp = out["antara"]["komponen"]
            n_lubang = sum(1 for k in komp if k[4] == "lubang")
            n_retak = sum(1 for k in komp if k[4] == "retak")

            # --- banner hasil ---
            if acuan:
                cocok = pred == acuan
                status_html = (
                    f'<span class="pill {"ok" if cocok else "bad"}">'
                    f'{"✓ BENAR" if cocok else "✕ SALAH"} · acuan {LABEL_ID[acuan]}</span>'
                )
            else:
                status_html = '<span class="pill neutral">Acuan tidak diketahui</span>'

            st.markdown(
                f"""
<div class="verdict {pred}">
  <div>
    <div class="label">Hasil klasifikasi</div>
    <div class="value">{LABEL_ID[pred]}</div>
    <div class="meta">Konfigurasi {kn} · waktu {waktu_ms:.1f} ms · citra {w0}×{h0} px
    {('· ' + nama_tampil) if nama_tampil else ''}</div>
  </div>
  <div>{status_html}</div>
</div>
""",
                unsafe_allow_html=True,
            )

            # --- kartu statistik ---
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                sub = f"{'≥' if f['luas_komponen'] >= amb['T_RUSAK'] else '<'} T_RUSAK ({fmt(amb['T_RUSAK'], 5)})"
                st.markdown(stat_card("Luas komponen", fmt(f["luas_komponen"], 4), sub), unsafe_allow_html=True)
            with c2:
                sub = f"{'≥' if f['dominansi_lubang'] >= amb['T_LUBANG'] else '<'} T_LUBANG ({fmt(amb['T_LUBANG'], 5)})"
                st.markdown(stat_card("Dominansi lubang", fmt(f["dominansi_lubang"], 3), sub), unsafe_allow_html=True)
            with c3:
                st.markdown(
                    stat_card("Luas mask", f"{f['luas_kerusakan'] * 100:.2f}%", f"kepadatan tepi {fmt(f['kepadatan_tepi'], 4)}"),
                    unsafe_allow_html=True,
                )
            with c4:
                st.markdown(
                    stat_card("Komponen lolos filter", str(f["n_komponen"]), f"{n_lubang} lubang · {n_retak} retak (kotak)"),
                    unsafe_allow_html=True,
                )

            # --- panel gambar ---
            st.markdown("#### Visualisasi tiap tahap")
            g1, g2, g3, g4 = st.columns(4)
            with g1:
                show_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "Citra masukan")
            with g2:
                show_image(out["antara"]["mask"], "Mask kerusakan (putih = terdeteksi)")
            with g3:
                show_image(out["antara"]["tepi"], "Tepi Canny")
            with g4:
                show_image(gambar_komponen(bgr, cfg, komp), "Komponen: merah = lubang, jingga = retak")

            # --- aturan keputusan & fitur ---
            st.markdown("#### Aturan keputusan dan fitur")
            kiri, kanan = st.columns([1.0, 1.25])
            with kiri:
                langkah = core.jejak_keputusan(f, amb)
                rows_html = []
                for i, l in enumerate(langkah, 1):
                    if "Tidak" in l["hasil"]:
                        icon, cls = "→", "next"
                    elif "Ya" in l["hasil"]:
                        icon, cls = "✓", "ok"
                    else:
                        icon, cls = "→", "next"
                    rows_html.append(
                        f'<div class="row"><span class="ico {cls}">{icon}</span>'
                        f'<span><b>{i}. {l["aturan"]}</b><br>'
                        f'<span style="color:#5B6573;">{l["nilai"]} → {l["hasil"]}</span></span></div>'
                    )
                st.markdown('<div class="trace">' + "".join(rows_html) + "</div>", unsafe_allow_html=True)
                st.markdown(
                    '<div class="note">Aturan berurutan: <b>normal</b> bila luas komponen &lt; T_RUSAK; '
                    'bila tidak, <b>berlubang</b> bila dominansi lubang ≥ T_LUBANG; selain itu <b>retak</b>. '
                    'Fitur GLCM dan kepadatan tepi hanya dilaporkan sebagai fitur pendukung.</div>',
                    unsafe_allow_html=True,
                )
            with kanan:
                fitur_rows = [
                    ("luas_kerusakan", fmt(f["luas_kerusakan"], 4), "rasio piksel mask terhadap citra"),
                    ("luas_komponen", fmt(f["luas_komponen"], 4), "komponen lolos filter — dipakai keputusan"),
                    ("dominansi_lubang", fmt(f["dominansi_lubang"], 4), "lubang terbesar / luas komponen — dipakai keputusan"),
                    ("lubang_maks", fmt(f["lubang_maks"], 4), "luas komponen bulat terbesar"),
                    ("rasio_lubang", fmt(f["rasio_lubang"], 4), "total luas komponen bulat"),
                    ("rasio_retak", fmt(f["rasio_retak"], 4), "total luas komponen memanjang"),
                    ("n_komponen", str(f["n_komponen"]), "jumlah komponen lolos filter"),
                    ("kepadatan_tepi", fmt(f["kepadatan_tepi"], 4), "pendukung — rasio piksel tepi Canny"),
                    ("kontras", fmt(f["kontras"], 4), "GLCM — pendukung"),
                    ("homogenitas", fmt(f["homogenitas"], 4), "GLCM — pendukung"),
                    ("energi", fmt(f["energi"], 4), "GLCM — pendukung"),
                    ("korelasi", fmt(f["korelasi"], 4), "GLCM — pendukung"),
                ]
                df_fitur = pd.DataFrame(fitur_rows, columns=["Fitur", "Nilai", "Keterangan"])
                show_df(df_fitur, hide_index=True, height=446)

            # --- unduh ---
            baris_unduh = {
                "citra": nama_tampil or "unggahan",
                "konfigurasi": kn,
                "prediksi": pred,
                "acuan": acuan or "",
                "waktu_ms": round(waktu_ms, 2),
                **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in f.items()},
            }
            csv_bytes = pd.DataFrame([baris_unduh]).to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh hasil deteksi (CSV)",
                data=csv_bytes,
                file_name="hasil_deteksi.csv",
                mime="text/csv",
            )
