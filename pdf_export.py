"""Pembuatan laporan PDF SASKU.

Modul ini tidak bergantung pada Streamlit sehingga dapat diuji terpisah.
Mendukung:
  * laporan lengkap 1 dataset   -> buat_laporan_satu()
  * laporan lengkap 2 dataset   -> buat_laporan_dua()
  * tabel tunggal (generik)     -> buat_pdf_tabel()

Catatan teknis:
  * Font DejaVu Sans (Unicode) dipakai agar tanda baca tipografis dan huruf
    non-ASCII tampil benar. Karakter yang tidak didukung font (mis. emoji)
    dibuang, bukan dirender sebagai kotak hitam.
  * Seluruh teks dari dataset di-escape sehingga ulasan yang mengandung
    '<', '>' atau '&' tidak membuat pembuatan PDF gagal.
  * Tabel besar dipotong pada batas baris yang dapat diatur agar PDF tetap
    cepat dibuat dan ukurannya wajar.
"""
from __future__ import annotations

import io
import re
import textwrap
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import pandas as pd
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
    Table, TableStyle,
)

# -----------------------------------------------------
# Konstanta
# -----------------------------------------------------
NAVY = "#243B7A"
TEKS = "#202A44"
ABU = "#667085"
GARIS = "#D9E0EA"
LATAR = "#F5F7FA"
URUTAN_SENTIMEN = ["negatif", "netral", "positif"]
WARNA_SENTIMEN = {"negatif": "#D1603D", "netral": "#8A929E", "positif": NAVY}
MAKS_BARIS_DEFAULT = 1000
MAKS_BARIS_BATAS = 5000

HALAMAN = landscape(A4)
MARGIN = 14 * mm
LEBAR_ISI = HALAMAN[0] - 2 * MARGIN

# -----------------------------------------------------
# Font
# -----------------------------------------------------
_FONT = {}


def _siapkan_font():
    """Daftarkan DejaVu Sans; fallback ke Helvetica bila tidak ditemukan."""
    if _FONT:
        return _FONT
    kandidat = [
        Path(__file__).resolve().parent / "fonts",
        Path(matplotlib.get_data_path()) / "fonts" / "ttf",
        Path("/usr/share/fonts/truetype/dejavu"),
    ]
    for folder in kandidat:
        reguler, tebal = folder / "DejaVuSans.ttf", folder / "DejaVuSans-Bold.ttf"
        if reguler.exists() and tebal.exists():
            try:
                pdfmetrics.registerFont(TTFont("SaskuSans", str(reguler)))
                pdfmetrics.registerFont(TTFont("SaskuSans-Bold", str(tebal)))
                pdfmetrics.registerFontFamily(
                    "SaskuSans", normal="SaskuSans", bold="SaskuSans-Bold",
                    italic="SaskuSans", boldItalic="SaskuSans-Bold",
                )
                glyph = set(pdfmetrics.getFont("SaskuSans").face.charToGlyph.keys())
                _FONT.update(normal="SaskuSans", bold="SaskuSans-Bold", glyph=glyph)
                return _FONT
            except Exception:  # noqa: BLE001 - lanjut ke kandidat berikutnya
                continue
    _FONT.update(normal="Helvetica", bold="Helvetica-Bold", glyph=None)
    return _FONT


# -----------------------------------------------------
# Pembersihan teks
# -----------------------------------------------------
_KONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SPASI = re.compile(r"\s+")


def bersihkan(nilai, maks_char=None):
    """Ubah nilai apa pun menjadi teks aman untuk dirender (belum di-escape)."""
    font = _siapkan_font()
    if nilai is None:
        return "-"
    try:
        if pd.isna(nilai):
            return "-"
    except (TypeError, ValueError):
        pass
    if isinstance(nilai, float) and nilai.is_integer():
        teks = str(int(nilai))
    else:
        teks = str(nilai)
    teks = _KONTROL.sub(" ", teks)
    glyph = font["glyph"]
    if glyph is not None:
        teks = "".join(ch for ch in teks if ord(ch) in glyph)
    else:
        teks = teks.encode("cp1252", "ignore").decode("cp1252")
    teks = _SPASI.sub(" ", teks).strip()
    if maks_char and len(teks) > maks_char:
        teks = teks[: maks_char - 1].rstrip() + "…" if (glyph is None or 0x2026 in glyph) \
            else teks[: maks_char - 3].rstrip() + "..."
    return teks if teks else "-"


def angka(n):
    """Format ribuan gaya Indonesia: 12345 -> 12.345."""
    try:
        return f"{int(n):,}".replace(",", ".")
    except (TypeError, ValueError):
        return str(n)


def persen(x, desimal=2):
    try:
        return f"{float(x):.{desimal}f}".replace(".", ",") + "%"
    except (TypeError, ValueError):
        return "-"


def slug(teks, default="dataset"):
    teks = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", str(teks or ""))
    teks = re.sub(r"[^A-Za-z0-9]+", "_", teks).strip("_").lower()
    return teks[:40] or default


def tanda_analisis(analisis):
    """Tanda ringkas isi hasil analisis; dipakai untuk membatalkan cache PDF."""
    if analisis is None:
        return None
    dist = analisis.get("distribusi")
    return (
        analisis.get("total_baris"), analisis.get("total_valid"),
        analisis.get("jumlah_dilewati"), analisis.get("kolom_review"),
        bool(analisis.get("analisis_keluhan_selesai", False)),
        len(analisis.get("keluhan", [])), len(analisis.get("frekuensi", [])),
        tuple(dist["Jumlah Ulasan"].tolist()) if dist is not None and len(dist) else (),
    )


# -----------------------------------------------------
# Gaya dan elemen dasar
# -----------------------------------------------------
def _gaya():
    f = _siapkan_font()
    dasar = getSampleStyleSheet()["Normal"]

    def buat(nama, **kw):
        return ParagraphStyle(nama, parent=dasar, fontName=kw.pop("fontName", f["normal"]), **kw)

    return {
        "judul": buat("S_judul", fontName=f["bold"], fontSize=18, leading=22,
                      textColor=colors.HexColor(NAVY), spaceAfter=2 * mm),
        "bagian": buat("S_bagian", fontName=f["bold"], fontSize=12, leading=15,
                       textColor=colors.HexColor(NAVY), spaceBefore=5 * mm, spaceAfter=2 * mm, keepWithNext=1),
        "sub": buat("S_sub", fontName=f["bold"], fontSize=9.5, leading=12,
                    textColor=colors.HexColor(TEKS), spaceBefore=2 * mm, spaceAfter=1.5 * mm, keepWithNext=1),
        "meta": buat("S_meta", fontSize=8, leading=11, textColor=colors.HexColor(ABU), spaceAfter=1 * mm),
        "isi": buat("S_isi", fontSize=9, leading=13, textColor=colors.HexColor(TEKS),
                    alignment=TA_LEFT, spaceAfter=1.8 * mm),
        "catatan": buat("S_catatan", fontSize=7.5, leading=10.5, textColor=colors.HexColor(ABU),
                        spaceBefore=1 * mm, spaceAfter=1 * mm),
        "sel": buat("S_sel", fontSize=7, leading=9.2, textColor=colors.HexColor(TEKS), wordWrap="CJK"),
        "sel_head": buat("S_head", fontName=f["bold"], fontSize=7, leading=9.2,
                         textColor=colors.white),
        "kpi_nilai": buat("S_kpin", fontName=f["bold"], fontSize=15, leading=18,
                          textColor=colors.HexColor(NAVY)),
        "kpi_label": buat("S_kpil", fontSize=7.5, leading=10, textColor=colors.HexColor(ABU)),
    }


def _p(teks, gaya):
    return Paragraph(escape(str(teks)), gaya)


def _alokasi_lebar(bobot, minimum, total):
    """Bagi lebar proporsional terhadap bobot, dengan batas minimum per kolom."""
    n = len(bobot)
    if sum(minimum) >= total:
        return [total / n] * n
    tetap = {}
    for _ in range(n):
        sisa = total - sum(tetap.values())
        bebas = [i for i in range(n) if i not in tetap]
        jumlah = sum(bobot[i] for i in bebas)
        berubah = False
        for i in bebas:
            if sisa * bobot[i] / jumlah < minimum[i]:
                tetap[i] = minimum[i]
                berubah = True
        if not berubah:
            break
    sisa = total - sum(tetap.values())
    bebas = [i for i in range(n) if i not in tetap]
    jumlah = sum(bobot[i] for i in bebas) or 1
    return [tetap[i] if i in tetap else sisa * bobot[i] / jumlah for i in range(n)]


def _tabel_df(df, g, lebar=LEBAR_ISI, maks_baris=None, ukuran=None, maks_char=350):
    """Ubah DataFrame menjadi daftar flowable (tabel + catatan pemotongan)."""
    if df is None or len(df.columns) == 0 or len(df) == 0:
        return [_p("Tidak terdapat data untuk ditampilkan.", g["isi"])]
    total = len(df)
    potong = df.head(maks_baris) if maks_baris and total > maks_baris else df
    kolom = [bersihkan(c, 60) for c in potong.columns]
    n = len(kolom)
    ukuran = ukuran or (7 if n <= 7 else 6.3 if n <= 10 else 5.6)
    sel = ParagraphStyle("S_sel_dyn", parent=g["sel"], fontSize=ukuran, leading=ukuran * 1.32)
    head = ParagraphStyle("S_head_dyn", parent=g["sel_head"], fontSize=ukuran, leading=ukuran * 1.32)

    data = [[bersihkan(v, maks_char) for v in baris]
            for baris in potong.itertuples(index=False, name=None)]
    bobot, minimum = [], []
    for j, nama in enumerate(kolom):
        panjang = [len(r[j]) for r in data[:300]]
        rata = sum(panjang) / len(panjang) if panjang else 0
        bobot.append(min(max(rata, min(len(nama), 14), 7), 60))
        kata = max((len(w) for w in nama.split()), default=1)
        # lebar minimum (pt) agar kata terpanjang pada header tidak terpotong
        minimum.append(kata * ukuran * 0.68 + 9)
    lebar_kolom = _alokasi_lebar(bobot, minimum, lebar)

    isi = [[_p(k, head) for k in kolom]]
    isi += [[_p(sel_teks, sel) for sel_teks in baris] for baris in data]
    tabel = Table(isi, colWidths=lebar_kolom, repeatRows=1, hAlign="LEFT")
    tabel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(GARIS)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LATAR)]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    hasil = [tabel]
    if len(potong) < total:
        hasil.append(_p(
            f"Menampilkan {angka(len(potong))} dari {angka(total)} baris. "
            "Naikkan batas baris pada opsi ekspor untuk menampilkan lebih banyak.", g["catatan"]))
    return hasil


def _kpi(pasangan, g, lebar=LEBAR_ISI, per_baris=6):
    """Deretan kartu angka ringkas. pasangan = [(label, nilai), ...]."""
    hasil = []
    for i in range(0, len(pasangan), per_baris):
        potongan = pasangan[i:i + per_baris]
        n = len(potongan)
        t = Table(
            [[_p(v, g["kpi_nilai"]) for _, v in potongan],
             [_p(l, g["kpi_label"]) for l, _ in potongan]],
            colWidths=[lebar / per_baris] * n, hAlign="LEFT",
        )
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LATAR)),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(GARIS)),
            ("LINEAFTER", (0, 0), (-2, -1), 0.5, colors.HexColor(GARIS)),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 7),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
            ("TOPPADDING", (0, 1), (-1, 1), 0),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
        ]))
        hasil += [t, Spacer(1, 2 * mm)]
    return hasil


def _gambar(fig, lebar):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    w, h = ImageReader(buf).getSize()
    buf.seek(0)
    return Image(buf, width=lebar, height=lebar * h / w)


def _dua_kolom(kiri, kanan, lebar_kiri, lebar_kanan):
    t = Table([[kiri, kanan]], colWidths=[lebar_kiri, lebar_kanan], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 6),
        ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def _paragraf(daftar, g):
    return [_p(x, g["isi"]) for x in (daftar or [])]


# -----------------------------------------------------
# Grafik
# -----------------------------------------------------
def _hias(ax):
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors=TEKS)
    ax.grid(axis="y", color=GARIS, linestyle="--", linewidth=.7, alpha=.8)
    ax.set_axisbelow(True)


def _grafik_distribusi(distribusi):
    d = distribusi.set_index("Sentimen").reindex(URUTAN_SENTIMEN).fillna(0)
    fig = Figure(figsize=(5.4, 2.6))
    ax = fig.subplots()
    nilai = d["Persentase (%)"].astype(float).tolist()
    batang = ax.bar([s.title() for s in URUTAN_SENTIMEN], nilai, width=.58,
                    color=[WARNA_SENTIMEN[s] for s in URUTAN_SENTIMEN])
    for b, n, p in zip(batang, d["Jumlah Ulasan"], nilai):
        ax.annotate(f"{p:.1f}%\n({angka(n)})", (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, color=TEKS)
    ax.set_ylim(0, max(nilai + [1]) * 1.3)
    ax.set_yticks([])
    ax.grid(False)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=9, colors=TEKS)
    ax.set_title("Persentase sentimen hasil prediksi", fontsize=10, color=TEKS, pad=8)
    fig.tight_layout()
    return fig


def _grafik_perbandingan(nama_a, nama_b, da, db):
    a = da.set_index("Sentimen").reindex(URUTAN_SENTIMEN).fillna(0)["Persentase (%)"].astype(float)
    b = db.set_index("Sentimen").reindex(URUTAN_SENTIMEN).fillna(0)["Persentase (%)"].astype(float)
    fig = Figure(figsize=(6.4, 3.2))
    ax = fig.subplots()
    x = range(len(URUTAN_SENTIMEN))
    lebar = .36
    ba = ax.bar([i - lebar / 2 for i in x], a.tolist(), lebar, label=bersihkan(nama_a, 30), color="#4F78B8")
    bb = ax.bar([i + lebar / 2 for i in x], b.tolist(), lebar, label=bersihkan(nama_b, 30), color="#8A929E")
    for kumpulan in (ba, bb):
        for r in kumpulan:
            ax.annotate(f"{r.get_height():.1f}%", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEKS)
    ax.set_xticks(list(x), [s.title() for s in URUTAN_SENTIMEN])
    ax.set_ylim(0, max(a.max(), b.max(), 1) * 1.25)
    ax.set_yticks([])
    ax.grid(False)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=9, colors=TEKS)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Perbandingan persentase sentimen", fontsize=10, color=TEKS, pad=8)
    fig.tight_layout()
    return fig


def _grafik_frekuensi(frekuensi, judul="Frekuensi kategori keluhan"):
    d = frekuensi.sort_values("Jumlah Ulasan", ascending=False).head(10)
    d = d.iloc[::-1]
    fig = Figure(figsize=(5.4, max(2.2, 0.38 * len(d) + 1.0)))
    ax = fig.subplots()
    label = ["\n".join(textwrap.wrap(bersihkan(k), 30)) or "-" for k in d["Kategori Keluhan"]]
    nilai = d["Jumlah Ulasan"].astype(int).tolist()
    ax.barh(label, nilai, color="#4F78B8", height=.6)
    for i, v in enumerate(nilai):
        ax.annotate(angka(v), (v, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEKS)
    ax.set_xlim(0, max(nilai + [1]) * 1.18)
    ax.set_xticks([])
    for sisi in ("top", "right", "bottom"):
        ax.spines[sisi].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8, colors=TEKS)
    ax.set_title(judul, fontsize=10, color=TEKS, pad=8)
    fig.tight_layout()
    return fig


# -----------------------------------------------------
# Grafik PNG mandiri (untuk paket ZIP)
# -----------------------------------------------------
def _png(fig, dpi=170):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def png_distribusi(distribusi):
    return _png(_grafik_distribusi(distribusi))


def png_perbandingan(nama_a, nama_b, da, db):
    return _png(_grafik_perbandingan(nama_a, nama_b, da, db))


def png_frekuensi(frekuensi, judul="Frekuensi kategori keluhan"):
    return _png(_grafik_frekuensi(frekuensi, judul))


def ringkasan_teks(analisis):
    """Ringkasan angka utama satu hasil analisis sebagai daftar baris teks."""
    return [f"{k}: {v}" for k, v in _ringkasan_kualitas(analisis).items()]


# -----------------------------------------------------
# Perakitan dokumen
# -----------------------------------------------------
def _bangun(judul, susun):
    """Susun dan render PDF. `susun(maks_char)` mengembalikan story.

    Bila sebuah sel terlalu tinggi untuk satu halaman, bangun ulang dengan
    pemotongan teks yang lebih ketat.
    """
    f = _siapkan_font()
    terakhir = None
    for maks_char in (350, 120):
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=HALAMAN, leftMargin=MARGIN, rightMargin=MARGIN,
            topMargin=15 * mm, bottomMargin=16 * mm, title=bersihkan(judul), author="SASKU",
        )

        def footer(canvas, document):
            canvas.saveState()
            canvas.setFont(f["normal"], 7.5)
            canvas.setFillColor(colors.HexColor(ABU))
            canvas.drawString(MARGIN, 8.5 * mm, "SASKU - Sistem Analisis Sentimen Ulasan Pelanggan")
            canvas.drawRightString(HALAMAN[0] - MARGIN, 8.5 * mm, f"Halaman {document.page}")
            canvas.restoreState()

        try:
            doc.build(susun(maks_char), onFirstPage=footer, onLaterPages=footer)
            return buf.getvalue()
        except Exception as exc:  # noqa: BLE001
            terakhir = exc
    raise RuntimeError(f"Pembuatan PDF gagal: {terakhir}")


def _kepala(g, judul, baris_meta):
    isi = [_p("SASKU | Laporan Hasil Analisis", g["meta"]), _p(judul, g["judul"])]
    for m in baris_meta:
        isi.append(_p(m, g["meta"]))
    isi.append(_p(f"Dibuat: {datetime.now().strftime('%d-%m-%Y %H:%M')}", g["meta"]))
    isi.append(Spacer(1, 2 * mm))
    return isi


CATATAN_METODE = [
    "Sentimen diprediksi oleh model TF-IDF + Logistic Regression (class_weight = balanced). "
    "Angka pada laporan ini adalah hasil prediksi model terhadap dataset yang diunggah, bukan label aktual, "
    "dan bukan metrik evaluasi model.",
    "Analisis keluhan menggunakan BERTopic, ekstraksi kata kunci c-TF-IDF, dan Keyword-Based Classification "
    "ke kategori keluhan FnB. Satu ulasan dapat masuk lebih dari satu kategori sehingga jumlah persentase "
    "kategori dapat melebihi 100%. Frekuensi kategori tidak sama dengan tingkat keparahan masalah.",
    "Hasil topik, kategori, dan rekomendasi perlu divalidasi secara manual menggunakan sampel ulasan "
    "sebelum dijadikan dasar keputusan.",
]


def _bagian_metode(g):
    return [_p("Catatan Metodologi dan Keterbatasan", g["bagian"])] + [
        _p(f"{i}. {t}", g["isi"]) for i, t in enumerate(CATATAN_METODE, 1)]


# -----------------------------------------------------
# Tabel turunan (dipakai laporan dan ekspor per tabel)
# -----------------------------------------------------
def tabel_prediksi(analisis, kolom_tambahan=()):
    hasil = analisis["hasil"]
    kr = analisis["kolom_review"]
    kolom = [kr] + [k for k in kolom_tambahan if k in hasil.columns and k != kr] + ["prediksi_sentimen"]
    if "alasan_dilewati" in hasil.columns and hasil["alasan_dilewati"].astype(str).str.strip().ne("").any():
        kolom.append("alasan_dilewati")
    out = hasil[kolom].copy()
    out.insert(0, "No. Baris", range(1, len(out) + 1))
    return out.rename(columns={"prediksi_sentimen": "Prediksi Sentimen", "alasan_dilewati": "Alasan Dilewati"})


def tabel_keluhan(analisis):
    keluhan = analisis["keluhan"]
    kr = analisis["kolom_review"]
    if keluhan is None or keluhan.empty:
        return pd.DataFrame()
    kolom = [kr] + [c for c in ("kategori_keluhan", "topic_id", "kata_kunci_topik") if c in keluhan.columns]
    out = keluhan[kolom].copy()
    try:
        nomor = analisis["hasil"].index.get_indexer(keluhan.index) + 1
        if (nomor > 0).all():
            out.insert(0, "No. Baris", nomor)
    except Exception:  # noqa: BLE001
        pass
    return out.rename(columns={"kategori_keluhan": "Kategori Keluhan", "topic_id": "Topic ID",
                               "kata_kunci_topik": "Kata Kunci c-TF-IDF"})


def tabel_dilewati(analisis):
    d = analisis.get("ulasan_dilewati")
    return d if d is not None else pd.DataFrame(columns=["Nomor Baris", "Ulasan", "Alasan Dilewati"])


def tabel_perbandingan_sentimen(comp):
    a_nama, b_nama = comp["nama"]
    a, b = comp["hasil"]
    da = a["distribusi"].set_index("Sentimen").reindex(URUTAN_SENTIMEN)
    db = b["distribusi"].set_index("Sentimen").reindex(URUTAN_SENTIMEN)
    t = pd.DataFrame({
        "Sentimen": [s.title() for s in URUTAN_SENTIMEN],
        f"Jumlah {a_nama}": da["Jumlah Ulasan"].fillna(0).astype(int).values,
        f"Jumlah {b_nama}": db["Jumlah Ulasan"].fillna(0).astype(int).values,
        f"Persentase {a_nama} (%)": da["Persentase (%)"].values,
        f"Persentase {b_nama} (%)": db["Persentase (%)"].values,
    })
    t["Perubahan (poin persentase)"] = (
        t[f"Persentase {b_nama} (%)"].astype(float) - t[f"Persentase {a_nama} (%)"].astype(float)).round(2)
    return t


def tabel_perbandingan_keluhan(comp):
    a_nama, b_nama = comp["nama"]
    a, b = comp["hasil"]

    def seri(h):
        f = h.get("frekuensi")
        if not h.get("analisis_keluhan_selesai", False) or f is None or f.empty:
            return pd.Series(dtype=int)
        return f.set_index("Kategori Keluhan")["Jumlah Ulasan"]

    fa, fb = seri(a), seri(b)
    kategori = sorted(set(fa.index) | set(fb.index))
    t = pd.DataFrame({
        "Kategori Keluhan": kategori,
        f"Frekuensi {a_nama}": [int(fa.get(k, 0)) for k in kategori],
        f"Frekuensi {b_nama}": [int(fb.get(k, 0)) for k in kategori],
    })
    if not t.empty:
        t["Selisih Frekuensi"] = t[f"Frekuensi {b_nama}"] - t[f"Frekuensi {a_nama}"]
    return t


def _ringkasan_kualitas(a):
    dist = a["distribusi"].set_index("Sentimen")
    return {
        "Total baris": angka(a["total_baris"]),
        "Berhasil diprediksi": angka(a["total_valid"]),
        "Dilewati": f"{angka(a['jumlah_dilewati'])} ({persen(a.get('persentase_dilewati', 0))})",
        **{s.title(): f"{angka(dist.loc[s, 'Jumlah Ulasan'])} ({persen(dist.loc[s, 'Persentase (%)'])})"
           for s in URUTAN_SENTIMEN},
    }


def _kpi_ringkasan(a):
    dist = a["distribusi"].set_index("Sentimen")
    kpi = [("Total baris", angka(a["total_baris"])),
           ("Berhasil diprediksi", angka(a["total_valid"])),
           (f"Dilewati ({persen(a.get('persentase_dilewati', 0), 1)})", angka(a["jumlah_dilewati"]))]
    for s_ in URUTAN_SENTIMEN:
        kpi.append((f"{s_.title()} ({persen(dist.loc[s_, 'Persentase (%)'], 1)})", angka(dist.loc[s_, "Jumlah Ulasan"])))
    return kpi


def _tabel_alasan(a):
    d = tabel_dilewati(a)
    if d.empty:
        return pd.DataFrame()
    return d["Alasan Dilewati"].value_counts().rename_axis("Alasan").reset_index(name="Jumlah")


def _bagian_keluhan(a, g, judul_bagian="Analisis Keluhan", nama=None):
    isi = [_p(judul_bagian, g["bagian"])]
    if not a.get("analisis_keluhan_selesai", False):
        n = len(a.get("keluhan", []))
        isi.append(_p(
            f"Analisis keluhan belum dijalankan. Terdapat {angka(n)} ulasan yang diprediksi negatif; "
            "jalankan Analisis Keluhan pada aplikasi untuk memperoleh topik, kata kunci, dan kategori.", g["isi"]))
        return isi
    meta = a.get("metadata_bertopic", {}) or {}
    isi += _kpi([
        ("Ulasan negatif dianalisis", angka(meta.get("jumlah_ulasan_negatif", len(a["keluhan"])))),
        ("Topik terbentuk", angka(meta.get("jumlah_topik", 0))),
        ("Ulasan outlier", angka(meta.get("jumlah_outlier", 0))),
    ], g)
    freq = a["frekuensi"]
    if freq.empty:
        isi.append(_p("Belum ada kategori keluhan yang cocok melalui pemetaan kata kunci; "
                      "ulasan negatif perlu ditinjau manual.", g["isi"]))
    else:
        kiri = Table([[x] for x in _tabel_df(freq, g, lebar=LEBAR_ISI * .46)], hAlign="LEFT")
        kiri.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                  ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        isi.append(_dua_kolom(kiri, _gambar(_grafik_frekuensi(freq), LEBAR_ISI * .5), LEBAR_ISI * .48, LEBAR_ISI * .52))
    isi = [KeepTogether(isi)]
    topik = a.get("ringkasan_topik")
    if topik is not None and not topik.empty:
        isi.append(_p("Ringkasan topik BERTopic (c-TF-IDF)", g["sub"]))
        isi += _tabel_df(topik.sort_values("Jumlah Ulasan dalam Topik", ascending=False), g, maks_baris=30)
    return isi


def _bagian_rekomendasi(rekom, g, judul="Rekomendasi Awal Perbaikan Produk", tambahan=None):
    isi = [_p(judul, g["bagian"])]
    if rekom is None or rekom.empty:
        isi.append(_p("Belum ada rekomendasi karena belum ada kategori keluhan yang teridentifikasi.", g["isi"]))
        return isi
    isi.append(_p("Disusun otomatis dari frekuensi kategori pada ulasan negatif. Urutan menunjukkan prioritas "
                  "peninjauan, bukan tingkat keparahan atau penyebab masalah.", g["catatan"]))
    isi += _tabel_df(rekom, g)
    return [KeepTogether(isi)] if len(rekom) <= 8 else isi


# -----------------------------------------------------
# API publik
# -----------------------------------------------------
def buat_pdf_tabel(judul, dataframe, keterangan=None, maks_baris=None):
    """PDF berisi satu tabel."""
    maks_baris = maks_baris or MAKS_BARIS_BATAS

    def susun(maks_char):
        g = _gaya()
        meta = [keterangan] if keterangan else []
        meta.append(f"Jumlah baris: {angka(0 if dataframe is None else len(dataframe))}")
        story = _kepala(g, judul, meta)
        story += _tabel_df(dataframe, g, maks_baris=maks_baris, maks_char=maks_char)
        return story

    return _bangun(judul, susun)


def buat_laporan_satu(analisis, nama_sumber="dataset", narasi=None, rekomendasi=None,
                      lampiran_prediksi=True, lampiran_keluhan=True, lampiran_dilewati=True,
                      maks_baris=MAKS_BARIS_DEFAULT, kolom_tambahan=()):
    """Laporan lengkap untuk 1 dataset."""
    judul = "Laporan Analisis Sentimen dan Keluhan"

    def susun(maks_char):
        g = _gaya()
        story = _kepala(g, judul, [
            f"Sumber data: {bersihkan(nama_sumber, 120)}",
            f"Kolom ulasan: {bersihkan(analisis['kolom_review'], 80)}",
        ])
        story.append(_p("Ringkasan", g["bagian"]))
        story += _kpi(_kpi_ringkasan(analisis), g, per_baris=6)
        story += _paragraf(narasi, g)

        story.append(_p("Distribusi Sentimen", g["bagian"]))
        story.append(_dua_kolom(
            Table([[x] for x in _tabel_df(analisis["distribusi"], g, lebar=LEBAR_ISI * .42)],
                  style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0)],
                  hAlign="LEFT"),
            _gambar(_grafik_distribusi(analisis["distribusi"]), LEBAR_ISI * .46),
            LEBAR_ISI * .5, LEBAR_ISI * .5))

        alasan = _tabel_alasan(analisis)
        kualitas = [_p("Kualitas Data", g["bagian"])]
        if alasan.empty:
            kualitas.append(_p("Tidak ada ulasan yang dilewati. Seluruh baris berhasil diprediksi.", g["isi"]))
        else:
            kualitas.append(_p(
                f"{angka(analisis['jumlah_dilewati'])} dari {angka(analisis['total_baris'])} baris "
                f"({persen(analisis.get('persentase_dilewati', 0))}) tidak diprediksi dan tetap dicatat pada hasil.", g["isi"]))
            kualitas += _tabel_df(alasan, g, lebar=LEBAR_ISI * .7)
        story.append(KeepTogether(kualitas))

        story += _bagian_keluhan(analisis, g)
        story += _bagian_rekomendasi(rekomendasi, g)
        story += _bagian_metode(g)

        if lampiran_prediksi:
            story += [PageBreak(), _p("Lampiran A - Hasil Prediksi Sentimen", g["bagian"])]
            story += _tabel_df(tabel_prediksi(analisis, kolom_tambahan), g, maks_baris=maks_baris, maks_char=maks_char)
        if lampiran_keluhan and analisis.get("analisis_keluhan_selesai", False):
            story += [PageBreak(), _p("Lampiran B - Kategorisasi Keluhan per Ulasan Negatif", g["bagian"])]
            story += _tabel_df(tabel_keluhan(analisis), g, maks_baris=maks_baris, maks_char=maks_char)
        if lampiran_dilewati and not alasan.empty:
            story += [PageBreak(), _p("Lampiran C - Ulasan yang Dilewati", g["bagian"])]
            story += _tabel_df(tabel_dilewati(analisis), g, maks_baris=maks_baris, maks_char=maks_char)
        return story

    return _bangun(judul, susun)


def buat_laporan_dua(comp, narasi=None, rekomendasi=(None, None),
                     lampiran_prediksi=False, lampiran_keluhan=False, lampiran_dilewati=False,
                     maks_baris=500, kolom_tambahan=((), ())):
    """Laporan lengkap perbandingan 2 dataset (periode)."""
    nama_a, nama_b = comp["nama"]
    a, b = comp["hasil"]
    judul = f"Laporan Perbandingan Sentimen: {bersihkan(nama_a, 40)} dan {bersihkan(nama_b, 40)}"
    file_a, file_b = comp.get("file", ("-", "-"))

    def susun(maks_char):
        g = _gaya()
        story = _kepala(g, judul, [
            f"Periode 1 - {bersihkan(nama_a, 40)}: {bersihkan(file_a, 100)} (kolom ulasan: {bersihkan(a['kolom_review'], 50)})",
            f"Periode 2 - {bersihkan(nama_b, 40)}: {bersihkan(file_b, 100)} (kolom ulasan: {bersihkan(b['kolom_review'], 50)})",
        ])

        story.append(_p("Ringkasan Kedua Periode", g["bagian"]))
        ra, rb = _ringkasan_kualitas(a), _ringkasan_kualitas(b)
        ringkas = pd.DataFrame({"Metrik": list(ra.keys()),
                                bersihkan(nama_a, 40): list(ra.values()),
                                bersihkan(nama_b, 40): list(rb.values())})
        story += _tabel_df(ringkas, g, lebar=LEBAR_ISI * .7)
        story.append(Spacer(1, 3 * mm))
        story += _paragraf(narasi, g)

        tabel = tabel_perbandingan_sentimen(comp)
        story.append(_p("Perbandingan Distribusi Sentimen", g["bagian"]))
        story.append(_dua_kolom(
            Table([[x] for x in _tabel_df(tabel, g, lebar=LEBAR_ISI * .5)],
                  style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0)],
                  hAlign="LEFT"),
            _gambar(_grafik_perbandingan(nama_a, nama_b, a["distribusi"], b["distribusi"]), LEBAR_ISI * .46),
            LEBAR_ISI * .52, LEBAR_ISI * .48))
        story.append(_p("pp = poin persentase. Contoh: 15% menjadi 10% berarti -5 pp, bukan -5 ulasan.", g["catatan"]))

        story.append(_p("Perbandingan Frekuensi Kategori Keluhan", g["bagian"]))
        if not (a.get("analisis_keluhan_selesai") and b.get("analisis_keluhan_selesai")):
            story.append(_p("Analisis keluhan belum dijalankan untuk kedua periode, sehingga perbandingan "
                            "kategori belum tersedia pada laporan ini.", g["isi"]))
        else:
            story += _tabel_df(tabel_perbandingan_keluhan(comp), g)
            story.append(_p("Satu ulasan dapat masuk lebih dari satu kategori. Frekuensi bukan tingkat keparahan.", g["catatan"]))

        for idx, (nama, h) in enumerate(((nama_a, a), (nama_b, b))):
            story.append(PageBreak())
            story.append(_p(f"Periode {idx + 1}: {bersihkan(nama, 60)}", g["judul"]))
            story += _bagian_keluhan(h, g, "Analisis Keluhan")
            story += _bagian_rekomendasi(rekomendasi[idx], g)

        story += _bagian_metode(g)
        story.append(_p("Perubahan pola ulasan antar periode tidak membuktikan bahwa perubahan produk menjadi "
                        "penyebabnya. Pastikan produk, sumber data, dan cakupan waktu kedua periode sebanding.", g["isi"]))

        huruf = "AB"
        for idx, (nama, h) in enumerate(((nama_a, a), (nama_b, b))):
            kt = kolom_tambahan[idx] if idx < len(kolom_tambahan) else ()
            if lampiran_prediksi:
                story += [PageBreak(), _p(f"Lampiran {huruf[idx]}1 - Hasil Prediksi: {bersihkan(nama, 40)}", g["bagian"])]
                story += _tabel_df(tabel_prediksi(h, kt), g, maks_baris=maks_baris, maks_char=maks_char)
            if lampiran_keluhan and h.get("analisis_keluhan_selesai", False):
                story += [PageBreak(), _p(f"Lampiran {huruf[idx]}2 - Kategorisasi Keluhan: {bersihkan(nama, 40)}", g["bagian"])]
                story += _tabel_df(tabel_keluhan(h), g, maks_baris=maks_baris, maks_char=maks_char)
            if lampiran_dilewati and not _tabel_alasan(h).empty:
                story += [PageBreak(), _p(f"Lampiran {huruf[idx]}3 - Ulasan Dilewati: {bersihkan(nama, 40)}", g["bagian"])]
                story += _tabel_df(tabel_dilewati(h), g, maks_baris=maks_baris, maks_char=maks_char)
        return story

    return _bangun(judul, susun)
