"""Gaya tampilan (CSS dan komponen HTML kecil) untuk dashboard."""
import streamlit as st

UTAMA, UTAMA_MUDA, ORANYE, ORANYE_MUDA = "#5F7F45", "#C9D8B0", "#C49A6C", "#E9D5B8"


def idr(x, d=1):
    """Format angka gaya Indonesia: 12.330 dan 0,848."""
    s = f"{round(float(x), d) + 0.0:,.{d}f}"
    return s.replace(",", "#").replace(".", ",").replace("#", ".")


CSS = """
<style>
.block-container {padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1240px;}
h2, h3 {color: #5F7F45; font-weight: 700;}
div[data-baseweb="tab-list"] {gap: 6px;}
button[data-baseweb="tab"] {font-weight: 600; font-size: 0.98rem; padding: 10px 18px;
    border-radius: 10px 10px 0 0;}
.hero {background: linear-gradient(120deg, #3E5530 0%, #5F7F45 55%, #8FAE6F 100%);
    color: #fff; padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;
    box-shadow: 0 6px 18px rgba(62,85,48,.25);}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 6px 0; padding: 0; line-height: 1.2;}
.hero p {color: #F1F4E4; margin: 0 0 12px 0; font-size: 1.02rem;}
.chip {display: inline-block; background: rgba(255,255,255,.16); color: #fff; padding: 4px 12px;
    border-radius: 999px; font-size: .82rem; margin: 0 8px 6px 0; border: 1px solid rgba(255,255,255,.28);}
.kartu {background: #fff; border: 1px solid #E4DAC6; border-radius: 14px; padding: 14px 18px;
    box-shadow: 0 1px 4px rgba(62,85,48,.07); height: 100%;}
.k-judul {font-size: .74rem; color: #6B7280; text-transform: uppercase; letter-spacing: .05em; font-weight: 600;}
.k-nilai {font-size: 1.85rem; font-weight: 800; line-height: 1.25; margin: 2px 0;}
.k-cat {font-size: .83rem; color: #6B7280;}
.callout {border-left: 5px solid #5F7F45; background: #F3EDDD; color: #1F2937; padding: 11px 16px;
    margin: 10px 0; border-radius: 6px; font-size: .94rem; line-height: 1.6;}
.callout b.jdl {display: block; margin-bottom: 2px;}
.callout.temuan {border-color: #8A6238; background: #F8EFE0;}
.callout.temuan b.jdl {color: #8A6238;}
.callout.info b.jdl {color: #5F7F45;}
.callout.ok {border-color: #2E7D32; background: #EAF6EC;}
.callout.ok b.jdl {color: #2E7D32;}
.callout.awas {border-color: #B91C1C; background: #FDEEEE;}
.callout.awas b.jdl {color: #B91C1C;}
.alur {display: flex; flex-wrap: wrap; gap: 10px; margin: 8px 0 4px 0;}
.langkah {flex: 1 1 130px; background: #fff; border: 1px solid #E4DAC6; border-radius: 12px; padding: 12px 12px 10px 12px;
    box-shadow: 0 1px 3px rgba(62,85,48,.06); position: relative;}
.langkah .no {display: inline-block; width: 26px; height: 26px; line-height: 26px; text-align: center;
    background: #5F7F45; color: #fff; border-radius: 50%; font-weight: 700; font-size: .85rem; margin-bottom: 6px;}
.langkah .nm {font-weight: 700; color: #1F2937; font-size: .92rem;}
.langkah .ds {color: #6B7280; font-size: .8rem; margin-top: 2px;}
.model-kartu {background: #fff; border: 1px solid #E4DAC6; border-radius: 16px; padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(62,85,48,.07);}
.model-kartu h4 {margin: 0 0 8px 0; font-size: 1.1rem; color: #1F2937;}
.lencana {display: inline-block; background: #F8EFE0; color: #8A6238; border: 1px solid #E9D5B8;
    padding: 2px 10px; border-radius: 999px; font-size: .74rem; font-weight: 700; margin: 0 6px 6px 0;}
.grid5 {display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;}
.grid5 div {background: #F6F1E5; border-radius: 10px; padding: 8px 4px; text-align: center;}
.grid5 .v {font-size: 1.15rem; font-weight: 800; color: #5F7F45;}
.grid5 .l {font-size: .7rem; color: #6B7280; text-transform: uppercase; letter-spacing: .03em;}
.verdict {border-radius: 12px; padding: 10px 14px; font-weight: 600; text-align: center; margin-top: -8px;}
.verdict.ya {background: #EAF6EC; color: #2E7D32; border: 1px solid #B7DFC0;}
.verdict.tidak {background: #F3EDDD; color: #4B5563; border: 1px solid #D1D5DB;}
.foot {color: #6B7280; font-size: .82rem;}
.panduan {display: flex; flex-wrap: wrap; gap: 12px; margin: 10px 0 18px 0;}
.pdn {flex: 1 1 210px; background: #fff; border: 1px solid #E4DAC6; border-radius: 14px; padding: 14px 16px;
    box-shadow: 0 1px 4px rgba(62,85,48,.07); border-top: 4px solid #5F7F45;}
.pdn .t {font-size: .74rem; text-transform: uppercase; letter-spacing: .05em; font-weight: 700; color: #5F7F45;}
.pdn .q {font-weight: 700; color: #1F2937; font-size: 1.02rem; margin: 4px 0 4px 0; line-height: 1.35;}
.pdn .d {color: #6B7280; font-size: .85rem; line-height: 1.45;}
.intro {color: #4B5563; font-size: .97rem; margin: -4px 0 14px 0;}
.putusan {border-radius: 16px; padding: 16px 20px; text-align: center; margin: 4px 0 12px 0;}
.putusan .besar {font-size: 1.55rem; font-weight: 800; line-height: 1.25;}
.putusan .kecil {font-size: .92rem; margin-top: 4px;}
.putusan.ya {background: #EAF6EC; color: #1F6B2C; border: 1px solid #B7DFC0;}
.putusan.tidak {background: #F3EDDD; color: #374151; border: 1px solid #D1D5DB;}
.putusan.ragu {background: #FFF8DC; color: #7A5B00; border: 1px solid #EFDD9A;}
</style>
"""


def pasang_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(judul, sub, chips):
    isi = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{sub}</p>{isi}</div>', unsafe_allow_html=True)


def kartu(judul, nilai, cat="", warna=UTAMA):
    st.markdown(f'<div class="kartu"><div class="k-judul">{judul}</div>'
                f'<div class="k-nilai" style="color:{warna}">{nilai}</div><div class="k-cat">{cat}</div></div>',
                unsafe_allow_html=True)


def callout(judul, isi, jenis="info"):
    st.markdown(f'<div class="callout {jenis}"><b class="jdl">{judul}</b>{isi}</div>', unsafe_allow_html=True)


def alur(langkah):
    isi = "".join(f'<div class="langkah"><div class="no">{i}</div><div class="nm">{n}</div>'
                  f'<div class="ds">{d}</div></div>' for i, (n, d) in enumerate(langkah, 1))
    st.markdown(f'<div class="alur">{isi}</div>', unsafe_allow_html=True)


def kartu_model(nama, metrik, lencana=()):
    """metrik: dict nama -> nilai (0-1)."""
    chips = "".join(f'<span class="lencana">{l}</span>' for l in lencana)
    grid = "".join(f'<div><div class="v">{idr(v, 3)}</div><div class="l">{k}</div></div>' for k, v in metrik.items())
    st.markdown(f'<div class="model-kartu"><h4>{nama}</h4>{chips}<div class="grid5">{grid}</div></div>',
                unsafe_allow_html=True)


def panduan(item):
    """item: daftar (nama tab, pertanyaan, penjelasan)."""
    isi = "".join(f'<div class="pdn"><div class="t">{a}</div><div class="q">{b}</div><div class="d">{c}</div></div>'
                  for a, b, c in item)
    st.markdown(f'<div class="panduan">{isi}</div>', unsafe_allow_html=True)


def intro(teks):
    import re
    teks = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", teks)
    st.markdown(f'<div class="intro">{teks}</div>', unsafe_allow_html=True)


def putusan(besar, kecil, jenis):
    st.markdown(f'<div class="putusan {jenis}"><div class="besar">{besar}</div><div class="kecil">{kecil}</div></div>',
                unsafe_allow_html=True)
