"""Dashboard: Prediksi Pembelian Pengunjung Toko Online.

Proyek Machine Learning - Aisyah Putri Rahayu (2455301016), 3 TI C, Politeknik Caltex Riau.
Dataset: Online Shoppers Purchasing Intention (UCI). Target: Revenue (klasifikasi biner).
Pengolahan data dan model mengikuti notebook Proyek_ML_Final.ipynb.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

import grafik as G
from core import (BULAN_ID, KAMUS, NUM_COLS, SCALE_COLS, TARGET, latih_utama, nama_ramah, nilai_umum,
                  siapkan_baris, siapkan_data)
from tampilan import (UTAMA, ORANYE, alur, callout, hero, idr, intro, kartu, kartu_model, panduan, pasang_css,
                      putusan)

st.set_page_config(page_title="Prediksi Pembelian Pengunjung", page_icon="🛒", layout="wide")
pasang_css()

BULAN = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def muat_data():
    mentah = pd.read_csv("online_shoppers_intention.csv")
    return mentah, mentah.drop_duplicates().reset_index(drop=True)


@st.cache_data(show_spinner=False)
def muat_hasil():
    """Hasil eksperimen tetap (sama dengan laporan), disimpan di hasil_eksperimen.json."""
    return json.load(open("hasil_eksperimen.json"))


@st.cache_resource(show_spinner="Menyiapkan model untuk tab Coba Prediksi (sekitar 10 detik)...")
def siapkan_model():
    """Model dilatih di komputer ini, hanya dipakai untuk tab 'Coba Prediksi'."""
    _, bersih = muat_data()
    S = siapkan_data(bersih)
    lr, rf = latih_utama(S)
    return {"lr": lr, "rf": rf, "scaler": S["scaler"], "kolom": S["kolom"], "default": nilai_umum(bersih)}


def ringkas_kategori(d, kolom, urut=None):
    g = d.groupby(kolom)[TARGET].agg(["size", "sum", "mean"])
    g.columns = ["Jumlah sesi", "Sesi membeli", "% membeli"]
    g["% membeli"] = g["% membeli"] * 100
    return g.reindex(urut) if urut is not None else g


mentah, bersih = muat_data()
H = muat_hasil()
R = H["hasil"]
rata = mentah[TARGET].mean() * 100
kandidat = ["lr", "rf"]
nama_m = {"base": "Baseline", "lr": "Logistic Regression", "rf": "Random Forest"}
terbaik_f1 = max(kandidat, key=lambda k: R[k]["F1-score"])
terbaik_recall = max(kandidat, key=lambda k: R[k]["Recall"])
terbaik_prec = max(kandidat, key=lambda k: R[k]["Precision"])
terbaik_auc = max(kandidat, key=lambda k: R[k]["ROC-AUC"])

# ------------------------------------------------------------------ kepala halaman
hero("Prediksi Pembelian Pengunjung Toko Online",
     "Memprediksi apakah sebuah sesi kunjungan berakhir dengan transaksi, memakai Logistic Regression "
     "dan Random Forest.",
     ["Aisyah Putri Rahayu · 2455301016", "3 TI C · Politeknik Caltex Riau", "Machine Learning",
      "Dataset: UCI Online Shoppers Purchasing Intention"])

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Ringkasan", "Eksplorasi Data", "Evaluasi Model", "Fitur Penting", "Coba Prediksi"])

# ================================================================== 1. RINGKASAN
with tab1:
    st.markdown("### Selamat datang")
    st.write("Dashboard ini menampilkan hasil proyek Machine Learning yang menjawab satu pertanyaan sederhana: "
             "**dari perilaku seorang pengunjung toko online, bisakah kita menebak apakah ia akan membeli?** "
             "Setiap kunjungan disebut *sesi*. Sebagian kecil sesi berakhir dengan transaksi, sisanya hanya melihat-lihat. "
             "Komputer dilatih dari ribuan sesi lama, lalu diuji menebak sesi yang belum pernah ia lihat.")
    st.markdown("#### Apa saja yang ada di sini?")
    panduan([("Eksplorasi Data", "Seperti apa data pengunjungnya?",
              "Berapa persen yang membeli, bulan apa yang ramai, dan perilaku apa yang membedakan pembeli."),
             ("Evaluasi Model", "Seberapa pintar model menebak?",
              "Nilai kedua model dibandingkan dengan tebakan asal-asalan, lengkap dengan penjelasannya."),
             ("Fitur Penting", "Apa yang paling menentukan orang membeli?",
              "Daftar perilaku pengunjung yang paling berpengaruh pada tebakan model."),
             ("Coba Prediksi", "Coba sendiri!",
              "Pilih contoh pengunjung (atau atur sendiri) dan lihat apakah model menebak ia akan membeli.")])
    st.caption("Klik nama tab di bagian atas untuk berpindah. Mulai dari yang paling menarik bagimu; "
               "tiap tab diawali penjelasan singkat.")

    st.markdown("#### Gambaran singkat")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kartu("Sesi kunjungan", idr(len(mentah), 0), f"{len(mentah) - len(bersih)} duplikat dihapus, "
              f"{idr(len(bersih), 0)} sesi dipakai")
    with c2:
        kartu("Berakhir pembelian", f"{idr(rata)}%", "Hanya sekitar 1 dari 6 sesi yang membeli", ORANYE)
    with c3:
        kartu("Perilaku yang dibaca", "17 + 3 baru", "17 fitur asli, 3 hasil feature engineering")
    with c4:
        kartu("Model terbaik (F1)", nama_m[terbaik_f1], f"F1-score {idr(R[terbaik_f1]['F1-score'], 3)} · "
              f"ROC-AUC {idr(R[terbaik_f1]['ROC-AUC'], 3)}", ORANYE)

    st.markdown("#### Hasil utama")
    a, b, c = st.columns(3)
    with a:
        callout("Baseline: akurat tapi tidak berguna",
                f"Selalu menebak 'tidak membeli' menghasilkan accuracy {idr(R['base']['Accuracy'], 3)}, tetapi "
                f"recall {idr(R['base']['Recall'], 3)}: tidak satu pun pembeli dikenali.", "awas")
    with b:
        callout("Logistic Regression: menjaring banyak pembeli",
                f"Recall {idr(R['lr']['Recall'], 3)}, tetapi precision hanya {idr(R['lr']['Precision'], 3)}: "
                "banyak sesi yang salah ditebak membeli.", "info")
    with c:
        callout("Random Forest: lebih tepat sasaran",
                f"Precision {idr(R['rf']['Precision'], 3)} dan ROC-AUC {idr(R['rf']['ROC-AUC'], 3)}, "
                f"dengan recall {idr(R['rf']['Recall'], 3)}.", "temuan")
    n_tr, n_te = H["ukuran"]
    st.caption(f"Data latih: {idr(n_tr, 0)} sesi · Data uji: {idr(n_te, 0)} sesi. Semua angka evaluasi dihitung "
               "pada data uji yang tidak dipakai saat melatih model.")
    with st.expander("Istilah yang sering muncul"):
        st.markdown(
            "- **Sesi**: satu kali kunjungan seorang pengunjung ke toko online.\n"
            "- **Revenue**: kolom yang menunjukkan apakah sesi berakhir dengan transaksi (True) atau tidak (False). "
            "Inilah yang ditebak model.\n"
            "- **Fitur**: keterangan tentang perilaku sesi, misalnya jumlah halaman produk yang dibuka.\n"
            "- **Model**: program yang belajar pola dari data lama untuk menebak sesi baru.\n"
            "- **Baseline**: tebakan paling sederhana (selalu 'tidak membeli') sebagai pembanding.\n"
            "- **Recall**: dari semua pembeli sungguhan, berapa yang berhasil dikenali.\n"
            "- **Precision**: dari semua sesi yang ditebak membeli, berapa yang benar-benar membeli.\n"
            "- **F1-score**: gabungan recall dan precision dalam satu angka.\n"
            "- **ROC-AUC**: kemampuan model membedakan pembeli dan bukan pembeli (0,5 = menebak acak, 1 = sempurna).\n"
            "- **Class weight**: cara membuat model lebih memperhatikan pembeli, yang jumlahnya jauh lebih sedikit.")

# ================================================================== 2. EKSPLORASI
with tab2:
    st.markdown("### Eksplorasi data (EDA)")
    intro("**Pertanyaan yang dijawab:** seperti apa data pengunjungnya? Pilih salah satu bagian di bawah untuk melihat "
          f"temuan dari {idr(len(mentah), 0)} sesi data asli sebelum model dibuat.")
    pilihan = st.segmented_control(
        "Bagian", ["Kelas target", "Bulan dan pengunjung", "Weekend dan TrafficType", "Sebaran fitur",
                   "Korelasi", "Kamus fitur"], default="Kelas target", label_visibility="collapsed")
    pilihan = pilihan or "Kelas target"

    if pilihan == "Kelas target":
        hitung = mentah[TARGET].value_counts()
        kiri, kanan = st.columns([1.1, 1])
        with kiri:
            st.plotly_chart(G.bar_kelas(hitung), width="stretch")
        with kanan:
            callout("Temuan", f"Hanya <b>{idr(rata)}%</b> sesi berakhir dengan transaksi, atau sekitar 1 pembeli "
                    f"untuk setiap {idr(hitung[False] / hitung[True])} bukan pembeli. Data ini <b>tidak seimbang</b>.",
                    "temuan")
            callout("Mengapa penting",
                    f"Model yang selalu menebak 'tidak membeli' sudah benar {idr(100 - rata)}% (accuracy tinggi) "
                    "padahal tidak mengenali satu pun pembeli. Karena itu <b>recall dan F1-score kelas membeli</b> "
                    "dipakai sebagai ukuran utama, dan ketidakseimbangan ditangani dengan <b>class weight</b>.")

    elif pilihan == "Bulan dan pengunjung":
        per_bulan = ringkas_kategori(mentah, "Month", BULAN)
        per_tipe = ringkas_kategori(mentah, "VisitorType")
        kiri, kanan = st.columns([1.8, 1])
        with kiri:
            st.plotly_chart(G.bar_persen(per_bulan, "Sesi bertransaksi per bulan", UTAMA, rata), width="stretch")
        with kanan:
            st.plotly_chart(G.bar_persen(per_tipe, "Per tipe pengunjung", ORANYE, rata), width="stretch")
        b_max, b_min = per_bulan["% membeli"].idxmax(), per_bulan["% membeli"].idxmin()
        callout("Temuan",
                f"Persentase transaksi tertinggi ada di bulan <b>{b_max}</b> ({idr(per_bulan.loc[b_max, '% membeli'])}%) "
                f"dan terendah di <b>{b_min}</b> ({idr(per_bulan.loc[b_min, '% membeli'])}%). Bulan dengan sesi sedikit "
                f"(misalnya {per_bulan['Jumlah sesi'].idxmin()}, hanya {idr(per_bulan['Jumlah sesi'].min(), 0)} sesi) "
                f"persentasenya kurang stabil. Pada tipe pengunjung, <b>{per_tipe['% membeli'].idxmax()}</b> paling "
                f"sering membeli ({idr(per_tipe['% membeli'].max())}%). Arahkan kursor ke batang untuk melihat jumlah "
                "sesinya. Dataset tidak memuat bulan Januari dan April.", "temuan")

    elif pilihan == "Weekend dan TrafficType":
        minimal = st.slider("Tampilkan TrafficType dengan minimal sesi", 0, 500, 100, 50,
                            help="Tipe dengan sesi sangat sedikit membuat persentasenya tidak stabil.")
        per_weekend = ringkas_kategori(mentah, "Weekend")
        per_traffic = ringkas_kategori(mentah, "TrafficType")
        tampil_t = per_traffic[per_traffic["Jumlah sesi"] >= minimal]
        kiri, kanan = st.columns([1, 2.4])
        with kiri:
            st.plotly_chart(G.bar_persen(per_weekend, "Per Weekend", UTAMA, rata), width="stretch")
        with kanan:
            st.plotly_chart(G.bar_persen(tampil_t, f"Per TrafficType (minimal {minimal} sesi)", ORANYE, rata),
                            width="stretch")
        cukup = per_traffic[per_traffic["Jumlah sesi"] >= 100]
        kecil = per_traffic[per_traffic["Jumlah sesi"] < 100]
        t_top, t_kecil = cukup["% membeli"].idxmax(), kecil["% membeli"].idxmax()
        callout("Temuan",
                f"Persentase transaksi akhir pekan ({idr(per_weekend.loc[True, '% membeli'])}%) sedikit lebih tinggi "
                f"daripada hari kerja ({idr(per_weekend.loc[False, '% membeli'])}%), selisih yang kecil. Di antara tipe "
                f"dengan sedikitnya 100 sesi, TrafficType <b>{t_top}</b> paling tinggi "
                f"({idr(per_traffic.loc[t_top, '% membeli'])}%). Tipe {t_kecil} tampak {idr(per_traffic.loc[t_kecil, '% membeli'])}% "
                f"padahal hanya {idr(per_traffic.loc[t_kecil, 'Jumlah sesi'], 0)} sesi, jadi tidak boleh dibandingkan begitu saja.",
                "temuan")

    elif pilihan == "Sebaran fitur":
        k1, k2 = st.columns([2, 1])
        fitur_pilih = k1.selectbox("Fitur", NUM_COLS, index=NUM_COLS.index("PageValues"))
        potong = k2.checkbox("Potong pada persentil 99", value=True,
                             help="Menyembunyikan nilai yang sangat ekstrem agar bentuk sebaran terlihat.")
        d = mentah if not potong else mentah[mentah[fitur_pilih] <= mentah[fitur_pilih].quantile(0.99)]
        st.plotly_chart(G.hist_dua_kelas(d, fitur_pilih), width="stretch")
        med = mentah.groupby(TARGET)[fitur_pilih].agg(["median", "mean"])
        persen_nol = (mentah[fitur_pilih] == 0).mean() * 100
        callout("Temuan",
                f"Median {fitur_pilih} pada sesi membeli adalah <b>{idr(med.loc[True, 'median'], 3)}</b> berbanding "
                f"<b>{idr(med.loc[False, 'median'], 3)}</b> pada sesi tidak membeli (rata-rata "
                f"{idr(med.loc[True, 'mean'], 3)} berbanding {idr(med.loc[False, 'mean'], 3)}). "
                f"{idr(persen_nol)}% sesi bernilai 0 pada fitur ini. Makin berbeda posisi kedua sebaran, makin "
                "membantu fitur itu membedakan pembeli dan bukan pembeli.", "temuan")

    elif pilihan == "Korelasi":
        num = mentah[NUM_COLS].copy()
        num[TARGET] = mentah[TARGET].astype(int)
        kor = num.corr()
        kiri, kanan = st.columns([1.5, 1])
        with kiri:
            st.plotly_chart(G.heatmap_korelasi(kor), width="stretch")
        with kanan:
            st.plotly_chart(G.bar_korelasi_target(kor[TARGET].drop(TARGET)), width="stretch")
        urut = kor[TARGET].drop(TARGET).sort_values(ascending=False)
        pasang = [(a, b, kor.loc[a, b]) for i, a in enumerate(NUM_COLS) for b in NUM_COLS[i + 1:]
                  if abs(kor.loc[a, b]) >= 0.7]
        callout("Cara membaca", "Korelasi berkisar -1 sampai 1. Merah = korelasi positif (bergerak searah), biru = "
                "negatif (berlawanan), mendekati 0 = tidak ada hubungan <i>linear</i>.")
        callout("Temuan",
                f"Fitur paling berkaitan dengan Revenue adalah <b>{urut.index[0]}</b> (r = {idr(urut.iloc[0], 2)}), "
                f"disusul {urut.index[1]} (r = {idr(urut.iloc[1], 2)}); fitur lain hanya berkorelasi lemah. Antarfitur "
                "ada pasangan yang saling berkorelasi erat (|r| ≥ 0,7): "
                + "; ".join(f"{a} dengan {b} (r = {idr(r, 2)})" for a, b, r in pasang)
                + ". Pasangan ini membawa informasi yang mirip.", "temuan")

    else:
        kamus = pd.DataFrame([(k, v[0], v[1]) for k, v in KAMUS.items()], columns=["Kolom", "Kelompok", "Keterangan"])
        st.dataframe(kamus, hide_index=True, width="stretch", height=620)
        st.caption("Tiga fitur baru (TotalPages, TotalDuration, AvgDurationPerPage) dibuat dari kolom yang sudah ada.")

# ================================================================== 3. EVALUASI
with tab3:
    st.markdown("### Evaluasi model pada data uji")
    intro("**Pertanyaan yang dijawab:** seberapa pintar model menebak? Kedua model diuji pada "
          f"{idr(H['ukuran'][1], 0)} sesi yang tidak dipakai saat melatih, lalu dibandingkan dengan tebakan asal-asalan "
          "(baseline). Ukuran utamanya: recall dan F1-score kelas membeli.")

    def lencana(k):
        out = []
        if k == terbaik_f1: out.append("F1-score terbaik")
        if k == terbaik_recall: out.append("Recall tertinggi")
        if k == terbaik_prec: out.append("Precision tertinggi")
        if k == terbaik_auc: out.append("ROC-AUC tertinggi")
        return out

    m1, m2 = st.columns(2)
    for kol, k in [(m1, "lr"), (m2, "rf")]:
        with kol:
            kartu_model(nama_m[k], {m: R[k][m] for m in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]},
                        lencana(k))
    callout("Baseline sebagai pembanding",
            f"Baseline (selalu menebak 'tidak membeli') punya accuracy {idr(R['base']['Accuracy'], 3)} tetapi recall "
            f"{idr(R['base']['Recall'], 3)} dan F1-score {idr(R['base']['F1-score'], 3)}. Kedua model jauh melampauinya "
            "pada recall dan F1-score, yang berarti benar-benar mengenali pembeli.", "temuan")

    kiri, kanan = st.columns(2)
    with kiri:
        st.plotly_chart(G.bar_metrik(H), width="stretch")
    with kanan:
        st.plotly_chart(G.kurva_roc(H), width="stretch")
    with st.expander("Cara membaca tiap metrik"):
        st.markdown(
            "- **Accuracy**: dari semua sesi, berapa yang ditebak benar.\n"
            "- **Precision**: dari sesi yang ditebak 'membeli', berapa yang benar-benar membeli "
            "(seberapa jarang salah tebak membeli).\n"
            "- **Recall**: dari sesi yang benar-benar membeli, berapa yang berhasil dikenali "
            "(seberapa jarang pembeli terlewat).\n"
            "- **F1-score**: gabungan precision dan recall.\n"
            "- **ROC-AUC**: kemampuan membedakan pembeli dan bukan pembeli di semua ambang "
            "(0,5 = menebak acak, 1 = sempurna).")

    st.markdown("#### Confusion matrix")
    cm_a, cm_b = st.columns(2)
    with cm_a:
        st.plotly_chart(G.matriks_kebingungan(H["cm"]["lr"], "Logistic Regression"), width="stretch")
    with cm_b:
        st.plotly_chart(G.matriks_kebingungan(H["cm"]["rf"], "Random Forest"), width="stretch")
    (tn2, fp2), (fn2, tp2) = H["cm"]["lr"]
    (tn, fp), (fn, tp) = H["cm"]["rf"]
    callout("Temuan",
            f"<b>Logistic Regression</b> menangkap {idr(tp2, 0)} dari {idr(tp2 + fn2, 0)} pembeli (hanya {idr(fn2, 0)} "
            f"terlewat), tetapi salah menebak membeli pada {idr(fp2, 0)} sesi. <b>Random Forest</b> menangkap "
            f"{idr(tp, 0)} pembeli ({idr(fn, 0)} terlewat) dengan {idr(fp, 0)} salah tebak membeli. Bila kehilangan "
            "pembeli lebih merugikan, pilih model dengan FN kecil; bila promosi yang terbuang ke bukan pembeli lebih "
            "merugikan, pilih model dengan FP kecil.", "temuan")
    with st.expander("Cara membaca confusion matrix"):
        st.markdown(
            "Baris = kenyataan, kolom = tebakan model.\n"
            "- **TP**: pembeli yang ditebak membeli (benar).\n"
            "- **FN**: pembeli yang ditebak tidak membeli (pembeli terlewat).\n"
            "- **FP**: bukan pembeli yang ditebak membeli (salah tebak membeli).\n"
            "- **TN**: bukan pembeli yang ditebak tidak membeli (benar).")

    st.markdown("#### Pengaruh class weight")
    kiri, kanan = st.columns([1.3, 1])
    with kiri:
        st.plotly_chart(G.bar_class_weight(H), width="stretch")
    with kanan:
        sel = {}
        for k0, k1, nama in [("lr0", "lr", "Logistic Regression"), ("rf0", "rf", "Random Forest")]:
            sel[nama] = {m: R[k1][m] - R[k0][m] for m in ["Accuracy", "Precision", "Recall", "F1-score"]}
        tabel_sel = pd.DataFrame(sel).T
        st.markdown("**Perubahan setelah memakai class weight**")
        st.dataframe(tabel_sel.style.format(lambda v: ("+" if v > 0 else "") + idr(v, 3))
                     .background_gradient(cmap="RdYlGn", vmin=-0.5, vmax=0.5), width="stretch")

        def kalimat(nama, k0, k1):
            dr = R[k1]["Recall"] - R[k0]["Recall"]
            arah = "menaikkan" if dr > 0.05 else ("menurunkan" if dr < -0.05 else "hampir tidak mengubah")
            return (f"Pada <b>{nama}</b>, class weight {arah} recall ({idr(R[k0]['Recall'], 3)} menjadi "
                    f"{idr(R[k1]['Recall'], 3)}) dan mengubah precision sebesar {idr(R[k1]['Precision'] - R[k0]['Precision'], 3)}.")
        callout("Temuan", kalimat("Logistic Regression", "lr0", "lr") + "<br>" + kalimat("Random Forest", "rf0", "rf")
                + "<br>Hasil ini hanya diukur dari satu kali pembagian data.", "temuan")

    callout("Kesimpulan evaluasi",
            f"Berdasarkan F1-score kelas membeli, model terbaik adalah <b>{nama_m[terbaik_f1]}</b> "
            f"(F1 = {idr(R[terbaik_f1]['F1-score'], 3)}, ROC-AUC = {idr(R[terbaik_f1]['ROC-AUC'], 3)}). "
            + (f"Jika yang diutamakan adalah menangkap sebanyak mungkin pembeli, pilihannya <b>{nama_m[terbaik_recall]}</b> "
               f"(recall = {idr(R[terbaik_recall]['Recall'], 3)}), dengan konsekuensi lebih banyak salah tebak membeli."
               if terbaik_recall != terbaik_f1 else "Model ini juga memiliki recall tertinggi."), "ok")
    with st.expander("Tabel metrik lengkap"):
        tabel = pd.DataFrame([R[k] for k in ["base", "lr", "rf", "lr0", "rf0"]]).set_index("Model")
        st.dataframe(tabel.style.format(lambda v: idr(v, 3)).background_gradient(cmap="Greens", vmin=0, vmax=1),
                     width="stretch")

# ================================================================== 4. FITUR PENTING
with tab4:
    st.markdown("### Fitur yang paling berpengaruh")
    intro("**Pertanyaan yang dijawab:** perilaku pengunjung apa yang paling menentukan tebakan model? Dua cara menghitungnya "
          "ditampilkan berdampingan; fitur yang muncul di keduanya paling bisa diandalkan.")
    imp = pd.Series(H["importance"])
    koef = pd.Series(H["koef"])
    a, b = st.columns(2)
    with a:
        st.plotly_chart(G.bar_importance(imp), width="stretch")
    with b:
        st.plotly_chart(G.bar_koef(koef), width="stretch")
    n_baru = sum(f in G.FITUR_BARU for f in imp.index)
    callout("Random Forest",
            f"Fitur terpenting adalah <b>{imp.index[0]}</b> dengan kepentingan {idr(imp.iloc[0], 3)}, atau "
            f"{idr(imp.iloc[0] * 100, 1)}% dari seluruh pengaruh, jauh di atas fitur kedua ({imp.index[1]}: "
            f"{idr(imp.iloc[1], 3)}). Sepuluh fitur teratas menyumbang {idr(imp.sum() * 100, 1)}% total kepentingan. "
            f"{n_baru} dari 10 fitur teratas adalah fitur hasil feature engineering (karamel).", "temuan")
    callout("Logistic Regression",
            "Koefisien positif menaikkan peluang membeli, negatif menurunkan. <b>Odds ratio</b> = e<sup>koefisien</sup>: "
            "nilai 2 berarti peluang (odds) membeli menjadi 2 kali lipat. Fitur numerik sudah distandardisasi, jadi "
            "koefisiennya berarti 'naik satu simpangan baku'. Untuk kolom hasil one-hot (Month_, Browser_, TrafficType_), "
            "nilainya dibandingkan dengan kategori acuan yang dihapus.")
    tabel_k = pd.DataFrame({"Koefisien": koef, "Odds ratio": np.exp(koef),
                            "Pengaruh": np.where(koef > 0, "menaikkan peluang membeli", "menurunkan peluang membeli")})
    st.dataframe(tabel_k.style.format({"Koefisien": lambda v: idr(v, 3), "Odds ratio": lambda v: idr(v, 2)}),
                 width="stretch")
    callout("Catatan penting",
            "Kepentingan fitur dan koefisien menunjukkan <b>keterkaitan</b>, bukan sebab-akibat. Fitur yang saling "
            "berkorelasi (misalnya TotalDuration dan ProductRelated_Duration) membagi kepentingannya. Kode Browser dan "
            "TrafficType tidak memiliki arti yang dijelaskan dataset, dan kategori dengan sesi sedikit sebaiknya tidak "
            "ditafsirkan berlebihan.", "awas")

# ================================================================== 5. COBA PREDIKSI
with tab5:
    st.markdown("### Coba prediksi: apakah pengunjung ini akan membeli?")
    st.write("Bayangkan kamu pemilik toko online yang memperhatikan seorang pengunjung. Isi perilakunya di bawah ini, "
             "lalu model akan **menebak apakah ia berakhir membeli atau tidak**.")
    alur([("Pilih contoh", "Atau ubah sendiri perilaku pengunjungnya"),
          ("Model menghitung", "Setiap model memberi skor 0 sampai 100% untuk 'akan membeli'"),
          ("Lihat tebakannya", "Skor di atas batas yakin (bawaan 50%) ditebak MEMBELI")])
    M = siapkan_model()
    d = M["default"]

    NILAI_HALAMAN = {"Tidak ada": 0.0, "Sedikit": 5.0, "Cukup banyak": 17.0, "Banyak": 35.0}
    KEBIASAAN = {"Langsung pergi": (0.10, 0.14), "Biasa saja": (0.02, 0.05), "Menelusuri dengan tenang": (0.0, 0.012)}
    BULAN_PILIH = {v: k for k, v in BULAN_ID.items()}
    TIPE = {"Pengunjung baru": "New_Visitor", "Pengunjung lama (pernah datang)": "Returning_Visitor", "Lainnya": "Other"}
    CONTOH = {
        "Hanya melihat-lihat": dict(ket="Membuka beberapa produk sebentar, lalu pergi tanpa menuju pembayaran.",
                                    nilai="Tidak ada", kebiasaan="Langsung pergi", produk=6, menit=3, akun=0,
                                    bulan="Maret", tipe="Pengunjung lama (pernah datang)", weekend=False),
        "Sedang menimbang-nimbang": dict(ket="Cukup lama membandingkan produk, tapi belum jelas akan membeli.",
                                         nilai="Sedikit", kebiasaan="Biasa saja", produk=25, menit=15, akun=1,
                                         bulan="November", tipe="Pengunjung lama (pernah datang)", weekend=False),
        "Calon pembeli serius": dict(ket="Banyak melihat produk, lama menelusuri, dan membuka halaman yang biasanya dilihat orang sebelum membeli.",
                                     nilai="Banyak", kebiasaan="Menelusuri dengan tenang", produk=55, menit=40, akun=3,
                                     bulan="November", tipe="Pengunjung lama (pernah datang)", weekend=False),
        "Pengunjung baru yang aktif": dict(ket="Baru pertama datang di akhir pekan, tapi aktif menelusuri.",
                                           nilai="Cukup banyak", kebiasaan="Menelusuri dengan tenang", produk=30,
                                           menit=20, akun=1, bulan="November", tipe="Pengunjung baru", weekend=True)}

    st.markdown("##### 1. Pilih contoh pengunjung")
    def atur_ulang():
        # kembalikan isian perilaku pengunjung ke nilai awal contoh yang sedang dipilih (contohnya tidak berganti)
        nama = st.session_state.get("contoh_pengunjung") or "Hanya melihat-lihat"
        c = CONTOH[nama]
        st.session_state[f"pr_{nama}"] = c["produk"]
        st.session_state[f"mn_{nama}"] = c["menit"]
        st.session_state[f"nv_{nama}"] = c["nilai"]
        st.session_state[f"kb_{nama}"] = c["kebiasaan"]
        st.session_state[f"ak_{nama}"] = c["akun"]
        st.session_state[f"bl_{nama}"] = c["bulan"]
        st.session_state[f"tp_{nama}"] = c["tipe"]
        st.session_state[f"we_{nama}"] = c["weekend"]

    pilih = st.segmented_control("Contoh", list(CONTOH), default="Hanya melihat-lihat", key="contoh_pengunjung",
                                 label_visibility="collapsed") or "Hanya melihat-lihat"
    s0 = CONTOH[pilih]
    kt, kb = st.columns([3.2, 1], vertical_alignment="center")
    kt.caption(s0["ket"] + " Kamu bebas mengubah isiannya di bawah.")
    kb.button("Atur ulang", icon=":material/restart_alt:", on_click=atur_ulang, width="stretch",
              help="Kembalikan isian perilaku pengunjung ke pengaturan awal contoh ini.")

    kiri, kanan = st.columns([1, 1.15], gap="large")
    with kiri:
        st.markdown("##### 2. Atur perilaku pengunjung")
        produk = st.slider("Berapa halaman produk yang dibuka?", 0, 200, s0["produk"], 1, key=f"pr_{pilih}",
                           help="Makin banyak produk yang dilihat, biasanya makin besar minat membeli.")
        menit = st.slider("Berapa menit ia melihat-lihat halaman produk?", 0, 90, s0["menit"], 1, key=f"mn_{pilih}")
        nilai = st.select_slider("Seberapa 'bernilai' halaman yang ia buka?", list(NILAI_HALAMAN), value=s0["nilai"],
                                 key=f"nv_{pilih}",
                                 help="Halaman yang biasanya sering dilihat orang tepat sebelum membeli dianggap lebih "
                                      "bernilai. Ini sinyal terkuat di data (disebut PageValues).")
        kebiasaan = st.select_slider("Bagaimana ia meninggalkan situs?", list(KEBIASAAN), value=s0["kebiasaan"],
                                     key=f"kb_{pilih}",
                                     help="'Langsung pergi' = keluar setelah membuka satu halaman. 'Menelusuri dengan "
                                          "tenang' = berpindah-pindah halaman sebelum keluar (disebut BounceRates dan ExitRates).")
        akun = st.slider("Berapa halaman akun (profil, pesanan) yang dibuka?", 0, 15, s0["akun"], 1, key=f"ak_{pilih}")
        st.markdown("##### 3. Kapan dan siapa pengunjungnya?")
        k1, k2 = st.columns(2)
        bulan = k1.selectbox("Bulan kunjungan", list(BULAN_PILIH), index=list(BULAN_PILIH).index(s0["bulan"]),
                             key=f"bl_{pilih}", help="Data hanya memuat Februari sampai Desember (tanpa Januari dan April).")
        tipe = k2.selectbox("Jenis pengunjung", list(TIPE), index=list(TIPE).index(s0["tipe"]), key=f"tp_{pilih}")
        weekend = st.toggle("Datang di akhir pekan", value=s0["weekend"], key=f"we_{pilih}")
        with st.expander("Pengaturan lanjutan (boleh dilewati)"):
            ambang = st.slider("Seberapa yakin model harus sebelum menebak 'membeli'?", 10, 90, 50, 5, key="ambang_yakin",
                               format="%d%%", help="Bawaan 50%. Lebih rendah = model lebih mudah menebak 'membeli' "
                                                   "(pembeli yang terlewat berkurang, tapi salah tebak bertambah).") / 100

    bounce, exit_ = KEBIASAAN[kebiasaan]
    isian = dict(d)
    isian.update({"PageValues": NILAI_HALAMAN[nilai], "ExitRates": exit_, "BounceRates": bounce,
                  "ProductRelated": produk, "ProductRelated_Duration": float(menit * 60), "Administrative": akun,
                  "Month": BULAN_PILIH[bulan], "VisitorType": TIPE[tipe], "Weekend": bool(weekend)})
    baris = siapkan_baris(isian, M["kolom"])
    baris_s = baris.copy()
    baris_s[SCALE_COLS] = M["scaler"].transform(baris[SCALE_COLS])
    p_lr = float(M["lr"].predict_proba(baris_s)[0, 1])
    p_rf = float(M["rf"].predict_proba(baris)[0, 1])

    def tingkat(p):
        return ("sangat kecil" if p < 0.2 else "kecil" if p < 0.4 else "sedang (ragu-ragu)" if p < 0.6
                else "cukup besar" if p < 0.8 else "sangat besar")

    with kanan:
        st.markdown("##### 4. Hasil tebakan model")
        ya_lr, ya_rf = p_lr >= ambang, p_rf >= ambang
        if ya_lr and ya_rf:
            putusan("Kemungkinan besar MEMBELI", "Kedua model sepakat pengunjung ini akan berakhir membeli.", "ya")
        elif not ya_lr and not ya_rf:
            putusan("Kemungkinan besar TIDAK membeli", "Kedua model sepakat pengunjung ini tidak akan membeli.", "tidak")
        else:
            yang_ya = "Logistic Regression" if ya_lr else "Random Forest"
            putusan("Kedua model berbeda pendapat", f"Hanya {yang_ya} yang menebak 'membeli'. Keyakinannya tipis, "
                    "jadi anggap pengunjung ini masih ragu-ragu.", "ragu")
        g1, g2 = st.columns(2)
        for kol, p, nama in [(g1, p_lr, "Logistic Regression"), (g2, p_rf, "Random Forest")]:
            with kol:
                st.plotly_chart(G.gauge(p, ambang, nama), width="stretch")
                st.markdown(f"<div style='text-align:center;margin-top:-10px;color:#4B5563;font-size:.9rem'>"
                            f"Keyakinan akan membeli: <b>{tingkat(p)}</b></div>", unsafe_allow_html=True)
        st.caption(f"Garis tebal pada penunjuk = batas yakin ({idr(ambang * 100, 0)}%). Angka ini adalah skor keyakinan "
                   "model, bukan jaminan atau persentase pasti.")

        kontrib = pd.Series(M["lr"].coef_[0], index=M["kolom"]) * baris_s.iloc[0]
        kontrib = kontrib[kontrib.abs() > 1e-9]
        naik = kontrib[kontrib > 0].sort_values(ascending=False).head(3)
        turun = kontrib[kontrib < 0].sort_values().head(3)
        teks_naik = ", ".join(nama_ramah(c).lower() for c in naik.index) or "tidak ada yang menonjol"
        teks_turun = ", ".join(nama_ramah(c).lower() for c in turun.index) or "tidak ada yang menonjol"
        callout("Mengapa model menebak begitu?",
                f"<b>Menaikkan</b> keyakinan: {teks_naik}.<br><b>Menurunkan</b> keyakinan: {teks_turun}.<br>"
                "<span style='color:#6B7280;font-size:.85rem'>Dihitung dari Logistic Regression, dibandingkan sesi rata-rata.</span>")
        with st.expander("Lihat rincian faktor dan nilai teknis"):
            top = kontrib.reindex(kontrib.abs().sort_values(ascending=False).index).head(6)
            top.index = [nama_ramah(c) for c in top.index]
            st.plotly_chart(G.bar_kontribusi(top), width="stretch")
            st.markdown("**Nilai yang sebenarnya dimasukkan ke model**")
            teknis = pd.DataFrame({"Isian": ["PageValues", "ExitRates", "BounceRates", "ProductRelated",
                                             "ProductRelated_Duration (detik)", "Administrative"],
                                   "Nilai": [NILAI_HALAMAN[nilai], exit_, bounce, produk, menit * 60, akun]})
            st.dataframe(teknis, hide_index=True, width="stretch")
            st.caption("Isian lain (misalnya Region, Browser, dan sistem operasi) diisi dengan nilai yang paling umum di data.")
    callout("Perlu diingat", "Ini alat demonstrasi hasil proyek kuliah, bukan dasar keputusan bisnis. Model dilatih pada satu "
            "dataset dan memiliki keterbatasan: satu kali pembagian data, hyperparameter belum dioptimalkan, dan batas yakin "
            "bawaan 50%.", "awas")

st.divider()
st.markdown(f'<div class="foot">Angka evaluasi di tab Evaluasi Model dan Fitur Penting adalah hasil eksperimen di Google Colab '
            f'(scikit-learn {H["versi_sklearn"]}), sama dengan yang ada di laporan. Sumber data: Sakar & Kastro (2018), '
            f'UCI Machine Learning Repository, DOI 10.24432/C5F88Q, lisensi CC BY 4.0.</div>', unsafe_allow_html=True)
