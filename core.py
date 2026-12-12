"""Pengolahan data dan model (sama dengan notebook Proyek_ML_Final.ipynb), tanpa Streamlit."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

TARGET = "Revenue"
NUM_COLS = ["Administrative", "Administrative_Duration", "Informational",
            "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
            "BounceRates", "ExitRates", "PageValues", "SpecialDay"]
CAT_COLS = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType",
            "VisitorType", "Weekend"]
NEW_COLS = ["TotalPages", "TotalDuration", "AvgDurationPerPage"]
SCALE_COLS = NUM_COLS + NEW_COLS

KAMUS = {
    "Administrative": ("Aktivitas halaman", "Jumlah halaman akun/administrasi yang dibuka"),
    "Administrative_Duration": ("Aktivitas halaman", "Total waktu (detik) di halaman administrasi"),
    "Informational": ("Aktivitas halaman", "Jumlah halaman informasi (profil toko, kontak) yang dibuka"),
    "Informational_Duration": ("Aktivitas halaman", "Total waktu (detik) di halaman informasi"),
    "ProductRelated": ("Aktivitas halaman", "Jumlah halaman produk yang dibuka"),
    "ProductRelated_Duration": ("Aktivitas halaman", "Total waktu (detik) di halaman produk"),
    "BounceRates": ("Metrik web", "Rata-rata persen pengunjung yang langsung pergi setelah membuka satu halaman"),
    "ExitRates": ("Metrik web", "Rata-rata persen halaman yang menjadi halaman terakhir sebelum pengunjung keluar"),
    "PageValues": ("Metrik web", "Rata-rata nilai halaman yang dilihat sebelum transaksi (makin tinggi, makin dekat ke pembelian)"),
    "SpecialDay": ("Waktu kunjungan", "Kedekatan tanggal kunjungan dengan hari khusus (0 sampai 1)"),
    "Month": ("Waktu kunjungan", "Bulan kunjungan"),
    "OperatingSystems": ("Pengunjung", "Kode sistem operasi (angka ini kategori, bukan ukuran)"),
    "Browser": ("Pengunjung", "Kode browser (kategori)"),
    "Region": ("Pengunjung", "Kode wilayah (kategori)"),
    "TrafficType": ("Pengunjung", "Kode sumber trafik, misalnya iklan atau pencarian (kategori)"),
    "VisitorType": ("Pengunjung", "Pengunjung baru, pengunjung kembali, atau lainnya"),
    "Weekend": ("Waktu kunjungan", "Apakah kunjungan terjadi di akhir pekan"),
    "Revenue": ("TARGET", "Apakah sesi berakhir dengan transaksi (True/False)"),
    "TotalPages": ("Fitur baru", "Total halaman yang dibuka dalam satu sesi (Administrative + Informational + ProductRelated)"),
    "TotalDuration": ("Fitur baru", "Total waktu (detik) dalam satu sesi (jumlah ketiga durasi)"),
    "AvgDurationPerPage": ("Fitur baru", "Rata-rata waktu di setiap halaman (TotalDuration / TotalPages)")}


def tambah_fitur(d):
    d = d.copy()
    d["TotalPages"] = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    d["TotalDuration"] = (d["Administrative_Duration"] + d["Informational_Duration"]
                          + d["ProductRelated_Duration"])
    d["AvgDurationPerPage"] = np.where(d["TotalPages"] > 0,
                                       d["TotalDuration"] / d["TotalPages"], 0)
    return d


def siapkan_data(bersih):
    """Fitur baru, konversi target, one-hot, split 80:20 stratified, standardisasi, class weight."""
    data = tambah_fitur(bersih)
    y = data[TARGET].astype(int)
    X = pd.get_dummies(data.drop(columns=[TARGET]), columns=CAT_COLS, drop_first=True, dtype=int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_s, X_te_s = X_tr.copy(), X_te.copy()
    X_tr_s[SCALE_COLS] = scaler.fit_transform(X_tr[SCALE_COLS])
    X_te_s[SCALE_COLS] = scaler.transform(X_te[SCALE_COLS])
    b = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
    return {"X_tr": X_tr, "X_te": X_te, "X_tr_s": X_tr_s, "X_te_s": X_te_s,
            "y_tr": y_tr, "y_te": y_te, "scaler": scaler, "cw": {0: b[0], 1: b[1]},
            "kolom": list(X.columns)}


def latih_utama(S):
    lr = LogisticRegression(class_weight=S["cw"], max_iter=1000, random_state=42).fit(S["X_tr_s"], S["y_tr"])
    rf = RandomForestClassifier(n_estimators=300, class_weight=S["cw"], random_state=42,
                                n_jobs=-1).fit(S["X_tr"], S["y_tr"])
    return lr, rf


def nilai_umum(bersih):
    d = {c: float(bersih[c].median()) for c in NUM_COLS}
    for c in CAT_COLS:
        d[c] = bersih[c].mode()[0]
    return d


def siapkan_baris(isian, kolom):
    baris = tambah_fitur(pd.DataFrame([isian]))
    nilai = {c: 0 for c in kolom}
    for c in NUM_COLS + NEW_COLS:
        nilai[c] = float(baris.loc[0, c])
    for c in CAT_COLS:
        nama = f"{c}_{baris.loc[0, c]}"
        if nama in nilai:
            nilai[nama] = 1
    return pd.DataFrame([nilai])[kolom]


def eksperimen_lengkap(bersih):
    """Dipakai sekali untuk menyimpan hasil eksperimen ke hasil_eksperimen.json."""
    S = siapkan_data(bersih)
    lr, rf = latih_utama(S)
    base = DummyClassifier(strategy="most_frequent").fit(S["X_tr"], S["y_tr"])
    lr0 = LogisticRegression(max_iter=1000, random_state=42).fit(S["X_tr_s"], S["y_tr"])
    rf0 = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(S["X_tr"], S["y_tr"])
    y = S["y_te"]
    hasil, cms = {}, {}
    for k, (nama, m, X) in {"base": ("Baseline (mayoritas)", base, S["X_te"]),
                            "lr": ("Logistic Regression", lr, S["X_te_s"]),
                            "rf": ("Random Forest", rf, S["X_te"]),
                            "lr0": ("Logistic Regression (tanpa class weight)", lr0, S["X_te_s"]),
                            "rf0": ("Random Forest (tanpa class weight)", rf0, S["X_te"])}.items():
        p = m.predict(X)
        auc = roc_auc_score(y, m.predict_proba(X)[:, 1]) if k != "base" else 0.5
        hasil[k] = {"Model": nama, "Accuracy": accuracy_score(y, p),
                    "Precision": precision_score(y, p, zero_division=0),
                    "Recall": recall_score(y, p, zero_division=0),
                    "F1-score": f1_score(y, p, zero_division=0), "ROC-AUC": auc}
        cms[k] = confusion_matrix(y, p).tolist()
    roc = {}
    for k, m, X in [("lr", lr, S["X_te_s"]), ("rf", rf, S["X_te"])]:
        f, t, _ = roc_curve(y, m.predict_proba(X)[:, 1])
        roc[k] = {"fpr": [round(float(v), 4) for v in f], "tpr": [round(float(v), 4) for v in t]}
    imp = pd.Series(rf.feature_importances_, index=S["kolom"]).sort_values(ascending=False).head(10)
    koef = pd.Series(lr.coef_[0], index=S["kolom"])
    koef = koef.reindex(koef.abs().sort_values(ascending=False).index).head(10)
    return {"hasil": hasil, "cm": cms, "roc": roc, "importance": imp.to_dict(), "koef": koef.to_dict(),
            "ukuran": [len(S["X_tr"]), len(S["X_te"])],
            "cw": {str(k): float(v) for k, v in S["cw"].items()}}


BULAN_ID = {"Feb": "Februari", "Mar": "Maret", "May": "Mei", "June": "Juni", "Jul": "Juli", "Aug": "Agustus",
            "Sep": "September", "Oct": "Oktober", "Nov": "November", "Dec": "Desember"}
NAMA_RAMAH = {
    "PageValues": "Nilai halaman yang dibuka", "ExitRates": "Kebiasaan keluar dari halaman",
    "BounceRates": "Langsung pergi setelah satu halaman", "ProductRelated": "Jumlah halaman produk",
    "ProductRelated_Duration": "Lama di halaman produk", "Administrative": "Jumlah halaman akun",
    "Administrative_Duration": "Lama di halaman akun", "Informational": "Jumlah halaman informasi",
    "Informational_Duration": "Lama di halaman informasi", "SpecialDay": "Dekat hari khusus",
    "TotalPages": "Total halaman yang dibuka", "TotalDuration": "Total lama di situs",
    "AvgDurationPerPage": "Rata-rata lama per halaman", "Weekend_True": "Kunjungan akhir pekan",
    "VisitorType_Other": "Pengunjung tipe lainnya", "VisitorType_Returning_Visitor": "Pengunjung lama"}


def nama_ramah(kolom):
    """Nama fitur dalam bahasa sehari-hari (untuk tampilan dashboard)."""
    if kolom in NAMA_RAMAH:
        return NAMA_RAMAH[kolom]
    if kolom.startswith("Month_"):
        return "Bulan " + BULAN_ID.get(kolom[6:], kolom[6:])
    return kolom.replace("_", " ")
