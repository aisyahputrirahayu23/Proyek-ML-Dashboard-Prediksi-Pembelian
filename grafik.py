"""Pembuat grafik Plotly untuk dashboard (semua mengembalikan objek figure)."""
import numpy as np
import plotly.graph_objects as go

from tampilan import UTAMA, UTAMA_MUDA, ORANYE, ORANYE_MUDA, idr

TEKS = "#1F2937"
FITUR_BARU = {"TotalPages", "TotalDuration", "AvgDurationPerPage"}


def _dasar(fig, tinggi=360, judul=None, legenda=True):
    fig.update_layout(
        template="plotly_white", height=tinggi, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=13, color=TEKS),
        margin=dict(l=10, r=10, t=58 if judul else 18, b=10),
        title=dict(text=judul, x=0, xanchor="left", font=dict(size=16, color=UTAMA)) if judul else None,
        showlegend=legenda, legend=dict(orientation="h", y=-0.2, x=0),
        hoverlabel=dict(font_size=13))
    return fig


def bar_kelas(hitung):
    n = int(hitung.sum())
    nilai = [int(hitung[False]), int(hitung[True])]
    fig = go.Figure(go.Bar(
        x=["Tidak membeli", "Membeli"], y=nilai, marker_color=[UTAMA_MUDA, ORANYE],
        text=[f"{idr(v, 0)}<br>({idr(v / n * 100)}%)" for v in nilai], textposition="outside",
        hovertemplate="%{x}: %{y:,} sesi<extra></extra>"))
    fig.update_yaxes(title="Jumlah sesi", range=[0, max(nilai) * 1.2])
    return _dasar(fig, 380, "Distribusi kelas target (Revenue)", legenda=False)


def bar_persen(g, judul, warna, rata, tinggi=360):
    """g: DataFrame (Jumlah sesi, Sesi membeli, % membeli)."""
    fig = go.Figure(go.Bar(
        x=[str(i) for i in g.index], y=g["% membeli"], marker_color=warna,
        text=[idr(v) for v in g["% membeli"]], textposition="outside",
        customdata=np.c_[g["Jumlah sesi"], g["Sesi membeli"]],
        hovertemplate="<b>%{x}</b><br>%{y:.1f}% bertransaksi<br>%{customdata[1]:,} dari %{customdata[0]:,} sesi<extra></extra>"))
    fig.add_hline(y=rata, line_dash="dash", line_color="#6B7280",
                  annotation_text=f"rata-rata {idr(rata)}%", annotation_position="top right",
                  annotation_font_color="#6B7280")
    fig.update_yaxes(title="% sesi bertransaksi", range=[0, g["% membeli"].max() * 1.3])
    fig.update_xaxes(type="category")
    return _dasar(fig, tinggi, judul, legenda=False)


def hist_dua_kelas(d, kolom, target="Revenue", judul=None):
    fig = go.Figure()
    for nilai, nama, warna in [(False, "Tidak membeli", UTAMA_MUDA), (True, "Membeli", ORANYE)]:
        fig.add_trace(go.Histogram(x=d.loc[d[target] == nilai, kolom], name=nama, histnorm="percent",
                                   nbinsx=40, marker_color=warna, opacity=0.62,
                                   hovertemplate="%{x}<br>%{y:.1f}% sesi<extra>" + nama + "</extra>"))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=kolom)
    fig.update_yaxes(title="% sesi dalam kelompoknya")
    return _dasar(fig, 400, judul or f"Sebaran {kolom} menurut Revenue")


def heatmap_korelasi(kor):
    nama = list(kor.columns)
    fig = go.Figure(go.Heatmap(
        z=kor.values, x=nama, y=nama, zmid=0, colorscale="RdBu_r",
        text=[[idr(v, 2) for v in baris] for baris in kor.values], texttemplate="%{text}",
        textfont=dict(size=11), hovertemplate="%{y} dan %{x}<br>r = %{z:.2f}<extra></extra>",
        colorbar=dict(thickness=14, len=0.9)))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig.update_xaxes(tickangle=-45, constrain="domain")
    fig.update_yaxes(constrain="domain")
    return _dasar(fig, 640, "Heatmap korelasi", legenda=False)


def bar_korelasi_target(seri):
    seri = seri.sort_values()
    fig = go.Figure(go.Bar(
        x=seri.values, y=seri.index, orientation="h",
        marker_color=[UTAMA if v > 0 else ORANYE for v in seri.values],
        text=[idr(v, 2) for v in seri.values], textposition="outside",
        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[min(seri.min() * 1.4, -0.05), seri.max() * 1.25], zeroline=True)
    return _dasar(fig, 400, "Korelasi tiap fitur dengan Revenue", legenda=False)


def bar_metrik(H):
    kunci = [("base", "Baseline"), ("lr", "Logistic Regression"), ("rf", "Random Forest")]
    metrik = [("Accuracy", UTAMA_MUDA), ("Precision", UTAMA), ("Recall", ORANYE), ("F1-score", "#8A6238")]
    fig = go.Figure()
    for m, w in metrik:
        v = [H["hasil"][k][m] for k, _ in kunci]
        fig.add_trace(go.Bar(name=m, x=[n for _, n in kunci], y=v, marker_color=w,
                             text=[idr(x, 2) for x in v], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.12], title="Nilai (0 sampai 1)")
    return _dasar(fig, 400, "Perbandingan metrik pada data uji")


def kurva_roc(H):
    fig = go.Figure()
    for k, nama, w in [("lr", "Logistic Regression", UTAMA), ("rf", "Random Forest", ORANYE)]:
        r = H["roc"][k]
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", line=dict(color=w, width=3),
                                 name=f"{nama} (AUC {idr(H['hasil'][k]['ROC-AUC'], 3)})",
                                 hovertemplate="Salah tebak membeli: %{x:.2f}<br>Pembeli terdeteksi: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#9CA3AF", dash="dash"),
                             name="Menebak acak (AUC 0,5)"))
    fig.update_xaxes(title="Salah tebak membeli (False Positive Rate)", range=[0, 1])
    fig.update_yaxes(title="Pembeli terdeteksi (True Positive Rate)", range=[0, 1.02])
    return _dasar(fig, 400, "Kurva ROC")


def matriks_kebingungan(cm, judul):
    cm = np.array(cm)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    teks = [[f"<b>{idr(cm[i, j], 0)}</b><br>({idr(pct[i, j])}%)" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=pct, x=["Tidak membeli", "Membeli"], y=["Tidak membeli", "Membeli"], text=teks,
        texttemplate="%{text}", textfont=dict(size=15), colorscale="Greens", zmin=0, zmax=100, showscale=False,
        hovertemplate="Kenyataan: %{y}<br>Tebakan: %{x}<br>%{z:.1f}% dari kenyataan itu<extra></extra>",
        xgap=3, ygap=3))
    fig.update_yaxes(autorange="reversed", title="Kenyataan")
    fig.update_xaxes(title="Tebakan model", side="bottom")
    return _dasar(fig, 380, judul, legenda=False)


def bar_class_weight(H):
    konf = [("lr0", "LR tanpa class weight", UTAMA_MUDA), ("lr", "LR dengan class weight", UTAMA),
            ("rf0", "RF tanpa class weight", ORANYE_MUDA), ("rf", "RF dengan class weight", ORANYE)]
    fig = go.Figure()
    for k, nama, w in konf:
        v = [H["hasil"][k][m] for m in ("Precision", "Recall", "F1-score")]
        fig.add_trace(go.Bar(name=nama, x=["Precision", "Recall", "F1-score"], y=v, marker_color=w,
                             text=[idr(x, 2) for x in v], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.12])
    return _dasar(fig, 400, "Pengaruh class weight")


def bar_importance(imp):
    imp = imp.sort_values()
    warna = [ORANYE if f in FITUR_BARU else UTAMA for f in imp.index]
    fig = go.Figure(go.Bar(
        x=imp.values, y=imp.index, orientation="h", marker_color=warna,
        text=[idr(v, 3) for v in imp.values], textposition="outside",
        showlegend=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(range=[0, imp.max() * 1.18], title="Tingkat kepentingan")
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=UTAMA, name="Fitur asli"))
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=ORANYE, name="Fitur baru (feature engineering)"))
    return _dasar(fig, 440, "10 fitur terpenting (Random Forest)")


def bar_koef(koef):
    koef = koef.sort_values()
    fig = go.Figure(go.Bar(
        x=koef.values, y=koef.index, orientation="h",
        marker_color=[UTAMA if v > 0 else ORANYE for v in koef.values],
        text=[idr(v, 2) for v in koef.values], textposition="outside",
        customdata=np.exp(koef.values),
        hovertemplate="%{y}<br>koefisien %{x:.3f}<br>odds ratio %{customdata:.2f}<extra></extra>"))
    fig.update_xaxes(range=[min(koef.min() * 1.3, -0.3), koef.max() * 1.2], zeroline=True,
                     title="Koefisien (matcha naik, karamel turun)")
    return _dasar(fig, 440, "10 koefisien terbesar (Logistic Regression)", legenda=False)


def gauge(peluang, ambang, judul):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=peluang * 100, number=dict(suffix="%", valueformat=".1f", font=dict(size=44)),
        title=dict(text=judul, font=dict(size=16, color=TEKS)),
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=UTAMA, thickness=0.28),
                   bgcolor="white", borderwidth=0,
                   steps=[dict(range=[0, ambang * 100], color="#E4EBD3"),
                          dict(range=[ambang * 100, 100], color="#F1E3CC")],
                   threshold=dict(line=dict(color="#8A6238", width=4), thickness=0.85, value=ambang * 100))))
    fig.update_layout(template="plotly_white", height=270, margin=dict(l=40, r=40, t=60, b=10),
                      paper_bgcolor="white", font=dict(family="Segoe UI, Inter, Arial, sans-serif"))
    return fig


def bar_kontribusi(seri):
    seri = seri.sort_values()
    fig = go.Figure(go.Bar(
        x=seri.values, y=seri.index, orientation="h",
        marker_color=[UTAMA if v > 0 else ORANYE for v in seri.values],
        text=[("+" if v > 0 else "") + idr(v, 2) for v in seri.values], textposition="outside",
        hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    lebar = max(abs(seri.min()), abs(seri.max())) * 1.35
    fig.update_xaxes(range=[-lebar, lebar], zeroline=True, title="Pengaruh pada skor model (matcha naik, karamel turun)")
    return _dasar(fig, 330, "Faktor yang paling memengaruhi (Logistic Regression)", legenda=False)
