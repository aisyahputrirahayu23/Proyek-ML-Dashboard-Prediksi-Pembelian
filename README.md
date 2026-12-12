# Dashboard Prediksi Pembelian Pengunjung Toko Online

Proyek Machine Learning, Aisyah Putri Rahayu (2455301016), 3 TI C, Politeknik Caltex Riau.

## Menjalankan di komputer sendiri
1. Buka terminal (PowerShell) di folder ini.
2. Jalankan:
   pip install -r requirements.txt
   python -m streamlit run app.py
3. Buka alamat yang muncul (biasanya http://localhost:8501).

Jika pip gagal membangun paket (muncul "meson" atau "compiler"), jalankan:
   python -m pip install --only-binary :all: -r requirements.txt
Jika masih gagal, pakai Python 3.12 atau 3.13.

## Isi folder
- app.py: tampilan dashboard (5 tab: Ringkasan, Eksplorasi Data, Evaluasi Model, Fitur Penting, Coba Prediksi)
- tampilan.py dan grafik.py: warna, gaya, dan grafik interaktif (Plotly). Warna tema ada di baris pertama tampilan.py dan di .streamlit/config.toml
- core.py: pengolahan data dan model (sama dengan notebook)
- hasil_eksperimen.json: angka evaluasi dari Google Colab (sama dengan laporan)
- online_shoppers_intention.csv: dataset
- buat_hasil.py: skrip yang membuat hasil_eksperimen.json (tidak perlu dijalankan lagi)

Tab "Coba Prediksi" melatih model di komputer sendiri sekitar 10 detik saat pertama dibuka.

## Menaruh online (opsional): Streamlit Community Cloud
Unggah isi folder ke repositori GitHub, lalu di share.streamlit.io pilih repositori itu dengan berkas utama app.py.

Sumber data: Sakar & Kastro (2018), UCI Machine Learning Repository, DOI 10.24432/C5F88Q, CC BY 4.0.
