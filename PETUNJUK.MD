# Petunjuk Dashboard: Prediksi Pembelian Pengunjung Toko Online

Proyek Machine Learning oleh Aisyah Putri Rahayu (2455301016), 3 TI C, Politeknik Caltex Riau.

## Apa ini?

Dashboard ini adalah halaman web yang menampilkan hasil proyek Machine Learning. Pertanyaan yang dijawab proyek ini:
**dari perilaku seorang pengunjung toko online, bisakah kita menebak apakah ia akan membeli?**

Setiap kali seseorang membuka toko online, itu disebut satu **sesi kunjungan**. Komputer (disebut **model**) belajar dari
ribuan sesi lama, lalu diuji menebak sesi yang belum pernah ia lihat. Dashboard ini memperlihatkan seperti apa datanya,
seberapa pintar tebakannya, dan memungkinkan kamu mencoba sendiri.

## Isi dashboard (5 tab)

| Tab | Isinya | Kapan dibuka |
|---|---|---|
| **Ringkasan** | Gambaran proyek, angka penting, dan hasil utama | Mulai dari sini |
| **Eksplorasi Data** | Seperti apa datanya: berapa persen yang membeli, bulan yang ramai, perbedaan pembeli dan bukan pembeli | Ingin mengenal datanya |
| **Evaluasi Model** | Seberapa pintar kedua model menebak, dibandingkan tebakan asal-asalan | Ingin tahu kualitas model |
| **Fitur Penting** | Perilaku apa yang paling menentukan seseorang membeli | Ingin tahu faktor terkuat |
| **Coba Prediksi** | Pilih contoh pengunjung, lalu lihat tebakan model | Ingin mencoba langsung |

## Cara memakai tab "Coba Prediksi"

1. **Pilih contoh pengunjung** (misalnya "Hanya melihat-lihat" atau "Calon pembeli serius").
2. **Ubah perilakunya** kalau mau: jumlah halaman produk, lama melihat-lihat, jenis pengunjung, dan sebagainya.
3. **Baca hasilnya** di sebelah kanan: model menjawab "Kemungkinan besar MEMBELI", "Kemungkinan besar TIDAK membeli",
   atau "Kedua model berbeda pendapat". Di bawahnya ada alasan singkat mengapa model menebak begitu.

Catatan: hasilnya adalah **tebakan berdasarkan pola data**, bukan kepastian. Tab ini hanya untuk demonstrasi proyek kuliah.

## Menjalankan dashboard di komputer sendiri

Kamu membutuhkan Python yang sudah terpasang.

1. Buka **PowerShell** di folder ini (klik kanan di dalam folder sambil menahan Shift, pilih "Open PowerShell window here").
2. Pasang paket yang dibutuhkan (cukup sekali):

   ```
   pip install -r requirements.txt
   ```
3. Jalankan dashboard:

   ```
   python -m streamlit run app.py
   ```
4. Buka alamat yang muncul di terminal (biasanya http://localhost:8501). Browser biasanya terbuka sendiri.
   Jangan tutup jendela terminal selama dashboard dipakai.

### Kalau ada kendala

- **Diminta mengisi email saat pertama kali jalan:** kosongkan saja, tekan Enter. Pertanyaan ini hanya muncul sekali.
- **`pip` gagal membangun paket (muncul kata "meson" atau "compiler"):** jalankan
  `python -m pip install --only-binary :all: -r requirements.txt`. Kalau masih gagal, pakai Python 3.12 atau 3.13.
- **"streamlit is not recognized":** gunakan `python -m streamlit run app.py` (jangan hanya `streamlit run`).
- **Tab "Coba Prediksi" terasa lambat saat pertama dibuka:** wajar, model dilatih sekitar 10 detik. Setelah itu cepat.

## Isi folder

- `app.py`: tampilan dashboard
- `tampilan.py` dan `grafik.py`: warna, gaya halaman, dan grafik interaktif
- `core.py`: pengolahan data dan model (sama dengan notebook proyek)
- `hasil_eksperimen.json`: angka evaluasi dari Google Colab (sama dengan laporan)
- `online_shoppers_intention.csv`: dataset
- `buat_hasil.py`: skrip pembuat `hasil_eksperimen.json` (tidak perlu dijalankan lagi)
- `requirements.txt`: daftar paket Python yang dibutuhkan
- `.streamlit/config.toml`: pengaturan tema warna

## Menaruh di internet (opsional)

Unggah isi folder ke repositori GitHub, lalu di share.streamlit.io pilih repositori itu dengan berkas utama `app.py`.

## Sumber data

Sakar & Kastro (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository,
DOI 10.24432/C5F88Q, lisensi CC BY 4.0.
