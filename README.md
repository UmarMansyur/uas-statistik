# UAS Statistik Terapan — Peramalan Konsumsi Listrik Rumah Tangga

Repositori ini memuat kode analisis deret waktu untuk Project UAS Probabilitas dan Statistika. Analisis menggunakan data konsumsi listrik satu rumah tangga dari UCI Machine Learning Repository, mengolahnya menjadi energi harian, lalu membandingkan ARIMA/SARIMA dengan metode naif.

## Isi repositori

Semua kode UAS berada di `hasil_uas/`:

- `persiapan_data.py` — membaca dan memeriksa arsip UCI, menangani data hilang secara kausal, membentuk energi harian, dan mencatat metadata sumber.
- `analisis.py` — eksplorasi, STL, uji ADF/KPSS, estimasi 42 kandidat ARIMA/SARIMA, diagnostik residual, pemilihan model dengan data validasi, serta evaluasi dan peramalan 28 hari.
- `buat_grafik.py` — membuat sembilan grafik dari data dan hasil analisis.
- `jalankan.py` — menjalankan penyiapan data, analisis, dan pembuatan grafik secara berurutan.
- `kemas_lampiran.py` — opsional, mengemas kode dan hasil lokal menjadi arsip lampiran.
- `requirements.txt` — versi dependensi untuk replikasi.

Data mentah, data olahan, metadata hasil pengolahan, prediksi, log, grafik, arsip lampiran, template, serta dokumen laporan tidak disertakan dalam versi terbaru repositori. Berkas hasil proses dibuat kembali ketika kode dijalankan.

## Menjalankan analisis

Lingkungan analisis semula menggunakan Python 3.10.0. Jalankan perintah berikut dari folder utama repositori:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r hasil_uas/requirements.txt
mkdir -p hasil_uas/data
```

Unduh arsip dataset dari [halaman resmi UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). Simpan arsip ZIP tanpa mengekstraknya pada lokasi berikut:

```text
hasil_uas/data/individual+household+electric+power+consumption.zip
```

Pastikan arsip tersebut berisi `household_power_consumption.txt`. Skrip penyiapan membaca arsip lokal; unduhan dilakukan secara manual. Setelah arsip tersedia, jalankan:

```bash
python hasil_uas/jalankan.py
```

Proses menghasilkan:

- `hasil_uas/data/` — CSV energi harian dan `provenance.json` yang mencatat sumber, aturan pengolahan, dan hash berkas.
- `hasil_uas/output/` — statistik, hasil pengujian, seleksi model, parameter, evaluasi, prediksi, dan log.
- `hasil_uas/gambar/` — grafik PNG dan PDF.

Folder hasil tersebut diabaikan oleh Git. Pembuatan grafik menggunakan font Tahoma; pasang font tersebut jika ingin tampilan yang sama dengan grafik laporan.

Jika membutuhkan lampiran untuk dikumpulkan secara terpisah, jalankan setelah analisis selesai:

```bash
python hasil_uas/kemas_lampiran.py
```

Arsip lampiran yang dihasilkan juga diabaikan oleh Git.

## Rancangan evaluasi

Seri analisis terdiri atas 1.440 hari, dari 17 Desember 2006 sampai 25 November 2010. Pembagian mengikuti urutan waktu: 1.384 hari latih, 28 hari validasi, dan 28 hari uji. Pemilihan model menggunakan latih dan validasi; data uji dipakai untuk evaluasi setelah spesifikasi dipilih. Pembanding mencakup naif nilai terakhir, naif mingguan, dan naif lag tetap 365 hari.

Model yang dilaporkan pada analisis awal adalah ARIMA(1,0,1), dengan RMSE uji sekitar 6,573 kWh, MAE 5,228 kWh, dan MAPE 18,127%. Residual belum memenuhi pemeriksaan white noise pada lag yang diuji, sehingga model diperlakukan sebagai model eksploratif. Angka akurasi tersebut tidak membuktikan kelayakan untuk penggunaan operasional.

## Sumber dan atribusi data

Georges Hebrail dan Alice Berard — *Individual Household Electric Power Consumption*, UCI Machine Learning Repository. [DOI: 10.24432/C58K54](https://doi.org/10.24432/C58K54). Lisensi dataset: CC BY 4.0. Data historis berasal dari satu rumah tangga di Sceaux, Prancis; data bukan hasil pengukuran primer penulis kode.
