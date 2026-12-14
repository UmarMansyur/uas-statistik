# UAS Statistik Terapan — Deret Waktu Konsumsi Listrik Rumah Tangga

Fokus repo ini: **hasil UAS saja** (`hasil_uas/`).
Folder `laporan_uas/` sengaja **tidak** di-push (diblokir via `.gitignore`).

## Isi `hasil_uas/`

- `persiapan_data.py` — unduh/verifikasi arsip UCI → agregasi harian (`data/konsumsi_listrik_harian.csv`, 1440 hari, 2006-12-17 s.d. 2010-11-25) + `data/provenance.json`
- `analisis.py` — eksplorasi, uji stasioneritas, dekomposisi STL, seleksi model, peramalan 28 hari, evaluasi (uji/validasi + baseline naif)
- `buat_grafik.py` — 9 grafik (`gambar/*.png` + `gambar/*.pdf`)
- `jalankan.py` — orkestrasi `persiapan_data → analisis → buat_grafik`
- `kemas_lampiran.py` — pembuat lampiran zip (output zip-nya di-ignore, tidak di-push)
- `data/konsumsi_listrik_harian.csv` + `data/provenance.json` — data olahan + provenance (arsip mentah `*.zip` 20 MB tidak di-push)
- `output/` — metrik, prediksi, ringkasan model (`hasil.json`, `ringkasan_model.txt`, dsb.)
- `gambar/` — 9 grafik PNG + PDF

## Cara jalan

```bash
cd hasil_uas
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python jalankan.py
```

## Hasil utama

- Model: **ARIMA(1,0,1)**, n latih 1384 hari, uji 28 hari (2010-10-29 s.d. 2010-11-25)
- Uji: MAE 5,23 · RMSE 6,57 · MAPE 18,13% · bias 3,16 (lebih baik dari baseline naif, naif mingguan, naif tahunan)
- Coverage interval 95%: 0,96 (lebar rerata ±34,58 kWh)
- Pola: mingguan kuat (ACF lag-7 ≈ 0,56), puncak Sabtu, minimum Kamis

Detail: `hasil_uas/output/hasil.json`, `hasil_uas/output/ringkasan_model.txt`.

## Sumber data

UCI ML Repository — Individual Household Electric Power Consumption (DOI: 10.24432/C58K54, CC BY 4.0).
Arsip mentah tidak ikut repo; SHA tercatat di `hasil_uas/data/provenance.json`.
