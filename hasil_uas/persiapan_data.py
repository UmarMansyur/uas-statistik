"""Audit arsip lokal UCI dan bangun deret energi harian tanpa informasi masa depan."""

from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARCHIVE = DATA / "individual+household+electric+power+consumption.zip"
SOURCE = "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption"


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        raw_bytes = archive.read("household_power_consumption.txt")
        with archive.open("household_power_consumption.txt") as stream:
            raw = pd.read_csv(
                stream,
                sep=";",
                na_values=["?"],
                usecols=["Date", "Time", "Global_active_power"],
            )
    dates = pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H:%M:%S")
    power = pd.Series(
        raw.Global_active_power.to_numpy(),
        index=pd.DatetimeIndex(dates),
        name="daya_kw",
    )
    if not power.index.is_unique or not power.index.is_monotonic_increasing:
        raise ValueError("Timestamp duplikat atau tidak berurutan.")
    if not (power.index.to_series().diff().dropna() == pd.Timedelta(minutes=1)).all():
        raise ValueError("Interval pengamatan tidak konsisten satu menit.")
    if (power.dropna() < 0).any() or not np.isfinite(power.dropna()).all():
        raise ValueError("Daya negatif atau tidak hingga ditemukan.")

    filled = power.ffill(limit=5)
    daily = pd.DataFrame(
        {
            "menit_tercatat": power.resample("D").size(),
            "menit_valid_asli": power.resample("D").count(),
            "menit_diisi": (power.isna() & filled.notna()).resample("D").sum(),
            "energi_sebelum_imputasi_harian": filled.resample("D").sum(min_count=1440)
            / 60,
        }
    )
    daily.index.name = "tanggal"

    partial = daily[daily.menit_tercatat != 1440]
    daily = daily[daily.menit_tercatat == 1440].copy()
    daily["imputasi_harian"] = daily.energi_sebelum_imputasi_harian.isna()
    energy = daily.energi_sebelum_imputasi_harian.copy()
    for i in range(len(energy)):
        if pd.isna(energy.iloc[i]):
            if i < 7:
                raise ValueError("Tidak ada riwayat minggu sebelumnya untuk imputasi.")
            energy.iloc[i] = energy.iloc[i - 7]
    daily["energi_kwh"] = energy
    daily["partisi"] = "latih"
    daily.loc[daily.index[-56:-28], "partisi"] = "validasi"
    daily.loc[daily.index[-28:], "partisi"] = "uji"
    daily.to_csv(DATA / "konsumsi_listrik_harian.csv")
    provenance = {
        "sumber": SOURCE,
        "doi": "10.24432/C58K54",
        "lisensi": "CC BY 4.0",
        "tanggal_verifikasi_metadata": "2026-12-14",
        "arsip": ARCHIVE.name,
        "sha256_arsip": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "sha256_txt": hashlib.sha256(raw_bytes).hexdigest(),
        "n_mentah": len(power),
        "awal_mentah": str(power.index[0]),
        "akhir_mentah": str(power.index[-1]),
        "nilai_daya_hilang": int(power.isna().sum()),
        "timestamp_duplikat": 0,
        "interval_menit": 1,
        "hari_parsial_dikeluarkan": [str(x.date()) for x in partial.index],
        "n_harian": len(daily),
        "hari_imputasi": int(daily.imputasi_harian.sum()),
        "menit_imputasi_dalam_hari_analisis": int(daily.menit_diisi.sum()),
        "awal_harian": str(daily.index[0]),
        "akhir_harian": str(daily.index[-1]),
        "aturan": "ffill menit limit=5; sum kW/60 jika 1440 menit tersedia; hari tersisa memakai energi t-7 secara kausal",
        "partisi": {
            k: {
                "n": len(v),
                "awal": str(v.index[0].date()),
                "akhir": str(v.index[-1].date()),
                "hari_imputasi": int(v.imputasi_harian.sum()),
                "menit_imputasi": int(v.menit_diisi.sum()),
            }
            for k, v in daily.groupby("partisi")
        },
        "sha256_csv": hashlib.sha256(
            (DATA / "konsumsi_listrik_harian.csv").read_bytes()
        ).hexdigest(),
    }
    (DATA / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
