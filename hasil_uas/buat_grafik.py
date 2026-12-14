"""Membuat grafik artikel dari output analisis.py."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
FIG = ROOT / "gambar"


def save(fig, name):
    fig.tight_layout(pad=0.8)
    fig.savefig(FIG / (name + ".png"), dpi=300)
    fig.savefig(FIG / (name + ".pdf"))
    plt.close(fig)


def dates(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
    ax.grid(axis="y", alpha=0.2)


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Tahoma",
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1,
            "savefig.dpi": 300,
        }
    )
    df = pd.read_csv(ROOT / "data/konsumsi_listrik_harian.csv", parse_dates=["tanggal"])
    y = pd.Series(
        df.energi_kwh.to_numpy(), index=pd.DatetimeIndex(df.tanggal, freq="D")
    )
    H = json.loads((OUT / "hasil.json").read_text())
    tr = y.iloc[: H["n_latih"]]
    C = "#234c69"
    O = "#c46b32"

    fig, ax = plt.subplots(figsize=(2.7, 3.5))
    ax.set_axis_off()
    labels = [
        "UCI: 2.075.259 nilai per menit\nDaya aktif (kW)",
        "Audit dan imputasi kausal\nAgregasi 1.440 hari (kWh)",
        "Latih 1.384 | Validasi 28 | Uji 28",
        "STL periode 7, ADF/KPSS\nACF/PACF hanya latih",
        "ARIMA / SARIMA\nDiagnostik + RMSE validasi",
        "Kunci orde; refit 1.412 hari\nEvaluasi uji 28 hari",
        "Refit seluruh 1.440 hari\nRamalan 28 hari berikutnya",
    ]
    for i, label in enumerate(labels):
        yy = 0.96 - i * 0.145
        ax.text(
            0.5,
            yy,
            label,
            ha="center",
            va="center",
            transform=ax.transAxes,
            bbox={"boxstyle": "round,pad=.5", "facecolor": "#f0f4f7", "edgecolor": C},
            fontsize=6.5,
        )
        if i < len(labels) - 1:
            ax.annotate(
                "",
                xy=(0.5, yy - 0.105),
                xytext=(0.5, yy - 0.045),
                xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "color": C},
            )
    save(fig, "01_alur")
    fig, ax = plt.subplots(figsize=(2.7, 2.2))
    ax.plot(y.index, y, color=C, lw=0.5)
    ax.axvline(y.index[H["n_latih"]], color=O, ls="--", lw=0.8)
    ax.axvspan(y.index[H["n_refit"]], y.index[-1], alpha=0.18, color=O)
    ax.set(ylabel="Energi (kWh/hari)", xlabel="Tanggal")
    dates(ax)
    save(fig, "02_deret")
    fig, ax = plt.subplots(figsize=(2.7, 2.1))
    profile = tr.groupby(tr.index.dayofweek).mean()
    ax.plot(profile.index, profile.values, color=C, marker="o", ms=2)
    ax.set(
        xlabel="Hari dalam minggu",
        ylabel="Rerata kWh (latih)",
        xticks=list(range(7)),
        xticklabels=["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"],
    )
    ax.grid(alpha=0.2)
    save(fig, "03_profil")
    st = pd.read_csv(OUT / "dekomposisi_latih.csv", parse_dates=["tanggal"])
    fig, axs = plt.subplots(4, 1, figsize=(2.7, 4), sharex=True)
    for ax, col, title in zip(
        axs,
        ["aktual", "tren", "musiman", "residual"],
        ["Observasi", "Tren lokal", "Musiman 7 hari", "Sisa"],
    ):
        ax.plot(st.tanggal, st[col], color=C, lw=0.5)
        ax.set_ylabel(title, fontsize=6)
        dates(ax)
    axs[-1].set_xlabel("Tanggal")
    save(fig, "04_stl")
    for data, name, title in [
        (tr, "05_acf_level", "Level"),
        (tr.diff(7).dropna(), "06_acf_beda7", "Beda musiman 7"),
    ]:
        fig, axs = plt.subplots(2, 1, figsize=(2.7, 3.5))
        plot_acf(data, lags=56, ax=axs[0], zero=False, title="ACF: " + title)
        plot_pacf(
            data, lags=56, ax=axs[1], zero=False, method="ywm", title="PACF: " + title
        )
        for ax in axs:
            ax.set_xlabel("Lag (hari)")
            ax.set_ylim(-1, 1)
            ax.tick_params(labelsize=6)
        save(fig, name)
    r = SARIMAX(
        y.iloc[: H["n_refit"]],
        order=tuple(H["order"]),
        seasonal_order=tuple(H["seasonal_order"]),
        trend=("c" if H["order"][1] == 0 and H["seasonal_order"][1] == 0 else "n"),
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).filter(pd.read_csv(OUT / "parameter_model.csv").estimasi.to_numpy())
    res = np.asarray(r.resid)[max(14, r.loglikelihood_burn) :]
    fig, axs = plt.subplots(2, 1, figsize=(2.7, 3))
    axs[0].plot(np.arange(len(res)), res, color=C, lw=0.5)
    axs[0].axhline(0, color="gray", lw=0.5)
    axs[0].set(xlabel="Urutan residual setelah burn-in", ylabel="Residual")
    plot_acf(res, lags=56, ax=axs[1], zero=False, title="ACF residual refit")
    axs[1].set_xlabel("Lag (hari)")
    save(fig, "07_residual")
    f = pd.read_csv(OUT / "prediksi_uji.csv", parse_dates=["tanggal"])
    fig, ax = plt.subplots(figsize=(2.7, 2.5))
    ax.fill_between(
        f.tanggal,
        f.batas_bawah_95,
        f.batas_atas_95,
        color=C,
        alpha=0.15,
        label="Interval prediksi 95%",
    )
    ax.plot(f.tanggal, f.aktual, color="black", lw=1, label="Aktual uji")
    ax.plot(f.tanggal, f.prediksi, color=O, lw=1, label=H["model"])
    ax.set(ylabel="Energi (kWh/hari)", xlabel="Tanggal")
    dates(ax)
    ax.legend(fontsize=5.6, loc="upper right")
    save(fig, "08_uji")
    f = pd.read_csv(OUT / "peramalan_28_hari.csv", parse_dates=["tanggal"])
    fig, ax = plt.subplots(figsize=(2.7, 2.5))
    ax.plot(y.index[-28:], y.iloc[-28:], color="black", label="Riwayat 28 hari")
    ax.plot(f.tanggal, f.prediksi, color=O, label="Ramalan")
    ax.fill_between(
        f.tanggal,
        f.batas_bawah_95,
        f.batas_atas_95,
        color=C,
        alpha=0.15,
        label="Interval prediksi 95%",
    )
    ax.axvline(f.tanggal.iloc[0], color="gray", ls="--", lw=0.7)
    ax.set(ylabel="Energi (kWh/hari)", xlabel="Tanggal")
    dates(ax)
    ax.legend(fontsize=5.6, loc="upper left")
    save(fig, "09_masa_depan")
    print("Selesai: 9 grafik PNG 300 dpi dan PDF vektor.")


if __name__ == "__main__":
    main()
