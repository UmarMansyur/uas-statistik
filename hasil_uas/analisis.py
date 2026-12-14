"""Analisis UAS: energi rumah tangga harian, pemilihan hanya memakai latih/validasi.
Jalankan: python analisis.py (direktori kerja bebas). Tidak perlu internet.
"""

from pathlib import Path
import json
import warnings
import sys
import platform
import hashlib
import numpy as np
import pandas as pd
import scipy
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
PERIOD = 7
HORIZON = 28
CSV = ROOT / "data/konsumsi_listrik_harian.csv"


def station(x, label):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        a = adfuller(x, regression="c", autolag="AIC")
        k = kpss(x, regression="c", nlags="auto")
    return {
        "seri": label,
        "n": len(x),
        "ADF": float(a[0]),
        "ADF_p": float(a[1]),
        "ADF_lag": int(a[2]),
        "KPSS": float(k[0]),
        "KPSS_p": float(k[1]),
        "KPSS_lag": int(k[2]),
        "catatan": "; ".join(str(w.message) for w in ws),
    }


def metrics(actual, pred):
    e = np.asarray(actual) - np.asarray(pred)
    return {
        "MAE": float(np.mean(abs(e))),
        "RMSE": float(np.sqrt(np.mean(e * e))),
        "MAPE": float(np.mean(abs(e / np.asarray(actual))) * 100),
        "bias": float(np.mean(e)),
    }


def fit(x, order, season):
    return SARIMAX(
        x,
        order=order,
        seasonal_order=season,
        trend=("c" if order[1] == 0 and season[1] == 0 else "n"),
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False, maxiter=300)


def main():
    np.random.seed(42)
    df = pd.read_csv(CSV, parse_dates=["tanggal"])
    y = pd.Series(
        df.energi_kwh.to_numpy(),
        index=pd.DatetimeIndex(df.tanggal, freq="D"),
        name="energi_kwh",
    )
    if (
        len(y) < 3 * HORIZON + 365
        or y.isna().any()
        or not y.index.is_unique
        or not (y > 0).all()
    ):
        raise ValueError("Data harian tidak memenuhi syarat analisis.")
    train, val, test = (
        y.iloc[: -2 * HORIZON],
        y.iloc[-2 * HORIZON : -HORIZON],
        y.iloc[-HORIZON:],
    )
    if df.iloc[-2 * HORIZON :].imputasi_harian.any():
        raise ValueError("Validasi dan uji harus bebas imputasi harian.")
    n_train, n_refit = len(train), len(train) + len(val)
    st = pd.DataFrame(
        [
            station(train, "level"),
            station(train.diff().dropna(), "beda_1"),
            station(train.diff(PERIOD).dropna(), "beda_7"),
            station(train.diff(PERIOD).diff().dropna(), "beda_1_7"),
        ]
    )
    st.to_csv(OUT / "stasioneritas.csv", index=False)

    configs = [((p, 1, q), (0, 0, 0, 0)) for p, q in [(1, 0), (0, 1), (1, 1), (2, 1)]]
    configs += [
        ((p, d, q), (P, 1, Q, PERIOD))
        for p, q, P, Q in [
            (1, 0, 1, 0),
            (0, 1, 0, 1),
            (1, 1, 1, 0),
            (1, 1, 0, 1),
            (2, 1, 1, 0),
            (2, 1, 0, 1),
        ]
        for d in [0, 1]
    ]
    configs += [((p, 0, q), (0, 0, 0, 0)) for p, q in [(1, 1), (2, 1)]]
    configs += [
        ((p, d, q), (1, D, 1, PERIOD))
        for p, q in [(1, 1), (2, 1), (3, 1), (2, 2)]
        for d, D in [(0, 0), (0, 1), (1, 1)]
    ]

    configs += [
        ((p, 0, q), (1, D, 1, PERIOD))
        for p, q in [(4, 1), (5, 1), (6, 1), (6, 2)]
        for D in [0, 1]
    ]
    configs += [((p, 0, 1), (2, D, 1, PERIOD)) for p in [2, 3] for D in [0, 1]]
    rows = []
    fitted = {}
    for order, season in configs:
        name = (
            ("ARIMA" if season[3] == 0 else "SARIMA")
            + str(order)
            + (str(season) if season[3] else "")
        )
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            try:
                r = fit(train, order, season)
                burn = max(r.loglikelihood_burn, 14)
                lb = acorr_ljungbox(
                    np.asarray(r.resid)[burn:],
                    lags=[14, 28],
                    model_df=order[0] + order[2] + season[0] + season[2],
                )
                row = {
                    "model": name,
                    "order": str(order),
                    "seasonal_order": str(season),
                    "converged": bool(r.mle_retvals.get("converged", False)),
                    "AIC": float(r.aic),
                    "LB14_p": float(lb.lb_pvalue.iloc[0]),
                    "LB28_p": float(lb.lb_pvalue.iloc[1]),
                    **metrics(val, r.forecast(HORIZON)),
                }
                fitted[name] = r
            except Exception as exc:
                row = {"model": name, "error": str(exc), "converged": False}
        row["warnings"] = "; ".join(str(w.message) for w in ws)
        rows.append(row)
        print(row, flush=True)
    res = pd.DataFrame(rows)

    eligible = res[res.converged & (res.LB14_p > 0.05) & (res.LB28_p > 0.05)]
    if eligible.empty:
        eligible = res[res.converged]
        print("PERHATIAN: tidak ada kandidat lulus semua diagnostik.", flush=True)
    best = eligible.sort_values(["RMSE", "AIC"]).iloc[0]["model"]
    res["terpilih"] = res.model == best
    res.to_csv(OUT / "seleksi_model.csv", index=False)
    br = fitted[best]
    order = br.model.order
    season = br.model.seasonal_order
    baselines = {}
    for name, period in [("Naif", 1), ("Naif mingguan", PERIOD), ("Naif tahunan", 365)]:
        pv = np.resize(train.to_numpy()[-period:], HORIZON)
        pt = np.resize(y.to_numpy()[:n_refit][-period:], HORIZON)
        baselines[name] = {"validasi": metrics(val, pv), "uji": metrics(test, pt)}

    refit = fit(y.iloc[:n_refit], order, season)
    fc = refit.get_forecast(HORIZON)
    ci = np.asarray(fc.conf_int(alpha=0.05))
    pred = np.asarray(fc.predicted_mean)
    burn = max(refit.loglikelihood_burn, 14)
    lb = acorr_ljungbox(
        np.asarray(refit.resid)[burn:],
        lags=[14, 28],
        model_df=sum([order[0], order[2], season[0], season[2]]),
    )
    lb.index.name = "lag"
    lb.to_csv(OUT / "ljung_box_refit.csv")
    pd.DataFrame(
        {
            "tanggal": test.index,
            "aktual": test.to_numpy(),
            "prediksi": pred,
            "batas_bawah_95": ci[:, 0],
            "batas_atas_95": ci[:, 1],
        }
    ).to_csv(OUT / "prediksi_uji.csv", index=False)
    pd.DataFrame(
        {
            "parameter": refit.param_names,
            "estimasi": np.asarray(refit.params),
            "standard_error": np.asarray(refit.bse),
            "p": np.asarray(refit.pvalues),
        }
    ).to_csv(OUT / "parameter_model.csv", index=False)
    (OUT / "ringkasan_model.txt").write_text(str(refit.summary()))
    full = fit(y, order, season)
    future = full.get_forecast(HORIZON)
    fci = np.asarray(future.conf_int())
    pd.DataFrame(
        {
            "tanggal": future.predicted_mean.index,
            "prediksi": future.predicted_mean.to_numpy(),
            "batas_bawah_95": fci[:, 0],
            "batas_atas_95": fci[:, 1],
        }
    ).to_csv(OUT / "peramalan_28_hari.csv", index=False)
    lbf = acorr_ljungbox(
        np.asarray(full.resid)[max(full.loglikelihood_burn, 14) :],
        lags=[14, 28],
        model_df=order[0] + order[2] + season[0] + season[2],
    )
    lbf.index.name = "lag"
    lbf.to_csv(OUT / "ljung_box_final.csv")

    stl = STL(train, period=PERIOD, robust=True).fit()
    Fs = max(
        0, 1 - np.var(stl.resid, ddof=1) / np.var(stl.seasonal + stl.resid, ddof=1)
    )
    Ft = max(0, 1 - np.var(stl.resid, ddof=1) / np.var(stl.trend + stl.resid, ddof=1))
    pd.DataFrame(
        {
            "tanggal": train.index,
            "aktual": train,
            "tren": stl.trend,
            "musiman": stl.seasonal,
            "residual": stl.resid,
        }
    ).to_csv(OUT / "dekomposisi_latih.csv", index=False)
    hour = train.groupby(train.index.dayofweek).mean()
    hour.to_csv(OUT / "profil_per_hari.csv", header=["rerata"])
    summary = {
        "model": best,
        "order": order,
        "seasonal_order": season,
        "seed": 42,
        "periode": PERIOD,
        "horizon": HORIZON,
        "n_latih": n_train,
        "n_refit": n_refit,
        "n": len(y),
        "awal": str(y.index[0]),
        "akhir": str(y.index[-1]),
        "statistik": y.describe().to_dict(),
        "statistik_partisi": {
            label: x.describe().to_dict()
            for label, x in [("latih", train), ("validasi", val), ("uji", test)]
        },
        "uji": metrics(test, pred),
        "validasi": metrics(val, br.forecast(HORIZON)),
        "baseline": baselines,
        "coverage95": float(
            np.mean((test.to_numpy() >= ci[:, 0]) & (test.to_numpy() <= ci[:, 1]))
        ),
        "lebar_interval_rerata": float(np.mean(ci[:, 1] - ci[:, 0])),
        "musiman_strength": float(Fs),
        "trend_strength": float(Ft),
        "STL_trend_awal": float(stl.trend.iloc[0]),
        "STL_trend_akhir": float(stl.trend.iloc[-1]),
        "hari_puncak": int(hour.idxmax()),
        "hari_minimum": int(hour.idxmin()),
        "puncak_rerata": float(hour.max()),
        "minimum_rerata": float(hour.min()),
        "acf_lag7": float(acf(train, nlags=365)[PERIOD]),
        "acf_lag365": float(acf(train, nlags=365)[365]),
        "refit_converged": bool(refit.mle_retvals["converged"]),
        "final_converged": bool(full.mle_retvals["converged"]),
        "versi": {
            "Python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "sistem": platform.platform(),
        "sha256_csv": hashlib.sha256(CSV.read_bytes()).hexdigest(),
    }
    (OUT / "hasil.json").write_text(json.dumps(summary, indent=2))
    print("HASIL AKHIR", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
