from __future__ import annotations

import io
import json
import os
import threading
import webbrowser
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file, url_for
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except Exception:  # pragma: no cover - optional dependency
    SARIMAX = None


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
ALLOWED_EXTENSIONS = {".xlsx", ".xls"}

for directory in (UPLOAD_DIR, OUTPUT_DIR, MODEL_DIR):
    directory.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


PREDICTION_SUMMARY = [
    {"company": "SIAME", "best_model": "ARIMA", "mape": 0.82},
    {"company": "ASSAD", "best_model": "ARIMA", "mape": 1.98},
    {"company": "SAH", "best_model": "ARIMA", "mape": 0.74},
    {"company": "SOMOCER", "best_model": "ARIMA", "mape": 1.33},
    {"company": "SOTUVER", "best_model": "ARIMA", "mape": 0.57},
    {"company": "STIP", "best_model": "ARIMA", "mape": 2.64},
    {"company": "ALKIMIA", "best_model": "ARIMA", "mape": 3.02},
]
GLOBAL_STATS = {
    "best_company": "SOTUVER",
    "best_mape": 0.57,
    "average_mape": 1.58,
    "horizon": 30,
    "period": "2015-2024",
}


COLUMN_ALIASES = {
    "date": "date",
    "jour": "date",
    "seance": "date",
    "ouverture": "ouverture",
    "open": "ouverture",
    "haut": "haut",
    "high": "haut",
    "bas": "bas",
    "low": "bas",
    "cloture": "cloture",
    "clotûre": "cloture",
    "close": "cloture",
    "dernier": "cloture",
    "volume": "volume",
    "vol": "volume",
}
REQUIRED_COLUMNS = ["date", "ouverture", "haut", "bas", "cloture", "volume"]


def load_visuals() -> dict[str, list[dict]]:
    manifest_path = BASE_DIR / "static" / "prediction_visuals" / "manifest.json"
    if not manifest_path.exists():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict]] = {}
    for item in manifest:
        grouped.setdefault(item["section"], []).append(item)
    return grouped


def clean_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value.strip())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower()
        key = key.replace("é", "e").replace("è", "e").replace("ê", "e").replace("à", "a")
        renamed[col] = COLUMN_ALIASES.get(key, key)
    return df.rename(columns=renamed)


def parse_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="D", origin="1899-12-30", errors="coerce")
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def load_stock_sheet(file_path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df = normalize_columns(df)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes: {', '.join(missing)}")

    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = parse_dates(df["date"])
    for col in ["ouverture", "haut", "bas", "cloture", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.sort_values("date").drop_duplicates("date")
    df = df[df["cloture"] > 0]
    df = df.set_index("date")

    if len(df) < 90:
        raise ValueError("Pas assez de lignes valides. Minimum recommande: 90 seances.")
    return df


def inspect_workbook(file_path: Path) -> tuple[list[dict], list[str]]:
    sheets = []
    errors = []
    excel = pd.ExcelFile(file_path)
    for sheet in excel.sheet_names:
        try:
            df = load_stock_sheet(file_path, sheet)
            sheets.append(
                {
                    "name": sheet,
                    "rows": len(df),
                    "start": df.index.min().date().isoformat(),
                    "end": df.index.max().date().isoformat(),
                    "last_close": round(float(df["cloture"].iloc[-1]), 3),
                }
            )
        except Exception as exc:
            errors.append(f"{sheet}: {exc}")
    return sheets, errors


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    d = df.copy()
    d["target"] = d["cloture"].shift(-1)

    for lag in [1, 2, 3, 5, 10, 20]:
        d[f"lag_{lag}"] = d["cloture"].shift(lag)
    for window in [5, 10, 20, 50]:
        d[f"mm_{window}"] = d["cloture"].shift(1).rolling(window).mean()
        d[f"std_{window}"] = d["cloture"].shift(1).rolling(window).std()

    d["rend_1j"] = d["cloture"].pct_change(1).shift(1)
    d["rend_5j"] = d["cloture"].pct_change(5).shift(1)
    d["rend_20j"] = d["cloture"].pct_change(20).shift(1)
    d["vol_10j"] = d["cloture"].pct_change().shift(1).rolling(10).std()
    d["vol_30j"] = d["cloture"].pct_change().shift(1).rolling(30).std()
    d["momentum_5"] = d["cloture"].shift(1) - d["cloture"].shift(6)
    d["momentum_10"] = d["cloture"].shift(1) - d["cloture"].shift(11)

    mm20 = d["cloture"].shift(1).rolling(20).mean()
    std20 = d["cloture"].shift(1).rolling(20).std()
    bb_high = mm20 + 2 * std20
    bb_low = mm20 - 2 * std20
    d["bb_width"] = (bb_high - bb_low) / mm20
    d["bb_pos"] = (d["cloture"].shift(1) - bb_low) / (bb_high - bb_low)

    delta = d["cloture"].shift(1).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    d["amplitude"] = (d["haut"].shift(1) - d["bas"].shift(1)) / d["cloture"].shift(2)
    d["vol_lag1"] = d["volume"].shift(1)
    d["vol_mm5"] = d["volume"].shift(1).rolling(5).mean()
    d["vol_ratio"] = d["volume"].shift(1) / d["volume"].shift(1).rolling(20).mean()

    d["jour_semaine"] = d.index.dayofweek
    d["mois"] = d.index.month
    d["trimestre"] = d.index.quarter
    d["est_lundi"] = (d.index.dayofweek == 0).astype(int)
    d["est_vendredi"] = (d.index.dayofweek == 4).astype(int)
    d["debut_mois"] = (d.index.day <= 5).astype(int)
    d["fin_mois"] = (d.index.day >= 25).astype(int)

    features = [col for col in d.columns if col not in ["target"] + REQUIRED_COLUMNS[1:]]
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    return d, features


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> tuple[dict, np.ndarray]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mape = float(mean_absolute_percentage_error(y_test, pred) * 100)
    return {"modele": name, "RMSE": rmse, "MAPE_%": mape}, pred


def future_ml_forecast(df: pd.DataFrame, model, horizon: int) -> pd.Series:
    history = df.copy()
    forecasts = []
    dates = pd.bdate_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon)

    for date in dates:
        feat_df, features = build_features(history)
        x_next = feat_df[features].iloc[[-1]]
        pred = float(model.predict(x_next)[0])
        forecasts.append(pred)

        volume = float(history["volume"].tail(20).mean())
        history.loc[date, ["ouverture", "haut", "bas", "cloture", "volume"]] = [
            pred,
            pred,
            pred,
            pred,
            volume,
        ]

    return pd.Series(forecasts, index=dates, name="prevision")


def plot_forecast(company: str, df: pd.DataFrame, forecast: pd.Series) -> str:
    filename = f"{clean_name(company)}_forecast.png"
    path = OUTPUT_DIR / filename

    plt.figure(figsize=(11, 4.8))
    plt.plot(df.index[-160:], df["cloture"].tail(160), label="Historique", color="#2563eb")
    plt.plot(forecast.index, forecast.values, label="Prevision", color="#dc2626")
    plt.title(f"{company} - prevision des cours")
    plt.ylabel("Cours")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return filename


def train_company(file_path: Path, sheet_name: str, horizon: int, test_size: int) -> dict:
    df = load_stock_sheet(file_path, sheet_name)
    feat_df, features = build_features(df)
    if len(feat_df) <= test_size + 30:
        test_size = max(20, min(test_size, len(feat_df) // 4))

    split_idx = len(feat_df) - test_size
    X = feat_df[features]
    y = feat_df["target"]
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    candidates = {
        "Random Forest": RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    metrics = []
    fitted = {}
    for name, model in candidates.items():
        metric, _ = evaluate_model(name, model, X_train, y_train, X_test, y_test)
        metrics.append(metric)
        fitted[name] = model

    if SARIMAX is not None:
        try:
            sarimax = SARIMAX(
                df["cloture"].loc[feat_df.index].iloc[:split_idx],
                order=(1, 1, 1),
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            pred = sarimax.forecast(steps=len(y_test))
            metrics.append(
                {
                    "modele": "SARIMAX(1,1,1)",
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
                    "MAPE_%": float(mean_absolute_percentage_error(y_test, pred) * 100),
                }
            )
        except Exception:
            pass

    best = min(metrics, key=lambda item: item["MAPE_%"])
    best_model_name = best["modele"]

    if best_model_name in fitted:
        final_model = candidates[best_model_name]
        final_model.fit(X, y)
        forecast = future_ml_forecast(df, final_model, horizon)
    else:
        final_sarimax = SARIMAX(
            df["cloture"],
            order=(1, 1, 1),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        forecast = final_sarimax.forecast(steps=horizon)
        forecast.index = pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), periods=horizon)

    plot_name = plot_forecast(sheet_name, df, forecast)
    forecast_file = OUTPUT_DIR / f"{clean_name(sheet_name)}_previsions.csv"
    forecast.to_frame().to_csv(forecast_file, index_label="date")

    return {
        "company": sheet_name,
        "rows": len(df),
        "period": f"{df.index.min().date().isoformat()} -> {df.index.max().date().isoformat()}",
        "last_close": round(float(df["cloture"].iloc[-1]), 4),
        "best_model": best_model_name,
        "best_mape": round(best["MAPE_%"], 3),
        "best_rmse": round(best["RMSE"], 4),
        "metrics": [{**m, "RMSE": round(m["RMSE"], 4), "MAPE_%": round(m["MAPE_%"], 3)} for m in metrics],
        "forecast": [
            {"date": idx.date().isoformat(), "value": round(float(value), 4)}
            for idx, value in forecast.items()
        ],
        "plot": plot_name,
        "csv": forecast_file.name,
    }


def save_upload(upload) -> Path:
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Format non supporte. Utilise un fichier .xlsx ou .xls.")
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{clean_name(Path(upload.filename).stem)}{suffix}"
    path = UPLOAD_DIR / filename
    upload.save(path)
    return path


@app.route("/", methods=["GET", "POST"])
def index():
    visuals = load_visuals()
    return render_template(
        "index.html",
        companies=PREDICTION_SUMMARY,
        global_stats=GLOBAL_STATS,
        visuals_by_section=visuals,
    )


@app.route("/run", methods=["POST"])
def run_predictions():
    file_path = Path(request.form["file_path"])
    selected_sheets = request.form.getlist("sheets")
    horizon = int(request.form.get("horizon", 30))
    test_size = int(request.form.get("test_size", 120))

    results = []
    errors = []
    for sheet in selected_sheets:
        try:
            results.append(train_company(file_path, sheet, horizon, test_size))
        except Exception as exc:
            errors.append(f"{sheet}: {exc}")

    if results:
        summary = pd.DataFrame(
            [
                {
                    "entreprise": item["company"],
                    "meilleur_modele": item["best_model"],
                    "mape": item["best_mape"],
                    "rmse": item["best_rmse"],
                    "dernier_cours": item["last_close"],
                }
                for item in results
            ]
        )
        summary.to_csv(OUTPUT_DIR / "synthese_performances_ml.csv", index=False)

    return render_template("results.html", results=results, errors=errors)


@app.route("/outputs/<path:filename>")
def output_file(filename):
    return send_file(OUTPUT_DIR / filename, as_attachment=False)


@app.route("/download/all")
def download_all():
    memory_file = io.BytesIO()
    with zipfile.ZipFile(memory_file, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in OUTPUT_DIR.glob("*"):
            if file.is_file():
                archive.write(file, file.name)
    memory_file.seek(0)
    return send_file(memory_file, download_name="outputs_predictions.zip", as_attachment=True)


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 5000
    url = f"http://{host}:{port}"

    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, use_reloader=False)
