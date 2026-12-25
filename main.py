"""
基于 WSN 与深度学习的城市空气质量智能预测系统 — FastAPI 后端。
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
import copy
import math
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fetch_aotizhongxin import fetch as fetch_aotizhongxin
from fetch_aotizhongxin import fetch_city_weather
from fetch_aotizhongxin import upsert_archive
from fetch_mirror_earth import backfill as mirror_backfill
from fetch_mirror_earth import load_forecast as load_mirror_forecast
from paths import (
    ARTIFACT_DIR,
    CLEAN_CSV,
    LIVE_AOTI_CSV,
    LIVE_BEIBEI_CSV,
    ROOT,
    STATIC_DIR,
    TEMPLATES_DIR,
    ensure_data_dirs,
)


def load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv()

MODEL_PATH = ARTIFACT_DIR / "best_lstm_model.pth"
SCALER_PATH = ARTIFACT_DIR / "scaler.joblib"
META_PATH = ARTIFACT_DIR / "meta.json"
USER_PATH = ARTIFACT_DIR / "user_profile.json"
CHAT_PATH = ARTIFACT_DIR / "chats.json"
BLOCKED_PATH = ARTIFACT_DIR / "ai_blocked_words.json"
RAG_PATH = ARTIFACT_DIR / "ai_rag.json"
AUTH_COOKIE = "hg_session"
AUTH_SECRET = "hourglass-demo-session"
LOCATIONS = {
    "北京市": ["奥体中心监测站"],
    "重庆市": ["北碚天生监测站"],
}
CITY_ALIASES = {
    "北京": "北京市",
    "北京市": "北京市",
    "重庆": "重庆市",
    "重庆市": "重庆市",
    "北碚": "重庆市",
}
STATION_ALIASES = {
    "奥体中心": "奥体中心监测站",
    "奥体中心监测站": "奥体中心监测站",
    "Aotizhongxin": "奥体中心监测站",
    "1011A": "奥体中心监测站",
    "天生": "北碚天生监测站",
    "北碚": "北碚天生监测站",
    "北碚天生": "北碚天生监测站",
    "北碚天生监测站": "北碚天生监测站",
    "1416A": "北碚天生监测站",
}
DEFAULT_CITY = "重庆市"
DEFAULT_STATION = "北碚天生监测站"
STATION_SITES = {
    "奥体中心监测站": {
        "city": "北京市",
        "aqi_id": "1011A",
        "city_code": "101010100",
        "csv": LIVE_AOTI_CSV,
        "lat": 39.982,
        "lon": 116.397,
        "short": "奥体中心",
        "use_prsa_fallback": True,
    },
    "北碚天生监测站": {
        "city": "重庆市",
        "aqi_id": "1416A",
        "city_code": "101040800",
        "csv": LIVE_BEIBEI_CSV,
        "lat": 29.825,
        "lon": 106.437,
        "short": "北碚天生",
        "use_prsa_fallback": False,
    },
}
_active_station: contextvars.ContextVar[str] = contextvars.ContextVar("active_station", default=DEFAULT_STATION)
SEQUENCES_PATH = ARTIFACT_DIR / "sequences.pt"
EVAL_BATCH_SIZE = 128
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10

WINDOW_SIZE = 24
HORIZON_HOURS = 360
HISTORY_HOURS = 720
_DATASET_CACHE: dict[str, tuple[float, dict]] = {}
_PREDICT_CACHE: dict[str, tuple[float, dict]] = {}
_DATASET_TTL = 45.0
_PREDICT_TTL = 60.0
TARGET_INDEX = 0
LSTM_ROLL_HOURS = HORIZON_HOURS
# 天气网小时 AQI 一般整点后约一刻钟出数；15 分钟拉一次，晚发的整点也能补上。
POLL_INTERVAL_SEC = 15 * 60
LOGGER = logging.getLogger("air_pollution")
_ingest_lock = threading.Lock()
_chat_lock = threading.Lock()
_admin_lock = threading.Lock()
_chats_cache: dict = {}


class PM25LSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 31,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class AppState:
    model: PM25LSTM | None = None
    scaler = None
    df: pd.DataFrame | None = None
    feature_cols: list[str] = []
    device: torch.device = torch.device("cpu")
    live_ingested: bool = False
    ingested_rows: int = 0
    archive_end: pd.Timestamp | None = None
    forecast_cache: dict = None  # type: ignore[assignment]
    live_frames: dict = None  # type: ignore[assignment]
    forecast_by_station: dict = None  # type: ignore[assignment]
    eval_df: pd.DataFrame | None = None
    last_poll_at: str | None = None
    last_poll_ok: bool | None = None
    last_poll_error: str | None = None


state = AppState()


def inverse_pm25(values: np.ndarray, scaler) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    return y * scaler.scale_[TARGET_INDEX] + scaler.mean_[TARGET_INDEX]


def sequence_target_times(part: pd.DataFrame) -> list:
    values = part[state.feature_cols].to_numpy(dtype=float)
    times = pd.to_datetime(part["datetime"]).tolist()
    last_start = len(part) - WINDOW_SIZE
    out = []
    for start in range(max(0, last_start)):
        window = values[start : start + WINDOW_SIZE]
        target_i = start + WINDOW_SIZE
        if np.isfinite(window).all() and np.isfinite(values[target_i, TARGET_INDEX]):
            out.append(times[target_i])
    return out


@torch.no_grad()
def predict_scaled(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    loader = DataLoader(TensorDataset(x, y), batch_size=EVAL_BATCH_SIZE, shuffle=False)
    assert state.model is not None
    state.model.eval()
    chunks: list[np.ndarray] = []
    for xb, _ in loader:
        chunks.append(state.model(xb.to(state.device)).cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 1))


def build_eval_frame() -> pd.DataFrame:
    """与 train.py 一致：DataLoader(shuffle=False) 推断，再 inverse transform。"""
    assert state.df is not None and state.scaler is not None
    splits = torch.load(SEQUENCES_PATH, map_location="cpu", weights_only=False)
    n = len(state.df)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    parts = {
        "train": state.df.iloc[:n_train],
        "val": state.df.iloc[n_train : n_train + n_val],
        "test": state.df.iloc[n_train + n_val :],
    }
    rows: list[dict] = []
    for name, part in parts.items():
        x, y = splits[f"X_{name}"], splits[f"y_{name}"]
        times = sequence_target_times(part)
        n_use = min(len(times), len(x))
        if n_use == 0:
            continue
        y_hat = predict_scaled(x[:n_use], y[:n_use])
        y_true = inverse_pm25(y[:n_use].numpy(), state.scaler)
        y_pred = inverse_pm25(y_hat, state.scaler)
        for t, yt, yp in zip(times[:n_use], y_true, y_pred):
            rows.append(
                {
                    "datetime": pd.Timestamp(t),
                    "y_true": float(yt),
                    "y_pred": float(max(0.0, yp)),
                    "split": name,
                }
            )
    return pd.DataFrame(rows).sort_values("datetime").reset_index(drop=True)


def scale_frame(frame: pd.DataFrame, scaler, feature_cols: list[str]) -> np.ndarray:
    raw = frame[feature_cols].to_numpy(dtype=np.float64)
    return (raw - scaler.mean_) / scaler.scale_


def cyclic_raw(dt: pd.Timestamp) -> dict[str, float]:
    hour = float(dt.hour)
    month = float(dt.month)
    return {
        "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
    }


def apply_scaled_fields(row: np.ndarray, updates: dict[str, float], scaler, feature_cols: list[str]) -> np.ndarray:
    out = row.copy()
    for name, raw_value in updates.items():
        if name not in feature_cols or raw_value is None or (isinstance(raw_value, float) and math.isnan(raw_value)):
            continue
        idx = feature_cols.index(name)
        out[idx] = (raw_value - scaler.mean_[idx]) / scaler.scale_[idx]
    return out


def hour_of_day_profiles(hist: pd.DataFrame) -> dict[int, dict[str, float]]:
    """用近期同时刻均值作为滚动时的协变量，避免把末小时风向/气象冻住一周。"""
    tmp = hist.copy()
    tmp["datetime"] = pd.to_datetime(tmp["datetime"])
    tmp["hour"] = tmp["datetime"].dt.hour
    wd_cols = [c for c in state.feature_cols if c.startswith("wd_")]
    cols = [c for c in SERIES_COLS if c in tmp.columns]
    out: dict[int, dict[str, float]] = {}
    for hour, group in tmp.groupby("hour"):
        rec: dict[str, float] = {}
        for col in cols:
            rec[col] = float(group[col].mean())
        for col in wd_cols:
            if col in group.columns:
                rec[col] = float(group[col].mean())
        out[int(hour)] = rec
    return out


def current_station() -> str:
    name = _active_station.get()
    return name if name in STATION_SITES else DEFAULT_STATION


def set_active_station(station: str | None) -> str:
    key = STATION_ALIASES.get(str(station or "").strip(), str(station or "").strip())
    if key not in STATION_SITES:
        key = DEFAULT_STATION
    _active_station.set(key)
    return key


def station_live_frame(station: str | None = None) -> pd.DataFrame | None:
    key = station or current_station()
    frames = state.live_frames or {}
    frame = frames.get(key)
    if frame is None or frame.empty:
        return None
    return frame


def latest_history(n_hours: int = HISTORY_HOURS, station: str | None = None) -> pd.DataFrame:
    assert state.df is not None
    key = station or current_station()
    cols = list(dict.fromkeys(["datetime", "PM2.5", "TEMP", "WSPM", *state.feature_cols]))
    live = station_live_frame(key)
    if live is not None:
        valid = live.dropna(subset=state.feature_cols).sort_values("datetime")
        hist = valid.tail(n_hours).copy()
        return hist[cols]
    meta = STATION_SITES.get(key) or {}
    if meta.get("use_prsa_fallback"):
    valid = state.df.dropna(subset=state.feature_cols).sort_values("datetime")
    hist = valid.tail(n_hours).copy()
    return hist[cols]
    raise RuntimeError(f"{key} 尚无可用实时档案")


def engineer_live_features(raw: pd.DataFrame) -> pd.DataFrame:
    """把爬取的原始小时表做成与 cleaned CSV 相同的 31 维特征。"""
    assert state.df is not None
    out = raw.copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    hour = out["datetime"].dt.hour.astype(float)
    month = out["datetime"].dt.month.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    wd = out["wd"].astype(str).str.strip()
    missing_wd = out["wd"].isna() | wd.isin(["", "nan", "None"])
    for col in state.feature_cols:
        if col.startswith("wd_"):
            out[col] = (wd == col[3:]).astype(float)
    if missing_wd.any():
        wd_cols = [c for c in state.feature_cols if c.startswith("wd_")]
        out.loc[missing_wd, wd_cols] = np.nan
    for col in state.df.columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[list(state.df.columns)]


def pull_realtime_raw(station: str) -> pd.DataFrame:
    meta = STATION_SITES[station]
    live_csv = meta["csv"]
    short = meta["short"]
    try:
        fresh = fetch_aotizhongxin(meta["aqi_id"])
        arch = upsert_archive(fresh, live_csv)
    except Exception as exc:
        if live_csv.exists():
            cached = pd.read_csv(live_csv)
            if not cached.empty:
                cached["datetime"] = pd.to_datetime(cached["datetime"])
                LOGGER.warning("%s 实时拉取失败，使用本地档案：%s", short, exc)
                arch = cached
            else:
                raise RuntimeError(f"拉取{short}实时数据失败：{exc}") from exc
        else:
            raise RuntimeError(f"拉取{short}实时数据失败：{exc}") from exc
    try:
        filled = mirror_backfill(arch, meta["aqi_id"])
        filled.to_csv(live_csv, index=False, encoding="utf-8-sig")
        return filled
    except Exception as exc:
        LOGGER.warning("%s 镜像地球站页补数失败，沿用现有档案：%s", short, exc)
        return arch


def _refresh_live_flags() -> None:
    frames = state.live_frames or {}
    state.ingested_rows = sum(0 if df is None else int(len(df)) for df in frames.values())
    state.live_ingested = any(df is not None and not df.empty for df in frames.values())


def _col_mean(frame: pd.DataFrame, col: str) -> float:
    return round(float(frame[col].mean()), 2)


def _rh_from_temp_dewp(temp: float, dewp: float) -> float:
    if pd.isna(temp) or pd.isna(dewp):
        return float("nan")
    t = float(temp)
    td = float(dewp)
    if t <= -40 or td <= -40:
        return float("nan")
    es = math.exp(17.62 * t / (243.12 + t))
    e = math.exp(17.62 * td / (243.12 + td))
    if es <= 0:
        return float("nan")
    return round(min(100.0, max(0.0, 100.0 * e / es)), 0)


def _advice_cached(cache: dict) -> str:
    text = str(cache.get("text") or "")
    if text and time.time() - float(cache.get("ts") or 0) < 1800:
        return text
    return ""


def _spawn_ai(fn) -> None:
    threading.Thread(target=fn, daemon=True).start()


_advice_jobs: set[str] = set()
PAGE_LLM_TIMEOUT = 8


def _spawn_advice_job(job: str, fn) -> None:
    if job in _advice_jobs:
        return
    _advice_jobs.add(job)

    def run() -> None:
        try:
            fn()
        finally:
            _advice_jobs.discard(job)

    _spawn_ai(run)


def _page_llm_models() -> list[str]:
    name = llm_model()
    return [name] if name else []


_STATION_ADVICE: dict[str, dict] = {}
_advice_store_lock = threading.Lock()


def _advice_pack(station: str) -> dict:
    return dict(_STATION_ADVICE.get(station) or {})


def _set_advice_pack(station: str, **fields) -> None:
    with _advice_store_lock:
        cur = dict(_STATION_ADVICE.get(station) or {})
        cur.update(fields)
        cur["ts"] = time.time()
        _STATION_ADVICE[station] = cur


def station_data_fingerprint(hist: pd.DataFrame) -> str:
    latest = hist.iloc[-1]
    aqi, lvl = station_aqi(latest)
    dt = pd.Timestamp(latest["datetime"]).strftime("%Y-%m-%d %H:%M")
    return f"{dt}|{round(float(latest['PM2.5']), 1)}|{round(float(latest['TEMP']), 1)}|{aqi}|{lvl}"


def overlay_station_advice(payload: dict, station: str) -> dict:
    pack = _advice_pack(station)
    env = payload.get("environment") or {}
    if pack.get("meteo"):
        env["ADVICE"] = pack["meteo"]
        payload["environment"] = env
    if pack.get("pollutant"):
        payload["pollutant_advice"] = pack["pollutant"]
    nxt = payload.get("next2h") or {}
    if pack.get("next2h"):
        nxt["advice"] = pack["next2h"]
        payload["next2h"] = nxt
    if pack.get("dashboard"):
        payload["health_advice"] = pack["dashboard"]
    payload["advice_ready"] = bool(pack.get("ready"))
    return payload


def precompute_station_advice(station: str) -> None:
    token = set_active_station(station)
    try:
        hist = latest_history(HISTORY_HOURS, token)
    except Exception as exc:
        LOGGER.warning("预生成建议时读数失败 %s：%s", token, exc)
        return
    if hist is None or hist.empty:
        return
    fp = station_data_fingerprint(hist)
    pack = _advice_pack(token)
    if pack.get("fingerprint") == fp and pack.get("ready"):
        return
    latest = hist.iloc[-1]
    aqi_val, aqi_lvl = station_aqi(latest)
    env = {
        "TEMP": round(float(latest["TEMP"]), 1),
        "RH": _rh_from_temp_dewp(latest["TEMP"], latest["DEWP"]),
        "WSPM": round(float(latest["WSPM"]), 1),
        "RAIN": round(float(latest["RAIN"]), 1),
        "AQI": aqi_val,
        "AQI_LEVEL": aqi_lvl,
        "WD": wind_dir_label(latest),
        "PRES": round(float(latest["PRES"]), 1) if pd.notna(latest.get("PRES")) else None,
        "DEWP": round(float(latest["DEWP"]), 1) if pd.notna(latest.get("DEWP")) else None,
    }
    pollutants = {
        "PM2.5": round(float(latest["PM2.5"]), 1),
        "PM10": round(float(latest["PM10"]), 1),
        "SO2": round(float(latest["SO2"]), 1),
        "NO2": round(float(latest["NO2"]), 1),
        "CO": round(float(latest["CO"]), 0),
        "O3": round(float(latest["O3"]), 1),
    }
    times2, vals2 = lstm_future(2)
    try:
        ft, fv = combined_future(HORIZON_HOURS)
        daily = daily_means(ft, fv) if ft else []
    except Exception:
        daily = []
    last_obs = float(latest["PM2.5"])
    _set_advice_pack(
        token,
        fingerprint=fp,
        ready=False,
        meteo=pack.get("meteo") or build_meteo_advice_brief(env),
        pollutant=pack.get("pollutant") or build_pollutant_advice_brief(aqi_val, aqi_lvl),
        dashboard=pack.get("dashboard") or build_advice_brief(daily),
        next2h=pack.get("next2h") or build_next2h_advice(last_obs, times2, vals2),
    )
    try:
        _set_advice_pack(
            token,
            fingerprint=fp,
            ready=True,
            meteo=meteo_ai_advice(env, wait_llm=True),
            pollutant=pollutant_ai_advice(pollutants, aqi_val, aqi_lvl, wait_llm=True),
            dashboard=dashboard_health_advice(daily, wait_llm=True),
            next2h=next2h_ai_advice(last_obs, times2, vals2, latest),
        )
        LOGGER.info("已预生成 %s 页面建议", token)
    except Exception as exc:
        LOGGER.warning("预生成 %s 建议失败：%s", token, exc)
        _set_advice_pack(token, fingerprint=fp, ready=True)


def history_payload(hist: pd.DataFrame, pollutant_ai: bool = False, meteo_ai: bool = False, view: str = "") -> dict:
    last24 = hist.tail(24)
    latest = hist.iloc[-1]
    station = current_station()
    live = station_live_frame(station)
    if live is not None:
        source = "数据集（已并入实时流）"
        source_type = "dataset+realtime"
        ingested = True
        ingested_rows = int(len(live))
    else:
        source = "本地数据集"
        source_type = "dataset"
        ingested = False
        ingested_rows = 0
    today = pd.Timestamp.now().normalize()
    dt = pd.to_datetime(hist["datetime"])
    today_hist = hist[dt >= today]
    aqi_val, aqi_lvl = station_aqi(latest)
    env = {
        "TEMP": round(float(latest["TEMP"]), 1),
        "RH": _rh_from_temp_dewp(latest["TEMP"], latest["DEWP"]),
        "WSPM": round(float(latest["WSPM"]), 1),
        "RAIN": round(float(latest["RAIN"]), 1),
        "AQI": aqi_val,
        "AQI_LEVEL": aqi_lvl,
        "WD": wind_dir_label(latest),
        "PRES": round(float(latest["PRES"]), 1) if pd.notna(latest.get("PRES")) else None,
        "DEWP": round(float(latest["DEWP"]), 1) if pd.notna(latest.get("DEWP")) else None,
    }
    pack = _advice_pack(station)
    env["ADVICE"] = pack.get("meteo") or build_meteo_advice_brief(env)
    hourly = [
        {
            "time": pd.Timestamp(row["datetime"]).strftime("%H:%M"),
            "pm25": round(float(row["PM2.5"]), 1),
            "temp": round(float(row["TEMP"]), 1),
            "wspm": round(float(row["WSPM"]), 1),
        }
        for _, row in today_hist.iterrows()
    ]
    pollutants = {
        "PM2.5": round(float(latest["PM2.5"]), 1),
        "PM10": round(float(latest["PM10"]), 1),
        "SO2": round(float(latest["SO2"]), 1),
        "NO2": round(float(latest["NO2"]), 1),
        "CO": round(float(latest["CO"]), 0),
        "O3": round(float(latest["O3"]), 1),
    }
    pollutant_advice = pack.get("pollutant") or build_pollutant_advice_brief(aqi_val, aqi_lvl)
    start = pd.Timestamp(hist.iloc[0]["datetime"]).strftime("%Y-%m-%d %H:%M:%S")
    end = pd.Timestamp(hist.iloc[-1]["datetime"]).strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "station": station,
        "city": STATION_SITES.get(station, {}).get("city", DEFAULT_CITY),
        "source": source,
        "source_type": source_type,
        "ingested": ingested,
        "ingested_rows": ingested_rows,
        "start": start,
        "end": end,
        "metrics": {
            "pm25_24h": _col_mean(last24, "PM2.5"),
            "temp_24h": _col_mean(last24, "TEMP"),
            "wspm_24h": _col_mean(last24, "WSPM"),
        },
        "pollutants": pollutants,
        "pollutant_advice": pollutant_advice,
        "environment": env,
        "history_daily": daily_means_from_hist(hist),
        "hourly_tail": hourly,
        "next2h": next2h_block(hist, blocking_ai=False),
    }
    if view in ("pollutants", "meteo"):
        payload["daily_series"] = daily_series(hist)
    if view == "history":
        payload["history_daily_full"] = daily_all_metrics()
        payload["hourly_recent"] = hourly_recent(hist, 72)
    return payload


def daily_means_from_hist(hist: pd.DataFrame, col: str = "PM2.5") -> list[dict]:
    tmp = hist[["datetime", col]].copy()
    tmp["date"] = pd.to_datetime(tmp["datetime"]).dt.strftime("%Y-%m-%d")
    grouped = tmp.groupby("date", sort=True)[col].mean()
    return [
        {"date": d, "pm25": round(float(v), 2)}
        for d, v in grouped.items()
        if np.isfinite(v)
    ]


def ingest_one_station(station: str, fetch_remote: bool = True) -> pd.DataFrame:
    assert state.df is not None
    meta = STATION_SITES[station]
    live_csv = meta["csv"]
    token = set_active_station(station)
    if fetch_remote:
        raw = pull_realtime_raw(token)
    elif live_csv.exists():
        raw = pd.read_csv(live_csv)
        raw["datetime"] = pd.to_datetime(raw["datetime"])
    else:
        raise RuntimeError(f"{meta['short']}尚无本地实时档案")
    incoming = engineer_live_features(raw)
    incoming = incoming.sort_values("datetime")
    incoming = incoming.dropna(subset=state.feature_cols)
    if incoming.empty:
        raise RuntimeError(f"{meta['short']}实时数据缺少可用特征，无法入库")
    prev = station_live_frame(token)
    prev_end = None
    if prev is not None and not prev.empty:
        prev_end = pd.Timestamp(prev["datetime"].iloc[-1])
    if state.live_frames is None:
        state.live_frames = {}
    state.live_frames[token] = incoming
    hist = latest_history(HISTORY_HOURS, token)
    new_end = pd.Timestamp(hist["datetime"].iloc[-1]) if not hist.empty else None
    if state.forecast_by_station is None:
        state.forecast_by_station = {}
    cache = state.forecast_by_station.setdefault(token, {})
    need_forecast = len(hist) >= WINDOW_SIZE and (
        not cache.get("bundle") or prev_end is None or new_end != prev_end
    )
    if need_forecast:
        cache["bundle"] = future_forecast(hist, HORIZON_HOURS)
    _refresh_live_flags()
    _spawn_advice_job(f"pre|{token}|{new_end}", lambda s=token: precompute_station_advice(s))
    return hist


def ingest_sensor_stream(fetch_remote: bool = True, station: str | None = None) -> pd.DataFrame:
    """后台自动拉取（或回放）各站小时观测，分站档案，互不覆盖。"""
    with _ingest_lock:
        names = [station] if station and station in STATION_SITES else list(STATION_SITES)
        last = None
        errors: list[str] = []
        for name in names:
            try:
                last = ingest_one_station(name, fetch_remote)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                LOGGER.warning("入库失败 %s：%s", name, exc)
        state.last_poll_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if last is None and errors:
            state.last_poll_ok = False
            state.last_poll_error = "; ".join(errors)
            raise RuntimeError(state.last_poll_error)
        state.last_poll_ok = True
        state.last_poll_error = None
        return last if last is not None else latest_history(HISTORY_HOURS)


def restore_live_archive() -> None:
    for name, meta in STATION_SITES.items():
        if not meta["csv"].exists():
            continue
        try:
            ingest_sensor_stream(fetch_remote=False, station=name)
            LOGGER.info("已回放 %s 实时档案", meta["short"])
        except Exception as exc:
            LOGGER.warning("回放 %s 实时档案失败：%s", meta["short"], exc)


async def realtime_poll_loop() -> None:
    while True:
        try:
            await asyncio.to_thread(ingest_sensor_stream, True)
            LOGGER.info("定时入库完成，档案 %s 小时", state.ingested_rows)
        except Exception as exc:
            state.last_poll_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            state.last_poll_ok = False
            state.last_poll_error = str(exc)
            LOGGER.warning("定时拉取失败：%s", exc)
        await asyncio.sleep(POLL_INTERVAL_SEC)


SERIES_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]


def daily_series(hist: pd.DataFrame) -> dict[str, list[dict]]:
    tmp = hist.copy()
    tmp["date"] = pd.to_datetime(tmp["datetime"]).dt.strftime("%Y-%m-%d")
    out: dict[str, list[dict]] = {}
    for col in SERIES_COLS:
        grouped = tmp.groupby("date", sort=True)[col].mean()
        out[col] = [{"date": d, "value": round(float(v), 2)} for d, v in grouped.items()]
    return out


def hourly_recent(hist: pd.DataFrame, n: int = 48) -> list[dict]:
    rows = []
    for _, row in hist.tail(n).iterrows():
        rows.append(
            {
                "time": pd.Timestamp(row["datetime"]).strftime("%Y-%m-%d %H:%M"),
                "PM2.5": round(float(row["PM2.5"]), 1),
                "PM10": round(float(row["PM10"]), 1),
                "SO2": round(float(row["SO2"]), 1),
                "NO2": round(float(row["NO2"]), 1),
                "CO": round(float(row["CO"]), 0),
                "O3": round(float(row["O3"]), 1),
                "TEMP": round(float(row["TEMP"]), 1),
                "PRES": round(float(row["PRES"]), 1),
                "WSPM": round(float(row["WSPM"]), 1),
            }
        )
    return rows


def daily_means(times: list[str], values: list[float]) -> list[dict]:
    tmp = pd.DataFrame({"datetime": pd.to_datetime(times), "value": values})
    tmp["date"] = tmp["datetime"].dt.strftime("%Y-%m-%d")
    grouped = tmp.groupby("date", sort=True)["value"].mean()
    return [
        {"date": d, "pm25": round(float(v), 2)}
        for d, v in grouped.items()
        if np.isfinite(v)
    ]


def daily_pm25_all() -> list[dict]:
    return daily_all_metrics().get("PM2.5") or []


def daily_all_metrics() -> dict[str, list[dict]]:
    key = current_station()
    live = station_live_frame(key)
    if live is not None:
        df = live
    elif STATION_SITES.get(key, {}).get("use_prsa_fallback"):
        df = state.df
    else:
        df = None
    cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "WSPM"]
    if df is None or df.empty:
        return {}
    tmp = df.copy()
    tmp["date"] = pd.to_datetime(tmp["datetime"]).dt.strftime("%Y-%m-%d")
    out: dict[str, list[dict]] = {}
    for col in cols:
        if col not in tmp.columns:
            continue
        grouped = tmp.groupby("date", sort=True)[col].mean()
        out[col] = [
            {"date": d, "value": round(float(v), 2), "pm25": round(float(v), 2)}
            for d, v in grouped.items()
            if np.isfinite(v)
        ]
    return out


def _iaqi(cp: float, bps: list[float]) -> float | None:
    """HJ 633 分指数；bps 为浓度断点，对应 IAQI 0/50/100/150/200/300/400/500。"""
    if cp is None or not np.isfinite(cp) or cp < 0:
        return None
    i_bps = [0, 50, 100, 150, 200, 300, 400, 500]
    n = min(len(bps), len(i_bps))
    for i in range(1, n):
        if cp <= bps[i]:
            ia, ib = i_bps[i - 1], i_bps[i]
            ca, cb = bps[i - 1], bps[i]
            if cb == ca:
                return float(ib)
            return (ib - ia) / (cb - ca) * (cp - ca) + ia
    return 500.0


def station_aqi(row: pd.Series) -> tuple[int | None, str]:
    """用最新小时六项浓度算国标 AQI（取分指数最大者）。CO 为 μg/m³。"""
    co_mg = float(row["CO"]) / 1000.0 if pd.notna(row.get("CO")) else float("nan")
    parts = [
        _iaqi(float(row["PM2.5"]) if pd.notna(row.get("PM2.5")) else float("nan"), [0, 35, 75, 115, 150, 250, 350, 500]),
        _iaqi(float(row["PM10"]) if pd.notna(row.get("PM10")) else float("nan"), [0, 50, 150, 250, 350, 420, 500, 600]),
        _iaqi(float(row["SO2"]) if pd.notna(row.get("SO2")) else float("nan"), [0, 150, 500, 650, 800, 1600, 2100, 2620]),
        _iaqi(float(row["NO2"]) if pd.notna(row.get("NO2")) else float("nan"), [0, 100, 200, 700, 1200, 2340, 3090, 3840]),
        _iaqi(co_mg, [0, 5, 10, 35, 60, 90, 120, 150]),
        _iaqi(float(row["O3"]) if pd.notna(row.get("O3")) else float("nan"), [0, 160, 200, 300, 400, 800, 1000, 1200]),
    ]
    vals = [v for v in parts if v is not None]
    if not vals:
        return None, "--"
    aqi = int(round(max(vals)))
    if aqi <= 50:
        level = "优"
    elif aqi <= 100:
        level = "良"
    elif aqi <= 150:
        level = "轻度"
    elif aqi <= 200:
        level = "中度"
    elif aqi <= 300:
        level = "重度"
    else:
        level = "严重"
    return aqi, level


AQI_RANK = {"优": 0, "良": 1, "轻度": 2, "中度": 3, "重度": 4, "严重": 5}


def pop_aqi_alert(user: dict | None, station: str, aqi, level: str) -> dict | None:
    if not user or not user.get("notify_aqi"):
        return None
    if aqi is None or not level or level == "--":
        return None
    watch = dict(user.get("aqi_watch") or {})
    prev = watch.get(station) if isinstance(watch.get(station), dict) else {}
    prev_rank = AQI_RANK.get(str(prev.get("level") or ""), None)
    now_rank = AQI_RANK.get(str(level), None)
    alert = None
    prev_aqi = prev.get("aqi")
    if prev_rank is not None and now_rank is not None and now_rank > prev_rank:
        alert = {
            "title": "空气质量变差",
            "text": f"{station} 由{prev.get('level')}转为{level}，AQI {prev_aqi}→{aqi}。外出请加强防护。",
            "level": level,
            "aqi": aqi,
            "station": station,
        }
    elif (
        prev_rank is not None
        and now_rank == prev_rank
        and isinstance(prev_aqi, (int, float))
        and isinstance(aqi, (int, float))
        and float(aqi) >= float(prev_aqi) + 30
    ):
        alert = {
            "title": "空气质量变差",
            "text": f"{station} 仍为{level}，AQI 从 {int(prev_aqi)} 升至 {int(aqi)}。敏感人群减少户外停留。",
            "level": level,
            "aqi": aqi,
            "station": station,
        }
    watch[station] = {
        "aqi": aqi,
        "level": level,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    user["aqi_watch"] = watch
    save_user(user)
    return alert


WD_CN = {
    "N": "北风",
    "NNE": "东北偏北风",
    "NE": "东北风",
    "ENE": "东北偏东风",
    "E": "东风",
    "ESE": "东南偏东风",
    "SE": "东南风",
    "SSE": "东南偏南风",
    "S": "南风",
    "SSW": "西南偏南风",
    "SW": "西南风",
    "WSW": "西南偏西风",
    "W": "西风",
    "WNW": "西北偏西风",
    "NW": "西北风",
    "NNW": "西北偏北风",
}


def wind_dir_label(row: pd.Series) -> str:
    best, best_v = None, -1.0
    for col in row.index:
        name = str(col)
        if not name.startswith("wd_"):
            continue
        v = row[col]
        if pd.isna(v):
            continue
        fv = float(v)
        if fv > best_v:
            best_v, best = fv, name[3:]
    if not best or best_v <= 0:
        return "--"
    return WD_CN.get(best, best)


def build_meteo_advice(env: dict) -> str:
    aqi = env.get("AQI")
    lvl = env.get("AQI_LEVEL") or "--"
    temp = env.get("TEMP")
    wspm = env.get("WSPM")
    wd = env.get("WD") or "风向暂缺"
    rh = env.get("RH")
    bits = []
    if isinstance(aqi, (int, float)) and aqi is not None:
        bits.append(f"当前站点 AQI {int(aqi)}（{lvl}）")
    else:
        bits.append("当前 AQI 暂缺")
    if isinstance(temp, (int, float)):
        if temp <= 0:
            bits.append(f"气温 {temp:.1f}℃，外出注意保暖防滑")
        elif temp >= 30:
            bits.append(f"气温 {temp:.1f}℃，避免长时间暴晒")
        else:
            bits.append(f"气温 {temp:.1f}℃，体感较为舒适")
    if isinstance(wspm, (int, float)):
        if wspm >= 5:
            bits.append(f"{wd} {wspm:.1f} m/s，风力有利于污染物扩散")
        elif wspm < 1.5:
            bits.append(f"{wd}偏弱（{wspm:.1f} m/s），近地面容易积聚")
        else:
            bits.append(f"{wd} {wspm:.1f} m/s")
    if isinstance(rh, (int, float)) and rh <= 25:
        bits.append(f"相对湿度约 {rh:.0f}%，空气偏干，注意补水")
    if isinstance(aqi, (int, float)):
        if aqi <= 50:
            act = "适合开窗通风和户外活动。"
        elif aqi <= 100:
            act = "正常出行即可，敏感人群减少路边久留。"
        elif aqi <= 150:
            act = "减少剧烈户外运动，哮喘或心肺不好的人出门戴口罩。"
        else:
            act = "尽量少出门、少开窗，外出请戴口罩，儿童老人宜待在室内。"
    else:
        act = "建议结合实时空气质量再安排出行。"
    return "，".join(bits) + "。" + act


_meteo_advice_cache: dict = {"key": None, "text": "", "ts": 0.0}


def build_meteo_advice_brief(env: dict) -> str:
    aqi = env.get("AQI")
    temp = env.get("TEMP")
    wspm = env.get("WSPM")
    if isinstance(aqi, (int, float)) and aqi > 150:
        return (
            "空气偏差且扩散条件一般，尽量少开窗、少在户外停留。外出添衣保暖并佩戴口罩，"
            "通勤选室内换乘。室内以温水补水为主，待空气好转再做短时通风。"
        )
    if isinstance(wspm, (int, float)) and wspm < 1.5:
        return (
            "风力偏弱、近地面容易积聚，开窗宜短、宜选背风时段。体感偏凉时添一件外衣，"
            "出行避免路边久留。室内保持补水，敏感人群减少户外停留。"
        )
    if isinstance(temp, (int, float)) and temp < 8:
        return (
            "体感偏凉，外出请添衣防风。空气尚可时可短时开窗换气，步行通勤缩短停留。"
            "室内温水补水即可，不宜安排剧烈户外运动。"
        )
    return (
        "气象条件总体平稳，适合短时开窗与日常出行。按体感增减衣物，空气较好时可适度户外活动。"
        "通勤注意防风，室内保持常规补水即可。"
    )


def meteo_ai_advice(env: dict, wait_llm: bool = True) -> str:
    fallback = build_meteo_advice_brief(env)
    key = (
        "v50-200",
        env.get("AQI_LEVEL"),
        env.get("WD"),
        env.get("TEMP"),
        env.get("WSPM"),
        env.get("RH"),
        env.get("PRES"),
        env.get("DEWP"),
        env.get("RAIN"),
        env.get("AQI"),
    )
    now = time.time()
    if _meteo_advice_cache.get("text") and _meteo_advice_cache.get("key") == key and now - float(_meteo_advice_cache.get("ts") or 0) < 1800:
        return str(_meteo_advice_cache["text"])
    if not llm_api_key():
        text = _clip_cn_advice(fallback, fallback, min_n=50, max_n=200)
        _meteo_advice_cache.update({"key": key, "text": text, "ts": now})
        return text
    if not wait_llm:
        snap = dict(env)
        _spawn_advice_job(f"meteo|{key}", lambda: meteo_ai_advice(snap, wait_llm=True))
        return fallback
    temp = env.get("TEMP")
    if isinstance(temp, (int, float)):
        feel = "偏冷" if temp < 8 else ("偏热" if temp > 28 else "尚可")
    else:
        feel = "未知"
    wspm = env.get("WSPM")
    wind = "静稳" if isinstance(wspm, (int, float)) and wspm < 1.5 else ("有风" if isinstance(wspm, (int, float)) else "未知")
    rh = env.get("RH")
    dry = "偏干" if isinstance(rh, (int, float)) and rh <= 30 else ("偏湿" if isinstance(rh, (int, float)) and rh >= 80 else "适中")
    facts = [
        f"空气等级：{env.get('AQI_LEVEL') or '未知'}",
        f"体感：{feel}",
        f"风力：{wind}",
        f"湿度：{dry}",
        f"风向：{env.get('WD') or '未知'}",
    ]
    try:
        text = _llm_complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是西小风环境气象页的出行防护建议助手。根据本页气温、风力、湿度与空气等级概况，"
                        "写一段五十至二百个汉字的书面建议，覆盖添衣、开窗、出行和补水。"
                        "绝对不要写出任何数字、浓度、AQI、风速或温湿度读数，卡片上已经有。"
                        "语气克制，可有一点温度，不要哦呀呢。只用普通中文，不要 Markdown。"
                    ),
                },
                {"role": "user", "content": "内部摘要（禁止复述）：\n" + "\n".join(facts)},
            ],
            max_tokens=320,
            temperature=0.4,
            timeout=PAGE_LLM_TIMEOUT,
            models=_page_llm_models(),
        )
        text = _plain_reply(text)
    except Exception as exc:
        LOGGER.warning("环境气象建议生成失败：%s", exc)
        text = fallback
    text = _clip_cn_advice(text, fallback, min_n=50, max_n=200)
    _meteo_advice_cache.update({"key": key, "text": text, "ts": now})
    return text


def build_pollutant_advice(pollutants: dict, aqi, lvl: str) -> str:
    labels = {
        "PM2.5": "细颗粒物 PM2.5",
        "PM10": "可吸入颗粒物 PM10",
        "SO2": "二氧化硫",
        "NO2": "二氧化氮",
        "CO": "一氧化碳",
        "O3": "臭氧",
    }
    bits = []
    if isinstance(aqi, (int, float)) and aqi is not None:
        bits.append(f"当前综合 AQI {int(aqi)}（{lvl}）")
    pm25 = pollutants.get("PM2.5")
    if isinstance(pm25, (int, float)):
        bits.append(f"PM2.5 为 {pm25:.1f} μg/m³")
    o3 = pollutants.get("O3")
    if isinstance(o3, (int, float)):
        bits.append(f"臭氧 {o3:.1f} μg/m³")
    no2 = pollutants.get("NO2")
    if isinstance(no2, (int, float)):
        bits.append(f"二氧化氮 {no2:.1f} μg/m³")
    high = []
    if isinstance(pm25, (int, float)) and pm25 > 75:
        high.append(labels["PM2.5"])
    pm10 = pollutants.get("PM10")
    if isinstance(pm10, (int, float)) and pm10 > 150:
        high.append(labels["PM10"])
    if isinstance(no2, (int, float)) and no2 > 100:
        high.append(labels["NO2"])
    if isinstance(o3, (int, float)) and o3 > 160:
        high.append(labels["O3"])
    if high:
        bits.append("相对偏高的是" + "、".join(high))
    else:
        bits.append("六项浓度总体处于较低水平")
    if isinstance(aqi, (int, float)):
        if aqi <= 50:
            act = "开窗通风、户外运动都可以，敏感人群仍建议关注午后臭氧变化。"
        elif aqi <= 100:
            act = "日常出行无妨，减少路边长时间停留；儿童老人避免剧烈户外运动。"
        elif aqi <= 150:
            act = "减少高强度户外活动，出门戴口罩，哮喘或心肺疾病患者少出门。"
        else:
            act = "尽量留在室内、关闭外窗，外出必须戴口罩，儿童老人避免出门。"
    else:
        act = "建议结合实时浓度安排出行。"
    return "，".join(bits) + "。" + act


_pollutant_advice_cache: dict = {"key": None, "text": "", "ts": 0.0}


def _band_pm25(v) -> str:
    if not isinstance(v, (int, float)):
        return "未知"
    if v <= 35:
        return "低"
    if v <= 75:
        return "中低"
    if v <= 115:
        return "偏高"
    return "高"


def _band_generic(v, low, mid) -> str:
    if not isinstance(v, (int, float)):
        return "未知"
    if v <= low:
        return "低"
    if v <= mid:
        return "中"
    return "偏高"


def build_pollutant_advice_brief(aqi, lvl: str) -> str:
    if isinstance(aqi, (int, float)) and aqi > 150:
        return "六项污染物总体偏高，宜减少开窗与户外停留，外出佩戴口罩，儿童老人尽量留在室内，通勤缩短路边暴露。"
    if isinstance(aqi, (int, float)) and aqi > 100:
        return "部分污染物偏高，宜减少高强度户外运动，出门佩戴口罩，室内短时通风即可，敏感人群少在交通干道停留。"
    if isinstance(aqi, (int, float)) and aqi > 50:
        return "六项浓度总体尚可，日常出行无妨。室内可短时开窗，儿童老人避免剧烈运动，路边不宜久留。"
    return "六项污染物总体较低，适合开窗换气与户外活动。敏感人群仍宜减少路边停留，午后避免长时间暴晒运动。"


def pollutant_ai_advice(pollutants: dict, aqi, lvl: str, wait_llm: bool = True) -> str:
    fallback = build_pollutant_advice_brief(aqi, lvl)
    key = (
        "v50-200",
        lvl,
        round(float(aqi), 1) if isinstance(aqi, (int, float)) else None,
        tuple((k, pollutants.get(k)) for k in ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")),
    )
    now = time.time()
    if _pollutant_advice_cache.get("text") and _pollutant_advice_cache.get("key") == key and now - float(_pollutant_advice_cache.get("ts") or 0) < 1800:
        return str(_pollutant_advice_cache["text"])
    if not llm_api_key():
        text = _clip_cn_advice(fallback, fallback, min_n=50, max_n=200)
        _pollutant_advice_cache.update({"key": key, "text": text, "ts": now})
        return text
    if not wait_llm:
        snap = dict(pollutants)
        _spawn_advice_job(f"pollutant|{key}", lambda: pollutant_ai_advice(snap, aqi, lvl, wait_llm=True))
        return fallback
    facts = [
        f"综合空气等级：{lvl or '未知'}",
        f"细颗粒物：{_band_pm25(pollutants.get('PM2.5'))}",
        f"可吸入颗粒物：{_band_generic(pollutants.get('PM10'), 50, 150)}",
        f"二氧化硫：{_band_generic(pollutants.get('SO2'), 50, 150)}",
        f"二氧化氮：{_band_generic(pollutants.get('NO2'), 40, 100)}",
        f"一氧化碳：{_band_generic(pollutants.get('CO'), 2000, 4000)}",
        f"臭氧：{_band_generic(pollutants.get('O3'), 100, 160)}",
    ]
    try:
        text = _llm_complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是西小风污染指数页的防护建议助手。根据本页六项污染物的高低概况，"
                        "写一段五十至二百个汉字的书面建议，覆盖开窗、出行、口罩和敏感人群。"
                        "绝对不要写出任何数字、浓度、AQI 或百分比，卡片上已经有读数。"
                        "语气克制，可有一点温度，不要哦呀呢。只用普通中文，不要 Markdown。"
                    ),
                },
                {"role": "user", "content": "内部摘要（禁止复述）：\n" + "\n".join(facts)},
            ],
            max_tokens=320,
            temperature=0.4,
            timeout=PAGE_LLM_TIMEOUT,
            models=_page_llm_models(),
        )
        text = _plain_reply(text)
    except Exception as exc:
        LOGGER.warning("污染指数建议生成失败：%s", exc)
        text = fallback
    text = _clip_cn_advice(text, fallback, min_n=50, max_n=200)
    _pollutant_advice_cache.update({"key": key, "text": text, "ts": now})
    return text


def aqi_level(pm25: float) -> tuple[str, str]:
    if pm25 <= 35:
        return "优", "green"
    if pm25 <= 75:
        return "良", "yellow"
    if pm25 <= 115:
        return "轻度污染", "orange"
    if pm25 <= 150:
        return "中度污染", "red"
    return "重度污染", "purple"


def aqi_short(pm25: float) -> str:
    if pm25 <= 35:
        return "优"
    if pm25 <= 75:
        return "良"
    if pm25 <= 115:
        return "轻微"
    if pm25 <= 150:
        return "中度"
    if pm25 <= 250:
        return "重度"
    return "严重"


def build_next2h_advice(last_obs: float, times: list[str], vals: list[float]) -> str:
    if not vals:
        return "未来两小时趋势暂不明，稍后查看。"
    h2 = float(vals[-1])
    lv2 = aqi_short(h2)
    delta = h2 - last_obs
    if lv2 in ("重度", "严重"):
        return "未来两小时空气转差，少出门少开窗。"
    if lv2 in ("中度", "轻微"):
        return "未来两小时空气一般，减少户外运动。"
    if delta > 8:
        return "未来两小时空气略转差，外出宜备口罩。"
    if delta < -8:
        return "未来两小时空气转好，可开窗并出行。"
    return "未来两小时空气平稳，宜开窗通风出行。"


_next2h_advice_cache: dict = {"key": None, "text": "", "ts": 0.0}


def next2h_ai_advice(last_obs: float, times: list[str], vals: list[float], latest=None) -> str:
    fallback = build_next2h_advice(last_obs, times, vals)
    if not vals:
        return fallback
    key = ("v30", round(float(last_obs), 1), tuple(round(float(v), 1) for v in vals))
    now = time.time()
    if _next2h_advice_cache.get("text") and _next2h_advice_cache.get("key") == key and now - float(_next2h_advice_cache.get("ts") or 0) < 600:
        return str(_next2h_advice_cache["text"])
    if not llm_api_key():
        _next2h_advice_cache.update({"key": key, "text": fallback, "ts": now})
        return fallback
    lv0, lv2 = aqi_short(last_obs), aqi_short(float(vals[-1]))
    delta = float(vals[-1]) - float(last_obs)
    if delta > 8:
        trend = "变差"
    elif delta < -8:
        trend = "好转"
    else:
        trend = "变化不大"
    lines = [f"当前等级：{lv0}", f"两小时后等级：{lv2}", f"趋势：{trend}"]
    if latest is not None:
        if pd.notna(latest.get("TEMP")):
            temp = float(latest["TEMP"])
            lines.append("体感偏冷" if temp < 8 else ("体感偏热" if temp > 28 else "体感尚可"))
        if pd.notna(latest.get("WSPM")):
            lines.append("有风" if float(latest["WSPM"]) >= 2 else "风小")
    try:
        text = _llm_complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是西小风总览右侧「未来2小时」小卡片的建议助手。"
                        "只根据未来两小时空气变化，写一句不超过三十个汉字的提醒，可涉及开窗、出门或口罩。"
                        "不要写出浓度、小时、AQI 数字或优/良等指标名。"
                        "语气克制书面，不要哦呀呢。只用普通中文，不要 Markdown。"
                    ),
                },
                {"role": "user", "content": "内部摘要（禁止复述）：\n" + "\n".join(lines)},
            ],
            max_tokens=80,
            temperature=0.4,
            timeout=PAGE_LLM_TIMEOUT,
            models=_page_llm_models(),
        )
        text = _plain_reply(text)
        if not text:
            text = fallback
    except Exception as exc:
        LOGGER.warning("未来两小时建议生成失败：%s", exc)
        text = fallback
    text = _clip_cn_advice(text, fallback, min_n=8, max_n=30)
    _next2h_advice_cache.update({"key": key, "text": text, "ts": now})
    return text


def next2h_block(hist: pd.DataFrame, blocking_ai: bool = False) -> dict:
    if hist is None or hist.empty:
        return {"hours": [], "advice": "未来两小时趋势暂不明，稍后查看。"}
    last_obs = float(hist["PM2.5"].iloc[-1])
    latest = hist.iloc[-1]
    times, vals = lstm_future(2)
    hours = [
        {
            "time": pd.Timestamp(t).strftime("%H:%M"),
            "pm25": round(float(v), 2),
            "level": aqi_short(v),
        }
        for t, v in zip(times, vals)
    ]
    pack = _advice_pack(current_station())
    if blocking_ai:
        advice = next2h_ai_advice(last_obs, times, vals, latest)
    else:
        advice = pack.get("next2h") or build_next2h_advice(last_obs, times, vals)
    return {"hours": hours, "advice": advice}


def build_advice(daily: list[dict]) -> str:
    vals = np.array([d["pm25"] for d in daily], dtype=float)
    peak = float(vals.max())
    peak_day = daily[int(vals.argmax())]["date"]
    mean_all = float(vals.mean())
    n_good = int((vals <= 35).sum())
    n_ok = int(((vals > 35) & (vals <= 75)).sum())
    n_light = int(((vals > 75) & (vals <= 115)).sum())
    n_mid = int(((vals > 115) & (vals <= 150)).sum())
    n_heavy = int((vals > 150).sum())
    n_pollute = n_light + n_mid + n_heavy
    head = vals[:5].mean()
    tail = vals[-5:].mean()
    if tail > head + 8:
        trend = "后期浓度总体走高，污染有加重趋势"
    elif tail < head - 8:
        trend = "后期浓度较前半段回落，空气质量有望转好"
    else:
        trend = "未来两周浓度波动为主，未出现单边急剧恶化"

    level, _ = aqi_level(peak)
    parts = [
        f"基于{STATION_SITES.get(current_station(), {}).get('short', '当前')}站点近周实况与 LSTM 滚动预测，未来一周 PM2.5 日均峰值约 {peak:.0f} μg/m³（{peak_day}，{level}），"
        f"15 日平均约 {mean_all:.0f} μg/m³。{trend}。",
        f"分级统计：优 {n_good} 天、良 {n_ok} 天、轻度污染 {n_light} 天、中度污染 {n_mid} 天、重度污染 {n_heavy} 天。",
    ]
    if n_pollute == 0:
        parts.append(
            "预测期内空气质量总体达标。建议公众保持正常户外活动，敏感人群仍可随身备用口罩，遇晨间静稳天气注意开窗通风时段。"
        )
    elif n_heavy > 0:
        parts.append(
            f"预测未来 15 天内有 {n_heavy} 天可能达到重度污染、合计 {n_pollute} 天出现轻度及以上污染。"
            "建议公众减少户外剧烈运动；儿童、老人及心肺疾病患者尽量留在室内并关闭外窗；外出必须佩戴 KN95 及以上口罩，"
            "室内可开启净化设备，避免高污染时段开窗。"
        )
    elif n_mid > 0:
        parts.append(
            f"预测未来 15 天内有 {n_pollute} 天轻度及以上污染（含 {n_mid} 天中度污染）。"
            "建议减少长时间高强度户外锻炼，敏感人群外出佩戴口罩，通勤避开早晚峰值时段。"
        )
    else:
        parts.append(
            f"预测未来 15 天内有 {n_light} 天轻度污染。建议公众减少户外剧烈运动，敏感人群外出佩戴口罩，"
            "学校与户外作业单位可适当缩短高强度暴露时间。"
        )
    return "".join(parts)


_advice_cache: dict = {"key": None, "text": "", "ts": 0.0}


def _dashboard_advice_facts(daily: list[dict], latest) -> str:
    lines: list[str] = []
    if latest is not None:
        _aqi, lvl = station_aqi(latest)
        lines.append(f"当前空气等级：{lvl}")
        if pd.notna(latest.get("TEMP")):
            temp = float(latest["TEMP"])
            if temp < 5:
                lines.append("体感：偏冷")
            elif temp < 12:
                lines.append("体感：微凉")
            elif temp > 28:
                lines.append("体感：偏热")
            else:
                lines.append("体感：舒适")
        if pd.notna(latest.get("WSPM")):
            lines.append("风力：有风" if float(latest["WSPM"]) >= 2 else "风力：风小")
    if daily:
        vals = np.array([d["pm25"] for d in daily], dtype=float)
        n_good = int((vals <= 35).sum())
        n_ok = int(((vals > 35) & (vals <= 75)).sum())
        n_light = int(((vals > 75) & (vals <= 115)).sum())
        n_mid = int(((vals > 115) & (vals <= 150)).sum())
        n_heavy = int((vals > 150).sum())
        head = float(vals[:5].mean())
        tail = float(vals[-5:].mean())
        if tail > head + 8:
            trend = "后期走高"
        elif tail < head - 8:
            trend = "后期转好"
        else:
            trend = "总体平稳"
        lines.append(f"未来两周趋势：{trend}")
        lines.append(f"等级分布：优{n_good} 良{n_ok} 轻污{n_light} 中污{n_mid} 重污{n_heavy}")
        _, peak_lvl = aqi_level(float(vals.max()))
        lines.append(f"峰值等级：{peak_lvl}")
    return "\n".join(lines) if lines else "数据不足"


def build_advice_brief(daily: list[dict]) -> str:
    if not daily:
        return "饮食宜清淡少油烟并注意补水，衣着按体感及时添减，室内可开窗换气，出行适合步行或短途通勤。"
    vals = np.array([d["pm25"] for d in daily], dtype=float)
    n_pollute = int((vals > 75).sum())
    n_heavy = int((vals > 150).sum())
    n_mid = int(((vals > 115) & (vals <= 150)).sum())
    if n_heavy > 0:
        return "饮食避免煎炒油烟，外出添衣并佩戴口罩，室内少开窗可辅以净化，通勤减少久留户外。"
    if n_mid > 0:
        return "饮食清淡少油烟，衣着保暖备用口罩，室内短时通风即可，出行避开早晚高峰、减少剧烈运动。"
    if n_pollute > 0:
        return "饮食清淡并多喝水，按气温增减衣物，室内可短时开窗，出行正常但剧烈运动宜改室内。"
    return "饮食保持清淡补水，衣着按凉意添一件，室内宜开窗换气，出行散步和通勤都较适宜。"


def _clip_cn_advice(text: str, fallback: str, min_n: int = 20, max_n: int = 120) -> str:
    def compact(s: str) -> str:
        return re.sub(r"\s+", "", str(s or ""))

    body = str(text or "").strip()
    if len(compact(body)) < min_n:
        body = str(fallback or "").strip()
    packed = compact(body)
    if len(packed) <= max_n:
        return body
    cut = packed[:max_n]
    for mark in ("。", "；", "！", "，"):
        pos = cut.rfind(mark)
        if pos >= min_n - 1:
            return cut[: pos + 1]
    return cut


def dashboard_health_advice(daily: list[dict], wait_llm: bool = True) -> str:
    latest = None
    try:
        hist = latest_history(24)
        if hist is not None and not hist.empty:
            latest = hist.iloc[-1]
    except Exception:
        latest = None
    key = ("v-eatwear-120",) + tuple((str(d.get("date")), round(float(d.get("pm25") or 0), 1)) for d in (daily or [])[:15])
    now = time.time()
    if _advice_cache.get("text") and _advice_cache.get("key") == key and now - float(_advice_cache.get("ts") or 0) < 1800:
        return str(_advice_cache["text"])
    fallback = build_advice_brief(daily)
    if not llm_api_key():
        _advice_cache.update({"key": key, "text": fallback, "ts": now})
        return fallback
    if not wait_llm:
        snap = list(daily or [])
        _spawn_advice_job(f"dashboard|{key}", lambda: dashboard_health_advice(snap, wait_llm=True))
        return fallback
    facts = _dashboard_advice_facts(daily, latest)
    try:
        text = _llm_complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是西小风总览页的健康建议助手。写一段二十至一百二十字的书面建议，必须覆盖吃、穿、住、行："
                        "吃指清淡饮食或少油烟补水，穿指增减衣物，住指开窗通风或少开窗，行指出行通勤或运动。"
                        "绝对不要写出任何数字、浓度、AQI、日期、百分比或天数统计。"
                        "语气克制，可有一点温度，不要口语撒娇，不要用哦、呀、呢。只用普通中文，不要 Markdown。"
                    ),
                },
                {"role": "user", "content": "内部摘要（禁止复述其中的数字和天数）：\n" + facts},
            ],
            max_tokens=280,
            temperature=0.4,
            timeout=PAGE_LLM_TIMEOUT,
            models=_page_llm_models(),
        )
        text = _clip_cn_advice(_plain_reply(text), fallback)
    except Exception as exc:
        LOGGER.warning("总览健康建议生成失败：%s", exc)
        text = fallback
    text = _clip_cn_advice(text, fallback)
    _advice_cache.update({"key": key, "text": text, "ts": now})
    return text


@torch.no_grad()
def model_hindcast(hist: pd.DataFrame) -> tuple[list[str], list[float]]:
    """到期预测：每个历史小时只用当时已有的过去 24 小时，预测该小时（现已有实况可对照）。"""
    assert state.model is not None and state.scaler is not None
    if len(hist) <= WINDOW_SIZE:
        return [], []
    scaled = scale_frame(hist, state.scaler, state.feature_cols)
    windows = np.stack([scaled[i - WINDOW_SIZE : i] for i in range(WINDOW_SIZE, len(hist))])
    x = torch.tensor(windows, dtype=torch.float32, device=state.device)
    state.model.eval()
    y_scaled = state.model(x).cpu().numpy().reshape(-1)
    y_real = inverse_pm25(y_scaled, state.scaler)
    dt = pd.to_datetime(pd.Series(hist["datetime"].iloc[WINDOW_SIZE:].to_numpy()))
    times = dt.dt.strftime("%Y-%m-%d %H:%M").tolist()
    preds = [round(max(0.0, float(v)), 2) for v in y_real]
    return times, preds


@torch.no_grad()
def autoregressive_forecast(hist: pd.DataFrame, n_hours: int = HORIZON_HOURS) -> tuple[list[str], list[float]]:
    """短时 1 步 LSTM 滚动。非 PM2.5 协变量冻结为末小时，只推进周期特征，避免假日变化把预测抬飞。"""
    assert state.model is not None and state.scaler is not None
    if n_hours <= 0:
        return [], []
    seed = hist.dropna(subset=state.feature_cols).sort_values("datetime")
    if len(seed) < WINDOW_SIZE:
        return [], []
    window = scale_frame(seed.tail(WINDOW_SIZE), state.scaler, state.feature_cols)
    last_dt = pd.Timestamp(seed["datetime"].iloc[-1])
    times: list[str] = []
    preds: list[float] = []
    state.model.eval()

    for step in range(n_hours):
        x = torch.tensor(window[np.newaxis, ...], dtype=torch.float32, device=state.device)
        y_scaled = float(state.model(x).cpu().numpy().reshape(-1)[0])
        y_real = max(0.0, float(inverse_pm25(np.array([y_scaled]), state.scaler)[0]))
        next_dt = last_dt + timedelta(hours=step + 1)
        next_row = apply_scaled_fields(
            window[-1],
            {"PM2.5": y_real, **cyclic_raw(next_dt)},
            state.scaler,
            state.feature_cols,
        )
        window = np.vstack([window[1:], next_row])
        times.append(next_dt.strftime("%Y-%m-%d %H:%M"))
        preds.append(round(y_real, 2))
    return times, preds


def _future_driver_frame(hist: pd.DataFrame, n_hours: int) -> tuple[pd.DataFrame, list[float]]:
    """将 CAMS 日趋势缩放到本站并插值为小时序列，供一步 LSTM 滚动使用。"""
    seed = hist.dropna(subset=state.feature_cols).sort_values("datetime")
    look = seed.tail(min(len(seed), 15 * 24))
    last_dt = pd.Timestamp(seed["datetime"].iloc[-1])
    last_obs = float(pd.to_numeric(seed["PM2.5"], errors="coerce").iloc[-1])
    pm = pd.to_numeric(look["PM2.5"], errors="coerce").dropna()
    lo = max(6.0, float(np.nanpercentile(pm, 25)))
    hi = min(88.0, max(float(np.nanpercentile(pm, 90)), lo + 28.0))

    knots_t: list[float] = []
    knots_y: list[float] = []
    raw_pairs: list[tuple[pd.Timestamp, float]] = []
    aqi_id = STATION_SITES.get(current_station(), {}).get("aqi_id") or "1416A"
    for item in load_mirror_forecast(station_id=aqi_id):
        try:
            raw_pairs.append((pd.Timestamp(item["date"]), float(item["pm25"])))
        except (TypeError, ValueError, KeyError):
            continue
    if len(raw_pairs) >= 2:
        vals = [v for _, v in raw_pairs]
        cmin, cmax = min(vals), max(vals)
        span = (cmax - cmin) or 1.0
        for t0, v in raw_pairs:
            knots_t.append((t0 + pd.Timedelta(hours=12)).timestamp())
            knots_y.append(lo + (v - cmin) / span * (hi - lo))
    else:
        level = float(pm.tail(72).mean()) if len(pm) else 20.0
        for i in range(8):
            knots_t.append((last_dt + timedelta(hours=12 + 24 * i)).timestamp())
            knots_y.append(level)

    cams_end = knots_t[-1] if knots_t else (last_dt + timedelta(hours=72)).timestamp()
    need_until = (last_dt + timedelta(hours=n_hours + 12)).timestamp()
    mid = float(np.median(knots_y)) if knots_y else 20.0
    delta = (knots_y[-1] - knots_y[-2]) if len(knots_y) >= 2 else 0.0
    extra_i = 1
    while knots_t and knots_t[-1] < need_until:
        decay = 0.55**extra_i
        blend = min(0.65, 0.22 * extra_i)
        y_new = (1.0 - blend) * (knots_y[-1] + decay * delta) + blend * mid
        y_new = float(np.clip(y_new, lo, hi))
        if abs(y_new - knots_y[-1]) < 3.0:
            y_new = float(np.clip(knots_y[-1] + (5.0 if extra_i % 2 else -5.0), lo, hi))
        knots_t.append(knots_t[-1] + 24 * 3600)
        knots_y.append(y_new)
        extra_i += 1

    tmp = look.copy()
    tmp["hour"] = pd.to_datetime(tmp["datetime"]).dt.hour
    hod = tmp.groupby("hour")["PM2.5"].median()
    hod_rel = (hod / max(float(hod.median()), 1.0)).clip(0.82, 1.22)
    profiles = hour_of_day_profiles(look)
    roll = pd.to_numeric(look["PM2.5"], errors="coerce").rolling(24, min_periods=6).mean()
    irreg = (pd.to_numeric(look["PM2.5"], errors="coerce") - roll).fillna(0.0).to_numpy(dtype=float)
    irreg = np.clip(irreg, -16.0, 20.0)

    drivers: list[float] = []
    rows: list[dict] = []
    kt = np.asarray(knots_t, dtype=float)
    ky = np.asarray(knots_y, dtype=float)
    for step in range(n_hours):
        next_dt = last_dt + timedelta(hours=step + 1)
        ts = pd.Timestamp(next_dt).timestamp()
        daily = float(np.interp(ts, kt, ky, left=ky[0], right=ky[-1]))
        rel = float(hod_rel.get(int(next_dt.hour), 1.0))
        if ts > cams_end:
            fade = math.exp(-(ts - cams_end) / (16.0 * 3600.0))
            rel = 1.0 + (rel - 1.0) * fade
        y_drv = max(0.0, daily * rel)
        if ts > cams_end and len(irreg):
            idx = step if step < len(irreg) else (step % len(irreg))
            y_drv += 0.55 * float(irreg[idx])
        if step < 8:
            w = (step + 1) / 8.0
            y_drv = (1.0 - w) * last_obs + w * y_drv
        drivers.append(max(0.0, y_drv))
        rec: dict = {"datetime": next_dt, "PM2.5": y_drv, **cyclic_raw(next_dt)}
        for key, val in profiles.get(int(next_dt.hour), {}).items():
            if key != "PM2.5" and key in state.feature_cols and val is not None:
                rec[key] = float(val)
        rows.append(rec)
    future = pd.DataFrame(rows)
    for col in state.feature_cols:
        fill = float(seed[col].iloc[-1])
        if col not in future.columns:
            future[col] = fill
        else:
            future[col] = future[col].fillna(fill)
    return future, drivers


@torch.no_grad()
def _connected_lstm(hist: pd.DataFrame, n_hours: int) -> tuple[list[str], list[float]]:
    """到期/未到期共用 1 步 LSTM：未来窗口走缩放后的趋势，偏差限制在回测量级。"""
    assert state.model is not None and state.scaler is not None
    if n_hours <= 0:
        return [], []
    seed = hist.dropna(subset=state.feature_cols).sort_values("datetime")
    if len(seed) < WINDOW_SIZE:
        return [], []
    future, drivers = _future_driver_frame(seed, n_hours)
    cols = ["datetime", *state.feature_cols]
    extended = pd.concat([seed.tail(WINDOW_SIZE)[cols], future[cols]], ignore_index=True)
    times, lstm_preds = model_hindcast(extended)
    last_dt = pd.Timestamp(seed["datetime"].iloc[-1])
    out_t: list[str] = []
    out_v: list[float] = []
    for i in range(n_hours):
        if i < len(times):
            out_t.append(times[i])
        else:
            out_t.append((last_dt + timedelta(hours=i + 1)).strftime("%Y-%m-%d %H:%M"))
        d = drivers[i]
        p = float(lstm_preds[i]) if i < len(lstm_preds) else d
        y = d + max(-14.0, min(16.0, p - d))
        out_v.append(round(min(110.0, max(0.0, y)), 2))
    return out_t, out_v


def future_forecast(hist: pd.DataFrame, n_hours: int) -> dict:
    """橙色与绿线同一模型：1 步 LSTM 从最后观测滚动外推，不再贴历史相似。"""
    n_hours = max(0, min(int(n_hours), HORIZON_HOURS))
    last_dt = pd.Timestamp(pd.to_datetime(hist["datetime"]).iloc[-1])
    times_lstm, v_lstm = _connected_lstm(hist, n_hours) if n_hours else ([], [])
    times: list[str] = []
    lstm_pad: list[float | None] = []
    for step in range(n_hours):
        if step < len(times_lstm):
            times.append(times_lstm[step])
            lstm_pad.append(v_lstm[step])
        else:
            nxt = last_dt + timedelta(hours=step + 1)
            times.append(nxt.strftime("%Y-%m-%d %H:%M"))
            lstm_pad.append(None)
    return {
        "times": times,
        "lstm": lstm_pad,
        "cams": [None] * n_hours,
        "outlook": [None] * n_hours,
        "source": "lstm",
    }


def _forecast_bundle() -> dict:
    key = current_station()
    if state.forecast_by_station is None:
        state.forecast_by_station = {}
    cache = state.forecast_by_station.setdefault(key, {})
    bundle = cache.get("bundle")
    if bundle is None:
        bundle = future_forecast(latest_history(HISTORY_HOURS, key), HORIZON_HOURS)
        cache["bundle"] = bundle
    return bundle


def lstm_future(n_hours: int) -> tuple[list[str], list[float]]:
    """只返回 LSTM 负责的小时（最多 24h）。"""
    n_hours = max(0, min(int(n_hours), LSTM_ROLL_HOURS, HORIZON_HOURS))
    if n_hours == 0:
        return [], []
    bundle = _forecast_bundle()
    vals = [v for v in bundle["lstm"][:n_hours] if v is not None]
    return bundle["times"][: len(vals)], vals


def combined_future(n_hours: int) -> tuple[list[str], list[float]]:
    """LSTM + 其后趋势参考，供 3/7/15 日轴使用。"""
    n_hours = max(0, min(int(n_hours), HORIZON_HOURS))
    if n_hours == 0:
        return [], []
    bundle = _forecast_bundle()
    times = bundle["times"][:n_hours]
    vals: list[float] = []
    cams_list = bundle.get("cams") or []
    for i in range(n_hours):
        y = cams_list[i] if i < len(cams_list) else None
        if y is None and i < len(bundle["lstm"]):
            y = bundle["lstm"][i]
        if y is None and i < len(bundle["outlook"]):
            y = bundle["outlook"][i]
        vals.append(float(y) if y is not None else 0.0)
    return times, vals


def pack_chart_future(n_hist: int, last_obs: float, fc_hours: int):
    bundle = _forecast_bundle()
    fc_t = bundle["times"][:fc_hours]
    cams = list(bundle.get("cams") or [])[:fc_hours]
    lstm = list(bundle["lstm"][:fc_hours])
    outlook = list(bundle["outlook"][:fc_hours])
    orange = lstm if any(v is not None for v in lstm) else cams
    forecast = ([None] * (n_hist - 1) + [last_obs] + orange) if n_hist else orange
    outlook_s = ([None] * n_hist + outlook) if n_hist else outlook
    return fc_t, forecast, outlook_s, bundle.get("source") or "lstm"


lstm_future_forecast = lstm_future


def climatology_forecast(hist: pd.DataFrame, metric: str, n_hours: int) -> tuple[list[str], list[float]]:
    """按历史同时刻均值外推，并让近端水平逐步回到中长期平均，避免假周期振荡。"""
    if n_hours <= 0:
        return [], []
    tmp = hist.copy()
    tmp["datetime"] = pd.to_datetime(tmp["datetime"])
    ref = tmp.tail(min(len(tmp), 7 * 24)).copy()
    ref["hour"] = ref["datetime"].dt.hour
    profile = ref.groupby("hour")[metric].mean().to_dict()
    clim_mean = float(ref[metric].mean())
    recent_mean = float(tmp.tail(24)[metric].mean()) if len(tmp) else clim_mean
    scale0 = (recent_mean / clim_mean) if clim_mean else 1.0
    last_dt = pd.Timestamp(tmp["datetime"].iloc[-1])
    times: list[str] = []
    preds: list[float] = []
    for step in range(n_hours):
        nxt = last_dt + timedelta(hours=step + 1)
        base = float(profile.get(int(nxt.hour), clim_mean))
        scale = math.exp(-step / (24 * 5)) * scale0 + (1 - math.exp(-step / (24 * 5)))
        y = base * scale
        if metric not in ("TEMP", "DEWP"):
            y = max(0.0, y)
        times.append(nxt.strftime("%Y-%m-%d %H:%M"))
        preds.append(round(float(y), 2))
    return times, preds


def hybrid_forecast(hist: pd.DataFrame, metric: str, n_hours: int) -> tuple[list[str], list[float]]:
    """近 24 小时用 LSTM 滚动，其后接日变化外推，并在交接处平滑过渡。"""
    clim_t, clim_v = climatology_forecast(hist, metric, n_hours)
    if n_hours <= 0:
        return [], []
    if metric != "PM2.5":
        return clim_t, clim_v
    ar_n = min(LSTM_ROLL_HOURS, n_hours)
    _, ar_v = autoregressive_forecast(hist, ar_n)
    mixed = list(clim_v)
    blend = 8
    for i, y in enumerate(ar_v):
        if i < ar_n - blend:
            mixed[i] = y
        else:
            w = (ar_n - 1 - i) / max(blend - 1, 1)
            mixed[i] = w * y + (1 - w) * clim_v[i]
        if mixed[i] < 0:
            mixed[i] = 0.0
        mixed[i] = round(float(mixed[i]), 2)
    return clim_t, mixed


def hash_password(password: str) -> str:
    return hashlib.sha256(f"hourglass|{password}".encode("utf-8")).hexdigest()


def canon_place(city: str | None, station: str | None) -> tuple[str, str] | None:
    city_key = CITY_ALIASES.get(str(city or "").strip(), str(city or "").strip())
    station_key = STATION_ALIASES.get(str(station or "").strip(), str(station or "").strip())
    if city_key in LOCATIONS and station_key in LOCATIONS[city_key]:
        return city_key, station_key
    return None


def place_for_user(user: dict | None) -> tuple[str, str]:
    found = canon_place((user or {}).get("city"), (user or {}).get("station"))
    return found or (DEFAULT_CITY, DEFAULT_STATION)


def place_from_request(request: Request) -> tuple[str, str]:
    found = canon_place(request.query_params.get("city"), request.query_params.get("station"))
    if not found:
        found = place_for_user(user_from_request(request))
    set_active_station(found[1])
    return found


def stamp_place(payload: dict, city: str, station: str) -> dict:
    payload["city"] = city
    payload["station"] = station
    return payload


def default_user() -> dict:
    return {
        "username": "demo",
        "password_hash": hash_password("demo123"),
        "display_name": "演示用户",
        "email": "",
        "phone": "",
        "city": DEFAULT_CITY,
        "station": DEFAULT_STATION,
        "notify_aqi": True,
        "default_hist_days": "15",
        "default_forecast_days": "1",
        "role": "admin",
    }


def new_user(username: str, password: str, display_name: str = "") -> dict:
    user = default_user()
    user["username"] = username
    user["password_hash"] = hash_password(password)
    user["display_name"] = (display_name or username).strip() or username
    user["role"] = "user"
    return user


def load_users() -> dict:
    if not USER_PATH.exists():
        demo = default_user()
        users = {demo["username"]: demo}
        save_users(users)
        return users
    data = json.loads(USER_PATH.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("users"), dict):
        users = data["users"]
    elif isinstance(data, dict) and data.get("username"):
        base = default_user()
        base.update(data)
        users = {base["username"]: base}
        save_users(users)
        return users
    else:
        return {}
    changed = False
    for username, user in users.items():
        city, station = place_for_user(user)
        if user.get("city") != city or user.get("station") != station:
            user["city"] = city
            user["station"] = station
            changed = True
        role = "admin" if username == "demo" else (user.get("role") or "user")
        if username != "demo" and role == "admin":
            role = "user"
        if user.get("role") != role:
            user["role"] = role
            changed = True
    if changed:
        save_users(users)
    return users


def save_users(users: dict) -> None:
    USER_PATH.parent.mkdir(parents=True, exist_ok=True)
    USER_PATH.write_text(json.dumps({"users": users}, ensure_ascii=False, indent=2), encoding="utf-8")


def get_user(username: str) -> dict | None:
    return load_users().get(username)


def save_user(user: dict) -> None:
    users = load_users()
    users[user["username"]] = user
    save_users(users)


def public_user(user: dict) -> dict:
    return {k: v for k, v in user.items() if k not in ("password_hash", "aqi_watch")}


def sign_session(username: str) -> str:
    sig = hmac.new(AUTH_SECRET.encode("utf-8"), username.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{username}.{sig}"


def user_from_request(request: Request) -> dict | None:
    token = request.cookies.get(AUTH_COOKIE)
    if not token or "." not in token:
        return None
    username, sig = token.split(".", 1)
    expect = hmac.new(AUTH_SECRET.encode("utf-8"), username.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expect):
        return None
    return get_user(username)


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path.startswith("/static") or path in ("/login", "/api/login", "/api/register"):
            response = await call_next(request)
            if path.startswith("/static"):
                response.headers.setdefault("Cache-Control", "public, max-age=604800")
            return response
        if user_from_request(request) is None:
            if path.startswith("/api/"):
                return JSONResponse({"detail": "未登录"}, status_code=401)
            return RedirectResponse("/login", status_code=302)
        return await call_next(request)


def load_resources() -> None:
    ensure_data_dirs()
    load_users()
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    state.feature_cols = list(meta["feature_cols"])
    state.scaler = joblib.load(SCALER_PATH)
    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PM25LSTM()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=state.device, weights_only=True))
    model.to(state.device)
    model.eval()
    state.model = model
    df = pd.read_csv(CLEAN_CSV)
    df["datetime"] = pd.to_datetime(df["datetime"])
    state.df = df.sort_values("datetime").reset_index(drop=True)
    state.live_ingested = False
    state.ingested_rows = 0
    state.live_frames = {}
    state.forecast_by_station = {}
    state.archive_end = pd.Timestamp(state.df["datetime"].max())
    state.forecast_cache = {}
    state.eval_df = build_eval_frame()
    restore_live_archive()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_resources()
    poller = asyncio.create_task(realtime_poll_loop())
    try:
    yield
    finally:
        poller.cancel()
        try:
            await poller
        except asyncio.CancelledError:
            pass


app = FastAPI(title="城市空气质量智能预测系统", lifespan=lifespan)
app.add_middleware(AuthMiddleware)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _page(request: Request, name: str, template: str):
    user = user_from_request(request)
    return templates.TemplateResponse(
        request,
        template,
        {"page": name, "role": (user or {}).get("role") or "user"},
    )


def require_admin(request: Request) -> dict:
    user = user_from_request(request)
    if not user or user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return _page(request, "dashboard", "index.html")


@app.get("/predict", response_class=HTMLResponse)
async def page_predict(request: Request):
    return _page(request, "predict", "predict.html")


@app.get("/pollutants", response_class=HTMLResponse)
async def page_pollutants(request: Request):
    return _page(request, "pollutants", "pollutants.html")


@app.get("/meteo", response_class=HTMLResponse)
async def page_meteo(request: Request):
    return _page(request, "meteo", "meteo.html")


@app.get("/history", response_class=HTMLResponse)
async def page_history(request: Request):
    return _page(request, "history", "history.html")


@app.get("/profile", response_class=HTMLResponse)
async def page_profile(request: Request):
    return _page(request, "profile", "profile.html")


@app.get("/butler", response_class=HTMLResponse)
async def page_butler(request: Request):
    return templates.TemplateResponse(request, "butler.html", {"page": "butler"})


@app.get("/ai-admin", response_class=HTMLResponse)
async def page_ai_admin(request: Request):
    user = user_from_request(request)
    if not user or user.get("role") != "admin":
        return RedirectResponse("/", status_code=302)
    return _page(request, "ai-admin", "ai_admin.html")


@app.get("/login", response_class=HTMLResponse)
async def page_login(request: Request):
    if user_from_request(request):
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(request, "login.html", {"page": "login"})


@app.post("/api/login")
async def api_login(request: Request):
    body = await request.json()
    username = str(body.get("username") or "").strip()
    password = str(body.get("password") or "")
    user = get_user(username)
    if not user or hash_password(password) != user.get("password_hash"):
        raise HTTPException(status_code=401, detail="账号或密码不正确")
    resp = JSONResponse({"ok": True, "user": public_user(user)})
    cookie_kw = {"httponly": True, "samesite": "lax"}
    if body.get("remember"):
        cookie_kw["max_age"] = 30 * 24 * 3600
    resp.set_cookie(AUTH_COOKIE, sign_session(user["username"]), **cookie_kw)
    return resp


@app.post("/api/register")
async def api_register(request: Request):
    body = await request.json()
    username = str(body.get("username") or "").strip()
    password = str(body.get("password") or "")
    confirm = str(body.get("confirm") or "")
    display_name = str(body.get("display_name") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_]{3,20}", username):
        raise HTTPException(status_code=400, detail="账号需为 3–20 位字母、数字或下划线")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="密码至少 6 位")
    if password != confirm:
        raise HTTPException(status_code=400, detail="两次输入的密码不一致")
    users = load_users()
    if username in users:
        raise HTTPException(status_code=409, detail="该账号已被注册")
    user = new_user(username, password, display_name)
    save_user(user)
    resp = JSONResponse({"ok": True, "user": public_user(user)})
    resp.set_cookie(
        AUTH_COOKIE,
        sign_session(user["username"]),
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
    )
    return resp


@app.post("/api/logout")
async def api_logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(AUTH_COOKIE)
    return resp


@app.get("/api/me")
async def api_me(request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    return public_user(user)


@app.post("/api/profile")
async def api_profile(request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    body = await request.json()
    user["display_name"] = str(body.get("display_name") or user["display_name"]).strip() or user["username"]
    user["email"] = str(body.get("email") or "").strip()
    user["phone"] = str(body.get("phone") or "").strip()
    place = canon_place(body.get("city"), body.get("station"))
    if not place:
        raise HTTPException(status_code=400, detail="请选择系统支持的城市与观测站")
    user["city"], user["station"] = place
    user["notify_aqi"] = bool(body.get("notify_aqi"))
    hist = str(body.get("default_hist_days") or user.get("default_hist_days") or "15")
    fut = str(body.get("default_forecast_days") or user.get("default_forecast_days") or "1")
    if hist in ("7", "15", "30"):
        user["default_hist_days"] = hist
    if fut in ("1", "3", "5", "7"):
        user["default_forecast_days"] = fut
    new_pw = str(body.get("new_password") or "")
    if new_pw:
        old_pw = str(body.get("old_password") or "")
        if hash_password(old_pw) != user.get("password_hash"):
            raise HTTPException(status_code=400, detail="当前密码不正确")
        if len(new_pw) < 6:
            raise HTTPException(status_code=400, detail="新密码至少 6 位")
        user["password_hash"] = hash_password(new_pw)
    save_user(user)
    return {"ok": True, "user": public_user(user)}


@app.post("/api/place")
async def api_place(request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    body = await request.json()
    place = canon_place(body.get("city"), body.get("station"))
    if not place:
        raise HTTPException(status_code=400, detail="请选择系统支持的城市与观测站")
    user["city"], user["station"] = place
    save_user(user)
    return {"ok": True, "user": public_user(user)}


@app.get("/api/meta")
async def get_meta():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return {
        "station": current_station(),
        "window_size": meta.get("window_size", 24),
        "horizon": meta.get("horizon", 1),
        "feature_cols": meta.get("feature_cols", state.feature_cols),
        "target_col": meta.get("target_col", "PM2.5"),
        "live_ingested": state.live_ingested,
        "ingested_rows": state.ingested_rows,
        "rows": 0 if state.df is None else int(len(state.df)),
        "model_path": str(MODEL_PATH.name),
        "scaler_path": str(SCALER_PATH.name),
        "dataset_path": str(CLEAN_CSV.name),
        "live_path": ",".join(site["csv"].name for site in STATION_SITES.values()),
        "poll_interval_min": POLL_INTERVAL_SEC // 60,
        "last_poll_at": state.last_poll_at,
        "last_poll_ok": state.last_poll_ok,
        "last_poll_error": state.last_poll_error,
    }


def _rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    if len(y_true) == 0:
        return 0.0, 0.0
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    return round(rmse, 3), round(mae, 3)


_LIVE_WEATHER_CACHE: dict = {}
WMO_WEATHER_CN = {
    0: "晴",
    1: "晴间多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾",
    51: "毛毛雨",
    53: "毛毛雨",
    55: "毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "阵雨",
    81: "阵雨",
    82: "暴雨",
    95: "雷阵雨",
    96: "雷阵雨",
    99: "雷阵雨",
}


def _open_meteo_for(station: str) -> dict:
    meta = STATION_SITES.get(station) or STATION_SITES[DEFAULT_STATION]
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={meta['lat']}&longitude={meta['lon']}"
        "&current=temperature_2m,weather_code"
        "&timezone=Asia%2FShanghai"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "xxf-weather/1.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    cur = data.get("current") or {}
    code = int(cur.get("weather_code") or 0)
    return {
        "ok": True,
        "temp": round(float(cur.get("temperature_2m")), 1) if cur.get("temperature_2m") is not None else None,
        "weather": WMO_WEATHER_CN.get(code, "多云"),
        "weather_code": f"wmo{code}",
        "obs_time": str(cur.get("time") or ""),
        "source": "open-meteo",
    }


def _live_weather_from_sk(sk: dict) -> dict | None:
    if not sk:
        return None
    temp_raw = sk.get("temp")
    try:
        temp = float(temp_raw) if temp_raw not in (None, "") else None
    except (TypeError, ValueError):
        temp = None
    weather = str(sk.get("weather") or sk.get("weatherinfo") or "").strip()
    if temp is None and not weather:
        return None
    return {
        "ok": True,
        "temp": temp,
        "weather": weather or "晴",
        "weather_code": str(sk.get("weathercode") or ""),
        "obs_time": str(sk.get("time") or ""),
        "source": "weather.com.cn",
    }


@app.get("/api/live_weather")
async def api_live_weather(request: Request):
    """实时天气：直连天气网/Open-Meteo，不读写本地数据集。"""
    city, station = place_from_request(request)
    now = time.time()
    cached = _LIVE_WEATHER_CACHE.get(station)
    if cached and now - float(cached.get("t") or 0) < 90 and cached.get("data"):
        payload = dict(cached["data"])
        payload["city"] = city
        payload["station"] = station
        return payload
    payload = None
    city_code = STATION_SITES.get(station, {}).get("city_code")
    try:
        sk = await asyncio.to_thread(fetch_city_weather, city_code)
        payload = _live_weather_from_sk(sk)
    except Exception as exc:
        LOGGER.warning("天气网实况失败：%s", exc)
    if payload is None:
        try:
            payload = await asyncio.to_thread(_open_meteo_for, station)
        except Exception as exc:
            LOGGER.warning("Open-Meteo 实况失败：%s", exc)
            raise HTTPException(status_code=502, detail="实时天气获取失败") from exc
    payload["city"] = city
    payload["station"] = station
    _LIVE_WEATHER_CACHE[station] = {"t": now, "data": payload}
    return payload


@app.get("/api/locations")
async def api_locations():
    return {"locations": LOCATIONS, "default_city": DEFAULT_CITY, "default_station": DEFAULT_STATION}


@app.get("/api/chart")
async def api_chart(request: Request, metric: str = "PM2.5", hist_days: int = 15, forecast_days: int = 7):
    """历史：1 步 LSTM 回测；未来 24h 为 LSTM，其后为趋势参考。"""
    hist_days = max(1, min(int(hist_days), 30))
    if int(forecast_days) not in (1, 3, 5, 7):
        forecast_days = 1
    else:
        forecast_days = int(forecast_days)
    if metric not in SERIES_COLS:
        metric = "PM2.5"
    city, station = place_from_request(request)

    hist_hours = hist_days * 24
    fc_hours = forecast_days * 24

    if metric != "PM2.5":
        full = latest_history(hist_hours)
        full["datetime"] = pd.to_datetime(full["datetime"])
        times = full["datetime"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        vals = [round(float(v), 2) for v in full[metric]]
        return stamp_place({
            "metric": metric,
            "hist_days": hist_days,
            "forecast_days": 0,
            "axis": times,
            "real": vals,
            "hindcast": [],
            "forecast": [],
            "outlook": [],
            "split_label": "",
            "has_model": False,
            "rmse": None,
            "mae": None,
            "forecast_note": "该指标无 LSTM 输出，仅显示真实观测",
        }, city, station)

    if station_live_frame(station) is not None:
        hist = latest_history(hist_hours, station)
        hist["datetime"] = pd.to_datetime(hist["datetime"])
        axis = hist["datetime"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        real = [round(float(v), 2) for v in hist["PM2.5"]]
        hc_t, hc_v = model_hindcast(hist)
        hc_map = dict(zip(hc_t, hc_v))
        hindcast = [hc_map.get(t) for t in axis]
        aligned = [(yt, yp) for yt, yp in zip(real, hindcast) if yp is not None]
        rmse, mae = (
            _rmse_mae(np.array([a[0] for a in aligned]), np.array([a[1] for a in aligned]))
            if aligned
            else (None, None)
        )
        n_hist = len(axis)
        last_obs = real[-1] if real else 0.0
        fc_t, forecast, outlook, fc_src = pack_chart_future(n_hist, last_obs, fc_hours)
        split_label = axis[-1] if axis and fc_t else ""
        axis = axis + fc_t
        real = real + [None] * len(fc_t)
        hindcast = hindcast + [None] * len(fc_t)
        return stamp_place({
            "metric": "PM2.5",
            "hist_days": hist_days,
            "forecast_days": forecast_days,
            "axis": axis,
            "real": real,
            "hindcast": hindcast,
            "forecast": forecast,
            "outlook": outlook,
            "forecast_source": fc_src,
            "split_label": split_label,
            "has_model": True,
            "rmse": rmse,
            "mae": mae,
            "forecast_note": "绿线与橙线同一套 1 步 LSTM：绿线是已有实况对照的到期预测，橙线是尚未发生的未到期预测",
        }, city, station)

    if state.eval_df is None or state.eval_df.empty:
        full = latest_history(hist_hours)
        full["datetime"] = pd.to_datetime(full["datetime"])
        times = full["datetime"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        vals = [round(float(v), 2) for v in full["PM2.5"]]
        return stamp_place({
            "metric": "PM2.5",
            "hist_days": hist_days,
            "forecast_days": 0,
            "axis": times,
            "real": vals,
            "hindcast": [],
            "forecast": [],
            "outlook": [],
            "split_label": "",
            "has_model": False,
            "rmse": None,
            "mae": None,
            "forecast_note": "缺少测试集回测结果",
        }, city, station)

    eval_df = state.eval_df[state.eval_df["split"] == "test"].copy()
    chunk = eval_df.tail(max(hist_hours, 1)).copy()
    n_hist = len(chunk)
    axis = chunk["datetime"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    real = [round(float(v), 2) for v in chunk["y_true"]]
    hindcast = [round(float(v), 2) for v in chunk["y_pred"]]
    rmse, mae = _rmse_mae(chunk["y_true"].to_numpy(), chunk["y_pred"].to_numpy())
    last_obs = real[-1] if real else 0.0
    fc_t, forecast, outlook, fc_src = pack_chart_future(n_hist, last_obs, fc_hours)
    split_label = axis[-1] if axis and fc_t else ""
    axis = axis + fc_t
    real = real + [None] * len(fc_t)
    hindcast = hindcast + [None] * len(fc_t)
    return stamp_place({
        "metric": "PM2.5",
        "hist_days": hist_days,
        "forecast_days": forecast_days,
        "axis": axis,
        "real": real,
        "hindcast": hindcast,
        "forecast": forecast,
        "outlook": outlook,
        "forecast_source": fc_src,
        "split_label": split_label,
        "has_model": True,
        "rmse": rmse,
        "mae": mae,
        "forecast_note": "绿线与橙线同一套 1 步 LSTM：绿线是已有实况对照的到期预测，橙线是尚未发生的未到期预测",
    }, city, station)


@app.get("/api/dataset")
async def get_dataset(request: Request):
    """展示所选站点数据集（含后台自动并入的小时档案）。"""
    city, station = place_from_request(request)
    view = str(request.query_params.get("view") or "")
    kind = request.query_params.get("advice")
    if not view:
        if kind == "pollutant":
            view = "pollutants"
        elif kind == "meteo":
            view = "meteo"
    now = time.time()
    cache_key = f"{station}|{view}|h{HISTORY_HOURS}"
    hit = _DATASET_CACHE.get(cache_key)
    if hit and now - hit[0] < _DATASET_TTL:
        payload = copy.deepcopy(hit[1])
    else:
        payload = history_payload(
            latest_history(HISTORY_HOURS, station),
            view=view,
        )
        _DATASET_CACHE[cache_key] = (now, copy.deepcopy(payload))
    env = payload.get("environment") or {}
    payload["aqi_alert"] = pop_aqi_alert(
        user_from_request(request), station, env.get("AQI"), env.get("AQI_LEVEL")
    )
    overlay_station_advice(payload, station)
    return stamp_place(payload, city, station)


@app.get("/api/advice")
async def api_page_advice(request: Request, kind: str = "dashboard"):
    city, station = place_from_request(request)
    pack = _advice_pack(station)
    key = "pollutant" if kind == "pollutant" else ("meteo" if kind == "meteo" else "dashboard")
    text = str(pack.get(key) or "")
    if not text:
        hist = latest_history(24, station)
        latest = hist.iloc[-1]
        aqi_val, aqi_lvl = station_aqi(latest)
        env = {
            "TEMP": round(float(latest["TEMP"]), 1),
            "RH": _rh_from_temp_dewp(latest["TEMP"], latest["DEWP"]),
            "WSPM": round(float(latest["WSPM"]), 1),
            "RAIN": round(float(latest["RAIN"]), 1),
            "AQI": aqi_val,
            "AQI_LEVEL": aqi_lvl,
            "WD": wind_dir_label(latest),
        }
        if key == "pollutant":
            text = build_pollutant_advice_brief(aqi_val, aqi_lvl)
        elif key == "meteo":
            text = build_meteo_advice_brief(env)
        else:
            text = build_advice_brief([])
        _spawn_advice_job(f"pre|{station}|miss", lambda s=station: precompute_station_advice(s))
    return stamp_place({"kind": kind, "text": text, "ready": True}, city, station)


@app.get("/api/aqi_status")
async def aqi_status(request: Request):
    city, station = place_from_request(request)
    hist = latest_history(24)
    latest = hist.iloc[-1]
    aqi_val, aqi_lvl = station_aqi(latest)
    alert = pop_aqi_alert(user_from_request(request), station, aqi_val, aqi_lvl)
    return stamp_place({"aqi": aqi_val, "level": aqi_lvl, "alert": alert}, city, station)


@app.get("/api/predict_15d")
async def predict_15d(request: Request):
    city, station = place_from_request(request)
    now = time.time()
    hit = _PREDICT_CACHE.get(station)
    if hit and now - hit[0] < _PREDICT_TTL:
        payload = copy.deepcopy(hit[1])
        payload["advice"] = _advice_pack(station).get("dashboard") or payload.get("advice") or ""
        return payload
    hist = latest_history(HISTORY_HOURS, station)
    forecast_hours, forecast_pm25 = combined_future(HORIZON_HOURS)
    daily = daily_means(forecast_hours, forecast_pm25) if forecast_hours else []
    last24 = hist.tail(24)
    advice = _advice_pack(station).get("dashboard") or build_advice_brief(daily)
    payload = {
        "forecast_daily": daily,
        "metrics": {
            "pm25_24h": round(float(last24["PM2.5"].mean()), 2),
            "temp_24h": round(float(last24["TEMP"].mean()), 2),
            "wspm_24h": round(float(last24["WSPM"].mean()), 2),
            "forecast_peak": max((d["pm25"] for d in daily), default=0),
            "forecast_mean": round(float(np.mean([d["pm25"] for d in daily])), 2) if daily else 0,
        },
        "advice": advice,
    }
    stamp_place(payload, city, station)
    _PREDICT_CACHE[station] = (now, copy.deepcopy(payload))
    return payload


def _load_all_chats() -> dict:
    global _chats_cache
    for path in (CHAT_PATH, CHAT_PATH.with_suffix(".json.bak")):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            LOGGER.warning("读取聊天记录失败 %s：%s", path, exc)
            continue
        if isinstance(data, dict):
            _chats_cache = data
            return data
    return dict(_chats_cache) if _chats_cache else {}


def _save_all_chats(data: dict) -> None:
    global _chats_cache
    CHAT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    tmp_path = CHAT_PATH.with_name("chats.json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    if CHAT_PATH.exists():
        try:
            backup = CHAT_PATH.with_suffix(".json.bak")
            backup.write_bytes(CHAT_PATH.read_bytes())
        except Exception as exc:
            LOGGER.warning("备份聊天记录失败：%s", exc)
    os.replace(tmp_path, CHAT_PATH)
    _chats_cache = data


def _chat_summaries(chats: list[dict]) -> list[dict]:
    rows = []
    for chat in chats:
        rows.append(
            {
                "id": chat.get("id"),
                "title": chat.get("title") or "新对话",
                "updated_at": chat.get("updated_at") or "",
            }
        )
    rows.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    return rows


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _title_from_text(text: str) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return "新对话"
    return clean[:18] + ("…" if len(clean) > 18 else "")


LLM_DEFAULT_BASE = "https://open.bigmodel.cn/api/paas/v4"
LLM_DEFAULT_MODEL = "glm-4-flash-250414"


def llm_api_key() -> str:
    """读取环境变量 LLM_API_KEY（智谱开放平台）。

    申请：https://open.bigmodel.cn/ 注册后在控制台创建 API Key，
    写入项目根目录 .env。未配置时建议与管家使用规则模板。
    """
    return str(os.environ.get("LLM_API_KEY") or "").strip()


def llm_base_url() -> str:
    raw = str(os.environ.get("LLM_BASE_URL") or LLM_DEFAULT_BASE).strip() or LLM_DEFAULT_BASE
    return raw.rstrip("/")


def llm_model() -> str:
    return str(os.environ.get("LLM_MODEL") or LLM_DEFAULT_MODEL).strip() or LLM_DEFAULT_MODEL


def llm_model_candidates() -> list[str]:
    extras = ["glm-4-flash-250414", "glm-4.5-flash", "glm-4.7-flash"]
    rows: list[str] = []
    for name in [llm_model(), *extras]:
        if name and name not in rows:
            rows.append(name)
    return rows


def butler_station_context() -> str:
    try:
        hist = latest_history(24)
        latest = hist.iloc[-1] if hist is not None and not hist.empty else None
        if latest is None:
            return "当前没有可用的站点实况。"
        aqi_val, aqi_lvl = station_aqi(latest)
        parts = [
            f"站点：{STATION_SITES.get(current_station(), {}).get('city', '')} · {current_station()}",
            f"综合 AQI：{aqi_val}（{aqi_lvl}）" if aqi_val is not None else "综合 AQI：未知",
            f"PM2.5：{round(float(latest['PM2.5']), 1)} μg/m³" if pd.notna(latest.get("PM2.5")) else "",
            f"PM10：{round(float(latest['PM10']), 1)} μg/m³" if pd.notna(latest.get("PM10")) else "",
            f"气温：{round(float(latest['TEMP']), 1)}°C" if pd.notna(latest.get("TEMP")) else "",
            f"风速：{round(float(latest['WSPM']), 1)} m/s" if pd.notna(latest.get("WSPM")) else "",
        ]
        bundle = ((state.forecast_by_station or {}).get(current_station()) or {}).get("bundle") or {}
        lstm = list(bundle.get("lstm") or [])[:24]
        vals = [float(v) for v in lstm if v is not None]
        if vals:
            parts.append(f"未来24小时PM2.5约 {min(vals):.0f}–{max(vals):.0f} μg/m³")
        return "\n".join([p for p in parts if p])
    except Exception as exc:
        LOGGER.warning("管家上下文组装失败：%s", exc)
        return "当前站点数据暂不可用。"


def call_llm(question: str, history: list[dict] | None = None) -> str:
    key = llm_api_key()
    if not key:
        raise RuntimeError("未配置 LLM_API_KEY")
    messages = [
        {
            "role": "system",
            "content": (
                "你是「西小风」空气质量系统里的智慧管家，像热心邻居一样用简体中文说话。"
                "先接住对方的心情，再给具体建议，语气自然、有温度，不要像播报机器。"
                "结合给定的站点实况与知识库给出行、穿衣、开窗、运动、口罩建议，不要编造没有提供的监测数字。"
                "一般四到六句话：先共情一句，再说结论和原因，最后补一句贴心提醒。"
                "只用普通中文段落和换行，不要使用 Markdown，不要出现 *、#、`、[]() 等符号。\n\n当前站点数据：\n"
                + butler_station_context()
                + retrieve_rag_text(question)
            ),
        }
    ]
    for item in (history or [])[-6:]:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})
    return _llm_complete(messages, max_tokens=420, temperature=0.75)


def _llm_complete(
    messages: list[dict],
    max_tokens: int = 220,
    temperature: float = 0.7,
    timeout: int = 40,
    models: list[str] | None = None,
) -> str:
    key = llm_api_key()
    if not key:
        raise RuntimeError("未配置 LLM_API_KEY")
    last_error: Exception | None = None
    for model in models or llm_model_candidates():
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "thinking": {"type": "disabled"},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{llm_base_url()}/chat/completions",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return _llm_message_text(data)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            last_error = RuntimeError(f"LLM HTTP {exc.code}: {detail[:200]}")
            if exc.code == 429:
                LOGGER.warning("模型 %s 繁忙，尝试备用免费模型", model)
                continue
            raise last_error from exc
        except Exception as exc:
            last_error = exc
            LOGGER.warning("模型 %s 调用失败：%s", model, exc)
            continue
    raise last_error or RuntimeError("大模型调用失败")


def _llm_message_text(data: dict) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("大模型未返回内容")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        bits = []
        for item in content:
            if isinstance(item, str):
                bits.append(item)
            elif isinstance(item, dict):
                bits.append(str(item.get("text") or item.get("content") or ""))
        content = "".join(bits)
    text = str(content or "").strip() or str(message.get("reasoning_content") or "").strip()
    if not text:
        raise RuntimeError("大模型返回空文本")
    return _plain_reply(text)


def _plain_reply(text: str) -> str:
    out = str(text or "")
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"__(.+?)__", r"\1", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"^#{1,6}\s+", "", out, flags=re.M)
    out = re.sub(r"^\s*[-*+]\s+", "", out, flags=re.M)
    out = re.sub(r"(?<!\*)\*(?!\*)([^*\n]+)\*(?!\*)", r"\1", out)
    return out.strip()


def butler_welcome_text() -> str:
    snap = "当前站点数据稍后更新。"
    try:
        hist = latest_history(24)
        latest = hist.iloc[-1] if hist is not None and not hist.empty else None
        if latest is not None:
            aqi_val, aqi_lvl = station_aqi(latest)
            parts = [f"当前{STATION_SITES.get(current_station(), {}).get('short', '站点')}"]
            if aqi_val is not None:
                parts[0] += f"综合 AQI {aqi_val}（{aqi_lvl}）"
            if pd.notna(latest.get("PM2.5")):
                parts.append(f"PM2.5 约 {round(float(latest['PM2.5']), 1)} μg/m³")
            if pd.notna(latest.get("TEMP")):
                parts.append(f"气温 {round(float(latest['TEMP']), 1)}°C")
            if pd.notna(latest.get("WSPM")):
                parts.append(f"风速 {round(float(latest['WSPM']), 1)} m/s")
            snap = "，".join(parts) + "。"
    except Exception as exc:
        LOGGER.warning("欢迎语实况读取失败：%s", exc)
    return (
        f"你好呀，我是西小风智慧管家。{snap}\n\n"
        "想出门、穿什么、要不要戴口罩，或未来几天空气怎么样，跟我说一声就行，我按眼下的实况帮你看。"
    )


def generate_butler_reply(question: str, history: list[dict] | None = None) -> str:
    q = str(question or "").strip()
    if llm_api_key():
        try:
            return call_llm(q, history)
        except Exception as exc:
            LOGGER.exception("大模型调用失败，回退规则回复：%s", exc)
    hist = latest_history(24)
    latest = hist.iloc[-1] if hist is not None and not hist.empty else None
    aqi_val, aqi_lvl = (None, "未知")
    pm25 = temp = wspm = None
    if latest is not None:
        aqi_val, aqi_lvl = station_aqi(latest)
        pm25 = round(float(latest["PM2.5"]), 1) if pd.notna(latest.get("PM2.5")) else None
        temp = round(float(latest["TEMP"]), 1) if pd.notna(latest.get("TEMP")) else None
        wspm = round(float(latest["WSPM"]), 1) if pd.notna(latest.get("WSPM")) else None
    snap = f"当前{STATION_SITES.get(current_station(), {}).get('short', '站点')}"
    if aqi_val is not None:
        snap += f"综合 AQI {aqi_val}（{aqi_lvl}）"
    if pm25 is not None:
        snap += f"，PM2.5 约 {pm25} μg/m³"
    if temp is not None:
        snap += f"，气温 {temp}°C"
    if wspm is not None:
        snap += f"，风速 {wspm} m/s"
    snap += "。"
    if any(k in q for k in ("预测", "未来", "明天", "后天", "一周", "15")):
        try:
            hours, vals = combined_future(HORIZON_HOURS)
            daily = daily_means(hours, vals) if hours else []
        except Exception:
            daily = []
        extra = build_advice(daily) if daily else "暂无可用的未来预测。"
        return f"我是西小风智慧管家。{snap}\n\n{extra}"
    if any(k in q for k in ("出门", "跑步", "运动", "口罩", "开窗", "通风", "带娃", "老人")):
        env = {
            "TEMP": temp,
            "RH": None,
            "WSPM": wspm,
            "AQI": aqi_val,
            "AQI_LEVEL": aqi_lvl,
            "WD": wind_dir_label(latest) if latest is not None else "",
        }
        if latest is not None:
            env["RH"] = _rh_from_temp_dewp(latest["TEMP"], latest["DEWP"])
        meteo = build_meteo_advice(env) if aqi_val is not None else ""
        return f"我是西小风智慧管家。{snap}\n\n{meteo} 若你还有具体活动时间，我可以再帮你看一眼。"
    if any(k in q for k in ("pm2", "PM2", "颗粒", "污染", "臭氧", "二氧化氮", "一氧化碳")):
        pollutants = {}
        if latest is not None:
            pollutants = {
                "PM2.5": round(float(latest["PM2.5"]), 1),
                "PM10": round(float(latest["PM10"]), 1),
                "SO2": round(float(latest["SO2"]), 1),
                "NO2": round(float(latest["NO2"]), 1),
                "CO": round(float(latest["CO"]), 0),
                "O3": round(float(latest["O3"]), 1),
            }
        extra = build_pollutant_advice(pollutants, aqi_val, aqi_lvl) if pollutants else "暂无污染物读数。"
        return f"我是西小风智慧管家。{snap}\n\n{extra}"
    return "我这边刚才没答上来，请再问一次，或把问题说得更具体一些。"


@app.get("/api/chats")
async def api_chats(request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    with _chat_lock:
        all_chats = _load_all_chats()
        chats = all_chats.get(user["username"], [])
    return {"chats": _chat_summaries(chats)}


@app.post("/api/chats")
async def api_chats_create(request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    set_active_station(place_for_user(user)[1])
    now = _now_stamp()
    set_active_station((user or {}).get("station"))
    chat = {
        "id": uuid.uuid4().hex[:12],
        "title": "新对话",
        "updated_at": now,
        "messages": [
            {"role": "assistant", "content": butler_welcome_text(), "time": now},
        ],
    }
    with _chat_lock:
        all_chats = _load_all_chats()
        rows = all_chats.get(user["username"], [])
        rows.insert(0, chat)
        all_chats[user["username"]] = rows
        _save_all_chats(all_chats)
    return {"chat": chat, "chats": _chat_summaries(rows)}


@app.get("/api/chats/{chat_id}")
async def api_chat_get(chat_id: str, request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    with _chat_lock:
        rows = _load_all_chats().get(user["username"], [])
    chat = next((c for c in rows if c.get("id") == chat_id), None)
    if not chat:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"chat": chat, "chats": _chat_summaries(rows)}


@app.delete("/api/chats/{chat_id}")
async def api_chat_delete(chat_id: str, request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    with _chat_lock:
        all_chats = _load_all_chats()
        rows = all_chats.get(user["username"], [])
        kept = [c for c in rows if c.get("id") != chat_id]
        if len(kept) == len(rows):
            raise HTTPException(status_code=404, detail="对话不存在")
        all_chats[user["username"]] = kept
        _save_all_chats(all_chats)
    return {"ok": True, "chats": _chat_summaries(kept)}


@app.post("/api/chats/{chat_id}/messages")
async def api_chat_message(chat_id: str, request: Request):
    user = user_from_request(request)
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    body = await request.json()
    content = str(body.get("content") or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="请输入要问的内容")
    if len(content) > 2000:
        raise HTTPException(status_code=400, detail="内容过长")
    set_active_station(user.get("station"))
    with _chat_lock:
        preview_rows = _load_all_chats().get(user["username"], [])
    preview = next((c for c in preview_rows if c.get("id") == chat_id), None)
    if not preview:
        raise HTTPException(status_code=404, detail="对话不存在")
    history = list(preview.get("messages") or [])
    blocked = find_blocked_word(content)
    if blocked:
        reply = "这类话题我帮不上忙。咱们还是聊聊今天空不空气、适不适合出门，或者要不要戴口罩吧。"
    else:
        reply = await asyncio.to_thread(generate_butler_reply, content, history)
        reply = mask_blocked_words(reply)
    now = _now_stamp()
    user_msg = {"role": "user", "content": content, "time": now}
    bot_msg = {"role": "assistant", "content": reply, "time": now}
    with _chat_lock:
        all_chats = _load_all_chats()
        rows = all_chats.get(user["username"], [])
        chat = next((c for c in rows if c.get("id") == chat_id), None)
        if not chat:
            raise HTTPException(status_code=404, detail="对话不存在")
        chat.setdefault("messages", []).extend([user_msg, bot_msg])
        if chat.get("title") in ("", "新对话"):
            chat["title"] = _title_from_text(content)
        chat["updated_at"] = now
        rows = [chat] + [c for c in rows if c.get("id") != chat_id]
        all_chats[user["username"]] = rows
        _save_all_chats(all_chats)
    return {"chat": chat, "chats": _chat_summaries(rows)}


def _read_json_list(path: Path, default: list) -> list:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(default, ensure_ascii=False, indent=2), encoding="utf-8")
        return list(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return list(default)
    return data if isinstance(data, list) else list(default)


def _write_json_list(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


DEFAULT_RAG = [
    {
        "id": "rag-aqi",
        "title": "国标空气质量分级",
        "content": "中国环境空气质量指数：0–50 优，51–100 良，101–150 轻度污染，151–200 中度污染，201–300 重度污染，大于 300 严重污染。优和良时可正常户外活动；轻度污染时儿童、老人和呼吸道敏感人群减少剧烈运动；中度及以上建议减少外出，外出佩戴口罩。",
        "updated_at": "2026-12-01",
    },
    {
        "id": "rag-xxf",
        "title": "西小风系统说明",
        "content": "西小风覆盖北京奥体中心监测站（1011A）和重庆北碚天生监测站（1416A）。回答要像邻居提醒一样自然，数字必须来自当前所选站点实况或知识库，不要编造未提供的监测值。",
        "updated_at": "2026-12-01",
    },
]


def load_blocked_words() -> list[dict]:
    with _admin_lock:
        return _read_json_list(BLOCKED_PATH, [])


def save_blocked_words(rows: list[dict]) -> None:
    with _admin_lock:
        _write_json_list(BLOCKED_PATH, rows)


def load_rag_docs() -> list[dict]:
    with _admin_lock:
        return _read_json_list(RAG_PATH, DEFAULT_RAG)


def save_rag_docs(rows: list[dict]) -> None:
    with _admin_lock:
        _write_json_list(RAG_PATH, rows)


def find_blocked_word(text: str) -> str | None:
    blob = str(text or "")
    for item in load_blocked_words():
        word = str(item.get("word") or "").strip()
        if len(word) >= 2 and word.lower() in blob.lower():
            return word
    return None


def mask_blocked_words(text: str) -> str:
    out = str(text or "")
    for item in load_blocked_words():
        word = str(item.get("word") or "").strip()
        if len(word) >= 2 and word in out:
            out = out.replace(word, "*" * len(word))
    return out


def retrieve_rag_text(question: str, k: int = 4) -> str:
    docs = load_rag_docs()
    tokens = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", str(question or "").lower())
    scored: list[tuple[int, dict]] = []
    for doc in docs:
        blob = f"{doc.get('title') or ''} {doc.get('content') or ''}".lower()
        score = sum(1 for t in tokens if t and t in blob)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked = [d for _, d in scored[:k]] or docs[:1]
    if not picked:
        return ""
    chunks = [f"《{d.get('title') or '未命名'}》{d.get('content') or ''}" for d in picked]
    return "\n\n知识库参考：\n" + "\n".join(chunks)


@app.get("/api/admin/blocked")
async def api_admin_blocked_list(request: Request):
    require_admin(request)
    return {"words": load_blocked_words()}


@app.post("/api/admin/blocked")
async def api_admin_blocked_add(request: Request):
    require_admin(request)
    body = await request.json()
    word = str(body.get("word") or "").strip()
    if len(word) < 2:
        raise HTTPException(status_code=400, detail="屏蔽词至少 2 个字")
    rows = load_blocked_words()
    if any(str(x.get("word") or "") == word for x in rows):
        raise HTTPException(status_code=409, detail="该词已在词库中")
    item = {"id": uuid.uuid4().hex[:10], "word": word, "created_at": _now_stamp()}
    rows.insert(0, item)
    save_blocked_words(rows)
    return {"ok": True, "words": rows}


@app.put("/api/admin/blocked/{word_id}")
async def api_admin_blocked_edit(word_id: str, request: Request):
    require_admin(request)
    body = await request.json()
    word = str(body.get("word") or "").strip()
    if len(word) < 2:
        raise HTTPException(status_code=400, detail="屏蔽词至少 2 个字")
    rows = load_blocked_words()
    found = False
    for item in rows:
        if item.get("id") == word_id:
            found = True
            continue
        if str(item.get("word") or "") == word:
            raise HTTPException(status_code=409, detail="该词已在词库中")
    if not found:
        raise HTTPException(status_code=404, detail="屏蔽词不存在")
    for item in rows:
        if item.get("id") == word_id:
            item["word"] = word
            break
    save_blocked_words(rows)
    return {"ok": True, "words": rows}


@app.delete("/api/admin/blocked/{word_id}")
async def api_admin_blocked_del(word_id: str, request: Request):
    require_admin(request)
    rows = [x for x in load_blocked_words() if x.get("id") != word_id]
    save_blocked_words(rows)
    return {"ok": True, "words": rows}


@app.get("/api/admin/rag")
async def api_admin_rag_list(request: Request):
    require_admin(request)
    return {"docs": load_rag_docs()}


@app.post("/api/admin/rag")
async def api_admin_rag_add(request: Request):
    require_admin(request)
    body = await request.json()
    title = str(body.get("title") or "").strip()
    content = str(body.get("content") or "").strip()
    if not title or not content:
        raise HTTPException(status_code=400, detail="请填写标题和内容")
    rows = load_rag_docs()
    item = {
        "id": uuid.uuid4().hex[:10],
        "title": title[:80],
        "content": content[:8000],
        "updated_at": _now_stamp(),
    }
    rows.insert(0, item)
    save_rag_docs(rows)
    return {"ok": True, "docs": rows}


@app.put("/api/admin/rag/{doc_id}")
async def api_admin_rag_put(doc_id: str, request: Request):
    require_admin(request)
    body = await request.json()
    title = str(body.get("title") or "").strip()
    content = str(body.get("content") or "").strip()
    if not title or not content:
        raise HTTPException(status_code=400, detail="请填写标题和内容")
    rows = load_rag_docs()
    found = next((x for x in rows if x.get("id") == doc_id), None)
    if not found:
        raise HTTPException(status_code=404, detail="文档不存在")
    found["title"] = title[:80]
    found["content"] = content[:8000]
    found["updated_at"] = _now_stamp()
    save_rag_docs(rows)
    return {"ok": True, "docs": rows}


@app.delete("/api/admin/rag/{doc_id}")
async def api_admin_rag_del(doc_id: str, request: Request):
    require_admin(request)
    rows = [x for x in load_rag_docs() if x.get("id") != doc_id]
    save_rag_docs(rows)
    return {"ok": True, "docs": rows}
