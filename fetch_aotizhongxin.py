"""
从中国天气网环境页拉取国控站实时小时空气质量。

数据源页面: https://www.weather.com.cn/air/
北京奥体中心 1011A / 重庆北碚天生 1416A。
字段对应 airQuality.js：t3=PM2.5, t4=PM10, t5=CO(mg/m³), t6=NO2,
t7=O3, t9=SO2, t12=湿度, t13=降水, t14=风向, t11=风力等级, t15=气温。
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timedelta

import pandas as pd
import urllib.request

from paths import LIVE_AOTI_CSV, LIVE_BEIBEI_CSV

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REFERER = "https://www.weather.com.cn/air/"
SITES = {
    "1011A": {
        "name": "奥体中心",
        "city_code": "101010100",
        "csv": LIVE_AOTI_CSV,
    },
    "1416A": {
        "name": "北碚天生",
        "city_code": "101040800",
        "csv": LIVE_BEIBEI_CSV,
    },
}
STATION_ID = "1416A"
STATION_NAME = SITES[STATION_ID]["name"]
CITY_CODE = SITES[STATION_ID]["city_code"]
OUT_CSV = SITES[STATION_ID]["csv"]
AQI_URL = f"https://d1.weather.com.cn/aqi_all/{STATION_ID}.html"
SK_URL = f"https://d1.weather.com.cn/sk_2d/{CITY_CODE}.html"

WD_MAP = {
    "北风": "N",
    "东北偏北风": "NNE",
    "北东北风": "NNE",
    "东北风": "NE",
    "东北偏东风": "ENE",
    "东东北风": "ENE",
    "东风": "E",
    "东南偏东风": "ESE",
    "东东南风": "ESE",
    "东南风": "SE",
    "东南偏南风": "SSE",
    "南东南风": "SSE",
    "南风": "S",
    "西南偏南风": "SSW",
    "南西南风": "SSW",
    "西南风": "SW",
    "西南偏西风": "WSW",
    "西西南风": "WSW",
    "西风": "W",
    "西北偏西风": "WNW",
    "西西北风": "WNW",
    "西北风": "NW",
    "西北偏北风": "NNW",
    "北西北风": "NNW",
}

BEAUFORT_MS = {
    0: 0.0,
    1: 0.9,
    2: 2.5,
    3: 4.4,
    4: 6.7,
    5: 9.4,
    6: 12.3,
    7: 15.5,
    8: 19.0,
}


def _get(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": REFERER,
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8")


def fetch_station_aqi(station_id: str = STATION_ID) -> dict:
    url = f"https://d1.weather.com.cn/aqi_all/{station_id}.html"
    raw = _get(url)
    match = re.search(r"setAirData\((\{.*\})\)\s*$", raw, re.S)
    if not match:
        name = SITES.get(station_id, {}).get("name", station_id)
        raise RuntimeError(f"无法解析{name} JSONP: {url}")
    return json.loads(match.group(1))


def fetch_city_weather(city_code: str | None = None) -> dict:
    code = city_code or CITY_CODE
    url = f"https://d1.weather.com.cn/sk_2d/{code}.html"
    raw = _get(url)
    match = re.search(r"var dataSK=(\{.*\})", raw, re.S)
    if not match:
        return {}
    return json.loads(match.group(1))


def _num(value, default=float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _wd_code(label: str) -> str:
    text = str(label or "").strip()
    if text in WD_MAP:
        return WD_MAP[text]
    for key, code in WD_MAP.items():
        if key in text:
            return code
    return text or "N"


def _wspm(level: float, city_wse_kmh: float | None) -> float:
    if not math.isnan(level) and int(level) in BEAUFORT_MS:
        return BEAUFORT_MS[int(level)]
    if city_wse_kmh is not None:
        return round(city_wse_kmh / 3.6, 2)
    return float("nan")


def _dewpoint(temp: float, rh: float) -> float:
    if math.isnan(temp) or math.isnan(rh) or rh <= 0:
        return float("nan")
    rh = min(max(rh, 1.0), 100.0)
    gamma = math.log(rh / 100.0) + 17.62 * temp / (243.12 + temp)
    return round(243.12 * gamma / (17.62 - gamma), 2)


def _parse_city_wind_kmh(sk: dict) -> float | None:
    raw = str(sk.get("wse") or sk.get("WS") or "")
    match = re.search(r"([\d.]+)", raw)
    if not match:
        return None
    return float(match.group(1))


def attach_datetimes(rows: list[dict], now: datetime) -> list[dict]:
    if not rows:
        return []
    last_hour = int(float(rows[-1]["time"]))
    cursor = now.replace(minute=0, second=0, microsecond=0)
    if last_hour > cursor.hour:
        cursor = cursor - timedelta(days=1)
    cursor = cursor.replace(hour=last_hour)
    out = []
    for row in reversed(rows):
        item = dict(row)
        item["datetime"] = cursor
        out.append(item)
        cursor -= timedelta(hours=1)
    out.reverse()
    return out


def to_frame(payload: dict, city_sk: dict) -> pd.DataFrame:
    rows = attach_datetimes(payload.get("data") or [], datetime.now())
    city_temp = _num(city_sk.get("temp"))
    city_pres = _num(city_sk.get("qy"))
    if city_pres < 100:
        city_pres = float("nan")
    city_wse = _parse_city_wind_kmh(city_sk)

    records = []
    for row in rows:
        temp = _num(row.get("t15"), city_temp)
        rh = _num(row.get("t12"))
        records.append(
            {
                "datetime": row["datetime"],
                "PM2.5": _num(row.get("t3")),
                "PM10": _num(row.get("t4")),
                "SO2": _num(row.get("t9")),
                "NO2": _num(row.get("t6")),
                "CO": round(_num(row.get("t5")) * 1000, 1),
                "O3": _num(row.get("t7")),
                "TEMP": temp,
                "PRES": city_pres,
                "DEWP": _dewpoint(temp, rh),
                "RAIN": _num(row.get("t13"), 0.0),
                "wd": _wd_code(row.get("t14", "")),
                "WSPM": _wspm(_num(row.get("t11")), city_wse),
            }
        )
    cols = [
        "datetime",
        "PM2.5",
        "PM10",
        "SO2",
        "NO2",
        "CO",
        "O3",
        "TEMP",
        "PRES",
        "DEWP",
        "RAIN",
        "wd",
        "WSPM",
    ]
    return pd.DataFrame(records)[cols]


def fetch(station_id: str = STATION_ID) -> pd.DataFrame:
    site = SITES.get(station_id) or SITES[STATION_ID]
    payload = fetch_station_aqi(station_id)
    city_sk = fetch_city_weather(site["city_code"])
    df = to_frame(payload, city_sk)
    if df.empty:
        raise RuntimeError(f"{site['name']}接口无小时数据")
    return df


def upsert_archive(df: pd.DataFrame, path: Path = OUT_CSV) -> pd.DataFrame:
    """网站只留约 24h，本地按小时去重累加，形成可回放的历史档案。"""
    incoming = df.copy()
    incoming["datetime"] = pd.to_datetime(incoming["datetime"])
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        if not old.empty:
            old["datetime"] = pd.to_datetime(old["datetime"])
            incoming = pd.concat([old, incoming], ignore_index=True)
    incoming = incoming.drop_duplicates("datetime", keep="last")
    incoming = incoming.sort_values("datetime").reset_index(drop=True)
    incoming.to_csv(path, index=False, encoding="utf-8-sig")
    return incoming


def main() -> None:
    df = upsert_archive(fetch())
    latest = df.iloc[-1]
    print(f"站点: {STATION_NAME} ({STATION_ID})")
    print(f"来源: {REFERER}")
    print(f"小时数: {len(df)}  {df['datetime'].min()} ~ {df['datetime'].max()}")
    print(
        f"最新: {latest['datetime']}  PM2.5={latest['PM2.5']}  "
        f"PM10={latest['PM10']}  TEMP={latest['TEMP']}  wd={latest['wd']}"
    )
    print(f"已保存: {OUT_CSV}")
    print(df.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
