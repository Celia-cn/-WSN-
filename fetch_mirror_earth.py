"""
从镜像地球国控站页抓取公开表格：近 24 小时实况、近 30 日日均、未来 5 日 CAMS 预报。
支持 1011A 奥体中心、1416A 北碚天生。只用站页已展示的免费内容，不接会员小时导出。
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from paths import mirror_forecast_path

DEFAULT_STATION_ID = "1416A"
STATION_URL = f"https://www.mirror-earth.com/air_quality/station/{DEFAULT_STATION_ID}"
FORECAST_JSON = mirror_forecast_path(DEFAULT_STATION_ID)


def station_page(station_id: str = DEFAULT_STATION_ID) -> str:
    return f"https://www.mirror-earth.com/air_quality/station/{station_id}"


def forecast_file(station_id: str = DEFAULT_STATION_ID) -> Path:
    return mirror_forecast_path(station_id)
ARCHIVE_COLS = [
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


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            self._in_cell = True

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
            self._in_cell = False
        elif tag == "tr" and self._row is not None and self._table is not None:
            if self._row:
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._in_cell and self._cell is not None:
            self._cell.append(data)


def _get(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "zh-CN,zh;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _num(text: str):
    match = re.search(r"-?\d+(?:\.\d+)?", str(text or ""))
    return float(match.group(0)) if match else float("nan")


def _parse_md(text: str, year: int) -> datetime | None:
    text = str(text or "").strip()
    match = re.match(r"(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2})", text)
    if match:
        month, day, hour, minute = (int(x) for x in match.groups())
        return datetime(year, month, day, hour, minute)
    match = re.match(r"(\d{1,2})-(\d{1,2})", text)
    if match:
        month, day = (int(x) for x in match.groups())
        return datetime(year, month, day)
    return None


def parse_station_page(html: str, now: datetime | None = None) -> dict:
    now = now or datetime.now()
    year = now.year
    parser = _TableParser()
    parser.feed(html)

    hourly_rows: list[dict] = []
    daily_rows: list[dict] = []
    for table in parser.tables:
        if not table:
            continue
        header = [c.replace(" ", "") for c in table[0]]
        if "时间" in header and "PM2.5" in header:
            idx = {name: i for i, name in enumerate(header)}
            for row in table[1:]:
                dt = _parse_md(row[idx["时间"]], year)
                if dt is None:
                    continue
                hourly_rows.append(
                    {
                        "datetime": dt,
                        "PM2.5": _num(row[idx["PM2.5"]]),
                        "PM10": _num(row[idx.get("PM10", 0)]),
                        "O3": _num(row[idx.get("O₃", idx.get("O3", 0))]),
                        "NO2": _num(row[idx.get("NO₂", idx.get("NO2", 0))]),
                        "SO2": _num(row[idx.get("SO₂", idx.get("SO2", 0))]),
                        "CO": round(_num(row[idx["CO"]]) * 1000, 1) if "CO" in idx else float("nan"),
                    }
                )
        elif "日期" in header and "PM2.5" in header:
            idx = {name: i for i, name in enumerate(header)}
            for row in table[1:]:
                dt = _parse_md(row[idx["日期"]], year)
                if dt is None:
                    continue
                daily_rows.append(
                    {
                        "date": dt.date().isoformat(),
                        "PM2.5": _num(row[idx["PM2.5"]]),
                        "PM10": _num(row[idx.get("PM10", 0)]),
                        "O3": _num(row[idx.get("O₃（8h）", idx.get("O₃", 0))]),
                        "NO2": _num(row[idx.get("NO₂", 0)]),
                        "SO2": _num(row[idx.get("SO₂", 0)]),
                        "CO": round(_num(row[idx["CO"]]) * 1000, 1) if "CO" in idx else float("nan"),
                    }
                )

    cards = re.findall(
        r"(\d{1,2})/(\d{1,2}).{0,80}?PM2\.5[^0-9]{0,20}(\d+(?:\.\d+)?)",
        html,
        flags=re.S,
    )
    forecast = []
    seen = set()
    for month, day, pm25 in cards:
        key = (int(month), int(day))
        if key in seen:
            continue
        seen.add(key)
        forecast.append(
            {
                "date": datetime(year, int(month), int(day)).date().isoformat(),
                "pm25": float(pm25),
            }
        )
        if len(forecast) >= 5:
            break
    if len(forecast) < 5:
        pm_hits = re.findall(r"PM2\.5(?:<!-- -->|\s)*(\d+(?:\.\d+)?)", html)
        # 站页 5 张预报卡末尾的日均 PM2.5
        if len(pm_hits) >= 5:
            start = now.date()
            forecast = [
                {"date": (start + timedelta(days=i)).isoformat(), "pm25": float(v)}
                for i, v in enumerate(pm_hits[-5:])
            ]

    hourly = pd.DataFrame(hourly_rows)
    daily = pd.DataFrame(daily_rows)
    if not hourly.empty:
        hourly = hourly.drop_duplicates("datetime").sort_values("datetime")
    if not daily.empty:
        daily = daily.drop_duplicates("date").sort_values("date")
    return {"hourly": hourly, "daily": daily, "forecast": forecast}


def fetch_station(station_id: str = DEFAULT_STATION_ID) -> dict:
    html = _get(station_page(station_id))
    return parse_station_page(html)


def _diurnal(hourly: pd.DataFrame) -> dict[int, float]:
    fac = {h: 1.0 for h in range(24)}
    if hourly is None or hourly.empty or "PM2.5" not in hourly:
        return fac
    tmp = hourly.copy()
    tmp["datetime"] = pd.to_datetime(tmp["datetime"])
    grp = tmp.groupby(tmp["datetime"].dt.hour)["PM2.5"].mean()
    mean = float(grp.mean()) if len(grp) else 0.0
    if mean <= 0:
        return fac
    for hour, val in grp.items():
        fac[int(hour)] = float(val) / mean
    return fac


def daily_to_hourly(daily: pd.DataFrame, diurnal: dict[int, float]) -> pd.DataFrame:
    if daily is None or daily.empty:
        return pd.DataFrame(columns=ARCHIVE_COLS)
    records = []
    for _, row in daily.iterrows():
        day = pd.Timestamp(row["date"])
        for hour in range(24):
            scale = diurnal.get(hour, 1.0)
            rec = {c: float("nan") for c in ARCHIVE_COLS}
            rec["datetime"] = day + timedelta(hours=hour)
            for col in ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3"):
                val = row.get(col)
                rec[col] = float(val) * scale if pd.notna(val) else float("nan")
            rec["RAIN"] = 0.0
            records.append(rec)
    return pd.DataFrame(records)


def merge_into_archive(archive: pd.DataFrame, station: dict) -> pd.DataFrame:
    """已有整点实况优先；空档用日均×日变化补上。"""
    cols = ARCHIVE_COLS
    out = archive.copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    existing = set(pd.to_datetime(out["datetime"]))

    hourly = station.get("hourly")
    if hourly is not None and not hourly.empty:
        add = hourly.copy()
        add["datetime"] = pd.to_datetime(add["datetime"])
        for col in cols:
            if col not in add.columns:
                add[col] = float("nan") if col != "wd" else ""
        add = add[cols]
        add = add[~add["datetime"].isin(existing)]
        if not add.empty:
            out = pd.concat([out, add], ignore_index=True)
            existing = set(pd.to_datetime(out["datetime"]))

    daily_h = daily_to_hourly(station.get("daily"), _diurnal(out if not out.empty else hourly))
    if not daily_h.empty:
        daily_h = daily_h[~daily_h["datetime"].isin(existing)]
        if not daily_h.empty:
            out = pd.concat([out, daily_h], ignore_index=True)

    out = out.sort_values("datetime").drop_duplicates("datetime", keep="first")
    for col in ("TEMP", "PRES", "DEWP", "RAIN", "WSPM", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].interpolate(limit_direction="both")
    if "wd" in out.columns:
        out["wd"] = out["wd"].replace("", pd.NA).ffill().bfill().fillna("N")
    else:
        out["wd"] = "N"
    return out[cols].reset_index(drop=True)


def save_forecast(forecast: list[dict], path: Path | None = None, station_id: str = DEFAULT_STATION_ID) -> None:
    path = path or forecast_file(station_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "mirror-earth CAMS",
        "url": station_page(station_id),
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "daily": forecast,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_forecast(path: Path | None = None, station_id: str = DEFAULT_STATION_ID) -> list[dict]:
    path = path or forecast_file(station_id)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("daily") or [])
    except (OSError, json.JSONDecodeError):
        return []


def backfill(archive: pd.DataFrame, station_id: str = DEFAULT_STATION_ID) -> pd.DataFrame:
    station = fetch_station(station_id)
    save_forecast(station.get("forecast") or [], station_id=station_id)
    return merge_into_archive(archive, station)


def main() -> None:
    from fetch_aotizhongxin import OUT_CSV, upsert_archive

    station = fetch_station()
    save_forecast(station.get("forecast") or [])
    hourly = station["hourly"]
    daily = station["daily"]
    print(f"来源: {STATION_URL}")
    print(f"小时表: {len(hourly)}  日均: {len(daily)}  预报日: {station['forecast']}")
    if OUT_CSV.exists():
        old = pd.read_csv(OUT_CSV)
        merged = merge_into_archive(old, station)
        upsert_archive(merged, OUT_CSV)
        print(f"档案小时: {len(merged)}  {merged['datetime'].min()} ~ {merged['datetime'].max()}")
        print(f"已保存: {OUT_CSV}")
        print(f"预报: {FORECAST_JSON}")


if __name__ == "__main__":
    main()
