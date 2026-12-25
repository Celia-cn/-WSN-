"""项目路径：数据、模型、缓存统一从这里读，避免散落在仓库根目录。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LIVE_DIR = DATA_DIR / "live"
CACHE_DIR = DATA_DIR / "cache"

ARTIFACT_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "figures"
STATIC_DIR = ROOT / "static"
TEMPLATES_DIR = ROOT / "templates"

PRSA_RAW_CSV = RAW_DIR / "prsa_aotizhongxin_2013-2017.csv"
PRSA_RAW_ZIP = RAW_DIR / "prsa_aotizhongxin_2013-2017.zip"
CLEAN_CSV = PROCESSED_DIR / "prsa_aotizhongxin_cleaned.csv"
LIVE_AOTI_CSV = LIVE_DIR / "realtime_aotizhongxin.csv"
LIVE_BEIBEI_CSV = LIVE_DIR / "realtime_beibei.csv"


def mirror_forecast_path(station_id: str) -> Path:
    return CACHE_DIR / f"mirror_forecast_{station_id}.json"


def ensure_data_dirs() -> None:
    for folder in (RAW_DIR, PROCESSED_DIR, LIVE_DIR, CACHE_DIR, ARTIFACT_DIR, FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
