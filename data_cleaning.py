"""
奥体中心站点预处理：限制插值、特征工程、时序划分、归一化与滑窗。
"""

from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from paths import ARTIFACT_DIR, CLEAN_CSV, LIVE_AOTI_CSV, PRSA_RAW_CSV

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RAW_PATH = PRSA_RAW_CSV
LIVE_PATH = LIVE_AOTI_CSV
CLEAN_PATH = CLEAN_CSV
LIVE_ERA_START = pd.Timestamp("2018-01-01")

POLLUTANT_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
METEO_COLS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
NUMERIC_COLS = POLLUTANT_COLS + METEO_COLS
TARGET_COL = "PM2.5"

INTERP_LIMIT = 24
WINDOW_SIZE = 24
HORIZON = 1
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df.sort_values("datetime").reset_index(drop=True)


def missing_report(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        miss = df[col].isna()
        n_miss = int(miss.sum())
        if n_miss == 0:
            rows.append(
                {
                    "column": col,
                    "missing": 0,
                    "missing_pct": 0.0,
                    "gap_count": 0,
                    "max_consecutive": 0,
                }
            )
            continue
        groups = (miss != miss.shift()).cumsum()
        runs = miss.groupby(groups).sum()
        rows.append(
            {
                "column": col,
                "missing": n_miss,
                "missing_pct": round(n_miss / len(df) * 100, 3),
                "gap_count": int((runs > 0).sum()),
                "max_consecutive": int(runs.max()),
            }
        )
    return pd.DataFrame(rows)


def _long_gap_mask(series: pd.Series, limit: int) -> pd.Series:
    """长度为 limit+1 及以上的连续缺失位置为 True。"""
    is_na = series.isna()
    if not is_na.any():
        return pd.Series(False, index=series.index)
    groups = (is_na != is_na.shift()).cumsum()
    return is_na.groupby(groups).transform("sum") > limit


def fill_missing(df: pd.DataFrame, limit: int = INTERP_LIMIT) -> pd.DataFrame:
    """
    数值列：线性插值，单段最多填 limit 小时。
    超过 limit 的连续断层整段保留 NaN，不从两端各补一段。
    风向：同类长度限制下的 ffill / bfill。
    """
    out = df.copy()
    for col in NUMERIC_COLS:
        long_gap = _long_gap_mask(out[col], limit)
        filled = out[col].interpolate(
            method="linear",
            limit=limit,
            limit_direction="both",
            limit_area="inside",
        )
        out[col] = filled.mask(long_gap)

    long_gap_wd = _long_gap_mask(out["wd"], limit)
    filled_wd = out["wd"].ffill(limit=limit).bfill(limit=limit)
    out["wd"] = filled_wd.mask(long_gap_wd)
    return out


def load_realtime(path: Path) -> pd.DataFrame:
    """实时档案与 PRSA 原始表对齐到同一套列，再走相同的限制插值与特征。"""
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["hour"] = df["datetime"].dt.hour
    if "station" not in df.columns:
        df["station"] = "Aotizhongxin"
    if "No" not in df.columns:
        df["No"] = np.arange(1, len(df) + 1)
    return df


def engineer_features(
    df: pd.DataFrame,
    wd_dummy_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    风向 One-Hot；hour / month 用正余弦周期编码。
    丢弃 year/month/day/hour 等离散时间列。风向为 NaN 时独热列全部置为 NaN。
    """
    out = df.copy()
    hour = out["hour"].astype(float)
    month = out["month"].astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    wd = out["wd"]
    wd_dummies = pd.get_dummies(wd, prefix="wd", dtype=float)
    if wd_dummy_cols is None:
        wd_dummy_cols = list(wd_dummies.columns)
    else:
        for col in wd_dummy_cols:
            if col not in wd_dummies.columns:
                wd_dummies[col] = 0.0
        wd_dummies = wd_dummies[wd_dummy_cols]
    wd_dummies.loc[wd.isna(), :] = np.nan
    out = pd.concat([out, wd_dummies], axis=1)

    cyclic_cols = ["hour_sin", "hour_cos", "month_sin", "month_cos"]
    feature_cols = NUMERIC_COLS + cyclic_cols + list(wd_dummy_cols)

    drop_cols = ["No", "year", "month", "day", "hour", "wd", "station"]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])
    return out, feature_cols


def split_by_time(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train : n_train + n_val].copy()
    test = df.iloc[n_train + n_val :].copy()
    return train, val, test


def fit_scaler(train_df: pd.DataFrame, feature_cols: list[str]) -> StandardScaler:
    """仅用训练集拟合；跳过含 NaN 的行，避免泄漏验证/测试分布。"""
    fit_data = train_df[feature_cols].to_numpy(dtype=float)
    finite_rows = np.isfinite(fit_data).all(axis=1)
    scaler = StandardScaler()
    scaler.fit(fit_data[finite_rows])
    return scaler


def transform_keep_nan(scaler: StandardScaler, values: np.ndarray) -> np.ndarray:
    """按训练集 mean/scale 变换，NaN 原样保留，便于后续按窗口丢弃。"""
    return (values - scaler.mean_) / scaler.scale_


def create_sequences(
    data: np.ndarray,
    window_size: int,
    horizon: int,
    target_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    滑窗：用过去 window_size 小时预测未来第 horizon 小时的目标。
    输入或标签任一含 NaN 则丢弃该样本。
    返回 X: (N, window_size, F), y: (N, 1)
    """
    n_rows, _ = data.shape
    last_start = n_rows - window_size - horizon + 1
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for start in range(max(0, last_start)):
        window = data[start : start + window_size]
        target = data[start + window_size + horizon - 1, target_index]
        if not np.isfinite(window).all() or not np.isfinite(target):
            continue
        xs.append(window)
        ys.append(float(target))

    if not xs:
        n_feat = data.shape[1]
        empty_x = torch.empty((0, window_size, n_feat), dtype=torch.float32)
        empty_y = torch.empty((0, 1), dtype=torch.float32)
        return empty_x, empty_y

    x_tensor = torch.tensor(np.stack(xs), dtype=torch.float32)
    y_tensor = torch.tensor(ys, dtype=torch.float32).unsqueeze(1)
    return x_tensor, y_tensor


def _count_candidate_windows(n_rows: int, window_size: int, horizon: int) -> int:
    return max(0, n_rows - window_size - horizon + 1)


def _era_blocks(featured: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = featured[featured["datetime"] < LIVE_ERA_START].copy()
    live = featured[featured["datetime"] >= LIVE_ERA_START].copy()
    return hist, live


def _split_blocks(hist: pd.DataFrame, live: pd.DataFrame) -> dict[str, list[pd.DataFrame]]:
    """原始段、实时段各自 70/10/20 时序划分，再按折合并。滑窗不跨 2017–2026 断层。"""
    h_train, h_val, h_test = split_by_time(hist)
    blocks: dict[str, list[pd.DataFrame]] = {
        "train": [h_train],
        "val": [h_val],
        "test": [h_test],
    }
    if len(live) >= WINDOW_SIZE + HORIZON + 30:
        l_train, l_val, l_test = split_by_time(live)
        blocks["train"].append(l_train)
        blocks["val"].append(l_val)
        blocks["test"].append(l_test)
    elif len(live):
        blocks["train"].append(live)
    return blocks


def _sequences_from_blocks(
    blocks: list[pd.DataFrame],
    scaler: StandardScaler,
    feature_cols: list[str],
    target_index: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    candidates = 0
    kept = 0
    n_feat = len(feature_cols)
    for part in blocks:
        if part.empty:
            continue
        candidates += _count_candidate_windows(len(part), WINDOW_SIZE, HORIZON)
        values = part[feature_cols].to_numpy(dtype=float)
        scaled = transform_keep_nan(scaler, values)
        x, y = create_sequences(scaled, WINDOW_SIZE, HORIZON, target_index)
        if x.shape[0]:
            xs.append(x)
            ys.append(y)
            kept += x.shape[0]
    if not xs:
        empty_x = torch.empty((0, WINDOW_SIZE, n_feat), dtype=torch.float32)
        empty_y = torch.empty((0, 1), dtype=torch.float32)
        return empty_x, empty_y, candidates, 0
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), candidates, kept


def main() -> None:
    df = load_raw(RAW_PATH)
    report_cols = NUMERIC_COLS + ["wd"]
    before = missing_report(df, report_cols)

    print("=== 原始数据 ===")
    print(f"行数: {len(df)}  时间范围: {df['datetime'].min()} ~ {df['datetime'].max()}")
    print(before.to_string(index=False))

    filled = fill_missing(df, limit=INTERP_LIMIT)
    after = missing_report(filled, report_cols)
    print(f"\n=== 限制插值后 (limit={INTERP_LIMIT}h，超长缺口保留 NaN) ===")
    print(after.to_string(index=False))
    print(f"剩余缺失单元格: {int(filled[report_cols].isna().sum().sum())}")

    featured, feature_cols = engineer_features(filled)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(CLEAN_PATH, index=False)
    print(f"\n特征列数: {len(feature_cols)}")
    print(f"已保存清洗+特征表: {CLEAN_PATH}")

    live_rows = 0
    if LIVE_PATH.exists():
        live_raw = load_realtime(LIVE_PATH)
        live_filled = fill_missing(live_raw, limit=INTERP_LIMIT)
        live_feat, _ = engineer_features(
            live_filled,
            wd_dummy_cols=[c for c in feature_cols if c.startswith("wd_")],
        )
        live_rows = len(live_feat)
        featured = pd.concat([featured, live_feat], ignore_index=True)
        featured = featured.sort_values("datetime").reset_index(drop=True)
        print(
            f"并入实时档案: {live_rows} 行  "
            f"{live_feat['datetime'].min()} ~ {live_feat['datetime'].max()}"
        )
    else:
        print("未找到实时档案，仅用原始数据集训练。")

    hist, live = _era_blocks(featured)
    blocks = _split_blocks(hist, live)
    print("\n=== 时序划分 (shuffle=False，原始/实时各自 70/10/20) ===")
    for name, parts in blocks.items():
        for i, part in enumerate(parts):
            tag = "PRSA" if i == 0 else "live"
            if part.empty:
                continue
            t0, t1 = part["datetime"].iloc[0], part["datetime"].iloc[-1]
            print(f"{name:5s}  {tag:4s}  {len(part):5d} 行  {t0} ~ {t1}")

    train_df = pd.concat(blocks["train"], ignore_index=True)
    scaler = fit_scaler(train_df, feature_cols)
    target_index = feature_cols.index(TARGET_COL)

    splits: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, parts in blocks.items():
        x, y, candidates, kept = _sequences_from_blocks(
            parts, scaler, feature_cols, target_index
        )
        splits[name] = (x, y)
        print(
            f"{name:5s} 窗口候选 {candidates} -> 保留 {kept}  "
            f"丢弃 {candidates - kept}  X{tuple(x.shape)}  y{tuple(y.shape)}"
        )

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")
    meta = {
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
        "target_index": target_index,
        "window_size": WINDOW_SIZE,
        "horizon": HORIZON,
        "interp_limit": INTERP_LIMIT,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "live_rows": live_rows,
        "sources": ["PRSA", "realtime"] if live_rows else ["PRSA"],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    (ARTIFACT_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload = {
        "X_train": splits["train"][0],
        "y_train": splits["train"][1],
        "X_val": splits["val"][0],
        "y_val": splits["val"][1],
        "X_test": splits["test"][0],
        "y_test": splits["test"][1],
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
        "target_index": target_index,
        "window_size": WINDOW_SIZE,
        "horizon": HORIZON,
    }
    torch.save(payload, ARTIFACT_DIR / "sequences.pt")
    print(f"\n已保存缩放器与张量: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
