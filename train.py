"""
LSTM 训练、早停与测试集真实量纲评估。
"""

from __future__ import annotations

import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from paths import ARTIFACT_DIR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEQUENCES_PATH = ARTIFACT_DIR / "sequences.pt"
SCALER_PATH = ARTIFACT_DIR / "scaler.joblib"
BEST_MODEL_PATH = ARTIFACT_DIR / "best_lstm_model.pth"
PLOT_PATH = ARTIFACT_DIR / "predict_plot.png"

INPUT_SIZE = 31
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
OUTPUT_SIZE = 1
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 10
TARGET_INDEX = 0
SEED = 42


class PM25LSTM(nn.Module):
    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        output_size: int = OUTPUT_SIZE,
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


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_splits(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def make_loader(
    x: torch.Tensor,
    y: torch.Tensor,
    shuffle: bool,
    batch_size: int = BATCH_SIZE,
) -> DataLoader:
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def inverse_pm25(values: np.ndarray, scaler, target_index: int = TARGET_INDEX) -> np.ndarray:
    """用训练集 StandardScaler 把归一化 PM2.5 还原为 ug/m^3。"""
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    return y * scaler.scale_[target_index] + scaler.mean_[target_index]


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
        bs = xb.size(0)
        total += loss.item() * bs
        n += bs
    return total / max(n, 1)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for xb, _ in loader:
        pred = model(xb.to(device)).cpu().numpy()
        chunks.append(pred)
    return np.concatenate(chunks, axis=0)


def train() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    splits = load_splits(SEQUENCES_PATH)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)
    test_loader = make_loader(X_test, y_test, shuffle=False)
    print(
        f"DataLoader  batch={BATCH_SIZE}  "
        f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}  "
        f"test={len(test_loader.dataset)}"
    )

    model = PM25LSTM().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val = float("inf")
    wait = 0
    history: list[tuple[int, float, float]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            bs = xb.size(0)
            running += loss.item() * bs
            seen += bs
        train_loss = running / max(seen, 1)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        history.append((epoch, train_loss, val_loss))
        print(f"Epoch {epoch:03d}/{MAX_EPOCHS}  train_MSE={train_loss:.6f}  val_MSE={val_loss:.6f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            wait = 0
            ARTIFACT_DIR.mkdir(exist_ok=True)
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> 保存最优权重  val_MSE={best_val:.6f}")
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"早停：验证集 Loss 连续 {PATIENCE} 个 epoch 未下降。")
                break

    print(f"\n最优验证 MSE={best_val:.6f}  权重: {BEST_MODEL_PATH}")

    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    y_pred_scaled = predict(model, test_loader, device)
    y_true_scaled = y_test.numpy()

    scaler = joblib.load(SCALER_PATH)
    y_pred = inverse_pm25(y_pred_scaled, scaler)
    y_true = inverse_pm25(y_true_scaled, scaler)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    print("\n=== 测试集（真实量纲 μg/m³） ===")
    print(f"RMSE = {rmse:.3f}")
    print(f"MAE  = {mae:.3f}")

    n_plot = min(300, len(y_true))
    hours = np.arange(n_plot)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(hours, y_true[:n_plot], label="真实 PM2.5", linewidth=1.6)
    ax.plot(hours, y_pred[:n_plot], label="预测 PM2.5", linewidth=1.6)
    ax.set_title("测试集前 300 小时：真实值 vs 预测值")
    ax.set_xlabel("小时序号")
    ax.set_ylabel("PM2.5 (μg/m³)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"对比图已保存: {PLOT_PATH}")


if __name__ == "__main__":
    train()
