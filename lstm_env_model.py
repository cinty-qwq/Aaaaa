import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset


class EnvDataset(Dataset):
    """环境参数序列数据集。"""

    def __init__(self, data, seq_len, pred_len):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.data = torch.tensor(data, dtype=torch.float32)

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return x, y


class LSTMPredictor(nn.Module):
    """LSTM 环境参数预测模型。"""

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        output_size,
        pred_len,
        dropout=0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, output_size * pred_len)
        self.output_size = output_size
        self.pred_len = pred_len

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out.view(-1, self.pred_len, self.output_size)


def train_model(model, train_loader, val_loader, epochs=100, lr=1e-3, device="cpu"):
    """训练模型并保存验证集最优权重。"""

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    best_val = float("inf")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += criterion(pred, y).item()

        scheduler.step()
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "lstm_env_best.pth")


def evaluate_model(model, data_loader, scaler, device="cpu"):
    """反归一化后输出 RMSE 与 MAE。"""

    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            preds.append(pred)
            targets.append(y.numpy())

    preds = np.concatenate(preds, axis=0).reshape(-1, 3)
    targets = np.concatenate(targets, axis=0).reshape(-1, 3)
    preds = scaler.inverse_transform(preds)
    targets = scaler.inverse_transform(targets)

    for i, name in enumerate(["温度", "相对湿度", "光照强度"]):
        rmse = np.sqrt(mean_squared_error(targets[:, i], preds[:, i]))
        mae = mean_absolute_error(targets[:, i], preds[:, i])
        print(f"{name}: RMSE={rmse:.4f}, MAE={mae:.4f}")

    return preds, targets


def rolling_predict(model, recent_seq, scaler, steps=6, device="cpu"):
    """
    recent_seq: numpy array, shape=(seq_len, 3)，归一化后的最近序列
    steps: 预测步数，每步10 min，steps=6对应未来1 h
    """

    model.eval()
    seq = torch.tensor(recent_seq, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_norm = model(seq).squeeze(0).cpu().numpy()  # (pred_len, 3)

    pred = scaler.inverse_transform(pred_norm[:steps])
    return pred


if __name__ == "__main__":
    SEQ_LEN = 36
    PRED_LEN = 6
    BATCH = 32
    EPOCHS = 100

    df = pd.read_csv("env_data.csv")
    features = df[["temperature", "humidity", "light"]].values.astype(np.float32)

    scaler = MinMaxScaler()
    data_norm = scaler.fit_transform(features)

    split = int(len(data_norm) * 0.8)
    train_ds = EnvDataset(data_norm[:split], SEQ_LEN, PRED_LEN)
    val_ds = EnvDataset(data_norm[split:], SEQ_LEN, PRED_LEN)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False)

    model = LSTMPredictor(
        input_size=3,
        hidden_size=64,
        num_layers=2,
        output_size=3,
        pred_len=PRED_LEN,
    )

    train_model(model, train_dl, val_dl, epochs=EPOCHS)
    model.load_state_dict(torch.load("lstm_env_best.pth"))
    evaluate_model(model, val_dl, scaler)
