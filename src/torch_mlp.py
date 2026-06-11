"""MLP for tabular data

训练一个多层感知机，与树模型对比。输入是 src.features 的防泄漏预处理(ColumnTransformer) 产出的稠密矩阵。
回归会对 y 标准化以利训练，分类用带 pos_weight的 BCE 处理类不平衡。含早停。
"""
import time
import numpy as np
import torch
import torch.nn as nn


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(256, 128, 64), p_drop=0.3):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p_drop)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fit_predict(Xtr, ytr, Xva, yva, Xte, task="reg",
                hidden=(256, 128, 64), p_drop=0.3, lr=1e-3, weight_decay=1e-5,
                epochs=300, batch=1024, patience=20, seed=42):
    """训练 MLP 并返回 (测试集预测, info)。task in {'reg','clf'}。"""
    torch.manual_seed(seed)
    device = get_device()
    info = {"device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}

    if task == "reg":
        y_mu, y_sd = float(ytr.mean()), float(ytr.std()) or 1.0
        ytr_s = (ytr - y_mu) / y_sd
        yva_s = (yva - y_mu) / y_sd
        loss_fn = nn.MSELoss()
    else:
        y_mu, y_sd = 0.0, 1.0
        ytr_s, yva_s = ytr.astype("float32"), yva.astype("float32")
        pos = float(ytr.mean())
        pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-6)], device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.as_tensor(ytr_s, dtype=torch.float32).view(-1, 1)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr_t, ytr_t), batch_size=batch, shuffle=True)
    Xva_t = torch.as_tensor(Xva, dtype=torch.float32, device=device)
    yva_t = torch.as_tensor(yva_s, dtype=torch.float32, device=device).view(-1, 1)

    model = MLP(Xtr.shape[1], hidden, p_drop).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best, best_state, bad, t0 = float("inf"), None, 0, time.time()
    ep = 0
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva_t), yva_t).item()
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    info["epochs_run"] = ep + 1
    info["train_seconds"] = round(time.time() - t0, 1)
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        out = model(torch.as_tensor(Xte, dtype=torch.float32, device=device)).cpu().numpy().ravel()
    if task == "reg":
        return out * y_sd + y_mu, info
    prob = 1.0 / (1.0 + np.exp(-out))
    return (prob >= 0.5).astype(int), info
