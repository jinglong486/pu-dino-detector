"""Weakly-supervised probe: tiny MLP on frozen DINO patch features.

Positives: patches inside high-mag footprints.
Negatives: random patches + hard negatives from baseline false positives.
Trains in minutes on CPU/GPU. One model for all feature types.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class Probe(nn.Module):
    def __init__(self, dim=1024, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def extract_patch_dataset(feat_maps, positives_list, n_neg_per_pos=5,
                          patch_size=14, seed=0):
    """feat_maps: list of [Ph, Pw, D]
    positives_list: list of [(x_px, y_px)] per map
    Returns X [N, D], y [N]
    """
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for feat_map, positives in zip(feat_maps, positives_list):
        ph, pw, d = feat_map.shape
        # positives: patches within radius of a high-mag center
        # footprint radius approx: use 3 patches (~42px) as positive zone
        for x, y in positives:
            py, px = y // patch_size, x // patch_size
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    qy, qx = py + dy, px + dx
                    if 0 <= qy < ph and 0 <= qx < pw:
                        Xs.append(feat_map[qy, qx]); ys.append(1)
        # negatives: random far patches, counted per-map (not cumulative)
        pos_patch = [(y // patch_size, x // patch_size) for x, y in positives]
        n_neg = len(positives) * n_neg_per_pos * 9
        neg_this_map = 0
        tries = 0
        while neg_this_map < n_neg and tries < n_neg * 10:
            tries += 1
            py = rng.integers(0, ph); px = rng.integers(0, pw)
            if any(abs(py - qy) <= 2 and abs(px - qx) <= 2 for qy, qx in pos_patch):
                continue
            Xs.append(feat_map[py, px]); ys.append(0)
            neg_this_map += 1
    return np.stack(Xs).astype(np.float32), np.array(ys, dtype=np.int64)


def train_probe(X, y, dim=1024, hidden=256, epochs=20, lr=1e-3,
                device=None, batch_size=512):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # balance classes
    pos_idx = np.where(y == 1)[0]; neg_idx = np.where(y == 0)[0]
    print(f"[probe] train: {len(pos_idx)} pos, {len(neg_idx)} neg")
    model = Probe(dim, hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # pos_weight for BCE
    pos_weight = torch.tensor([len(neg_idx) / max(1, len(pos_idx))],
                              dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).float())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model.train()
    for ep in range(epochs):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward(); opt.step()
            total += loss.item() * len(xb)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"[probe] epoch {ep+1}/{epochs} loss {total/len(ds):.4f}")
    model.eval()
    return model


@torch.no_grad()
def probe_score_map(model, feat_map, device=None, batch_size=4096):
    """Apply probe to a full dense feature map -> score [Ph, Pw]"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ph, pw, d = feat_map.shape
    flat = feat_map.reshape(-1, d)
    scores = []
    for i in range(0, len(flat), batch_size):
        xb = torch.from_numpy(flat[i:i+batch_size]).to(device)
        logits = model(xb)
        scores.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(scores).reshape(ph, pw)
    return scores.astype(np.float32)
