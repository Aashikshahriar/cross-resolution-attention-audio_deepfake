# FoR multi-dataset training: shared encoder with dataset-conditioned modulation (gamma/beta),
# per-dataset classification heads, and consistency loss across resolutions for real speech.

import os, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import roc_curve, accuracy_score
from tqdm import tqdm

ROOT = "/kaggle/working/for_preprocessed"
DATASETS = ["for-2sec", "for-norm", "for-rerec"]

BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
LAMBDA_CONS = 0.1
DEVICE = "cuda"
SAVE_DIR = "/kaggle/working/models"
os.makedirs(SAVE_DIR, exist_ok=True)


def compute_eer(y_true, y_score):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    return fpr[np.argmin(np.abs(fnr - fpr))]


class FoRFeatureDataset(Dataset):
    def __init__(self, dataset, split):
        self.samples = []
        self.dataset_id = DATASETS.index(dataset)
        for label, y in [("real", 0), ("fake", 1)]:
            path = f"{ROOT}/{dataset}/{split}/{label}"
            if not os.path.exists(path):
                continue
            for f in glob.glob(f"{path}/*.pt"):
                self.samples.append((f, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        f, label = self.samples[idx]
        data = torch.load(f)
        return data["m1"].float(), data["m2"].float(), data["m3"].float(), label, self.dataset_id


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.gamma = nn.Embedding(len(DATASETS), 128)
        self.beta = nn.Embedding(len(DATASETS), 128)

    def forward(self, x, d):
        z = self.conv(x).squeeze(-1).squeeze(-1)
        return self.gamma(d) * z + self.beta(d)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(len(DATASETS))])

    def forward(self, m1, m2, m3, d):
        z1, z2, z3 = self.encoder(m1, d), self.encoder(m2, d), self.encoder(m3, d)
        Z = torch.stack([z1, z2, z3], dim=1)
        Z, _ = self.attn(Z, Z, Z)
        Z = Z.mean(1)

        logits = torch.zeros(len(d), device=d.device)
        for i in range(len(DATASETS)):
            idx = (d == i)
            if idx.any():
                logits[idx] = self.heads[i](Z[idx]).squeeze()
        return logits, [z1, z2, z3]


def consistency_loss(zs, labels):
    loss = 0
    for i in range(3):
        for j in range(i + 1, 3):
            zi = F.normalize(zs[i], dim=1)
            zj = F.normalize(zs[j], dim=1)
            mask = (labels == 0).float().unsqueeze(1)   # real speech only
            loss += ((zi - zj) ** 2 * mask).mean()
    return loss


if __name__ == "__main__":
    train_loaders, val_loaders = {}, {}
    for ds in DATASETS:
        train_loaders[ds] = DataLoader(FoRFeatureDataset(ds, "training"), BATCH_SIZE, shuffle=True,
                                        num_workers=2, persistent_workers=True)
        val_loaders[ds] = DataLoader(FoRFeatureDataset(ds, "validation"), BATCH_SIZE, shuffle=False,
                                      num_workers=2, persistent_workers=True)

    model = nn.DataParallel(Model().to(DEVICE))
    optimizer = Adam(model.parameters(), lr=LR)
    best_eer = {ds: 1.0 for ds in DATASETS}

    for epoch in range(EPOCHS):
        model.train()
        for ds, loader in train_loaders.items():
            for m1, m2, m3, label, d in tqdm(loader, desc=f"Train {ds} | Epoch {epoch + 1}"):
                m1, m2, m3 = m1.to(DEVICE), m2.to(DEVICE), m3.to(DEVICE)
                label = label.float().to(DEVICE)
                d = d.to(DEVICE)

                pred, zs = model(m1, m2, m3, d)
                loss = (F.binary_cross_entropy_with_logits(pred, label)
                        + LAMBDA_CONS * consistency_loss(zs, label))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            for ds, loader in val_loaders.items():
                y_true, y_score = [], []
                for m1, m2, m3, label, d in loader:
                    m1, m2, m3 = m1.to(DEVICE), m2.to(DEVICE), m3.to(DEVICE)
                    label, d = label.to(DEVICE), d.to(DEVICE)

                    pred, _ = model(m1, m2, m3, d)
                    y_true.extend(label.cpu().numpy())
                    y_score.extend(torch.sigmoid(pred).cpu().numpy())

                acc = accuracy_score(y_true, np.array(y_score) > 0.5)
                eer = compute_eer(y_true, y_score)
                print(f"[VAL] {ds} | Acc={acc:.4f} | EER={eer:.4f}")

                if eer < best_eer[ds]:
                    best_eer[ds] = eer
                    torch.save(model.state_dict(), f"{SAVE_DIR}/best_{ds}.pt")
                    print(f"saved best model for {ds}")

    print("Training complete")
