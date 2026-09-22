# ASVspoof 2019 LA training: cross-scale attention model, EER-based model selection.

import os, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import accuracy_score, roc_curve
from tqdm import tqdm

ROOT = "/kaggle/working/la_preprocessed"
SAVE_DIR = "/kaggle/working/models"
os.makedirs(SAVE_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4
DEVICE = "cuda"


def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    return fpr[np.argmin(np.abs(fnr - fpr))]


class ASVFeatureDataset(Dataset):
    def __init__(self, split):
        self.samples = []
        for label, y in [("bonafide", 0), ("spoof", 1)]:
            for f in glob.glob(f"{ROOT}/{split}/{label}/*.pt"):
                self.samples.append((f, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        f, label = self.samples[idx]
        data = torch.load(f)
        return data["m1"].float(), data["m2"].float(), data["m3"].float(), label


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1).squeeze(-1)


class FoRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.cls = nn.Linear(128, 1)

    def forward(self, m1, m2, m3):
        z1, z2, z3 = self.enc(m1), self.enc(m2), self.enc(m3)
        Z = torch.stack([z1, z2, z3], dim=1)   # [B, 3, 128]
        Z, _ = self.attn(Z, Z, Z)
        return self.cls(Z.mean(1)).squeeze()


if __name__ == "__main__":
    train_loader = DataLoader(ASVFeatureDataset("train"), batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=2, persistent_workers=True)
    dev_loader = DataLoader(ASVFeatureDataset("dev"), batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=2, persistent_workers=True)

    model = nn.DataParallel(FoRModel().to(DEVICE))
    optimizer = Adam(model.parameters(), lr=LR)
    best_eer = 1.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for m1, m2, m3, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            m1, m2, m3 = m1.to(DEVICE), m2.to(DEVICE), m3.to(DEVICE)
            y = y.float().to(DEVICE)

            logits = model(m1, m2, m3)
            loss = F.binary_cross_entropy_with_logits(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        y_true, y_score = [], []
        with torch.no_grad():
            for m1, m2, m3, y in dev_loader:
                m1, m2, m3 = m1.to(DEVICE), m2.to(DEVICE), m3.to(DEVICE)
                logits = model(m1, m2, m3)
                y_true.extend(y.numpy())
                y_score.extend(torch.sigmoid(logits).cpu().numpy())

        acc = accuracy_score(y_true, np.array(y_score) > 0.5)
        eer = compute_eer(y_true, y_score)
        print(f"[DEV] Epoch {epoch + 1} | Loss={running_loss / len(train_loader):.4f} | "
              f"Acc={acc:.4f} | EER={eer:.4f}")

        if eer < best_eer:
            best_eer = eer
            torch.save(model.state_dict(), f"{SAVE_DIR}/best_asvspoof2019_LA.pt")
            print("saved best model (lowest EER)")

    print(f"\nTraining complete | Best Dev EER: {best_eer:.4f}")
