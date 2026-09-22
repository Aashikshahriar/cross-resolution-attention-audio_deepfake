# In-the-Wild: speaker-disjoint split, on-the-fly mel extraction, cross-scale attention model.

import os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import roc_curve, accuracy_score, roc_auc_score
from tqdm import tqdm

BASE = "/kaggle/input/in-the-wild-audio-deepfake"
AUDIO_DIR = f"{BASE}/release_in_the_wild"
META_PATH = f"{BASE}/meta.csv"

SR = 16000
CROP_SEC = 4.0
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
DEVICE = "cuda"
SAVE_DIR = "/kaggle/working/models"
os.makedirs(SAVE_DIR, exist_ok=True)

meta = pd.read_csv(META_PATH)
meta["label"] = meta["label"].replace({"bona-fide": "real", "spoof": "fake"})

# speaker-disjoint 70/15/15 split
speakers = meta["speaker"].unique()
np.random.seed(42)
np.random.shuffle(speakers)
n = len(speakers)
train_spk = speakers[:int(0.7 * n)]
val_spk = speakers[int(0.7 * n):int(0.85 * n)]
test_spk = speakers[int(0.85 * n):]


def subset(spk_list):
    return meta[meta["speaker"].isin(spk_list)].reset_index(drop=True)


df_train, df_val, df_test = subset(train_spk), subset(val_spk), subset(test_spk)
print(f"Train speakers: {len(train_spk)} | Val: {len(val_spk)} | Test: {len(test_spk)}")

mel1 = torchaudio.transforms.MelSpectrogram(SR, 400, 160, n_mels=64).to(DEVICE)
mel2 = torchaudio.transforms.MelSpectrogram(SR, 1024, 256, n_mels=128).to(DEVICE)
mel3 = torchaudio.transforms.MelSpectrogram(SR, 2048, 512, n_mels=128).to(DEVICE)


def random_crop(y):
    L = int(CROP_SEC * SR)
    if y.shape[-1] < L:
        return F.pad(y, (0, L - y.shape[-1]))
    s = random.randint(0, y.shape[-1] - L)
    return y[:, s:s + L]


def compute_mels(y):
    return (torch.log(mel1(y) + 1e-6), torch.log(mel2(y) + 1e-6), torch.log(mel3(y) + 1e-6))


class InTheWildDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        label = 1 if r.label == "fake" else 0
        wav = os.path.join(AUDIO_DIR, r.label, r.file)
        try:
            y, _ = torchaudio.load(wav)
            y = random_crop(y).to(DEVICE)
            m1, m2, m3 = compute_mels(y)
            return m1, m2, m3, label
        except Exception:
            return self.__getitem__(random.randint(0, len(self.df) - 1))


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

    def forward(self, m1, m2, m3, return_feats=False):
        z1, z2, z3 = self.enc(m1), self.enc(m2), self.enc(m3)
        Z = torch.stack([z1, z2, z3], dim=1)  # [B, 3, 128]
        Z, _ = self.attn(Z, Z, Z)
        logits = self.cls(Z.mean(1)).squeeze()
        return (logits, z1, z2, z3) if return_feats else logits


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    return fpr[np.argmin(np.abs(fnr - fpr))]


if __name__ == "__main__":
    train_loader = DataLoader(InTheWildDataset(df_train), BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(InTheWildDataset(df_val), BATCH_SIZE, shuffle=False, num_workers=0)

    model = nn.DataParallel(FoRModel().to(DEVICE))
    opt = Adam(model.parameters(), lr=LR)
    best_eer = 1.0

    for epoch in range(EPOCHS):
        model.train()
        for m1, m2, m3, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            y = y.float().to(DEVICE)
            out = model(m1, m2, m3)
            loss = F.binary_cross_entropy_with_logits(out, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        yt, ys = [], []
        with torch.no_grad():
            for m1, m2, m3, y in val_loader:
                out = torch.sigmoid(model(m1, m2, m3))
                yt.extend(y.numpy())
                ys.extend(out.cpu().numpy())

        acc = accuracy_score(yt, np.array(ys) > 0.5)
        e = eer(yt, ys)
        auc = roc_auc_score(yt, ys)
        print(f"[VAL] Acc={acc:.4f} | EER={e:.4f} | AUC={auc:.4f}")

        if e < best_eer:
            best_eer = e
            torch.save(model.state_dict(), f"{SAVE_DIR}/best_in_the_wild.pt")
            print("saved best model")

    print("Training complete")
