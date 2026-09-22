# Grad-CAM on a single ASVspoof LA clip, across the three spectral resolutions.

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import matplotlib.pyplot as plt

DEVICE = "cuda"
SAVE_DIR = "/kaggle/working/gradcam"
os.makedirs(SAVE_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 14, "font.weight": "bold",
                      "axes.labelweight": "bold", "axes.titleweight": "bold"})

SR = 16000
CROP_SEC = 4.0

mel1 = torchaudio.transforms.MelSpectrogram(SR, 400, 160, n_mels=64).to(DEVICE)
mel2 = torchaudio.transforms.MelSpectrogram(SR, 1024, 256, n_mels=128).to(DEVICE)
mel3 = torchaudio.transforms.MelSpectrogram(SR, 2048, 512, n_mels=128).to(DEVICE)


def crop(y):
    L = int(SR * CROP_SEC)
    if y.shape[-1] < L:
        return F.pad(y, (0, L - y.shape[-1]))
    return y[:, :L]


def mels(y):
    return (torch.log(mel1(y) + 1e-6), torch.log(mel2(y) + 1e-6), torch.log(mel3(y) + 1e-6))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        feat = self.net(x)
        z = self.pool(feat).squeeze(-1).squeeze(-1)
        return z, feat


class FoR(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.cls = nn.Linear(128, 1)

    def forward(self, m1, m2, m3, return_feats=False):
        z1, f1 = self.enc(m1)
        z2, f2 = self.enc(m2)
        z3, f3 = self.enc(m3)
        Z = torch.stack([z1, z2, z3], 1)
        Z, _ = self.attn(Z, Z, Z)
        logit = self.cls(Z.mean(1)).squeeze()
        return (logit, (f1, f2, f3)) if return_feats else logit


if __name__ == "__main__":
    model = FoR().to(DEVICE)
    state = torch.load("/kaggle/working/models/best_asvspoof2019_LA.pt", map_location=DEVICE)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    wav = "/kaggle/input/asvpoof-2019-dataset/LA/LA/ASVspoof2019_LA_dev/flac/LA_D_1047731.flac"
    y, _ = torchaudio.load(wav)
    y = crop(y).to(DEVICE)

    m1, m2, m3 = mels(y)
    m1, m2, m3 = m1.unsqueeze(0), m2.unsqueeze(0), m3.unsqueeze(0)

    logit, feats = model(m1, m2, m3, return_feats=True)

    cams = []
    for feat in feats:
        grad = torch.autograd.grad(logit, feat, torch.ones_like(logit), retain_graph=True)[0]
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * feat).sum(dim=1))
        cam = cam / (cam.max() + 1e-6)
        cams.append(cam[0].detach().cpu().numpy())

    specs = [m1[0, 0].cpu().numpy(), m2[0, 0].cpu().numpy(), m3[0, 0].cpu().numpy()]
    titles = ["Low Resolution", "Mid Resolution", "High Resolution"]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5), dpi=300)
    for i in range(3):
        ax[i].imshow(specs[i], aspect="auto", origin="lower", cmap="gray")
        ax[i].imshow(cams[i], aspect="auto", origin="lower", cmap="magma", alpha=0.55)
        ax[i].set_title(titles[i]); ax[i].set_xlabel("Time"); ax[i].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/gradcam_low_mid_high.png", dpi=300, bbox_inches="tight")
    plt.show()
    print("Grad-CAM saved:", f"{SAVE_DIR}/gradcam_low_mid_high.png")
