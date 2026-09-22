# FoR (for-2sec, for-norm, for-rerec) preprocessing: crop, multi-resolution log-mel, cache to disk.

import os, glob, random, torch
import torchaudio
import torch.nn.functional as F
from tqdm import tqdm

ROOT = "/kaggle/input/the-fake-or-real-dataset"
OUT_ROOT = "/kaggle/working/for_preprocessed"

DATASETS = ["for-2sec", "for-norm", "for-rerec"]
DATASET_DIR = {
    "for-2sec": "for-2seconds",
    "for-norm": "for-norm",
    "for-rerec": "for-rerecorded",
}

SPLITS = ["training", "validation"]   # no test preprocessing
LABELS = ["real", "fake"]

SR = 16000
CROP_SEC = 2.0

os.makedirs(OUT_ROOT, exist_ok=True)


def random_crop(y, sr, sec=CROP_SEC):
    L = int(sec * sr)
    if y.shape[-1] < L:
        return F.pad(y, (0, L - y.shape[-1]))
    start = random.randint(0, y.shape[-1] - L)
    return y[:, start:start + L]


mel_r1 = torchaudio.transforms.MelSpectrogram(SR, n_fft=400, hop_length=160, n_mels=64)
mel_r2 = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=256, n_mels=128)
mel_r3 = torchaudio.transforms.MelSpectrogram(SR, n_fft=2048, hop_length=512, n_mels=128)


if __name__ == "__main__":
    for ds in DATASETS:
        for split in SPLITS:
            for label in LABELS:
                in_dir = f"{ROOT}/{ds}/{DATASET_DIR[ds]}/{split}/{label}"
                if not os.path.exists(in_dir):
                    continue

                out_dir = f"{OUT_ROOT}/{ds}/{split}/{label}"
                os.makedirs(out_dir, exist_ok=True)

                files = glob.glob(f"{in_dir}/*.wav")
                print(f"{ds} | {split} | {label} | files: {len(files)}")

                for f in tqdm(files):
                    try:
                        y, _ = torchaudio.load(f)
                        y = random_crop(y, SR)

                        m1 = torch.log(mel_r1(y) + 1e-6).half()
                        m2 = torch.log(mel_r2(y) + 1e-6).half()
                        m3 = torch.log(mel_r3(y) + 1e-6).half()

                        save_path = os.path.join(out_dir, os.path.basename(f).replace(".wav", ".pt"))
                        torch.save({"m1": m1, "m2": m2, "m3": m3}, save_path)
                    except Exception:
                        continue

    print("FoR preprocessing complete")
