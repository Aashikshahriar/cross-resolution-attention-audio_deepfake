# ASVspoof 2019 LA preprocessing: crop, multi-resolution log-mel, cache to disk.

import os, random, torch
import pandas as pd
import torchaudio
import torch.nn.functional as F
from tqdm import tqdm

SR = 16000
CROP_SEC = 4.0
FIXED_LEN = int(SR * CROP_SEC)

ASV_ROOT = "/kaggle/input/asvpoof-2019-dataset/LA/LA"
PROTO_DIR = f"{ASV_ROOT}/ASVspoof2019_LA_cm_protocols"

AUDIO_DIR = {
    "train": f"{ASV_ROOT}/ASVspoof2019_LA_train/flac",
    "dev":   f"{ASV_ROOT}/ASVspoof2019_LA_dev/flac",
}

OUT_ROOT = "/kaggle/working/la_preprocessed"
os.makedirs(OUT_ROOT, exist_ok=True)

# three STFT resolutions (fine / medium / coarse)
mel1 = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=400, hop_length=160, n_mels=64)
mel2 = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=256, n_mels=128)
mel3 = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=2048, hop_length=512, n_mels=128)


def crop_audio(y, train=True):
    if y.shape[-1] < FIXED_LEN:
        y = F.pad(y, (0, FIXED_LEN - y.shape[-1]))
    start = random.randint(0, y.shape[-1] - FIXED_LEN) if train else (y.shape[-1] - FIXED_LEN) // 2
    return y[:, start:start + FIXED_LEN]


def compute_mels(y):
    return {
        "m1": torch.log(mel1(y) + 1e-6).half(),
        "m2": torch.log(mel2(y) + 1e-6).half(),
        "m3": torch.log(mel3(y) + 1e-6).half(),
    }


def load_proto(split):
    file = {
        "train": "ASVspoof2019.LA.cm.train.trn.txt",
        "dev":   "ASVspoof2019.LA.cm.dev.trl.txt",
    }[split]
    return pd.read_csv(f"{PROTO_DIR}/{file}", sep=" ", names=["utt", "speaker", "attack", "label"])


if __name__ == "__main__":
    for split in ["train", "dev"]:
        df = load_proto(split)
        print(f"\nProcessing {split.upper()} | Files: {len(df)}")

        for lbl in ["bonafide", "spoof"]:
            os.makedirs(f"{OUT_ROOT}/{split}/{lbl}", exist_ok=True)

        for _, row in tqdm(df.iterrows(), total=len(df)):
            utt, label = row.utt, row.label
            wav_path = f"{AUDIO_DIR[split]}/{utt}.flac"
            out_path = f"{OUT_ROOT}/{split}/{label}/{utt}.pt"

            if os.path.exists(out_path):
                continue
            try:
                y, sr = torchaudio.load(wav_path)
                if sr != SR:
                    y = torchaudio.functional.resample(y, sr, SR)
                y = crop_audio(y, train=(split == "train"))
                torch.save(compute_mels(y), out_path)
            except Exception:
                continue

    print("\nLA preprocessing complete")
