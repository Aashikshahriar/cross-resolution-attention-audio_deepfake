# Audio Deepfake Implementation

Resolution-aware cross-scale attention framework for audio deepfake detection.
Given an audio clip, three log-mel spectrograms are computed at different
time–frequency resolutions, encoded with a shared CNN, fused with cross-scale
attention, and regularized with a consistency loss that pulls the resolution
embeddings of bona fide speech together. Evaluated on ASVspoof 2019 (LA, PA),
the In-the-Wild dataset, and FoR (for-2sec, for-norm, for-rerec).

> **Status:** this repository is private during peer review and will be made
> public upon acceptance. See [Data and Code Availability](#data-and-code-availability).

## Setup

```
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Structure

```
asvspoof/       ASVspoof 2019 LA and PA
  preprocess_la.py / preprocess_pa.py   crop + 3-resolution log-mel -> cached .pt features
  train_la.py / train_pa.py             cross-scale attention model, EER-based checkpointing
  evaluate_la.py                        confusion matrix / ROC / t-SNE on the dev set
  gradcam_la.py                         Grad-CAM across the three resolutions

in_the_wild/    In-the-Wild dataset
  train.py                              speaker-disjoint 70/15/15 split, on-the-fly features
  evaluate.py                           confusion matrix / ROC / t-SNE on the test set

for_dataset/    Fake-or-Real (for-2sec, for-norm, for-rerec)
  preprocess.py                         crop + 3-resolution log-mel -> cached .pt features
  train.py                              shared encoder + dataset modulation (gamma/beta)
                                         + cross-resolution consistency loss
```

Each script assumes Kaggle-style paths (`/kaggle/input/...`, `/kaggle/working/...`) and
`DEVICE = "cuda"`. Adjust the `ROOT` / `AUDIO_DIR` / `SAVE_DIR` / `DEVICE` constants at the
top of each file to run locally.

## Data and Code Availability

The datasets used in this study are publicly available from their original sources:
ASVspoof 2019, Fake-or-Real (FoR), and In-the-Wild. Access is subject to the terms of
their respective providers.

This repository will be made public upon acceptance of the associated manuscript. Until
then it is shared privately for editorial and peer-review purposes only.

## Citation

Citation details will be added once the associated manuscript is published.

## License

License to be added on public release.
