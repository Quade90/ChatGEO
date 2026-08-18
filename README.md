# Geolocation model — inference-only package

Predicts a GPS location + uncertainty radius from a street-level photo.
No training data required.

## Setup

```
pip install -r requirements.txt
```

First run downloads the CLIP ViT-L/14 vision backbone (~1.7GB) from
HuggingFace Hub — needs internet once, then it's cached locally
(`~/.cache/huggingface`) and every run after that is offline.

Works on CPU, but runs much faster with a CUDA GPU if you have one.

## Run

```
python infer.py path/to/photo.jpg
python infer.py photo1.jpg photo2.jpg --out predictions.csv
```

Prints predicted latitude, longitude, and a radius (km) reflecting the
model's confidence — smaller radius means more confident.

## What's in here

- `infer.py` — run this
- `model.py` — model architecture (StagedModel: country classifier +
  cell classifier + per-cell offset regression)
- `staged_model.pt` — trained weights
- `cell_registry.csv` — the geocell definitions the model predicts over
- `calibration.json` — radius-calibration constants (fit on a validation set)

Not included: the CLIP ViT-L/14 backbone weights (downloaded from
HuggingFace Hub on first run instead, see Setup above).

## Notes

- Accuracy is best on outdoor/street-level photos, similar to what the
  model was trained on (Street View–style imagery). Indoor photos or
  close-up shots will still produce a prediction, just a less meaningful one.
