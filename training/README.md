# Training pipeline

The full pipeline used to train the model in the repo root, so you can
retrain it on your own dataset. Does not include our training images or
the OSV-5M external data we used — bring your own.

## Setup

```
pip install -r requirements.txt
```

## Your dataset

You need:
- A CSV with columns `image_id, latitude, longitude` (one row per image).
- A directory of images named `<image_id>.jpg` (or the id itself already
  ends in `.jpg`/`.jpeg`/`.png`).

Point the pipeline at them with environment variables (defaults below are
just what this machine's paths happened to be — override all of them):

```bash
export GEO_OWN_GT_CSV=/path/to/your/ground_truth.csv
export GEO_OWN_IMG_DIR=/path/to/your/images/
export GEO_COUNTRY_GEOJSON=$(pwd)/country_boundaries.geojson   # bundled in this folder
export GEO_TEST_IMG_DIR=/path/to/test/images/       # only needed for predict.py's test-set pass
export GEO_SAMPLE_SUB_CSV=/path/to/sample_submission.csv       # only needed for predict.py

# Optional second "external" data source, OSV-5M-metadata-shaped
# (id,latitude,longitude,country,drive_side columns). If you don't have
# one, point GEO_OSV5M_META_CSV at an empty CSV with just that header row
# and leave GEO_OSV5M_IMG_DIRS unset (empty string):
export GEO_OSV5M_META_CSV=/path/to/external_meta.csv
export GEO_OSV5M_IMG_DIRS=/path/to/shard/00,/path/to/shard/01

# CLIP backbone: defaults to downloading from HuggingFace Hub on first run
# (~1.7GB, then cached). Set this only if you've vendored the weights
# locally for offline use:
export GEO_BACKBONE_PATH=/path/to/local/clip_vit_l14
```

## Run, in order

```bash
python data_prep.py          # combine own(+external) data, derive countries, stratified train/val split
python build_geocells.py     # quadtree geocells: global fallback + per-specialist-country
python extract_features.py --split combined --out combined_features.npz
python train.py              # trains staged_model.pt, prints metrics.json
python predict.py            # calibrates radius on val, writes submission_staged.csv (needs --sample_submission
                              # and a --test_features file from `extract_features.py --split test` first)
```

`train.py` also takes:
- `--temperature_km` (distance-weighted country-CE smoothing scale, default 1800)
- `--cell_temperature_km` / `--cell_k` (distance-weighted cell-CE smoothing — spreads label-smoothing mass to each cell's `k` nearest neighbor cells instead of uniformly across all of them; see `cell_distances.py`. Defaults 200km / 20 neighbors. This is a sparse, top-K version of the same idea as the country smoothing — a full pairwise distance matrix isn't feasible once you have thousands of cells.)
- `--patience` (early-stopping patience in epochs, default from `config.py`'s `CFG.PATIENCE`)
- `--out` / `--metrics_out` if you want to sweep or avoid overwriting a previous run.

`local_eval.py` has the local approximation of the competition's scoring
metric (distance decay + calibration bonus/penalty + country bonus,
median across images) if you want to compare runs the same way we did —
see `predict.py`'s `run()` pattern in the main repo, or import
`local_eval.score()` directly against your own predictions.

## Notes

- `country_lookup.py` derives country for your own dataset via
  point-in-polygon lookup against `country_boundaries.geojson`. That file
  (Natural Earth data) sets `ISO_A2 = "-99"` for ~20 real countries
  (Belgium, UK, Netherlands, Portugal, Norway, Serbia, and others — the
  usable code is in a separate `ISO_A2_EH` field instead). This is now
  handled: it falls back `ISO_A2` → `ISO_A2_EH` → a name-based override
  (China, which has `-99` in both fields) → `UNKNOWN_COUNTRY_LABEL` if
  still unresolved.
- `quadtree.py`'s `assign_to_cells()` processes points in chunks
  (`chunk_size=2000` by default) rather than all at once — with a big
  enough dataset (deep quadtree splits → many cells) the naive all-at-once
  version can build a broadcast matrix large enough to exhaust memory
  (observed: an 8GB spike in 4 seconds at ~37k points × 16k cells). If
  you're training on a much smaller dataset than that this won't matter,
  but the chunking is harmless either way.
