"""
Config for the staged (country classifier -> conditioned fine localizer)
model. Adapted from self.py's CFG, trimmed: no radius head (Section 12's
pinball-loss RadiusHead), no OCR/language prior (Section 7) -- both
deliberately deprioritized. Radius is calibrated post-hoc instead (see
predict.py), matching the empirical-percentile approach already validated
on the real leaderboard in hybrid_model/.

Dataset/backbone paths read from environment variables (GEO_*), falling
back to this machine's actual paths as defaults -- lets the same pipeline
be pointed at a different dataset/machine without editing this file. See
training/README.md in the ChatGEO repo for the env var list.
"""
import os


class CFG:
    # --- paths (own base dataset) ---
    OWN_GT_CSV = os.environ.get(
        "GEO_OWN_GT_CSV", "/home/ajay/AI_GUILD/guild_hack/training_dataset/noised_dataset/ground_truth_coordinates.csv")
    OWN_IMG_DIR = os.environ.get(
        "GEO_OWN_IMG_DIR", "/home/ajay/AI_GUILD/guild_hack/training_dataset/noised_dataset/images")
    COUNTRY_GEOJSON = os.environ.get(
        "GEO_COUNTRY_GEOJSON", "/home/ajay/AI_GUILD/guild_hack/kaggle_data/country_boundaries.geojson")
    TEST_IMG_DIR = os.environ.get(
        "GEO_TEST_IMG_DIR", "/home/ajay/AI_GUILD/guild_hack/kaggle_data/test_images_sampled")
    SAMPLE_SUB_CSV = os.environ.get(
        "GEO_SAMPLE_SUB_CSV", "/home/ajay/AI_GUILD/guild_hack/kaggle_data/sample_submission.csv")

    # --- external OSV-5M data (optional -- point GEO_OSV5M_IMG_DIRS at an
    # empty string and GEO_OSV5M_META_CSV at an empty-but-headered CSV
    # (id,latitude,longitude,country,drive_side) if you don't have a second
    # "external" data source) ---
    OSV5M_META_CSV = os.environ.get(
        "GEO_OSV5M_META_CSV", "/home/ajay/AI_GUILD/guild_hack/osv5m_external/train_meta.csv")
    _osv5m_dirs_env = os.environ.get("GEO_OSV5M_IMG_DIRS")
    OSV5M_IMG_DIRS = (
        [d for d in _osv5m_dirs_env.split(",") if d] if _osv5m_dirs_env is not None else [
            "/home/ajay/AI_GUILD/guild_hack/osv5m_external/images/train/00",
            "/home/ajay/AI_GUILD/guild_hack/osv5m_external/images/train/01",
            "/home/ajay/AI_GUILD/guild_hack/osv5m_external/images/train/02",
            "/home/ajay/AI_GUILD/guild_hack/osv5m_external/images/train/03",
        ]
    )

    # --- country derivation fallback (own images only; OSV-5M ships its own country column) ---
    COUNTRY_NEAREST_FALLBACK_DEG = 1.0
    UNKNOWN_COUNTRY_LABEL = "UNK"

    # --- specialist-country selection ---
    MIN_IMAGES_FOR_SPECIALIST = 500   # a country needs >= this many combined images to get its own quadtree

    # --- geocells ---
    GLOBAL_DO_SPLIT = 80    # matches hybrid_model's validated setting
    GLOBAL_DEPTH = 8
    SPECIALIST_DO_SPLIT = 40  # finer within-country cells can afford a lower threshold (still enough for stable centroids)
    SPECIALIST_DEPTH = 8

    # --- backbone ---
    # Defaults to the HF Hub repo ID -- downloads (~1.7GB) and caches
    # locally on first run. Set GEO_BACKBONE_PATH to a local folder path
    # instead for zero-network / offline inference (vendor the weights
    # yourself, e.g. via transformers' snapshot_download, then point this
    # at that folder).
    BACKBONE_PATH = os.environ.get("GEO_BACKBONE_PATH", "laion/CLIP-ViT-L-14-laion2B-s32B-b82K")

    # --- model ---
    HIDDEN_DIM = 512
    COUNTRY_HIDDEN = 512

    # --- loss weighting ---
    W_COUNTRY_CE = 1.0
    W_CELL_CE = 1.0
    W_DRIVE_SIDE = 0.5   # auxiliary regularizer, lower weight than the main location signals
    W_HAVERSINE = 0.0   # cell classification + offset regression already targets location; see model.py note
    LABEL_SMOOTHING = 0.1
    COUNTRY_DIST_TEMPERATURE_KM = 1800.0   # distance-weighted country CE smoothing scale, see country_distances.py

    # --- training ---
    BATCH_SIZE = 256
    LR = 2e-4
    WEIGHT_DECAY = 1e-4
    MAX_EPOCHS = 200
    PATIENCE = 20
    SEED = 42

    # --- validation split ---
    VAL_FRAC = 0.1
