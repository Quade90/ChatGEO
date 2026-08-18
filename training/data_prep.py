"""
Combine our own 19,002 images with the downloaded OSV-5M external shards
into one unified training pool, derive countries, pick the top-K
"specialist" countries (>= CFG.MIN_IMAGES_FOR_SPECIALIST combined images),
and produce a stratified-by-country train/val split.

Output: combined.csv with columns
  image_id, latitude, longitude, country, source (own/external), image_path
plus train_sub.csv / val.csv (same columns, split) and
specialist_countries.txt (one ISO_A2 code per line).
"""
import glob
import os

import numpy as np
import pandas as pd

from config import CFG
from country_lookup import CountryLookup

SEED = CFG.SEED


def load_drive_side_map():
    m = pd.read_csv("country_drive_side.csv", index_col="country")["drive_side"]
    return m.to_dict()


def load_own(drive_side_map):
    df = pd.read_csv(CFG.OWN_GT_CSV, dtype={"image_id": str})
    lookup = CountryLookup()
    df["country"] = lookup.lookup_many(df["latitude"], df["longitude"])
    df["source"] = "own"
    df["image_path"] = df["image_id"].apply(lambda iid: os.path.join(CFG.OWN_IMG_DIR, iid + ".jpg"))
    # derived from country (own dataset has no drive_side of its own -- unlike
    # OSV-5M's external images, which ship it directly in their metadata)
    df["drive_side"] = df["country"].map(drive_side_map)
    return df[["image_id", "latitude", "longitude", "country", "source", "image_path", "drive_side"]]


def load_external():
    # figure out which ids we actually have image files for, across all downloaded shard dirs
    id_to_path = {}
    for d in CFG.OSV5M_IMG_DIRS:
        for p in glob.glob(os.path.join(d, "*.jpg")):
            iid = os.path.splitext(os.path.basename(p))[0]
            id_to_path[iid] = p
    print(f"Found {len(id_to_path)} external image files on disk across {len(CFG.OSV5M_IMG_DIRS)} shard dir(s)")

    have_ids = set(id_to_path.keys())
    chunks = []
    for chunk in pd.read_csv(CFG.OSV5M_META_CSV, usecols=["id", "latitude", "longitude", "country", "drive_side"],
                              dtype={"id": str, "country": str}, chunksize=500_000):
        chunk = chunk[chunk["id"].isin(have_ids)]
        if len(chunk):
            chunks.append(chunk)
    meta = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(
        columns=["id", "latitude", "longitude", "country", "drive_side"])
    meta = meta.rename(columns={"id": "image_id"})
    meta["source"] = "external"
    meta["image_path"] = meta["image_id"].map(id_to_path)
    meta["country"] = meta["country"].fillna(CFG.UNKNOWN_COUNTRY_LABEL)
    # drive_side comes straight from OSV-5M's own metadata here -- no derivation needed
    return meta[["image_id", "latitude", "longitude", "country", "source", "image_path", "drive_side"]]


def stratified_country_split(df, val_frac=CFG.VAL_FRAC, seed=SEED):
    rng = np.random.default_rng(seed)
    val_idx = []
    for country, group in df.groupby("country"):
        n_val = max(1, int(round(len(group) * val_frac))) if len(group) > 1 else 0
        if n_val > 0:
            val_idx.extend(rng.choice(group.index.values, size=n_val, replace=False))
    val_mask = df.index.isin(val_idx)
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


def main():
    drive_side_map = load_drive_side_map()

    own = load_own(drive_side_map)
    print(f"Own dataset: {len(own)} images, {own['country'].nunique()} countries "
          f"({(own['country'] == CFG.UNKNOWN_COUNTRY_LABEL).sum()} unresolved, "
          f"{own['drive_side'].isna().sum()} without a drive_side)")

    external = load_external()
    print(f"External dataset: {len(external)} images, {external['country'].nunique()} countries, "
          f"{external['drive_side'].isna().sum()} without a drive_side")

    combined = pd.concat([own, external], ignore_index=True)
    combined = combined.drop_duplicates(subset="image_id").reset_index(drop=True)
    print(f"Combined: {len(combined)} images, {combined['country'].nunique()} countries")

    counts = combined["country"].value_counts()
    specialist_countries = sorted(counts[counts >= CFG.MIN_IMAGES_FOR_SPECIALIST].index.tolist())
    specialist_countries = [c for c in specialist_countries if c != CFG.UNKNOWN_COUNTRY_LABEL]
    print(f"\n{len(specialist_countries)} countries qualify as specialists "
          f"(>= {CFG.MIN_IMAGES_FOR_SPECIALIST} combined images):")
    print(counts.loc[specialist_countries].sort_values(ascending=False))

    train_sub, val = stratified_country_split(combined)
    print(f"\ntrain_sub: {len(train_sub)}  val: {len(val)}")

    combined.to_csv("combined.csv", index=False)
    train_sub.to_csv("train_sub.csv", index=False)
    val.to_csv("val.csv", index=False)
    with open("specialist_countries.txt", "w") as f:
        f.write("\n".join(specialist_countries))

    print("\nWrote combined.csv, train_sub.csv, val.csv, specialist_countries.txt")


if __name__ == "__main__":
    main()
