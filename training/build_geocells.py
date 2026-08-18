"""
Build the unified two-tier cell registry:
  - global fallback cells (built from ALL train_sub points) get IDs 0..G-1
  - each specialist country's own finer cells (built from just that
    country's train_sub points) get IDs appended after, block by block

Every train_sub/val image gets exactly one TARGET cell id in this unified
space: its specialist-country cell if its country qualifies, otherwise its
global fallback cell. This is what the FineLocalizer's single combined
softmax (model.py) is trained against -- no separate "global-fallback-only"
path is needed at inference either, since the classifier's own argmax over
the whole unified space naturally lands on a specialist cell when confident
about a top-K country, or a global cell otherwise.
"""
import json

import numpy as np
import pandas as pd

from config import CFG
from quadtree import build_quadtree_cells, assign_to_cells


def main():
    train_sub = pd.read_csv("train_sub.csv", dtype={"image_id": str})
    val = pd.read_csv("val.csv", dtype={"image_id": str})
    with open("specialist_countries.txt") as f:
        specialist_countries = [l.strip() for l in f if l.strip()]

    # --- global fallback tree, built from ALL train_sub points ---
    global_boundaries, global_assign = build_quadtree_cells(
        train_sub[["image_id", "latitude", "longitude"]], depth=CFG.GLOBAL_DEPTH, do_split=CFG.GLOBAL_DO_SPLIT
    )
    n_global = len(global_boundaries)
    print(f"Global fallback tree: {n_global} cells from {len(train_sub)} points")

    registry_rows = []
    for local_id, row in global_boundaries.iterrows():
        registry_rows.append({
            "cell_id": local_id, "kind": "global", "country": None,
            "min_lat": row.min_lat, "min_lon": row.min_lon, "max_lat": row.max_lat, "max_lon": row.max_lon,
            "mean_lat": row.mean_lat, "mean_lon": row.mean_lon,
        })

    # image_id -> target cell id, start with everyone's global assignment
    target = global_assign.set_index("image_id")["local_cell_id"].to_dict()

    # --- per-specialist-country trees ---
    offset = n_global
    specialist_offsets = {}
    for country in specialist_countries:
        sub = train_sub[train_sub["country"] == country][["image_id", "latitude", "longitude"]]
        if len(sub) < CFG.MIN_IMAGES_FOR_SPECIALIST:
            continue
        b, a = build_quadtree_cells(sub, depth=CFG.SPECIALIST_DEPTH, do_split=CFG.SPECIALIST_DO_SPLIT)
        specialist_offsets[country] = offset
        print(f"  {country}: {len(b)} specialist cells from {len(sub)} points (unified ids {offset}-{offset+len(b)-1})")
        for local_id, row in b.iterrows():
            registry_rows.append({
                "cell_id": offset + local_id, "kind": "specialist", "country": country,
                "min_lat": row.min_lat, "min_lon": row.min_lon, "max_lat": row.max_lat, "max_lon": row.max_lon,
                "mean_lat": row.mean_lat, "mean_lon": row.mean_lon,
            })
        # override target with the finer specialist cell for this country's images
        for iid, local_id in zip(a["image_id"], a["local_cell_id"]):
            target[iid] = offset + local_id
        offset += len(b)

    registry = pd.DataFrame(registry_rows).set_index("cell_id").sort_index()
    registry.to_csv("cell_registry.csv")
    n_total = len(registry)
    print(f"\nTotal unified cells: {n_total} ({n_global} global + {n_total - n_global} specialist)")

    train_sub["cell_id"] = train_sub["image_id"].map(target)
    assert train_sub["cell_id"].notna().all()
    train_sub["cell_id"] = train_sub["cell_id"].astype(int)
    train_sub.to_csv("train_sub_cells.csv", index=False)

    # --- assign val images (tree wasn't built on them) ---
    val_global = assign_to_cells(val[["image_id", "latitude", "longitude"]], global_boundaries)
    val_target = val_global.set_index("image_id")["local_cell_id"].to_dict()
    for country, off in specialist_offsets.items():
        sub = val[val["country"] == country][["image_id", "latitude", "longitude"]]
        if len(sub) == 0:
            continue
        b = registry[(registry["kind"] == "specialist") & (registry["country"] == country)]
        b = b.rename_axis("local_cell_id_unified").reset_index()
        b["local_cell_id"] = b["local_cell_id_unified"] - off
        b = b.set_index("local_cell_id")[["min_lat", "min_lon", "max_lat", "max_lon", "mean_lat", "mean_lon"]]
        a = assign_to_cells(sub, b)
        for iid, local_id in zip(a["image_id"], a["local_cell_id"]):
            val_target[iid] = off + local_id

    val["cell_id"] = val["image_id"].map(val_target).astype(int)
    val.to_csv("val_cells.csv", index=False)

    with open("specialist_offsets.json", "w") as f:
        json.dump({"n_global": n_global, "n_total": n_total, "specialist_offsets": specialist_offsets}, f, indent=2)

    frac_specialist_train = (train_sub["cell_id"] >= n_global).mean()
    frac_specialist_val = (val["cell_id"] >= n_global).mean()
    print(f"\nFraction of images with a specialist-cell target: train={frac_specialist_train:.3f} val={frac_specialist_val:.3f}")
    print("Wrote cell_registry.csv, train_sub_cells.csv, val_cells.csv, specialist_offsets.json")


if __name__ == "__main__":
    main()
