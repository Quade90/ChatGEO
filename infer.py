"""
Self-contained inference for the staged geolocation model. Given one or
more photos, prints a predicted (lat, lon) plus an uncertainty radius.

No network access required: the CLIP ViT-L/14 backbone weights ship
alongside this script in clip_vit_l14/, loaded with local_files_only=True.

Usage:
    python infer.py photo1.jpg photo2.jpg
    python infer.py photo1.jpg --out predictions.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModel

from model import StagedModel

HERE = Path(__file__).resolve().parent
EARTH_RADIUS_KM = 6371.0088
MAX_RADIUS_KM = np.pi * EARTH_RADIUS_KM


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


BACKBONE_REPO = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"


def extract_features(image_paths, device):
    # Downloads from HuggingFace Hub on first run (~1.7GB, one-time), then
    # cached locally by `transformers` -- no vendored copy in this repo.
    processor = CLIPImageProcessor.from_pretrained(BACKBONE_REPO)
    model = CLIPVisionModel.from_pretrained(BACKBONE_REPO).to(device).eval()

    embeds = []
    with torch.no_grad():
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            pixel_values = processor(images=img, return_tensors="pt")["pixel_values"].to(device)
            out = model(pixel_values=pixel_values)
            cls = out.last_hidden_state[:, 0, :]
            embeds.append(cls.float().cpu().numpy()[0])
    return np.stack(embeds)


def build_model(ckpt, registry, device):
    cell_center = torch.tensor(registry[["mean_lat", "mean_lon"]].to_numpy(), dtype=torch.float32)
    cell_size_up = torch.tensor(
        registry[["max_lat", "max_lon"]].to_numpy() - registry[["mean_lat", "mean_lon"]].to_numpy(),
        dtype=torch.float32)
    cell_size_down = torch.tensor(
        registry[["mean_lat", "mean_lon"]].to_numpy() - registry[["min_lat", "min_lon"]].to_numpy(),
        dtype=torch.float32)
    model = StagedModel(
        embed_dim=ckpt["embed_dim"], num_countries=ckpt["num_countries"], num_cells=ckpt["num_cells"],
        cell_center=cell_center, cell_size_up=cell_size_up, cell_size_down=cell_size_down, hidden=ckpt["hidden"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model.to(device)


def main():
    ap = argparse.ArgumentParser(description="Predict GPS location + uncertainty radius for photo(s).")
    ap.add_argument("images", nargs="+", help="Path(s) to image file(s)")
    ap.add_argument("--out", default=None, help="Optional CSV output path")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(HERE / "staged_model.pt", map_location="cpu", weights_only=False)
    registry = pd.read_csv(HERE / "cell_registry.csv").set_index("cell_id").sort_index()
    n_global = int(registry.index[registry["kind"] == "global"].max()) + 1
    cell_diag_km = haversine_km(
        registry["min_lat"].to_numpy(), registry["min_lon"].to_numpy(),
        registry["max_lat"].to_numpy(), registry["max_lon"].to_numpy(),
    )
    calib = json.load(open(HERE / "calibration.json"))
    k_global, k_specialist = calib["k_global"], calib["k_specialist"]

    model = build_model(ckpt, registry, device)

    print(f"Extracting CLIP features for {len(args.images)} image(s) on {device}...")
    X = extract_features(args.images, device)
    Xb = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(Xb, gt_cell=None)
    gps = pred["gps"].cpu().numpy()
    cell = pred["pred_cell"].cpu().numpy()

    is_global = cell < n_global
    k = np.where(is_global, k_global, k_specialist)
    radius_km = np.minimum(k * np.maximum(cell_diag_km[cell], 1.0), MAX_RADIUS_KM)

    rows = []
    for path, (lat, lon), r in zip(args.images, gps, radius_km):
        print(f"{path}: lat={lat:.4f}, lon={lon:.4f}, radius_km={r:.1f}")
        rows.append({"image": str(path), "pred_lat": float(lat), "pred_lon": float(lon), "pred_radius_km": float(r)})

    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
