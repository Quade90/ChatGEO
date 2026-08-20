"""
Joint training loop for StagedModel: CountryClassifier (Stage A) +
FineLocalizer conditioned on country probs (Stage B), trained together
every step (country_probs used in Stage B come from Stage A's own live
predictions, consistent between train and inference -- not the ground
truth country, so the model learns to work with its own imperfect country
beliefs, not an oracle).

Country vocabulary = the specialist countries + one "OTHER" catch-all for
everything else (rare countries our data doesn't support a specialist tier
for) -- keeps the conditioning vector aligned with the actual cell
structure (each specialist country's probability directly signals its own
cell block; OTHER signals "lean on global fallback cells").

Loss = CountryCE (label smoothed) + CellCE + L2Hybrid offset regression,
matching hybrid_model's validated recipe, just with a country term added.
No trained radius head -- see predict.py for the empirical-percentile
calibration used instead (per earlier discussion).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import CFG
from country_distances import build_soft_label_matrix
from cell_distances import build_cell_neighbor_table
from model import StagedModel

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = torch.deg2rad(lat1), torch.deg2rad(lat2)
    dphi = torch.deg2rad(lat2 - lat1)
    dlambda = torch.deg2rad(lon2 - lon1)
    a = torch.sin(dphi / 2) ** 2 + torch.cos(p1) * torch.cos(p2) * torch.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * torch.arcsin(torch.sqrt(a.clamp(0, 1)))


def l2_hybrid_loss(pred, true_gps_deg):
    norm = torch.tensor([90.0, 180.0], device=true_gps_deg.device)
    true_gps_norm = true_gps_deg / norm
    true_offset = true_gps_norm - pred["center"]
    target_reg = true_offset * pred["size"]
    return ((pred["reg"] - target_reg) ** 2).mean(dim=-1)


def load_features(npz_path, image_ids):
    data = np.load(npz_path)
    embeds = data["embeddings"]
    ids = pd.Index(data["image_ids"])
    df = pd.DataFrame(embeds, index=ids)
    return torch.tensor(df.loc[image_ids].to_numpy(), dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature_km", type=float, default=CFG.COUNTRY_DIST_TEMPERATURE_KM,
                     help="distance-weighted country CE smoothing scale, see country_distances.py")
    ap.add_argument("--cell_temperature_km", type=float, default=200.0,
                     help="distance-weighted cell CE smoothing scale, see cell_distances.py")
    ap.add_argument("--cell_k", type=int, default=20,
                     help="how many nearest-neighbor cells to spread cell CE smoothing mass across")
    ap.add_argument("--out", default="staged_model.pt")
    ap.add_argument("--metrics_out", default="metrics.json")
    ap.add_argument("--patience", type=int, default=CFG.PATIENCE)
    args = ap.parse_args()

    torch.manual_seed(CFG.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    registry = pd.read_csv("cell_registry.csv").set_index("cell_id").sort_index()
    num_cells = len(registry)
    cell_center = torch.tensor(registry[["mean_lat", "mean_lon"]].to_numpy(), dtype=torch.float32)
    cell_size_up = torch.tensor(
        registry[["max_lat", "max_lon"]].to_numpy() - registry[["mean_lat", "mean_lon"]].to_numpy(), dtype=torch.float32)
    cell_size_down = torch.tensor(
        registry[["mean_lat", "mean_lon"]].to_numpy() - registry[["min_lat", "min_lon"]].to_numpy(), dtype=torch.float32)

    with open("specialist_countries.txt") as f:
        specialist_countries = [l.strip() for l in f if l.strip()]
    with open("specialist_offsets.json") as f:
        offsets_info = json.load(f)
    specialist_countries = [c for c in specialist_countries if c in offsets_info["specialist_offsets"]]
    country_vocab = specialist_countries + ["OTHER"]
    country_to_idx = {c: i for i, c in enumerate(country_vocab)}
    num_countries = len(country_vocab)
    print(f"Country vocab ({num_countries}): {country_vocab}")

    train_sub = pd.read_csv("train_sub_cells.csv", dtype={"image_id": str})
    val = pd.read_csv("val_cells.csv", dtype={"image_id": str})
    for df in (train_sub, val):
        df["country_idx"] = df["country"].map(lambda c: country_to_idx.get(c, country_to_idx["OTHER"]))

    # drive_side is NaN for images whose country has no known drive-side convention
    # (or country itself unresolved) -- fill with -1 as a sentinel, masked out of the loss
    train_sub["drive_side_label"] = train_sub["drive_side"].fillna(-1)
    val["drive_side_label"] = val["drive_side"].fillna(-1)

    X_train = load_features("combined_features.npz", train_sub["image_id"].to_numpy())
    y_train_gps = torch.tensor(train_sub[["latitude", "longitude"]].to_numpy(), dtype=torch.float32)
    y_train_cell = torch.tensor(train_sub["cell_id"].to_numpy(), dtype=torch.long)
    y_train_country = torch.tensor(train_sub["country_idx"].to_numpy(), dtype=torch.long)
    y_train_drive_side = torch.tensor(train_sub["drive_side_label"].to_numpy(), dtype=torch.float32)

    X_val = load_features("combined_features.npz", val["image_id"].to_numpy())
    y_val_gps = torch.tensor(val[["latitude", "longitude"]].to_numpy(), dtype=torch.float32)
    y_val_cell = torch.tensor(val["cell_id"].to_numpy(), dtype=torch.long)
    y_val_country = torch.tensor(val["country_idx"].to_numpy(), dtype=torch.long)
    y_val_drive_side = torch.tensor(val["drive_side_label"].to_numpy(), dtype=torch.float32)

    print(f"Train images with a known drive_side: {(train_sub['drive_side_label'] >= 0).sum()}/{len(train_sub)}")

    print(f"Train: {len(X_train)} images, {num_cells} cells, feature dim {X_train.shape[1]}")
    print(f"Val:   {len(X_val)} images")

    train_ds = TensorDataset(X_train, y_train_gps, y_train_cell, y_train_country, y_train_drive_side)
    train_dl = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True,
                           generator=torch.Generator().manual_seed(CFG.SEED))

    model = StagedModel(
        embed_dim=X_train.shape[1], num_countries=num_countries, num_cells=num_cells,
        cell_center=cell_center, cell_size_up=cell_size_up, cell_size_down=cell_size_down,
        hidden=CFG.HIDDEN_DIM,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)

    # Distance-weighted label smoothing: instead of nn.CrossEntropyLoss's
    # uniform smoothing (0.1 mass spread flat across all classes), spread
    # it across the other REAL countries weighted by geographic closeness
    # -- see country_distances.py for why (and why OTHER is excluded).
    print(f"Country dist-weighting temperature: {args.temperature_km}km")
    soft_label_matrix = torch.tensor(
        build_soft_label_matrix(country_vocab, CFG.COUNTRY_GEOJSON, smoothing=CFG.LABEL_SMOOTHING,
                                 temperature_km=args.temperature_km),
        dtype=torch.float32, device=device,
    )

    def country_ce(logits, target_idx):
        targets = soft_label_matrix[target_idx]
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(targets * log_probs).sum(dim=-1).mean()

    # Distance-weighted cell CE, same idea as country_ce above but sparse:
    # a full (num_cells x num_cells) matrix would be ~1.1B entries at this
    # scale, so instead each cell only redistributes smoothing mass to its
    # cell_k nearest neighbor cells (by centroid great-circle distance),
    # built fresh as a sparse-scattered dense target per batch -- see
    # cell_distances.py. Plain CrossEntropyLoss (the old behavior) treats
    # "guessed the cell next door" identically to "guessed a cell on the
    # other side of the planet"; this fixes that the same way country_ce
    # already does for countries.
    print(f"Cell dist-weighting: k={args.cell_k} neighbors, temperature={args.cell_temperature_km}km")
    cell_neighbor_idx_np, cell_neighbor_km_np = build_cell_neighbor_table("cell_registry.csv", k=args.cell_k)
    cell_neighbor_idx = torch.tensor(cell_neighbor_idx_np, dtype=torch.long, device=device)
    cell_neighbor_km = torch.tensor(cell_neighbor_km_np, dtype=torch.float32, device=device)

    def cell_ce(logits, target_idx):
        B = target_idx.shape[0]
        nbr_idx = cell_neighbor_idx[target_idx]                                    # (B, k)
        nbr_km = cell_neighbor_km[target_idx]                                        # (B, k)
        w = torch.softmax(-nbr_km / args.cell_temperature_km, dim=1)                # (B, k)
        targets = torch.zeros(B, num_cells, device=device)
        targets.scatter_add_(1, nbr_idx, CFG.LABEL_SMOOTHING * w)
        targets.scatter_(1, target_idx.unsqueeze(1), 1.0 - CFG.LABEL_SMOOTHING)
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(targets * log_probs).sum(dim=-1).mean()
    drive_side_bce = nn.BCEWithLogitsLoss(reduction="none")

    def drive_side_loss(logit, label):
        """label == -1 marks unknown drive_side (unresolved country, or a
        country not in the lookup) -- masked out of the loss entirely."""
        mask = label >= 0
        if mask.sum() == 0:
            return torch.zeros((), device=logit.device)
        return drive_side_bce(logit[mask], label[mask]).mean()

    # kept on CPU and moved to device in chunks during eval -- with num_cells in
    # the thousands, the per-cell offset head output (batch x num_cells x 2) is
    # too large to run the whole validation set through in one forward pass.
    def run_eval(X, y_gps, y_cell, y_country, y_drive_side, batch_size=512):
        pred_cells, country_preds, drive_preds, errs = [], [], [], []
        for i in range(0, len(X), batch_size):
            xb = X[i:i + batch_size].to(device)
            gb = y_gps[i:i + batch_size].to(device)
            with torch.no_grad():
                p = model(xb, gt_cell=None)
            pred_cells.append(p["pred_cell"].cpu())
            country_preds.append(p["country_logits"].argmax(-1).cpu())
            drive_preds.append((torch.sigmoid(p["drive_side_logit"]) > 0.5).float().cpu())
            errs.append(haversine_km(p["gps"][:, 0], p["gps"][:, 1], gb[:, 0], gb[:, 1]).cpu())
        pred_cells = torch.cat(pred_cells)
        country_preds = torch.cat(country_preds)
        drive_preds = torch.cat(drive_preds)
        errs_km = torch.cat(errs).numpy()
        cell_acc = (pred_cells == y_cell).float().mean().item()
        country_acc = (country_preds == y_country).float().mean().item()
        drive_mask = y_drive_side >= 0
        drive_acc = (drive_preds[drive_mask] == y_drive_side[drive_mask]).float().mean().item() if drive_mask.sum() > 0 else float("nan")
        return cell_acc, country_acc, drive_acc, errs_km

    best_val_median_km = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = []

    for epoch in range(CFG.MAX_EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, gps_b, cell_b, country_b, drive_b in train_dl:
            xb, gps_b, cell_b, country_b, drive_b = (
                xb.to(device), gps_b.to(device), cell_b.to(device), country_b.to(device), drive_b.to(device)
            )
            optimizer.zero_grad()
            pred = model(xb, gt_cell=cell_b)
            loss = (
                CFG.W_COUNTRY_CE * country_ce(pred["country_logits"], country_b)
                + CFG.W_CELL_CE * cell_ce(pred["cell_logits"], cell_b)
                + CFG.W_DRIVE_SIDE * drive_side_loss(pred["drive_side_logit"], drive_b)
                + l2_hybrid_loss(pred, gps_b).mean()
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(train_ds)

        model.eval()
        val_cell_acc, val_country_acc, val_drive_acc, errs_km = run_eval(
            X_val, y_val_gps, y_val_cell, y_val_country, y_val_drive_side)
        val_median_km = float(np.median(errs_km))
        val_mean_km = float(np.mean(errs_km))

        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_cell_acc": val_cell_acc,
            "val_country_acc": val_country_acc, "val_drive_acc": val_drive_acc,
            "val_median_km": val_median_km, "val_mean_km": val_mean_km,
        })
        print(f"epoch {epoch:3d} | train_loss {train_loss:.4f} | val_cell_acc {val_cell_acc:.3f} | "
              f"val_country_acc {val_country_acc:.3f} | val_drive_acc {val_drive_acc:.3f} | "
              f"val_median_km {val_median_km:.1f} | val_mean_km {val_mean_km:.1f}")

        if val_median_km < best_val_median_km:
            best_val_median_km = val_median_km
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()
    val_cell_acc, val_country_acc, val_drive_acc, errs_km = run_eval(
        X_val, y_val_gps, y_val_cell, y_val_country, y_val_drive_side)

    metrics = {
        "num_cells": num_cells, "num_countries": num_countries,
        "n_train": len(X_train), "n_val": len(X_val),
        "best_epoch": int(np.argmin([h["val_median_km"] for h in history])),
        "val_cell_accuracy": val_cell_acc, "val_country_accuracy": val_country_acc,
        "val_drive_side_accuracy": val_drive_acc,
        "val_median_error_km": float(np.median(errs_km)), "val_mean_error_km": float(np.mean(errs_km)),
        "val_p25_error_km": float(np.percentile(errs_km, 25)), "val_p75_error_km": float(np.percentile(errs_km, 75)),
    }
    print(json.dumps(metrics, indent=2))

    torch.save({
        "state_dict": best_state, "embed_dim": X_train.shape[1], "num_countries": num_countries,
        "num_cells": num_cells, "hidden": CFG.HIDDEN_DIM, "country_vocab": country_vocab,
    }, args.out)
    with open(args.metrics_out, "w") as f:
        json.dump({"metrics": metrics, "history": history}, f, indent=2)
    print(f"Saved {args.out} and {args.metrics_out}")


if __name__ == "__main__":
    main()
