"""
Inference + radius calibration for StagedModel. Radius calibration follows
the same empirical, coverage-sweep-calibrated approach validated on the
real leaderboard in hybrid_model/ (NOT a trained radius head -- see earlier
discussion on why we're skipping that): radius_km = k * cell_diagonal_km
of whichever cell (global or specialist) the model actually predicted,
with k found by sweeping coverage targets on validation and picking
whichever maximizes a local score, capped at Earth's antipodal max.

FIX (see conversation): a single global k badly mismatches our two very
different cell-size regimes -- global fallback cells can be thousands of km
across, specialist cells are often tens of km. One k tuned for small
specialist cells blows huge global cells way past the physical cap (we saw
14.2% of test predictions hit it); one k tuned for global cells barely
widens tiny specialist cells at all. So we now calibrate k SEPARATELY for
predictions landing in a global cell vs. a specialist cell.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from model import StagedModel

EARTH_RADIUS_KM = 6371.0088
MAX_RADIUS_KM = np.pi * EARTH_RADIUS_KM


def haversine_km_np(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_features(npz_path, image_ids):
    data = np.load(npz_path)
    embeds = data["embeddings"]
    ids = pd.Index(data["image_ids"])
    df = pd.DataFrame(embeds, index=ids)
    return df.loc[image_ids].to_numpy()


def batched_predict(model, X, device, batch_size=512):
    """Forward pass in chunks -- with num_cells in the thousands, the
    per-cell offset head output (batch x num_cells x 2) is too large to run
    the whole set through in one shot (this OOM'd both on GPU during
    training and on CPU here before batching)."""
    gps_out, cell_out = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
        with torch.no_grad():
            p = model(xb, gt_cell=None)
        gps_out.append(p["gps"].cpu().numpy())
        cell_out.append(p["pred_cell"].cpu().numpy())
    return np.concatenate(gps_out), np.concatenate(cell_out)


def calibrate_k(err_km, cell_diag, label="", quantiles=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)):
    """Sweep coverage targets, pick the k maximizing a local distance-decay
    proxy score (same principle as hybrid_model/calibrate_radius.py),
    scoped to whatever subset of predictions is passed in."""
    ratios = err_km / cell_diag
    best = None
    for q in quantiles:
        kk = np.quantile(ratios, q)
        radius = np.minimum(kk * cell_diag, MAX_RADIUS_KM)
        covered = err_km <= radius
        tightness = np.exp(-radius / 2000.0)
        calib = np.where(covered, tightness, -tightness)
        dist = np.exp(-err_km / 2000.0)
        med = np.median(dist + calib)
        if best is None or med > best[1]:
            best = (q, med, kk)
    print(f"{label}: auto-picked k={best[2]:.3f} at q={best[0]:.2f} (n={len(err_km)}, local proxy median={best[1]:.4f})")
    return best[2]


def build_model(ckpt, registry):
    cell_center = torch.tensor(registry[["mean_lat", "mean_lon"]].to_numpy(), dtype=torch.float32)
    cell_size_up = torch.tensor(
        registry[["max_lat", "max_lon"]].to_numpy() - registry[["mean_lat", "mean_lon"]].to_numpy(), dtype=torch.float32)
    cell_size_down = torch.tensor(
        registry[["mean_lat", "mean_lon"]].to_numpy() - registry[["min_lat", "min_lon"]].to_numpy(), dtype=torch.float32)
    model = StagedModel(
        embed_dim=ckpt["embed_dim"], num_countries=ckpt["num_countries"], num_cells=ckpt["num_cells"],
        cell_center=cell_center, cell_size_up=cell_size_up, cell_size_down=cell_size_down, hidden=ckpt["hidden"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="staged_model.pt")
    ap.add_argument("--registry", default="cell_registry.csv")
    ap.add_argument("--combined_features", default="combined_features.npz")
    ap.add_argument("--val_csv", default="val_cells.csv")
    ap.add_argument("--test_features", default="test_features.npz")
    ap.add_argument("--sample_submission", default="/home/ajay/AI_GUILD/guild_hack/kaggle_data/sample_submission.csv")
    ap.add_argument("--out", default="submission_staged.csv")
    ap.add_argument("--calibration_out", default="calibration.json")
    ap.add_argument("--k_global", type=float, default=None)
    ap.add_argument("--k_specialist", type=float, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    registry = pd.read_csv(args.registry).set_index("cell_id").sort_index()
    model = build_model(ckpt, registry).to(device)
    n_global = int(registry.index[registry["kind"] == "global"].max()) + 1

    cell_diag_km = haversine_km_np(
        registry["min_lat"].to_numpy(), registry["min_lon"].to_numpy(),
        registry["max_lat"].to_numpy(), registry["max_lon"].to_numpy(),
    )

    val = pd.read_csv(args.val_csv, dtype={"image_id": str})
    X_val = load_features(args.combined_features, val["image_id"].to_numpy())
    pred_gps, pred_cls = batched_predict(model, X_val, device)

    val_err_km = haversine_km_np(pred_gps[:, 0], pred_gps[:, 1], val["latitude"].to_numpy(), val["longitude"].to_numpy())
    val_cell_diag = np.maximum(cell_diag_km[pred_cls], 1.0)
    is_global = pred_cls < n_global

    # global cells are inherently huge (up to ~9000km diagonal); the full
    # quantile range pushes k_global so high that most global-cell radii
    # blow past the physical cap regardless. Restrict to lower quantiles
    # so it stays a genuinely useful (if still wide) radius, not maxed out.
    k_global = args.k_global if args.k_global is not None else calibrate_k(
        val_err_km[is_global], val_cell_diag[is_global], label="global cells",
        quantiles=(0.5, 0.55, 0.6, 0.65))
    k_specialist = args.k_specialist if args.k_specialist is not None else calibrate_k(
        val_err_km[~is_global], val_cell_diag[~is_global], label="specialist cells")

    k_per_pred = np.where(is_global, k_global, k_specialist)
    val_radius = np.minimum(k_per_pred * val_cell_diag, MAX_RADIUS_KM)
    coverage = float(np.mean(val_err_km <= val_radius))
    coverage_global = float(np.mean(val_err_km[is_global] <= val_radius[is_global]))
    coverage_specialist = float(np.mean(val_err_km[~is_global] <= val_radius[~is_global]))
    calibration = {
        "k_global": float(k_global), "k_specialist": float(k_specialist),
        "val_coverage_at_radius": coverage,
        "val_coverage_global_cells": coverage_global, "val_coverage_specialist_cells": coverage_specialist,
        "val_median_error_km": float(np.median(val_err_km)), "val_mean_error_km": float(np.mean(val_err_km)),
        "frac_val_global": float(is_global.mean()),
    }
    print(json.dumps(calibration, indent=2))
    with open(args.calibration_out, "w") as f:
        json.dump(calibration, f, indent=2)

    # --- test predictions ---
    test_data = np.load(args.test_features)
    test_embeds = test_data["embeddings"]
    test_ids = test_data["image_ids"]
    pred_gps, pred_cls = batched_predict(model, test_embeds, device)
    test_is_global = pred_cls < n_global
    test_k = np.where(test_is_global, k_global, k_specialist)
    pred_radius_km = np.minimum(test_k * np.maximum(cell_diag_km[pred_cls], 1.0), MAX_RADIUS_KM)

    preds = pd.DataFrame({
        "image_id": test_ids, "pred_lat": pred_gps[:, 0], "pred_lon": pred_gps[:, 1], "pred_radius_km": pred_radius_km,
    })
    sample = pd.read_csv(args.sample_submission)
    sub = sample[["image_id"]].merge(preds, on="image_id", how="left")
    assert sub["pred_lat"].notna().all()
    sub.to_csv(args.out, index=False)
    print(f"Wrote {len(sub)} rows to {args.out}")
    print(f"radius range: {sub.pred_radius_km.min():.1f} - {sub.pred_radius_km.max():.1f} km")
    n_specialist = (pred_cls >= registry.index[registry['kind']=='global'].max()+1).sum() if (registry['kind']=='specialist').any() else 0
    print(f"test predictions landing in a specialist cell: {n_specialist}/{len(pred_cls)}")


if __name__ == "__main__":
    main()
