"""
Distance-weighted label smoothing for the CELL classifier, same idea as
country_distances.py but scaled down to a sparse top-K neighbor scheme
instead of a dense matrix -- with 33,521 cells, a full N x N distance
matrix (country_distances.py's approach) would be ~1.1 billion entries,
not tractable. Instead: for each cell, precompute only its K nearest
neighbor cells (by centroid great-circle distance) and spread smoothing
mass across just those, leaving every other cell at exactly 0 -- a sparse
target vector built fresh per training batch via scatter.

Unlike country smoothing, there's no "OTHER" cell to exclude -- every
cell is a real location bucket, so all cells participate.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088


def cell_centroids_to_sphere(mean_lat, mean_lon):
    """(N,) lat/lon in degrees -> (N,3) unit-sphere xyz -- same trick as
    geoclip_model/location_encoder.py: avoids antimeridian/pole distortion,
    and euclidean nearest-neighbor on the sphere is a monotonic proxy for
    great-circle nearest-neighbor, so a plain KD-tree works."""
    lat = np.radians(mean_lat)
    lon = np.radians(mean_lon)
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def chord_to_great_circle_km(chord_dist):
    """Convert unit-sphere euclidean (chord) distance -> great-circle km."""
    chord_dist = np.clip(chord_dist, 0, 2.0)
    angular = 2 * np.arcsin(chord_dist / 2)
    return EARTH_RADIUS_KM * angular


def build_cell_neighbor_table(registry_csv_path, k=20):
    """Returns (neighbor_idx, neighbor_km): both (num_cells, k) arrays.
    neighbor_idx[i] = indices of cell i's k nearest OTHER cells (by
    centroid great-circle distance), neighbor_km[i] = their distances."""
    registry = pd.read_csv(registry_csv_path, index_col="cell_id").sort_index()
    assert list(registry.index) == list(range(len(registry))), "cell_id must be 0..N-1 contiguous"

    xyz = cell_centroids_to_sphere(registry["mean_lat"].to_numpy(), registry["mean_lon"].to_numpy())
    tree = cKDTree(xyz)
    # k+1 because the nearest neighbor of any point is itself (distance 0)
    dist, idx = tree.query(xyz, k=k + 1)
    neighbor_idx = idx[:, 1:]        # drop self
    neighbor_chord = dist[:, 1:]
    neighbor_km = chord_to_great_circle_km(neighbor_chord)
    return neighbor_idx.astype(np.int64), neighbor_km.astype(np.float32)


def build_soft_cell_targets(true_cell_idx, neighbor_idx, neighbor_km, num_cells,
                             smoothing=0.1, temperature_km=200.0):
    """true_cell_idx: (B,) true cell index per example (numpy or torch->numpy).
    Returns (B, num_cells) dense soft target array -- (1-smoothing) on the
    true cell, `smoothing` spread across that cell's K nearest neighbors
    weighted by softmax(-distance_km / temperature_km), 0 everywhere else."""
    B = len(true_cell_idx)
    k = neighbor_idx.shape[1]
    nbr_idx = neighbor_idx[true_cell_idx]       # (B, k)
    nbr_km = neighbor_km[true_cell_idx]          # (B, k)

    w = np.exp(-nbr_km / temperature_km)
    w /= w.sum(axis=1, keepdims=True)

    target = np.zeros((B, num_cells), dtype=np.float32)
    rows = np.repeat(np.arange(B), k)
    cols = nbr_idx.reshape(-1)
    target[rows, cols] += (smoothing * w).reshape(-1)
    target[np.arange(B), true_cell_idx] = 1.0 - smoothing
    return target
