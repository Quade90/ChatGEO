"""
Recursive median-split quadtree, ported from hybrid_model/build_quadtree.py
(itself ported from OSV-5M's preprocessing script). Self-contained copy for
staged_model/, parameterized by depth/do_split so it can build both the
global fallback tree (over ALL combined points) and each specialist
country's own tree (over just that country's points, at a lower do_split
since the pool is smaller).
"""
import statistics

import numpy as np
import pandas as pd


class QuadTree:
    def __init__(self, data, id="", depth=8, do_split=80):
        self.id = id
        self.data = data
        coord = data[["latitude", "longitude"]].to_numpy()
        self.mins = coord.min(0)
        self.maxs = coord.max(0)
        self.children = []

        sorted_lat = sorted(coord, key=lambda p: p[0])
        median_lat = statistics.median(p[0] for p in sorted_lat)
        data_left = [p for p in sorted_lat if p[0] <= median_lat]
        data_right = [p for p in sorted_lat if p[0] > median_lat]
        median_lon_left = statistics.median(p[1] for p in data_left) if data_left else 0.0
        median_lon_right = statistics.median(p[1] for p in data_right) if data_right else 0.0

        if depth > 0 and len(self.data) >= do_split:
            data_q1 = data[(data["latitude"] <= median_lat) & (data["longitude"] <= median_lon_left)]
            data_q2 = data[(data["latitude"] <= median_lat) & (data["longitude"] > median_lon_left)]
            data_q3 = data[(data["latitude"] > median_lat) & (data["longitude"] <= median_lon_right)]
            data_q4 = data[(data["latitude"] > median_lat) & (data["longitude"] > median_lon_right)]

            quads = [data_q1, data_q2, data_q3, data_q4]
            if all(0 < len(q) < len(self.data) for q in quads):
                for i, dq in enumerate(quads):
                    self.children.append(QuadTree(dq, id + str(i), depth - 1, do_split))

    def unwrap(self):
        if not self.children:
            return {self.id: [self.mins, self.maxs, self.data.copy()]}
        d = {}
        for c in self.children:
            d.update(c.unwrap())
        return d


def build_quadtree_cells(df, depth, do_split):
    """df needs image_id, latitude, longitude. Returns (boundaries_df, assignments_df)
    where assignments_df has image_id -> local cell index (0-based, local to this tree)."""
    qt = QuadTree(df, depth=depth, do_split=do_split)
    cluster = qt.unwrap()
    boundaries, chunks = {}, []
    for i, (leaf_id, (mins, maxs, points)) in enumerate(cluster.items()):
        points = points.copy()
        points["local_cell_id"] = i
        chunks.append(points)
        boundaries[i] = (
            float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1]),
            float(points["latitude"].mean()), float(points["longitude"].mean()),
        )
    b = pd.DataFrame.from_dict(
        boundaries, orient="index",
        columns=["min_lat", "min_lon", "max_lat", "max_lon", "mean_lat", "mean_lon"],
    )
    b.index.name = "local_cell_id"
    assigned = pd.concat(chunks, ignore_index=True)
    return b, assigned[["image_id", "local_cell_id"]]


def assign_to_cells(points_df, boundaries_df):
    """Assign points (that the tree was NOT built on) to existing cells via
    bounding-box containment, nearest-centroid fallback for out-of-range points."""
    lat = points_df["latitude"].to_numpy()[:, None]
    lon = points_df["longitude"].to_numpy()[:, None]
    min_lat, max_lat = boundaries_df["min_lat"].to_numpy()[None, :], boundaries_df["max_lat"].to_numpy()[None, :]
    min_lon, max_lon = boundaries_df["min_lon"].to_numpy()[None, :], boundaries_df["max_lon"].to_numpy()[None, :]

    inside = (lat >= min_lat) & (lat <= max_lat) & (lon >= min_lon) & (lon <= max_lon)
    has_match = inside.any(axis=1)
    local_cell_id = np.where(has_match, inside.argmax(axis=1), -1)

    if (~has_match).any():
        mean_lat, mean_lon = boundaries_df["mean_lat"].to_numpy()[None, :], boundaries_df["mean_lon"].to_numpy()[None, :]
        d2 = (lat - mean_lat) ** 2 + (lon - mean_lon) ** 2
        nearest = d2.argmin(axis=1)
        local_cell_id = np.where(has_match, local_cell_id, nearest)

    out = points_df[["image_id"]].copy()
    out["local_cell_id"] = local_cell_id
    return out
