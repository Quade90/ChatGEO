"""
Local approximation of the competition's scoring metric (Section 5.2 of the
problem statement), for comparing models on held-out validation data.

The PDF only describes the metric qualitatively -- exact constants used by
Kaggle's custom scorer aren't published. This is our best-effort, clearly-
labeled approximation for RELATIVE model comparison, not a claim that it
reproduces the leaderboard number exactly.

Per-image score = distance_score + calibration_score + country_bonus, where:

  distance_score = exp(-haversine_km / DIST_SCALE_KM)
      Smooth continuous decay, no hard cutoff, as described. DIST_SCALE_KM
      chosen in the same ballpark as GeoGuessr's own real scoring decay.

  calibration_score:
      if error_km <= radius_km (claimed radius covers the true point):
          + exp(-radius_km / DIST_SCALE_KM)      (tighter correct radius -> closer to 1)
      else (claimed radius misses):
          - exp(-radius_km / DIST_SCALE_KM)      (tighter wrong radius -> closer to -1, worse)
      This directly encodes "tight+correct rewarded more than wide+correct"
      and "confidently wrong (tight+wrong) is worse than honestly unsure
      (wide+wrong)".

  country_bonus:
      + COUNTRY_BONUS if pred country == true country AND radius_km <= TIGHT_RADIUS_KM
      0 otherwise.

Final score for a set of predictions = MEDIAN of per-image scores, matching
"Your score on a given test set is the median of your per-image scores."
"""
import json

import numpy as np
from shapely.geometry import shape, Point
from shapely.strtree import STRtree

EARTH_RADIUS_KM = 6371.0088
DIST_SCALE_KM = 2000.0       # distance-score / calibration decay constant (assumed)
TIGHT_RADIUS_KM = 500.0      # "reasonably tight" threshold for the country bonus (assumed)
COUNTRY_BONUS = 0.5          # bonus magnitude (assumed)
OVERSHOOT_CAP = 10.0         # max multiplier on the miss penalty for very wide overshoots (assumed)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.asarray, (lat1, lon1, lat2, lon2))
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class CountryLookup:
    def __init__(self, geojson_path):
        with open(geojson_path) as f:
            data = json.load(f)
        self.geoms = [shape(feat["geometry"]) for feat in data["features"]]
        self.codes = [feat["properties"]["ISO_A2"] for feat in data["features"]]
        self.tree = STRtree(self.geoms)

    def lookup_many(self, lats, lons):
        out = []
        for lat, lon in zip(lats, lons):
            pt = Point(lon, lat)
            idx = self.tree.query(pt, predicate="intersects")
            out.append(self.codes[idx[0]] if len(idx) > 0 else None)
        return np.array(out, dtype=object)


def score(pred_lat, pred_lon, pred_radius_km, true_lat, true_lon, country_lookup=None,
          pred_country=None, true_country=None):
    """Returns (total_scores, breakdown_dict) -- all arrays of shape (N,)."""
    pred_lat, pred_lon, pred_radius_km = map(np.asarray, (pred_lat, pred_lon, pred_radius_km))
    true_lat, true_lon = map(np.asarray, (true_lat, true_lon))

    err_km = haversine_km(pred_lat, pred_lon, true_lat, true_lon)

    dist_score = np.exp(-err_km / DIST_SCALE_KM)

    covered = err_km <= pred_radius_km
    tightness = np.exp(-pred_radius_km / DIST_SCALE_KM)
    # overshoot: how many claimed-radii beyond the radius the miss actually
    # was (1.0 = just barely missed). A tight radius that misses by a LOT
    # (wrong geocell entirely) is punished harder than one that misses by a
    # little -- our earlier flat "-tightness always" version scored both
    # identically, which let a model with occasional catastrophic wrong-cell
    # guesses look artificially fine.
    overshoot = np.clip(err_km / np.maximum(pred_radius_km, 1e-6), 1.0, OVERSHOOT_CAP)
    calib_score = np.where(covered, tightness, -tightness * overshoot)

    if pred_country is None or true_country is None:
        if country_lookup is None:
            raise ValueError("need either pred_country/true_country or a country_lookup")
        pred_country = country_lookup.lookup_many(pred_lat, pred_lon)
        true_country = country_lookup.lookup_many(true_lat, true_lon)

    country_match = (pred_country == true_country) & (pred_country != None)  # noqa: E711
    country_bonus = np.where(country_match & (pred_radius_km <= TIGHT_RADIUS_KM), COUNTRY_BONUS, 0.0)

    total = dist_score + calib_score + country_bonus

    breakdown = {
        "error_km": err_km,
        "dist_score": dist_score,
        "calib_score": calib_score,
        "country_bonus": country_bonus,
        "covered": covered,
        "country_match": country_match,
        "total": total,
    }
    return total, breakdown


def summarize(total, breakdown, label=""):
    print(f"=== {label} (n={len(total)}) ===")
    print(f"  median TOTAL score:     {np.median(total):.4f}")
    print(f"  mean   TOTAL score:     {np.mean(total):.4f}")
    print(f"  median dist_score:      {np.median(breakdown['dist_score']):.4f}")
    print(f"  median calib_score:     {np.median(breakdown['calib_score']):.4f}")
    print(f"  mean country_bonus:     {np.mean(breakdown['country_bonus']):.4f}")
    print(f"  coverage (err<=radius): {np.mean(breakdown['covered']):.3f}")
    print(f"  country match rate:     {np.mean(breakdown['country_match']):.3f}")
    print(f"  median error_km:        {np.median(breakdown['error_km']):.1f}")
