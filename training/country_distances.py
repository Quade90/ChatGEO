"""
Country-to-country geographic distance -> soft label matrix for
distance-weighted label smoothing in the country classifier (train.py).
Self-contained copy for staged_model/, per the folder's existing
"don't import across model folders" convention (see country_lookup.py).

Replaces nn.CrossEntropyLoss's uniform label smoothing (the 0.1 mass
spread flat across all 57 classes) with smoothing that favors nearby
countries: Germany -> France should cost less than Germany -> Australia,
even though both are "wrong." OTHER (the catch-all class, not a real
place) is excluded from the exchange entirely -- a true label of OTHER
keeps old-style uniform smoothing, and no real country borrows/lends mass
to/from OTHER.
"""
import json

import numpy as np
from shapely.geometry import shape

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))



# country_boundaries.geojson is Natural Earth data (see conversation): it sets
# ISO_A2 = "-99" for ~20 real countries it treats as disputed-status
# (Belgium, UK, Netherlands, Portugal, Norway, Serbia, Bosnia, Georgia, Iraq,
# Palestine, Papua New Guinea, Somalia, Tanzania, Antigua & Barbuda, ...),
# with the usable code sitting in ISO_A2_EH instead. China, North Korea, and
# South Korea have "-99" in BOTH fields -- no ISO code recoverable at all, so
# those need a name-based override. This same gap exists in
# country_lookup.py's point-in-polygon lookup (used to label the OWN dataset
# in data_prep.py) -- NOT fixed here, that's a separate, bigger change
# (relabeling own-dataset countries cascades into build_geocells.py + a
# retrain). This fallback is scoped to just the centroid lookup below.
NAME_OVERRIDE_TO_ISO = {
    "China": "CN",
}


def load_country_centroids(geojson_path):
    """ISO_A2 -> (lat, lon), using shapely's representative_point() rather
    than .centroid -- safer for countries with disjoint/overseas geometry
    (US, FR, AU, NZ, CL, ID are all in the specialist vocab and have
    scattered territory; a raw centroid can land in open ocean).

    19 codes in this file (including US, AU, FR, BE, GB, PT, RS, KZ, BR --
    several in our specialist vocab) match MULTIPLE features: either the
    same country split across repeated polygon-fragment entries, or a
    mainland + a tiny remote territory sharing the same code (e.g. France
    + Clipperton Island, Australia + Coral Sea Islands). Picking whichever
    feature is processed last silently produces nonsense -- verified
    "FR" resolving to Clipperton Island (10.3N, 109.2W, a Pacific atoll)
    instead of mainland France before this fix. Always take the
    LARGEST-area matching feature per code instead."""
    with open(geojson_path) as f:
        geo = json.load(f)

    def is_valid_code(code):
        return isinstance(code, str) and len(code) == 2 and code.isalpha()

    best_area = {}
    centroids = {}
    for feat in geo["features"]:
        props = feat["properties"]
        iso = props["ISO_A2"]
        # not just "-99": Taiwan's ISO_A2 is "CN-TW" (a 5-char non-standard
        # code, not a plain ISO 3166-1 alpha-2) -- any non-2-letter value
        # gets the same ISO_A2_EH / name-override fallback treatment.
        if not is_valid_code(iso):
            iso = props.get("ISO_A2_EH")
        if not is_valid_code(iso):
            iso = NAME_OVERRIDE_TO_ISO.get(props.get("country_name"))
        if not is_valid_code(iso):
            continue  # genuinely no usable code (disputed/uninhabited entries) -- skip
        geom = shape(feat["geometry"])
        area = geom.area
        if iso in best_area and area <= best_area[iso]:
            continue
        best_area[iso] = area
        pt = geom.representative_point()
        centroids[iso] = (pt.y, pt.x)  # shapely is (x=lon, y=lat)
    return centroids


def build_soft_label_matrix(country_vocab, geojson_path, smoothing=0.1,
                             temperature_km=1800.0, other_label="OTHER"):
    """Returns a (num_countries, num_countries) numpy array: row i is the
    soft target distribution for true class i -- (1-smoothing) on the
    diagonal, `smoothing` spread across the other REAL countries weighted
    by softmax(-distance_km / temperature_km). OTHER's row (and OTHER as a
    redistribution target) falls back to plain uniform smoothing."""
    centroids = load_country_centroids(geojson_path)
    n = len(country_vocab)
    real_idx = [i for i, c in enumerate(country_vocab) if c != other_label]
    other_idx = country_vocab.index(other_label) if other_label in country_vocab else None

    missing = [country_vocab[i] for i in real_idx if country_vocab[i] not in centroids]
    if missing:
        raise ValueError(f"No centroid for country codes: {missing} -- "
                          f"check country_boundaries.geojson ISO_A2 coverage")

    lat = np.array([centroids[country_vocab[i]][0] for i in real_idx])
    lon = np.array([centroids[country_vocab[i]][1] for i in real_idx])
    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])  # (R, R)

    matrix = np.zeros((n, n), dtype=np.float64)
    for row_pos, i in enumerate(real_idx):
        d = dist[row_pos].copy()
        d[row_pos] = np.inf  # exclude self from the "other countries" softmax
        weights = np.exp(-d / temperature_km)
        weights /= weights.sum()
        matrix[i, real_idx] = smoothing * weights
        matrix[i, i] = 1.0 - smoothing
        # matrix[i, other_idx] stays 0 -- OTHER gets none of the redistributed mass

    if other_idx is not None:
        matrix[other_idx, :] = smoothing / (n - 1)
        matrix[other_idx, other_idx] = 1.0 - smoothing

    row_sums = matrix.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), f"soft label rows don't sum to 1: {row_sums}"
    return matrix
