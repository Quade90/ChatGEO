"""
Point-in-polygon country lookup against country_boundaries.geojson, with a
nearest-neighbor fallback for coastal/edge points (self.py's design --
matches the ~94% direct-match rate they found, rest fall back to nearest
polygon within COUNTRY_NEAREST_FALLBACK_DEG, else UNKNOWN).

Self-contained copy for staged_model/ -- deliberately not importing from
../local_eval.py or ../hybrid_model/, per instruction to keep this folder
independent.
"""
import json

from shapely.geometry import shape, Point
from shapely.strtree import STRtree

from config import CFG


class CountryLookup:
    def __init__(self, geojson_path=CFG.COUNTRY_GEOJSON):
        with open(geojson_path) as f:
            geo = json.load(f)
        self.geoms = [shape(feat["geometry"]) for feat in geo["features"]]
        self.props = [feat["properties"] for feat in geo["features"]]
        self.tree = STRtree(self.geoms)

    def lookup_one(self, lat, lon):
        pt = Point(lon, lat)
        for i in self.tree.query(pt):
            if self.geoms[i].contains(pt):
                return self.props[i]["ISO_A2"]
        nearest_idx = self.tree.nearest(pt)
        if self.geoms[nearest_idx].distance(pt) <= CFG.COUNTRY_NEAREST_FALLBACK_DEG:
            return self.props[nearest_idx]["ISO_A2"]
        return CFG.UNKNOWN_COUNTRY_LABEL

    def lookup_many(self, lats, lons):
        return [self.lookup_one(la, lo) for la, lo in zip(lats, lons)]
