"""
Point-in-polygon country lookup against country_boundaries.geojson, with a
nearest-neighbor fallback for coastal/edge points (self.py's design --
matches the ~94% direct-match rate they found, rest fall back to nearest
polygon within COUNTRY_NEAREST_FALLBACK_DEG, else UNKNOWN).

Self-contained copy for staged_model/ -- deliberately not importing from
../local_eval.py or ../hybrid_model/, per instruction to keep this folder
independent.

country_boundaries.geojson is Natural Earth data (see conversation): it sets
ISO_A2 = "-99" for ~20 real countries it treats as disputed-status (Belgium,
UK, Netherlands, Portugal, Norway, Serbia, Bosnia, Georgia, Iraq, Palestine,
Papua New Guinea, Somalia, Tanzania, Antigua & Barbuda, ...), with the
usable code sitting in ISO_A2_EH instead -- returning ISO_A2 unconditionally
silently mislabeled these as "-99" for any point actually inside their
borders (measured: 468/19,002 of the own dataset, 2.5%). China, North
Korea, and South Korea have "-99" in BOTH fields; a name-based override
covers China (the only one of the three with any real coverage in this
kind of data). A handful of genuinely code-less places (Somaliland, the
Cyprus buffer zone, disputed reefs, ...) still fall through to the
existing nearest-polygon-within-COUNTRY_NEAREST_FALLBACK_DEG /
UNKNOWN_COUNTRY_LABEL path below, same as any other unresolvable point --
same fallback logic as country_distances.py's centroid lookup.
"""
import json

from shapely.geometry import shape, Point
from shapely.strtree import STRtree

from config import CFG

NAME_OVERRIDE_TO_ISO = {
    "China": "CN",
}


def _is_valid_code(code):
    return isinstance(code, str) and len(code) == 2 and code.isalpha()


def _resolve_code(props):
    """ISO_A2, falling back to ISO_A2_EH, falling back to a name-based
    override -- returns None if no usable code is available at all (not
    "-99"/"CN-TW"/etc.), so the caller can treat that the same as
    "no polygon contained this point" rather than returning garbage."""
    iso = props.get("ISO_A2")
    if not _is_valid_code(iso):
        iso = props.get("ISO_A2_EH")
    if not _is_valid_code(iso):
        iso = NAME_OVERRIDE_TO_ISO.get(props.get("country_name"))
    return iso if _is_valid_code(iso) else None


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
                code = _resolve_code(self.props[i])
                if code is not None:
                    return code
        # no containing polygon had a usable code (or none contained the
        # point at all) -- nearest-polygon fallback, same resolution logic
        nearest_idx = self.tree.nearest(pt)
        if self.geoms[nearest_idx].distance(pt) <= CFG.COUNTRY_NEAREST_FALLBACK_DEG:
            code = _resolve_code(self.props[nearest_idx])
            if code is not None:
                return code
        return CFG.UNKNOWN_COUNTRY_LABEL

    def lookup_many(self, lats, lons):
        return [self.lookup_one(la, lo) for la, lo in zip(lats, lons)]
