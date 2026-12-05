"""Reusable feature calculations. None of them uses a demand label or a review field."""
import numpy as np
from sklearn.neighbors import BallTree

EARTH_KM = 6371.0088

# Latitude, longitude as shown on English Wikipedia (checked 2026-11-26).
LANDMARKS = {
    # https://en.wikipedia.org/wiki/Times_Square
    "KM_TIMES_SQUARE": (40.7575, -73.9858),
    # Stand-in for Wall Street, whose own article showed no coordinates:
    # https://en.wikipedia.org/wiki/New_York_Stock_Exchange_Building
    "KM_WALL_STREET": (40.70694, -74.01111),
    # https://en.wikipedia.org/wiki/John_F._Kennedy_International_Airport
    "KM_JFK": (40.63972, -73.77889),
    # https://en.wikipedia.org/wiki/LaGuardia_Airport
    "KM_LAGUARDIA": (40.775, -73.875),
}

STAY_FEATURES = ["IS_MIN_30_PLUS", "IS_ZERO_AVAILABILITY", "AVAILABILITY_PER_MIN_NIGHT"]
LOCATION_FEATURES = list(LANDMARKS) + ["NEARBY_LISTINGS", "NEARBY_SAME_ROOM_TYPE"]


def add_stay_features(df):
    out = df.copy()
    out["IS_MIN_30_PLUS"] = (out.MINIMUM_NIGHTS >= 30).astype(int)
    out["IS_ZERO_AVAILABILITY"] = (out.AVAILABILITY_365 == 0).astype(int)
    out["AVAILABILITY_PER_MIN_NIGHT"] = out.AVAILABILITY_365 / out.MINIMUM_NIGHTS
    return out


def haversine_km(lat, lon, lat0, lon0):
    """Straight-line (great-circle) distance in kilometres."""
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def _count_within(reference, query, radius_km):
    if len(reference) == 0:
        return np.zeros(len(query), dtype=int)
    tree = BallTree(np.radians(reference[["LAT", "LONG"]].to_numpy()), metric="haversine")
    return tree.query_radius(np.radians(query[["LAT", "LONG"]].to_numpy()),
                             r=radius_km / EARTH_KM, count_only=True)


def add_location_features(df, reference, radius_km=0.5):
    """Distances to landmarks and counts of nearby REFERENCE listings (the training rows).

    A listing that is itself in the reference set (matched on ID) does not count itself.
    """
    out = df.copy()
    for name, (lat0, lon0) in LANDMARKS.items():
        out[name] = haversine_km(out.LAT.to_numpy(), out.LONG.to_numpy(), lat0, lon0)
    is_self = out.ID.isin(set(reference.ID)).to_numpy().astype(int)
    out["NEARBY_LISTINGS"] = _count_within(reference, out, radius_km) - is_self
    same = np.zeros(len(out), dtype=int)
    for room in out.ROOM_TYPE.unique():
        mask = (out.ROOM_TYPE == room).to_numpy()
        same[mask] = _count_within(reference[reference.ROOM_TYPE == room], out[mask], radius_km)
    out["NEARBY_SAME_ROOM_TYPE"] = same - is_self
    return out
