"""Auditable HURDAT2 parsing and joint wind-exposure proxy construction.

Quadrant maximum wind radii are NOT uniform measured wind fields.  Filling
each quadrant sector is an explicit geometric exposure proxy; it is not a
landing-facility fragility model.  Missing radii remain unknown, not zero.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import math
import re

THRESHOLDS = (34, 50, 64)
SYNOPTIC_HOURS = (0, 6, 12, 18)
EARTH_RADIUS_KM = 6371.0088
KM_PER_NAUTICAL_MILE = 1.852


@dataclass(frozen=True)
class StormRecord:
    storm_id: str
    name: str
    time: datetime
    record_identifier: str
    status: str
    latitude: float
    longitude: float
    maximum_wind_kt: int | None
    radii_nm: tuple[tuple[int | None, ...], ...]
    source_line: int

    def radii(self, threshold: int):
        return self.radii_nm[THRESHOLDS.index(threshold)]


def _coordinate(value: str, positive: str, negative: str, limit: int) -> float:
    if not value or value[-1] not in (positive, negative):
        raise ValueError(f"Invalid coordinate {value!r}")
    result = float(value[:-1]) * (1 if value[-1] == positive else -1)
    if not math.isfinite(result) or not -limit <= result <= limit:
        raise ValueError(f"Out-of-range coordinate {value!r}")
    return result


def parse_hurdat2(text: str):
    """Parse all declared records; verify headers, counts and unique times.

    Fields beyond the 12 quadrant radii (e.g. radius of maximum wind) are
    permitted but do not enter this exposure proxy.  All original bytes are
    retained separately by the preparation script.
    """
    records, headers, seen = [], [], set()
    current = None
    remaining = 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        fields = [part.strip() for part in raw.split(',')]
        if re.fullmatch(r"AL\d{6}", fields[0]):
            if remaining:
                raise ValueError(f"Header at line {lineno} before previous record count exhausted")
            if len(fields) < 3:
                raise ValueError(f"Incomplete header at line {lineno}")
            current = (fields[0], fields[1])
            remaining = int(fields[2])
            if remaining <= 0 or any(h['storm_id'] == fields[0] for h in headers):
                raise ValueError(f"Invalid/duplicate storm header at line {lineno}")
            headers.append({'storm_id': fields[0], 'name': fields[1],
                            'declared_records': remaining, 'source_line': lineno})
            continue
        if current is None or remaining <= 0 or len(fields) < 20:
            raise ValueError(f"Unexpected/incomplete data record at line {lineno}")
        stamp = datetime.strptime(fields[0] + fields[1], '%Y%m%d%H%M').replace(tzinfo=timezone.utc)
        key = (current[0], stamp)
        if key in seen:
            raise ValueError(f"Duplicate storm/timestamp at line {lineno}: {key}")
        seen.add(key)
        wind = int(fields[6])
        if wind < 0 and wind not in (-99, -999):
            raise ValueError(f"Unexpected missing-wind marker at line {lineno}")
        radii = []
        for start in (8, 12, 16):
            row = tuple(int(x) for x in fields[start:start + 4])
            if any(x < 0 and x != -999 for x in row):
                raise ValueError(f"Unexpected missing-radius marker at line {lineno}")
            radii.append(tuple(None if x == -999 else x for x in row))
        records.append(StormRecord(
            current[0], current[1], stamp, fields[2], fields[3],
            _coordinate(fields[4], 'N', 'S', 90),
            _coordinate(fields[5], 'E', 'W', 180),
            None if wind < 0 else wind, tuple(radii), lineno))
        remaining -= 1
    if remaining:
        raise ValueError('File ended before its declared record count')
    if not records:
        raise ValueError('No HURDAT2 records')
    return records, headers


def distance_bearing_nm(origin, destination):
    """Great-circle distance and initial true bearing; lon/lat input order."""
    lon1, lat1, lon2, lat2 = map(math.radians, [*origin, *destination])
    dlon = (lon2 - lon1 + math.pi) % (2 * math.pi) - math.pi
    dlat = lat2 - lat1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    distance = 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1., max(0., h)))) / KM_PER_NAUTICAL_MILE
    east = math.sin(dlon) * math.cos(lat2)
    north = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    bearing = math.degrees(math.atan2(east, north)) % 360
    return distance, bearing


def record_exposure(record: StormRecord, positions: dict):
    """Return known/possible proxy exposure for each separate threshold.

    An unknown radius permits any retained point in that bearing quadrant,
    unless a known maximum wind is below the threshold.  This is deliberately
    a conservative missing-data upper envelope WITHIN this retained region;
    it does not claim that the whole region experiences physical winds.
    A recorded zero radius remains zero.  Positive radii are used as recorded,
    including any source inconsistencies, which are audited elsewhere.
    """
    result = {v: (set(), set()) for v in THRESHOLDS}
    for node, position in positions.items():
        distance, bearing = distance_bearing_nm((record.longitude, record.latitude), position)
        quadrant = min(3, int(bearing // 90))  # NE, SE, SW, NW; half-open intervals.
        for threshold in THRESHOLDS:
            radius = record.radii(threshold)[quadrant]
            known, possible = result[threshold]
            if radius is None:
                if record.maximum_wind_kt is None or record.maximum_wind_kt >= threshold:
                    possible.add(node)
            elif radius > 0 and distance <= radius:
                known.add(node)
                possible.add(node)
    return result


def season_times(year: int):
    """Declared Jun 1--Nov 30 window, exactly 732 common UTC timestamps."""
    current = datetime(year, 6, 1, tzinfo=timezone.utc)
    stop = datetime(year, 12, 1, tzinfo=timezone.utc)
    while current < stop:
        yield current
        current += timedelta(hours=6)


def internal_track_gaps(records):
    """Missing scheduled records inside a recorded storm lifespan, if any."""
    by_storm = defaultdict(list)
    for record in records:
        by_storm[record.storm_id].append(record.time)
    gaps = defaultdict(list)
    for storm_id, stamps in by_storm.items():
        stamps = set(stamps)
        start, stop = min(stamps), max(stamps)
        current = start.replace(hour=(start.hour // 6) * 6, minute=0)
        if current < start:
            current += timedelta(hours=6)
        while current <= stop:
            if current not in stamps:
                gaps[current].append(storm_id)
            current += timedelta(hours=6)
    return {stamp: sorted(ids) for stamp, ids in gaps.items()}


def landing_edge_indices(model):
    result = {node: [] for node in model['positions']}
    for index, edge in enumerate(model['edges']):
        endpoints = [v for v in (edge['u'], edge['v']) if v in result]
        if len(endpoints) != 1:
            raise ValueError('Expected exactly one catalog landing per incidence edge')
        result[endpoints[0]].append(index)
    return result


def disabled_edges(landings, index):
    return tuple(sorted({edge for landing in landings for edge in index[landing]}))


def footprint_id(edges):
    return 'd_' + hashlib.sha256(','.join(map(str, edges)).encode('ascii')).hexdigest()[:20]


def as_categorical_hazard(catalog, *, exact=True, id='weather'):
    """One joint-weather categorical factor; compatible with v3 compilers.

    Return an explicit empty outcome even if it has zero weight.  No weather
    outcome is converted into an independent Bernoulli cause.
    """
    from fractions import Fraction
    denominator = catalog['denominator']
    if denominator <= 0 or sum(x['count'] for x in catalog['outcomes']) != denominator:
        raise ValueError('Invalid categorical counts')
    empty = sum(x['count'] for x in catalog['outcomes'] if not x['disabled_edges'])
    nonempty = [x for x in catalog['outcomes'] if x['disabled_edges']]
    counts = [empty] + [x['count'] for x in nonempty]
    probabilities = [Fraction(x, denominator) if exact else x / denominator for x in counts]
    return {'id': id, 'supports': [x['disabled_edges'] for x in nonempty],
            'probabilities': probabilities}


def run_self_checks():
    """Independent hand-checkable checks of critical parsing/geometry rules."""
    rows = [
        'AL012004, TEST, 2,',
        '20040601, 0000, , TS, 0.0N, 0.0E, 50, 1000, 60, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0,',
        '20040601, 0600, , TS, 0.0N, 0.0E, 50, 1000, -999, 0, 0, 0, -999, 0, 0, 0, -999, 0, 0, 0,',
    ]
    records, _ = parse_hurdat2('\n'.join(rows))
    pts = {'north': [0, .4], 'east': [.4, 0], 'south': [0, -.4], 'west': [-.4, 0]}
    first, second = record_exposure(records[0], pts), record_exposure(records[1], pts)
    assert first[34] == ({'north'}, {'north'})
    assert first[50] == ({'north'}, {'north'})
    assert first[64] == (set(), set())
    assert second[34] == (set(), {'north'})
    assert second[64] == (set(), set())  # Max wind excludes unknown 64kt radius.
    dist, bearing = distance_bearing_nm((179.5, 0), (-179.5, 0))
    assert abs(dist - 60.04054) < .001 and abs(bearing - 90) < 1e-10
    assert len(list(season_times(2004))) == 732
    for bad in ('\n'.join(rows[:-1]), '\n'.join([rows[0], rows[1], rows[1]])):
        try:
            parse_hurdat2(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed count or duplicate timestamp was accepted')
    fake = {'denominator': 5, 'outcomes': [
        {'disabled_edges': [], 'count': 3}, {'disabled_edges': [0, 2], 'count': 2}]}
    hazard = as_categorical_hazard(fake)
    assert str(hazard['probabilities'][0]) == '3/5'
    assert hazard['supports'] == [[0, 2]] and sum(hazard['probabilities']) == 1
    return ['declared record counts', 'duplicate storm timestamps', 'missing versus zero radii',
            'maximum-wind exclusion', 'quadrant boundary convention', 'great-circle antimeridian',
            'full-season timestamp count', 'exact categorical weights']
