"""Check the four storm schedules and the reselected designs with branching."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

from audit_cadence_reselection import schedules
from audit_heldout import EPS, YEARS, read_json, sha
from branch_effects import compile_branch_effects
from hurdat_scenarios import (THRESHOLDS, disabled_edges, landing_edge_indices, parse_hurdat2,
                              record_exposure, season_times)
from model import Instance
from scenario_queries import prune_relevant, with_access_design
from verify_caribbean import FACTS, H, MODEL, ROOT, TRACK, check


def interpolate(a, b):
    """Spherical midpoint in a frame with initial longitude zero."""
    lon, lat, lon2, lat2 = map(math.radians, (a.longitude, a.latitude, b.longitude, b.latitude))
    x = math.cos(lat) + math.cos(lat2) * math.cos(lon2 - lon)
    y = math.cos(lat2) * math.sin(lon2 - lon)
    z = math.sin(lat) + math.sin(lat2)
    radii = []
    for threshold in THRESHOLDS:
        left, right = a.radii(threshold), b.radii(threshold)
        if None in left + right:
            radii.append((None,) * 4)
        else:
            radii.append(tuple((p + q) / 2 for p, q in zip(left, right, strict=True)))
    return replace(a, time=a.time + timedelta(hours=3), radii_nm=tuple(radii),
                   latitude=math.degrees(math.atan2(z, math.hypot(x, y))),
                   longitude=math.degrees(lon + math.atan2(y, x)))


def rebuild(work, base):
    """Merge simultaneous exposures before counting the slots in each schedule."""
    records, _ = parse_hurdat2((work / TRACK).read_text(encoding='utf-8-sig'))
    years = YEARS['train'] + YEARS['heldout']
    fixes = {(r.storm_id, r.time): r for r in records
             if r.time.year in years and r.time.hour % 6 == 0 and r.time.minute == 0}
    hit = defaultdict(set)

    def add(fix):
        for wind, (known, _) in record_exposure(fix, base.positions).items():
            hit[fix.time, wind].update(known)

    for (storm, stamp), fix in fixes.items():
        if 6 <= stamp.month <= 11:
            add(fix)
            following = fixes.get((storm, stamp + timedelta(hours=6)))
            if following is not None:
                add(interpolate(fix, following))

    index = landing_edge_indices(base.data)
    for period, years in YEARS.items():
        grid = [t for year in years for t in season_times(year)]
        hybrid = grid + [t + timedelta(hours=3) for t in grid]
        for name, slots in [('observed_6h', grid), ('observed_12h_phase_00', grid[::2]),
                            ('observed_12h_phase_06', grid[1::2]), ('hybrid_3h', hybrid)]:
            for wind in THRESHOLDS:
                counts = Counter(disabled_edges(hit[t, wind], index) for t in slots)
                yield (wind, name, period), counts


def compare(base, design, catalogs, reference):
    """Compile on the pooled support. Set the weights separately for each query."""
    graph, retained = prune_relevant(with_access_design(
        base, design['source_landings'], design['target_landings']))
    index = {old: new for new, old in enumerate(retained)}
    projected = {}
    for key, counts in catalogs.items():
        masses = Counter()
        for edges, n in counts.items():
            masses[tuple(index[i] for i in edges if i in index)] += n
        projected[key] = masses

    pooled = sum(projected.values(), Counter())
    support = sorted(pooled)
    check(support[0] == (), 'empty footprint')
    hazard = dict(id='weather', supports=support[1:],
                  probabilities=[Fraction(pooled[m], pooled.total()) for m in support])
    solver = compile_branch_effects(graph, hazards=[hazard], layout='minfill_first',
                                    state_limit=500000, signature_limit=200000,
                                    operation_limit=20000000, gate_limit=5000000)
    keys, = solver.categorical_groups
    nominal = {'p:' + e.id: .999 if e.risks else 1. for e in graph.edges}
    nominal.update({'q:' + r: .001 if r.startswith('landing:') else .005 for r in graph.risks})
    sites = {r: {i for i, e in enumerate(graph.edges) if r in e.risks}
             for r in graph.risks if r.startswith('landing:')}

    errors = {'R': 0., 'U': 0.}
    pairs = 0
    for key, counts in projected.items():
        row = reference[key + (design['id'],)]
        total = counts.total()
        check(total == int(row['slots']), 'number of slots')
        params = nominal.copy()
        params.update({k: counts[m] / total for k, m in zip(keys, support, strict=True)})
        joint = solver.evaluate(params)
        params.update({k: float(not m) for k, m in zip(keys, support, strict=True)})
        for site, edges in sites.items():
            exposed = sum(n for m, n in counts.items() if edges.intersection(m))
            check(exposed == sum(n for m, n in counts.items() if edges.issubset(m)),
                  'exposure of all incidences of a site')
            params['q:' + site] = 1 - .999 * (1 - exposed / total)
        independent = solver.evaluate(params)
        for prefix, pair in [('', joint), ('independent_weather_', independent)]:
            for tag, field, value in zip('RU', ('reliability', 'unreliability'), pair, strict=True):
                diff = abs(value - float(row[prefix + field]))
                check(diff < EPS, (key, design['id'], prefix + field))
                errors[tag] = max(errors[tag], diff)
            pairs += 1
    return pairs, errors


def run(work, jobs):
    hashes = read_json(ROOT / 'revision/input_hashes.json')
    for path in (TRACK, FACTS):
        check(sha(work / path) == hashes[str(path)], path)
    base = Instance.load(work / MODEL)
    choices = read_json(work / H / 'candidate_regions.json')['designs']
    tables = work / 'tables'
    with (tables / 'cadence_reselection_designs.csv').open() as f:
        rows = list(csv.DictReader(f))
    reference = {(int(r['threshold_kt']), r['cadence'], r['split'], r['design_id']): r
                 for r in rows}
    check(len(rows) == len(reference) == 720 and len(choices) == 30, 'design rows')
    catalogs = dict(rebuild(work, base))
    primary = dict(schedules(work, base))
    check(len(catalogs) == 24 and catalogs.keys() == primary.keys(), 'catalogues')
    for key, cat in primary.items():
        saved = Counter({tuple(x['disabled_edges']): x['count'] for x in cat['outcomes']})
        check(saved == catalogs[key], ('footprint counts', key))
    with Pool(jobs) as pool:
        results = pool.starmap(compare, [(base, d, catalogs, reference) for d in choices])
    count = sum(n for n, _ in results)
    check(count == 1440, 'probability pairs')
    errors = {k: max(err[k] for _, err in results) for k in ('R', 'U')}
    report = dict(catalogues=len(catalogs), probability_pairs=count, max_absolute_errors=errors)
    (tables / 'cadence_reselection_checks.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1, choices=range(1, 4))
    args = parser.parse_args()
    folder = args.work.resolve()
    if folder.is_relative_to(ROOT):
        parser.error('Use the private directory outside the repository.')
    run(folder, args.jobs)
