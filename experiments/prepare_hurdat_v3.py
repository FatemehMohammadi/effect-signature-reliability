#!/usr/bin/env python3
"""Prepare a pinned, joint HURDAT2 exposure catalog; no reliability solves.

Offline by default.  --download fetches the exact public NOAA source revision
and checks its expected hash before writing it.  Historical weather is replayed
on the present catalog service model, not used to claim historical outages.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hurdat_scenarios import (THRESHOLDS, SYNOPTIC_HOURS, parse_hurdat2, record_exposure,
                             season_times, internal_track_gaps, landing_edge_indices,
                             disabled_edges, footprint_id, as_categorical_hazard,
                             run_self_checks)

SOURCE_URL = 'https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt'
SOURCE_NAME = 'hurdat2-1851-2025-092326.txt'
SOURCE_SHA256 = '75202780ce56c8458f16fbef5fb8a026b99b00878dbb95c458211b3e6ef125b4'
FORMAT_URL = 'https://www.nhc.noaa.gov/data/hurdat/hurdat2-format-nov2019.pdf'
TRAIN_YEARS = tuple(range(2004, 2018))
HELDOUT_YEARS = tuple(range(2018, 2026))
SPLIT_YEARS = {'train': TRAIN_YEARS, 'heldout': HELDOUT_YEARS}
PILOT_YEARS = {'train': (2004,), 'heldout': (2018,)}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def obtain_source(output, download):
    source_dir = output / 'source'
    source_dir.mkdir(parents=True, exist_ok=True)
    path = source_dir / SOURCE_NAME
    if download:
        with urllib.request.urlopen(SOURCE_URL, timeout=30) as response:
            raw = response.read(16_000_000)
            metadata = {'url': SOURCE_URL, 'final_url': response.url, 'status': response.status,
                        'content_type': response.headers.get('content-type'),
                        'last_modified': response.headers.get('last-modified'),
                        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                        'bytes': len(raw), 'sha256': sha(raw),
                        'local_path': str(path.relative_to(ROOT))}
        if metadata['sha256'] != SOURCE_SHA256:
            raise ValueError('Official source bytes differ from the pinned revision; inspect before updating')
        path.write_bytes(raw)
        write_json(source_dir / 'retrieval.json', {'attempts': [metadata], 'selected': metadata})
    if not path.exists():
        raise FileNotFoundError(f'{path} is absent; use --download')
    raw = path.read_bytes()
    if sha(raw) != SOURCE_SHA256:
        raise ValueError('Retained source hash does not match the pinned HURDAT2 revision')
    retrieval = json.loads((source_dir / 'retrieval.json').read_text())
    return raw, retrieval['selected']


def candidates(model, facts):
    """Frozen region rule, independent of weather and solver outcomes."""
    points = {row['id']: row for row in facts['landings']}
    degree = Counter(v for edge in model['edges'] for v in (edge['u'], edge['v']))
    regions = {}
    for region, country in [('bahamas', 'Bahamas'), ('jamaica', 'Jamaica')]:
        selected = []
        for node in sorted(model['positions']):
            fact = points[node[2:]]
            if fact['country'] != country or degree[node] < 2:
                continue
            selected.append({'node': node, 'catalog_id': fact['id'], 'label': fact['name'],
                             'country': fact['country'], 'coordinates': fact['coordinates'],
                             'cable_incidence_degree': degree[node],
                             'source_url': 'https://www.submarinecablemap.com/api/v3/landing-point/' + fact['id'] + '.json'})
        regions[region] = selected
    designs = []
    for a in itertools.combinations([row['node'] for row in regions['bahamas']], 2):
        for b in itertools.combinations([row['node'] for row in regions['jamaica']], 2):
            designs.append({'id': f'access_{len(designs):03d}',
                            'source_landings': list(a), 'target_landings': list(b)})
    if len(regions['bahamas']) != 5 or len(regions['jamaica']) != 3 or len(designs) != 30:
        raise ValueError('Frozen source-derived candidate counts have changed')
    return {'rule': 'All retained landings in Bahamas/Jamaica with at least two cable incidences; choose two in each region',
            'selection_basis': 'Two island regions with multiple eligible existing access points; frozen before reliability outcomes',
            'regions': regions, 'designs': designs,
            'budget_interpretation': 'Equal number of access connections, not equal financial cost',
            'access_interpretation': 'Perfect virtual access nodes express availability of any nominated landing; actual terrestrial access and commercial interconnection are assumed',
            'endpoint_risk': 'All intrinsic landing causes and weather exposures remain active'}


def source_audit(records, headers):
    study = [r for r in records if 2004 <= r.time.year <= 2025]
    synoptic = [r for r in study if r.time.minute == 0 and r.time.hour in SYNOPTIC_HOURS]
    inversions, wind_conflicts = [], []
    for r in synoptic:
        for quadrant in range(4):
            values = [r.radii(t)[quadrant] for t in THRESHOLDS]
            for lo in range(2):
                a, b = values[lo], values[lo + 1]
                if a is not None and b is not None and b > a:
                    inversions.append({'storm_id': r.storm_id, 'time': r.time.isoformat(),
                                       'source_line': r.source_line, 'quadrant': quadrant,
                                       'lower_threshold': THRESHOLDS[lo], 'lower_radius_nm': a,
                                       'higher_threshold': THRESHOLDS[lo + 1], 'higher_radius_nm': b})
        for t in THRESHOLDS:
            if r.maximum_wind_kt is not None and r.maximum_wind_kt < t and any((x or 0) > 0 for x in r.radii(t)):
                wind_conflicts.append({'storm_id': r.storm_id, 'time': r.time.isoformat(),
                                       'source_line': r.source_line, 'threshold_kt': t,
                                       'maximum_wind_kt': r.maximum_wind_kt})
    return {'source_storms': len(headers), 'source_records': len(records),
            'first_record': min(r.time for r in records).isoformat(),
            'last_record': max(r.time for r in records).isoformat(),
            'study_period_records': len(study), 'study_period_synoptic_records': len(synoptic),
            'study_period_asynoptic_records_not_sampled': len(study) - len(synoptic),
            'storm_header_years': dict(sorted(Counter(h['storm_id'][-4:] for h in headers).items())),
            'synoptic_status_counts': dict(sorted(Counter(r.status for r in synoptic).items())),
            'synoptic_missing_radius_entries': {str(t): sum(x is None for r in synoptic for x in r.radii(t)) for t in THRESHOLDS},
            'radius_threshold_inversions': inversions,
            'positive_radii_below_maximum_wind_conflicts': wind_conflicts,
            'source_inconsistency_policy': 'Retain positive radii as recorded; do not force nesting across the three separate threshold models'}


def build_catalog(entries, footprints, threshold, bound, split, years):
    rows = [e for e in entries if e['season'] in years]
    counts = Counter(row['thresholds'][str(threshold)][bound] for row in rows)
    outcomes = []
    for fid in sorted(counts, key=lambda f: (len(footprints[f]['disabled_edges']), footprints[f]['disabled_edges'])):
        outcomes.append({'id': fid, **footprints[fid], 'count': counts[fid]})
    result = {'threshold_kt': threshold, 'split': split, 'years': list(years),
              'missing_radius_policy': bound, 'denominator': len(rows), 'outcomes': outcomes,
              'uncertain_timestamps': sum(row['thresholds'][str(threshold)]['known'] != row['thresholds'][str(threshold)]['possible'] for row in rows),
              'empty_count': sum(row['count'] for row in outcomes if not row['disabled_edges']),
              'maximum_exposed_landings': max(len(row['exposed_landings']) for row in outcomes),
              'all_retained_landings_exposed_count': sum(row['count'] for row in outcomes if len(row['exposed_landings']) == 133)}
    assert result['denominator'] == 732 * len(years)
    as_categorical_hazard(result)  # Also verifies exact normalized integer counts.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'data/hurdat_v3'
    output.mkdir(parents=True, exist_ok=True)
    checks = run_self_checks()
    raw, retrieval = obtain_source(output, args.download)
    records, headers = parse_hurdat2(raw.decode('utf-8-sig'))
    represented_years = {int(h['storm_id'][-4:]) for h in headers}
    if not set(TRAIN_YEARS + HELDOUT_YEARS).issubset(represented_years):
        raise ValueError('Pinned source does not cover all declared training/held-out seasons')
    model_path = ROOT / 'data/realistic_v2/caribbean.json'
    facts_path = ROOT / 'data/realistic_v2/catalog_facts.json'
    model_bytes, facts_bytes = model_path.read_bytes(), facts_path.read_bytes()
    model, facts = json.loads(model_bytes), json.loads(facts_bytes)
    positions = model['positions']
    edge_index = landing_edge_indices(model)
    source_points = {x['id']: x for x in facts['landings']}
    assert all(positions[v] == source_points[v[2:]]['coordinates'] for v in positions)
    frozen_candidates = candidates(model, facts)
    write_json(output / 'candidate_regions.json', frozen_candidates)
    write_json(output / 'edge_index.json', {
        'model_path': 'data/realistic_v2/caribbean.json', 'model_sha256': sha(model_bytes),
        'index_basis': 'Zero-based position in the unchanged original model edges list',
        'edges': [{'index': i, 'id': e['id'], 'u': e['u'], 'v': e['v']} for i, e in enumerate(model['edges'])],
        'landing_incidence_indices': edge_index})

    audit = source_audit(records, headers)
    study = [r for r in records if 2004 <= r.time.year <= 2025]
    gap_map = internal_track_gaps(study)
    by_time = defaultdict(list)
    for r in study:
        if r.time.minute == 0 and r.time.hour in SYNOPTIC_HOURS:
            by_time[r.time].append(r)
    footprints, entries = {}, []
    annual = defaultdict(Counter)
    for year in TRAIN_YEARS + HELDOUT_YEARS:
        for stamp in season_times(year):
            simultaneous = sorted(by_time.get(stamp, []), key=lambda r: r.storm_id)
            known = {t: set() for t in THRESHOLDS}
            possible = {t: set() for t in THRESHOLDS}
            for record in simultaneous:
                exposure = record_exposure(record, positions)
                for threshold, (a, b) in exposure.items():
                    known[threshold].update(a)
                    possible[threshold].update(b)
            missing_tracks = gap_map.get(stamp, [])
            if missing_tracks:
                for threshold in THRESHOLDS:
                    possible[threshold].update(positions)
            entry = {'time_utc': stamp.isoformat(), 'season': year,
                     'split': 'train' if year in TRAIN_YEARS else 'heldout',
                     'storm_ids': [r.storm_id for r in simultaneous],
                     'source_record_lines': [r.source_line for r in simultaneous],
                     'missing_track_storm_ids': missing_tracks, 'thresholds': {}}
            for threshold in THRESHOLDS:
                item = {}
                assert known[threshold] <= possible[threshold]
                for bound, exposed in [('known', known[threshold]), ('possible', possible[threshold])]:
                    edges = disabled_edges(exposed, edge_index)
                    fid = footprint_id(edges)
                    fact = {'disabled_edges': list(edges), 'exposed_landings': sorted(exposed)}
                    if fid in footprints and footprints[fid] != fact:
                        raise AssertionError('Footprint identifier collision or noninjective landing incidence mapping')
                    footprints[fid] = fact
                    item[bound] = fid
                    annual[year][f'{threshold}kt_{bound}_nonempty_timestamps'] += bool(exposed)
                item['uncertain_landings'] = sorted(possible[threshold] - known[threshold])
                annual[year][f'{threshold}kt_uncertain_timestamps'] += bool(item['uncertain_landings'])
                entry['thresholds'][str(threshold)] = item
            entries.append(entry)
            annual[year]['timestamps'] += 1
            annual[year]['timestamps_no_catalog_storm'] += not simultaneous and not missing_tracks
            annual[year]['timestamps_multiple_concurrent_storms'] += len(simultaneous) > 1
            annual[year]['maximum_concurrent_storms'] = max(annual[year]['maximum_concurrent_storms'], len(simultaneous))

    catalogs, pilot_catalogs = {}, {}
    for split, years in SPLIT_YEARS.items():
        for threshold in THRESHOLDS:
            for bound in ('known', 'possible'):
                key = f'{split}_{threshold}kt_{bound}'
                catalogs[key] = build_catalog(entries, footprints, threshold, bound, split, years)
                pilot_catalogs[key] = build_catalog(entries, footprints, threshold, bound, split, PILOT_YEARS[split])
    ids_train = {sid for e in entries if e['split'] == 'train' for sid in e['storm_ids'] + e['missing_track_storm_ids']}
    ids_heldout = {sid for e in entries if e['split'] == 'heldout' for sid in e['storm_ids'] + e['missing_track_storm_ids']}
    assert not (ids_train & ids_heldout)
    ledger_bytes = ''.join(json.dumps(e, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n' for e in entries).encode('utf-8')
    ledger = output / 'timestamps.jsonl.gz'
    ledger.write_bytes(gzip.compress(ledger_bytes, compresslevel=9, mtime=0))
    write_json(output / 'footprints.json', footprints)

    documentation = {
        'schema': 'hurdat_joint_exposure_v3.1',
        'base_model': {'path': 'data/realistic_v2/caribbean.json', 'sha256': sha(model_bytes),
                       'nodes': len(model['nodes']), 'edges': len(model['edges']),
                       'landings': len(positions), 'background_causes': len(model['risks']),
                       'source_catalog_sha256': sha(facts_bytes), 'landing_snapshot_utc': facts['retrieved_utc']},
        'weather_source': {**retrieval, 'format_documentation': FORMAT_URL},
        'sampling': {'window': 'June 1 00:00 UTC through November 30 18:00 UTC, inclusive',
                     'hours_utc': list(SYNOPTIC_HOURS), 'timestamps_per_year': 732,
                     'train_years': list(TRAIN_YEARS), 'heldout_years': list(HELDOUT_YEARS),
                     'status_rule': 'Every HURDAT2 status at common synoptic timestamps; no interpolation of asynoptic records',
                     'concurrency_rule': 'Union landing exposures across all storms present at the same timestamp only',
                     'quiet_times': 'Included with their full weights',
                     'interpretation': 'Empirical random-snapshot exposure law on declared historical seasons; not annual downtime or a forecast probability law'},
        'geometry': {'distance': 'Spherical great-circle, mean Earth radius 6371.0088 km; 1 nautical mile = 1.852 km',
                     'quadrants': 'Initial true bearing [0,90),[90,180),[180,270),[270,360) = NE,SE,SW,NW',
                     'proxy': 'Fill each recorded quadrant maximum-radius sector; actual winds are not asserted uniform inside it',
                     'thresholds_are_separate_models': list(THRESHOLDS)},
        'missing_data': {'known': 'Recorded positive-radius sector exposures only; missing values do not become recorded zeros',
                         'possible': 'Also expose every retained landing in an unknown-radius bearing quadrant, unless recorded maximum wind is below the threshold; track gaps permit all retained landings',
                         'bounds_scope': 'Conservative lower/upper disabled sets for missing source values under this sector proxy, not uncertainty bounds on the true wind field or facility failures',
                         'weights': 'All scheduled timestamps retained in both envelopes with unchanged denominator; no complete-case renormalization'},
        'assumptions': [
            'Historical weather is replayed counterfactually on the present cable-service catalog; no historical outages are inferred.',
            'An exposed landing is treated as unavailable in an explicitly hypothetical vulnerability stress model.',
            'No wind-induced offshore cable breakage is assumed. Cable-service hyperedges and local interconnection retain the original modeling assumptions.',
            'Background residual/cause probability law must be identical across merged weather scenarios; retain a regime label or compile separately if it differs.',
            'Hardening, terminal selections and new support sets may require recompilation; this data preparation does not assume they are probability-only updates.',
            'Every joint weather catalog is one categorical factor, never independent Bernoulli weather outcomes or independent wind bands.'
        ],
        'ledger': {'path': 'data/hurdat_v3/timestamps.jsonl.gz', 'sha256': sha(ledger.read_bytes()),
                   'uncompressed_sha256': sha(ledger_bytes), 'rows': len(entries)},
        'edge_mapping_path': 'data/hurdat_v3/edge_index.json',
        'candidate_regions_path': 'data/hurdat_v3/candidate_regions.json',
        'catalogs': catalogs,
        'pilot_selection': {'rule': 'First chronological whole season in each frozen split, selected before solver outcomes',
                            'years': {k: list(v) for k, v in PILOT_YEARS.items()},
                            'note': 'No top-frequency truncation; all 732 timestamps per selected season retained. Primary full-split catalogs remain available.'},
        'pilot_catalogs': pilot_catalogs,
    }
    write_json(output / 'caribbean_catalog.json', documentation)
    audit['in_window_missing_track_records'] = [
        {'time_utc': stamp.isoformat(), 'storm_ids': ids} for stamp, ids in sorted(gap_map.items()) if 6 <= stamp.month <= 11]
    audit['annual_sampling_summary'] = {str(k): dict(v) for k, v in sorted(annual.items())}
    audit['train_heldout_storm_id_overlap'] = sorted(ids_train & ids_heldout)
    audit['source_storms_in_sample'] = {'train': len(ids_train), 'heldout': len(ids_heldout)}
    write_json(output / 'parse_audit.json', audit)
    summary = {'source_sha256': SOURCE_SHA256, 'catalog_sha256': sha((output / 'caribbean_catalog.json').read_bytes()),
               'total_timestamps': len(entries), 'unique_footprints_across_all_models': len(footprints),
               'candidate_counts': {k: len(v) for k, v in frozen_candidates['regions'].items()},
               'designs': len(frozen_candidates['designs']),
               'catalogs': {k: {n: v[n] for n in ('denominator', 'empty_count', 'uncertain_timestamps', 'maximum_exposed_landings', 'all_retained_landings_exposed_count')} | {'distinct_outcomes': len(v['outcomes'])} for k, v in catalogs.items()},
               'pilot_catalogs': {k: {n: v[n] for n in ('denominator', 'empty_count', 'uncertain_timestamps', 'maximum_exposed_landings')} | {'distinct_outcomes': len(v['outcomes'])} for k, v in pilot_catalogs.items()},
               'annual_sampling_summary': audit['annual_sampling_summary']}
    write_json(ROOT / 'results/hurdat_v3_data_summary.json', summary)
    validation = {'status': 'passed', 'self_checks': checks,
                  'source_record_count_verified': len(records), 'source_headers_verified': len(headers),
                  'all_catalog_weights_exactly_normalized': True,
                  'all_known_sets_subset_possible_sets': True,
                  'all_landing_coordinates_match_retained_source': True,
                  'original_edge_indices_unchanged': True,
                  'whole_season_train_heldout_storm_overlap': [],
                  'timesteps': len(entries), 'scenarios_exposure_only_no_solver_results': True}
    write_json(ROOT / 'results/hurdat_v3_validation.json', validation)
    print(json.dumps({'status': 'prepared', 'timestamps': len(entries), 'footprints': len(footprints),
                      'catalogs': {k: len(v['outcomes']) for k, v in catalogs.items()},
                      'pilot_catalogs': {k: len(v['outcomes']) for k, v in pilot_catalogs.items()}}, indent=2))


if __name__ == '__main__':
    main()
