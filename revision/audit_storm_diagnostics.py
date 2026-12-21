#!/usr/bin/env python3
"""Check season gaps, the 34-kt storm omissions and the 50-kt training tie.

By default, use the locally generated tables. With --rebuild, also
reconstruct 34-kt exposure unions and recompute each cumulative omission
on the archived network. All differences use joint-model outage in both
designs, in the order independent-weather choice minus joint choice.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

from audit_heldout import (NOMINAL, build_slots, outage_lookup,
                           percentile_bounds_exact, read_json,
                           sha, union_mask, write_csv)


def check_seasons(tables):
    """Check all held-out gaps and resampling intervals from the annual outages."""
    def rows(name):
        with (tables / f'original_model_{name}.csv').open(newline='') as f:
            return [r for r in csv.DictReader(f) if r['split'] == 'heldout']

    def check(row, field, value):
        if not math.isclose(float(row[field]), value, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{row['threshold_kt']} kt: inconsistent {field}")

    summaries = rows('fixed_design_summary')
    seasons = rows('season_gaps')
    if sorted(int(r['threshold_kt']) for r in summaries) != [34, 50, 64] or len(seasons) != 24:
        raise ValueError('Expected three thresholds and 24 held-out season records')
    for base in summaries:
        years = [r for r in seasons if r['threshold_kt'] == base['threshold_kt']]
        if sorted(int(r['season']) for r in years) != list(range(2018, 2026)):
            raise ValueError('Expected one row per held-out season')
        gaps = []
        for r in years:
            if any(r[k] != base[k] for k in ('joint_design', 'independent_weather_design')):
                raise ValueError('Design changed during the holdout')
            check(r, 'slots', 732)
            gap = 100 * (float(r['independent_choice_U']) - float(r['joint_choice_U']))
            check(r, 'gap_pp', gap)
            check(r, 'pooled_contribution_pp', gap / len(years))
            gaps.append(gap)
        check(base, 'slots', len(years) * 732)
        for k in ('joint_choice_U', 'independent_choice_U'):
            check(base, k, math.fsum(float(r[k]) for r in years) / len(years))
        total = math.fsum(gaps)
        check(base, 'gap_pp', total / len(years))
        for r, gap in zip(years, gaps, strict=True):
            check(r, 'gap_omitting_season_pp', (total - gap) / (len(years) - 1))
        lo, hi, count = percentile_bounds_exact(gaps)
        check(base, 'heldout_season_bootstrap_2p5_pp', lo)
        check(base, 'heldout_season_bootstrap_97p5_pp', hi)
        check(base, 'bootstrap_ordered_resamples', count)


def training_ties(repo, summary):
    """Select with training data only, then evaluate every tied design."""
    records = (repo / 'results/hurdat_v3_decisions.jsonl').read_text().splitlines()
    train, test = {}, {}
    for row in map(json.loads, records):
        if row['threshold_kt'] == 50 and row['background'] == 'nominal':
            split = {'train': train, 'heldout': test}[row['split']]
            if row['design_id'] in split or tuple(row['rates']) != NOMINAL:
                raise ValueError('Duplicate design or changed background rates')
            split[row['design_id']] = row
    if len(train) != 30 or train.keys() != test.keys():
        raise ValueError('Expected the same 30 designs in both periods')
    tolerance = summary['tie_tolerance']
    selected = next(c['selected'] for c in summary['comparisons']
                    if c['threshold_kt'] == 50 and c['background'] == 'nominal')

    def ties(field, rule):
        best = min(r[field] for r in train.values())
        ids = sorted(d for d in train if train[d][field] - best <= tolerance)
        if (ids != sorted(selected[rule]['objective_near_optimal_designs'])
                or ids[0] != selected[rule]['design_id']):
            raise ValueError(f'Training choice disagrees with archive for {rule}')
        return ids

    joint, = ties('unreliability', 'joint')
    field = 'independent_weather_unreliability'
    tied = ties(field, 'independent_weather')
    joint_u = test[joint]['unreliability']
    return [dict(joint_design=joint, independent_weather_design=d,
                 absolute_tolerance=tolerance, selected_by_id=(d == tied[0]),
                 train_independent_weather_U=train[d][field],
                 heldout_joint_choice_U=joint_u,
                 heldout_independent_choice_U=test[d]['unreliability'],
                 heldout_gap_pp=100 * (test[d]['unreliability'] - joint_u))
            for d in tied]


def cumulative_omissions(tables):
    def heldout(suffix):
        with (tables / f'original_model_{suffix}.csv').open(newline='') as stream:
            return [r for r in csv.DictReader(stream)
                    if r['split'] == 'heldout' and r['threshold_kt'] == '34']

    base, = heldout('fixed_design_summary')
    storms = heldout('storm_omission_influence')
    if len(storms) != int(base['network_exposing_storms']) or int(base['slots']) != 5856:
        raise ValueError('Incomplete 34-kt holdout')
    # The single-storm effects add only because their local slots are disjoint.
    if int(base['multi_storm_local_slots']) != 0:
        raise ValueError('Overlapping storms require direct recomputation')
    effect = lambda r: float(r['signed_omission_influence_pp'])
    ranked = sorted(storms, key=lambda r: (-effect(r), r['storm_id']))
    rows = []
    for k in range(5):
        omitted = ranked[:k]
        gap = float(base['gap_pp']) - math.fsum(map(effect, omitted))
        rows.append(dict(joint_design=base['joint_design'],
                         independent_weather_design=base['independent_weather_design'],
                         slots=base['slots'], omitted_count=k,
                         omitted_ids=' '.join(s['storm_id'] for s in omitted),
                         omitted_names=' '.join(s['storm_name'] for s in omitted),
                         heldout_gap_pp=f'{gap:.12f}'))
    return rows


def rebuild(repo, tables, summary, rows):
    """Retain every time slot and recompute the union of all remaining storms."""
    sys.path[:0] = [str(repo / 'src'), str(repo / 'experiments')]
    from hurdat_scenarios import landing_edge_indices
    from model import Instance

    model_file = repo / 'data/realistic_v2/caribbean.json'
    if sha(model_file) != read_json(tables / 'original_model_provenance.json')['model_sha256']:
        raise ValueError('Wrong network snapshot')
    model = Instance.load(model_file)
    track = repo / 'data/hurdat_v3/source/hurdat2-1851-2025-092326.txt'
    slots = build_slots(track, model.positions)[0][34, 'heldout']
    if len(slots) != 5856:
        raise ValueError('Wrong slot count')
    masks = []
    for row in rows:
        skip = set(row['omitted_ids'].split())
        masks.append([union_mask({s: m for s, m in x.storm_landing_masks.items()
                                  if s not in skip}) for x in slots])
    selected = next(c['selected'] for c in summary['comparisons']
                    if c['threshold_kt'] == 34 and c['background'] == 'nominal')
    index = landing_edge_indices(model.data)
    domain = set().union(*masks)
    j, iw = [outage_lookup(model, selected[rule], domain, index, NOMINAL)[0]
             for rule in ('joint', 'independent_weather')]
    for row, series in zip(rows, masks, strict=True):
        gap = 100 * math.fsum(iw[m] - j[m] for m in series) / len(series)
        if abs(gap - float(row['heldout_gap_pp'])) > 1e-10:
            raise ArithmeticError(f"Mismatch after omitting {row['omitted_ids']}")
        row['heldout_gap_pp'] = f'{gap:.12f}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'tables', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    archive = read_json(args.repo / 'results/hurdat_v3_decision_summary.json')
    check_seasons(args.tables)
    tied = training_ties(args.repo, archive)
    omissions = cumulative_omissions(args.tables)
    if args.rebuild:
        rebuild(args.repo, args.tables, archive, omissions)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'heldout_34kt_cumulative_omissions.csv', omissions)
    write_csv(args.out / 'heldout_50kt_training_ties.csv', tied)
