"""Decompose a reselected 12-hour gap into contributions from individual slots."""
from argparse import ArgumentParser
from pathlib import Path
import math
import csv
import sys

from verify_caribbean import ROOT, TRACK, H, MODEL, check
sys.path.insert(0, str(ROOT / 'src'))

from model import Instance
from audit_heldout import NOMINAL, EPS, build_slots, outage_lookup, read_json, union_mask, write_csv
from hurdat_scenarios import landing_edge_indices


def explain(work, wind, phase):
    cadence = 'observed_12h_phase_' + phase
    with (work / 'tables/cadence_reselection.csv').open() as f:
        row, = [r for r in csv.DictReader(f) if r['cadence'] == cadence and int(r['threshold_kt']) == wind]
    graph = Instance.load(work / MODEL)
    choices = {d['id']: d for d in read_json(work / H / 'candidate_regions.json')['designs']}
    snapshots, names = build_slots(work / TRACK, graph.positions)
    slots = [s for s in snapshots[wind, 'heldout'] if s.stamp.hour % 12 == int(phase)]
    check(len(slots) == 2928, 'slot count')
    masks = [union_mask(s.storm_landing_masks) for s in slots]
    index = landing_edge_indices(graph.data)
    reference = row['joint_choice']
    candidates = row['independent_ties'].split()
    outage = {k: outage_lookup(graph, choices[k], set(masks), index, NOMINAL)[0]
              for k in set([reference] + candidates)}
    detail = []
    for s, m in zip(slots, masks):
        storms = ' '.join(names[i] for i, hit in s.storm_landing_masks.items() if hit)
        for k in candidates:
            effect = (outage[k][m] - outage[reference][m]) * 100 / len(slots)
            detail.append(dict(time=s.stamp.isoformat(), storms=storms, joint=reference, iw=k,
                               source_pair_exposed=set(choices[k]['source_landings']) <= m,
                               target_pair_exposed=set(choices[k]['target_landings']) <= m,
                               contribution_pp=effect))
    gap = math.fsum(d['contribution_pp'] for d in detail if d['iw'] == row['independence_choice'])
    check(abs(gap - float(row['gap_pp'])) < EPS, 'sum of contributions')
    write_csv(work / 'tables' / f'cadence_{wind}kt_{phase}_slots.csv', detail)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--wind', type=int, choices=[34, 50, 64], required=True)
    parser.add_argument('--phase', choices=['00', '06'], required=True)
    args = parser.parse_args()
    folder = args.work.resolve()
    if folder.is_relative_to(ROOT):
        parser.error('Use the private directory outside the repository.')
    explain(folder, args.wind, args.phase)
