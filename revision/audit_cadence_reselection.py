"""Reselect the Caribbean access designs at each sampling interval."""
import argparse
import csv
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

from verify_caribbean import ROOT, TRACK, H, FACTS, MODEL, DECISIONS, check, rows
sys.path.insert(0, str(ROOT / 'src'))

from audit_heldout import (YEARS, EPS, build_slots, check_prepared_ledger,
                           read_json, sha, union_mask, write_csv)
import audit_cadence
from hurdat_scenarios import disabled_edges, landing_edge_indices, parse_hurdat2
from model import Instance
from scenario_queries import (evaluate_conditioned, independent_landing_weather_parameters,
                              prune_relevant, remap_catalog, with_access_design)
from tree_engine import solve_tree


def schedules(work, model):
    index = landing_edge_indices(model.data)
    observed, _ = build_slots(work / TRACK, model.positions)
    check_prepared_ledger(work / H / 'timestamps.jsonl.gz', work / H / 'footprints.json',
                          observed, index)
    records, _ = parse_hurdat2((work / TRACK).read_text(encoding='utf-8-sig'))
    # Use the same midpoint rule on the training seasons as on the test seasons.
    years = audit_cadence.SEASON_YEARS
    try:
        audit_cadence.SEASON_YEARS = YEARS['train'] + YEARS['heldout']
        midpoint, _, _, _ = audit_cadence.midpoint_exposures(records, model.positions)
    finally:
        audit_cadence.SEASON_YEARS = years

    for (wind, period), slots in observed.items():
        def edges(masks):
            return disabled_edges(union_mask(masks), index)
        grid = {s.stamp: edges(s.storm_landing_masks) for s in slots}
        mid = Counter(edges(midpoint[wind, t + timedelta(hours=3)]) for t in grid)
        base = Counter(grid.values())
        early = Counter(e for t, e in grid.items() if t.hour in (0, 12))
        late = Counter(e for t, e in grid.items() if t.hour in (6, 18))
        check(early + late == base and early.total() == late.total(), '12-hour phases')
        check(base.total() == mid.total() == 732 * len(YEARS[period]), 'season lengths')
        for name, counts in [('observed_6h', base), ('observed_12h_phase_00', early),
                             ('observed_12h_phase_06', late), ('hybrid_3h', base + mid)]:
            yield (wind, name, period), dict(denominator=counts.total(), outcomes=[
                dict(disabled_edges=e, count=n) for e, n in sorted(counts.items())])


def evaluate(model, design, catalogs, reference):
    graph, retained = prune_relevant(with_access_design(
        model, design['source_landings'], design['target_landings']))
    tree = solve_tree(graph, compile=True, state_limit=100000)
    circuit, roots = tree['circuit'], tree['roots']
    for (wind, name, period), catalog in catalogs.items():
        outcomes = remap_catalog(catalog, retained)
        joint = evaluate_conditioned(circuit, roots, graph, outcomes, batch_size=32)
        params = independent_landing_weather_parameters(graph, outcomes)
        r, u = circuit.evaluate(params, roots)
        values = dict(reliability=joint['reliability'], unreliability=joint['unreliability'],
                      independent_weather_reliability=r, independent_weather_unreliability=u)
        for prefix in ('', 'independent_weather_'):
            check(abs(values[prefix + 'reliability'] + values[prefix + 'unreliability'] - 1) < EPS,
                  'probability sum')
        if name == 'observed_6h':
            old = reference[wind, period, design['id']]
            check(all(abs(x - old[k]) < EPS for k, x in values.items()), 'six-hour probabilities')
        yield dict(threshold_kt=wind, cadence=name, split=period, design_id=design['id'],
                   slots=catalog['denominator'], **values)


def select(data, wind, name, fixed):
    tables = {p: {r['design_id']: r for r in data if r['threshold_kt'] == wind
                  and r['cadence'] == name and r['split'] == p} for p in YEARS}
    train, test = tables['train'], tables['heldout']
    check(len(train) == 30 and train.keys() == test.keys(), 'design set')

    def ties(field):
        best = min(r[field] for r in train.values())
        return sorted(k for k in train if train[k][field] - best <= EPS)

    j, iw = ties('unreliability'), ties('independent_weather_unreliability')
    def gap(a, b):
        return 100 * (test[b]['unreliability'] - test[a]['unreliability'])
    old = fixed[wind, name]
    baseline = gap(old['joint_choice'], old['independence_choice'])
    check(abs(baseline - float(old['gap_pp'])) < EPS, 'fixed-design gap')
    gaps = [gap(a, b) for a in j for b in iw]
    return dict(threshold_kt=wind, cadence=name, joint_choice=j[0], independence_choice=iw[0],
                joint_ties=' '.join(j), independent_ties=' '.join(iw),
                heldout_joint_U=test[j[0]]['unreliability'],
                heldout_joint_U_for_independent_choice=test[iw[0]]['unreliability'],
                gap_pp=gaps[0], min_gap_pp=min(gaps), max_gap_pp=max(gaps),
                fixed_gap_pp=baseline)


def run(work):
    for path in (TRACK, FACTS):
        check(sha(work / path) == read_json(ROOT / 'revision/input_hashes.json')[str(path)], path)
    model = Instance.load(work / MODEL)
    designs = read_json(work / H / 'candidate_regions.json')['designs']
    reference = {(x['threshold_kt'], x['split'], x['design_id']): x
                 for x in rows(work / 'results' / DECISIONS) if x['background'] == 'nominal'}
    out = work / 'tables'
    with (out / 'cadence_pooled.csv').open() as f:
        fixed = {(int(x['threshold_kt']), x['cadence']): x for x in csv.DictReader(f)}
    catalogs = dict(schedules(work, model))
    data = [r for d in designs for r in evaluate(model, d, catalogs, reference)]
    check(len(data) == 720, 'number of evaluations')
    report = [select(data, w, c, fixed) for w, c, p in catalogs if p == 'train']
    check(len(report) == 12, 'number of comparisons')
    write_csv(out / 'cadence_reselection_designs.csv', data)
    write_csv(out / 'cadence_reselection.csv', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True,
                        help='Private working directory produced by verify_caribbean.py')
    args = parser.parse_args()
    folder = args.work.resolve()
    if folder.is_relative_to(ROOT):
        parser.error('Use the private directory outside the repository.')
    run(folder)
