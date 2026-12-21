#!/usr/bin/env python3
"""Check the 34 kt re-selections and the 50 and 64 kt pairs reported in Table 3.

Run in the private working directory after the fixed-design calculations.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
TABLES = ROOT / "tables"
RATE_FIELDS = ('edge_residual_failure', 'cable_wide_failure', 'landing_wide_failure')
SPLITS = ('train', 'heldout')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from run_hurdat_pilot_v3 import choose_with_ties, parameters
from scenario_queries import (evaluate_conditioned, independent_landing_weather_parameters,
                              prune_relevant, remap_catalog, with_access_design)
from tree_engine import solve_tree
from model import Instance


def check(ok, label):
    if not ok:
        raise ValueError(f'Check failed for {label}')


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def load_inputs(folder):
    data = folder / 'data/hurdat_v3'
    model = Instance.load(folder / 'data/realistic_v2/caribbean.json')
    designs = {d['id']: d for d in read(data / 'candidate_regions.json')['designs']}
    check(len(designs) == 30, 'candidate count')
    return data, model, designs


def reduced(model, design):
    return prune_relevant(with_access_design(
        model, design['source_landings'], design['target_landings']))


def outcomes(data, model, designs, rates):
    from audit_vulnerability import settings_for_partition

    cats = read(data / 'caribbean_catalog.json')['catalogs']
    rows = []
    for name, design in sorted(designs.items()):
        inst, keep = reduced(model, design)
        solution = solve_tree(inst, compile=True, state_limit=100000)
        circuit, roots = solution['circuit'], solution['roots']
        masks = {s: remap_catalog(cats[f'{s}_34kt_known'], keep) for s in SPLITS}
        for setting, values in rates.items():
            row = dict(setting=setting, design_id=name)
            base = parameters(inst, values)
            for s in SPLITS:
                row[s + '_joint_U'] = float(evaluate_conditioned(
                    circuit, roots, inst, masks[s], base)['unreliability'])
                iw = independent_landing_weather_parameters(inst, masks[s], base)
                # Cross-check marginals from edge masks against exposed landing counts.
                _, other = settings_for_partition(inst, designs, base, 1., cats[f'{s}_34kt_known'])
                check(max(abs(other[k] - v) for k, v in iw.items()) < 1e-14, 'site marginals')
                row[s + '_iw_U'] = float(circuit.evaluate(iw, roots)[1])
            rows.append(row)
    return rows


def reselect(rows, fixed, rates, original):
    archive = [json.loads(line) for line in (RESULTS / 'hurdat_v3_decisions.jsonl').read_text().splitlines()]
    nominal = {(r['design_id'], r['split']): r for r in archive
               if r['background'] == 'nominal' and r['threshold_kt'] == 34}
    ids = {d for d, s in nominal}
    check(len(ids) == 30 and len(rows) == 30 * len(rates) == 210, 'design rows')
    errors, summary = [], []
    for setting, values in rates.items():
        scores = {r['design_id']: {k: float(v) for k, v in r.items() if k.endswith('_U')}
                  for r in rows if r['setting'] == setting}
        check(scores.keys() == ids, setting)
        check(all(0 <= v <= 1 for row in scores.values() for v in row.values()), 'outage bounds')
        j, jt = choose_with_ties(scores, 'train_joint_U')
        i, it = choose_with_ties(scores, 'train_iw_U')
        result = dict(setting=setting, **dict(zip(RATE_FIELDS, values)), selected_joint=j,
                      selected_iw=i, ties_joint=len(jt), ties_iw=len(it))
        for s in SPLITS:
            if setting == 'nominal':
                check((j, i) == original, "nominal design choices")
                for d in ids:
                    ref = nominal[d, s]
                    errors.append(abs(scores[d][s + '_joint_U'] - ref['unreliability']))
                    errors.append(abs(scores[d][s + '_iw_U'] - ref['independent_weather_unreliability']))
            for d, field in zip(original, ('u_fixed_joint', 'u_fixed_iw')):
                errors.append(abs(scores[d][s + '_joint_U'] - float(fixed[setting, s][field])))
            result[s + '_gap_pp'] = 100 * (scores[i][s + '_joint_U'] - scores[j][s + '_joint_U'])
        summary.append(result)
    check(len(errors) == 148 and max(errors) < 1e-13, 'nominal and fixed-design probabilities')
    print(f'{len(errors)} probability comparisons, maximum difference {max(errors):.3g}')
    return summary


def profile(inst, swap):
    """Relabel sites and their background causes, preserving parallel edges."""
    causes = {'landing:' + x[2:]: 'landing:' + y[2:] for x, y in swap.items()}
    probabilities = sorted((causes.get(k, k), q) for k, q in inst.q.items())
    edges = []
    for e in inst.edges:
        ends = sorted((swap.get(e.u, e.u), swap.get(e.v, e.v)))
        edges.append((ends, e.p, sorted(causes.get(r, r) for r in e.risks)))
    return inst.s, inst.t, probabilities, sorted(edges)


def outage(inst, keep, disabled):
    solution = solve_tree(inst, compile=True)
    inputs = inst.parameters()
    for e, original in zip(inst.edges, keep, strict=True):
        if original in disabled:
            inputs['p:' + e.id] = 0.
    return solution['circuit'].evaluate(inputs, solution['roots'])[1]


def symmetry(data, model, designs, pairs):
    from hurdat_scenarios import disabled_edges, landing_edge_indices, parse_hurdat2, record_exposure

    footprints = read(data / 'footprints.json')
    index = landing_edge_indices(model.data)
    with gzip.open(data / 'timestamps.jsonl.gz', 'rt') as f:
        slots = [r for r in map(json.loads, f) if r['split'] == 'heldout']
    check(len(slots) == len({s['time_utc'] for s in slots}) == 5856, 'held-out slots')
    records, _ = parse_hurdat2((data / 'source/hurdat2-1851-2025-092326.txt').read_text())
    rows = []
    for t, pair in pairs.items():
        j, i = pair['joint_design'], pair['independent_weather_design']
        a, b = designs[j], designs[i]
        check(set(a['target_landings']) == set(b['target_landings']), 'shared target')
        x, = set(a['source_landings']) - set(b['source_landings'])
        y, = set(b['source_landings']) - set(a['source_landings'])
        m, n = reduced(model, a), reduced(model, b)
        check(profile(m[0], {x: y, y: x}) == profile(n[0], {}), 'preservation of the background law')
        x_count = y_count = 0
        exceptions = []
        for slot in slots:
            fp = footprints[slot['thresholds'][str(t)]['known']]
            sites = set(fp['exposed_landings'])
            mask = set(fp['disabled_edges'])
            check(mask == set(disabled_edges(sites, index)), 'complete landing footprints')
            x_count += x in sites
            y_count += y in sites
            if (x in sites) != (y in sites):
                when = slot['time_utc']
                local = {r.name: record_exposure(r, model.positions)[t][0] for r in records
                         if r.time.isoformat() == when and r.storm_id in slot['storm_ids']}
                check(set().union(*local.values()) == sites, 'storm footprint')
                storm, = [name for name, hit in local.items() if x in hit or y in hit]
                exceptions.append((when, storm, outage(*m, mask), outage(*n, mask)))
        check(len(exceptions) <= 1, 'number of exceptional slots')
        when, storm, u, v = exceptions[0] if exceptions else ('', '', '', '')
        gap = 100 * (v - u) / len(slots) if exceptions else 0.
        rows.append(dict(threshold_kt=t, joint_design=j, iw_design=i, slots=len(slots),
                         joint_only_site_exposed=x_count, iw_only_site_exposed=y_count, asymmetric_slots=len(exceptions),
                         exception_utc=when, storm=storm, joint_u_at_exception=u,
                         iw_u_at_exception=v, heldout_gap_pp=gap))
    return rows


def verify_pairs(rows, pairs):
    check(len(rows) == 2 and {int(r['threshold_kt']) for r in rows} == {50, 64}, 'thresholds')
    for r in rows:
        t = int(r['threshold_kt'])
        pair = pairs[t]
        check((r['joint_design'], r['iw_design']) ==
              (pair['joint_design'], pair['independent_weather_design']), 'reported pair')
        n = int(r['slots'])
        check(n == int(pair['slots']) == 5856, 'held-out count')
        gap = 0.
        if r['asymmetric_slots']:
            check(r['storm'] and r['exception_utc'], 'missing exception record')
            gap = 100 * (float(r['iw_u_at_exception']) - float(r['joint_u_at_exception'])) / n
        check(abs(gap - float(r['heldout_gap_pp'])) < 1e-13 and
              abs(gap - float(pair['gap_pp'])) < 1e-13, 'pooled gap')


def main():
    fixed = {(r['setting'], r['split']): r
             for r in read_csv(TABLES / 'background_fixed_designs_one_at_a_time.csv')}
    rates = {name: tuple(float(row[k]) for k in RATE_FIELDS)
             for (name, split), row in fixed.items() if split == 'train'}
    pairs = {int(r['threshold_kt']): r for r in read_csv(TABLES / 'original_model_fixed_design_summary.csv')
             if r['split'] == 'heldout'}
    base = pairs.pop(34)
    original = base['joint_design'], base['independent_weather_design']
    data = load_inputs(ROOT)
    high = symmetry(*data, pairs)
    verify_pairs(high, pairs)
    scores = outcomes(*data, rates)
    selected = reselect(scores, fixed, rates, original)
    write_csv(TABLES / 'background_34kt_all_designs.csv', scores)
    write_csv(TABLES / 'background_34kt_reselected.csv', selected)
    write_csv(TABLES / 'heldout_threshold_symmetry.csv', high)
    print('Checked 30 designs under seven rate settings and both higher-threshold gaps.')


if __name__ == '__main__':
    main()
