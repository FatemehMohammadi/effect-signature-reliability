#!/usr/bin/env python3
"""Frozen Bahamas--Jamaica redundancy study and strong conditioning baseline.

Run from repository root with PYTHONPATH=src.
Outputs preserve every design and every predeclared threshold/background case.
No catalogue was selected because it yielded a favorable decision or timing.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
import platform
from pathlib import Path
from time import perf_counter

from model import Instance
from tree_engine import solve_tree
from realistic_cases import great_circle
from scenario_queries import (with_access_design, prune_relevant, remap_catalog,
    evaluate_conditioned, independent_surrogate, independent_parameters,
    independent_landing_weather_parameters)

ROOT = Path(__file__).resolve().parents[1]
BACKGROUND = {
    'low': (.0001, .0005, .0001),
    'nominal': (.001, .005, .001),
    'high': (.01, .05, .01),
}
TIE_TOLERANCE = 1e-12


def choose_with_ties(rows, field):
    """Lexicographic choice within an absolute objective tolerance; retain set."""
    best = min(row[field] for row in rows.values())
    tied = sorted(key for key, row in rows.items() if row[field] - best <= TIE_TOLERANCE)
    return tied[0], tied


def parameters(instance, rates):
    edge_failure, cable_failure, landing_failure = rates
    values = instance.parameters()
    for edge in instance.edges:
        values['p:' + edge.id] = 1.0 if edge.id.startswith('__access_') else 1.0 - edge_failure
    for risk in instance.risks:
        values['q:' + risk] = cable_failure if risk.startswith('cable:') else landing_failure
    return values


def inputs():
    base = Instance.load(ROOT / 'data/realistic_v2/caribbean.json')
    catalog = json.loads((ROOT / 'data/hurdat_v3/caribbean_catalog.json').read_text())
    candidates = json.loads((ROOT / 'data/hurdat_v3/candidate_regions.json').read_text())
    return base, catalog, candidates


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def decisions():
    base, catalog, candidates = inputs()
    out = ROOT / 'results'
    rows, model_rows = [], []
    raw = out / 'hurdat_v3_decisions.jsonl'
    started = perf_counter()
    with raw.open('w') as handle:
        for design in candidates['designs']:
            design_start = perf_counter()
            instance, mapping = prune_relevant(with_access_design(
                base, design['source_landings'], design['target_landings']))
            compiled = solve_tree(instance, compile=True, state_limit=100000)
            surrogate = solve_tree(independent_surrogate(instance), compile=True, state_limit=100000)
            stats = {k: v for k, v in compiled.items() if k not in ('circuit', 'roots', 'certificate')}
            model_rows.append({'design_id': design['id'], 'nodes': len(instance.nodes),
                'edges': len(instance.edges), 'risks': len(instance.risks), **stats,
                'independent_compile_seconds': surrogate['seconds']})
            for threshold in (34, 50, 64):
                for split in ('train', 'heldout'):
                    # Bounds coincide on these retained landings. Verify, never assume.
                    known = catalog['catalogs'][f'{split}_{threshold}kt_known']
                    possible = catalog['catalogs'][f'{split}_{threshold}kt_possible']
                    outcomes = remap_catalog(known, mapping)
                    upper = remap_catalog(possible, mapping)
                    if outcomes != upper:
                        raise ValueError('Known/possible exposure differ: evaluate both bounds explicitly')
                    for background, rates in BACKGROUND.items():
                        values = parameters(instance, rates)
                        result = evaluate_conditioned(compiled['circuit'], compiled['roots'],
                            instance, outcomes, values, batch_size=32)
                        independent_r, independent_u = surrogate['circuit'].evaluate(
                            independent_parameters(instance, outcomes, values), surrogate['roots'])
                        weather_r, weather_u = compiled['circuit'].evaluate(
                            independent_landing_weather_parameters(instance, outcomes, values), compiled['roots'])
                        row = {'design_id': design['id'], 'threshold_kt': threshold,
                               'split': split, 'background': background, 'rates': rates,
                               'catalog_count': known['denominator'],
                               'original_footprints': len(known['outcomes']),
                               **result, 'independent_reliability': independent_r,
                               'independent_unreliability': independent_u,
                               'independent_weather_reliability': weather_r,
                               'independent_weather_unreliability': weather_u}
                        rows.append(row)
                        handle.write(json.dumps(row, sort_keys=True) + '\n'); handle.flush()
            print(json.dumps({'design': design['id'], 'seconds': perf_counter() - design_start,
                              'edges': len(instance.edges), 'gates': len(compiled['circuit'].ops)}), flush=True)
    design_map = {d['id']: d for d in candidates['designs']}
    geographic = {}
    for design in candidates['designs']:
        a, b = design['source_landings']; c, d = design['target_landings']
        geographic[design['id']] = (great_circle(base.positions[a], base.positions[b])
                                   + great_circle(base.positions[c], base.positions[d]))
    geographic_choice = min(geographic, key=lambda x: (-geographic[x], x))
    comparisons = []
    for threshold, background in itertools.product((34, 50, 64), BACKGROUND):
        train = {r['design_id']: r for r in rows if r['threshold_kt'] == threshold
                 and r['background'] == background and r['split'] == 'train'}
        heldout = {r['design_id']: r for r in rows if r['threshold_kt'] == threshold
                   and r['background'] == background and r['split'] == 'heldout'}
        true_order = sorted(train, key=lambda x: (train[x]['unreliability'], x))
        true_choice, true_ties = choose_with_ties(train, 'unreliability')
        independent_choice, independent_ties = choose_with_ties(train, 'independent_unreliability')
        weather_choice, weather_ties = choose_with_ties(train, 'independent_weather_unreliability')
        heldout_best = min(heldout, key=lambda x: (heldout[x]['unreliability'], x))
        best_u = train[true_order[0]]['unreliability']
        best_test_u = heldout[heldout_best]['unreliability']
        selected = {}
        for rule, choice, ties in (('joint', true_choice, true_ties),
                             ('independent', independent_choice, independent_ties),
                             ('independent_weather', weather_choice, weather_ties),
                             ('geographic', geographic_choice, [geographic_choice])):
            train_u = train[choice]['unreliability']
            test_u = heldout[choice]['unreliability']
            selected[rule] = {'design_id': choice, **design_map[choice],
                'objective_near_optimal_designs': ties,
                'train_joint_U_range_across_objective_ties': [min(train[x]['unreliability'] for x in ties),
                                                            max(train[x]['unreliability'] for x in ties)],
                'heldout_joint_U_range_across_objective_ties': [min(heldout[x]['unreliability'] for x in ties),
                                                              max(heldout[x]['unreliability'] for x in ties)],
                'train_joint_U': train_u, 'heldout_joint_U': test_u,
                'train_absolute_regret': train_u - best_u,
                'train_relative_regret': (train_u - best_u) / best_u if best_u > TIE_TOLERANCE else None,
                'heldout_oracle_gap': test_u - best_test_u,
                'heldout_relative_oracle_gap': (test_u - best_test_u) / best_test_u
                    if best_test_u > TIE_TOLERANCE else None}
        comparisons.append({'threshold_kt': threshold, 'background': background,
            'selected': selected, 'train_best_U': best_u,
            'train_runner_up_gap': train[true_order[1]]['unreliability'] - best_u,
            'train_near_optimal_count': sum(r['unreliability'] - best_u <= TIE_TOLERANCE for r in train.values()),
            'heldout_oracle_design': heldout_best, 'heldout_oracle_U': best_test_u,
            'independent_disagrees_beyond_tolerance': train[independent_choice]['unreliability'] - best_u > TIE_TOLERANCE})
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'decision_rule': candidates['rule'], 'background_probabilities': BACKGROUND,
        'assumptions': ['Snapshot probabilities are hypothetical and not annualized.',
            'Historical weather footprints are replayed on current service memberships.',
            'Every active storm at a timestamp is combined into one categorical outcome.',
            'Background primitives are independent of the categorical weather factor.',
            'A threshold exceedance forces all retained incidences of that landing off.',
            'Perfect external access links; all actual landing and cable causes remain active.',
            'Thirty designs have equal cardinality, not measured equal financial cost.',
            'Known/possible radius bounds coincide on retained locations; no missing value is silently zeroed.'],
        'designs': len(candidates['designs']), 'evaluations': len(rows),
        'train_years': list(range(2004, 2018)), 'heldout_years': list(range(2018, 2026)),
        'tie_tolerance': TIE_TOLERANCE,
        'tie_rule': 'Lexicographic design ID within absolute objective tolerance; all tied-design true-outcome ranges reported.',
        'geographic_rule': 'Maximum sum of within-region great-circle separations',
        'geographic_choice': geographic_choice, 'comparisons': comparisons, 'models': model_rows,
        'max_R_plus_U_error': max(abs(r['reliability'] + r['unreliability'] - 1) for r in rows),
        'elapsed_seconds': perf_counter() - started,
        'source_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/'data/hurdat_v3/caribbean_catalog.json',
                      ROOT/'data/hurdat_v3/candidate_regions.json',
                      ROOT/'src/scenario_queries.py', Path(__file__)]},
        'python': platform.python_version()}
    write_json(out / 'hurdat_v3_decision_summary.json', summary)
    print(json.dumps({'completed_evaluations': len(rows), 'elapsed_seconds': summary['elapsed_seconds']}), flush=True)


def benchmark():
    base, catalog, candidates = inputs()
    design = candidates['designs'][0]
    instance, mapping = prune_relevant(with_access_design(base, design['source_landings'], design['target_landings']))
    rows = []
    for repetition in range(3):
        for label, family in (('pilot_2004', 'pilot_catalogs'), ('full_train', 'catalogs')):
            outcomes = remap_catalog(catalog[family]['train_34kt_known'], mapping)
            # Keep the constructor cold and charge its full work for either evaluator.
            for scalar in ((True, False) if repetition % 2 == 0 else (False, True)):
                compiled = solve_tree(instance, compile=True, state_limit=100000)
                first = evaluate_conditioned(compiled['circuit'], compiled['roots'], instance,
                    outcomes, batch_size=32, scalar=scalar, return_values=True)
                workload_start = perf_counter()
                checksum = 0.0
                for rates in itertools.product([.0001, .0003, .001, .003, .01],
                                               [.0005, .0015, .005, .015, .05],
                                               [.0001, .0005, .002, .01]):
                    result = evaluate_conditioned(compiled['circuit'], compiled['roots'],
                        instance, outcomes, parameters(instance, rates), batch_size=32, scalar=scalar)
                    checksum += result['unreliability']
                query_seconds = perf_counter() - workload_start
                # Explicitly include the much cheaper, distinct weight-only workload.
                cached_start = perf_counter()
                cached_checksum = 0.0
                for shift in range(100):
                    counts = [int(x.get('count', 1)) + ((i + shift) % 3) for i, x in enumerate(outcomes)]
                    total = sum(counts)
                    cached_checksum += sum(c / total * u for c, u in zip(counts, first['conditional_U']))
                cached_seconds = perf_counter() - cached_start
                row = {'repetition': repetition, 'catalog': label, 'method': 'condition_scalar' if scalar else 'condition_batch32',
                    'design_id': design['id'], 'nodes': len(instance.nodes), 'edges': len(instance.edges),
                    'footprints': len(outcomes), 'compile_seconds': compiled['seconds'],
                    'evaluation_seconds': first['evaluation_seconds'],
                    'first_total_seconds': compiled['seconds'] + first['evaluation_seconds'],
                    'queries_100_seconds': query_seconds,
                    'total_100_seconds': compiled['seconds'] + query_seconds,
                    'weights_only_100_after_cache_seconds': cached_seconds,
                    'query_checksum_U': checksum, 'weight_only_checksum_U': cached_checksum,
                    'reliability': first['reliability'], 'unreliability': first['unreliability'],
                    'gates': compiled['circuit_gates'], 'peak_states': compiled['peak_states'],
                    'physical_bag_max': compiled['physical_bag_max'], 'risk_interface_max': compiled['risk_interface_max']}
                rows.append(row); print(json.dumps(row), flush=True)
    write_json(ROOT / 'results/hurdat_v3_conditioning_benchmark.json',
               {'protocol': 'Three sequential repetitions with rotated evaluator order; constructors charged; fixed first design; input loading/access/pruning shared and excluded from per-method totals; binary64.',
                'rows': rows, 'python': platform.python_version()})


def stability():
    """Leave one whole training season out; preserve time dependence within years.

    This sensitivity analysis was added after viewing the original rankings to
    investigate small winning margins. It is not a pre-registered prediction
    trial and provides no confidence interval from independent timestamps.
    """
    base, catalog, candidates = inputs()
    footprints = json.loads((ROOT / 'data/hurdat_v3/footprints.json').read_text())
    year_counts = {(threshold, year): Counter() for threshold in (34, 50, 64)
                   for year in range(2004, 2018)}
    with gzip.open(ROOT / 'data/hurdat_v3/timestamps.jsonl.gz', 'rt') as handle:
        for line in handle:
            row = json.loads(line)
            if row['split'] != 'train':
                continue
            for threshold in (34, 50, 64):
                year_counts[(threshold, row['season'])][row['thresholds'][str(threshold)]['known']] += 1
    rows = []
    for design in candidates['designs']:
        instance, mapping = prune_relevant(with_access_design(base, design['source_landings'], design['target_landings']))
        inverse = {old: new for new, old in enumerate(mapping)}
        compiled = solve_tree(instance, compile=True, state_limit=100000)
        surrogate = solve_tree(independent_surrogate(instance), compile=True, state_limit=100000)
        values = parameters(instance, BACKGROUND['nominal'])
        for threshold in (34, 50, 64):
            outcomes = remap_catalog(catalog['catalogs'][f'train_{threshold}kt_known'], mapping)
            cached = evaluate_conditioned(compiled['circuit'], compiled['roots'], instance,
                outcomes, values, return_values=True)
            for omitted in range(2004, 2018):
                removed = Counter()
                for fid, count in year_counts[(threshold, omitted)].items():
                    signature = tuple(sorted(inverse[e] for e in footprints[fid]['disabled_edges'] if e in inverse))
                    removed[signature] += count
                denominator = 10248 - 732
                altered = [{'edges': x['edges'], 'count': x['count'] - removed[tuple(x['edges'])],
                    'probability': Fraction(x['count'] - removed[tuple(x['edges'])], denominator)} for x in outcomes]
                assert sum(x['count'] for x in altered) == denominator
                joint_u = sum(float(x['probability']) * u for x, u in zip(altered, cached['conditional_U']))
                _, independent_u = surrogate['circuit'].evaluate(
                    independent_parameters(instance, altered, values), surrogate['roots'])
                _, weather_u = compiled['circuit'].evaluate(
                    independent_landing_weather_parameters(instance, altered, values), compiled['roots'])
                rows.append({'design_id': design['id'], 'threshold_kt': threshold,
                    'omitted_year': omitted, 'joint_U': joint_u, 'independent_U': independent_u,
                    'independent_weather_U': weather_u})
    selections = []
    for threshold, omitted in itertools.product((34, 50, 64), range(2004, 2018)):
        selected_rows = [r for r in rows if r['threshold_kt'] == threshold and r['omitted_year'] == omitted]
        indexed = {r['design_id']: r for r in selected_rows}
        joint = indexed[choose_with_ties(indexed, 'joint_U')[0]]
        independent = indexed[choose_with_ties(indexed, 'independent_U')[0]]
        weather = indexed[choose_with_ties(indexed, 'independent_weather_U')[0]]
        selections.append({'threshold_kt': threshold, 'omitted_year': omitted,
            'joint_choice': joint['design_id'], 'independent_choice': independent['design_id'],
            'independent_weather_choice': weather['design_id'],
            'independent_weather_absolute_regret': weather['joint_U'] - joint['joint_U'],
            'independent_weather_relative_regret': (weather['joint_U'] - joint['joint_U']) / joint['joint_U'],
            'best_U': joint['joint_U'], 'independent_choice_joint_U': independent['joint_U'],
            'absolute_regret': independent['joint_U'] - joint['joint_U'],
            'relative_regret': (independent['joint_U'] - joint['joint_U']) / joint['joint_U']})
    write_json(ROOT / 'results/hurdat_v3_season_stability.json', {
        'protocol': 'Post hoc sensitivity: omit one complete 2004--2017 training season; nominal background; reuse cached conditional outcomes. No independent-timestamp uncertainty claim.',
        'rows': rows, 'selections': selections,
        'joint_choice_counts': {str(t): dict(Counter(x['joint_choice'] for x in selections if x['threshold_kt'] == t)) for t in (34, 50, 64)},
        'independent_weather_choice_counts': {str(t): dict(Counter(x['independent_weather_choice'] for x in selections if x['threshold_kt'] == t)) for t in (34, 50, 64)},
        'independent_choice_counts': {str(t): dict(Counter(x['independent_choice'] for x in selections if x['threshold_kt'] == t)) for t in (34, 50, 64)}})
    print(json.dumps({'season_omissions': len(selections), 'design_evaluations': len(rows)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['decisions', 'benchmark', 'stability'], default='decisions', nargs='?')
    args = parser.parse_args()
    {'decisions': decisions, 'benchmark': benchmark, 'stability': stability}[args.mode]()
