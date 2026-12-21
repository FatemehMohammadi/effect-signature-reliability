#!/usr/bin/env python3
"""Bounded, isolated pilot for bidirectional effect compilation.

No topology/design is selected by observed performance. The application is
access_000, first in the independently frozen Bahamas/Jamaica candidate list.
Three deterministic layouts are attempted, including unsuccessful attempts.
100 queries use the declared Cartesian product of background probabilities;
perfect access links stay perfect. Categorical weights and footprints stay
fixed. Conditioning compiles the existing background tree circuit once.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from model import Instance
from branch_effects import BranchBudgetExceeded, compile_branch_effects
from benchmark_families_v2 import branching_two_tree, grid_strip
from tree_engine import solve_tree
from scenario_queries import (with_access_design, prune_relevant, remap_catalog,
                              as_hazard, evaluate_conditioned)

CASES = ('branch_d2', 'branch_d3', 'span12', 'access_pilot', 'access_full')
LAYOUTS = ('minfill_lca', 'minfill_first', 'minfill_root')
RESULT = ROOT / 'results' / 'branching_v3'
CAPS = dict(state_limit=100_000, signature_limit=20_000,
            operation_limit=5_000_000, gate_limit=2_000_000)


def load_case(case):
    physical = None
    if case.startswith('branch_d'):
        model, physical = branching_two_tree(int(case.rsplit('d', 1)[1]))
        return model, physical, None, {'source': 'constructed branching width-two family'}
    if case == 'span12':
        return grid_strip(3, 24, 12), None, None, {'source': 'constructed width-three strip'}
    if case not in ('access_pilot', 'access_full'):
        raise ValueError(case)
    base = Instance.load(ROOT / 'data' / 'realistic_v2' / 'caribbean.json')
    candidates = json.loads((ROOT / 'data' / 'hurdat_v3' / 'candidate_regions.json').read_text())
    design = candidates['designs'][0]
    if design['id'] != 'access_000':
        raise AssertionError('Frozen first design identity changed')
    access = with_access_design(base, design['source_landings'], design['target_landings'])
    model, indices = prune_relevant(access)
    catalogues = json.loads((ROOT / 'data' / 'hurdat_v3' / 'caribbean_catalog.json').read_text())
    scope = 'pilot_catalogs' if case == 'access_pilot' else 'catalogs'
    catalogue = catalogues[scope]['train_34kt_known']
    outcomes = remap_catalog(catalogue, indices)
    return model, None, outcomes, {
        'source': 'TeleGeography service incidences plus HURDAT2 joint exposure proxy',
        'design': design, 'catalogue_scope': scope, 'catalogue': 'train_34kt_known',
        'catalogue_outcomes_original': len(catalogue['outcomes']),
        'catalogue_outcomes_relevant': len(outcomes),
        'catalogue_denominator': catalogue['denominator'],
        'original_edge_indices': indices,
        'model_sha256': hashlib.sha256(json.dumps(model.data, sort_keys=True).encode()).hexdigest()}


def query_vectors(model):
    vectors = []
    for residual, cable, landing in itertools.product(
            [.0001, .0003, .001, .003, .01],
            [.0005, .0015, .005, .015, .05],
            [.0001, .0005, .002, .01]):
        values = {'p:' + edge.id: 1. if edge.id.startswith('__access_') else 1. - residual
                  for edge in model.edges}
        values.update({'q:' + risk: landing if risk.startswith('landing:') else cable
                       for risk in model.risks})
        vectors.append(values)
    return vectors


def source_hashes():
    names = ['src/branch_effects.py', 'src/engine.py', 'src/tree_engine.py',
             'src/model.py', 'src/scenario_queries.py', 'src/benchmark_families_v2.py',
             'experiments/benchmark_branching_v3.py',
             'data/hurdat_v3/caribbean_catalog.json', 'data/hurdat_v3/candidate_regions.json']
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names
            if (ROOT / name).is_file()}


def worker(case, method, repetition, queries=100):
    started = perf_counter()
    print(json.dumps({'stage': 'load'}), flush=True)
    model, physical, outcomes, metadata = load_case(case)
    vectors = query_vectors(model)[:queries]
    started = perf_counter()
    print(json.dumps({'stage': 'compile'}), flush=True)
    if method in LAYOUTS:
        compiled = compile_branch_effects(model,
            hazards=[as_hazard(outcomes)] if outcomes is not None else None,
            physical_decomposition=physical, layout=method, **CAPS)
        evaluate = compiled.evaluate
        stats = compiled.stats
        first = evaluate()
    elif method in ('tree', 'condition_scalar', 'condition_batch'):
        background = solve_tree(model, decomposition=physical, compile=True, state_limit=100_000)
        circuit, roots = background['circuit'], background['roots']
        stats = {k: v for k, v in background.items() if k not in ('circuit', 'roots', 'certificate')}
        if outcomes is None:
            first = [background["reliability"], background["unreliability"]]
            evaluate = lambda parameters=None: circuit.evaluate(
                model.parameters() if parameters is None else parameters, roots)
        else:
            def evaluate(parameters=None):
                value = evaluate_conditioned(circuit, roots, model, outcomes, parameters,
                    scalar=method == 'condition_scalar', batch_size=32)
                return [value['reliability'], value['unreliability']]
            first = evaluate()
    else:
        raise ValueError(method)
    first_seconds = perf_counter() - started
    print(json.dumps({'stage': 'queries', 'first_query_seconds': first_seconds}), flush=True)
    query_start = perf_counter()
    outputs = [evaluate(parameters) for parameters in vectors]
    query_seconds = perf_counter() - query_start
    print(json.dumps({'stage': 'validate'}), flush=True)
    # Numerical comparison is outside reported timed work. One background
    # compilation is reused over all footprints and selected query vectors.
    reference = solve_tree(model, decomposition=physical, compile=True, state_limit=100_000)
    circuit, roots = reference['circuit'], reference['roots']
    checks = [(None, first)]
    if vectors:
        checks += [(vectors[0], outputs[0]), (vectors[-1], outputs[-1])]
    discrepancy = 0.
    for parameters, actual in checks:
        if outcomes is None:
            expected = circuit.evaluate(model.parameters() if parameters is None else parameters, roots)
        else:
            answer = evaluate_conditioned(circuit, roots, model, outcomes, parameters, batch_size=32)
            expected = [answer['reliability'], answer['unreliability']]
        discrepancy = max(discrepancy, *(abs(a-b) for a, b in zip(actual, expected)))
    if discrepancy > 2e-10:
        raise ArithmeticError('Branch/conditioning probability disagreement')
    return {'status': 'ok', 'case': case, 'method': method, 'repetition': repetition,
            'nodes': len(model.nodes), 'edges': len(model.edges), 'binary_causes': len(model.risks),
            'metadata': metadata, 'first_query_seconds': first_seconds,
            'queries': len(vectors), 'query_seconds': query_seconds,
            'first_plus_queries_seconds': first_seconds + query_seconds,
            'base_R': first[0], 'base_U': first[1], 'outputs': outputs,
            'max_validation_absolute_error': discrepancy,
            'max_normalization_error': max(abs(sum(x)-1.) for x in [first] + outputs),
            'stats': stats, 'source_hashes': source_hashes()}


def summarize(directory=RESULT):
    rows = [json.loads(path.read_text()) for path in sorted((directory / 'raw').glob('*.json'))]
    groups = defaultdict(list)
    for row in rows:
        groups[(row['case'], row['method'])].append(row)
    result = {'attempts': len(rows), 'status_counts': dict(Counter(r['status'] for r in rows)),
              'groups': [], 'scope': 'Bounded first-frozen-design pilot; no performance-based case selection.'}
    for (case, method), values in sorted(groups.items()):
        successes = [x for x in values if x['status'] == 'ok']
        entry = {'case': case, 'method': method, 'attempts': len(values),
                 'statuses': dict(Counter(x['status'] for x in values))}
        if successes:
            for field in ('first_query_seconds', 'query_seconds', 'first_plus_queries_seconds'):
                entry[field] = statistics.median(x[field] for x in successes)
            entry.update({'queries': successes[0]['queries'], 'base_R': successes[0]['base_R'],
                          'base_U': successes[0]['base_U'], 'stats': successes[0]['stats'],
                          'max_validation_absolute_error': max(x['max_validation_absolute_error'] for x in successes)})
        else:
            entry['failures'] = [{k: x.get(k) for k in ('phase', 'quantity', 'observed', 'limit', 'last_stage')}
                                 for x in values]
        result['groups'].append(entry)
    (directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--method', choices=(*LAYOUTS, 'tree', 'condition_scalar', 'condition_batch'))
    parser.add_argument('--repetition', type=int, default=0)
    parser.add_argument('--queries', type=int, default=100)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=30.)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--output-dir', default='results/reproduction_runs/branching_v3',
                        help='Fresh output directory (original recorded results are never overwritten)')
    args = parser.parse_args()
    if args.worker:
        start = perf_counter()
        try:
            row = worker(args.case, args.method, args.repetition, args.queries)
        except BranchBudgetExceeded as error:
            row = {'status': 'budget', 'phase': error.phase, 'quantity': error.quantity,
                   'observed': error.observed, 'limit': error.limit, 'stats': error.stats,
                   'error': str(error), 'elapsed_seconds': perf_counter() - start}
        except Exception as error:
            row = {'status': 'error', 'error': repr(error), 'traceback': traceback.format_exc(),
                   'elapsed_seconds': perf_counter() - start}
        row.update({'case': args.case, 'method': args.method, 'repetition': args.repetition,
                    'source_hashes': source_hashes()})
        print(json.dumps(row), flush=True)
        return
    output_dir = ROOT / args.output_dir
    if not output_dir.resolve().is_relative_to((ROOT / 'results').resolve()):
        raise ValueError('output-dir must be inside results/')
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        result = summarize(directory=output_dir)
        print(json.dumps({k: result[k] for k in ('attempts', 'status_counts')}))
        return
    import networkx
    (output_dir / 'raw').mkdir(exist_ok=True)
    environment = {'python': sys.version, 'platform': platform.platform(),
        'networkx': networkx.__version__, 'budgets': CAPS, 'worker_timeout_seconds': args.timeout,
        'queries': args.queries, 'repetitions': args.repetitions,
        'case_rule': 'Three fixed constructed families and first frozen access design.',
        'timing_rule': 'Sequential isolated subprocesses, no source loading or validation in reported first/query times.',
        'source_hashes': source_hashes()}
    (output_dir / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    for case in args.cases:
        methods = [args.method] if args.method else list(LAYOUTS) + ([] if case.startswith('access_') else ['tree'])
        for method in methods:
            for repetition in range(args.repetitions):
                path = output_dir / 'raw' / f'{case}_{method}_{repetition}.json'
                if path.exists():
                    raise FileExistsError('Refusing to overwrite recorded attempt: ' + str(path))
                cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--case', case,
                       '--method', method, '--repetition', str(repetition), '--queries', str(args.queries)]
                start = perf_counter()
                try:
                    done = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                                          cwd=ROOT, env=os.environ.copy())
                    messages = [json.loads(line) for line in done.stdout.splitlines() if line.startswith('{')]
                    row = messages[-1] if messages and 'status' in messages[-1] else {
                        'status': 'error', 'returncode': done.returncode,
                        'stdout': done.stdout, 'stderr': done.stderr}
                except subprocess.TimeoutExpired as error:
                    output = error.stdout or ''
                    if isinstance(output, bytes):
                        output = output.decode(errors='replace')
                    messages = [json.loads(line) for line in output.splitlines() if line.startswith('{')]
                    row = {'status': 'timeout', 'worker_timeout_seconds': args.timeout,
                           'last_stage': messages[-1] if messages else None}
                row.update({'case': case, 'method': method, 'repetition': repetition,
                            'worker_seconds': perf_counter() - start})
                path.write_text(json.dumps(row, indent=2) + '\n')
                print(json.dumps({k: row[k] for k in ('case', 'method', 'repetition', 'status', 'worker_seconds')}), flush=True)
    result = summarize(directory=output_dir)
    print(json.dumps({k: result[k] for k in ('attempts', 'status_counts')}))


if __name__ == '__main__':
    main()
