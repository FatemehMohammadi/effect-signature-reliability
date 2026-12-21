#!/usr/bin/env python3
"""Compare span-12 circuits on the original and a distinct-vector workload."""
import argparse
import csv
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

METHODS = ('assignment', 'effects_lca')
SWEEPS = ('original', 'distinct')
GRAPH = 'data/span12/grid_h3_c24_span12.json'
SOURCES = ['src/' + s + '.py' for s in
           ('model', 'engine', 'tree_engine', 'branch_effects', 'benchmark_families_v2')]


def inputs(repo, sweep):
    from benchmark_families_v2 import grid_strip
    from model import Instance
    model = Instance.load(repo / GRAPH)
    reference = grid_strip(3, 24, 12)
    if (model.edges != reference.edges or model.parameters() != reference.parameters()
            or (model.nodes, model.s, model.t) != (reference.nodes, reference.s, reference.t)):
        raise ValueError('Grid differs from its generator')
    nominal = model.parameters()
    if sweep == 'original':
        # The grid has no landing risks. Each of the 25 pairs occurred four times.
        rates = [(1.0 - e, q) for e, q in itertools.product(
            (.0001, .0003, .001, .003, .01), (.0005, .0015, .005, .015, .05))
                 for _ in range(4)]
    else:
        # The scale factors used in the public exact-solver comparison.
        scales = (.10, .20, .35, .50, .70, 1., 1.50, 2., 3., 5.)
        rates = [(1 - a * (1 - .995), b * .005) for a, b in itertools.product(scales, repeat=2)]
    queries = [{key: p if key.startswith('p:') else q for key in nominal} for p, q in rates]
    if (len(nominal) != 140 or len(queries) != 100
            or len(set(rates)) != (25 if sweep == 'original' else 100)
            or not all(0 <= x <= 1 for v in [nominal] + queries for x in v.values())):
        raise ValueError('Invalid workload')
    return model, nominal, queries


def measure(repo, sweep, method):
    from branch_effects import compile_branch_effects
    from tree_engine import solve_tree
    model, nominal, queries = inputs(repo, sweep)
    start = perf_counter()
    if method == 'assignment':
        compiled = solve_tree(model, parameters=nominal, compile=True, state_limit=100000)
        circuit, roots = compiled['circuit'], compiled['roots']
        first = [compiled['reliability'], compiled['unreliability']]
        stats = compiled
    else:
        compiled = compile_branch_effects(model, layout='minfill_lca')
        circuit, roots = compiled.circuit, compiled.roots
        first = circuit.evaluate(nominal, roots)
        stats = compiled.stats
    split = perf_counter()
    answers = [circuit.evaluate(values, roots) for values in queries]
    finish = perf_counter()
    pairs = [first] + answers
    if len(pairs) != 101 or any(len(v) != 2 or abs(sum(v) - 1) > 1e-12
            or not all(math.isfinite(x) and 0 <= x <= 1 for x in v) for v in pairs):
        raise ArithmeticError('Invalid reliability or outage')
    return dict(method=method, sweep=sweep, first_s=split-start, updates_s=finish-split,
                total_s=finish-start, peak_states=stats['peak_states'], gates=len(circuit.ops),
                query_sha256=sha256(json.dumps([nominal]+queries, sort_keys=True).encode()).hexdigest(),
                cpu_affinity=sorted(os.sched_getaffinity(0)), answers=pairs)


def summarize(rows, out, pairs):
    reports = []
    for sweep in SWEEPS:
        group = [r for r in rows if r['sweep'] == sweep]
        if (len(group) != 2*pairs or len({r['query_sha256'] for r in group}) != 1
                or len({tuple(r['cpu_affinity']) for r in group}) != 1):
            raise ValueError('Unmatched trials')
        base = group[0]['answers']
        error = max(abs(a-b) for r in group for xs, ys in zip(base, r['answers'], strict=True)
                    for a, b in zip(xs, ys, strict=True))
        if error > 1e-12:
            raise ArithmeticError('Inconsistent outputs')
        for method in METHODS:
            records = [r for r in group if r['method'] == method]
            if len(records) != pairs or len({(r['peak_states'],r['gates']) for r in records}) != 1:
                raise ValueError('Inconsistent trial counts or sizes')
            report = dict(sweep=sweep, method=method, trials=pairs,
                          peak_states=records[0]['peak_states'], gates=records[0]['gates'],
                          max_abs_error=error)
            for metric in ('first_s', 'total_s'):
                values = [r[metric] for r in records]
                for label, func in [('median', statistics.median), ('min', min), ('max', max)]:
                    report[label+'_'+metric] = func(values)
            reports.append(report)
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=reports[0])
        writer.writeheader()
        writer.writerows(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pairs', type=int, default=6)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--worker', choices=METHODS)
    parser.add_argument('--sweep', choices=SWEEPS)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo/'src'))
    if args.worker:
        os.sched_setaffinity(0, {args.cpu})
        print(json.dumps(measure(repo, args.sweep, args.worker)))
        return
    if not args.out or args.pairs < 2 or args.pairs % 2:
        parser.error('Choose a fresh --out directory and an even number of pairs.')
    import networkx
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    controls = dict(PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                    MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    metadata = dict(platform=platform.platform(), python=sys.version, networkx=networkx.__version__,
                    cpu=args.cpu, pairs_per_sweep=args.pairs, environment=controls, clock='perf_counter',
                    sha256={k:sha256((repo/k).read_bytes()).hexdigest() for k in SOURCES + [GRAPH]})
    metadata['sha256']['revision/benchmark_span12.py'] = sha256(Path(__file__).read_bytes()).hexdigest()
    if Path('/proc/cpuinfo').exists():
        metadata['cpu_model'] = next((s.split(':',1)[1].strip() for s in
                                      Path('/proc/cpuinfo').read_text().splitlines()
                                      if s.startswith('model name')), None)
    (out/'environment.json').write_text(json.dumps(metadata, indent=2)+'\n')
    rows = []
    for i in range(args.pairs):
        for sweep in (SWEEPS if i % 2 == 0 else SWEEPS[::-1]):
            for method in (METHODS if i % 2 == 0 else METHODS[::-1]):
                cmd = [sys.executable, __file__, '--repo', str(repo), '--cpu', str(args.cpu),
                       '--worker', method, '--sweep', sweep]
                result = json.loads(subprocess.check_output(cmd, env={**os.environ, **controls}))
                result.update(pair=i+1, order=len(rows)+1)
                rows.append(result)
                with (out/'trials.jsonl').open('a') as f:
                    f.write(json.dumps(result)+'\n')
                print(i+1, sweep, method, result['first_s'], result['total_s'], flush=True)
    summarize(rows, out, args.pairs)


if __name__ == '__main__':
    main()
