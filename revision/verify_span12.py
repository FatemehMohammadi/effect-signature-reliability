#!/usr/bin/env python3
"""Check the archived trials and optionally count calls in an untimed replay."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from benchmark_span12 import METHODS, SWEEPS, inputs, measure, summarize


def verify(repo, directory, replay):
    env = json.loads((directory / 'environment.json').read_text())
    for name, expected in env['sha256'].items():
        if sha256((repo / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed benchmark dependency: {name}')
    trials = [json.loads(line) for line in (directory / 'trials.jsonl').read_text().splitlines()]
    pairs = env['pairs_per_sweep']
    if len(trials) != 4 * pairs:
        raise ValueError('Missing trials')
    for i, record in enumerate(trials):
        pair, pos = divmod(i, 4)
        sweep = (SWEEPS[::-1] if pair % 2 else SWEEPS)[pos // 2]
        method = (METHODS[::-1] if pair % 2 else METHODS)[pos % 2]
        if (record['order'], record['pair'], record['method'], record['sweep']) != (i+1, pair+1, method, sweep):
            raise ValueError('Unexpected trial order')
        if (record['cpu_affinity'] != [env['cpu']] or len(record['answers']) != 101
                or abs(record['first_s'] + record['updates_s'] - record['total_s']) > 1e-10
                or not (0 < record['first_s'] < record['total_s'])):
            raise ValueError('Invalid timing record')
        for r, u in record['answers']:
            if not (0 <= r <= 1 and 0 <= u <= 1 and abs(r + u - 1) <= 1e-12):
                raise ValueError('Invalid probability pair')
    with tempfile.TemporaryDirectory() as temp:
        summarize(trials, Path(temp), pairs)
        def rows(path):
            with path.open(newline='') as stream:
                return list(csv.reader(stream))
        if rows(directory / 'summary.csv') != rows(Path(temp) / 'summary.csv'):
            raise ValueError('Statistics disagree with the individual trials')
    print(f'Checked {len(trials)} trial records and all summary statistics.')
    if replay:
        sys.path.insert(0, str(repo / 'src'))
        from engine import Circuit
        evaluate = Circuit.evaluate
        for sweep in SWEEPS:
            _, nominal, updates = inputs(repo, sweep)
            for method in METHODS:
                calls = []
                def count(circuit, values, roots, *args, **kwargs):
                    calls.append(dict(values))
                    return evaluate(circuit, values, roots, *args, **kwargs)
                with patch.object(Circuit, 'evaluate', count):
                    result = measure(repo, sweep, method)
                expected = next(r for r in trials if r['method'] == method and r['sweep'] == sweep)
                if calls != [nominal] + updates or result['query_sha256'] != expected['query_sha256']:
                    raise ValueError('Incorrect evaluation count or inputs')
                for k in ('peak_states', 'gates'):
                    if result[k] != expected[k]:
                        raise ValueError(f'Different {k}')
                if any(abs(x-y) > 1e-12 for a,b in zip(result['answers'], expected['answers'], strict=True)
                       for x,y in zip(a,b,strict=True)):
                    raise ValueError('Different numerical results')
                print(sweep, method, len(calls), 'calls and all answers verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--archive', type=Path, default=Path('results/revision/Benchmarks/Span12'))
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    verify(args.repo, args.archive, args.replay)
