"""Recompute all Mo–Xing batches without a wall-clock cutoff.

Compare each answer with the recorded branching result, or the completed
Separate trial where branching timed out. Count component tests in the
two representations without the cause root or terminal nodes.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

from benchmark_mo_xing import ABILENE, ROOT, TABLE, digest, load_case, screening, sha, vectors
from cause_diagrams import compile_separate
from mo_xing import compile_mo_xing


def replay(abilene):
    if sha(abilene) != ABILENE:
        raise ValueError('Abilene file hash mismatch')
    archive = [json.loads(s) for s in (TABLE/'core_6.jsonl').read_text().splitlines()]
    for case, info in screening().items():
        if not info['eligible']:
            continue
        model = load_case(case, ROOT, abilene)
        queries = list(vectors(model))
        ref = next(x for method in ('branching', 'separate') for x in archive
                   if x['case'] == case and x['method'] == method and x['status'] == 'ok')
        if (digest(model.data) != ref['graph'] or len(queries) != 101
                or digest(queries) != ref['queries']):
            raise ValueError(case)
        mx = compile_mo_xing(model)
        sep = compile_separate(model)
        if len(mx.roots) != info['events'] or len(sep.roots) != len(mx.roots):
            raise ValueError('missing cause event')
        errors = [0., 0.]
        for params, target in zip(queries, ref['probabilities'], strict=True):
            values = mx.evaluate(params)
            if min(values) < 0 or not abs(sum(values)-1.) <= 1e-10:
                raise ArithmeticError(case)
            for i, tol in enumerate((2e-10, 1e-12)):
                err = abs(values[i] - target[i])
                if not err <= tol:
                    raise ArithmeticError((case, err))
                errors[i] = max(errors[i], err)
        yield dict(case=case, causes=info['causes'], events=len(mx.roots),
                   distinct_children=len(set(mx.roots)), separate_nodes=len(sep.edges),
                   mx_nodes=len(mx.edges), reference=ref['method'], rep=ref['rep'],
                   pairs=len(queries), max_R=errors[0], max_U=errors[1])
        del mx, sep


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--abilene', type=Path, required=True)
    args = parser.parse_args()
    writer = None
    for result in replay(args.abilene):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=result.keys(), lineterminator='\n')
            writer.writeheader()
        writer.writerow(result)
        sys.stdout.flush()
