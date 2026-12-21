"""Check both conditional-table encodings outside the timed trials."""
import argparse
import csv
import json
from pathlib import Path
import sys

from benchmark_diagrams import ABILENE, ROOT, CASES, load_case, sha, vectors
from benchmark_two_bdd import TABLE, digest
from benchmark_vertex_causes import GRIDS, grid
from onaka import compile_onaka
from two_bdd import compile_two_bdd


def check(case, abilene):
    if case in GRIDS:
        model = grid(case)
        archive = TABLE.parent/'Vertex_Causes/trials.jsonl'
    else:
        if case == 'abilene' and (not abilene or sha(abilene) != ABILENE):
            raise ValueError('supply the original Abilene GraphML input')
        model = load_case(case, ROOT, abilene)
        archive = TABLE/'core_6.jsonl'
    records = [json.loads(s) for s in archive.read_text().splitlines()]
    good = [d for d in records if d['case'] == case and d['status'] == 'ok']
    ref = next((d for d in good if d['method'] == 'branching'), good[0])
    queries = list(vectors(model))
    if (digest(model.data) != ref['graph'] or len(queries) != 101
            or digest(queries) != ref['queries'] or len(ref['probabilities']) != 101):
        raise ValueError('network or query mismatch')

    def evaluate(compile_solver):
        solver = compile_solver(model)
        return solver.stats['evaluation_nodes'], [solver.evaluate(p) for p in queries]

    row = dict(case=case, queries=len(queries), links=len(model.edges), causes=len(model.risks),
               rows=sum(1 << len(e.risks) for e in model.edges), reference=ref['method'],
               rep=ref['rep'])
    outputs = []
    for label, fn in [('full', compile_onaka), ('reduced', compile_two_bdd)]:
        row[label+'_status'] = 'ok'
        row[label+'_nodes'] = row[label+'_max_R'] = row[label+'_max_U'] = ''
        try:
            nodes, values = evaluate(fn)
        except MemoryError as exc:
            row[label+'_status'] = str(exc) or 'memory limit'
            continue
        row[label+'_nodes'] = nodes
        errors = [0., 0.]
        for pair, target in zip(values, ref['probabilities'], strict=True):
            if not (min(pair) >= 0 and abs(sum(pair)-1.) <= 2e-10):
                raise ArithmeticError(case)
            for i, tol in enumerate((2e-10, 1e-12)):
                err = abs(pair[i]-target[i])
                if not err <= tol:
                    raise ArithmeticError((case, err))
                errors[i] = max(errors[i], err)
        row[label+'_max_R'], row[label+'_max_U'] = errors
        outputs.append(values)
    row['full_vs_reduced'] = ''
    if len(outputs) == 2:
        row['full_vs_reduced'] = max(abs(a[i]-b[i]) for a,b in zip(*outputs, strict=True)
                                     for i in (0,1))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--abilene', type=Path)
    parser.add_argument('--case', choices=(*CASES, *GRIDS))
    args = parser.parse_args()
    writer = None
    for case in ([args.case] if args.case else (*CASES, *GRIDS)):
        row = check(case, args.abilene)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator='\n')
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
