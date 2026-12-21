"""Matched trials on three grids with 100 causes. Timings include construction."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter

from benchmark_diagrams import ROOT, emit, sha, vectors
from benchmark_two_bdd import digest
from benchmark_vertex_causes import GRIDS, grid

METHODS = ('branching', 'reduced', 'full')
ARCHIVE = ROOT/'results/revision/Benchmarks/Vertex_Causes/trials.jsonl'
TIMEOUT = 18
MEMORY = 2048


def worker(a):
    os.sched_setaffinity(0, {a.cpu})
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY*1024**2,)*2)
    from branch_effects import compile_branch_effects
    from dd import cudd
    from onaka import compile_onaka
    from two_bdd import compile_two_bdd
    model = grid(a.case)
    queries = list(vectors(model))
    emit(stage='build', graph=digest(model.data), queries=digest(queries),
         links=len(model.edges), causes=len(model.risks))
    start = perf_counter()
    if a.method == 'branching':
        solver = compile_branch_effects(model, layout='minfill_first', state_limit=500000,
                    signature_limit=200000, operation_limit=20_000_000, gate_limit=5_000_000)
    elif a.method == 'reduced':
        solver = compile_two_bdd(model)
    else:
        solver = compile_onaka(model)
    emit(stage='first', build_s=perf_counter()-start,
         nodes=solver.stats.get('evaluation_nodes'))
    values = []
    for i, params in enumerate(queries):
        r, u = solver.evaluate(params)
        values.append([float(r), float(u)])
        if i == 0:
            emit(stage='batch', first_s=perf_counter()-start, nominal=values[0])
    emit(status='ok', stage='complete', total_s=perf_counter()-start, probabilities=values,
         stats=solver.stats, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def order():
    for i, case in enumerate(GRIDS):
        for rep in range(3):
            offset = (i + rep) % 3
            for method in METHODS[offset:] + METHODS[:offset]:
                yield case, method, rep


def trial(cpu, case, method, rep):
    cmd = [sys.executable, __file__, '--cpu', str(cpu), '--case', case, '--method', method]
    row = dict(case=case, method=method, rep=rep)
    try:
        lines = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT, check=True).stdout
    except subprocess.TimeoutExpired as e:
        lines = e.stdout or b''
        row['status'] = 'timeout'
    for line in lines.splitlines(keepends=True):
        if not line.endswith(b'\n') and row.get('status') == 'timeout':
            break
        event = json.loads(line)
        if 'status' in event and row.get('status') == 'timeout':
            break
        row.update(event)
    return row


def hashes():
    files = list((ROOT/'src').glob('*.py')) + [ROOT/'revision'/n for n in
        ('benchmark_exact.py', 'benchmark_diagrams.py', 'two_bdd.py', 'benchmark_two_bdd.py',
         'benchmark_vertex_causes.py', 'onaka.py', 'benchmark_onaka.py')]
    return {str(k.relative_to(ROOT)): sha(k) for k in sorted(files+[ARCHIVE])}


def verify(folder, write=False):
    meta = json.loads((folder/'environment.json').read_text())
    if (meta['sha256'] != hashes() or meta['timeout_s'] != TIMEOUT
            or meta['address_space_mib'] != MEMORY):
        raise ValueError('source, reference data or limits')
    records = [json.loads(s) for s in (folder/'trials.jsonl').read_text().splitlines()]
    if [(d['case'], d['method'], d['rep']) for d in records] != list(order()):
        raise ValueError('incomplete or misordered trials')
    refs = {}
    for line in ARCHIVE.read_text().splitlines():
        r = json.loads(line)
        if r['method'] == 'branching' and r['status'] == 'ok':
            refs.setdefault(r['case'], r)
    rows = []
    for case in GRIDS:
        model = grid(case)
        ref = refs[case]
        nrows = sum(1 << len(e.risks) for e in model.edges)
        if (digest(model.data) != ref['graph'] or digest(list(vectors(model))) != ref['queries']
                or len(ref['probabilities']) != 101):
            raise ValueError('grid or query mismatch')
        for method in METHODS:
            trials = [r for r in records if r['method'] == method and r['case'] == case]
            errors = [[], []]
            for d in trials:
                if d.get('stage') is not None and (d['graph'] != ref['graph'] or
                        d['queries'] != ref['queries'] or d['links'] != len(model.edges)
                        or d['causes'] != 100):
                    raise ValueError('input mismatch')
                if 'first_s' in d and not 0 <= d['build_s'] <= d['first_s'] <= TIMEOUT:
                    raise ValueError('first answer')
                if d['status'] == 'ok':
                    if (len(d['probabilities']) != 101 or d['probabilities'][0] != d['nominal']
                            or not d['first_s'] <= d['total_s'] <= TIMEOUT):
                        raise ValueError('batch')
                    if method == 'full' and d['stats']['auxiliary_variables'] != nrows:
                        raise ValueError('row count')
                elif d['status'] not in ('timeout', 'limit'):
                    raise ValueError('trial status')
                pairs = d.get('probabilities', [d['nominal']] if 'nominal' in d else [])
                for pair, target in zip(pairs, ref['probabilities']):
                    if len(pair) != 2 or not (abs(sum(pair)-1)<2e-10 and min(pair)>=0):
                        raise ArithmeticError(case)
                    for j, tol in enumerate((2e-10, 1e-12)):
                        err = abs(pair[j]-target[j])
                        if not err < tol:
                            raise ArithmeticError(case)
                        errors[j].append(err)
            first = [d['first_s'] for d in trials if 'first_s' in d]
            done = [d['total_s'] for d in trials if d['status'] == 'ok']
            rows.append(dict(case=case, links=len(model.edges), causes=len(model.risks),
                method=method, first_returned=len(first), first_s=median(first) if first else '',
                completed=len(done), total_s=median(done) if done else '',
                statuses='|'.join(d['status'] for d in trials), pairs_checked=len(errors[0]),
                max_R=max(errors[0], default=''), max_U=max(errors[1], default='')))
    path = folder/'summary.csv'
    if write:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    with path.open(newline='') as f:
        if list(csv.DictReader(f)) != [{k:str(v) for k,v in row.items()} for row in rows]:
            raise ValueError('incorrect summary')
    print(len(records), 'trials checked against archived inputs and probabilities.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--case', choices=GRIDS)
    parser.add_argument('--method', choices=METHODS)
    a = parser.parse_args()
    if a.verify:
        return verify(a.verify)
    if a.case and a.method:
        try:
            worker(a)
        except MemoryError as e:
            emit(status='limit', reason=str(e))
        return
    if not a.out:
        parser.error('specify --out or --verify')
    import networkx, dd, dd.cudd
    os.environ.update(PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1')
    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(cpu=a.cpu, python=sys.version, platform=platform.platform(), timeout_s=TIMEOUT,
                address_space_mib=MEMORY, dd=dd.__version__, cudd=dd.cudd.__version__,
                networkx=networkx.__version__, sha256=hashes())
    if Path('/proc/cpuinfo').exists():
        meta['model'] = next((line.split(':', 1)[1].strip()
                            for line in Path('/proc/cpuinfo').read_text().splitlines()
                            if line.startswith('model name')), None)
    (a.out/'environment.json').write_text(json.dumps(meta, indent=2)+'\n')
    with (a.out/'trials.jsonl').open('w') as f:
        for key in order():
            row = trial(a.cpu, *key)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(*key, row['status'], row.get('total_s',row.get('stage','startup')), flush=True)
    verify(a.out, write=True)


if __name__ == '__main__':
    main()
