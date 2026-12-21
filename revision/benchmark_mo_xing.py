"""Compare branching, separate evaluation and the single-root Mo–Xing diagram."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter

from benchmark_diagrams import ABILENE, CASES, ROOT, emit, load_case, sha, vectors

METHODS = ('branching', 'separate', 'mx')
LIMIT = 5_000_000
TABLE = ROOT/'results/revision/Benchmarks/Cause_Diagrams'


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def worker(a):
    resource.setrlimit(resource.RLIMIT_AS, (2048*1024**2,)*2)
    os.sched_setaffinity(0, {a.cpu})
    from dd import cudd
    from branch_effects import compile_branch_effects
    from mo_xing import compile_mo_xing
    from cause_diagrams import compile_separate
    model = load_case(a.case, ROOT, a.abilene)
    queries = list(vectors(model))
    emit(stage='build', graph=digest(model.data), queries=digest(queries))
    start = perf_counter()
    if a.method == 'branching':
        solver = compile_branch_effects(model, layout='minfill_first', state_limit=500000,
                    signature_limit=200000, operation_limit=20_000_000, gate_limit=5_000_000)
    elif a.method == 'mx':
        solver = compile_mo_xing(model, limit=LIMIT)
    else:
        solver = compile_separate(model, limit=LIMIT)
    nodes = solver.stats.get('link_nodes')
    arity = solver.stats.get('root_arcs', solver.stats.get('assignment_roots'))
    emit(stage='first', build_s=perf_counter()-start, component_nodes=nodes, event_count=arity)
    values = []
    for i, params in enumerate(queries):
        r, u = solver.evaluate(params)
        values.append([float(r), float(u)])
        if i == 0:
            emit(stage='batch', first_s=perf_counter()-start, nominal=values[0])
    emit(status='ok', stage='complete', total_s=perf_counter()-start, probabilities=values,
         stats=solver.stats, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def trial(a, case, method, rep):
    cmd = [sys.executable, __file__, '--abilene', str(a.abilene), '--cpu', str(a.cpu),
           '--case', case, '--method', method]
    row = dict(case=case, method=method, rep=rep)
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=18, text=True, check=True)
        lines = p.stdout.splitlines()
    except subprocess.TimeoutExpired as e:
        lines = (e.stdout or b'').decode().splitlines()
        row['status'] = 'timeout'
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if row.get('status') == 'timeout':
                break
            raise
        if row.get('status') == 'timeout' and 'status' in event:
            break
        row.update(event)
    return row


def screening():
    counts = {}
    for line in (TABLE/'core_6.jsonl').read_text().splitlines():
        d = json.loads(line)
        if counts.setdefault(d['case'], d['causes']) != d['causes']:
            raise ValueError('inconsistent cause count')
    return {case: dict(causes=counts[case], events=2**counts[case],
                       eligible=2**counts[case] <= LIMIT) for case in CASES}


def order():
    cases = screening()
    for i, case in enumerate(CASES):
        if not cases[case]['eligible']:
            continue
        for rep in range(3):
            offset = (i + rep) % len(METHODS)
            for method in METHODS[offset:] + METHODS[:offset]:
                yield case, method, rep


def summarize(path, write=False):
    meta = json.loads((path/'environment.json').read_text())
    for name, value in meta['sha256'].items():
        if sha(ROOT/name) != value:
            raise ValueError(name)
    if meta['screening'] != screening() or meta['event_limit'] != LIMIT:
        raise ValueError('event screen')
    refs = {}
    for line in (TABLE/'core_6.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['status'] == 'ok':
            refs.setdefault(row['case'], row)
    records = [json.loads(s) for s in (path/'trials.jsonl').read_text().splitlines()]
    if [(d['case'], d['method'], d['rep']) for d in records] != list(order()):
        raise ValueError('incomplete or misordered trials')
    rows = []
    for case, method in itertools.product(CASES, METHODS):
        n = meta['screening'][case]
        if not n['eligible']:
            continue
        ref = refs[case]
        trials = [d for d in records if (d['case'],d['method']) == (case,method)]
        complete = []
        errors = [[], []]
        for d in trials:
            if d['graph'] != ref['graph'] or d['queries'] != ref['queries']:
                raise ValueError('inputs differ from Table 2')
            if 'first_s' in d and not (0 <= d['build_s'] <= d['first_s']):
                raise ValueError('first query')
            if method != 'branching' and 'build_s' in d and d['event_count'] != n['events']:
                raise ValueError('wrong number of cause events')
            if d['status'] == 'ok':
                if not (len(d['probabilities']) == 101 and d['nominal'] == d['probabilities'][0]
                        and 0 <= d['build_s'] <= d['first_s'] <= d['total_s']):
                    raise ValueError(d['case'])
                complete.append(d)
            elif d['status'] not in ('timeout','limit'):
                raise ValueError(d['status'])
            outputs = d.get('probabilities',[d['nominal']] if 'nominal' in d else [])
            for pair, target in zip(outputs, ref['probabilities']):
                if len(pair)!=2 or not (abs(sum(pair)-1)<2e-10 and min(pair)>=0):
                    raise ArithmeticError(case)
                for i, tol in enumerate((2e-10,1e-12)):
                    delta = abs(pair[i]-target[i])
                    if not delta < tol:
                        raise ArithmeticError(case)
                    errors[i].append(delta)
        first = [d['first_s'] for d in trials if 'first_s' in d]
        sizes = set(d['component_nodes'] for d in trials if d.get('component_nodes') is not None)
        if len(sizes) > 1:
            raise ValueError('non-reproducible component count')
        item = dict(case=case, method=method, causes=n['causes'], events=n['events'],
                    component_nodes=next(iter(sizes), ''), first_returned=len(first),
                    first_s=statistics.median(first) if first else '', completed=len(complete),
                    statuses='|'.join(d['status'] for d in trials),
                    reference=ref['method'], pairs_checked=len(errors[0]),
                    max_R=max(errors[0], default=''), max_U=max(errors[1], default=''))
        for key in ('total_s','peak_rss_mib'):
            item[key] = statistics.median(d[key] for d in complete) if complete else ''
        rows.append(item)
    table = path/'summary.csv'
    if write:
        with table.open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with table.open(newline='') as f:
        if list(csv.DictReader(f)) != [{k:str(v) for k,v in row.items()} for row in rows]:
            raise ValueError('incorrect summary')
    print(len(records), 'trials checked against Table 2 inputs and probabilities.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--abilene', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--method', choices=METHODS)
    a = parser.parse_args()
    if a.verify:
        return summarize(a.verify)
    if a.case and a.method:
        try:
            worker(a)
        except MemoryError as e:
            emit(status='limit', reason=str(e))
        return
    if not a.abilene or sha(a.abilene) != ABILENE or not a.out:
        parser.error('specify --out and the original --abilene GraphML input')
    import networkx, dd, dd.cudd
    os.environ.update(PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1')
    a.out.mkdir(parents=True, exist_ok=False)
    files = list((ROOT/'src').glob('*.py')) + [ROOT/'revision'/n for n in
        ('benchmark_exact.py','benchmark_diagrams.py','cause_diagrams.py','mo_xing.py','benchmark_mo_xing.py')]
    files += [TABLE/'core_6.jsonl', ROOT/'data/span12/grid_h3_c24_span12.json']
    meta = dict(cpu=a.cpu, screening=screening(), event_limit=LIMIT, replicates=3, python=sys.version, platform=platform.platform(), timeout_s=18,
                address_space_mib=2048, dd=dd.__version__, cudd=dd.cudd.__version__,
                networkx=networkx.__version__, abilene_sha256=ABILENE,
                sha256={str(k.relative_to(ROOT)):sha(k) for k in sorted(files)})
    if Path('/proc/cpuinfo').exists():
        meta['model'] = next((line.split(':', 1)[1].strip()
                            for line in Path('/proc/cpuinfo').read_text().splitlines()
                            if line.startswith('model name')), None)
    (a.out/'environment.json').write_text(json.dumps(meta,indent=2)+'\n')
    with (a.out/'trials.jsonl').open('w') as f:
        for key in order():
            row = trial(a,*key)
            print(*key,row['status'],row.get('total_s',row['stage']),flush=True)
            print(json.dumps(row, allow_nan=False),file=f,flush=True)
    summarize(a.out, write=True)


if __name__ == '__main__':
    main()
