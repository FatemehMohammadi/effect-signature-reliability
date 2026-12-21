"""Compare two exact methods on grids with 100 independent vertex causes."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter

from benchmark_two_bdd import METHODS, ROOT, digest, emit, sha, vectors

GRIDS = {'3x40': (3,40), '4x29': (4,29), '5x23': (5,23)}


def grid(name):
    from benchmark_families_v2 import grid_strip
    from model import Instance
    data = grid_strip(*GRIDS[name], risk_span=0).data
    nodes = data['nodes'][1:-1]
    risks = {nodes[j*len(nodes)//100]: 'a'+str(j) for j in range(100)}
    data['risks'] = [dict(id=k, q=.005) for k in risks.values()]
    for e in data['edges']:
        e['risks'] = [risks[v] for v in (e['u'],e['v']) if v in risks]
    return Instance(dict(name=name, nodes=data['nodes'], edges=data['edges'],
                         risks=data['risks'], s=data['s'], t=data['t']))


def run(case, method, cpu):
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_AS, (2048*1024**2,)*2)
    from dd import cudd
    from branch_effects import compile_branch_effects
    from two_bdd import compile_two_bdd
    model = grid(case)
    queries = list(vectors(model))
    emit(stage='build', graph=digest(model.data), queries=digest(queries),
         links=len(model.edges), causes=len(model.risks))
    start = perf_counter()
    if method == 'branching':
        solver = compile_branch_effects(model, layout='minfill_first', state_limit=500000,
                    signature_limit=200000, operation_limit=20_000_000, gate_limit=5_000_000)
    else:
        solver = compile_two_bdd(model)
    emit(stage='first', build_s=perf_counter()-start)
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
            for method in METHODS[::(-1 if (i+rep)%2 else 1)]:
                yield case, method, rep


def compare(folder, write=False, replay=False):
    for name, value in json.loads((folder/'environment.json').read_text())['sha256'].items():
        if sha(ROOT/name) != value:
            raise ValueError(name)
    records = [json.loads(s) for s in (folder/'trials.jsonl').read_text().splitlines()]
    if [(d['case'],d['method'],d['rep']) for d in records] != list(order()):
        raise ValueError('incomplete trial list')
    summary = []
    for case in GRIDS:
        model = grid(case)
        params = list(vectors(model))
        if replay:
            from baselines import compile_bdd
            fixed = compile_bdd(model)
            reference = [fixed.evaluate(p) for p in params]
        else:
            reference = None
        differences = [[], []]
        for method in METHODS:
            rows = [r for r in records if r['case']==case and r['method']==method]
            good = [r for r in rows if r['status']=='ok']
            item = dict(case=case,links=len(model.edges),causes=len(model.risks),method=method,
                        completed=len(good),statuses='|'.join(r['status'] for r in rows))
            for k in ('first_s','total_s','peak_rss_mib'):
                item[k] = statistics.median(r[k] for r in good) if good else ''
            summary.append(item)
            for rec in rows:
                if rec['queries']!=digest(params) or rec['graph']!=digest(model.data):
                    raise ValueError('unmatched inputs')
                if rec['status']=='ok':
                    if len(rec['probabilities'])!=101 or rec['nominal']!=rec['probabilities'][0]:
                        raise ValueError('batch')
                    if not (0 <= rec['build_s'] <= rec['first_s'] <= rec['total_s']):
                        raise ValueError('times')
                    if reference is None:
                        reference = rec['probabilities']
                elif rec['status'] not in ('timeout','limit'):
                    raise ValueError(rec['status'])
        for r in records:
            if r['case']!=case:
                continue
            values = r.get('probabilities',[r['nominal']] if 'nominal' in r else [])
            for pair, target in zip(values, reference or []):
                if not (abs(sum(pair)-1)<2e-10 and min(pair)>=0):
                    raise ArithmeticError(case)
                for j, tol in enumerate((2e-10,1e-12)):
                    error = abs(pair[j]-target[j])
                    if not error < tol:
                        raise ArithmeticError(case)
                    differences[j].append(error)
        emit(case=case, pairs=len(differences[0]), reference='fixed' if replay else 'first complete',
             max_R=max(differences[0],default=None), max_U=max(differences[1],default=None))
    path = folder/'summary.csv'
    if write:
        with path.open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
    with path.open(newline='') as f:
        if list(csv.DictReader(f)) != [{k:str(v) for k,v in row.items()} for row in summary]:
            raise ValueError('incorrect summary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--case', choices=GRIDS)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--replay', action='store_true')
    a = parser.parse_args()
    if a.verify:
        return compare(a.verify, replay=a.replay)
    if a.case and a.method:
        try:
            run(a.case, a.method, a.cpu)
        except MemoryError as e:
            emit(status='limit',reason=str(e))
        return
    if not a.out:
        parser.error('specify --out or --verify')
    import networkx, dd, dd.cudd
    os.environ.update(PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    a.out.mkdir(parents=True,exist_ok=False)
    files = list((ROOT/'src').glob('*.py')) + [ROOT/'revision'/n for n in
        ('benchmark_exact.py','benchmark_diagrams.py','two_bdd.py','benchmark_two_bdd.py',
         'benchmark_vertex_causes.py')]
    env = dict(cpu=a.cpu, python=sys.version, platform=platform.platform(), timeout_s=18,
               address_space_mib=2048, dd=dd.__version__, cudd=dd.cudd.__version__,
               networkx=networkx.__version__,sha256={str(k.relative_to(ROOT)):sha(k) for k in sorted(files)})
    (a.out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    with (a.out/'trials.jsonl').open('w') as f:
        for case, method, rep in order():
            cmd = [sys.executable,__file__,'--cpu',str(a.cpu),'--case',case,'--method',method]
            row = dict(case=case,method=method,rep=rep)
            try:
                lines = subprocess.run(cmd, capture_output=True, timeout=18, text=True,
                                       check=True).stdout.splitlines()
            except subprocess.TimeoutExpired as e:
                lines = (e.stdout or b'').decode().splitlines()
                row['status']='timeout'
            for line in lines:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if row.get('status')=='timeout':
                        break
                    raise
                if row.get('status')=='timeout' and 'status' in event:
                    break
                row.update(event)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(case,method,rep,row['status'],row.get('total_s',row['stage']),flush=True)
    compare(a.out,write=True)


if __name__ == '__main__':
    main()
