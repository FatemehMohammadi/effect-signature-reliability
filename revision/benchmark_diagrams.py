"""Matched fresh-process comparison of five exact solvers, on Linux."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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

from benchmark_exact import load_case, vectors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
METHODS = ('branching', 'fixed', 'sift', 'separate', 'shared')
CASES = ('fig2', 'span2_3x4', 'span2_3x6', 'span2_3x8', 'span2_3x10',
         'span2_3x12', 'span2_3x24', 'span2_3x36', 'span2_4x24', 'span12_3x24',
         'span12_3x36', 'matched_overlap', 'matched_distinct', 'abilene')
# Assign every method and repeat for a case to the same core.
LANES = (('matched_distinct', 'fig2', 'span2_3x4', 'abilene'),
         ('span2_3x36', 'span2_3x24', 'span2_3x6'),
         ('span12_3x36', 'span12_3x24', 'span2_3x8'),
         ('span2_4x24', 'matched_overlap', 'span2_3x12', 'span2_3x10'))
ABILENE = 'cfe93d6f1f07d6f0cc8c3d602172bdd25c0db800faf8ca407735fba54060fff9'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(**row):
    print(json.dumps(row), flush=True)


def worker(args):
    resource.setrlimit(resource.RLIMIT_AS, (2048*1024**2,)*2)
    os.sched_setaffinity(0, {args.core})
    from dd import cudd
    from baselines import compile_bdd
    from branch_effects import compile_branch_effects
    from cause_diagrams import compile_separate, compile_shared
    model = load_case(args.case, ROOT, args.abilene)
    queries = list(vectors(model))
    assert len(queries) == 101
    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    emit(stage='build', graph=digest(model.data), queries=digest(queries),
         vertices=len(model.nodes), edges=len(model.edges), causes=len(model.risks))
    start = perf_counter()
    if args.method == 'branching':
        compiled = compile_branch_effects(model, layout='minfill_first', state_limit=500000,
                     signature_limit=200000, operation_limit=20_000_000, gate_limit=5_000_000)
    elif args.method in ('fixed', 'sift'):
        compiled = compile_bdd(model, variable_order='interleaved', elimination_order='min_degree',
                    dynamic_reordering=args.method == 'sift', node_cap=5_000_000)
    elif args.method == 'separate':
        compiled = compile_separate(model)
    else:
        compiled = compile_shared(model)
    build = perf_counter()-start
    # The same small progress reports are included for all configurations.
    emit(stage='first', build_s=build)
    values = []
    for i, params in enumerate(queries):
        r, u = compiled.evaluate(params)
        values.append([float(r), float(u)])
        if i == 0:
            emit(stage='batch', first_s=perf_counter()-start, nominal=values[0])
    elapsed = perf_counter()-start
    for r, u in values:
        if not (0 <= r <= 1+1e-10 and 0 <= u <= 1+1e-10 and abs(r+u-1)<1e-10):
            raise ArithmeticError('normalization')
    emit(status='ok', total_s=elapsed, probabilities=values, stats=compiled.stats,
         peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def summarize(rows, out):
    flat, checks = [], []
    for case in CASES:
        tried = [d for d in rows if d['case']==case]
        if not tried:
            continue
        if len({(d['graph'],d['queries']) for d in tried}) != 1:
            raise ValueError('unmatched inputs')
        good = [d for d in tried if d['status']=='ok']
        for d in good:
            assert len(d['probabilities']) == 101
        for a,b in itertools.combinations(good,2):
            errs = [max(abs(v[i]-w[i]) for v,w in zip(a['probabilities'], b['probabilities']))
                    for i in (0,1)]
            if errs[0]>2e-10 or errs[1]>1e-12:
                raise ArithmeticError((case, errs))
            checks.append(dict(case=case, left=a['method'], right=b['method'],
                   rep_left=a['rep'],rep_right=b['rep'],max_R=errs[0],max_U=errs[1]))
        for method in METHODS:
            runs = [d for d in tried if d['method']==method]
            complete = [d for d in runs if d['status']=='ok']
            item = dict(case=case,method=method,causes=tried[0]['causes'],
                attempts=len(runs),completed=len(complete),first_returned=sum('first_s' in d for d in runs),
                status='|'.join(d['status'] for d in runs))
            for key in ('build_s','first_s','total_s','peak_rss_mib'):
                item[key] = statistics.median(d[key] for d in complete) if complete else ''
            flat.append(item)
    for name, items in [('summary',flat),('agreement',checks)]:
        if items:
            with (out/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f, fieldnames=items[0].keys())
                w.writeheader()
                w.writerows(items)


def trial(a, core, rep, case, method):
    cmd=[sys.executable,__file__,'--worker','--case',case,'--method',method,'--core',str(core),
         '--abilene',str(a.abilene)]
    result=dict(case=case,method=method,rep=rep,core=core)
    try:
        p = subprocess.run(cmd,capture_output=True,timeout=18, text=True)
        if p.returncode:
            raise RuntimeError((case,method,p.returncode,p.stderr[-1000:]))
        lines = p.stdout.splitlines()
    except subprocess.TimeoutExpired as e:
        lines = (e.stdout or b'').decode().splitlines()
        result['status']='timeout'
    for line in lines:
        try:
            event=json.loads(line)
        except json.JSONDecodeError:
            if result.get('status')=='timeout':
                continue
            raise
        result.update(event)
    if result.get('status')=='ok':
        result['stage']='complete'
    if 'status' not in result or 'graph' not in result:
        raise RuntimeError(result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--abilene',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--cores',type=int,nargs='+')
    p.add_argument('--case',choices=CASES)
    p.add_argument('--method',choices=METHODS)
    p.add_argument('--core',type=int)
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:
        try:
            worker(a)
        except MemoryError as e:
            emit(status='limit',reason=str(e))
        return
    if sha(a.abilene)!=ABILENE:
        raise ValueError('Abilene file hash mismatch')
    import networkx, dd, dd.cudd
    cores=a.cores or [min(os.sched_getaffinity(0))]
    assert len(set(cores))==len(cores) and set(cores)<=os.sched_getaffinity(0)
    assert sorted(sum(LANES,()))==sorted(CASES)
    os.environ.update(PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    a.out.mkdir(parents=True,exist_ok=False)
    files=list((ROOT/'src').glob('*.py')) + [ROOT/'revision'/n for n in
        ('benchmark_exact.py','benchmark_diagrams.py','cause_diagrams.py','check_xing.py')]
    files.append(ROOT/'data/span12/grid_h3_c24_span12.json')
    env=dict(platform=platform.platform(),python=sys.version,cores=cores,networkx=networkx.__version__,
             dd=dd.__version__,cudd=dd.cudd.__version__,timeout_s=18,address_space_mib=2048,
             replicates=3,abilene_sha256=ABILENE,
             sha256={str(k.relative_to(ROOT)):sha(k) for k in sorted(files)})
    if Path('/proc/cpuinfo').exists():
        env['cpu']=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                         if l.startswith('model name')),None)
    (a.out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    def lane(idx):
        data=[]
        with (a.out/f'core_{cores[idx]}.jsonl').open('w') as f:
            for cases in LANES[idx::len(cores)]:
                for case in cases:
                    if a.case and a.case!=case:
                        continue
                    for rep in range(3):
                        shift=(CASES.index(case)+2*rep)%len(METHODS)
                        for method in METHODS[shift:]+METHODS[:shift]:
                            result=trial(a,cores[idx],rep,case,method)
                            data.append(result)
                            f.write(json.dumps(result)+'\n')
                            f.flush()
                            print(case,method,rep,result['status'],result.get('total_s',result['stage']),flush=True)
        return data
    with ThreadPoolExecutor(max_workers=len(cores)) as pool:
        rows=sum(pool.map(lane,range(len(cores))),[])
    summarize(rows,a.out)


if __name__=='__main__':
    main()
