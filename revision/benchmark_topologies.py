"""Common-cause benchmarks on historical Internet Topology Zoo graphs."""
import argparse
import csv
import hashlib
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
from model import Instance, schedule

FILES = {
    'Interoute': '686b62be4bf07fe0b3d891527dd1a34708b2587c2c00a3d22a8ed84a1e952c59',
    'UsCarrier': 'a16111b4f40c088780f1da21d260084ab33b130891b7a0f8802f7412b3ee7d82',
}
TIMEOUT = 18
MEMORY = 2048
LIMIT = 5_000_000


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def link_order(g, edges):
    """Beam search for a vertex order with a small external frontier."""
    # State: prefix set -> (largest frontier, cumulative cost, order, frontier).
    adj = {v: frozenset(g[v]) for v in g}
    beam = {frozenset(): (0, 0, (), frozenset())}
    for _ in range(len(g)):
        candidates = {}
        for prefix, (peak, cost, order, frontier) in beam.items():
            for v in frontier or adj.keys():
                seen = prefix | {v}
                boundary = (frontier | adj[v]) - seen
                size = len(boundary)
                item = (max(peak, size), cost + (1 << size), order + (v,), boundary)
                if seen not in candidates or item[:3] < candidates[seen][:3]:
                    candidates[seen] = item
        beam = dict(sorted(candidates.items(), key=lambda p: p[1][:3])[:128])
    peak, _, vertices, _ = beam[frozenset(g)]
    rank = {v: j for j, v in enumerate(vertices)}
    order = sorted(range(len(edges)), key=lambda i: sorted(rank[v] for v in edges[i]))
    return order, peak


def instance(folder, name, overlay):
    import networkx as nx
    path = folder / (name + '.graphml')
    if sha(path) != FILES[name]:
        raise ValueError(f'Unexpected file checksum for {name}')
    raw = nx.read_graphml(path)
    edges = sorted({tuple(sorted((u, v))) for u, v in raw.edges() if u != v})
    g = nx.Graph(edges)
    if len(g) != len(raw) or not nx.is_connected(g):
        raise ValueError('Expected a connected graph with all vertices retained')
    dist, s, t = min((-d, u, v) for u, row in nx.all_pairs_shortest_path_length(g)
                     for v, d in row.items() if u < v)
    eligible = sorted(v for v in g if g.degree(v) >= 2)
    selected = eligible if overlay == 'all' else [eligible[j*len(eligible)//6] for j in range(6)]
    causes = {v: [i for i, e in enumerate(edges) if v in e][:2] for v in selected}
    risks = [dict(id='node:'+v, q=.005) for v in causes]
    links = [dict(id=f'e{i}', u=u, v=v, p=.995,
                  risks=['node:'+a for a, inc in causes.items() if i in inc])
             for i, (u, v) in enumerate(edges)]
    data = dict(name=name, nodes=sorted(g), s=s, t=t, edges=links, risks=risks)
    order, peak = link_order(g, edges)
    model = Instance(dict(data, edges=[links[i] for i in order]))
    _, info = schedule(model)
    cuts = 0
    for u, v in nx.bridges(g):
        h = g.copy()
        h.remove_edge(u, v)
        cuts += not nx.has_path(h, s, t)
    info.update(terminal_bridges=cuts, vertex_order_peak=peak, hops=-dist, terminals=[s, t], raw_links=raw.number_of_edges(),
                links=len(edges), vertices=len(g), causes=len(causes),
                leaf_terminals=sum(g.degree(v) == 1 for v in (s,t)),
                affected_links=sum(bool(e.risks) for e in model.edges))
    return model, info


def worker(args):
    os.sched_setaffinity(0, {args.cpu})
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY*1024**2,)*2)
    from dd import cudd
    from baselines import compile_bdd
    from branch_effects import compile_branch_effects
    from cause_diagrams import compile_separate, compile_shared
    from mo_xing import compile_mo_xing
    from onaka import compile_onaka
    from two_bdd import compile_two_bdd

    model, info = instance(args.graphs, args.case, args.overlay)
    queries = list(vectors(model))
    emit(stage='build', graph=digest(model.data), queries=digest(queries), **info)
    start = perf_counter()
    if args.method == 'branching':
        solver = compile_branch_effects(model, layout='minfill_first', state_limit=500000,
                     signature_limit=200000, operation_limit=20_000_000, gate_limit=LIMIT)
    elif args.method in ('fixed', 'sift'):
        solver = compile_bdd(model, variable_order='interleaved', elimination_order='min_degree',
                             dynamic_reordering=args.method == 'sift', node_cap=LIMIT)
    else:
        compile_method = {'separate': compile_separate, 'paired': compile_shared,
                          'mx': compile_mo_xing, 'reduced': compile_two_bdd,
                          'full': compile_onaka}[args.method]
        solver = compile_method(model, limit=LIMIT)
    emit(stage='first', build_s=perf_counter()-start)
    values = []
    for i, params in enumerate(queries):
        r, u = solver.evaluate(params)
        values.append([float(r), float(u)])
        if i == 0:
            emit(stage='batch', first_s=perf_counter()-start, nominal=values[0])
    elapsed = perf_counter()-start
    if len(values) != 101 or any(not (0 <= r <= 1+1e-10 and 0 <= u <= 1+1e-10
                                      and abs(r+u-1) < 1e-10) for r, u in values):
        raise ArithmeticError('incomplete or unnormalized output')
    emit(status='ok', stage='complete', total_s=elapsed, probabilities=values,
         stats=solver.stats, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def order():
    for i, name in enumerate(FILES):
        for overlay in ('six', 'all'):
            methods = ['branching', 'fixed', 'sift', 'paired', 'reduced', 'full']
            if overlay == 'six':
                methods.extend(['separate', 'mx'])
            for rep in range(3):
                shift = (i + rep * len(methods)//3) % len(methods)
                for method in methods[shift:] + methods[:shift]:
                    yield name, overlay, method, rep


def run_trial(a, name, overlay, method, rep):
    cmd = [sys.executable, __file__, '--graphs', str(a.graphs), '--cpu', str(a.cpu),
           '--case', name, '--overlay', overlay, '--method', method]
    row = dict(case=name, overlay=overlay, method=method, rep=rep)
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT, check=True)
        output = p.stdout
    except subprocess.TimeoutExpired as e:
        row['status'] = 'timeout'
        output = e.stdout or b''
    for line in output.splitlines(keepends=True):
        if not line.endswith(b'\n') and row.get('status') == 'timeout':
            break
        event = json.loads(line)
        if 'status' in event and row.get('status') == 'timeout':
            break
        row.update(event)
    if 'graph' not in row or row.get('status') not in ('ok', 'limit', 'timeout'):
        raise RuntimeError(row)
    return row


def hashes():
    files = list((ROOT/'src').glob('*.py')) + [ROOT/'revision'/n for n in
             ('benchmark_exact.py', 'benchmark_diagrams.py', 'cause_diagrams.py',
              'mo_xing.py', 'two_bdd.py', 'onaka.py', 'benchmark_topologies.py')]
    return {str(k.relative_to(ROOT)): sha(k) for k in sorted(files)}


def summarize(out, graphs, write):
    meta = json.loads((out/'environment.json').read_text())
    if meta['sha256'] != hashes() or meta['graphs'] != FILES:
        raise ValueError('source checksum mismatch')
    rows = [json.loads(s) for s in (out/'trials.jsonl').read_text().splitlines()]
    if [(d['case'], d['overlay'], d['method'], d['rep']) for d in rows] != list(order()):
        raise ValueError('trial list')
    summary = []
    for name in FILES:
        for overlay in ('six', 'all'):
            model, info = instance(graphs, name, overlay)
            key = digest(model.data), digest(list(vectors(model)))
            current = [d for d in rows if d['case']==name and d['overlay']==overlay]
            for d in current:
                if (d['graph'],d['queries']) != key or any(d[k]!=v for k,v in info.items()):
                    raise ValueError('different inputs')
                if d['status']=='ok' and (len(d['probabilities'])!=101 or
                                          d['nominal']!=d['probabilities'][0]):
                    raise ValueError('incomplete query recording')
            for method in dict.fromkeys(d['method'] for d in current):
                runs = [d for d in current if d['method']==method]
                first = [d['first_s'] for d in runs if 'first_s' in d]
                batch = [d['total_s'] for d in runs if d['status']=='ok']
                summary.append(dict(case=name, causes=info['causes'], method=method,
                    first_returns=len(first), batches=len(batch),
                    median_first_s=median(first) if first else '',
                    median_batch_s=median(batch) if batch else '',
                    outcomes='|'.join(d['status'] for d in runs)))
    file = out/'summary.csv'
    if write:
        with file.open('w',newline='') as f:
            w = csv.DictWriter(f, fieldnames=summary[0].keys())
            w.writeheader()
            w.writerows(summary)
    else:
        with file.open() as f:
            if list(csv.DictReader(f)) != [{k:str(v) for k,v in row.items()} for row in summary]:
                raise ValueError('summary mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', type=Path, required=True)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--case', choices=FILES)
    parser.add_argument('--overlay', choices=('six','all'))
    parser.add_argument('--method')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    a = parser.parse_args()
    if a.method:
        try:
            worker(a)
        except MemoryError as e:
            emit(status='limit',reason=str(e))
        return
    if a.verify:
        summarize(a.verify,a.graphs,False)
        return
    import networkx, dd, dd.cudd
    if a.out is None or a.cpu not in os.sched_getaffinity(0):
        parser.error('specify --out and an available CPU')
    os.environ.update(PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    a.out.mkdir(parents=True,exist_ok=False)
    env = dict(platform=platform.platform(), python=sys.version, cpu=a.cpu,
               networkx=networkx.__version__, dd=dd.__version__, cudd=dd.cudd.__version__,
               timeout_s=TIMEOUT, address_space_mib=MEMORY, repeats=3,
               sha256=hashes(), graphs=FILES)
    if Path('/proc/cpuinfo').exists():
        env['processor']=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                               if l.startswith('model name')),None)
    (a.out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    with (a.out/'trials.jsonl').open('w') as f:
        for name, overlay, method, rep in order():
            row = run_trial(a,name,overlay,method,rep)
            f.write(json.dumps(row)+'\n')
            f.flush()
            print(name,overlay,method,rep,row['status'],row['stage'],row.get('total_s'),flush=True)
    summarize(a.out,a.graphs,True)


if __name__ == '__main__':
    main()
