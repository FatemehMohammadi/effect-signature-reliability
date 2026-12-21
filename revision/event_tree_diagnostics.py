#!/usr/bin/env python3
"""Check Figure 2 and measure event-tree widths for the fixed access design."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from math import ceil
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

CASES = (
    ("min-fill/first-edge", "minfill_first", False),
    ("min-fill/LCA", "minfill_lca", False),
    ("min-degree/first-edge", "minfill_first", True),
)
CAPS = dict(state_limit=500_000, signature_limit=200_000,
            operation_limit=20_000_000, gate_limit=5_000_000)

def activate(repo):
    sys.path.insert(0, str(repo / 'src'))

def load_case(repo):
    from model import Instance
    from scenario_queries import as_hazard, prune_relevant, remap_catalog, with_access_design
    data = repo / 'data'
    original = Instance.load(data / 'realistic_v2/caribbean.json')
    with (data / 'hurdat_v3/candidate_regions.json').open() as f:
        target = next(d for d in json.load(f)['designs'] if d['id'] == 'access_000')
    inst, mapping = prune_relevant(with_access_design(
        original, target['source_landings'], target['target_landings']))
    with (data / 'hurdat_v3/caribbean_catalog.json').open() as f:
        catalogue = json.load(f)['catalogs']['train_34kt_known']
    outcomes = remap_catalog(catalogue, mapping)
    assert (len(inst.nodes), len(inst.edges), len(inst.risks), len(outcomes)) == (56, 88, 54, 82)
    return inst, as_hazard(outcomes)

def quantiles(xs):
    ordered = sorted(xs)
    return {f'p{pct}': ordered[ceil(len(ordered) * pct / 100) - 1]
            for pct in (25, 50, 75, 90, 95, 99, 100)}

def alternate_decomposition(model, alternate):
    if not alternate:
        return None
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(sorted(model.nodes))
    graph.add_edges_from(sorted({tuple(sorted((e.u, e.v))) for e in model.edges}))
    return nx.algorithms.approximation.treewidth_min_degree(graph)

def profile(model, hazard, layout, alternate):
    from branch_effects import build_event_decomposition, _Budget, _factors, _prepare_events
    tree = build_event_decomposition(
        model, [hazard], physical_decomposition=alternate_decomposition(model, alternate),
        layout=layout)
    factors, _, _ = _factors(model, [hazard])
    budget = _Budget(**CAPS, live_state_limit=2_000_000, total_signature_limit=1_600_000)
    node_rows = []
    norm, _, boundary, incoming, outgoing = _prepare_events(model, factors, tree, budget)
    for idx, (entry, Bx, Ix, Ox) in enumerate(zip(norm, boundary, incoming, outgoing)):
        node_rows.append(dict(node=idx, kind=entry['kind'], boundary_size=len(Bx),
                              incoming=len(Ix), outgoing=len(Ox), signature_product=len(Ix)*len(Ox)))
    subsets = {'all': node_rows, 'joins': [r for r in node_rows if r['kind'] == 'join']}
    measure = {subset: {'nodes': len(sr), **{field: {
        'histogram': dict(sorted(Counter(r[field] for r in sr).items())),
        'quantiles': quantiles(r[field] for r in sr)}
        for field in ('boundary_size', 'signature_product')}} for subset, sr in subsets.items()}
    return node_rows, measure

def tree_key(tree, model):
    """Compare labelled event trees up to exchanges of siblings."""
    def visit(i):
        node = tree['nodes'][i]
        kind = node['kind']
        if kind == 'join':
            return (kind, tuple(sorted(visit(j) for j in node['children'])))
        label = node.get(kind)
        if kind == 'edge' and isinstance(label, int):
            label = model.edges[label].id
        return kind, label
    return visit(tree['root'])


def checks(repo):
    from branch_effects import compile_branch_effects, solve_branch_effects
    from model import Instance
    E = [('s','0'),('0','1'),('s','2'),('2','1'),('1','3'),('3','4'),('4','t'),('3','5'),('5','t')]
    M = (('a',),('c',),('b',),(),(),('a','b'),(),('c',),())
    fig = Instance(dict(name='fig2', nodes=['s','0','1','2','3','4','5','t'], s='s', t='t',
        edges=[dict(id=f'e{i+1}',u=u,v=v,p=1.,risks=m) for i,((u,v),m) in enumerate(zip(E,M))],
        risks=[dict(id=k,q=x) for k,x in zip('abc',[.1,.2,.3])]))
    split = ([f'e{i}' for i in range(1,6)] + ['a','b'], [f'e{i}' for i in range(6,10)] + ['c'])
    nodes = []
    def add(data):
        nodes.append(data)
        return len(nodes)-1
    def bisect(labels):
        if len(labels) == 1:
            name = labels[0]
            return add({'kind':'edge','edge':name} if name.startswith('e') else {'kind':'factor','factor':name})
        cut = len(labels)//2
        return add({'kind':'join','children': [bisect(labels[:cut]), bisect(labels[cut:])]})
    tree = dict(nodes=nodes,root=add({'kind':'join','children':[bisect(xs) for xs in split]}),layout='worked_bisected')
    rational = {'q:a': Fraction(1,10),'q:b': Fraction(1,5),'q:c':Fraction(3,10)}
    target = (Fraction(451,500),Fraction(49,500))
    results = []
    trees = {}
    for mode, cert in [('worked_bisected',tree), *[(t,None) for t in ('minfill_first','minfill_lca','minfill_root')]]:
        layout = mode if cert is None else 'minfill_first'
        circuit = compile_branch_effects(fig, decomposition=cert, layout=layout)
        trees[mode] = tree_key(circuit.decomposition, fig)
        vals = circuit.evaluate(rational, rational=True)
        floating = circuit.evaluate()
        audited = solve_branch_effects(fig, decomposition=cert, layout=layout,
                                      parameters=rational, rational=True, audit_tables=True)
        assert tuple(vals)==(audited['reliability'], audited['unreliability'])==target
        assert max(abs(a-float(b)) for a,b in zip(floating,target))<1e-14
        results.append(dict(layout=mode, rational_R=str(vals[0]), rational_U=str(vals[1]), binary64_R=floating[0],
                           binary64_U=floating[1], rational_conditional_rows_checked=audited['conditional_tables_checked']))
    assert trees['minfill_lca'] == trees['minfill_root']
    assert len(set(trees.values())) == 3
    return results

def worker(args):
    resource.setrlimit(resource.RLIMIT_AS,(2048*1024**2,)*2)
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    from branch_effects import compile_branch_effects, BranchBudgetExceeded
    model, hazard = load_case(args.repo)
    key, layout, alternate = CASES[args.worker]
    nominal = model.parameters()
    extra = [{key: (1 - (1 - value)*s if key.startswith('p:') else value*s) if key.startswith(('p:','q:')) else value
              for key,value in nominal.items()} for s in (.40,.55,.70,.85,1.00,1.15,1.30,1.45,1.60,1.75)]
    started = time.perf_counter()
    try:
        comp = compile_branch_effects(model, [hazard], layout=layout,
                                      physical_decomposition=alternate_decomposition(model, alternate), **CAPS)
        compile_sec = time.perf_counter()-started
        v0 = comp.evaluate()
        first_sec = time.perf_counter()-started
        values = [comp.evaluate(theta) for theta in extra]
        first_plus_ten = time.perf_counter()-started
    except BranchBudgetExceeded as e:
        print(json.dumps(dict(status='budget', variant=key, error=str(e), elapsed=time.perf_counter()-started)))
        return
    print(json.dumps(dict(status='ok', variant=key, compile_s=compile_sec,
                          first_s=first_sec, first_plus_10_s=first_plus_ten, prediction=[v0,*values],
                          stats=comp.stats, rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))

def csv_write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--out', type=Path, default=Path('tree_diagnostics'))
    p.add_argument('--checks-only', action='store_true',
                   help='Run only the public Figure 2 rational and floating-point checks.')
    p.add_argument('--worker', type=int)
    p.add_argument('--cpu', type=int)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--timecap', type=int, default=22)
    a=p.parse_args()
    activate(a.repo)
    if a.worker is not None:
        worker(a)
        return
    if a.checks_only:
        a.out.mkdir(parents=True, exist_ok=True)
        csv_write(a.out/'figure2_rational_checks.csv', checks(a.repo))
        return
    import networkx as nx
    available = sorted(os.sched_getaffinity(0))
    cpu = a.cpu if a.cpu is not None else available[0]
    a.out.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1')
    # Tree shapes depend on deterministic finite-label iteration as in published timing runs.
    if os.environ.get('PYTHONHASHSEED') != '0':
        next_cmd = [sys.executable, __file__, *sys.argv[1:]]
        raise SystemExit('Set PYTHONHASHSEED=0 for the reported layout: '+' '.join(next_cmd))
    model, hazard = load_case(a.repo)
    profiles = {}
    all_rows = []
    for name,layout,alternate in CASES:
        rows, stats = profile(model,hazard,layout,alternate)
        all_rows.extend(dict(variant=name, **row) for row in rows)
        profiles[name] = stats
    csv_write(a.out/'event_node_diagnostics.csv', all_rows)
    (a.out/'event_node_histograms.json').write_text(json.dumps(profiles,indent=2)+'\n')
    rat = checks(a.repo)
    csv_write(a.out/'figure2_rational_checks.csv', rat)
    attempts=[]
    for i in range(a.repeat):
        for j,(label,_,_) in enumerate(CASES):
            try:
                x=subprocess.run([sys.executable,__file__,'--repo',str(a.repo),'--worker',str(j),'--cpu',str(cpu)],
                                 env=env, timeout=a.timecap, check=True, capture_output=True, text=True)
                row=json.loads(x.stdout.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                row=dict(status='timeout',variant=label)
            attempts.append(dict(replicate=i,**row))
    answers = [r['prediction'] for r in attempts if r['status']=='ok']
    agreement = max(abs(a-b) for v in answers for v0, v1 in zip(v,answers[0]) for a,b in zip(v0,v1))
    assert agreement < 2e-10
    summary=[]
    for label,_,_ in CASES:
        rows=[r for r in attempts if r['variant']==label]
        ok=[r for r in rows if r['status']=='ok']
        row=dict(variant=label,attempts=len(rows),completed=len(ok))
        if ok:
            row.update({name:statistics.median(r[name] for r in ok) for name in ('compile_s','first_s','first_plus_10_s','rss_mib')})
            row.update({name:ok[0]['stats'][name] for name in ('event_nodes','physical_frontier_max',
              'max_signature_product','peak_states','peak_live_states','circuit_gates')})
            row['physical_k']=ok[0]['stats']['physical_stats']['physical_treewidth_bound']
        summary.append(row)
    csv_write(a.out/'layout_timing.csv',summary)
    exp = {'protocol':'Times from construction through first or first plus ten evaluations; medians of completed runs. Peak RSS is process high-water mark, includes interpreter/library. All configurations use identical unweighted input graph and cause/footprint sets.', 'cpu':cpu,'python':sys.version,'platform':platform.platform(),'networkx':nx.__version__,'timeout_s':a.timecap,'address_space_bytes':2048*1024**2,'caps':CAPS,'agreement_all_R_U':agreement,'attempts':attempts,'source_hashes':{name:hashlib.sha256((a.repo/name).read_bytes()).hexdigest() for name in ('src/branch_effects.py','src/tree_engine.py','src/scenario_queries.py')}}
    (a.out/'layout_runtime_raw.json').write_text(json.dumps(exp,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
