#!/usr/bin/env python3
"""Compare the branching compiler with CUDD and assignment control."""
import argparse, csv, hashlib, itertools, json, os, platform, resource, statistics, subprocess, sys
from pathlib import Path
from time import perf_counter

TIMEPOINTS=(0,1,10,25,100)
CONFIGS=('effects_first','cudd_min_degree','cudd_sift','assignment')
FULL_CASES=('fig2','span2_3x12','span2_3x24','span2_3x36','span2_4x24',
            'span12_3x24','span12_3x36','matched_overlap','matched_distinct','abilene','access_000')

def activate(repo):
    sys.path.insert(0,str(repo/'src'))

def load_case(case, repo, topology):
    from benchmark_families_v2 import grid_strip
    from model import Instance
    if case=='fig2':
        F=[('s','0'),('0','1'),('s','2'),('2','1'),('1','3'),('3','4'),('4','t'),('3','5'),('5','t')]
        M=(('a',),('c',),('b',),(),(),('a','b'),(),('c',),())
        return Instance(dict(name=case,nodes=['s','0','1','2','3','4','5','t'],s='s',t='t',
              edges=[dict(id=f'e{i+1}',u=u,v=v,p=1.,risks=m) for i,((u,v),m) in enumerate(zip(F,M))],
              risks=[dict(id=k,q=x) for k,x in zip('abc',[.1,.2,.3])]))
    if case.startswith('span') and case!='span12_3x24':
        s,geom=case.split('_'); h,l=map(int,geom.split('x'))
        return grid_strip(h,l,int(s[4:]))
    if case=='span12_3x24':
        path=repo/'data/span12/grid_h3_c24_span12.json'
        data=Instance.load(path)
        # Compare the manifest against the builder used by the original timing driver.
        generated=grid_strip(3,24,12)
        assert tuple(data.edges)==tuple(generated.edges) and data.parameters()==generated.parameters()
        return data
    if case.startswith('matched_'):
        network=grid_strip(3,24,0).data
        risks=[dict(id=f'a{i}',q=.005) for i in range(12)]
        network['risks']=risks; network['name']=case
        byid={e['id']:e for e in network['edges']}
        # Equal span (11 intervening edge columns), 12 causes, four edges per cause.
        # Change repeated footprints only, retaining the graph and probabilities.
        for i,r in enumerate(risks):
            start=2+i//3
            # 4 groups of 3 identical footprints versus 12 distinct footprints.
            row=0 if case=='matched_overlap' else i%3
            for col in (start, start+3, start+7, start+11):
                byid[f'h{col}:{row}']['risks'].append(r['id'])
        return Instance(network)
    if case=='abilene':
        import networkx as nx
        graph=nx.read_graphml(topology).to_undirected()
        edges=sorted({tuple(sorted((str(u),str(v)))) for u,v in graph.edges if u!=v})
        g=nx.Graph(edges)
        pairs=sorted((u,v) for u in g for v in g if u<v)
        s,t=min(pairs,key=lambda st:(-nx.shortest_path_length(g,*st),st))
        # Deliberately hypothetical shared-risk overlay: one two-link cause
        # on the lexicographically first two incident links at every eligible vertex.
        causes={v:[j for j,e in enumerate(edges) if v in e][:2] for v in sorted(g) if g.degree(v)>=2}
        return Instance(dict(name=case,nodes=sorted(g),s=s,t=t,
            edges=[dict(id=f'e{i}',u=u,v=v,p=.995,
                        risks=[f'node:{a}' for a,items in causes.items() if i in items])
                   for i,(u,v) in enumerate(edges)],
            risks=[dict(id=f'node:{v}',q=.005) for v in causes],
            source='Internet Topology Zoo Abilene, undirected simple, synthetic risks'))
    if case=='access_000':
        from scenario_queries import with_access_design, prune_relevant, remap_catalog
        original=Instance.load(repo/'data/realistic_v2/caribbean.json')
        designs=json.loads((repo/'data/hurdat_v3/candidate_regions.json').read_text())['designs']
        target=next(d for d in designs if d['id']=='access_000')
        inst, edge_map=prune_relevant(with_access_design(original,target['source_landings'],target['target_landings']))
        catalog=json.loads((repo/'data/hurdat_v3/caribbean_catalog.json').read_text())['catalogs']['train_34kt_known']
        assert (len(inst.nodes),len(inst.edges),len(inst.risks))==(56,88,54)
        return inst, remap_catalog(catalog,edge_map)
    raise ValueError(case)

def vectors(model):
    yield model.parameters()
    for ef,rf in itertools.product((.10,.20,.35,.50,.70,1.00,1.50,2.00,3.00,5.00),repeat=2):
        yield {**{'p:'+e.id: 1-min(1.,ef*(1-e.p)) for e in model.edges},
               **{'q:'+a: min(1.,rf*model.q[a]) for a in model.risks}}

def worker(args):
    resource.setrlimit(resource.RLIMIT_AS,(args.memory_mb*1024**2,)*2)
    activate(args.repo)
    from baselines import compile_bdd
    from branch_effects import compile_branch_effects
    from tree_engine import solve_tree
    raw=load_case(args.case,args.repo,args.abilene)
    model,outcomes=raw if isinstance(raw,tuple) else (raw,None)
    if outcomes is not None:
        from scenario_queries import as_hazard, evaluate_conditioned
        import numpy
    vectors_ = list(vectors(model))
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    method=args.method
    if method.startswith('cudd_'):
        from dd import cudd  # Exclude Python import overhead on every method.
    print(json.dumps({'stage':'compile'}),flush=True)
    time=perf_counter()
    if method=='effects_first':
        compiled=compile_branch_effects(model,hazards=[as_hazard(outcomes)] if outcomes else None,layout='minfill_first',state_limit=500000,
                     signature_limit=200000,operation_limit=20_000_000,gate_limit=5_000_000)
        ev=compiled.evaluate
        stats=compiled.stats
    elif method=='assignment':
        compiled=solve_tree(model,compile=True,state_limit=500000)
        ev=lambda p:compiled['circuit'].evaluate(p,compiled['roots'])
        if outcomes:
            def ev(p):
                result=evaluate_conditioned(compiled['circuit'],compiled['roots'],model,outcomes,p)
                return result['reliability'],result['unreliability']
        stats={k:v for k,v in compiled.items() if k not in ('circuit','roots','certificate')}
    else:
        compiled=compile_bdd(model,variable_order='interleaved',elimination_order='min_degree',
                             dynamic_reordering=method=='cudd_sift',node_cap=5_000_000)
        ev=compiled.evaluate
        if outcomes:
            class Facade:
                @staticmethod
                def evaluate(parameters, unused_roots):
                    return compiled.evaluate(parameters)
            def ev(p):
                result=evaluate_conditioned(Facade(),None,model,outcomes,p)
                return result['reliability'],result['unreliability']
        stats=compiled.stats
    compile_sec=perf_counter()-time
    print(json.dumps({'stage':'evaluate','compile_seconds':compile_sec}),flush=True)
    out=[]; cumulative={}
    for i,p in enumerate(vectors_):
        if i == 0 and method == 'assignment' and not outcomes:
            # solve_tree already evaluated this unconditioned nominal query.
            value = (compiled['reliability'], compiled['unreliability'])
        else:
            value = ev(p)
        out.append(list(map(float,value)))
        if i in TIMEPOINTS: cumulative[str(i)]=perf_counter()-time
    if any(not (0 <= r < 1+1e-10 and 0 <= u < 1+1e-10 and abs(r+u-1)<1e-10)
           for r,u in out):
        raise ArithmeticError('Result not normalized')
    if args.case=='fig2' and abs(out[0][1]-.098)>1e-13: raise ArithmeticError('Figure 2 exact-reference disagreement')
    return dict(status='ok',case=args.case,method=method,vertices=len(model.nodes),links=len(model.edges),
                causes=len(model.risks),weather_outcomes=len(outcomes or ()),terminals=[model.s,model.t],
                stats=stats,compile_seconds=compile_sec,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                graph_sha256=hashlib.sha256(json.dumps(model.data,sort_keys=True).encode()).hexdigest(),
                cumulative_seconds=cumulative,probabilities=out)

def summarize(rows, out):
    cases=sorted(set(r['case'] for r in rows))
    for case in cases:
        good=[r for r in rows if r['case']==case and r['status']=='ok']
        for left,right in itertools.combinations(good,2):
            discrepancy=max(abs(a-b) for c,d in zip(left['probabilities'],right['probabilities'])
                            for a,b in zip(c,d))
            outage_discrepancy=max(abs(c[1]-d[1]) for c,d in zip(left['probabilities'],right['probabilities']))
            for r in (left,right):
                r['max_crosscheck_abs']=max(r.get('max_crosscheck_abs',0),discrepancy)
                r['max_outage_crosscheck_abs']=max(r.get('max_outage_crosscheck_abs',0),outage_discrepancy)
            if discrepancy>2e-10 or outage_discrepancy>1e-12:
                raise ArithmeticError(f'{case} {left["method"]} {right["method"]}: {discrepancy!r}')
    flat=[]
    for case,method in sorted({(x['case'],x['method']) for x in rows}):
        rr=[r for r in rows if r['case']==case and r['method']==method]
        good=[r for r in rr if r['status']=='ok']
        row=dict(case=case,method=method,runs=len(rr),successful=len(good),
                 statuses=';'.join(r['status'] for r in rr))
        if good:
            first=good[0]; st=first['stats']
            row.update(**{k:first[k] for k in ('vertices','links','causes','weather_outcomes') if k in first},base_U=first['probabilities'][0][1],
                median_compile_s=statistics.median(r['compile_seconds'] for r in good),
                median_peak_rss_mib=statistics.median(r['rss_mib'] for r in good),
                max_crosscheck_abs=max((r.get('max_crosscheck_abs',0) for r in good),default=0),
                max_outage_crosscheck_abs=max((r.get('max_outage_crosscheck_abs',0) for r in good),default=0),
                gates=st.get('gate_count',st.get('gates',st.get('circuit_gates',''))),
                peak_states=st.get('peak_table_states',st.get('peak_states','')),
                bdd_nodes=st.get('bdd_nodes',''),boundary=st.get('max_boundary',st.get('boundary_width','')),
                effect_width=st.get('max_signature_product',''))
            row.update({f'median_first_plus_{n}_s':statistics.median(r['cumulative_seconds'][str(n)] for r in good)
                        for n in TIMEPOINTS})
        flat.append(row)
    keys=list(dict.fromkeys(k for row in flat for k in row))
    with (out/'benchmark_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,keys); w.writeheader(); w.writerows(flat)
    with (out/'benchmark_raw.jsonl').open('w') as f:
        for x in rows: f.write(json.dumps(x,default=str)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--abilene',type=Path)
    p.add_argument('--out',type=Path,default=Path('benchmark_results'))
    p.add_argument('--case',choices=FULL_CASES)
    p.add_argument('--method',choices=CONFIGS)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--timeout',type=float,default=18)
    p.add_argument('--memory-mb',type=int,default=2048)
    p.add_argument('--cpu',type=int)
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:
        try:
            print(json.dumps(worker(a),default=str))
        except MemoryError as e:
            print(json.dumps({'status':'memory_or_algorithm_budget','error':str(e)}))
        return
    a.out.mkdir(parents=True,exist_ok=True)
    cpus=os.sched_getaffinity(0); cpu=min(cpus) if a.cpu is None else a.cpu
    env={**os.environ,'PYTHONHASHSEED':'0','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    configs=[(case,m) for case in ([a.case] if a.case else FULL_CASES)
             for m in ([a.method] if a.method else CONFIGS)
             if (case!='abilene' or a.abilene)
             and (case!='access_000' or a.case=='access_000')
             and (m!='assignment' or case in ('fig2','span12_3x24','access_000'))]
    raw=[]; run_prefix=[sys.executable,__file__,'--repo',str(a.repo),'--worker','--cpu',str(cpu),
                        '--memory-mb',str(a.memory_mb)]
    if a.abilene: run_prefix+=['--abilene',str(a.abilene)]
    for rep in range(a.repeat):
        for case,method in configs:
            rec={'case':case,'method':method,'replicate':rep}
            cmd=run_prefix+['--case',case,'--method',method]
            try:
                x=subprocess.run(cmd,capture_output=True,text=True,timeout=a.timeout,env=env)
                lines=x.stdout.splitlines()
                if not x.returncode: rec.update(json.loads(lines[-1]))
                else: rec.update(status='error',returncode=x.returncode,diagnostic=x.stderr[-1500:],
                                 stage=json.loads(lines[-1]) if lines else None)
            except subprocess.TimeoutExpired as e:
                lines=(e.stdout or b'').decode().splitlines()
                rec.update(status='timeout',stage=json.loads(lines[-1]) if lines else None)
            raw.append(rec)
            print(rep,case,method,rec['status'],rec.get('cumulative_seconds',{}).get('100',''),flush=True)
            with (a.out/'benchmark_progress.jsonl').open('a') as f:
                f.write(json.dumps(rec,default=str)+'\n')
    summarize(raw,a.out)
    names=['src/baselines.py','src/branch_effects.py','src/tree_engine.py','src/engine.py','src/model.py','src/benchmark_families_v2.py','data/span12/grid_h3_c24_span12.json']
    metadata=dict(platform=platform.platform(),cpu_affinity=cpu,python=sys.version,timeout=a.timeout,
                  memory_mib=a.memory_mb,repeat=a.repeat, configs=configs,
                  repo_sha256={k:hashlib.sha256((a.repo/k).read_bytes()).hexdigest() for k in names if (a.repo/k).is_file()},
                  abi_graphml_sha256=hashlib.sha256(a.abilene.read_bytes()).hexdigest() if a.abilene else None)
    if Path('/proc/cpuinfo').exists():
        metadata['cpu_model']=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                                    if s.startswith('model name')),None)
    (a.out/'benchmark_environment.json').write_text(json.dumps(metadata,indent=2)+'\n')

if __name__=='__main__': main()
