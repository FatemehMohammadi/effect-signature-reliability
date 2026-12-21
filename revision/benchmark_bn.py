#!/usr/bin/env python3
"""Capped exact discrete Bayesian-network bucket-elimination baseline.

Uses Bernoulli roots for causes and residual edges. A deterministic Boolean
circuit for two-terminal connectivity is encoded as binary Bayesian-network
CPDs. Dense sum-product variable elimination marginalizes that network.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter

TIMEPOINTS=(0,1,10,25,100)
CASES=('fig2','abilene','span2_3x12','span2_3x24','span2_4x24','span12_3x24','matched_overlap','matched_distinct')


class FactorLimit(RuntimeError):
    def __init__(self,width,limit):
        self.width=width
        self.limit=limit
        super().__init__(f"An intermediate factor needs {2**width:,} entries.")


def circuit(model):
    """Boolean elimination of physical vertices in stable min-degree order.

    Each set of surviving physical edges induces exactly one assignment
    to the auxiliary gates. Constants are simplified only structurally.
    """
    gate_desc=[]
    roots={}
    sharing={}
    def primitive(name):
        i=len(gate_desc)
        roots[i]=name
        gate_desc.append(None)
        return i
    fail={a:primitive('q:'+a) for a in model.risks}
    survive={e.id:primitive('p:'+e.id) for e in model.edges}
    def node(op,a,b=-1):
        if op in ('and','or'):
            if a==b: return a
            if a>b: a,b=b,a
        key=(op,a,b)
        if key not in sharing:
            sharing[key]=len(gate_desc)
            gate_desc.append(key)
        return sharing[key]
    adj={v:{} for v in model.nodes}
    for e in model.edges:
        up=survive[e.id]
        for a in sorted(e.risks):
            up=node('and',up,node('not',fail[a]))
        u,v=e.u,e.v
        if v in adj[u]: up=node('or',adj[u][v],up)
        adj[u][v]=adj[v][u]=up
    pins={model.s,model.t}
    while len(adj)>2:
        v=min((w for w in adj if w not in pins),key=lambda w:(len(adj[w]),w))
        neigh=sorted(adj[v])
        for a,b in combinations(neigh,2):
            new=node('and',adj[v][a],adj[v][b])
            if b in adj[a]: new=node('or',adj[a][b],new)
            adj[a][b]=adj[b][a]=new
        for a in neigh: del adj[a][v]
        del adj[v]
    target=adj[model.s].get(model.t)
    if target is None:
        return None,{},{}
    reachable={target}
    for i in range(len(gate_desc)-1,-1,-1):
        if i not in reachable or gate_desc[i] is None: continue
        _,u,v=gate_desc[i]; reachable.add(u)
        if v>=0: reachable.add(v)
    return target,{i:roots[i] for i in reachable&roots.keys()},{
        i:gate_desc[i] for i in sorted(reachable-roots.keys())
    }


def plan(model,entry_cap):
    import numpy as np
    target,roots,gates=circuit(model)
    if target is None:
        return lambda p:(0.,1.),dict(bn_variables=0,bn_primitive_roots=0,bn_gates=0,peak_factor_entries=1)
    scopes=[]; tables={}
    for i,name in sorted(roots.items()):
        scopes.append((i,))
        tables[len(scopes)-1]=name
    for i,(op,a,b) in gates.items():
        parents=(a,) if op=='not' else (a,b)
        scope=tuple(sorted((i,)+parents))
        arrays=np.indices((2,)*len(scope))
        state={k:arrays[j] for j,k in enumerate(scope)}
        if op=='not': val=1-state[a]
        elif op=='and': val=state[a] & state[b]
        else: val=state[a] | state[b]
        scopes.append(scope)
        tables[len(scopes)-1]=np.asarray(state[i]==val,dtype=np.float64)
    graph={i:set() for i in (*roots,*gates)}
    touching=defaultdict(set)
    for k,s in enumerate(scopes):
        for i in s:
            graph[i].update(set(s)-{i})
            touching[i].add(k)
    steps=[]; stored=set(range(len(scopes))); peak=1
    def fill(i):
        neighbors=graph[i]
        # Missing edges are counted twice. Integer tie breakers are stable.
        return sum(len(neighbors-graph[j])-1 for j in neighbors),len(neighbors),i
    while len(graph)>1:
        choices=(i for i in graph if i!=target and (1<<(len(graph[i])+1))<=entry_cap)
        i=min(choices,key=fill,default=None)
        if i is None:
            raise FactorLimit(min(len(v)+1 for k,v in graph.items() if k!=target),
                              entry_cap)
        current=tuple(sorted(touching.pop(i)))
        joined=tuple(sorted({a for k in current for a in scopes[k]}))
        assert set(joined)==graph[i]|{i}
        peak=max(peak,1<<len(joined))
        new=tuple(v for v in joined if v!=i)
        reshapes=[]
        for k in current:
            reshapes.append((k,tuple(2 if v in scopes[k] else 1 for v in joined)))
            for v in scopes[k]:
                if v!=i: touching[v].remove(k)
        label=len(scopes); scopes.append(new)
        steps.append((tuple(reshapes),joined.index(i),label))
        stored.difference_update(current); stored.add(label)
        neighbors=graph.pop(i)
        for v in neighbors:
            graph[v].discard(i)
            graph[v].update(neighbors-{v})
            touching[v].add(label)
    remainder=tuple(sorted(stored))
    def evaluate(pr):
        vals={k:np.array((1-pr[v],pr[v])) if isinstance(v,str) else v for k,v in tables.items()}
        for incoming,axis,out in steps:
            tensors=iter(incoming)
            label,shape=next(tensors)
            prod=vals.pop(label).reshape(shape)
            for label,shape in tensors:
                prod=prod*vals.pop(label).reshape(shape)
            vals[out]=prod.sum(axis=axis)
        z=np.ones(2,dtype=np.float64)
        for k in remainder: z*=vals[k]
        return float(z[1]),float(z[0])
    return evaluate,dict(bn_variables=len(roots)+len(gates),bn_primitive_roots=len(roots),bn_gates=len(gates),
                         peak_factor_entries=peak)


def helpers(args):
    sys.path.insert(0,str(args.repo/'src'))
    sys.path.insert(0,str(args.benchmark_script.parent))
    from benchmark_exact import load_case,vectors
    return load_case,vectors


def worker(args):
    # Import NumPy and model dependencies before timing. Timed setup includes
    # constructing the BN and planning a reusable elimination schedule.
    import numpy
    load_case,vectors=helpers(args)
    model=load_case(args.case,args.repo,args.abilene)
    parameters=list(vectors(model))
    os.sched_setaffinity(0,{args.cpu})
    resource.setrlimit(resource.RLIMIT_AS,(args.memory_mb*1024**2,)*2)
    print(json.dumps({'stage':'compile'}),flush=True)
    t0=perf_counter()
    try:
        evaluate,stats=plan(model,args.entries)
    except FactorLimit as e:
        print(json.dumps({'status':'factor_cap','elapsed_seconds':perf_counter()-t0,'required_factor_entries_lower_bound':2**e.width,
                          'peak_factor_entry_limit':e.limit}),flush=True)
        return
    compile_time=perf_counter()-t0
    values=[]; cumulative={}
    for i,p in enumerate(parameters):
        r,u=evaluate(p)
        if not (0<=r<=1+1e-10 and 0<=u<=1+1e-10 and abs(r+u-1)<1e-10):
            raise ArithmeticError(f'{args.case}: normalization error {r,u}')
        values.append([r,u])
        if i in TIMEPOINTS:
            cumulative[str(i)]=perf_counter()-t0
            print(json.dumps({'stage':'evaluate','index':i,'cumulative_seconds':cumulative,
                              'nominal_probabilities':values[0],'compile_seconds':compile_time,**stats}),flush=True)
    print(json.dumps({'status':'ok','cumulative_seconds':cumulative,'nominal_probabilities':values[0],
                      'compile_seconds':compile_time,'probabilities':values,
                      'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**stats}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--benchmark-script',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--abilene',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--timeout',type=float,default=18.)
    p.add_argument('--memory-mb',type=int,default=2048)
    p.add_argument('--entries',type=int,default=2**23)
    p.add_argument('--cpu',type=int,default=min(os.sched_getaffinity(0)))
    p.add_argument('--case',choices=CASES,nargs='+')
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:
        a.case=a.case[0]
        worker(a)
        return
    a.out.mkdir(parents=True,exist_ok=True)
    refs={}
    for line in a.reference.read_text().splitlines():
        x=json.loads(line)
        if x.get('status')=='ok': refs.setdefault(x['case'],x['probabilities'])
    lines=[]
    exe=[sys.executable,__file__,'--repo',str(a.repo),'--reference',str(a.reference),
         '--benchmark-script',str(a.benchmark_script),'--abilene',str(a.abilene),
         '--out',str(a.out),'--worker','--cpu',str(a.cpu),
         '--entries',str(a.entries),'--memory-mb',str(a.memory_mb)]
    env={**os.environ,'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    for n in range(a.repeat):
        for case in a.case or CASES:
            status={}
            try:
                x=subprocess.run(exe+['--case',case],capture_output=True,timeout=a.timeout,text=True,env=env)
                batches=x.stdout.splitlines()
                if not x.returncode: status=json.loads(batches[-1])
                else:
                    status=dict(status='error',returncode=x.returncode,diagnostic=x.stderr[-1500:],
                                progress=json.loads(batches[-1]) if batches else {})
            except subprocess.TimeoutExpired as e:
                batches=(e.stdout or b'').decode().splitlines()
                status=dict(status='timeout',progress=json.loads(batches[-1]) if batches else {})
            check=status if status.get('nominal_probabilities') is not None else status.get('progress',{})
            if check.get('nominal_probabilities') is not None:
                actual = status.get('probabilities',[check['nominal_probabilities']])
                expected=refs[case][:len(actual)]
                er=max(abs(x-y) for v,w in zip(actual,expected) for x,y in zip(v,w))
                ue=max(abs(v[1]-w[1]) for v,w in zip(actual,expected))
                if er>2e-10 or ue>1e-12: raise ArithmeticError(f'{case} {er} {ue}')
                status.update(max_reference_abs_error=er,max_reference_U_abs_error=ue,checked_queries=len(actual))
            status.update(case=case,replicate=n)
            lines.append(status)
            print(case,n,status['status'],check.get('cumulative_seconds',{}),flush=True)
    (a.out/'bn_raw.jsonl').write_text('\n'.join(json.dumps(x) for x in lines)+'\n')
    rows=[]
    for case in a.case or CASES:
        attempts=[x for x in lines if x['case']==case]
        first=[x if x.get('nominal_probabilities') is not None else x.get('progress',{}) for x in attempts]
        final=[x for x in attempts if x['status']=='ok']
        row=dict(case=case,attempts=len(attempts),statuses=';'.join(x['status'] for x in attempts),
                 completes=len(final),time_cap_s=a.timeout,address_space_cap_mib=a.memory_mb,entry_cap=a.entries)
        row['first_evaluations']=sum('0' in x.get('cumulative_seconds',{}) for x in first)
        for at in TIMEPOINTS:
            time=[x['cumulative_seconds'][str(at)] for x in first if str(at) in x.get('cumulative_seconds',{})]
            if time: row[f'first_plus_{at}_s']=statistics.median(time)
        for name in ('bn_variables','peak_factor_entries','nominal_probabilities'):
            val=[x[name] for x in first if name in x]
            if val: row[name]=val[0]
        limits=[x['required_factor_entries_lower_bound'] for x in attempts if 'required_factor_entries_lower_bound' in x]
        if limits: row['required_factor_entries_lower_bound']=min(limits)
        if final: row['peak_rss_mib']=statistics.median(x['peak_rss_mib'] for x in final)
        for name in ('max_reference_abs_error','max_reference_U_abs_error'):
            values=[x[name] for x in attempts if name in x]
            if values: row[name]=max(values)
        rows.append(row)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (a.out/'bn_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,keys); w.writeheader(); w.writerows(rows)
    manifest=dict(python=sys.version,platform=platform.platform(),cpu=a.cpu,method='dense binary BN bucket elimination with min-fill schedule',
                  numpy=__import__('numpy').__version__,raw_reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                  abi_graphml_sha256=hashlib.sha256(a.abilene.read_bytes()).hexdigest())
    (a.out/'bn_environment.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': main()
