"""Independent validation and comparison algorithms.

CUDD backend is supplied by dd 0.6.0; by default its variable order is held
fixed and interleaves a cause at its first affected edge with physical edge
variables. An explicit optional dynamic mode enables automatic reordering
during construction and one final reordering pass before DAG extraction.
The Boolean reachability encoding eliminates physical vertices, preserving
all correlations symbolically. It does not enumerate paths.
"""
from __future__ import annotations
from fractions import Fraction
from itertools import product
import heapq
import math
from time import perf_counter
from model import Instance, schedule
from engine import solve


def connected(instance, operational):
    parent = {v: v for v in instance.nodes}
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for e, alive in zip(instance.edges, operational):
        if alive:
            a, b = root(e.u), root(e.v)
            if a != b: parent[a] = b
    return root(instance.s) == root(instance.t)


def brute_force(instance, rational=True, variable_limit=24):
    """Enumerate primitive assignments, independently of frontier logic."""
    params = instance.parameters()
    vals = {k: Fraction(str(v)) if rational else v for k, v in params.items()}
    random_vars = [k for k, v in vals.items() if 0 < v < 1]
    if len(random_vars) > variable_limit: raise ValueError('Brute-force variable limit')
    constant = {k: int(v) for k, v in vals.items() if v in (0, 1)}
    r = Fraction(0) if rational else 0.0
    u = r; count = 0
    start = perf_counter()
    for bits in product((0, 1), repeat=len(random_vars)):
        assignment = {**constant, **dict(zip(random_vars, bits))}
        w = Fraction(1) if rational else 1.0
        for k, bit in zip(random_vars, bits): w *= vals[k] if bit else 1 - vals[k]
        live = [assignment['p:' + e.id] and not any(assignment['q:' + a] for a in e.risks)
                for e in instance.edges]
        if connected(instance, live): r += w
        else: u += w
        count += 1
    return {'reliability': r, 'unreliability': u, 'assignments': count,
            'seconds': perf_counter() - start}


def conditional_instance(instance, mask):
    failed = {a for j, a in enumerate(instance.risks) if (mask >> j) & 1}
    data = {**instance.data, 'risks': [], 'edges': [
        {'id': e.id, 'u': e.u, 'v': e.v, 'p': 0.0 if failed.intersection(e.risks) else e.p, 'risks': []}
        for e in instance.edges]}
    return Instance(data)


def global_conditioning(instance, order=None, max_risks=18):
    """Enumerate every cause state and run independent-edge frontier inference."""
    if len(instance.risks) > max_risks: raise ValueError('Global-conditioning risk cap')
    start = perf_counter(); r = u = 0.0
    for mask in range(1 << len(instance.risks)):
        w = 1.0
        for j, a in enumerate(instance.risks):
            q = instance.q[a]; w *= q if (mask >> j) & 1 else 1 - q
        ans = solve(conditional_instance(instance, mask), order)
        r += w * ans['reliability']; u += w * ans['unreliability']
    return {'reliability': r, 'unreliability': u, 'seconds': perf_counter() - start,
            'assignments': 1 << len(instance.risks)}


class BDDCompiled:
    def __init__(self, bdd, root, keys, stats):
        self.bdd, self.root, self.keys, self.stats = bdd, root, keys, stats
        # Extract a signed DAG, propagating complement edges without 1-R.
        terminal_true, terminal_false = int(bdd.true), int(bdd.false)
        self.true_id, self.false_id = terminal_true, terminal_false
        todo = [root, ~root]; self.records = {}; held = {}
        while todo:
            f = todo.pop(); fid = int(f)
            if fid in self.records or fid in (terminal_true, terminal_false): continue
            level, lo, hi = bdd.succ(f)
            if f.negated: lo, hi = ~lo, ~hi
            name = bdd.var_at_level(level)
            self.records[fid] = (level, keys[name], int(lo), int(hi))
            held[int(lo)] = lo; held[int(hi)] = hi
            todo.extend((lo, hi))
        self.order = sorted(self.records, key=lambda x: self.records[x][0], reverse=True)
        self.root_ids = (int(root), int(~root))
        self.stats['signed_evaluation_nodes'] = len(self.records)
    def evaluate(self, parameters, gradient=False):
        value = {self.true_id: 1.0, self.false_id: 0.0}
        for node in self.order:
            _, key, lo, hi = self.records[node]; p = parameters[key]
            value[node] = (1 - p) * value[lo] + p * value[hi]
        result = [value[n] for n in self.root_ids]
        if not gradient: return result
        adj = {self.root_ids[0]: 1.0}; grad = {key: 0.0 for key in parameters}
        for node in reversed(self.order):
            w = adj.get(node, 0.0)
            if not w: continue
            _, key, lo, hi = self.records[node]; p = parameters[key]
            grad[key] += w * (value[hi] - value[lo])
            adj[lo] = adj.get(lo, 0.0) + w * (1 - p)
            adj[hi] = adj.get(hi, 0.0) + w * p
        return result, grad


def compile_bdd(instance, order=None, variable_order='interleaved', node_cap=5_000_000,
                elimination_order='min_degree', dynamic_reordering=False):
    from dd import cudd
    start = perf_counter(); bdd = cudd.BDD()
    bdd.configure(reordering=bool(dynamic_reordering))
    steps, _ = schedule(instance, order)
    keys = []
    if variable_order == 'risks_first': keys.extend('q:' + a for a in instance.risks)
    for step in steps:
        if variable_order == 'interleaved': keys.extend('q:' + a for a, _ in step['new_risks'])
        keys.append('p:' + instance.edges[step['edge']].id)
    keys = list(dict.fromkeys(keys))
    names = {key: f'x{i}' for i, key in enumerate(keys)}
    bdd.declare(*(names[k] for k in keys))
    variables = {key: bdd.var(name) for key, name in names.items()}
    adj = {v: {} for v in instance.nodes}
    for e in instance.edges:
        f = variables['p:' + e.id]
        for a in e.risks: f &= ~variables['q:' + a]
        old = adj[e.u].get(e.v, bdd.false)
        adj[e.u][e.v] = adj[e.v][e.u] = old | f
    pins = {instance.s, instance.t}
    last_incident = {}
    for i, step in enumerate(steps):
        e = instance.edges[step['edge']]
        last_incident[e.u] = i; last_incident[e.v] = i
    def priority(v):
        return -last_incident.get(v, -1) if elimination_order == 'reverse_frontier' else len(adj[v])
    heap = [(priority(v), v) for v in instance.nodes if v not in pins]; heapq.heapify(heap)
    peak_elimination_degree = 0
    while heap:
        degree, v = heapq.heappop(heap)
        if v not in adj or degree != priority(v): continue
        neighbors = list(adj[v]); peak_elimination_degree = max(peak_elimination_degree, len(neighbors))
        for i, a in enumerate(neighbors):
            for b in neighbors[i+1:]:
                through = adj[v][a] & adj[v][b]
                adj[a][b] = adj[b][a] = adj[a].get(b, bdd.false) | through
        for a in neighbors:
            del adj[a][v]
        del adj[v]
        for a in neighbors:
            if a not in pins: heapq.heappush(heap, (priority(a), a))
        if len(bdd) > node_cap: raise MemoryError('BDD node budget exceeded')
    root = adj[instance.s].get(instance.t, bdd.false)
    if dynamic_reordering:
        bdd.reorder()
    # Freeze node identities before extracting the signed weighted DAG.
    bdd.configure(reordering=False)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); bs = bdd.statistics()
    stats = {'bdd_build_seconds': perf_counter() - start, 'bdd_nodes': len(root),
             'bdd_manager_nodes': len(bdd), 'bdd_peak_nodes': bs.get('peak_live_nodes'),
             'bdd_reported_memory_bytes': bs.get('mem'), 'bdd_variable_order': variable_order,
             'bdd_elimination_max_degree': peak_elimination_degree,
             'bdd_elimination_order': elimination_order,
             'bdd_dynamic_reordering': bool(dynamic_reordering),
             'bdd_reordering_policy': ('automatic during construction plus final reorder; frozen for extraction'
                                       if dynamic_reordering else 'disabled'),
             'bdd_backend': 'dd.cudd 0.6.0, dynamic reordering '+('enabled during construction plus final pass' if dynamic_reordering else 'disabled')}
    obj = BDDCompiled(bdd, root, {v: k for k, v in names.items()}, stats)
    stats['compile_seconds'] = perf_counter() - start
    return obj


def monte_carlo(instance, samples=20000, seed=20261030):
    """Direct iid primitive sampling; Wilson interval for outage probability."""
    import numpy as np
    if samples < 2: raise ValueError('At least two samples are required')
    start = perf_counter(); rng = np.random.default_rng(seed)
    risk_index = {a: i for i, a in enumerate(instance.risks)}
    q = np.array([instance.q[a] for a in instance.risks]); p = np.array([e.p for e in instance.edges])
    failures = 0
    for first in range(0, samples, 1000):
        size = min(1000, samples - first)
        rs = rng.random((size, len(q))) < q
        es = rng.random((size, len(p))) < p
        for j, e in enumerate(instance.edges):
            if e.risks: es[:, j] &= ~rs[:, [risk_index[a] for a in e.risks]].any(axis=1)
        failures += sum(not connected(instance, row) for row in es)
    mean = failures / samples; z = 1.959963984540054
    den = 1 + z*z/samples
    center = (mean + z*z/(2*samples))/den
    radius = z*math.sqrt(mean*(1-mean)/samples+z*z/(4*samples*samples))/den
    return {'unreliability': mean, 'samples': samples, 'outages': failures,
            'ci95_low': center-radius, 'ci95_high': center+radius,
            'seconds': perf_counter()-start, 'seed': seed}


def conditional_monte_carlo(instance, order=None, samples=20000, seed=20261030):
    """Rao-Blackwellized iid sampling of causes; residual-edge inference exact.

    Cached conditional evaluations are part of the reported runtime. The
    confidence interval is a normal-approximation interval, not a certificate.
    """
    import numpy as np
    if samples < 2: raise ValueError('At least two samples are required')
    start = perf_counter(); rng = np.random.default_rng(seed)
    q = np.array([instance.q[a] for a in instance.risks])
    states = rng.random((samples, len(q))) < q
    cache = {}; values = []
    for row in states:
        mask = sum(1 << j for j, bit in enumerate(row) if bit)
        if mask not in cache: cache[mask] = solve(conditional_instance(instance, mask), order)['unreliability']
        values.append(cache[mask])
    mean = float(np.mean(values)); se = float(np.std(values, ddof=1)/math.sqrt(samples))
    return {'unreliability': mean, 'standard_error': se, 'samples': samples,
            'unique_cause_states': len(cache), 'ci95_low': max(0.,mean-1.959963984540054*se),
            'ci95_high': min(1.,mean+1.959963984540054*se),
            'seconds': perf_counter()-start, 'seed': seed}
