"""Two-diagram weighted model counting for hard-disable causes.

Onaka et al., GLOBECOM 2022, doi:10.1109/GLOBECOM48099.2022.10001640.
For the variable placement and weights see Nakamura et al., JP2024011067A.
We derive the link equivalence from the conditional survival law.
"""
import heapq
from model import schedule


def _connectivity(model, bdd, links, limit):
    adj = {v: {} for v in model.nodes}
    for edge, link in zip(model.edges, links):
        u, v = edge.u, edge.v
        adj[u][v] = adj[v][u] = adj[u].get(v, bdd.false) | link
    pins = {model.s, model.t}
    heap = [(len(adj[v]), v) for v in adj if v not in pins]
    heapq.heapify(heap)
    while heap:
        degree, v = heapq.heappop(heap)
        if v not in adj or degree != len(adj[v]):
            continue
        neighbors = list(adj[v])
        for i, a in enumerate(neighbors):
            for b in neighbors[i+1:]:
                path = adj[v][a] & adj[v][b]
                adj[a][b] = adj[b][a] = adj[a].get(b, bdd.false) | path
        for a in neighbors:
            del adj[a][v]
            if a not in pins:
                heapq.heappush(heap, (len(adj[a]), a))
        del adj[v]
        if len(bdd) > limit:
            raise MemoryError('connectivity BDD limit')
    return adj[model.s].get(model.t, bdd.false)


class _Counts:
    def __init__(self, bdd, roots, keys, stats, limit):
        self.stats = stats
        self.nodes = []
        ids = {int(bdd.true): 1, int(bdd.false): 0}

        def visit(f):
            k = int(f)
            if k in ids:
                return ids[k]
            level, lo, hi = bdd.succ(f)
            if f.negated:
                lo, hi = ~lo, ~hi
            left, right = visit(lo), visit(hi)
            if len(self.nodes) >= limit:
                raise MemoryError('weighted evaluation graph limit')
            self.nodes.append((keys[level], left, right))
            ids[k] = len(self.nodes)+1
            return ids[k]

        self.roots = tuple(visit(f) for f in roots)
        self.stats['evaluation_nodes'] = len(self.nodes)

    def evaluate(self, parameters):
        values = [0., 1.]
        for key, lo, hi in self.nodes:
            if key is None:
                # A satisfying path fixes every actual link. Neither literal
                # is probabilistic. A skipped primitive has total weight one.
                values.append(values[lo] + values[hi])
            else:
                p = parameters[key]
                values.append((1-p)*values[lo] + p*values[hi])
        return values[self.roots[0]], values[self.roots[1]]


def compile_two_bdd(model, limit=5_000_000):
    """Conjoin the link-state relation with connectivity and disconnection."""
    from dd import cudd
    bdd = cudd.BDD()
    bdd.configure(reordering=False)
    keys = []

    def variable(key):
        name = 'x' + str(len(keys))
        bdd.add_var(name)
        keys.append(key)
        return bdd.var(name)

    causes, residuals, links = {}, [], []
    for step in schedule(model)[0]:
        for cause, _ in step['new_risks']:
            causes[cause] = variable('q:'+cause)
        edge = model.edges[step['edge']]
        residuals.append(variable('p:'+edge.id))
        links.append(variable(None))

    connected = _connectivity(model, bdd, links, limit)
    relation = bdd.true
    for edge, residual, link in reversed(list(zip(model.edges, residuals, links))):
        live = residual
        for cause in edge.risks:
            live &= ~causes[cause]
        relation &= bdd.apply('equiv', link, live)
        if len(bdd) > limit:
            raise MemoryError('correlation BDD limit')
    success = relation & connected
    if len(bdd) > limit:
        raise MemoryError('success BDD limit')
    failure = relation & ~connected
    if len(bdd) > limit:
        raise MemoryError('failure BDD limit')
    stats = dict(connectivity_nodes=len(connected), relation_nodes=len(relation),
                 success_nodes=len(success), failure_nodes=len(failure))
    return _Counts(bdd, (success, failure), keys, stats, limit)
