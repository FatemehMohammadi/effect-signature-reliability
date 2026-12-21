"""Conditional link tables in two BDDs, Onaka et al. (2022), §III-C.

doi:10.1109/GLOBECOM48099.2022.10001640, Eqs. (3)–(5).
Every row has its own auxiliary variable, including deterministic rows.
"""
from model import schedule
from two_bdd import _connectivity, _Counts


def _terminals(model, pins, bdd, links, limit):
    if set(pins) == {model.s, model.t}:
        return _connectivity(model, bdd, links, limit)
    # Boolean transitive closure for a general terminal set.
    reach = {(v, v): bdd.true for v in model.nodes}
    for e, x in zip(model.edges, links):
        reach[e.u, e.v] = reach[e.v, e.u] = reach.get((e.u, e.v), bdd.false) | x
    for v in model.nodes:
        neighbors = [u for u in model.nodes if u != v and (u, v) in reach]
        for j, a in enumerate(neighbors):
            for b in neighbors[j+1:]:
                path = reach[a, v] & reach[v, b]
                reach[a, b] = reach[b, a] = reach.get((a, b), bdd.false) | path
        if len(bdd) > limit:
            raise MemoryError('connectivity BDD limit')
    f = bdd.true
    for v in pins[1:]:
        f &= reach.get((pins[0], v), bdd.false)
    return f


class ConditionalCounts:
    def __init__(self, counts, keys, causes):
        self.counts = counts
        self.keys = keys
        self.causes = causes
        self.stats = counts.stats

    def evaluate(self, params, tables=None):
        """Return reliability and outage. With no tables, any active cause disables its link.

        tables[e.id][mask] gives the conditional survival probability.
        Bit i denotes the occurrence of e.risks[i]. The empty row is mask 0.
        """
        weights = {k: params[k] for k in self.causes}
        if tables is not None and tables.keys() != self.keys.keys():
            raise ValueError('one table per link required')
        for edge, keys in self.keys.items():
            row = ((params['p:' + edge],) + (0.,)*(len(keys)-1)
                   if tables is None else tables[edge])
            if len(row) != len(keys):
                raise ValueError(f'wrong number of rows for {edge}')
            weights.update(zip(keys, row))
        if not all(0 <= p <= 1 for p in weights.values()):
            raise ValueError('invalid probability')
        return self.counts.evaluate(weights)


def compile_onaka(model, terminals=None, limit=5_000_000):
    """Compile the two conjunctions using the given link order."""
    from dd import cudd
    pins = (model.s, model.t) if terminals is None else tuple(map(str, terminals))
    if not pins or not set(pins).issubset(model.nodes):
        raise ValueError('invalid terminal set')
    nrows = sum(1 << len(e.risks) for e in model.edges)
    if nrows > limit:
        raise MemoryError('conditional table limit')
    bdd = cudd.BDD()
    bdd.configure(reordering=False)
    keys = []

    def variable(key):
        name = 'x' + str(len(keys))
        bdd.add_var(name)
        keys.append(key)
        return bdd.var(name)

    causes, rows, links, row_keys = {}, [], [], {}
    for step in schedule(model)[0]:
        for c, _ in step['new_risks']:
            causes[c] = variable('q:' + c)
        e = model.edges[step['edge']]
        row_keys[e.id] = [(e.id, mask) for mask in range(1 << len(e.risks))]
        rows.append([variable(k) for k in row_keys[e.id]])
        links.append(variable(None))  # Both link literals have weight one.

    f = _terminals(model, pins, bdd, links, limit)
    g = bdd.true
    for e, aux, x in reversed(list(zip(model.edges, rows, links))):
        # The local causes select exactly one row. Equality to that row
        # is the conjunction of all guarded equalities in Eq. (5).
        selected = aux
        for c in e.risks:
            selected = [bdd.ite(causes[c], hi, lo)
                        for lo, hi in zip(selected[::2], selected[1::2])]
        g &= bdd.apply('equiv', x, selected[0])
        if len(bdd) > limit:
            raise MemoryError('correlation BDD limit')
    success = g & f
    if len(bdd) > limit:
        raise MemoryError('success BDD limit')
    failure = g & ~f
    if len(bdd) > limit:
        raise MemoryError('failure BDD limit')
    stats = dict(auxiliary_variables=nrows, connectivity_nodes=len(f),
                 relation_nodes=len(g), success_nodes=len(success),
                 failure_nodes=len(failure))
    counts = _Counts(bdd, (success, failure), keys, stats, limit)
    return ConditionalCounts(counts, row_keys, ['q:' + c for c in causes])
