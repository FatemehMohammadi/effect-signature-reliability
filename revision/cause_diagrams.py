"""Common-cause decomposition for independent hard-disable causes.

Xing (2008), Sec. IV, doi:10.1109/TSMCA.2007.909493, with perfect
coverage. Each full cause assignment has its own link evaluation graph.
A single link ROBDD is cofactored to obtain the reduced graphs.

The second construction implements the principle in the abstract of Mo
and Xing (2013), doi:10.1177/1748006X13487659. Pairing consecutive causes
and restricting a link ROBDD are our choices. This is an independent
variant of the shared-diagram approach.
"""
from math import fsum
from baselines import compile_bdd
from model import Instance


def _link_problem(model):
    stripped = Instance(dict(model.data, risks=[], edges=[
        dict(e, risks=[]) for e in model.data['edges']]))
    base = compile_bdd(stripped, variable_order='interleaved',
                       elimination_order='min_degree', dynamic_reordering=False)
    names = [base.bdd.var_at_level(i) for i in range(len(model.edges))]
    assert [base.keys[k] for k in names] == ['p:'+e.id for e in model.edges]
    masks = {r: {} for r in model.risks}
    for name, edge in zip(names, model.edges):
        for risk in edge.risks:
            masks[risk][name] = False
    return base, [masks[r] for r in model.risks]


def _probabilities(q):
    """Weights indexed by the assignment with the first bit least significant."""
    w = [1.]
    for p in q:
        w = [v*(1-p) for v in w] + [v*p for v in w]
    return w


class _Diagram:
    def __init__(self, model, base, limit):
        self.pkeys = tuple('p:'+e.id for e in model.edges)
        self.qkeys = tuple('q:'+r for r in model.risks)
        self.edges = []       # indices 0 and 1 are false and true
        self.blocks = []      # negative indices address the cause nodes
        self.limit = limit
        self.stats = dict(input_link_nodes=len(base.root), assignments=1 << len(model.risks))

    def copy_links(self, bdd, node, memo):
        # CUDD can complement an arc. Include its sign in the memo key
        # and propagate it to both children before evaluating their masses.
        if node == bdd.false:
            return 0
        if node == bdd.true:
            return 1
        if node in memo:
            return memo[node]
        level, lo, hi = bdd.succ(node)
        if node.negated:
            lo, hi = ~lo, ~hi
        a = self.copy_links(bdd, lo, memo)
        b = self.copy_links(bdd, hi, memo)
        if len(self.edges)+len(self.blocks) >= self.limit:
            raise MemoryError('evaluation graph limit')
        k = len(self.edges)+2
        self.edges.append((level, a, b))
        memo[node] = k
        return k

    def link_values(self, params):
        p = [params[k] for k in self.pkeys]
        r, u = [0., 1.], [1., 0.]
        for i, lo, hi in self.edges:
            x = p[i]
            r.append((1-x)*r[lo] + x*r[hi])
            u.append((1-x)*u[lo] + x*u[hi])
        return r, u


class _Separate(_Diagram):
    def evaluate(self, params):
        r, u = self.link_values(params)
        w = _probabilities(params[k] for k in self.qkeys)
        return (fsum(x*r[j] for x, j in zip(w, self.roots)),
                fsum(x*u[j] for x, j in zip(w, self.roots)))


def compile_separate(model, limit=5_000_000):
    """Build one residual link decision graph per complete assignment."""
    base, masks = _link_problem(model)
    obj = _Separate(model, base, limit)
    obj.roots = []
    for assignment in range(1 << len(masks)):
        if len(obj.roots) >= limit:
            raise MemoryError('assignment root limit')
        restrict = {}
        bits = assignment
        while bits:
            bit = bits & -bits
            restrict.update(masks[bit.bit_length()-1])
            bits -= bit
        root = base.bdd.let(restrict, base.root) if restrict else base.root
        # Each reduced problem owns its evaluator, even for equal roots.
        obj.roots.append(obj.copy_links(base.bdd, root, {}))
    obj.stats.update(link_nodes=len(obj.edges), assignment_roots=len(obj.roots))
    return obj


class _Shared(_Diagram):
    def evaluate(self, params):
        r, u = self.link_values(params)
        q = [params[k] for k in self.qkeys]
        w = [_probabilities(q[i:i+2]) for i in range(0, len(q), 2)]
        n = len(self.blocks)
        r.extend([0.]*n)
        u.extend([0.]*n)
        for k, (group, children) in enumerate(self.blocks, 1):
            weights = w[group]
            r[-k] = fsum(x*r[j] for x, j in zip(weights, children))
            u[-k] = fsum(x*u[j] for x, j in zip(weights, children))
        return r[self.root], u[self.root]


def compile_shared(model, limit=5_000_000):
    """Build a reduced multivalued cause prefix above shared link ROBDDs."""
    base, masks = _link_problem(model)
    obj = _Shared(model, base, limit)
    bdd = base.bdd
    groups = []
    for i in range(0, len(masks), 2):
        a = masks[i]
        if i+1 == len(masks):
            groups.append(({}, a))
        else:
            b = masks[i+1]
            groups.append(({}, a, b, a | b))
    visited, unique, links = {}, {}, {}

    def visit(i, f):
        if f == bdd.false:
            return 0
        if f == bdd.true:
            return 1
        if i == len(groups):
            return obj.copy_links(bdd, f, links)
        key = (i, f)
        if key in visited:
            return visited[key]
        children = tuple(visit(i+1, bdd.let(d, f) if d else f) for d in groups[i])
        if all(j == children[0] for j in children):
            root = children[0]
        else:
            label = (i, children)
            if label not in unique:
                if len(obj.blocks)+len(obj.edges) >= limit:
                    raise MemoryError('evaluation graph limit')
                obj.blocks.append(label)
                unique[label] = -len(obj.blocks)
            root = unique[label]
        visited[key] = root
        return root

    obj.root = visit(0, base.root)
    obj.stats.update(link_nodes=len(obj.edges), cause_nodes=len(obj.blocks),
                     prefix_states=len(visited), groups=len(groups))
    del visit
    return obj
