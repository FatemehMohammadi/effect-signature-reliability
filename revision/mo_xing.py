"""One common-cause event root above shared component diagrams.

Mo and Xing (2013), pp. 560, 562–564, Table 3 and Eqs. (4)–(5).
https://doi.org/10.1177/1748006X13487659
The network BDD tests survival, so removing a failed component fixes
its variable to zero. A root arc is retained for every admissible event.
"""
from math import fsum, isclose
from cause_diagrams import _Diagram, _link_problem, _probabilities


class EventRoot(_Diagram):
    """Fixed-order CUDD restriction with a shared signed-node index."""

    def __init__(self, base, masks, pkeys, qkeys, exclusive=False, limit=5_000_000):
        n = len(masks)
        if n != len(qkeys):
            raise ValueError('one mask per cause required')
        arity = n + 1 if exclusive else 1 << n
        if arity > limit:
            raise MemoryError('common-cause event arc limit')
        self.pkeys, self.qkeys = tuple(pkeys), tuple(qkeys)
        self.exclusive = exclusive
        self.limit = limit
        self.edges, self.blocks, self.roots = [], [], []
        # The least significant bit corresponds to cause 1. In the
        # exclusive case the outgoing arcs represent none, 1, ..., n.
        memo = {}
        for j in range(arity):
            bits = (1 << (j - 1) if j else 0) if exclusive else j
            failed = {}
            while bits:
                bit = bits & -bits
                failed.update(masks[bit.bit_length() - 1])
                bits -= bit
            # Cofactoring follows the failed branch, removes redundant
            # tests and reuses the CUDD unique table across all events.
            f = base.bdd.let(failed, base.root) if failed else base.root
            self.roots.append(self.copy_links(base.bdd, f, memo))
        self.stats = dict(input_link_nodes=len(base.root), link_nodes=len(self.edges),
                          root_arcs=arity, distinct_children=len(set(self.roots)))

    def _mix(self, params, weights):
        r, u = self.link_values(params)
        return (fsum(w*r[j] for w, j in zip(weights, self.roots)),
                fsum(w*u[j] for w, j in zip(weights, self.roots)))

    def evaluate_joint(self, params, weights):
        """Use a supplied joint distribution over the ordered events."""
        weights = tuple(weights)
        if (len(weights) != len(self.roots) or any(not 0 <= w <= 1 for w in weights)
                or not isclose(fsum(weights), 1., rel_tol=0, abs_tol=1e-13)):
            raise ValueError('invalid common-cause event distribution')
        return self._mix(params, weights)

    def evaluate(self, params):
        q = [params[k] for k in self.qkeys]
        if self.exclusive:
            return self.evaluate_joint(params, [1. - fsum(q)] + q)
        return self._mix(params, _probabilities(q))


def compile_mo_xing(model, *, exclusive=False, limit=5_000_000):
    if not exclusive and 1 << len(model.risks) > limit:
        raise MemoryError('common-cause event arc limit')
    base, masks = _link_problem(model)
    return EventRoot(base, masks, ['p:'+e.id for e in model.edges],
                     ['q:'+r for r in model.risks], exclusive, limit)
