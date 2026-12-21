"""Compare the conditional-table BDD with enumeration of causes and links."""
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'revision')]
from model import Instance

try:
    from dd import cudd
except ImportError:
    cudd = None
else:
    from onaka import compile_onaka
    from two_bdd import compile_two_bdd


def network():
    links = [('sa', 'yx', .9), ('sa', 'z', .8), ('ab', 'xzy', .7),
             ('bt', 'y', .6), ('at', '', .5)]
    return Instance(dict(nodes=list('sabt'),
        risks=[dict(id=r, q=q) for r, q in zip('xyz', [.17, .29, .41])],
        edges=[dict(id=str(j), u=u, v=v, p=p, risks=list(causes))
               for j, ((u, v), causes, p) in enumerate(links)]))


def enumerate_pairs(model, terminals, params, tables=None):
    def states(probabilities):
        ps = [Fraction(str(p)) for p in probabilities]
        for bits in product((0, 1), repeat=len(ps)):
            yield bits, prod(p if bit else 1-p for p, bit in zip(ps, bits))

    r = u = Fraction(0)
    for bits, w in states([params['q:'+a] for a in model.risks]):
        active = {a for a, bit in zip(model.risks, bits) if bit}
        survival = []
        for e in model.edges:
            if tables is None:
                survival.append(params['p:'+e.id] if active.isdisjoint(e.risks) else 0)
            else:
                row = sum(1 << i for i, a in enumerate(e.risks) if a in active)
                survival.append(tables[e.id][row])
        for live, weight in states(survival):
            neighbors = {v: [] for v in model.nodes}
            for e, up in zip(model.edges, live):
                if up:
                    neighbors[e.u].append(e.v)
                    neighbors[e.v].append(e.u)
            seen = set()
            todo = [terminals[0]]
            while todo:
                v = todo.pop()
                if v not in seen:
                    seen.add(v)
                    todo.extend(neighbors[v])
            if seen.issuperset(terminals):
                r += w * weight
            else:
                u += w * weight
    return float(r), float(u)


@unittest.skipIf(cudd is None, 'requires dd.cudd')
class TestOnaka(unittest.TestCase):
    def check_pair(self, actual, expected):
        for x, y in zip(actual, expected, strict=True):
            self.assertAlmostEqual(x, y, delta=2e-15)

    def test_hard_disable(self):
        model = network()
        full = compile_onaka(model)
        self.assertEqual(full.stats['auxiliary_variables'], 4 + 2 + 8 + 2 + 1)
        reduced = compile_two_bdd(model)
        for overrides in ({}, {'q:x': 0, 'q:y': 1, 'p:1': 1, 'p:4': 0},
                          {'q:z': 0, 'p:1': 1, 'p:4': 1}, {'q:x': 1, 'q:z': 1}):
            params = model.parameters() | overrides
            expected = enumerate_pairs(model, (model.s, model.t), params)
            self.check_pair(full.evaluate(params), expected)
            self.check_pair(reduced.evaluate(params), expected)

    def test_conditional_tables(self):
        model = network()
        # The first edge lists y before x. The two singleton rows differ.
        tables = {'0': [.98, .73, .26, .12], '1': [.67, 0],
                  '2': [1, .64, .37, .15, .81, .4, .11, .03],
                  '3': [.78, .45], '4': [.95]}
        for pins in (('s', 't'), ('s', 'b', 't'), model.nodes):
            solver = compile_onaka(model, terminals=pins)
            for overrides in ({}, {'q:x': 1, 'q:y': 0}, {'q:y': 1, 'q:z': 1}):
                params = model.parameters() | overrides
                expected = enumerate_pairs(model, pins, params, tables)
                self.check_pair(solver.evaluate(params, tables), expected)
            params = model.parameters()
            self.check_pair(solver.evaluate(params), enumerate_pairs(model, pins, params))

    def test_outage_below_machine_precision(self):
        model = Instance(dict(nodes=['s', 't'], edges=[
            dict(id=k, u='s', v='t', p=1 - 2**-32) for k in ('a', 'b')]))
        self.assertEqual(compile_onaka(model).evaluate(model.parameters()), (1., 2**-64))


if __name__ == '__main__':
    unittest.main()
