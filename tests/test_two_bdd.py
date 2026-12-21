"""Check the two-diagram weighted count against direct enumeration."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'revision')]
from baselines import brute_force
import check_xing
from model import Instance

try:
    from dd import cudd
except ImportError:
    cudd = None
else:
    from two_bdd import compile_two_bdd


@unittest.skipIf(cudd is None, 'requires dd.cudd')
class TestTwoBDD(unittest.TestCase):
    def test_overlapping_causes(self):
        def network(p, q):
            links = [('sa', 'xy'), ('sa', 'z'), ('at', 'x'), ('st', 'yz'), ('ab', '')]
            return Instance(dict(nodes=list('sabt'), s='s', t='t',
                risks=[dict(id=k, q=v) for k, v in zip('xyz', q)],
                edges=[dict(id=str(j), u=u, v=v, p=p[j], risks=list(risks))
                       for j, ((u, v), risks) in enumerate(links)]))

        model = network([.75, .5, .25, .875, .125], [.25, .125, .5])
        solver = compile_two_bdd(model)
        for case in (model, network([1]*5, [0]*3), network([1]*5, [1]*3),
                     network([0, 1, 1, 0, 0], [0, 1, 0]), model):
            expected = brute_force(case, rational=True)
            r, u = solver.evaluate(case.parameters())
            self.assertEqual(r, expected['reliability'])
            self.assertEqual(u, expected['unreliability'])

    def test_small_outage(self):
        model = Instance(dict(nodes=['s', 't'], edges=[
            dict(id=k, u='s', v='t', p=1 - 2**-32) for k in ('a', 'b')]))
        r, u = compile_two_bdd(model).evaluate(model.parameters())
        self.assertEqual(r, 1.)
        self.assertEqual(u, 2**-64)

    def test_disconnected(self):
        model = Instance(dict(nodes=['s', 'a', 't'], risks=[dict(id='x', q=.25)],
            edges=[dict(id='e', u='s', v='a', p=.5, risks=['x'])]))
        r, u = compile_two_bdd(model).evaluate(model.parameters())
        self.assertEqual((r, u), (0., 1.))

    def test_xing_example(self):
        values = check_xing.evaluate(compile_two_bdd)
        check_xing.check('two_bdd', values, check_xing.enumerate_outages())


if __name__ == '__main__':
    unittest.main()
