"""Small independent checks on the root events, cofactoring and weights."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'src'), str(HERE.parent/'revision')]
from model import Instance
from baselines import brute_force
from mo_xing import compile_mo_xing
try:
    from dd import cudd
except ImportError:
    cudd = None


def network(footprints):
    return Instance(dict(nodes=['s', 'a', 't'], s='s', t='t',
        risks=[dict(id=str(j), q=.125) for j in range(len(footprints))],
        edges=[dict(id=str(i), u=u, v=v, p=p, risks=[
            str(j) for j, mask in enumerate(footprints) if i in mask])
            for i, ((u, v), p) in enumerate(zip(['sa','at','st'], [.75, .5, .875]))]))


@unittest.skipIf(cudd is None, 'requires dd.cudd')
class TestMoXing(unittest.TestCase):
    def test_single_event_root(self):
        for masks in [[], [{0, 1}], [{0}, {0}, set()], [{0, 1}, {1, 2}, {0}, {1}, {2}]]:
            m = network(masks)
            d = compile_mo_xing(m)
            self.assertEqual(len(d.roots), 2**len(masks))
            expected = brute_force(m, rational=True)
            self.assertEqual(d.evaluate(m.parameters()),
                             (expected['reliability'], expected['unreliability']))
            for i in range(len(d.roots)):
                params = m.parameters()
                weights = [int(j == i) for j in range(len(d.roots))]
                for k, key in enumerate(d.qkeys):
                    params[key] = (i >> k) & 1
                self.assertEqual(d.evaluate(params), d.evaluate_joint(m.parameters(), weights))

    def test_repeated_roots(self):
        d = compile_mo_xing(network([{0}, {0}, set()]))
        self.assertEqual(len(set(d.roots)), 2)
        self.assertEqual(d.roots[1], d.roots[3])
        self.assertEqual(d.roots[:4], d.roots[4:])

    def test_dependent(self):
        m = network([{0}, {2}])
        d = compile_mo_xing(m)
        # Both causes occur together or neither does.
        r = 0.875 + .125*.75*.5
        self.assertEqual(d.evaluate_joint(m.parameters(), [.75, 0, 0, .25]),
                         (.75*r, 1 - .75*r))
        for law in ([1, 0], [1, 0, -.1, .1], [.25, .25, 0, 0]):
            with self.assertRaises(ValueError):
                d.evaluate_joint(m.parameters(), law)

    def test_exclusive(self):
        m = network([{0}, {2}])
        d = compile_mo_xing(m, exclusive=True)
        self.assertEqual(len(d.roots), 3)
        r = .75*(.875 + .125*.75*.5) + .125*.875 + .125*.75*.5
        self.assertEqual(d.evaluate(m.parameters()), (r, 1-r))

    def test_event_budget(self):
        with self.assertRaises(MemoryError):
            compile_mo_xing(network([set()]*23))


if __name__ == '__main__':
    unittest.main()
