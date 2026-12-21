"""Small exact checks for the separate and shared cause diagrams."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'revision')]
from baselines import brute_force
from cause_diagrams import compile_separate, compile_shared
from model import Instance

try:
    from dd import cudd
except ImportError:
    cudd = None


@unittest.skipIf(cudd is None, 'requires dd.cudd')
class TestDiagrams(unittest.TestCase):
    def compare(self, endpoints, footprints, n):
        def network(p, q):
            return Instance(dict(nodes=['s','a','b','t'],s='s',t='t',
                risks=[dict(id=f'r{k}',q=q[k]) for k in range(n)],
                edges=[dict(id=str(j),u=u,v=v,p=p[j],risks=[f'r{i}' for i in footprints[j]])
                       for j,(u,v) in enumerate(endpoints)]))
        m=len(endpoints)
        original=network([.7]*m,[.2]*n)
        solvers=[compile_separate(original),compile_shared(original)]
        for p,q in [([.2+.1*j for j in range(m)],[.05+.13*j for j in range(n)]),
                    ([1.]*m,[0.]*n),([1.]*m,[1.]*n),
                    ([float(j%2) for j in range(m)],[float(j%2) for j in range(n)])]:
            instance=network(p,q)
            expected=brute_force(instance,rational=True)
            for s in solvers:
                r,u=s.evaluate(instance.parameters())
                self.assertAlmostEqual(r,float(expected['reliability']),delta=2e-14)
                self.assertAlmostEqual(u,float(expected['unreliability']),delta=2e-14)

    def test_overlap_parallel_odd(self):
        self.compare(['sa','sa','at','ab','bt'],[(0,1),(2,),(0,3),(1,),(2,4)],5)

    def test_repeated_and_unused(self):
        self.compare(['sa','at','sb','bt'],[(0,1),(0,1),(2,),()],4)

    def test_constant_and_no_causes(self):
        self.compare(['sa','ab'],[(0,),()],1)
        self.compare(['sa','at'],[(),()],0)


if __name__=='__main__':
    unittest.main()
