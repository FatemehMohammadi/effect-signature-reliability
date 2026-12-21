"""Independent rational checks of incoming/outgoing failure effects at joins."""
from fractions import Fraction
import itertools
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'revision'))
from event_tree_diagnostics import tree_key
from baselines import brute_force
from branch_effects import (BranchBudgetExceeded, build_event_decomposition,
                            compile_branch_effects, solve_branch_effects)
from model import Instance
from tree_engine import solve_tree


def _model():
    return Instance(dict(nodes=['s', 'a', 'b', 't'], s='s', t='t',
        risks=[dict(id='x', q=.25), dict(id='y', q=.5)], edges=[
            dict(id='sa', u='s', v='a', p=.75, risks=['x']),
            dict(id='at', u='a', v='t', p=.5, risks=['y']),
            dict(id='sb', u='s', v='b', p=.5, risks=['x', 'y']),
            dict(id='bt', u='b', v='t', p=.75, risks=[])]))


def _random_tree(model, rng, hazard_ids=()):
    nodes = ([dict(kind='edge', edge=i) for i in range(len(model.edges))] +
             [dict(kind='factor', factor=r) for r in (*model.risks, *hazard_ids)])
    rng.shuffle(nodes)
    if not nodes:
        nodes = [dict(kind='unit')]
    pending = list(range(len(nodes)))
    while len(pending) > 1:
        a = pending.pop(rng.randrange(len(pending)))
        b = pending.pop(rng.randrange(len(pending)))
        nodes.append(dict(kind='join', children=[a, b]))
        pending.append(len(nodes)-1)
    return dict(nodes=nodes, root=pending[0], layout='random-supplied')


def _conditioned(model, hazards):
    total_r, total_u = Fraction(0), Fraction(0)
    for outcomes in itertools.product(*(hazard['outcomes'] for hazard in hazards)):
        disabled, weight = set(), Fraction(1)
        for outcome in outcomes:
            disabled.update(outcome['edges'])
            weight *= outcome['probability']
        data = {**model.data, 'edges': [dict(e, p=0 if i in disabled else e['p'])
                                      for i, e in enumerate(model.data['edges'])]}
        reference = brute_force(Instance(data))
        total_r += weight * reference['reliability']
        total_u += weight * reference['unreliability']
    return total_r, total_u


class BranchEffectTests(unittest.TestCase):
    def test_binary_cross_join_causes_all_layouts(self):
        model = _model()
        reference = brute_force(model)
        rng = random.Random(91223)
        layouts = [build_event_decomposition(model, layout=name) for name in
                   ('minfill_lca', 'minfill_first', 'minfill_root')]
        layouts += [_random_tree(model, rng) for _ in range(20)]
        keys = [tree_key(tree, model) for tree in layouts]
        self.assertEqual(len(set(keys[:3])), 1)
        self.assertEqual(len(set(keys)), 21)
        for layout in layouts:
            result = solve_branch_effects(model, decomposition=layout, rational=True,
                                          audit_tables=True)
            self.assertEqual(result['reliability'], reference['reliability'])
            self.assertEqual(result['unreliability'], reference['unreliability'])
            self.assertGreater(result['conditional_tables_checked'], 0)

    def test_random_primitive_enumeration_and_tree_agreement(self):
        rng = random.Random(800177)
        for trial in range(40):
            vertices = [str(i) for i in range(rng.randrange(2, 6))]
            pairs = list(itertools.combinations(vertices, 2))
            rng.shuffle(pairs)
            risks = ['a', 'b', 'c'][:rng.randrange(4)]
            model = Instance(dict(nodes=vertices, s=vertices[0], t=vertices[-1],
                risks=[dict(id=r, q=rng.choice([0, .25, .5, 1])) for r in risks],
                edges=[dict(id=str(i), u=a, v=b, p=rng.choice([0, .25, .75, 1]),
                            risks=[r for r in risks if rng.random() < .5])
                       for i, (a, b) in enumerate(pairs[:rng.randrange(min(6, len(pairs))+1)])]))
            reference = brute_force(model)
            result = solve_branch_effects(model, decomposition=_random_tree(model, rng),
                                          rational=True, audit_tables=True)
            ordinary = solve_tree(model, rational=True)
            with self.subTest(trial=trial):
                self.assertEqual(result['reliability'], reference['reliability'])
                self.assertEqual(result['unreliability'], reference['unreliability'])
                self.assertEqual(result['reliability'], ordinary['reliability'])

    def test_arbitrary_joint_categorical_footprints(self):
        model = _model()
        # Non-nested and overlapping outcomes of ONE factor: mutually exclusive.
        hazards = [dict(id='weather', outcomes=[
            dict(edges=[0, 3], probability=Fraction(1, 3)),
            dict(edges=[1, 2], probability=Fraction(1, 6)),
            dict(edges=[0, 1, 2], probability=Fraction(1, 2))]),
            dict(id='other', outcomes=[
                dict(edges=[], probability=Fraction(3, 4)),
                dict(edges=[2, 3], probability=Fraction(1, 4))])]
        expected = _conditioned(model, hazards)
        rng = random.Random(17171)
        for _ in range(12):
            layout = _random_tree(model, rng, ['weather', 'other'])
            result = solve_branch_effects(model, hazards, layout, rational=True,
                                          audit_tables=True)
            compiled = compile_branch_effects(model, hazards, layout)
            self.assertEqual((result['reliability'], result['unreliability']), expected)
            self.assertEqual(compiled.evaluate(rational=True), expected)
            self.assertAlmostEqual(compiled.evaluate()[0], float(expected[0]), 13)

    def test_categorical_reuse_and_primitive_endpoint_gradients(self):
        model = _model()
        hazards = [dict(id='weather', supports=[[0], [1, 2]],
                        probabilities=[Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)])]
        compiled = compile_branch_effects(model, hazards)
        for p, q in ((0, 0), (1, 1), (1, 0), (.5, .25)):
            parameters = {key: p if key.startswith('p:') else q
                          for key in model.parameters()}
            parameters.update({'h:weather:0': 0, 'h:weather:1': 1, 'h:weather:2': 0})
            outputs, gradient = compiled.evaluate(parameters, gradient=True)
            expected = solve_branch_effects(model, hazards, parameters=parameters, rational=True)
            self.assertAlmostEqual(outputs[0], float(expected['reliability']), 13)
            self.assertAlmostEqual(sum(outputs), 1, 13)
            for key in model.parameters():
                low, high = dict(parameters), dict(parameters)
                low[key], high[key] = 0, 1
                delta = compiled.evaluate(high, rational=True)[0] - compiled.evaluate(low, rational=True)[0]
                self.assertAlmostEqual(gradient[key], float(delta), 13)

    def test_parallel_edges_isolated_vertex_and_unused_factor(self):
        model = Instance(dict(nodes=['s', 't', 'unused'], s='s', t='t',
            risks=[dict(id='unused', q=.5), dict(id='both', q=.25)], edges=[
                dict(id='a', u='s', v='t', p=.5, risks=['both']),
                dict(id='b', u='s', v='t', p=.75, risks=['both'])]))
        result = solve_branch_effects(model, rational=True, audit_tables=True)
        self.assertEqual(result['reliability'], Fraction(21, 32))
        self.assertEqual(result['reliability'], brute_force(model)['reliability'])

    def test_invalid_layouts_probabilities_and_deterministic_caps(self):
        model = _model()
        layout = build_event_decomposition(model)
        invalid = dict(layout, nodes=layout['nodes'][:-1])
        with self.assertRaises(ValueError):
            compile_branch_effects(model, decomposition=invalid)
        with self.assertRaises(ValueError):
            compile_branch_effects(model, hazards=[dict(id='bad', supports=[[99]], probabilities=[0, 1])])
        with self.assertRaises(ValueError):
            compile_branch_effects(model, hazards=[dict(id='bad', supports=[[0]], probabilities=[.2, .7])])
        for cap in ({'signature_limit': 1}, {'state_limit': 1},
                    {'operation_limit': 1}, {'gate_limit': 2}):
            observed = []
            for _ in range(2):
                with self.assertRaises(BranchBudgetExceeded) as caught:
                    compile_branch_effects(model, **cap)
                observed.append((caught.exception.phase, caught.exception.quantity,
                                 caught.exception.observed, caught.exception.limit))
            self.assertEqual(observed[0], observed[1])
        compiled = compile_branch_effects(model, hazards=[dict(id='w', supports=[[0]],
                                        probabilities=[Fraction(1, 2), Fraction(1, 2)])])
        with self.assertRaises(ValueError):
            compiled.evaluate({'h:w:0': Fraction(1, 2) + Fraction(1, 10**14)}, rational=True)
        empty = Instance(dict(nodes=['s', 't'], edges=[], risks=[], s='s', t='t'))
        with self.assertRaises(BranchBudgetExceeded):
            compile_branch_effects(empty, gate_limit=1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
