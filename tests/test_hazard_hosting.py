"""Exhaustive structural oracle for single-hazard fixed-tree placement."""
from fractions import Fraction
import itertools
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from baselines import brute_force
from branch_effects import BranchBudgetExceeded, compile_branch_effects
from hazard_hosting import attach_hazard, minimize_hazard_width
from model import Instance


def _model():
    return Instance(dict(nodes=['s', 'a', 't'], s='s', t='t',
        risks=[dict(id='x', q=.25), dict(id='y', q=.5)], edges=[
            dict(id='sa', u='s', v='a', p=.75, risks=['x']),
            dict(id='at', u='a', v='t', p=.5, risks=['y']),
            dict(id='st', u='s', v='t', p=.5, risks=['x', 'y'])]))


def _tree(model, seed, extra_factors=()):
    rng = random.Random(seed)
    nodes = ([{'kind': 'edge', 'edge': i} for i in range(len(model.edges))] +
             [{'kind': 'factor', 'factor': name}
              for name in (*model.risks, *extra_factors)])
    if not nodes:
        nodes.append({'kind': 'unit'})
    rng.shuffle(nodes)
    pending = list(range(len(nodes)))
    while len(pending) > 1:
        left = pending.pop(rng.randrange(len(pending)))
        right = pending.pop(rng.randrange(len(pending)))
        nodes.append({'kind': 'join', 'children': [left, right]})
        pending.append(len(nodes) - 1)
    return {'nodes': nodes, 'root': pending[0], 'layout': 'test-random'}


def _hazard(masks):
    return {'id': 'weather', 'outcomes': [
        {'edges': [i for i in range(3) if mask & (1 << i)],
         'probability': Fraction(1, len(masks))} for mask in masks]}


def _enumerated_width(model, hazards, tree):
    """Independent oracle: enumerate primitive outcomes, not domain recurrences."""
    supports = {risk: 0 for risk in model.risks}
    for i, edge in enumerate(model.edges):
        for risk in edge.risks:
            supports[risk] |= 1 << i
    outcomes = {risk: (0, mask) for risk, mask in supports.items()}
    for hazard in hazards:
        masks = {sum(1 << i for i in set(outcome['edges']))
                 for outcome in hazard['outcomes']}
        masks.add(0)
        outcomes[hazard['id']] = tuple(sorted(masks))
    factor_ids = list(outcomes)
    assignments = [dict(zip(factor_ids, choices)) for choices in
                   itertools.product(*(outcomes[name] for name in factor_ids))]
    edges, factors, maximum = [], [], 1
    all_edges = (1 << len(model.edges)) - 1
    for node in tree['nodes']:
        if node['kind'] == 'edge':
            edge_set, factor_set = 1 << node['edge'], set()
        elif node['kind'] == 'factor':
            edge_set, factor_set = 0, {node['factor']}
        elif node['kind'] == 'unit':
            edge_set, factor_set = 0, set()
        else:
            a, b = node['children']
            edge_set, factor_set = edges[a] | edges[b], factors[a] | factors[b]
        edges.append(edge_set)
        factors.append(factor_set)
        incoming, outgoing = set(), set()
        for assignment in assignments:
            internal = external = 0
            for factor, footprint in assignment.items():
                if factor in factor_set:
                    internal |= footprint
                else:
                    external |= footprint
            incoming.add(external & edge_set)
            outgoing.add(internal & (all_edges ^ edge_set))
        maximum = max(maximum, len(incoming) * len(outgoing))
    return maximum


def _conditioned(model, hazards):
    reliability, outage = Fraction(0), Fraction(0)
    for choices in itertools.product(*(hazard['outcomes'] for hazard in hazards)):
        disabled, weight = set(), Fraction(1)
        for choice in choices:
            disabled.update(choice['edges'])
            weight *= choice['probability']
        data = {**model.data, 'edges': [dict(edge, p=0 if i in disabled else edge['p'])
                                       for i, edge in enumerate(model.data['edges'])]}
        direct = brute_force(Instance(data))
        reliability += weight * direct['reliability']
        outage += weight * direct['unreliability']
    return reliability, outage


class HazardHostingTests(unittest.TestCase):
    def test_all_three_edge_footprint_families_and_every_host(self):
        model = _model()
        # 128 families: the empty outcome plus every subset of the seven
        # nonempty footprints. Three structurally different fixed trees.
        for family_code in range(1 << 7):
            masks = [0] + [mask for mask in range(1, 8)
                           if family_code & (1 << (mask - 1))]
            hazard = _hazard(masks)
            for seed in (3, 14, 91):
                background = _tree(model, seed)
                choice = minimize_hazard_width(model, hazard,
                                                background_decomposition=background)
                expected = tuple(_enumerated_width(model, [hazard],
                    attach_hazard(background, 'weather', host))
                    for host in range(len(background['nodes'])))
                self.assertEqual(choice.candidate_widths, expected,
                                 (family_code, seed))
                self.assertEqual(choice.width, min(expected))
                self.assertEqual(choice.host, expected.index(min(expected)))
                self.assertEqual(choice.stats['candidate_hosts'], 9)

    def test_compiled_probability_with_categorical_background(self):
        model = _model()
        background_hazard = {'id': 'background', 'outcomes': [
            {'edges': [0, 1], 'probability': Fraction(1, 3)},
            {'edges': [2], 'probability': Fraction(2, 3)}]}
        # Neither list contains an empty outcome: the structural zero option
        # must be included in signatures while preserving the exact law.
        hazard = _hazard([1, 3, 6, 7])
        expected = _conditioned(model, [background_hazard, hazard])
        for seed in (2, 19, 41):
            background = _tree(model, seed, ['background'])
            choice = minimize_hazard_width(model, hazard,
                background_hazards=[background_hazard],
                background_decomposition=background)
            all_widths = tuple(_enumerated_width(model, [background_hazard, hazard],
                attach_hazard(background, 'weather', host))
                for host in range(len(background['nodes'])))
            self.assertEqual(choice.candidate_widths, all_widths)
            compiled = compile_branch_effects(model, [background_hazard, hazard],
                                               choice.decomposition)
            self.assertEqual(compiled.stats['max_signature_product'], choice.width)
            self.assertEqual(compiled.evaluate(rational=True), expected)

    def test_empty_graph_duplicate_footprints_and_fixed_zero_outcomes(self):
        model = Instance(dict(nodes=['s', 't'], edges=[], risks=[], s='s', t='t'))
        hazard = {'id': 'weather', 'outcomes': [
            {'edges': [], 'probability': Fraction(1)},
            {'edges': [], 'probability': Fraction(0)}]}
        choice = minimize_hazard_width(model, hazard,
                                        background_decomposition=_tree(model, 0))
        self.assertEqual((choice.host, choice.width, choice.candidate_widths),
                         (0, 1, (1,)))
        compiled = compile_branch_effects(model, [hazard], choice.decomposition)
        self.assertEqual(compiled.evaluate(rational=True), (Fraction(0), Fraction(1)))

    def test_resource_caps_and_identifier_validation(self):
        model, hazard = _model(), _hazard(list(range(8)))
        background = _tree(model, 91)
        for cap in ({'signature_limit': 2}, {'total_signature_limit': 5},
                    {'operation_limit': 1}):
            observed = []
            for _ in range(2):
                with self.assertRaises(BranchBudgetExceeded) as caught:
                    minimize_hazard_width(model, hazard,
                        background_decomposition=background, **cap)
                observed.append((caught.exception.phase, caught.exception.quantity,
                                 caught.exception.observed, caught.exception.limit))
            self.assertEqual(observed[0], observed[1])
        with self.assertRaises(ValueError):
            minimize_hazard_width(model, {**hazard, 'id': 'x'},
                                   background_decomposition=background)


if __name__ == '__main__':
    unittest.main(verbosity=2)
