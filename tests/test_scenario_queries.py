"""Independent checks of conditioning, pruning, and access-design semantics."""
import unittest
from copy import deepcopy
from fractions import Fraction
from model import Instance
from baselines import brute_force
from tree_engine import solve_tree
from scenario_queries import (with_access_design, prune_relevant, remap_catalog,
                              evaluate_conditioned, independent_parameters,
                              independent_landing_weather_parameters)


class ScenarioQueriesTests(unittest.TestCase):
    def setUp(self):
        self.instance = Instance({'nodes': ['s', 'a', 't', 'z'], 's': 's', 't': 't',
            'risks': [{'id': 'shared', 'q': .2}],
            'edges': [{'id': 'sa', 'u': 's', 'v': 'a', 'p': .8, 'risks': ['shared']},
                      {'id': 'at', 'u': 'a', 'v': 't', 'p': .9, 'risks': []},
                      {'id': 'st', 'u': 's', 'v': 't', 'p': .7, 'risks': []},
                      {'id': 'az', 'u': 'a', 'v': 'z', 'p': .6, 'risks': ['shared']}]})

    def test_conditioning_against_fraction_enumeration(self):
        outcomes = [{'edges': [], 'probability': Fraction(1, 2)},
                    {'edges': [0, 2], 'probability': Fraction(1, 3)},
                    {'edges': [1, 3], 'probability': Fraction(1, 6)}]
        expected_r, expected_u = Fraction(0), Fraction(0)
        for outcome in outcomes:
            data = deepcopy(self.instance.data)
            for i in outcome['edges']:
                data['edges'][i]['p'] = 0
            result = brute_force(Instance(data), rational=True)
            expected_r += outcome['probability'] * result['reliability']
            expected_u += outcome['probability'] * result['unreliability']
        compiled = solve_tree(self.instance, compile=True)
        for scalar in (True, False):
            for batch in (1, 2, 32):
                result = evaluate_conditioned(compiled['circuit'], compiled['roots'],
                    self.instance, outcomes, scalar=scalar, batch_size=batch)
                self.assertAlmostEqual(result['reliability'], float(expected_r), places=14)
                self.assertAlmostEqual(result['unreliability'], float(expected_u), places=14)
        self.assertEqual(expected_r + expected_u, 1)

    def test_block_chain_preserves_shared_cause_and_parallel_edges(self):
        data = deepcopy(self.instance.data)
        data['edges'].append({'id': 'st2', 'u': 's', 'v': 't', 'p': .4, 'risks': ['shared']})
        original = Instance(data)
        reduced, indices = prune_relevant(original)
        self.assertEqual(indices, [0, 1, 2, 4])
        self.assertEqual(reduced.q['shared'], .2)
        self.assertEqual(brute_force(original, rational=True)['reliability'],
                         brute_force(reduced, rational=True)['reliability'])

    def test_access_does_not_remove_landing_risk(self):
        network = Instance({'nodes': ['a', 'b'], 's': 'a', 't': 'b',
            'risks': [{'id': 'landing:a', 'q': .2}],
            'edges': [{'id': 'ab', 'u': 'a', 'v': 'b', 'p': 1, 'risks': ['landing:a']}]})
        design = with_access_design(network, ['a'], ['b'])
        result = brute_force(design, rational=True)
        self.assertEqual(result['reliability'], Fraction(4, 5))
        self.assertEqual(design.edges[0], network.edges[0])
        self.assertTrue(all(e.p == 1 and not e.risks for e in design.edges[1:]))

    def test_footprint_aggregation_preserves_counts(self):
        catalog = {'denominator': 10, 'outcomes': [
            {'disabled_edges': [0, 3], 'count': 2},
            {'disabled_edges': [0], 'count': 3},
            {'disabled_edges': [3], 'count': 5}]}
        outcomes = remap_catalog(catalog, [0, 1, 2])
        self.assertEqual(outcomes, [
            {'edges': [], 'count': 5, 'probability': Fraction(1, 2)},
            {'edges': [0], 'count': 5, 'probability': Fraction(1, 2)}])

    def test_marginal_weather_and_background_product(self):
        outcomes = [{'edges': [], 'probability': Fraction(3, 4)},
                    {'edges': [0, 1], 'probability': Fraction(1, 4)}]
        parameters = independent_parameters(self.instance, outcomes)
        self.assertAlmostEqual(parameters['p:sa'], .8 * .8 * .75)
        self.assertAlmostEqual(parameters['p:at'], .9 * .75)
        self.assertAlmostEqual(parameters['p:st'], .7)

    def test_disconnected_preprocessing_retains_terminals(self):
        instance = Instance({'nodes': ['s', 't'], 'edges': [], 'risks': [], 's': 's', 't': 't'})
        reduced, indices = prune_relevant(instance)
        self.assertEqual(indices, [])
        self.assertEqual((reduced.s, reduced.t), ('s', 't'))

    def test_independent_landing_weather_retains_shared_background(self):
        instance = Instance({'nodes': ['s', 't'], 's': 's', 't': 't',
            'risks': [{'id': 'landing:s', 'q': .1}, {'id': 'cable:x', 'q': .2}],
            'edges': [{'id': 'a', 'u': 's', 'v': 't', 'p': .8, 'risks': ['landing:s', 'cable:x']},
                      {'id': 'b', 'u': 's', 'v': 't', 'p': .9, 'risks': ['landing:s']}]})
        outcomes = [{'edges': [], 'probability': Fraction(3, 4)},
                    {'edges': [0, 1], 'probability': Fraction(1, 4)}]
        values = independent_landing_weather_parameters(instance, outcomes)
        self.assertAlmostEqual(values['q:landing:s'], 1 - .9 * .75)
        self.assertEqual(values['q:cable:x'], .2)
        self.assertEqual(values['p:a'], .8)
        compiled = solve_tree(instance, compile=True)
        actual = compiled['circuit'].evaluate(values, compiled['roots'])
        expected = evaluate_conditioned(compiled['circuit'], compiled['roots'], instance, outcomes)
        self.assertAlmostEqual(actual[0], expected['reliability'], places=14)
        self.assertAlmostEqual(actual[1], expected['unreliability'], places=14)
        with self.assertRaises(ValueError):
            independent_landing_weather_parameters(instance,
                [{'edges': [0], 'probability': Fraction(1)}])


if __name__ == '__main__':
    unittest.main()
