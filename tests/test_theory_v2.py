"""Check the graph constructions and their decomposition certificates."""
import itertools
import sys
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import networkx as nx
from engine import solve
from baselines import brute_force
from model import schedule
from theory_examples import (cubic_edge_order, incidence_runs, two_component_diamonds,
                             endpoint_support_components, nested_cause_ladder,
                             future_union_certificate, paired_edge_cover_network,
                             amplify_paired_causes)


class StrengthenedTheoryTests(unittest.TestCase):
    def test_paired_edge_cover_multigraph_exact_identity(self):
        # Loops cover their incident vertex once, but occupy two of its three
        # edge ends. Parallel source edges remain distinct Boolean variables.
        sources = [
            (2, [(0, 0), (0, 1), (1, 1)], Fraction(5, 8)),
            (2, [(0, 1)] * 3, Fraction(7, 8)),
            (4, [(0, 0), (0, 1), (1, 2), (1, 2), (2, 3), (3, 3)], None),
        ]
        for n, pairs, known_answer in sources:
            with self.subTest(n=n, pairs=pairs):
                model, _ = paired_edge_cover_network(n, pairs)
                covers = 0
                for mask in range(1 << len(pairs)):
                    is_cover = all(any(mask & (1 << i)
                                       for i, edge in enumerate(pairs) if v in edge)
                                   for v in range(n))
                    # Independently test the Boolean reduction for every
                    # source assignment, without the reliability recurrence.
                    surviving_causes = {f'a{i}' for i in range(len(pairs))
                                        if mask & (1 << i)}
                    physical = nx.Graph()
                    physical.add_nodes_from(model.nodes)
                    physical.add_edges_from((e.u, e.v) for e in model.edges
                                            if all(a in surviving_causes for a in e.risks))
                    self.assertEqual(nx.has_path(physical, model.s, model.t), is_cover)
                    covers += is_cover
                exact = Fraction(covers, 1 << len(pairs))
                if known_answer is not None:
                    self.assertEqual(exact, known_answer)
                self.assertEqual(brute_force(model)['reliability'], exact)
                self.assertEqual(solve(model, rational=True)['reliability'], exact)

    def test_paired_edge_cover_multigraph_promises_and_certificate(self):
        sources = [
            (2, [(0, 0), (0, 1), (1, 1)]),
            (2, [(0, 1)] * 3),
            (4, [(0, 0), (0, 1), (1, 2), (1, 2), (2, 3), (3, 3)]),
        ]
        for n, pairs in sources:
            with self.subTest(n=n, pairs=pairs):
                model, certificate = paired_edge_cover_network(n, pairs)
                self.assertEqual(len(model.nodes), 10 * n)
                self.assertEqual(len(model.edges), 12 * n - 1)
                physical = nx.Graph()
                physical.add_nodes_from(model.nodes)
                supports = {a: set() for a in model.risks}
                for e in model.edges:
                    self.assertNotEqual(e.u, e.v)
                    self.assertFalse(physical.has_edge(e.u, e.v))
                    physical.add_edge(e.u, e.v)
                    self.assertEqual(e.p, 1)
                    self.assertLessEqual(len(e.risks), 1)
                    for a in e.risks:
                        supports[a].update((e.u, e.v))
                self.assertLessEqual(max(dict(physical.degree()).values()), 3)
                self.assertEqual(set(model.q.values()), {.5})
                self.assertEqual(set(Counter(a for e in model.edges for a in e.risks).values()), {2})
                self.assertEqual(set(map(len, supports.values())), {4})
                self.assertLessEqual(max(sum(v in support for support in supports.values())
                                         for v in model.nodes), 1)
                for support in supports.values():
                    induced = physical.subgraph(support)
                    self.assertEqual(induced.number_of_edges(), 2)
                    self.assertEqual(sorted(len(c) for c in nx.connected_components(induced)), [2, 2])
                bags = [set(bag) for bag in certificate['bags']]
                tree = nx.Graph()
                tree.add_nodes_from(range(len(bags)))
                tree.add_edges_from(certificate['tree_edges'])
                self.assertTrue(nx.is_tree(tree))
                self.assertEqual(max(map(len, bags)), 3)
                self.assertTrue(all(any({e.u, e.v} <= bag for bag in bags) for e in model.edges))
                for v in model.nodes:
                    containing = [i for i, bag in enumerate(bags) if v in bag]
                    self.assertTrue(containing)
                    self.assertTrue(nx.is_connected(tree.subgraph(containing)))

    def test_fixed_probability_interpolation(self):
        # Two source vertices with three parallel source edges give a cubic
        # source multigraph. Output physical graphs remain simple. Its exact
        # cover polynomial has degree three, so four actual oracle evaluations
        # suffice to check the full interpolation procedure independently.
        base, _ = paired_edge_cover_network(2, [(0, 1)] * 3)
        for q in (.1, .25):
            x, y = [], []
            for copies in range(1, 5):
                model = amplify_paired_causes(base, copies, q=q)
                z = (1 - Fraction(str(q))) ** copies
                exact = solve(model, rational=True)['reliability']
                self.assertEqual(exact, 1 - (1 - z) ** 3)
                self.assertEqual(set(endpoint_support_components(model).values()), {2})
                x.append(z)
                y.append(exact)
            target = Fraction(1, 2)
            interpolated = 0
            for i in range(len(x)):
                basis = Fraction(1)
                for j in range(len(x)):
                    if j != i:
                        basis *= (target - x[j]) / (x[i] - x[j])
                interpolated += y[i] * basis
            self.assertEqual(interpolated, Fraction(7, 8))
        # Also check nonparallel cubic source K4 at two amplification lengths.
        graph = nx.complete_graph(4)
        pairs = list(graph.edges())
        base, _ = paired_edge_cover_network(4, pairs)
        cover_sizes = [mask.bit_count() for mask in range(1 << len(pairs))
                       if all(any(mask & (1 << i) for i, e in enumerate(pairs) if v in e)
                              for v in graph)]
        for copies in (1, 2):
            z = Fraction(3, 4) ** copies
            polynomial = sum(z ** size * (1 - z) ** (len(pairs) - size) for size in cover_sizes)
            self.assertEqual(solve(amplify_paired_causes(base, copies, .25), rational=True)['reliability'],
                             polynomial)

    def test_paired_edge_hardness_promises_and_certificate(self):
        graphs = [nx.complete_graph(4), nx.complete_bipartite_graph(3, 3),
                  nx.cubical_graph(), nx.petersen_graph(),
                  nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))]
        graphs += [nx.random_regular_graph(3, n, seed=770 + n + j)
                   for n in range(4, 51, 2) for j in range(3)]
        for g in graphs:
            model, certificate = paired_edge_cover_network(len(g), list(g.edges()))
            physical = nx.Graph()
            physical.add_nodes_from(model.nodes)
            supports = {a: set() for a in model.risks}
            for e in model.edges:
                self.assertFalse(physical.has_edge(e.u, e.v))
                physical.add_edge(e.u, e.v)
                self.assertEqual(e.p, 1)
                self.assertLessEqual(len(e.risks), 1)
                for a in e.risks:
                    supports[a].update((e.u, e.v))
            self.assertLessEqual(max(dict(physical.degree()).values()), 3)
            self.assertEqual(set(Counter(a for e in model.edges for a in e.risks).values()), {2})
            self.assertEqual(set(endpoint_support_components(model).values()), {2})
            self.assertEqual(set(map(len, supports.values())), {4})
            self.assertLessEqual(max(sum(v in s for s in supports.values()) for v in model.nodes), 1)
            bags = [set(b) for b in certificate['bags']]
            tree = nx.Graph()
            tree.add_nodes_from(range(len(bags)))
            tree.add_edges_from(certificate['tree_edges'])
            self.assertTrue(nx.is_tree(tree))
            self.assertEqual(max(map(len, bags)), 3)
            self.assertTrue(all(any({e.u, e.v} <= bag for bag in bags) for e in model.edges))
            for v in model.nodes:
                containing = [j for j, bag in enumerate(bags) if v in bag]
                self.assertTrue(containing)
                self.assertTrue(nx.is_connected(tree.subgraph(containing)))

    def test_paired_edge_cover_exact_identity(self):
        graphs = [nx.complete_graph(4), nx.complete_bipartite_graph(3, 3),
                  nx.cubical_graph(), nx.petersen_graph(),
                  nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))]
        graphs += [nx.random_regular_graph(3, n, seed=280 + n) for n in (8, 10, 12)]
        for g in graphs:
            pairs = list(g.edges())
            vertex_masks = [sum(1 << j for j, pair in enumerate(pairs) if v in pair) for v in g]
            covers = sum(all(mask & incident for incident in vertex_masks)
                         for mask in range(1 << len(pairs)))
            model, _ = paired_edge_cover_network(len(g), pairs)
            self.assertEqual(solve(model, rational=True)['reliability'],
                             Fraction(covers, 1 << len(pairs)))

    def test_cubic_order_and_all_hardness_promises(self):
        graphs = [nx.complete_graph(4), nx.complete_bipartite_graph(3, 3),
                  nx.cubical_graph(), nx.petersen_graph(),
                  nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))]
        graphs += [nx.random_regular_graph(3, n, seed=1700 + n + j)
                   for n in range(4, 51, 2) for j in range(3)]
        for g in graphs:
            n = len(g)
            ordered = cubic_edge_order(n, list(g.edges()))
            self.assertEqual(set(ordered), {tuple(sorted(e)) for e in g.edges()})
            self.assertTrue(all(c <= 2 for c in incidence_runs(n, ordered)))
            model = two_component_diamonds(n, list(g.edges()))
            self.assertTrue(all(c <= 2 for c in endpoint_support_components(model).values()))
            risk_sizes = Counter(a for e in model.edges for a in e.risks)
            self.assertEqual(set(risk_sizes.values()), {3})
            supports = {a: set() for a in model.risks}
            degree = Counter()
            pairs = set()
            for e in model.edges:
                self.assertEqual(e.p, 1)
                self.assertLessEqual(len(e.risks), 1)
                pair = tuple(sorted((e.u, e.v)))
                self.assertNotIn(pair, pairs)
                pairs.add(pair)
                degree.update((e.u, e.v))
                for a in e.risks:
                    supports[a].update((e.u, e.v))
            self.assertLessEqual(max(degree.values()), 4)
            self.assertLessEqual(max(sum(v in s for s in supports.values()) for v in model.nodes), 2)
            self.assertEqual(set(model.q.values()), {.5})

    def test_exact_counting_identity(self):
        graphs = [nx.complete_graph(4), nx.complete_bipartite_graph(3, 3),
                  nx.cubical_graph(), nx.petersen_graph(),
                  nx.disjoint_union(nx.complete_graph(4), nx.complete_graph(4))]
        graphs += [nx.random_regular_graph(3, n, seed=123 + n) for n in (8, 10, 12)]
        for g in graphs:
            edges = list(g.edges())
            covers = sum(all(mask & (1 << u) or mask & (1 << v) for u, v in edges)
                         for mask in range(1 << len(g)))
            model = two_component_diamonds(len(g), edges)
            answer = solve(model, rational=True)
            self.assertEqual(answer['reliability'], Fraction(covers, 1 << len(g)))

    def test_union_bound_and_input_size_of_nested_ladders(self):
        for direction in ('prefix', 'suffix'):
            for length in (1, 2, 3, 5, 10, 20, 40):
                model = nested_cause_ladder(length, direction=direction)
                certificate = future_union_certificate(model)
                self.assertEqual(sum(len(e.risks) for e in model.edges), length * (length + 1) // 2)
                self.assertLessEqual(certificate['maximum_unions'],
                                     2 if direction == 'suffix' else length + 1)
                _, ordering = schedule(model)
                self.assertEqual(ordering['risk_interface_max'], length)
                self.assertLessEqual(ordering['physical_bag_max'], 5)
                # Exhibit the complete bipartite incidence subgraph explicitly.
                half = length // 2
                if direction == 'suffix':
                    causes = {f'a{i}' for i in range(1, half + 1)}
                    top = [e for e in model.edges if e.id.startswith('top') and int(e.id[3:]) > half]
                else:
                    causes = {f'a{i}' for i in range(half + 1, length + 1)}
                    top = [e for e in model.edges if e.id.startswith('top') and int(e.id[3:]) <= half]
                self.assertTrue(all(causes.issubset(e.risks) for e in top))

    def test_small_nested_ladders_against_primitive_enumeration(self):
        for direction in ('prefix', 'suffix'):
            for length in (1, 2, 3):
                model = nested_cause_ladder(length, p=.8, q=.25, direction=direction)
                self.assertEqual(solve(model, rational=True)['reliability'],
                                 brute_force(model)['reliability'])

    def test_uniform_residual_and_cause_probability_reduction(self):
        from theory_examples import uniformize_paired_probabilities

        source = nx.complete_graph(4)
        base, certificate = paired_edge_cover_network(4, list(source.edges()))
        p0, q0 = Fraction(4, 5), Fraction(1, 7)
        for copies, length in ((1, 2), (2, 3), (2, 4)):
            expanded, parameters = uniformize_paired_probabilities(
                base, copies, length, p=p0, q=q0, certificate=certificate)
            collapsed_parameters = {
                key: p0 ** length if key.startswith('p:') else 1 - (1 - q0) ** copies
                for key in base.parameters()
            }
            # Compare the expanded physical graph directly with the original
            # graph evaluated at the analytically derived two-variable point.
            actual = solve(expanded, rational=True, parameters=parameters)
            reference = solve(base, rational=True, parameters=collapsed_parameters)
            self.assertEqual(actual['reliability'], reference['reliability'])
            self.assertEqual(actual['unreliability'], reference['unreliability'])
            self.assertEqual(len(expanded.edges), length * len(base.edges))
            self.assertEqual(len(expanded.risks), copies * len(base.risks))
            self.assertEqual({v for k, v in parameters.items() if k.startswith('p:')}, {p0})
            self.assertEqual({v for k, v in parameters.items() if k.startswith('q:')}, {q0})
            self.assertEqual(set(endpoint_support_components(expanded).values()), {2})

            physical = nx.Graph()
            supports = {a: set() for a in expanded.risks}
            for e in expanded.edges:
                self.assertFalse(physical.has_edge(e.u, e.v))
                physical.add_edge(e.u, e.v)
                for a in e.risks:
                    supports[a].update((e.u, e.v))
            self.assertLessEqual(max(dict(physical.degree()).values()), 3)
            self.assertEqual(set(map(len, supports.values())), {4})
            self.assertLessEqual(max(sum(v in s for s in supports.values()) for v in expanded.nodes), 1)
            td = expanded.data['theory_decomposition']
            bags = [set(b) for b in td['bags']]
            tree = nx.Graph()
            tree.add_nodes_from(range(len(bags)))
            tree.add_edges_from(td['tree_edges'])
            self.assertTrue(nx.is_tree(tree))
            self.assertEqual(max(map(len, bags)), 3)
            self.assertTrue(all(any({e.u, e.v} <= b for b in bags) for e in expanded.edges))
            for v in expanded.nodes:
                containing = [i for i, b in enumerate(bags) if v in b]
                self.assertTrue(nx.is_connected(tree.subgraph(containing)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
