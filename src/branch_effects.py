"""Exact bidirectional failure-effect compilation on binary event trees.

An event tree has one leaf per residual edge and one leaf per independent
factor. A factor is either an existing binary cause or a finite categorical
footprint. Categorical outcomes are mutually exclusive; they are never split
into independent storms. At node t, the table T_t[I][O, partition] conditions
on the union I of externally disabled edges inside t and records the union O
of internally disabled edges outside t. Internal factor weights occur once.

``compile_branch_effects`` returns a reusable arithmetic circuit with separate
nonnegative reliability and outage sums. ``solve_branch_effects`` also offers
direct Fraction arithmetic. The explicit event-tree interface uses postorder
nodes of kind ``edge`` (edge index or ID), ``factor`` (factor ID), ``join``
(two child indices), or ``unit``. The default builder uses a physical tree
decomposition and puts each cause at the LCA of its affected-edge hosts.

Signature domains are structural, independent of current probabilities. A
zero-weight empty categorical outcome is inserted if none was supplied. Caps
on signatures, live tables, join operations, and circuit gates are checked
deterministically; a BranchBudgetExceeded carries the partial statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from time import perf_counter

from engine import Circuit, Numeric, canonical
from tree_engine import _prepare


class BranchBudgetExceeded(MemoryError):
    def __init__(self, phase, quantity, observed, limit, stats):
        super().__init__(f'{phase}: {quantity} {observed} exceeds budget {limit}')
        self.phase, self.quantity = phase, quantity
        self.observed, self.limit = observed, limit
        self.stats = dict(stats)


@dataclass(frozen=True)
class _Outcome:
    mask: int
    parameter: str | None
    complement: bool = False


@dataclass(frozen=True)
class _Factor:
    id: str
    outcomes: tuple[_Outcome, ...]
    categorical: bool = False


def _fraction(value):
    return value if isinstance(value, Fraction) else Fraction(str(value))


def _mask(edges, lookup, count):
    answer = 0
    for edge in edges:
        if isinstance(edge, int):
            index = edge
            if not 0 <= index < count:
                raise ValueError('Unknown edge index in categorical footprint')
        else:
            try:
                index = lookup[str(edge)]
            except KeyError as error:
                raise ValueError('Unknown edge ID in categorical footprint') from error
        answer |= 1 << index
    return answer


def _factors(instance, hazards):
    lookup = {edge.id: i for i, edge in enumerate(instance.edges)}
    parameters = dict(instance.parameters())
    supports = {risk: 0 for risk in instance.risks}
    for i, edge in enumerate(instance.edges):
        for risk in edge.risks:
            supports[risk] |= 1 << i
    factors = [_Factor(risk, (_Outcome(0, 'q:' + risk, True),
                              _Outcome(supports[risk], 'q:' + risk)))
               for risk in instance.risks]
    used = set(instance.risks)
    groups = []
    for hazard in hazards or ():
        identifier = str(hazard['id'])
        if identifier in used:
            raise ValueError('Duplicate binary/categorical factor ID')
        used.add(identifier)
        if 'outcomes' in hazard:
            raw = [(item.get('edges', item.get('disabled_edges', ())),
                    item['probability']) for item in hazard['outcomes']]
        else:
            sets = list(hazard['supports'])
            probabilities = list(hazard['probabilities'])
            if len(probabilities) != len(sets) + 1:
                raise ValueError('L supports require L+1 probabilities, including empty')
            raw = list(zip([()] + sets, probabilities))
        if not raw:
            raise ValueError('A categorical factor needs at least one outcome')
        probabilities = [_fraction(probability) for _, probability in raw]
        if any(p < 0 for p in probabilities) or sum(probabilities) != 1:
            raise ValueError('Categorical probabilities must be nonnegative and sum to one')
        outcomes, keys = [], []
        for level, ((edges, _), probability) in enumerate(zip(raw, probabilities)):
            key = f'h:{identifier}:{level}'
            if key in parameters:
                raise ValueError('Categorical parameter name collision')
            parameters[key] = probability
            keys.append(key)
            outcomes.append(_Outcome(_mask(edges, lookup, len(instance.edges)), key))
        if not any(outcome.mask == 0 for outcome in outcomes):
            outcomes.append(_Outcome(0, None))  # Structural zero-weight empty outcome.
        factors.append(_Factor(identifier, tuple(outcomes), True))
        groups.append(tuple(keys))
    return factors, parameters, tuple(groups)


def _validate_parameters(parameters, groups, exact=False):
    for key, value in parameters.items():
        if not isfinite(float(value)) or not 0 <= value <= 1:
            raise ValueError('Probability outside [0,1]: ' + key)
    for group in groups:
        total = sum(_fraction(parameters[key]) for key in group) if exact else sum(
            parameters[key] for key in group)
        if (total != 1 if exact else abs(float(total) - 1.) > 2e-12):
            raise ValueError('Categorical outcome weights must sum to one')


def build_event_decomposition(instance, hazards=None, physical_decomposition=None,
                              layout='minfill_lca'):
    """Return a validated-format binary event tree (not a width optimum).

    ``minfill_lca`` hosts each factor at the LCA of affected edge hosts.
    ``minfill_first`` hosts it at the first affected edge's host; this is a
    deterministic alternative exposing bidirectional cross-subtree effects.
    ``minfill_root`` puts factors at the physical root. Supplied physical TDs
    are validated by the existing tree solver's preparation routine.
    """
    factors, _, _ = _factors(instance, hazards)
    if layout not in ('minfill_lca', 'minfill_first', 'minfill_root'):
        raise ValueError('Unknown event-tree layout')
    prepared = _prepare(instance, physical_decomposition)
    _, _, children, traversal, edges_at, info, certificate = prepared
    count = len(children)
    parent, depth = [-1] * count, [0] * count
    root = traversal[0]
    parent[root] = root
    for node in traversal:
        for child in children[node]:
            parent[child], depth[child] = node, depth[node] + 1

    def lca(a, b):
        while depth[a] > depth[b]:
            a = parent[a]
        while depth[b] > depth[a]:
            b = parent[b]
        while a != b:
            a, b = parent[a], parent[b]
        return a

    factor_at = [[] for _ in children]
    edge_hosts = certificate['edge_hosts']
    factor_hosts = {}
    for factor in factors:
        affected = 0
        for outcome in factor.outcomes:
            affected |= outcome.mask
        locations = [edge_hosts[i] for i in range(len(instance.edges))
                     if affected >> i & 1]
        host = root if not locations or layout == 'minfill_root' else locations[0]
        if layout == 'minfill_lca':
            for location in locations[1:]:
                host = lca(host, location)
        factor_at[host].append(factor.id)
        factor_hosts[factor.id] = host
    nodes, roots = [], {}

    def append(item):
        nodes.append(item)
        return len(nodes) - 1

    def combine(items):
        if not items:
            return append({'kind': 'unit'})
        items = list(items)
        while len(items) > 1:
            items = [append({'kind': 'join', 'children': items[i:i+2]})
                     if i + 1 < len(items) else items[i]
                     for i in range(0, len(items), 2)]
        return items[0]

    for bag in reversed(traversal):
        pieces = [roots[child] for child in children[bag]]
        pieces += [append({'kind': 'edge', 'edge': edge}) for edge in edges_at[bag]]
        current = combine(pieces)
        # Closing local factors after the physical subtree limits outgoing
        # effects for LCA placement. No probability-based ordering is used.
        for factor in sorted(factor_at[bag]):
            leaf = append({'kind': 'factor', 'factor': factor})
            current = append({'kind': 'join', 'children': [current, leaf]})
        roots[bag] = current
    return {'nodes': nodes, 'root': roots[root], 'layout': layout,
            'factor_hosts': factor_hosts,
            'physical_certificate': certificate,
            'physical_stats': info}


class _Budget:
    def __init__(self, state_limit, signature_limit, operation_limit, gate_limit,
                 live_state_limit, total_signature_limit):
        limits = (state_limit, signature_limit, operation_limit, gate_limit,
                  live_state_limit, total_signature_limit)
        if any(value < 1 for value in limits):
            raise ValueError('All budgets must be positive')
        self.state_limit, self.signature_limit = state_limit, signature_limit
        self.operation_limit, self.gate_limit = operation_limit, gate_limit
        self.live_state_limit = live_state_limit
        self.total_signature_limit = total_signature_limit
        self.stats = {'operations': 0, 'signature_union_operations': 0,
                      'join_signature_combinations': 0, 'join_pairs': 0,
                      'peak_states': 0, 'state_visits': 0, 'peak_live_states': 0,
                      'total_signature_entries': 0,
                      'max_incoming_signatures': 0, 'max_outgoing_signatures': 0,
                      'max_signature_product': 0, 'max_join_signature_triples': 0}

    def check(self, phase, quantity, observed, limit):
        if observed > limit:
            raise BranchBudgetExceeded(phase, quantity, observed, limit, self.stats)

    def tick(self, phase, counter, amount=1):
        self.stats[counter] += amount
        self.stats['operations'] += amount
        self.check(phase, 'operations', self.stats['operations'], self.operation_limit)

    def signatures(self, values, kind):
        self.check('signatures', kind, len(values), self.signature_limit)
        self.stats['total_signature_entries'] += len(values)
        self.check('signatures', 'total_signature_entries',
                   self.stats['total_signature_entries'], self.total_signature_limit)
        field = 'max_' + kind + '_signatures'
        self.stats[field] = max(self.stats[field], len(values))
        return tuple(sorted(values))


class _CappedCircuit(Circuit):
    def __init__(self, budget):
        super().__init__()
        self.budget = budget
        budget.check('inference', 'circuit_gates', len(self.ops), budget.gate_limit)

    def append(self, op, a, b=None):
        self.budget.check('inference', 'circuit_gates', len(self.ops) + 1,
                          self.budget.gate_limit)
        return super().append(op, a, b)


def _union_domain(first, second, mask, budget):
    first = sorted({value & mask for value in first})
    second = sorted({value & mask for value in second})
    result = set()
    for a in first:
        for b in second:
            budget.tick('signatures', 'signature_union_operations')
            result.add(a | b)
            budget.check('signatures', 'signatures_per_node', len(result),
                         budget.signature_limit)
    return result


def _prepare_events(instance, factors, decomposition, budget):
    nodes = decomposition['nodes'] if isinstance(decomposition, dict) else decomposition
    root = decomposition.get('root', len(nodes)-1) if isinstance(decomposition, dict) else len(nodes)-1
    if not nodes or root != len(nodes)-1:
        raise ValueError('Event tree must have a final root in postorder')
    edge_ids = {edge.id: i for i, edge in enumerate(instance.edges)}
    factor_ids = {factor.id: i for i, factor in enumerate(factors)}
    all_edges = (1 << len(instance.edges)) - 1
    uses, edge_seen, factor_seen = [0] * len(nodes), set(), set()
    masks, f_masks, normalized, outgoing = [], [], [], []
    for i, node in enumerate(nodes):
        kind = node['kind']
        if kind == 'edge':
            edge = node['edge']
            edge = edge if isinstance(edge, int) else edge_ids.get(str(edge), -1)
            if not 0 <= edge < len(instance.edges) or edge in edge_seen:
                raise ValueError('Unknown or duplicate edge leaf')
            edge_seen.add(edge)
            masks.append(1 << edge); f_masks.append(0)
            normalized.append({'kind': kind, 'edge': edge})
            domain = {0}
        elif kind == 'factor':
            factor = factor_ids.get(str(node['factor']), -1)
            if factor < 0 or factor in factor_seen:
                raise ValueError('Unknown or duplicate factor leaf')
            factor_seen.add(factor)
            masks.append(0); f_masks.append(1 << factor)
            normalized.append({'kind': kind, 'factor': factor})
            domain = {outcome.mask for outcome in factors[factor].outcomes}
        elif kind == 'unit':
            masks.append(0); f_masks.append(0)
            normalized.append({'kind': kind}); domain = {0}
        elif kind == 'join':
            children = node['children']
            if len(children) != 2 or any(not isinstance(c, int) or not 0 <= c < i
                                         for c in children) or children[0] == children[1]:
                raise ValueError('Join needs two distinct earlier child nodes')
            a, b = children
            uses[a] += 1; uses[b] += 1
            if masks[a] & masks[b] or f_masks[a] & f_masks[b]:
                raise ValueError('Join children must contain disjoint primitive leaves')
            masks.append(masks[a] | masks[b]); f_masks.append(f_masks[a] | f_masks[b])
            normalized.append({'kind': kind, 'children': (a, b)})
            domain = _union_domain(outgoing[a], outgoing[b], all_edges ^ masks[-1], budget)
        else:
            raise ValueError('Unknown event node kind')
        outgoing.append(budget.signatures(domain, 'outgoing'))
    if any(uses[i] != 1 for i in range(root)) or uses[root] != 0:
        raise ValueError('Every nonroot event node must have exactly one parent')
    if len(edge_seen) != len(instance.edges) or len(factor_seen) != len(factors):
        raise ValueError('Event tree must cover each edge and factor exactly once')
    incoming = [None] * len(nodes)
    incoming[root] = budget.signatures({0}, 'incoming')
    for i in reversed(range(len(nodes))):
        if normalized[i]['kind'] != 'join':
            continue
        a, b = normalized[i]['children']
        incoming[a] = budget.signatures(
            _union_domain(incoming[i], outgoing[b], masks[a], budget), 'incoming')
        incoming[b] = budget.signatures(
            _union_domain(incoming[i], outgoing[a], masks[b], budget), 'incoming')
        budget.stats['max_join_signature_triples'] = max(
            budget.stats['max_join_signature_triples'],
            len(incoming[i]) * len(outgoing[a]) * len(outgoing[b]))
    incidence = {v: 0 for v in instance.nodes}
    for i, edge in enumerate(instance.edges):
        incidence[edge.u] |= 1 << i
        incidence[edge.v] |= 1 << i
    pins = {instance.s, instance.t}
    boundaries = [(instance.s, instance.t) + tuple(sorted(
        v for v, mask in incidence.items() if v not in pins
        and mask & inside and mask & (all_edges ^ inside))) for inside in masks]
    budget.stats.update({
        'event_nodes': len(nodes), 'event_joins': sum(n['kind'] == 'join' for n in normalized),
        'physical_frontier_max': max(map(len, boundaries)),
        'physical_join_frontier_max': max((len(set(boundaries[n['children'][0]]) |
                                                 set(boundaries[n['children'][1]]))
                                          for n in normalized if n['kind'] == 'join'), default=2),
        'max_signature_product': max(len(a) * len(b) for a, b in zip(incoming, outgoing)),
        'edges': len(instance.edges), 'binary_causes': len(instance.risks),
        'categorical_factors': sum(f.categorical for f in factors),
        'factor_outcomes': sum(len(f.outcomes) for f in factors),
    })
    return normalized, masks, boundaries, incoming, outgoing


def _joiner(first_vertices, second_vertices, target_vertices):
    vertices = first_vertices + tuple(v for v in second_vertices if v not in first_vertices)
    positions = {v: i for i, v in enumerate(vertices)}
    first = tuple(positions[v] for v in first_vertices)
    second = tuple(positions[v] for v in second_vertices)
    target = tuple(positions[v] for v in target_vertices)
    cache = {}

    def join(a, b):
        key = (a, b)
        if key in cache:
            return cache[key]
        parent = list(range(len(vertices)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for partition, mapping in ((a, first), (b, second)):
            representatives = {}
            for index, label in zip(mapping, partition):
                if label in representatives:
                    x, y = find(index), find(representatives[label])
                    if x != y:
                        parent[x] = y
                else:
                    representatives[label] = index
        result = canonical(find(i) for i in target)
        # Bound auxiliary caching independently of the number of join pairs.
        if len(cache) < 65536:
            cache[key] = result
        return result
    return join


def _infer(instance, factors, prepared, ring, budget, audit_tables=False):
    nodes, masks, boundaries, incoming, outgoing = prepared
    tables, sizes = {}, {}
    live = 0
    for i, node in enumerate(nodes):
        current, size = {}, 0

        def add(inside, outside, partition, weight):
            nonlocal size
            bucket = current.setdefault((inside, outside), {})
            if partition in bucket:
                bucket[partition] = ring.add(bucket[partition], weight)
            else:
                bucket[partition] = weight
                size += 1
                budget.check('inference', 'table_states', size, budget.state_limit)
                budget.check('inference', 'live_states', live + size, budget.live_state_limit)
                budget.stats['peak_live_states'] = max(
                    budget.stats['peak_live_states'], live + size)

        kind = node['kind']
        singleton = tuple(range(len(boundaries[i])))
        if kind == 'unit':
            add(0, 0, singleton, ring.one)
        elif kind == 'factor':
            for outcome in factors[node['factor']].outcomes:
                weight = ring.zero if outcome.parameter is None else ring.param(outcome.parameter)
                if outcome.complement:
                    weight = ring.complement(weight)
                add(0, outcome.mask, singleton, weight)
        elif kind == 'edge':
            edge = instance.edges[node['edge']]
            healthy = ring.param('p:' + edge.id)
            failure = ring.complement(healthy)
            # Private endpoints can be forgotten at the leaf: they have no
            # incident edges in any other subtree.
            vertices = boundaries[i]
            if edge.u in vertices and edge.v in vertices:
                u, v = vertices.index(edge.u), vertices.index(edge.v)
                connected = canonical(singleton[u] if j == v else x
                                      for j, x in enumerate(singleton))
            else:
                connected = singleton
            for inside in incoming[i]:
                if inside or connected == singleton:
                    add(inside, 0, singleton, ring.one)
                else:
                    add(inside, 0, singleton, failure)
                    add(inside, 0, connected, healthy)
        else:
            a, b = node['children']
            first, second = tables[a], tables[b]
            join = _joiner(boundaries[a], boundaries[b], boundaries[i])
            outside_parent = ~masks[i]
            for inside in incoming[i]:
                own_a, own_b = inside & masks[a], inside & masks[b]
                for outside_a in outgoing[a]:
                    input_b = own_b | (outside_a & masks[b])
                    for outside_b in outgoing[b]:
                        budget.tick('inference', 'join_signature_combinations')
                        input_a = own_a | (outside_b & masks[a])
                        pa = first[(input_a, outside_a)]
                        pb = second[(input_b, outside_b)]
                        outside = (outside_a | outside_b) & outside_parent
                        for partition_a, weight_a in pa.items():
                            for partition_b, weight_b in pb.items():
                                budget.tick('inference', 'join_pairs')
                                add(inside, outside, join(partition_a, partition_b),
                                    ring.mul(weight_a, weight_b))
            live -= sizes.pop(a) + sizes.pop(b)
            del tables[a], tables[b]
        if audit_tables:
            totals = {inside: ring.zero for inside in incoming[i]}
            for (inside, _), partitions in current.items():
                totals[inside] += sum(partitions.values())
            for total in totals.values():
                if isinstance(total, Fraction):
                    if total != 1:
                        raise AssertionError('Conditional table mass is not exactly one')
                elif abs(total - 1.) > 2e-10:
                    raise AssertionError('Conditional table mass is not one')
            budget.stats['conditional_tables_checked'] = (
                budget.stats.get('conditional_tables_checked', 0) + len(totals))
        tables[i], sizes[i] = current, size
        live += size
        budget.stats['peak_states'] = max(budget.stats['peak_states'], size)
        budget.stats['peak_live_states'] = max(budget.stats['peak_live_states'], live)
        budget.stats['state_visits'] += size
    success, failure = ring.zero, ring.zero
    for (inside, outside), partitions in tables[len(nodes)-1].items():
        if inside or outside:
            raise AssertionError('Root effect signature must be empty')
        for partition, weight in partitions.items():
            if partition[0] == partition[1]:
                success = ring.add(success, weight)
            else:
                failure = ring.add(failure, weight)
    return success, failure


@dataclass
class BranchEffectCompiled:
    circuit: Circuit
    roots: tuple[int, int]
    stats: dict
    parameters: dict
    categorical_groups: tuple
    decomposition: dict

    def evaluate(self, parameters=None, *, rational=False, gradient=False):
        values = dict(self.parameters)
        if parameters is not None:
            values.update(parameters)
        _validate_parameters(values, self.categorical_groups, exact=rational)
        if rational:
            if gradient:
                raise ValueError('Rational circuit gradients are not implemented')
            evaluated = []
            for op, a, b in zip(self.circuit.ops, self.circuit.a, self.circuit.b):
                if op == 0:
                    value = Fraction(int(a))
                elif op == 1:
                    value = _fraction(values[a])
                elif op == 2:
                    value = evaluated[a] + evaluated[b]
                elif op == 3:
                    value = evaluated[a] * evaluated[b]
                else:
                    value = 1 - evaluated[a]
                evaluated.append(value)
            return tuple(evaluated[root] for root in self.roots)
        values = {key: float(value) for key, value in values.items()}
        return self.circuit.evaluate(values, self.roots,
                                     gradient_root=self.roots[0] if gradient else None)


def _run(instance, hazards, decomposition, physical_decomposition, layout,
         state_limit, signature_limit, operation_limit, gate_limit,
         live_state_limit, total_signature_limit, parameters, rational, compile,
         audit_tables=False):
    start = perf_counter()
    budget = _Budget(state_limit, signature_limit, operation_limit, gate_limit,
                     live_state_limit or 4 * state_limit,
                     total_signature_limit or 8 * signature_limit)
    factors, values, groups = _factors(instance, hazards)
    if parameters is not None:
        values.update(parameters)
    _validate_parameters(values, groups, exact=rational)
    budget.stats.update({'edges': len(instance.edges), 'binary_causes': len(instance.risks),
                         'categorical_factors': sum(f.categorical for f in factors)})
    if decomposition is None:
        decomposition = build_event_decomposition(instance, hazards, physical_decomposition, layout)
    elif physical_decomposition is not None:
        raise ValueError('Supply an event tree or a physical TD, not both')
    prepared = _prepare_events(instance, factors, decomposition, budget)
    setup_seconds = perf_counter() - start
    ring = _CappedCircuit(budget) if compile else Numeric(values, rational)
    inference_start = perf_counter()
    roots = _infer(instance, factors, prepared, ring, budget, audit_tables)
    inference_seconds = perf_counter() - inference_start
    stats = {**budget.stats, 'setup_seconds': setup_seconds,
             'inference_seconds': inference_seconds,
             'total_seconds': perf_counter() - start,
             'layout': decomposition.get('layout', 'supplied')
                        if isinstance(decomposition, dict) else 'supplied',
             'state_limit': state_limit, 'signature_limit': signature_limit,
             'operation_limit': operation_limit, 'gate_limit': gate_limit,
             'physical_stats': decomposition.get('physical_stats', {})
                               if isinstance(decomposition, dict) else {}}
    if compile:
        stats.update({'compile_seconds': inference_seconds, 'circuit_gates': len(ring.ops)})
        return BranchEffectCompiled(ring, tuple(roots), stats, values, groups, decomposition)
    return {'reliability': roots[0], 'unreliability': roots[1], **stats}


def compile_branch_effects(instance, hazards=None, decomposition=None, *,
                           physical_decomposition=None, layout='minfill_lca',
                           state_limit=100_000, signature_limit=20_000,
                           operation_limit=5_000_000, gate_limit=2_000_000,
                           live_state_limit=None, total_signature_limit=None):
    return _run(instance, hazards, decomposition, physical_decomposition, layout,
                state_limit, signature_limit, operation_limit, gate_limit,
                live_state_limit, total_signature_limit, None, False, True)


def solve_branch_effects(instance, hazards=None, decomposition=None, *,
                         physical_decomposition=None, layout='minfill_lca',
                         parameters=None, rational=False,
                         state_limit=100_000, signature_limit=20_000,
                         operation_limit=5_000_000, gate_limit=2_000_000,
                         live_state_limit=None, total_signature_limit=None,
                         audit_tables=False):
    return _run(instance, hazards, decomposition, physical_decomposition, layout,
                state_limit, signature_limit, operation_limit, gate_limit,
                live_state_limit, total_signature_limit, parameters, rational, False,
                audit_tables)
