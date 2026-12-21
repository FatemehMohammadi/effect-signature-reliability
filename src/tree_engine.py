"""Exact common-cause inference on a general branching tree decomposition.

Physical partitions and locally numbered cause masks form the table states.
Current cause assignments are conditional and unweighted. A cause receives
its Bernoulli weight when it disappears across a child-to-parent separator,
or at the root. Consequently a cause spanning several child subtrees is
weighted once, rather than once in each child.

``solve_tree(instance)`` uses NetworkX's min-fill treewidth upper-bound
heuristic. ``decomposition`` may instead be a NetworkX tree whose nodes are
frozenset bags, a tree with a ``bag`` attribute on every node, or the
``(width_bound, tree)`` pair returned by NetworkX. Supplied decompositions
are validated. The width reported here is an upper bound, not an exact
treewidth certificate.

``compile=True`` retains a division-free arithmetic circuit and returns it
and its two roots in addition to numerical outputs. ``rational=True`` uses
Fraction arithmetic directly and is a separate mode. Setup/decomposition
time is reported separately from inference or compilation time.
"""
from __future__ import annotations

from functools import lru_cache
from time import perf_counter

import networkx as nx

from engine import Numeric, Circuit, canonical, merge


def _prepare(instance, decomposition):
    if decomposition is None:
        graph = nx.Graph()
        graph.add_nodes_from(sorted(instance.nodes))
        graph.add_edges_from(sorted({tuple(sorted((e.u, e.v)))
                                     for e in instance.edges}))
        _, raw_tree = nx.algorithms.approximation.treewidth_min_fill_in(graph)
        method = 'networkx.treewidth_min_fill_in'
    else:
        raw_tree = (decomposition[1]
                    if isinstance(decomposition, tuple)
                    and len(decomposition) == 2
                    and hasattr(decomposition[1], 'nodes') else decomposition)
        method = 'supplied'
    if not isinstance(raw_tree, nx.Graph) or raw_tree.is_directed():
        raise TypeError('The decomposition must be an undirected NetworkX tree')
    if not raw_tree or not nx.is_tree(raw_tree):
        raise ValueError('The decomposition graph must be a nonempty tree')

    raw_bags = {}
    vertex_set = set(instance.nodes)
    for node, attrs in raw_tree.nodes(data=True):
        raw = attrs.get('bag', node)
        if isinstance(raw, (str, int)):
            raw = [raw]
        try:
            bag = frozenset(str(v) for v in raw)
        except TypeError as error:
            raise ValueError('A decomposition node needs an iterable bag') from error
        if not bag.issubset(vertex_set):
            raise ValueError('A decomposition bag contains an unknown vertex')
        raw_bags[node] = bag
    ordered = sorted(raw_bags,
                     key=lambda node: (len(raw_bags[node]),
                                       tuple(sorted(raw_bags[node])), repr(node)))
    index = {node: i for i, node in enumerate(ordered)}
    bags = [raw_bags[node] for node in ordered]
    adjacency = [[] for _ in bags]
    for u, v in raw_tree.edges():
        a, b = index[u], index[v]
        adjacency[a].append(b)
        adjacency[b].append(a)
    for neighbors in adjacency:
        neighbors.sort()

    occurrence = {v: set() for v in instance.nodes}
    for i, bag in enumerate(bags):
        for v in bag:
            occurrence[v].add(i)
    for v, occ in occurrence.items():
        if not occ:
            raise ValueError('The decomposition does not cover vertex ' + v)
        todo = [min(occ)]
        reached = set(todo)
        while todo:
            for neighbor in adjacency[todo.pop()]:
                if neighbor in occ and neighbor not in reached:
                    reached.add(neighbor)
                    todo.append(neighbor)
        if reached != occ:
            raise ValueError('Disconnected bag occurrences for vertex ' + v)

    hosts = []
    edges_at = [[] for _ in bags]
    risk_hosts = {risk: set() for risk in instance.risks}
    for ei, edge in enumerate(instance.edges):
        candidates = occurrence[edge.u] & occurrence[edge.v]
        if not candidates:
            raise ValueError('No decomposition bag covers edge ' + edge.id)
        host = min(candidates)
        hosts.append(host)
        edges_at[host].append(ei)
        for risk in edge.risks:
            risk_hosts[risk].add(host)

    root = 0
    parent = [-1] * len(bags)
    parent[root] = root
    depth = [0] * len(bags)
    traversal = []
    todo = [root]
    while todo:
        b = todo.pop()
        traversal.append(b)
        for child in reversed(adjacency[b]):
            if child == parent[b]:
                continue
            parent[child] = b
            depth[child] = depth[b] + 1
            todo.append(child)
    children = [[] for _ in bags]
    for child in traversal[1:]:
        children[parent[child]].append(child)

    # Binary lifting makes the LCA part of routing logarithmic per host.
    jump = [parent]
    for _ in range(max(1, len(bags).bit_length())):
        previous = jump[-1]
        jump.append([previous[previous[b]] for b in range(len(bags))])

    def lca(a, b):
        if depth[a] < depth[b]:
            a, b = b, a
        difference = depth[a] - depth[b]
        bit = 0
        while difference:
            if difference & 1:
                a = jump[bit][a]
            difference >>= 1
            bit += 1
        if a == b:
            return a
        for level in range(len(jump) - 1, -1, -1):
            if jump[level][a] != jump[level][b]:
                a, b = jump[level][a], jump[level][b]
        return parent[a]

    active = [set() for _ in bags]
    used_risks = 0
    for risk, locations in risk_hosts.items():
        if not locations:
            continue
        used_risks += 1
        ordered_hosts = sorted(locations)
        anchor = ordered_hosts[0]
        for host in ordered_hosts[1:]:
            anchor = lca(anchor, host)
        routed = {anchor}
        for host in ordered_hosts:
            while host not in routed:
                routed.add(host)
                host = parent[host]
        for b in routed:
            active[b].add(risk)

    physical = [(instance.s, instance.t) +
                tuple(sorted(bag - {instance.s, instance.t})) for bag in bags]
    risks = [tuple(sorted(a)) for a in active]
    width = max(len(bag) for bag in bags) - 1
    rho = max((len(a) for a in risks), default=0)
    weight_events = len(risks[root]) + sum(
        len(active[b] - active[parent[b]]) for b in traversal[1:])
    if weight_events != used_risks:
        raise AssertionError('Cause routing failed the unique-weight invariant')
    stats = {
        'decomposition_method': method,
        'physical_treewidth_bound': width,
        'physical_bag_max': max(map(len, physical)),
        'risk_interface_max': rho,
        'k': width, 'rho': rho,
        'decomposition_bags': len(bags),
        'tree_branch_nodes': sum(len(c) >= 2 for c in children),
        'risk_bag_occurrences': sum(map(len, risks)),
        'risk_weight_events': weight_events,
        'used_risks': used_risks,
        'edges': len(instance.edges), 'risks': len(instance.risks),
    }
    certificate = {
        'bags': [sorted(bag) for bag in bags],
        'tree_edges': [[parent[b], b] for b in traversal[1:]],
        'root': root,
        'edge_hosts': hosts,
        'risks_by_bag': [list(a) for a in risks],
    }
    return physical, risks, children, traversal, edges_at, stats, certificate


def _aggregate(table, key, value, ring, state_limit):
    if key in table:
        table[key] = ring.add(table[key], value)
    else:
        table[key] = value
        if len(table) > state_limit:
            raise MemoryError('Tree decomposition table state budget exceeded')


@lru_cache(maxsize=65536)
def _join_partition(first, second):
    parent = list(range(len(first)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for partition in (first, second):
        representative = {}
        for i, label in enumerate(partition):
            if label not in representative:
                representative[label] = i
            else:
                a, b = find(i), find(representative[label])
                if a != b:
                    parent[a] = b
    return canonical(find(i) for i in range(len(first)))


def _change_bag(table, child_vertices, child_risks,
                parent_vertices, parent_risks, ring, state_limit):
    """Forget, sum once-weighted causes, and introduce conditional labels."""
    child_position = {v: i for i, v in enumerate(child_vertices)}
    target_vertex_positions = [child_position.get(v) for v in parent_vertices]
    target_risk_positions = {a: i for i, a in enumerate(parent_risks)}
    common = [(j, target_risk_positions[a]) for j, a in enumerate(child_risks)
              if a in target_risk_positions]
    forgotten = [(j, ring.param('q:' + a)) for j, a in enumerate(child_risks)
                 if a not in target_risk_positions]
    forgotten = [(j, failure, ring.complement(failure)) for j, failure in forgotten]
    introduced = [1 << j for j, a in enumerate(parent_risks)
                  if a not in set(child_risks)]
    projected = {}
    for (part, mask), weight in table.items():
        labels = []
        fresh = max(part, default=-1) + 1
        for position in target_vertex_positions:
            if position is None:
                labels.append(fresh)
                fresh += 1
            else:
                labels.append(part[position])
        target_part = canonical(labels)
        target_mask = sum(1 << target for old, target in common if mask >> old & 1)
        for position, failure, healthy in forgotten:
            weight = ring.mul(weight, failure if mask >> position & 1 else healthy)
        _aggregate(projected, (target_part, target_mask), weight, ring, state_limit)
    if not introduced:
        return projected
    additions = [0]
    for bit in introduced:
        additions += [mask | bit for mask in additions]
    if len(projected) * len(additions) > state_limit:
        raise MemoryError('Tree decomposition table state budget exceeded')
    return {(part, mask | additional): weight
            for (part, mask), weight in projected.items() for additional in additions}


def _join_tables(first, second, ring, state_limit):
    grouped = {}
    for (partition, mask), weight in second.items():
        grouped.setdefault(mask, []).append((partition, weight))
    result = {}
    pairs = 0
    for (partition, mask), weight in first.items():
        for other, other_weight in grouped.get(mask, ()):
            pairs += 1
            joined = _join_partition(partition, other)
            _aggregate(result, (joined, mask), ring.mul(weight, other_weight),
                       ring, state_limit)
    return result, pairs


def _evaluate_tables(instance, prepared, ring, state_limit):
    physical, risks, children, traversal, edges_at, _, _ = prepared
    tables = {}
    peak_states = 0
    state_visits = 0
    joins = 0
    join_pairs = 0
    for b in reversed(traversal):
        if 1 << len(risks[b]) > state_limit:
            raise MemoryError('Risk interface alone exceeds tree table state budget')
        current = None
        for child in children[b]:
            changed = _change_bag(tables.pop(child), physical[child], risks[child],
                                  physical[b], risks[b], ring, state_limit)
            state_visits += len(changed)
            peak_states = max(peak_states, len(changed))
            if current is None:
                current = changed
            else:
                current, pairs = _join_tables(current, changed, ring, state_limit)
                joins += 1
                join_pairs += pairs
                state_visits += len(current)
                peak_states = max(peak_states, len(current))
        if current is None:
            singleton = tuple(range(len(physical[b])))
            current = {(singleton, mask): ring.one for mask in range(1 << len(risks[b]))}
        positions = {v: i for i, v in enumerate(physical[b])}
        risk_positions = {a: i for i, a in enumerate(risks[b])}
        state_visits += len(current)
        peak_states = max(peak_states, len(current))
        for ei in edges_at[b]:
            edge = instance.edges[ei]
            u, v = positions[edge.u], positions[edge.v]
            affecting = sum(1 << risk_positions[a] for a in edge.risks)
            healthy = ring.param('p:' + edge.id)
            failure = ring.complement(healthy)
            after = {}
            for (part, mask), weight in current.items():
                if mask & affecting or part[u] == part[v]:
                    _aggregate(after, (part, mask), weight, ring, state_limit)
                else:
                    _aggregate(after, (part, mask), ring.mul(weight, failure),
                               ring, state_limit)
                    joined = merge(part, u, v)
                    _aggregate(after, (joined, mask), ring.mul(weight, healthy),
                               ring, state_limit)
            current = after
            state_visits += len(current)
            peak_states = max(peak_states, len(current))
        tables[b] = current

    root = traversal[0]
    root_weights = [(ring.param('q:' + a),
                     ring.complement(ring.param('q:' + a))) for a in risks[root]]
    success, failure = ring.zero, ring.zero
    for (part, mask), weight in tables[root].items():
        for j, (failed, healthy) in enumerate(root_weights):
            weight = ring.mul(weight, failed if mask >> j & 1 else healthy)
        if part[0] == part[1]:
            success = ring.add(success, weight)
        else:
            failure = ring.add(failure, weight)
    return success, failure, {
        'peak_states': peak_states, 'state_visits': state_visits,
        'joins': joins, 'join_pairs': join_pairs,
    }


def solve_tree(instance, decomposition=None, rational=False, compile=False,
               parameters=None, state_limit=2_000_000):
    """Evaluate reliability on a general tree decomposition.

    Returned numeric results include ``setup_seconds`` and ``solve_seconds``;
    ``seconds`` includes both. The certificate makes the heuristic layout
    reproducible. With ``compile=True`` the result additionally contains
    ``circuit`` and ``roots`` for reuse and differentiation, and separately
    reports ``compile_seconds`` and ``evaluation_seconds``.
    """
    if rational and compile:
        raise ValueError('Use rational evaluation or circuit compilation as separate modes')
    if state_limit < 1:
        raise ValueError('state_limit must be positive')
    start = perf_counter()
    # Keep benchmark calls independent: reuse partition joins within this
    # solve, but do not silently inherit a warm cache from a previous model.
    _join_partition.cache_clear()
    prepared = _prepare(instance, decomposition)
    setup_seconds = perf_counter() - start
    values = instance.parameters() if parameters is None else parameters
    ring = Circuit() if compile else Numeric(values, rational)
    solve_start = perf_counter()
    r, u, dynamic_stats = _evaluate_tables(instance, prepared, ring, state_limit)
    solve_seconds = perf_counter() - solve_start
    result = {**prepared[-2], **dynamic_stats,
              'setup_seconds': setup_seconds, 'solve_seconds': solve_seconds,
              'certificate': prepared[-1]}
    if compile:
        evaluate_start = perf_counter()
        evaluated = ring.evaluate(values, (r, u))
        result.update({'circuit': ring, 'roots': (r, u),
                       'reliability': evaluated[0], 'unreliability': evaluated[1],
                       'compile_seconds': solve_seconds,
                       'evaluation_seconds': perf_counter() - evaluate_start,
                       'circuit_gates': len(ring.ops)})
    else:
        result.update({'reliability': r, 'unreliability': u})
    result['seconds'] = perf_counter() - start
    return result
