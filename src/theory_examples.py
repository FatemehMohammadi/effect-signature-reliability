"""Constructive instances and certificates for the strengthened theory.

These functions describe synthetic mathematical families, not measured risks.
The cubic ordering uses an explicit Euler-tour construction. The nested ladder
stores every risk incidence, so its input size is quadratic in ``columns``.
"""
from __future__ import annotations

from collections import defaultdict

from model import Instance
from families import diamond_vertex_cover


def cubic_edge_order(n, pairs):
    """Order edges of a simple 3-regular graph so each vertex has <=2 runs.

    Add one universal hub. All degrees become even. An Euler tour through the
    hub pairs two of the three original incidences at every original vertex;
    deleting hub edges leaves that pair consecutive in the original-edge order.
    The implementation uses deterministic Hierholzer traversal, not a search.
    """
    pairs = [tuple(sorted((int(u), int(v)))) for u, v in pairs]
    if n < 4 or n % 2 or len(set(pairs)) != len(pairs):
        raise ValueError('A simple cubic graph on an even number of vertices is required')
    degree = [0] * n
    for u, v in pairs:
        if not 0 <= u < v < n:
            raise ValueError('Invalid source edge')
        degree[u] += 1
        degree[v] += 1
    if any(d != 3 for d in degree):
        raise ValueError('Source graph must be 3-regular')
    hub = n
    all_edges = sorted(pairs) + [(v, hub) for v in range(n)]
    adjacency = [[] for _ in range(n + 1)]
    for i, (u, v) in enumerate(all_edges):
        adjacency[u].append((v, i))
        adjacency[v].append((u, i))
    for a in adjacency:
        a.sort(reverse=True)
    used = set()
    stack = [(hub, None)]
    reversed_tour = []
    while stack:
        v, entering = stack[-1]
        while adjacency[v] and adjacency[v][-1][1] in used:
            adjacency[v].pop()
        if adjacency[v]:
            w, ei = adjacency[v].pop()
            used.add(ei)
            stack.append((w, ei))
        else:
            stack.pop()
            if entering is not None:
                reversed_tour.append(entering)
    if len(used) != len(all_edges):
        raise AssertionError('Augmented graph must have a connected Euler tour')
    tour = list(reversed(reversed_tour))
    original = [all_edges[i] for i in tour if hub not in all_edges[i]]
    if len(original) != len(pairs):
        raise AssertionError('Euler traversal lost an original edge')
    return original


def incidence_runs(n, ordered_pairs):
    """Number of maximal consecutive edge-index runs incident to each vertex."""
    last = [-2] * n
    runs = [0] * n
    for i, (u, v) in enumerate(ordered_pairs):
        for w in (u, v):
            if last[w] != i - 1:
                runs[w] += 1
            last[w] = i
    return runs


def two_component_diamonds(n, pairs):
    """Hardness instance with at most two induced endpoint-support components."""
    ordered = cubic_edge_order(n, pairs)
    instance = diamond_vertex_cover(n, ordered)
    instance.data['name'] = f'two_component_cubic_diamonds_n{n}'
    instance.data['source'] = {
        'kind': 'synthetic',
        'generator': 'theory_examples.two_component_diamonds',
        'source_edges': [list(p) for p in sorted(tuple(sorted(e)) for e in pairs)],
        'edge_order': [list(p) for p in ordered],
        'incidence_runs': incidence_runs(n, ordered),
    }
    return Instance(instance.data)


def paired_edge_cover_network(n, pairs):
    """Stronger hardness construction: pair causes and degree-three SP graph.

    A source vertex becomes an OR-of-three stage. Binary fork/merge realizes
    the three routes without degree-four vertices; a deterministic bridge
    connects successive stages. Each source edge supplies a fair cause used
    on one internal controlled edge for each of its two edge ends. Source
    inputs are cubic multigraphs: parallel edges receive distinct causes, and
    a loop contributes two incidences at its vertex and controls two distinct
    internal edges in that vertex's stage. The physical output is still simple.
    Returns (instance, certificate)
    with an explicit width-two tree decomposition independent of heuristics.
    """
    pairs = [tuple(sorted((int(u), int(v)))) for u, v in pairs]
    if n < 2 or any(not 0 <= u <= v < n for u, v in pairs):
        raise ValueError('A cubic source multigraph on at least two vertices is required')
    incidences = [[] for _ in range(n)]
    for i, (u, v) in enumerate(pairs):
        # A loop has two ends at the same vertex, hence two stage occurrences.
        incidences[u].append(i)
        incidences[v].append(i)
    if any(len(a) != 3 for a in incidences):
        raise ValueError('Source graph must be 3-regular')
    nodes, edges, bags, tree_edges, roots = [], [], [], [], []

    def add_edge(u, v, risk=None):
        edges.append({'id': f'e{len(edges)}', 'u': u, 'v': v, 'p': 1.0,
                      'risks': [] if risk is None else [f'a{risk}']})

    def add_bag(contents, parent=None):
        index = len(bags)
        bags.append(list(contents))
        if parent is not None:
            tree_edges.append((parent, index))
        return index

    for i in range(n):
        names = {name: f'{i}:{name}' for name in ('l', 'r', 'u', 'v', 'xa', 'ya', 'xb', 'yb', 'xc', 'yc')}
        nodes.extend(names.values())
        l, r, u, v = (names[x] for x in ('l', 'r', 'u', 'v'))
        root = add_bag((l, r, u))
        roots.append(root)
        inner = add_bag((r, u, v), root)
        add_edge(l, u)
        add_edge(v, r)
        for branch, left, right, parent, risk in (
                ('a', l, r, root, incidences[i][0]),
                ('b', u, v, inner, incidences[i][1]),
                ('c', u, v, inner, incidences[i][2])):
            x, y = names['x' + branch], names['y' + branch]
            add_edge(left, x)
            add_edge(x, y, risk)
            add_edge(y, right)
            first = add_bag((left, x, right), parent)
            add_bag((x, y, right), first)
        if i:
            previous = f'{i - 1}:r'
            add_edge(previous, l)
            bridge = add_bag((previous, l), roots[i - 1])
            tree_edges.append((bridge, root))
    instance = Instance({
        'name': f'paired_edge_cover_n{n}', 'nodes': nodes, 'edges': edges,
        'risks': [{'id': f'a{i}', 'q': .5} for i in range(len(pairs))],
        's': '0:l', 't': f'{n - 1}:r',
        'source': {'kind': 'synthetic', 'generator': 'theory_examples.paired_edge_cover_network',
                   'source_edges': [list(e) for e in pairs]},
    })
    return instance, {'bags': bags, 'tree_edges': [list(e) for e in tree_edges],
                      'width': 2, 'root': 0}


def amplify_paired_causes(instance, copies, q=.1):
    """Replace each paired cause by matching independent series copies.

    Deterministic spacer edges keep endpoints belonging to different new
    causes disjoint. The effective old-cause absence probability is (1-q)^k.
    Used to check the fixed-probability interpolation reduction, not to claim
    a fast algorithm for its necessarily difficult reliability oracle queries.
    """
    if copies < 1 or any(e.p != 1 or len(e.risks) > 1 for e in instance.edges):
        raise ValueError('Positive copies and deterministic residuals with one cause per edge required')
    nodes, edges = list(instance.nodes), []
    risks = [{'id': f'{a}#copy{j}', 'q': q} for a in instance.risks for j in range(copies)]
    for e in instance.edges:
        if not e.risks:
            edges.append({'id': e.id, 'u': e.u, 'v': e.v, 'p': 1, 'risks': []})
            continue
        internal = [f'amp:{e.id}:{j}' for j in range(2 * copies - 2)]
        nodes.extend(internal)
        route = [e.u] + internal + [e.v]
        for j, (u, v) in enumerate(zip(route, route[1:])):
            edges.append({'id': f'{e.id}#segment{j}', 'u': u, 'v': v, 'p': 1,
                          'risks': [f'{e.risks[0]}#copy{j // 2}'] if j % 2 == 0 else []})
    return Instance({'name': instance.name + f'_amplified{copies}', 'nodes': nodes,
                     'edges': edges, 'risks': risks, 's': instance.s, 't': instance.t,
                     'source': {'kind': 'synthetic', 'generator': 'theory_examples.amplify_paired_causes'},
                     'parameters': {'copies': copies, 'q': q}})


def endpoint_support_components(instance):
    """Count components of G[V(R_a)], allowing unaffected induced edges.

    This is deliberately NOT the number of components formed by affected edges
    alone (the distinct SRLG color-span convention).
    """
    adjacency = defaultdict(set)
    support = {a: set() for a in instance.risks}
    for e in instance.edges:
        adjacency[e.u].add(e.v)
        adjacency[e.v].add(e.u)
        for a in e.risks:
            support[a].update((e.u, e.v))
    counts = {}
    for a, vertices in support.items():
        remaining = set(vertices)
        count = 0
        while remaining:
            count += 1
            todo = [remaining.pop()]
            while todo:
                u = todo.pop()
                new = adjacency[u].intersection(remaining)
                remaining.difference_update(new)
                todo.extend(new)
        counts[a] = count
    return counts


def nested_cause_ladder(columns=8, p=.995, q=.002, direction='suffix'):
    """Width-two ladder with unbounded overlapping nested common causes.

    ``suffix``: a_j disables top edges j,...,columns. Under the stored natural
    edge order, all introduced causes have identical future effects: at most
    two future-effect unions, despite risk-interface width ``columns``.
    ``prefix``: a_j disables top edges 1,...,j. The future effects form a chain
    and at most columns+1 unions suffice. Both variants explicitly contain
    columns*(columns+1)//2 cause-edge incidences.
    """
    if columns < 1 or direction not in ('suffix', 'prefix'):
        raise ValueError('Positive columns and suffix/prefix direction required')
    nodes = [f'{row}:{i}' for i in range(columns + 1) for row in (0, 1)]
    risks = [{'id': f'a{j}', 'q': q} for j in range(1, columns + 1)]
    edges = []
    for i in range(columns + 1):
        edges.append({'id': f'rung{i}', 'u': f'0:{i}', 'v': f'1:{i}', 'p': p, 'risks': []})
        if i < columns:
            j = i + 1
            controlling = range(1, j + 1) if direction == 'suffix' else range(j, columns + 1)
            edges.append({'id': f'top{j}', 'u': f'0:{i}', 'v': f'0:{j}', 'p': p,
                          'risks': [f'a{a}' for a in controlling]})
            edges.append({'id': f'bottom{j}', 'u': f'1:{i}', 'v': f'1:{j}', 'p': p, 'risks': []})
    return Instance({
        'name': f'nested_{direction}_ladder_l{columns}', 'nodes': nodes, 'edges': edges,
        'risks': risks, 's': '0:0', 't': f'1:{columns}',
        'positions': {f'{row}:{i}': [i, -row] for i in range(columns + 1) for row in (0, 1)},
        'source': {'kind': 'synthetic', 'generator': 'theory_examples.nested_cause_ladder'},
        'parameters': {'columns': columns, 'p': p, 'q': q, 'direction': direction},
        'theory': {'physical_treewidth': 2, 'natural_order_rho': columns,
                   'future_union_bound': 2 if direction == 'suffix' else columns + 1,
                   'risk_edge_incidences': columns * (columns + 1) // 2},
    })


def future_union_certificate(instance, order=None, state_limit=1000000):
    """Enumerate effect unions alone at every introduction and edge event.

    This is a probability-independent structural check, not a reliability
    solver. It uses immutable sets instead of the bitset inference engine.
    """
    order = list(range(len(instance.edges))) if order is None else list(order)
    if sorted(order) != list(range(len(instance.edges))):
        raise ValueError('Order must be an edge-index permutation')
    effects = {a: set() for a in instance.risks}
    for i, ei in enumerate(order):
        for a in instance.edges[ei].risks:
            effects[a].add(i)
    introductions = defaultdict(list)
    for a, edges in effects.items():
        if edges:
            introductions[min(edges)].append(a)
    unions = {frozenset()}
    records = []
    for i, ei in enumerate(order):
        for a in sorted(introductions[i]):
            unions |= {u.union(effects[a]) for u in unions}
            if len(unions) > state_limit:
                raise OverflowError('Future-union certificate exceeded state limit')
            records.append({'event': 'introduce', 'position': i, 'cause': a, 'unions': len(unions)})
        unions = {u.difference((i,)) for u in unions}
        records.append({'event': 'edge', 'position': i, 'edge': instance.edges[ei].id,
                        'unions': len(unions)})
    return {'maximum_unions': max((x['unions'] for x in records), default=1), 'events': records}


def uniformize_paired_probabilities(instance, copies, subdivision, p=.8, q=.1,
                                   certificate=None):
    """Construct the two-variable fixed-probability hardness oracle instance.

    Every original physical edge becomes a ``subdivision``-edge path with
    residual survival p. A controlled original edge receives matching cause
    copies at path-edge positions 0,2,...,2*(copies-1). Thus the original
    model's effective residual survival is p**subdivision and its effective
    cause absence is (1-q)**copies. Require subdivision >= 2*copies-1 so
    controlled copies have disjoint endpoints. The original input must be a
    paired-hardness base: residuals are one, each raw support induces exactly
    two isolated controlled edges, and distinct raw supports are disjoint.
    In particular, two adjacent edges of the same cause are outside this
    helper's contract. Its validation checks only some of these preconditions.

    Return (model, exact_parameters). Decimal values and Fraction inputs are
    interpreted exactly in the second result. JSON carries binary64 values
    plus exact uniform-probability metadata. If an original decomposition is
    supplied, its width-two subdivision extension is retained under
    model.data['theory_decomposition'] for independent validation.

    This function was appended after the nested-family benchmark; all earlier
    source bytes and the original benchmark hash are preserved in audit.
    """
    from fractions import Fraction

    if not isinstance(copies, int) or not isinstance(subdivision, int):
        raise ValueError('Integer copies and subdivision lengths are required')
    if copies < 1 or subdivision < 2 * copies - 1:
        raise ValueError('Need copies >= 1 and subdivision >= 2*copies-1')
    p_exact = p if isinstance(p, Fraction) else Fraction(str(p))
    q_exact = q if isinstance(q, Fraction) else Fraction(str(q))
    if not 0 < p_exact <= 1 or not 0 < q_exact < 1:
        raise ValueError('Need 0 < p <= 1 and 0 < q < 1')
    counts = {a: 0 for a in instance.risks}
    owner = {}
    for e in instance.edges:
        if e.p != 1 or len(e.risks) > 1:
            raise ValueError('Original residuals must be perfect with at most one cause per edge')
        for a in e.risks:
            counts[a] += 1
            for v in (e.u, e.v):
                if v in owner and owner[v] != a:
                    raise ValueError('Original raw endpoint supports must be disjoint')
                owner[v] = a
    if any(c != 2 for c in counts.values()):
        raise ValueError('Every original cause must affect exactly two edges')

    nodes, edges, exact = list(instance.nodes), [], {}
    risks = [{'id': f'{a}#uniform{j}', 'q': float(q_exact)}
             for a in instance.risks for j in range(copies)]
    for risk in risks:
        exact['q:' + risk['id']] = q_exact

    extension = None
    if certificate is not None:
        old_bags = [list(bag) for bag in certificate['bags']]
        extension = {'bags': [list(bag) for bag in old_bags],
                     'tree_edges': [list(pair) for pair in certificate['tree_edges']],
                     'width': max(map(len, old_bags)) - 1, 'root': certificate.get('root', 0)}
        hosts = {}
        for e in instance.edges:
            hosts[e.id] = next((i for i, bag in enumerate(old_bags) if e.u in bag and e.v in bag), None)
            if hosts[e.id] is None:
                raise ValueError('Supplied decomposition does not host an original edge')

    for e in instance.edges:
        internal = [f'uniform:{e.id}:{j}' for j in range(1, subdivision)]
        nodes.extend(internal)
        route = [e.u] + internal + [e.v]
        chain = []
        for j, (u, v) in enumerate(zip(route, route[1:])):
            risk = []
            if e.risks and j % 2 == 0 and j // 2 < copies:
                risk = [f'{e.risks[0]}#uniform{j // 2}']
            edge_id = f'{e.id}#uniform_segment{j}'
            edges.append({'id': edge_id, 'u': u, 'v': v, 'p': float(p_exact), 'risks': risk})
            exact['p:' + edge_id] = p_exact
            if extension is not None:
                new_bag = list(dict.fromkeys((e.u, u, v)))
                index = len(extension['bags'])
                extension['bags'].append(new_bag)
                if chain:
                    extension['tree_edges'].append([chain[-1], index])
                chain.append(index)
        if extension is not None:
            extension['tree_edges'].append([chain[-1], hosts[e.id]])

    data = {'name': instance.name + f'_uniform_k{copies}_l{subdivision}',
            'nodes': nodes, 'edges': edges, 'risks': risks, 's': instance.s, 't': instance.t,
            'source': {'kind': 'synthetic', 'generator': 'theory_examples.uniformize_paired_probabilities'},
            'parameters': {'copies': copies, 'subdivision': subdivision,
                           'p_exact': str(p_exact), 'q_exact': str(q_exact),
                           'effective_residual_survival': str(p_exact ** subdivision),
                           'effective_cause_absence': str((1 - q_exact) ** copies)}}
    if extension is not None:
        data['theory_decomposition'] = extension
    return Instance(data), exact
