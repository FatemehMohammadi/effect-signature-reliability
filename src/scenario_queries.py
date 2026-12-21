"""Auditable conditioning and access-design queries for joint hazard catalogues.

The background circuit is compiled once per design. A categorical weather
outcome forces its affected residual-edge inputs to zero; this is exact because
the weather variable is independent of the background primitive variables.
Both success and failure roots are evaluated directly. Vectorization changes
only the evaluator, not the probability model or compiled graph.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from math import fsum
from time import perf_counter

from model import Instance


def with_access_design(instance, source_landings, target_landings):
    """Attach perfect virtual access links, keeping every physical risk active."""
    source_landings = tuple(sorted(set(source_landings)))
    target_landings = tuple(sorted(set(target_landings)))
    if not source_landings or not target_landings:
        raise ValueError('Each region requires at least one selected landing')
    if set(source_landings) & set(target_landings):
        raise ValueError('Access regions must be disjoint')
    if not set(source_landings + target_landings) <= set(instance.nodes):
        raise ValueError('Unknown landing in access design')
    s, t = '__access_source__', '__access_target__'
    if {s, t} & set(instance.nodes):
        raise ValueError('Reserved virtual terminal already exists')
    data = deepcopy(instance.data)
    data['nodes'] = list(instance.nodes) + [s, t]
    data['s'], data['t'] = s, t
    for terminal, landings in ((s, source_landings), (t, target_landings)):
        for landing in landings:
            edge_id = terminal + ':' + landing
            if any(e['id'] == edge_id for e in data['edges']):
                raise ValueError('Reserved access edge already exists')
            data['edges'].append({'id': edge_id, 'u': terminal, 'v': landing,
                                  'p': 1.0, 'risks': []})
    data['access_design'] = {
        'source_landings': list(source_landings),
        'target_landings': list(target_landings),
        'assumption': 'Perfect external access/interconnection; original landing and cable risks remain active.',
    }
    data['name'] = instance.name + '_access_' + '_'.join(source_landings + target_landings)
    return Instance(data)


def prune_relevant(instance):
    """Keep precisely the block-chain edges that can lie on a simple s--t path.

    Returns (reduced instance, original indices). Parallel edges are preserved.
    Removing unrelated blocks is safe with shared causes: their effects on
    retained edges and their original probabilities are unchanged.
    """
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(instance.nodes)
    graph.add_edges_from((e.u, e.v) for e in instance.edges)
    if not nx.has_path(graph, instance.s, instance.t):
        data = {'name': instance.name + '_disconnected',
                'nodes': [instance.s, instance.t], 'edges': [], 'risks': [],
                's': instance.s, 't': instance.t}
        return Instance(data), []
    blocks = list(nx.biconnected_components(graph))
    articulation = set(nx.articulation_points(graph))
    tree = nx.Graph()
    membership = {}
    for i, block in enumerate(blocks):
        tree.add_node(('b', i))
        for vertex in block:
            membership.setdefault(vertex, []).append(i)
            if vertex in articulation:
                tree.add_edge(('b', i), ('v', vertex))
    def host(vertex):
        return ('v', vertex) if vertex in articulation else ('b', membership[vertex][0])
    chain = nx.shortest_path(tree, host(instance.s), host(instance.t))
    selected = {i for kind, i in chain if kind == 'b'}
    retained_pairs = set()
    for i in selected:
        retained_pairs.update(frozenset((u, v)) for u, v in graph.subgraph(blocks[i]).edges())
    indices = [i for i, e in enumerate(instance.edges)
               if frozenset((e.u, e.v)) in retained_pairs]
    used_nodes = {instance.s, instance.t}
    used_risks = set()
    for i in indices:
        e = instance.edges[i]
        used_nodes.update((e.u, e.v)); used_risks.update(e.risks)
    data = deepcopy(instance.data)
    data['nodes'] = [v for v in instance.nodes if v in used_nodes]
    data['edges'] = [deepcopy(instance.data['edges'][i]) for i in indices]
    data['risks'] = [deepcopy(r) for r in instance.data.get('risks', []) if str(r['id']) in used_risks]
    data['positions'] = {v: p for v, p in instance.positions.items() if v in used_nodes}
    data['preprocessing'] = {'method': 'terminal block-chain', 'original_edge_indices': indices,
                             'original_nodes': len(instance.nodes), 'original_edges': len(instance.edges)}
    return Instance(data), indices


def remap_catalog(catalog, original_indices):
    """Preserve total count while merging identical footprints after pruning."""
    inverse = {old: new for new, old in enumerate(original_indices)}
    counts = {}
    for outcome in catalog['outcomes']:
        footprint = tuple(sorted(inverse[e] for e in outcome['disabled_edges'] if e in inverse))
        counts[footprint] = counts.get(footprint, 0) + int(outcome['count'])
    denominator = int(catalog['denominator'])
    if sum(counts.values()) != denominator or denominator <= 0:
        raise ValueError('Catalogue counts do not sum to its positive denominator')
    return [{'edges': list(edges), 'count': count,
             'probability': Fraction(count, denominator)}
            for edges, count in sorted(counts.items())]


def as_hazard(outcomes, hazard_id='weather'):
    return {'id': hazard_id, 'outcomes': [
        {'edges': x['edges'], 'probability': x['probability']} for x in outcomes]}


def evaluate_conditioned(circuit, roots, instance, outcomes, parameters=None,
                         batch_size=32, scalar=False, return_values=False):
    """Evaluate one compiled circuit over all distinct categorical footprints.

    Memory is bounded by batch_size times the gate count. Footprint values are
    returned optionally so weight-only queries can reuse them with no inference.
    This evaluator uses binary64; it is not a certified rational computation.
    """
    import numpy as np
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    parameters = dict(instance.parameters() if parameters is None else parameters)
    start = perf_counter()
    r_values, u_values = [], []
    if scalar:
        for outcome in outcomes:
            conditional = dict(parameters)
            for i in outcome['edges']:
                conditional['p:' + instance.edges[i].id] = 0.0
            r, u = circuit.evaluate(conditional, roots)
            r_values.append(float(r)); u_values.append(float(u))
    else:
        for first in range(0, len(outcomes), batch_size):
            block = outcomes[first:first + batch_size]
            conditional = dict(parameters)
            affected = {}
            for j, outcome in enumerate(block):
                for i in outcome['edges']:
                    affected.setdefault(i, []).append(j)
            for i, rows in affected.items():
                key = 'p:' + instance.edges[i].id
                values = np.full(len(block), float(parameters[key]))
                values[rows] = 0.0
                conditional[key] = values
            r, u = circuit.evaluate(conditional, roots)
            r_values.extend(np.broadcast_to(r, (len(block),)).tolist())
            u_values.extend(np.broadcast_to(u, (len(block),)).tolist())
    weights = [float(x['probability']) for x in outcomes]
    result = {'reliability': fsum(w * r for w, r in zip(weights, r_values)),
              'unreliability': fsum(w * u for w, u in zip(weights, u_values)),
              'evaluation_seconds': perf_counter() - start,
              'outcomes': len(outcomes), 'batch_size': 1 if scalar else batch_size}
    if return_values:
        result.update({'conditional_R': r_values, 'conditional_U': u_values})
    return result


def independent_surrogate(instance):
    """A comparison model; dependence is deliberately removed and labeled."""
    data = deepcopy(instance.data)
    data['risks'] = []
    for edge in data['edges']:
        edge['risks'] = []
    data['name'] = instance.name + '_independent_marginals'
    return Instance(data)


def independent_parameters(instance, outcomes, parameters=None):
    parameters = instance.parameters() if parameters is None else parameters
    weather_failure = [0.0] * len(instance.edges)
    for outcome in outcomes:
        for i in outcome['edges']:
            weather_failure[i] += float(outcome['probability'])
    result = {}
    for i, edge in enumerate(instance.edges):
        survival = parameters['p:' + edge.id] * max(0.0, 1.0 - weather_failure[i])
        for risk in edge.risks:
            survival *= 1.0 - parameters['q:' + risk]
        result['p:' + edge.id] = survival
    return result


def independent_landing_weather_parameters(instance, outcomes, parameters=None):
    """Remove only cross-landing weather dependence, retaining background causes.

    Every weather footprint must cover all retained incidences of each exposed
    landing. Replace that landing's intrinsic cause by the union of two
    independent causes with the same support: q'_l=1-(1-q_l)(1-w_l).
    This retains within-landing dependence, cable dependence, and all p inputs.
    """
    result = dict(instance.parameters() if parameters is None else parameters)
    landing_edges = {risk: {i for i, edge in enumerate(instance.edges) if risk in edge.risks}
                     for risk in instance.risks if risk.startswith('landing:')}
    if any(sum(risk.startswith('landing:') for risk in edge.risks) > 1 for edge in instance.edges):
        raise ValueError('This service-model comparator requires disjoint landing supports')
    covered = set().union(*landing_edges.values()) if landing_edges else set()
    marginal = {risk: 0.0 for risk in landing_edges}
    for outcome in outcomes:
        disabled = set(outcome['edges'])
        if not disabled <= covered:
            raise ValueError('Weather affects an edge without a landing-site cause')
        for risk, indices in landing_edges.items():
            intersection = disabled & indices
            if intersection and intersection != indices:
                raise ValueError('Weather does not disable an entire retained landing support')
            if intersection:
                marginal[risk] += float(outcome['probability'])
    for risk, failure in marginal.items():
        old = result['q:' + risk]
        result['q:' + risk] = old + (1.0 - old) * min(1.0, failure)
    return result
