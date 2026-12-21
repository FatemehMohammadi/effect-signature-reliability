"""Actual cable-membership service models and transparent scenario parameters."""
from __future__ import annotations
import hashlib
import math
import copy
import networkx as nx


def _in_box(coordinate, box):
    lon, lat = coordinate
    lo, hi, la, ha = box
    return la <= lat <= ha and (lo <= lon <= hi if lo <= hi else lon >= lo or lon <= hi)


def build_case(facts, region, residual_p=.999, cable_q=.005, landing_q=.001):
    """Largest component of a regional cable/landing incidence graph.

    Each retained cable has at least two selected regional landing points.
    An operating cable is one idealized all-or-nothing service hyperedge.
    Each landing-site event disables every incidence at that named location.
    The catalog's point identifies a geographic landing, not necessarily a
    single shared building: sharing the site-level event is an explicit model.
    """
    selected = {x['id']: x for x in facts['landings']
                if _in_box(x['coordinates'], facts['regions'][region])}
    eligible = []
    for cable in facts['cables']:
        if cable['is_planned'] is not False or cable['rfs_year'] is None or cable['rfs_year'] > 2026:
            continue
        endpoints = sorted(set(cable['landing_points']) & selected.keys())
        if len(endpoints) >= 2:
            eligible.append((cable, endpoints))
    graph = nx.Graph()
    for cable, endpoints in eligible:
        graph.add_edges_from(('c:' + cable['id'], 'l:' + p) for p in endpoints)
    component = min(nx.connected_components(graph), key=lambda x: (-len(x), tuple(sorted(x))))
    graph = graph.subgraph(component).copy()
    edges = []
    labels, positions = {}, {}
    risk_records = []
    for cable, endpoints in eligible:
        node = 'c:' + cable['id']
        if node not in graph:
            continue
        labels[node] = cable['name']
        endpoints = [p for p in endpoints if 'l:' + p in graph]
        risk_records.append({'id': 'cable:' + cable['id'], 'q': cable_q,
                             'kind': 'cable_service_outage', 'catalog_id': cable['id']})
        for p in endpoints:
            other = 'l:' + p
            labels[other] = selected[p]['name']
            positions[other] = selected[p]['coordinates']
            edges.append({'id': 'i' + str(len(edges)).zfill(4), 'u': node, 'v': other,
                          'p': residual_p,
                          'risks': ['cable:' + cable['id'], 'landing:' + p]})
    for node in sorted(graph):
        if node.startswith('l:'):
            risk_records.append({'id': 'landing:' + node[2:], 'q': landing_q,
                                 'kind': 'landing_site_outage', 'catalog_id': node[2:]})
    model = {'name': 'TeleGeography_' + region + '_service_incidence',
             'nodes': sorted(graph), 'edges': edges,
             'risks': sorted(risk_records, key=lambda x: x['id']),
             'positions': positions,
             'metadata': {'region': region, 'labels': labels,
                          'source': 'https://www.submarinecablemap.com/',
                          'snapshot_utc': facts['retrieved_utc'],
                          'model': 'idealized cable-service incidence, no branch topology or capacity',
                          'failure_parameters': 'hypothetical mission probabilities, not fitted field rates',
                          'region_box': facts['regions'][region],
                          'terminal_rule': 'six diverse landing pairs with at least two incident cable systems',
                          'extraction': 'operational/RFS<=2026, >=2 region landings, largest incidence component'}}
    info = {'selected_region_landings': len(selected), 'eligible_region_cables': len(eligible),
            'retained_landings': sum(n.startswith('l:') for n in graph),
            'retained_cables': sum(n.startswith('c:') for n in graph),
            'excluded_component_nodes': sum(1 for n in
                {n for c, ps in eligible for n in ['c:'+c['id']]+['l:'+p for p in ps]} if n not in graph)}
    return model, info


def great_circle(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, [*a, *b])
    x = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1., x)))


def select_terminal_pairs(model, count=6):
    graph = nx.Graph((e['u'], e['v']) for e in model['edges'])
    eligible = sorted(n for n in graph if n.startswith('l:') and graph.degree(n) >= 2)
    candidates = [(a, b) for i, a in enumerate(eligible) for b in eligible[i+1:]]
    # Select long-distance pairs while limiting reuse of the same endpoint.
    candidates.sort(key=lambda p: (-great_circle(model['positions'][p[0]], model['positions'][p[1]]), p))
    result, usage = [], {}
    for cap in (1, 2, count):
        for p in candidates:
            if list(p) not in result and max(usage.get(p[0],0), usage.get(p[1],0)) < cap:
                result.append(list(p))
                for x in p: usage[x] = usage.get(x, 0) + 1
                if len(result) == min(count, len(candidates)): return result
    return result


def scenario_parameters(instance, edge_failure, cable_failure, landing_failure,
                        heterogeneity_seed=0, protected=(), protection_effect=.9):
    """Deterministic bounded heterogeneity; exact mean is not calibrated.

    Stable SHA256-generated multipliers in [0.5,1.5] avoid probability ranking
    tied to catalog ordering. Seed zero is homogeneous; seeds 1..N assign
    independently reproducible heterogeneity across actual cause memberships.
    """
    params = {'p:' + e.id: 1. - edge_failure for e in instance.edges}
    protected = set(protected)
    for risk in instance.risks:
        if risk.startswith('cable:'):
            rate = cable_failure
        elif risk.startswith('area:'):
            # An independently specified modeled shock class, not an observed
            # meteorological frequency. Fixed at half the cable scenario rate.
            rate = .5 * cable_failure
        else:
            rate = landing_failure
        if heterogeneity_seed:
            value = int.from_bytes(hashlib.sha256((str(heterogeneity_seed)+':'+risk).encode()).digest()[:8], 'big')
            rate *= .5 + value / (2**64 - 1)
        if risk in protected: rate *= 1. - protection_effect
        params['q:' + risk] = rate
    return params


def independent_parameters(instance, params):
    result = {}
    for edge in instance.edges:
        p = params['p:' + edge.id]
        for risk in edge.risks: p *= 1. - params['q:' + risk]
        result['p:' + edge.id] = p
    return result


def add_geographic_shocks(model, radius_km, max_regions=3):
    """Three deterministic circular landing-site disruption scenarios.

    Centers greedily maximize newly covered sites, then total sites, then ID.
    Centers must be separated by at least one radius; disks may overlap.
    Disks with fewer than two retained landing sites are excluded. This is a
    transparent geometric exposure model, not observed hazard footprints.
    """
    result = copy.deepcopy(model)
    points = result['positions']
    candidates = {v: {w for w in points if great_circle(points[v], points[w]) <= radius_km}
                  for v in points}
    candidates = {v: s for v, s in candidates.items() if len(s) >= 2}
    chosen, covered = [], set()
    while candidates and len(chosen) < max_regions:
        center = min(candidates, key=lambda v: (-len(candidates[v]-covered),
                                                -len(candidates[v]), v))
        support = candidates[center]
        if not support - covered:
            break
        name = 'area:' + str(int(radius_km)) + 'km:' + center[2:]
        result['risks'].append({'id': name, 'q': .0025,
                                'kind': 'modeled_geographic_landing_disruption',
                                'center': center, 'radius_km': radius_km,
                                'affected_landings': sorted(support)})
        for edge in result['edges']:
            if edge['u'] in support or edge['v'] in support:
                edge['risks'].append(name)
        chosen.append(center)
        covered.update(support)
        candidates = {v: s for v, s in candidates.items()
                      if great_circle(points[center], points[v]) >= radius_km}
    result['name'] += '_geo' + str(int(radius_km))
    result['metadata']['geographic_shocks'] = {
        'radii_km': radius_km, 'centers': chosen,
        'note': 'synthetic circular exposure regions on actual catalog landing coordinates; independent shocks'}
    result['risks'].sort(key=lambda x: x['id'])
    return result
