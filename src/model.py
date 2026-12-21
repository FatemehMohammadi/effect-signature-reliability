"""Validated data model and deterministic edge-order heuristics.

Probabilities: p = individual edge survival; q = common-cause occurrence.
No measured probability is inferred from a topology.
"""
from __future__ import annotations
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import random


@dataclass(frozen=True)
class Edge:
    id: str
    u: str
    v: str
    p: float
    risks: tuple[str, ...]


class Instance:
    def __init__(self, data: dict):
        self.data = data
        self.name = str(data.get('name', 'network'))
        self.nodes = tuple(str(x) for x in data['nodes'])
        node_set = set(self.nodes)
        if len(node_set) != len(self.nodes):
            raise ValueError('Duplicate node IDs')
        self.risks = tuple(str(r['id']) for r in data.get('risks', []))
        if len(set(self.risks)) != len(self.risks):
            raise ValueError('Duplicate risk IDs')
        self.q = {str(r['id']): float(r['q']) for r in data.get('risks', [])}
        self.edges = tuple(Edge(str(e['id']), str(e['u']), str(e['v']),
                                float(e['p']), tuple(str(r) for r in e.get('risks', [])))
                           for e in data['edges'])
        if len({e.id for e in self.edges}) != len(self.edges):
            raise ValueError('Duplicate edge IDs')
        for e in self.edges:
            if e.u not in node_set or e.v not in node_set or e.u == e.v:
                raise ValueError('Invalid endpoints')
            if not 0 <= e.p <= 1 or len(set(e.risks)) != len(e.risks):
                raise ValueError('Invalid edge probability/risk list')
            if any(r not in self.q for r in e.risks):
                raise ValueError('Unknown risk')
        if any(not 0 <= q <= 1 for q in self.q.values()):
            raise ValueError('Invalid risk probability')
        self.s = str(data.get('s', self.nodes[0]))
        self.t = str(data.get('t', self.nodes[-1]))
        if self.s not in node_set or self.t not in node_set or self.s == self.t:
            raise ValueError('Two distinct terminals required')
        self.positions = data.get('positions', {})

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def parameters(self):
        return {**{'p:' + e.id: e.p for e in self.edges},
                **{'q:' + r: self.q[r] for r in self.risks}}

    def save(self, path):
        Path(path).write_text(json.dumps(self.data, indent=2) + '\n')


def schedule(instance: Instance, order=None):
    """Return an edge-host path decomposition, with s and t retained.

    The bag at step i contains vertices whose edge-incidence intervals cover i,
    plus the terminals. Risk intervals extend from first to last affected edge.
    """
    order = list(range(len(instance.edges))) if order is None else list(order)
    if sorted(order) != list(range(len(instance.edges))):
        raise ValueError('Order must be an edge-index permutation')
    first_v, last_v, first_r, last_r = {}, {}, {}, {}
    for i, ei in enumerate(order):
        e = instance.edges[ei]
        for v in (e.u, e.v):
            first_v.setdefault(v, i); last_v[v] = i
        for r in e.risks:
            first_r.setdefault(r, i); last_r[r] = i
    # Recycle active risk slots: mask length depends on the interface, not on
    # the total number of primitive causes in the instance.
    import heapq
    ri, free_slots, next_slot = {}, [], 0
    start_v, stop_v, start_r, stop_r = {}, {}, {}, {}
    pins = {instance.s, instance.t}
    for v, i in first_v.items():
        if v not in pins: start_v.setdefault(i, []).append(v)
    for v, i in last_v.items():
        if v not in pins: stop_v.setdefault(i, []).append(v)
    for r, i in first_r.items(): start_r.setdefault(i, []).append(r)
    for r, i in last_r.items(): stop_r.setdefault(i, []).append(r)
    active = [instance.s, instance.t]
    active_r = set()
    steps = []
    max_bag, max_risk = 2, 0
    max_raw_bag = 0
    for i, ei in enumerate(order):
        nv = sorted(start_v.get(i, []))
        active.extend(nv)
        nr = sorted(start_r.get(i, []))
        for r in nr:
            if free_slots: ri[r] = heapq.heappop(free_slots)
            else: ri[r] = next_slot; next_slot += 1
        active_r.update(nr)
        e = instance.edges[ei]
        keep = [j for j, v in enumerate(active) if v not in stop_v.get(i, [])]
        retired = sum(1 << ri[r] for r in stop_r.get(i, []))
        raw_bag = sum(first_v.get(v, len(order)) <= i <= last_v.get(v, -1) for v in active)
        steps.append({'edge': ei, 'new_vertices': len(nv),
                      'new_risks': [(r, 1 << ri[r]) for r in nr],
                      'u': active.index(e.u), 'v': active.index(e.v),
                      'edge_risk_mask': sum(1 << ri[r] for r in e.risks),
                      'retired_risk_mask': retired, 'keep': tuple(keep),
                      'bag_size': len(active), 'rho': len(active_r)})
        max_bag = max(max_bag, len(active)); max_risk = max(max_risk, len(active_r))
        max_raw_bag = max(max_raw_bag, raw_bag)
        active = [active[j] for j in keep]
        active_r.difference_update(stop_r.get(i, []))
        for r in stop_r.get(i, []): heapq.heappush(free_slots, ri.pop(r))
    return steps, {'physical_bag_max': max_bag, 'risk_interface_max': max_risk,
                   'unretained_pathwidth_bound': max(0, max_raw_bag - 1),
                   'edges': len(order), 'risks': len(instance.risks)}


def choose_order(instance: Instance, trials=16, seed=1729):
    """Reproducible order heuristic; no optimal-width claim.

    Score actual edge-host interfaces for coordinate sweeps, BFS vertex orders,
    and the supplied edge order. Include the terminals in every scored bag.
    """
    candidates = [('input', list(range(len(instance.edges))))]
    adj = {v: [] for v in instance.nodes}
    for e in instance.edges:
        adj[e.u].append(e.v); adj[e.v].append(e.u)
    rng = random.Random(seed)
    starts = list(dict.fromkeys([instance.s, instance.t] +
                                sorted(instance.nodes, key=lambda v: (len(adj[v]), v))[:4] +
                                rng.sample(list(instance.nodes), min(trials, len(instance.nodes)))))
    vertex_orders = []
    for st in starts:
        seen = {st}; seq = []; todo = deque([st])
        while len(seq) < len(instance.nodes):
            while todo:
                u = todo.popleft(); seq.append(u)
                for v in sorted(adj[u], key=lambda v: (len(adj[v]), v)):
                    if v not in seen: seen.add(v); todo.append(v)
            for v in instance.nodes:
                if v not in seen: seen.add(v); todo.append(v); break
        vertex_orders.extend([('bfs:' + st, seq), ('reverse_bfs:' + st, seq[::-1])])
    if all(v in instance.positions and len(instance.positions[v]) >= 2 for v in instance.nodes):
        for ax in (0, 1):
            seq = sorted(instance.nodes, key=lambda v: (instance.positions[v][ax], v))
            vertex_orders.extend([('coordinate:' + str(ax), seq), ('coordinate_reverse:' + str(ax), seq[::-1])])
    for name, seq in vertex_orders:
        rank = {v: j for j, v in enumerate(seq)}
        order = sorted(range(len(instance.edges)),
                       key=lambda j: (max(rank[instance.edges[j].u], rank[instance.edges[j].v]),
                                      min(rank[instance.edges[j].u], rank[instance.edges[j].v]), j))
        candidates.append((name, order))
    best = None
    for name, order in candidates:
        _, meta = schedule(instance, order)
        b, r = meta['physical_bag_max'], meta['risk_interface_max']
        # Bell-state proxy: b*log2(b) is conservative, risk factor is exactly 2^r.
        import math
        score = (b * math.log2(max(2, b)) + r, b, r)
        if best is None or score < best[0]: best = (score, name, order, meta)
    return best[2], {**best[3], 'ordering': best[1], 'ordering_candidates': len(candidates)}
