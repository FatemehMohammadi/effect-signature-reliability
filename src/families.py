"""Transparent synthetic families for structural and numerical experiments."""
from model import Instance


def corridor_ladder(blocks=8, block_length=3, p=0.99, q=0.01, heterogeneous=True):
    columns = blocks * block_length + 1
    nodes = [f'{r}:{j}' for j in range(columns) for r in (0, 1)]
    risks = [{'id': f'a{b}', 'q': q * (0.75 + 0.5 * ((b * 7) % 11) / 10) if heterogeneous else q,
              'description': 'Synthetic common cause on two neighboring top-rail blocks'}
             for b in range(max(0, blocks - 1))]
    edges = []
    for j in range(columns):
        edges.append({'id': f'rung{j}', 'u': f'0:{j}', 'v': f'1:{j}', 'p': p, 'risks': []})
        if j < columns - 1:
            b = j // block_length
            rs = [f'a{a}' for a in (b - 1, b) if 0 <= a < blocks - 1]
            edges.append({'id': f'top{j}', 'u': f'0:{j}', 'v': f'0:{j+1}', 'p': p, 'risks': rs})
            edges.append({'id': f'bottom{j}', 'u': f'1:{j}', 'v': f'1:{j+1}', 'p': p, 'risks': []})
    return Instance({'name': f'corridor_b{blocks}_l{block_length}', 'nodes': nodes, 'edges': edges,
                     'risks': risks, 's': '0:0', 't': f'1:{columns-1}',
                     'positions': {f'{r}:{j}': [j, -r] for j in range(columns) for r in (0, 1)},
                     'source': {'kind': 'synthetic', 'generator': 'families.corridor_ladder'},
                     'parameters': {'blocks': blocks, 'block_length': block_length, 'p': p, 'q_base': q}})


def diamond_vertex_cover(n, pairs):
    nodes = [str(i) for i in range(3 * len(pairs) + 1)]
    edges = []
    for i, (u, v) in enumerate(pairs):
        a = 3 * i
        for j, risk in enumerate((u, v), start=1):
            edges.append({'id': f'e{i}_{j}a', 'u': str(a), 'v': str(a+j), 'p': 1.0, 'risks': [f'a{risk}']})
            edges.append({'id': f'e{i}_{j}b', 'u': str(a+j), 'v': str(a+3), 'p': 1.0, 'risks': []})
    return Instance({'name': 'vertex_cover_diamonds', 'nodes': nodes, 'edges': edges,
                     'risks': [{'id': f'a{j}', 'q': .5} for j in range(n)], 's': nodes[0], 't': nodes[-1]})


def independence_surrogate(instance):
    """Preserve every individual link's survival marginal exactly (up to float)."""
    data = {**instance.data, 'name': instance.name + '_independent', 'risks': []}
    edges = []
    for e in instance.edges:
        p = e.p
        for r in e.risks: p *= 1 - instance.q[r]
        edges.append({'id': e.id, 'u': e.u, 'v': e.v, 'p': p, 'risks': []})
    data['edges'] = edges
    return Instance(data)
