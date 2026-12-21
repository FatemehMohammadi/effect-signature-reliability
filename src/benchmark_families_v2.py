"""Controlled families separating physical width, cause lifetime, and branching.

They are structural benchmarks, not calibrated engineering examples.
"""
from __future__ import annotations
from model import Instance


def grid_strip(rows=3, columns=24, risk_span=2, p=.995, q=.005):
    if rows < 2 or columns < 2 or risk_span < 0:
        raise ValueError('rows,columns >=2 and risk_span >=0 required')
    nodes = [f'{j}:{i}' for j in range(columns) for i in range(rows)]
    risks = ([dict(id=f'a{j}', q=q) for j in range(columns-1)]
             if risk_span else [])
    edges = []
    for j in range(columns):
        for i in range(rows-1):
            edges.append(dict(id=f'v{j}:{i}', u=f'{j}:{i}', v=f'{j}:{i+1}',
                              p=p, risks=[]))
        if j < columns-1:
            for i in range(rows):
                affecting = [f'a{a}' for a in range(max(0, j-risk_span+1), j+1)
                             if a % rows == i] if risk_span else []
                edges.append(dict(id=f'h{j}:{i}', u=f'{j}:{i}', v=f'{j+1}:{i}',
                                  p=p, risks=affecting))
    return Instance(dict(name=f'grid_h{rows}_c{columns}_span{risk_span}',
                         nodes=nodes, edges=edges, risks=risks, s='0:0',
                         t=f'{columns-1}:{rows-1}',
                         positions={f'{j}:{i}': [j, i] for j in range(columns)
                                    for i in range(rows)},
                         family='grid_strip', rows=rows, columns=columns,
                         risk_span=risk_span,
                         source={'kind': 'controlled synthetic benchmark'}))


def branching_two_tree(depth=4, p=.995, q=.005):
    """Two-terminal series-parallel graph with a genuinely binary decomposition.

    An interval is either a two-edge leaf path, or two parallel paths each
    containing two recursively refined intervals. A parent risk affects
    one boundary edge in each of the four child regions; cause occurrence
    subtrees therefore meet at genuine joins. Each leaf additionally has
    its own local shared cause. The generator supplies a width-two TD.
    """
    import networkx as nx
    if depth < 0:
        raise ValueError('depth must be nonnegative')
    nodes = ['s', 't']; edges = []; risks = []; tree = nx.Graph()
    count = 0

    def fresh():
        nonlocal count
        v = f'x{count}'; count += 1; nodes.append(v); return v

    def edge(u, v, rs):
        identifier = f'e{len(edges)}'
        edges.append(dict(id=identifier, u=u, v=v, p=p, risks=rs))
        return len(edges)-1

    def visit(u, v, level, tag):
        center = 'b:'+tag
        tree.add_node(center, bag={u, v})
        risk = 'a:'+tag; risks.append(dict(id=risk, q=q))
        if not level:
            w = fresh(); leaf = center+':leaf'
            tree.add_node(leaf, bag={u, v, w}); tree.add_edge(center, leaf)
            a = edge(u, w, [risk]); b = edge(w, v, [risk])
            return center, [a, b]
        boundaries = []
        for branch in range(2):
            mid = fresh(); junction = center+f':{branch}'
            tree.add_node(junction, bag={u, v, mid}); tree.add_edge(center, junction)
            for side, (a, b) in enumerate(((u, mid), (mid, v))):
                child, boundary = visit(a, b, level-1, tag+f'{branch}{side}')
                tree.add_edge(junction, child)
                # One affected edge from each child creates cross-join cause routing.
                chosen = boundary[0]
                edges[chosen]['risks'].append(risk)
                boundaries.append(chosen)
        return center, boundaries

    visit('s', 't', depth, 'root')
    instance = Instance(dict(name=f'branching_two_tree_d{depth}', nodes=nodes,
                             edges=edges, risks=risks, s='s', t='t',
                             family='branching_two_tree', depth=depth,
                             source={'kind': 'controlled synthetic benchmark'}))
    return instance, tree


def decomposition_to_json(tree):
    return {'bags': {str(n): sorted(a['bag']) for n, a in tree.nodes(data=True)},
            'edges': [[str(u), str(v)] for u, v in tree.edges()]}


def decomposition_from_json(data):
    import networkx as nx
    tree = nx.Graph()
    tree.add_nodes_from((n, dict(bag=set(b))) for n, b in data['bags'].items())
    tree.add_edges_from(data['edges'])
    return tree
