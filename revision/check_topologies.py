"""Recompute the topology trials by tree decomposition with explicit cause assignments."""
from argparse import ArgumentParser
from collections import deque
from fractions import Fraction
from itertools import product
from hashlib import sha256
from pathlib import Path
import csv
import json
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from model import Instance
from tree_engine import solve_tree

HASHES = {
    'Interoute': '686b62be4bf07fe0b3d891527dd1a34708b2587c2c00a3d22a8ed84a1e952c59',
    'UsCarrier': 'a16111b4f40c088780f1da21d260084ab33b130891b7a0f8802f7412b3ee7d82',
}


def networks(directory, name):
    """Read the edge list directly. Use breadth-first search for the diameter."""
    data = (directory / (name + '.graphml')).read_bytes()
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f'Unexpected file checksum for {name}')
    edges = sorted({tuple(sorted((e.get('source'), e.get('target'))))
                    for e in ET.fromstring(data).iterfind('.//{*}edge')
                    if e.get('source') != e.get('target')})
    vertices = sorted({v for edge in edges for v in edge})
    neighbors = {v: [] for v in vertices}
    incident = {v: [] for v in vertices}
    for i, (u, v) in enumerate(edges):
        for a, b in ((u, v), (v, u)):
            neighbors[a].append(b)
            incident[a].append(i)

    diameter = -1
    for start in vertices:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in neighbors[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        for end in vertices:
            if dist[end] > diameter:
                diameter, s, t = dist[end], start, end

    eligible = [v for v in vertices if len(incident[v]) >= 2]
    for chosen in ([eligible[j * len(eligible) // 6] for j in range(6)], eligible):
        risks = [{'id': v, 'q': .005} for v in chosen]
        links = [dict(id=str(i), u=u, v=v, p=.995,
                      risks=[a for a in (u, v) if a in chosen and i in incident[a][:2]])
                 for i, (u, v) in enumerate(edges)]
        yield Instance(dict(nodes=vertices, edges=links, risks=risks, s=s, t=t))


def reference(directory):
    """Use exact decimal rates. Round only the final pair to binary64."""
    rates = (10, 20, 35, 50, 70, 100, 150, 200, 300, 500)
    sweep = [(100, 100), *product(rates, repeat=2)]
    for name in HASHES:
        for model in networks(directory, name):
            for i, (x, y) in enumerate(sweep):
                p, q = 1 - Fraction(x, 20000), Fraction(y, 20000)
                values = {k: p if k.startswith('p:') else q for k in model.parameters()}
                ans = solve_tree(model, rational=True, parameters=values)
                r, u = ans['reliability'], ans['unreliability']
                if not (isinstance(r, Fraction) and isinstance(u, Fraction)
                        and r >= 0 and u >= 0 and r + u == 1):
                    raise ArithmeticError((name, len(model.risks), i))
                yield name, len(model.risks), i, float(p), float(q), float(r), float(u)


def compare(trials, rows):
    reference_pairs = {(n, k, i): (r, u) for n, k, i, p, q, r, u in rows}
    groups = {}
    seen = set()
    expected = set()
    for name, count, i in reference_pairs:
        if i == 0:
            methods = ['branching', 'fixed', 'sift', 'paired', 'reduced', 'full']
            if count == 6:
                methods += ['separate', 'mx']
            expected.update((name, count, method, j) for method in methods for j in range(3))
    for line in trials.read_text().splitlines():
        trial = json.loads(line)
        key = trial['case'], trial['causes'], trial['method']
        tag = key + (trial['rep'],)
        if tag in seen or tag not in expected:
            raise ValueError(f'Unexpected trial {tag}')
        seen.add(tag)
        group = groups.setdefault(key, dict(attempts=0, first=0, complete=0,
                                            pairs=0, max_R=None, max_U=None))
        group['attempts'] += 1
        nominal = trial.get('nominal')
        pairs = trial.get('probabilities')
        if trial['status'] == 'ok':
            if not pairs or len(pairs) != 101 or pairs[0] != nominal:
                raise ValueError(f'Invalid batch {tag}')
            group['complete'] += 1
        elif pairs is not None or trial['status'] not in ('timeout', 'limit'):
            raise ValueError(f'Unexpected batch {tag}')
        else:
            pairs = [] if nominal is None else [nominal]
        group['first'] += int(nominal is not None)
        for i, (x, y) in enumerate(pairs):
            r, u = reference_pairs[key[:2] + (i,)]
            if not (0 <= x <= 1 and 0 <= y <= 1 and max(abs(r-x), abs(u-y)) <= 1e-12):
                raise ArithmeticError((tag, i, x, y, r, u))
            group['pairs'] += 1
            group['max_R'] = max(group['max_R'] or 0, abs(r-x))
            group['max_U'] = max(group['max_U'] or 0, abs(u-y))
    if seen != expected:
        raise ValueError(f'Missing trials: {sorted(expected - seen)}')
    return [(*key, *record.values()) for key, record in sorted(groups.items())]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', required=True, type=Path)
    parser.add_argument('--trials', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(reference(args.graphs))
    with (args.out / 'reference.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case', 'causes', 'query', 'p', 'q', 'R', 'U'])
        writer.writerows(rows)
    if args.trials:
        checks = compare(args.trials, rows)
        with (args.out / 'agreement.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['case', 'causes', 'method', 'attempts', 'first', 'complete',
                             'pairs', 'max_abs_R', 'max_abs_U'])
            writer.writerows(checks)
        print('Pairs checked', sum(r[6] for r in checks))
        print('Maximum absolute differences in R and U',
              *(max(r[j] for r in checks if r[6]) for j in (7, 8)))


if __name__ == '__main__':
    main()
