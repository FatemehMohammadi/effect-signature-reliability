"""Check the recorded Section 4 probabilities without importing the solvers.

Use Python 3.12 and the Abilene GraphML file specified in revision/README.md.
Weights use the decimal rates in the experiment definitions. Only the final
probabilities are rounded to binary64 for comparison with the trial records.
"""
import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path
from xml.etree import ElementTree

DEN = 20_000
ABI_SHA = 'cfe93d6f1f07d6f0cc8c3d602172bdd25c0db800faf8ca407735fba54060fff9'
TRIALS = {
    'Span12/trials.jsonl': 24,
    'Cause_Diagrams/core_6.jsonl': 210,
    'Bayesian_Network/bn_raw.jsonl': 24,
    'Mo_Xing/trials.jsonl': 81,
    'Two_BDD/trials.jsonl': 84,
    'Vertex_Causes/trials.jsonl': 18,
    'Onaka/trials.jsonl': 27,
}


@cache
def update(state, orientation, row, open_link):
    """Update a column boundary partition. The source has label zero.

    A vertical link joins existing vertices. A horizontal link advances
    one row to the next column, so a failed horizontal link introduces
    a new singleton. An empty tuple means the source is lost for good.
    """
    if not state:
        return ()
    if (orientation == 'v' and not open_link) or (orientation == 'h' and open_link):
        return state
    labels = list(state)
    if orientation == 'h':
        labels[row] = len(labels) + 1
    else:
        lo, hi = sorted((labels[row], labels[row + 1]))
        labels = [lo if t == hi else t for t in labels]
    if 0 not in labels:
        return ()
    ids = {0: 0}
    return tuple(ids.setdefault(t, len(ids)) for t in labels)


def grid(case):
    """Reconstruct the risk footprints and schedule from their definitions."""
    if case.startswith('matched'):
        h, c = 3, 24
    elif case.startswith('span'):
        span, size = case.split('_')
        h, c = map(int, size.split('x'))
    else:
        h, c = map(int, case.split('x'))
    order = [('v', 0, i) for i in range(h - 1)]
    for j in range(c - 1):
        order += [('h', j, i) for i in range(h)]
        order += [('v', j + 1, i) for i in range(h - 1)]
    position = {e: k for k, e in enumerate(order)}
    risks = []
    if case.startswith('span'):
        width = int(span[4:])
        for j in range(c - 1):
            risks.append([position['h', k, j % h] for k in range(j, min(j + width, c - 1))])
    elif case.startswith('matched'):
        for j in range(12):
            i = 0 if case == 'matched_overlap' else j % 3
            risks.append([position['h', 2 + j // 3 + k, i] for k in (0, 3, 7, 11)])
    else:
        for j in range(100):
            col, row = divmod(j * (h * c - 2) // 100 + 1, h)
            edges = [('v', col, row - 1), ('v', col, row),
                     ('h', col - 1, row), ('h', col, row)]
            risks.append([position[e] for e in edges if e in position])
    events = defaultdict(list)
    for indices in risks:
        events[min(indices)].append(sum(1 << i for i in indices))
    denominator = DEN ** (len(order) + len(risks))

    def solve(edge_rate, cause_rate):
        # Keys are (boundary partition, bit mask of future disabled links).
        # Each independent primitive adds one common factor DEN to the
        # denominator. We propagate integer numerators throughout.
        table = {(tuple(range(h)), 0): 1}
        for k, (orientation, _, row) in enumerate(order):
            for mask in events[k]:
                out = defaultdict(int)
                for (p, d), weight in table.items():
                    out[p, d] += weight * (DEN - cause_rate)
                    out[p, d | mask if p else 0] += weight * cause_rate
                table = out
            out = defaultdict(int)
            for (p, d), weight in table.items():
                off = d & (1 << k)
                d ^= off
                failed = update(p, orientation, row, False)
                out[failed, d if failed else 0] += weight * (DEN if off else edge_rate)
                if not off:
                    passed = update(p, orientation, row, True)
                    out[passed, d if passed else 0] += weight * (DEN - edge_rate)
            table = out
        assert all(not d for p, d in table)
        yes = sum(x for (p, d), x in table.items() if p and p[-1] == 0)
        no = sum(x for (p, d), x in table.items() if not p or p[-1] != 0)
        assert yes + no == denominator
        return yes / denominator, no / denominator

    return solve


def abilene(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ABI_SHA:
        raise ValueError('The Abilene GraphML checksum differs.')
    doc = ElementTree.parse(path)
    edges = sorted({tuple(sorted([e.attrib['source'], e.attrib['target']]))
                    for e in doc.iterfind('.//{*}edge')})
    cells = sorted({v for e in edges for v in e})
    distance = {}
    for s in cells:
        seen = {s}
        depth = 0
        while len(seen) < len(cells):
            new = {v for e in edges if seen.intersection(e) for v in e} - seen
            assert new
            depth += 1
            for v in new:
                if s < v:
                    distance[s, v] = depth
            seen.update(new)
    a, b = min(pair for pair, d in distance.items() if d == max(distance.values()))
    masks = []
    for v in cells:
        incident = [i for i, e in enumerate(edges) if v in e]
        if len(incident) >= 2:
            masks.append(sum(1 << i for i in incident[:2]))
    assert len(edges) == 14 and len(masks) == 11

    def connected(bits):
        seen = {a}
        while b not in seen:
            new = {v for j, e in enumerate(edges) if (bits >> j) & 1
                   and seen.intersection(e) for v in e} - seen
            if not new:
                return False
            seen.update(new)
        return True

    # Enumerate risk subsets and all surviving subgraphs of the unforced edges.
    table = [connected(k) for k in range(1 << len(edges))]
    profile = Counter()
    for causes in range(1 << len(masks)):
        remaining = (1 << len(edges)) - 1
        for i, mask in enumerate(masks):
            if (causes >> i) & 1:
                remaining &= ~mask
        x = remaining
        while True:
            profile[causes.bit_count(), remaining.bit_count(), x.bit_count(), table[x]] += 1
            if not x:
                break
            x = (x - 1) & remaining

    def solve(edge_rate, cause_rate):
        p, q = Fraction(edge_rate, DEN), Fraction(cause_rate, DEN)
        mass = [Fraction(0), Fraction(0)]
        for (m, n, j, alive), count in profile.items():
            mass[alive] += count * q**m * (1-q)**(11-m) * (1-p)**j * p**(n-j)
        assert sum(mass) == 1
        return float(mass[1]), float(mass[0])

    return solve


def figure2(edge_rate, cause_rate):
    # All residual links survive. Outage means at least two active causes.
    p, q, r = [min(1, Fraction(i * cause_rate, 1000)) for i in (1, 2, 3)]
    u = p*q + q*r + r*p - 2*p*q*r
    return float(1-u), float(u)


def read_trials(repo):
    folder = repo / 'results/revision/Benchmarks'
    # Numerators over DEN, with the nominal query prepended.
    rates = (10, 20, 35, 50, 70, 100, 150, 200, 300, 500)
    sweep = [(100, 100)] + list(itertools.product(rates, repeat=2))
    original = [(100, 100)] + [(x, y) for x in (2, 6, 20, 60, 200)
                               for y in (10, 30, 100, 300, 1000) for _ in range(4)]
    cases = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for filename, count in TRIALS.items():
        rows = [json.loads(s) for s in (folder / filename).read_text().splitlines()]
        assert len(rows) == count, filename
        for row in rows:
            case = row.get('case', 'span12_3x24')
            levels = original if row.get('sweep') == 'original' else sweep
            pairs = row.get('probabilities', row.get('answers'))
            if pairs is None:
                if 'nominal' not in row:
                    counts['no answer'] += 1
                    continue
                levels, pairs = levels[:1], [row['nominal']]
                counts['first only'] += 1
            else:
                counts['complete'] += 1
            for params, pair in zip(levels, pairs, strict=True):
                cases[case][params].append(pair)
    print(dict(counts))
    assert counts == {'complete': 382, 'first only': 34, 'no answer': 52}
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--abilene', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O so validation checks remain enabled.')
    total, max_r, max_u = 0, 0, 0
    cases = read_trials(args.repo)
    print('case,recorded_pairs,max_R_difference,max_U_difference')
    for case, inputs in sorted(cases.items()):
        if case == 'fig2':
            solve = figure2
        elif case == 'abilene':
            solve = abilene(args.abilene)
        else:
            solve = grid(case)
        er = eu = n = 0
        for params, pairs in inputs.items():
            r, u = solve(*params)
            for x, y in pairs:
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ArithmeticError((case, params, x, y))
                er = max(er, abs(x-r))
                eu = max(eu, abs(y-u))
                n += 1
        print(case, n, er, eu, sep=',', flush=True)
        total += n
        max_r = max(max_r, er)
        max_u = max(max_u, eu)
    print('all', total, max_r, max_u, sep=',')
    assert len(cases) == 17 and total == 38616
    if max(max_r, max_u) > 1e-12:
        raise ArithmeticError('A discrepancy exceeds 1e-12.')


if __name__ == '__main__':
    main()
