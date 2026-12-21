#!/usr/bin/env python3
"""Reproduce the four conditional outages and total outage in Xing (2008).

L. Xing, IEEE Trans. Syst. Man Cybern. A 38, 105–115, Sections III and IV.
https://doi.org/10.1109/TSMCA.2007.909493
https://www.researchgate.net/publication/3412731_An_Efficient_Binary-Decision-Diagram-Based_Approach_for_Network_Reliability_and_Sensitivity_Analysis
The twelve undirected edges follow the numbering in ECE 620, lecture 6,
slides 25–26 (PDF p. 13). Intermediate vertices have local labels a to g.
https://bpb-us-w2.wpmucdn.com/sites.umassd.edu/dist/b/1433/files/2023/09/Lecture6-s.pdf#page=13

The solvers receive the conditional link probabilities from Section IV.B.
The imperfect-coverage correction in Eq. (1) is applied separately. The
exponential failure probability is evaluated before rounding. Only the
comparisons to published results use their printed precision.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE)]
from model import Instance


EDGES = ('sa', 'sb', 'ac', 'ct', 'ad', 'be', 'de', 'ef', 'eg', 'fc', 'cg', 'gt')
HURRICANE = {3, 5, 7, 8}
EARTHQUAKE = {8, 9, 11, 12}
# Order in Table I. Link 8 is lost only once when both causes occur.
EVENTS = ((0, 0), (1, 0), (0, 1), (1, 1))
WEIGHTS = (0.995006, 0.002994, 0.001994, 0.000006)
FAILURE = -math.expm1(-1e-7 * 1000)
UNCOVERED = 0.03 * FAILURE
COVERED = 0.97 * FAILURE
RESIDUAL = COVERED / (1 - UNCOVERED)


def example():
    groups = {'hurricane': HURRICANE, 'earthquake': EARTHQUAKE}
    return Instance(dict(
        name='Xing2008', nodes=list('sabcdefgt'), s='s', t='t',
        risks=[dict(id='hurricane', q=0.003), dict(id='earthquake', q=0.002)],
        edges=[dict(id=f'e{i}', u=u, v=v, p=1 - RESIDUAL,
                    risks=[name for name, group in groups.items() if i in group])
               for i, (u, v) in enumerate(EDGES, 1)]))


def enumerate_outages():
    """Count disconnected states by the number of failed links in each event."""
    conditional, joint = [], []
    n = len(EDGES)
    for disabled in (set(), HURRICANE, EARTHQUAKE, HURRICANE | EARTHQUAKE):
        counts = [0] * (n + 1)
        for mask in range(1 << n):
            neighbors = {v: [] for v in 'sabcdefgt'}
            for i, (u, v) in enumerate(EDGES, 1):
                if i not in disabled and not mask & (1 << (i - 1)):
                    neighbors[u].append(v)
                    neighbors[v].append(u)
            reached = {'s'}
            stack = ['s']
            while stack:
                for v in neighbors[stack.pop()]:
                    if v not in reached:
                        reached.add(v)
                        stack.append(v)
            if 't' not in reached:
                counts[mask.bit_count()] += 1
        if sum(counts) == 1 << n:
            conditional.append(1.0)
        else:
            conditional.append(math.fsum(
                c * RESIDUAL**k * (1 - RESIDUAL)**(n-k) for k, c in enumerate(counts)))
        joint.append(math.fsum(
            c * COVERED**k * (1 - FAILURE)**(n-k) for k, c in enumerate(counts)))
    # Count the cases of at least one uncovered failure directly.
    uncovered = math.fsum(math.comb(n, k) * UNCOVERED**k * (1 - UNCOVERED)**(n-k)
                          for k in range(1, n + 1))
    mixture = math.fsum(w * q for w, q in zip(WEIGHTS, conditional))
    total = uncovered + math.fsum(w * q for w, q in zip(WEIGHTS, joint))
    return dict(conditional_outages=conditional, Q=mixture, total_outage=total)


def evaluate(compile_method):
    network = example()
    solver = compile_method(network)

    def outage(values):
        r, u = solver.evaluate(values)
        if not (0 <= r <= 1 and 0 <= u <= 1 and abs(r + u - 1) <= 1e-13):
            raise ArithmeticError(f'Invalid probability pair {(r, u)}')
        return u

    conditional = [outage({**network.parameters(), 'q:hurricane': h, 'q:earthquake': e})
                   for h, e in EVENTS]
    q = outage(network.parameters())
    log_pu = len(EDGES) * math.log1p(-UNCOVERED)
    total = -math.expm1(log_pu) + math.exp(log_pu) * q
    return dict(conditional_outages=conditional, Q=q, total_outage=total)


def check(name, values, reference):
    for key in ('conditional_outages', 'Q', 'total_outage'):
        actual, expected = values[key], reference[key]
        pairs = zip(actual, expected, strict=True) if isinstance(actual, list) else [(actual, expected)]
        for a, b in pairs:
            if not math.isclose(a, b, rel_tol=1e-11, abs_tol=2e-15):
                raise ArithmeticError(f'{name} {key} disagrees with enumeration: {a} versus {b}')
    u1, u2, u3, u4 = values['conditional_outages']
    if (f'{u1:.3e}', f'{u2:.2e}', f'{u3:.2e}', u4) != ('2.823e-08', '2.91e-04', '1.94e-04', 1.0):
        raise ArithmeticError(f'{name} disagrees with Section IV.D')
    if format(values['total_outage'], '.3e') != '4.328e-05':
        raise ArithmeticError(f'{name} disagrees with Section IV.E')


def main():
    from cause_diagrams import compile_separate, compile_shared
    brute = enumerate_outages()
    results = dict(enumeration=brute, separate=evaluate(compile_separate),
                   shared=evaluate(compile_shared))
    for name, values in results.items():
        check(name, values, brute)
    print(json.dumps(dict(event_order=['neither', 'hurricane', 'earthquake', 'both'],
                          results=results, published_precision_match=True),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
