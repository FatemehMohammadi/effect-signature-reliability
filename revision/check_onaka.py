#!/usr/bin/env python3
"""Check Onaka et al. (2022), §II-B, and the hard-disable case in our Figure 2."""
import json
from fractions import Fraction
from itertools import product
from math import isclose, prod

from benchmark_diagrams import ROOT, load_case
from baselines import brute_force, connected
from model import Instance
from onaka import compile_onaka
from two_bdd import compile_two_bdd


def check(pair, r):
    expected = (r, 1 - r)
    if not all(isclose(v, float(w), rel_tol=0, abs_tol=1e-14)
               for v, w in zip(pair, expected, strict=True)):
        raise ArithmeticError(f'{pair} differs from {expected}')


def mass(probabilities, bits):
    return prod(p if bit else 1 - p for p, bit in zip(probabilities, bits, strict=True))


def triangle():
    # Figure 2(a) of Onaka et al., pp. 5548–5549. All three nodes are terminals.
    model = Instance(dict(nodes=['1', '2', '3'],
        risks=[dict(id='c1', q=.1), dict(id='c2', q=.2)],
        edges=[dict(id='e1', u='2', v='3', p=.9, risks=['c1']),
               dict(id='e2', u='1', v='3', p=.9, risks=['c1', 'c2']),
               dict(id='e3', u='1', v='2', p=.7, risks=['c2'])]))
    tables = {'e1': [.9, .6], 'e2': [.9, .8, .7, .6], 'e3': [.7, .6]}
    solver = compile_onaka(model, terminals=model.nodes)
    params = model.parameters()
    causes = (Fraction(1, 10), Fraction(2, 10))
    reported = ['0.936', '0.788', '0.834', '0.648']
    conditional = []
    total = Fraction(0)
    for i, value in enumerate(reported):
        a, b = i % 2, i // 2
        p = [Fraction(str(tables['e1'][a])), Fraction(str(tables['e2'][i])),
             Fraction(str(tables['e3'][b]))]
        # A spanning subgraph of the triangle is connected iff at least two links work.
        r = sum(mass(p, x) * (sum(x) >= 2) for x in product((0, 1), repeat=3))
        pair = solver.evaluate({**params, 'q:c1': a, 'q:c2': b}, tables)
        check(pair, r)
        if r != Fraction(value) or format(pair[0], '.3f') != value:
            raise ArithmeticError(f'Unexpected conditional reliability for {(a, b)}')
        conditional.append(pair[0])
        total += mass(causes, (a, b)) * r
    r, u = solver.evaluate(params, tables)
    check((r, u), total)
    if total != Fraction('0.90004') or format(r, '.5f') != '0.90004':
        raise ArithmeticError('Unexpected all-terminal reliability')
    return dict(event_order=['neither', 'c1 only', 'c2 only', 'both'],
                conditional_R=conditional, exact_R=str(total), exact_U=str(1 - total), R=r, U=u)


def running_network():
    model = load_case('fig2', ROOT, None)
    full, reduced = compile_onaka(model), compile_two_bdd(model)
    params = model.parameters()
    states = 0
    for bits in product((0, 1), repeat=len(params)):
        x = dict(zip(params, bits))
        live = [x['p:' + e.id] and not any(x['q:' + c] for c in e.risks)
                for e in model.edges]
        answer = int(connected(model, live))
        if not full.evaluate(x) == reduced.evaluate(x) == (answer, 1 - answer):
            raise ArithmeticError(f'Connectivity mismatch at {x}')
        states += 1
    ref = brute_force(model, rational=True)
    r, u = ref['reliability'], ref['unreliability']
    if (r, u) != (Fraction(451, 500), Fraction(49, 500)):
        raise ArithmeticError('Unexpected Figure 2 probabilities')
    a, b = full.evaluate(params), reduced.evaluate(params)
    check(a, r)
    check(b, r)
    return dict(states_checked=states, exact_R=str(r), exact_U=str(u), full_RU=a, reduced_RU=b)


if __name__ == '__main__':
    print(json.dumps(dict(onaka_2022=triangle(), running_network=running_network()),
                     indent=2, allow_nan=False))
