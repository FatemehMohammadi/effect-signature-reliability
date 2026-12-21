#!/usr/bin/env python3
"""Check the single-root solver on Figure 2 of this paper and Xing (2008), §IV."""
import json
from fractions import Fraction
from itertools import product
from math import isclose

from benchmark_diagrams import ROOT, load_case
from baselines import brute_force, connected
from mo_xing import compile_mo_xing
import check_xing


def running_network():
    model = load_case('fig2', ROOT, None)
    solver = compile_mo_xing(model)
    params = model.parameters()
    # Check the Boolean function even on states with zero nominal weight.
    states = 0
    for bits in product((0, 1), repeat=len(params)):
        values = dict(zip(params, bits))
        disabled = {a for a in model.risks if values['q:' + a]}
        live = [values['p:' + e.id] and disabled.isdisjoint(e.risks)
                for e in model.edges]
        answer = int(connected(model, live))
        if solver.evaluate(values) != (answer, 1 - answer):
            raise ArithmeticError(f'Connectivity mismatch at {values}')
        states += 1

    # Nominal residual survivals are one. Only the eight cause states carry mass.
    reference = brute_force(model, rational=True)
    exact = reference['reliability'], reference['unreliability']
    if exact != (Fraction(451, 500), Fraction(49, 500)):
        raise ArithmeticError('Unexpected Figure 2 probabilities')
    pair = solver.evaluate(params)
    if not all(isclose(v, float(w), rel_tol=0, abs_tol=1e-14)
               for v, w in zip(pair, exact, strict=True)):
        raise ArithmeticError('MX disagrees with enumeration on Figure 2')
    return dict(states_checked=states, positive_weights=reference['assignments'],
                exact_R=str(exact[0]), exact_U=str(exact[1]), mx_R=pair[0], mx_U=pair[1])


if __name__ == '__main__':
    network = check_xing.evaluate(compile_mo_xing)
    check_xing.check('MX', network, check_xing.enumerate_outages())
    print(json.dumps(dict(running_network=running_network(), xing_2008=network),
                     indent=2, allow_nan=False))
