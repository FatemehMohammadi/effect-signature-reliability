"""Check cut counts, join weights, hazard placement and rational inputs."""
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from branch_effects import compile_branch_effects, solve_branch_effects
from hazard_hosting import attach_hazard, minimize_hazard_width
from model import Instance


def unions(rows):
    values = {0}
    for row in rows:
        values |= {value | row for value in values}
    return values


def main():
    cut_checks = 0
    for code in range(1 << 9):
        neighborhoods = [0] * 6
        for a in range(3):
            for e in range(3):
                if code & (1 << (3 * a + e)):
                    neighborhoods[a] |= 1 << (3 + e)
                    neighborhoods[3 + e] |= 1 << a
        for cut in range(1 << 6):
            edge_inside = cut & 56
            edge_outside = 56 ^ edge_inside
            cause_inside = cut & 7
            outgoing = unions([neighborhoods[a] & edge_outside
                               for a in range(3) if cause_inside & (1 << a)])
            incoming = unions([neighborhoods[a] & edge_inside
                               for a in range(3) if not cause_inside & (1 << a)])
            actual = unions([neighborhoods[v] & (63 ^ cut)
                             for v in range(6) if cut & (1 << v)])
            if len(actual) != len(incoming) * len(outgoing):
                raise AssertionError((code, cut))
            cut_checks += 1

    crossed = Instance(dict(nodes=['s', 't'], s='s', t='t',
        risks=[dict(id='a', q=.25), dict(id='b', q=.25)], edges=[
            dict(id='e', u='s', v='t', p=.75, risks=['b']),
            dict(id='f', u='s', v='t', p=.75, risks=['a'])]))
    crossed_tree = {'nodes': [
        {'kind': 'edge', 'edge': 0}, {'kind': 'factor', 'factor': 'a'},
        {'kind': 'join', 'children': [0, 1]},
        {'kind': 'edge', 'edge': 1}, {'kind': 'factor', 'factor': 'b'},
        {'kind': 'join', 'children': [3, 4]},
        {'kind': 'join', 'children': [2, 5]}], 'root': 6}
    evaluated = solve_branch_effects(crossed, decomposition=crossed_tree,
                                      rational=True, audit_tables=True)
    assert evaluated['reliability'] == Fraction(207, 256)

    path = Instance(dict(nodes=['s', 'v', 't'], s='s', t='t',
        risks=[dict(id='b', q=.25)], edges=[
            dict(id='e1', u='s', v='v', p=.75, risks=[]),
            dict(id='e2', u='v', v='t', p=.75, risks=['b'])]))
    background = {'nodes': [
        {'kind': 'edge', 'edge': 0}, {'kind': 'edge', 'edge': 1},
        {'kind': 'join', 'children': [0, 1]}, {'kind': 'factor', 'factor': 'b'},
        {'kind': 'join', 'children': [2, 3]}], 'root': 4}
    hazard = {'id': 'H', 'outcomes': [
        {'edges': [], 'probability': Fraction(1, 2)},
        {'edges': [0], 'probability': Fraction(1, 2)}]}
    choice = minimize_hazard_width(path, hazard, background_decomposition=background)
    duplicate_cut = compile_branch_effects(path, [hazard], attach_hazard(background, 'H', 2))
    assert choice.candidate_widths[2] == duplicate_cut.stats['max_signature_product'] == 4
    assert choice.cut_counts[2]['width_hazard_inside'] == 2
    assert choice.width == 2

    third = Instance(dict(nodes=['s', 't'], s='s', t='t', risks=[], edges=[
        dict(id='e', u='s', v='t', p=Fraction(1, 3), risks=[])]))
    default_third = solve_branch_effects(third, rational=True)['reliability']
    exact_third = solve_branch_effects(third, rational=True,
                                       parameters={'p:e': Fraction(1, 3)})['reliability']
    assert default_third != Fraction(1, 3) and exact_third == Fraction(1, 3)
    record = {'boolean_width_bipartite_relations': 512,
              'boolean_width_all_cuts_checked': cut_checks,
              'crossed_join_example_R': str(evaluated['reliability']),
              'crossed_join_normalized_input_tables_checked': evaluated['conditional_tables_checked'],
              'duplicate_host_example_candidate_widths': choice.candidate_widths,
              'duplicate_host_example_old_width': 4,
              'duplicate_host_example_new_join_width': 2,
              'rational_default_third': str(default_third),
              'rational_explicit_third': str(exact_third)}
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
