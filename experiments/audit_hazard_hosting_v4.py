#!/usr/bin/env python3
"""Small structural diagnostic, separate from the repeated v3 timing study.

Keep the background min-fill/LCA tree fixed; compare the exact minimum-width
attachment of one historical hazard with attaching that hazard above the root.
One run per frozen pilot/full catalogue is a correctness/structure check, not
a statistically repeated runtime benchmark. Optimizer cost is reported in full.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from branch_effects import (BranchBudgetExceeded, build_event_decomposition,
                            compile_branch_effects)
from hazard_hosting import attach_hazard, minimize_hazard_width
from scenario_queries import as_hazard, evaluate_conditioned
from tree_engine import solve_tree
from benchmark_branching_v3 import CAPS, load_case


def main():
    rows = []
    for case in ('access_pilot', 'access_full'):
        model, physical, outcomes, metadata = load_case(case)
        hazard = as_hazard(outcomes)
        background = build_event_decomposition(model, physical_decomposition=physical,
                                                 layout='minfill_lca')
        row = {'case': case, 'background_layout': 'minfill_lca', 'metadata': metadata,
               'background_nodes': len(background['nodes']), 'outcomes': len(outcomes)}
        try:
            choice = minimize_hazard_width(model, hazard,
                background_decomposition=background, signature_limit=20_000,
                total_signature_limit=160_000, operation_limit=5_000_000)
            row.update({'status': 'ok', 'host': choice.host,
                        'optimal_M': choice.width,
                        'root_attachment_M': choice.candidate_widths[-1],
                        'worst_attachment_M': max(choice.candidate_widths),
                        'number_of_minimum_width_hosts': choice.candidate_widths.count(choice.width),
                        'candidate_widths': choice.candidate_widths,
                        'host_stats': choice.stats})
            computations = {}
            for label, tree in (
                ('minimum_width', choice.decomposition),
                ('hazard_above_root', attach_hazard(background, hazard['id'], len(background['nodes']) - 1))):
                start = perf_counter()
                compiled = compile_branch_effects(model, [hazard], tree, **CAPS)
                values = compiled.evaluate()
                computations[label] = {'R': values[0], 'U': values[1],
                                       'first_seconds_diagnostic': perf_counter() - start,
                                       'stats': compiled.stats}
                expected = choice.width if label == 'minimum_width' else choice.candidate_widths[-1]
                if compiled.stats['max_signature_product'] != expected:
                    raise AssertionError('Constructed-tree width disagrees with host score')
            compiled_background = solve_tree(model, compile=True, state_limit=100_000)
            reference = evaluate_conditioned(compiled_background['circuit'],
                compiled_background['roots'], model, outcomes)
            error = max(abs(computation[key] - reference[
                'reliability' if key == 'R' else 'unreliability'])
                for computation in computations.values() for key in ('R', 'U'))
            if error > 1e-11:
                raise AssertionError('Independent conditioning discrepancy')
            row.update({'computations': computations, 'conditioning_reference': reference,
                        'maximum_conditioning_discrepancy': error})
        except BranchBudgetExceeded as error:
            row.update({'status': 'cap', 'phase': error.phase, 'quantity': error.quantity,
                        'observed': error.observed, 'limit': error.limit,
                        'partial_stats': error.stats})
        rows.append(row)
        print(json.dumps({key: row.get(key) for key in
              ('case', 'status', 'host', 'optimal_M', 'root_attachment_M',
               'worst_attachment_M', 'maximum_conditioning_discrepancy')}), flush=True)
    result = {'protocol': __doc__, 'python': platform.python_version(),
              'source_hashes': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in ('src/hazard_hosting.py', 'src/branch_effects.py',
                             'experiments/audit_hazard_hosting_v4.py',
                             'tests/test_hazard_hosting.py')}, 'rows': rows}
    path = ROOT / 'results' / 'hazard_hosting_v4.json'
    path.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
