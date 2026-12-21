"""Minimize the exact effect width of one hazard on a fixed background tree.

This module changes only the attachment of one added categorical factor. It
does not optimize the physical tree, other factor hosts, circuit size, or run
time. Signature families are constructed explicitly and may be exponential.
After those families have been constructed, all attachment scores take linear
time in the number of background event nodes.

The public function returns a decomposition accepted by ``branch_effects``::

    choice = minimize_hazard_width(model, hazard,
                                  background_decomposition=background_tree)
    compiled = compile_branch_effects(model, hazards=[hazard],
                                      decomposition=choice.decomposition)

If ``background_hazards`` is nonempty, pass those factors followed by the added
hazard when compiling. All outcome lists must include valid normalized laws;
the optimizer itself uses structural footprints, including zero-weight ones.

Resource limits cover base and augmented signature construction. Exceeding a
limit raises ``BranchBudgetExceeded`` and returns no allegedly optimal host.
They do not bound input parsing or the background builder/boundary scan. A
total-signature cap counts every constructed domain, including repeated base
and augmented domains, rather than just simultaneously live signatures.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from branch_effects import (_Budget, _factors, _prepare_events, _union_domain,
                            build_event_decomposition)


@dataclass(frozen=True)
class HazardHostChoice:
    """Exact fixed-tree result; ties use the smallest background node index."""

    host: int
    width: int
    candidate_widths: tuple[int, ...]
    cut_counts: tuple[dict, ...]
    decomposition: dict
    stats: dict


def attach_hazard(background_decomposition, hazard_id, host):
    """Insert a hazard leaf above ``host`` in a validated postorder tree.

    The original node remains the other child of a new join. The return value
    contains a fresh node list; the background object is not modified. Full
    primitive coverage and identifier checks are performed by the compiler
    and by ``minimize_hazard_width`` before this helper is called.
    """
    old = (background_decomposition['nodes'] if isinstance(background_decomposition, dict)
           else background_decomposition)
    if not isinstance(host, int) or not 0 <= host < len(old):
        raise ValueError('Host must be a background node index')
    nodes = [{'kind': 'factor', 'factor': str(hazard_id)}]
    roots = {}
    for index, item in enumerate(old):
        node = dict(item)
        if node['kind'] == 'join':
            node['children'] = [roots[child] for child in node['children']]
        nodes.append(node)
        roots[index] = len(nodes) - 1
        if index == host:
            nodes.append({'kind': 'join', 'children': [roots[index], 0]})
            roots[index] = len(nodes) - 1
    return {'nodes': nodes, 'root': roots[len(old) - 1],
            'layout': 'fixed_tree_minimum_single_hazard_width',
            'hazard_host_background_node': host,
            'background_layout': (background_decomposition.get('layout', 'supplied')
                                  if isinstance(background_decomposition, dict)
                                  else 'supplied')}


def minimize_hazard_width(instance, hazard, *, background_hazards=None,
                          background_decomposition=None,
                          physical_decomposition=None,
                          background_layout='minfill_lca',
                          signature_limit=20_000,
                          total_signature_limit=160_000,
                          operation_limit=5_000_000):
    """Choose the exact minimum-M single-leaf attachment on a fixed tree.

    ``M`` is max_x |I_x| |O_x|, with the signature families of the branching
    theorem. There is one candidate for every background node, including the
    root and neutral nodes. ``candidate_widths[h]`` gives its exact width.
    The physical boundary maximum is unchanged for every candidate.

    Base signature domains are built once. If K distinct hazard footprints
    are supplied, augmented domains need at most
    K * sum_x (|I_x^0| + |O_x^0|) union requests before deduplication.
    Each full-edge-mask request/comparison has its ordinary nonconstant bit
    cost. Only the subsequent prefix/subtree/off-path scoring is O(N).
    No probability inference or speculative partial-host result is returned
    when a signature/operation cap is reached.
    """
    started = perf_counter()
    background_hazards = list(background_hazards or ())
    factors, _, _ = _factors(instance, background_hazards)
    # Also validates the added factor and duplicate IDs against the background.
    combined, _, _ = _factors(instance, [*background_hazards, hazard])
    added = combined[-1]
    if background_decomposition is None:
        background_decomposition = build_event_decomposition(
            instance, background_hazards, physical_decomposition,
            layout=background_layout)
    elif physical_decomposition is not None:
        raise ValueError('Supply a background event tree or a physical TD, not both')
    budget = _Budget(1, signature_limit, operation_limit, 1, 1,
                     total_signature_limit)
    prepared = _prepare_events(instance, factors, background_decomposition, budget)
    nodes, masks, boundaries, incoming, outgoing = prepared
    base_seconds = perf_counter() - started
    base_width = budget.stats['max_signature_product']
    base_unions = budget.stats['signature_union_operations']
    footprints = set()
    for outcome in added.outcomes:
        footprints.add(outcome.mask)
        budget.check('hazard_hosting', 'hazard_signatures', len(footprints),
                     signature_limit)
    footprints = budget.signatures(footprints, 'outgoing')
    count, all_edges = len(nodes), (1 << len(instance.edges)) - 1
    outside, inside, cut_counts = [], [], []
    for index, mask in enumerate(masks):
        external_incoming = budget.signatures(
            _union_domain(incoming[index], footprints, mask, budget), 'incoming')
        internal_outgoing = budget.signatures(
            _union_domain(outgoing[index], footprints, all_edges ^ mask, budget),
            'outgoing')
        outside.append(len(external_incoming) * len(outgoing[index]))
        inside.append(len(incoming[index]) * len(internal_outgoing))
        cut_counts.append({'incoming_background': len(incoming[index]),
                           'outgoing_background': len(outgoing[index]),
                           'incoming_hazard_outside': len(external_incoming),
                           'outgoing_hazard_inside': len(internal_outgoing),
                           'width_hazard_outside': outside[-1],
                           'width_hazard_inside': inside[-1]})
    signature_seconds = perf_counter() - started - base_seconds

    score_started = perf_counter()
    subtree_outside = list(outside)
    for index, node in enumerate(nodes):
        if node['kind'] == 'join':
            left, right = node['children']
            subtree_outside[index] = max(outside[index], subtree_outside[left],
                                         subtree_outside[right])
    ancestor_inside, off_path_outside = [1] * count, [1] * count
    scores = [0] * count
    for index in reversed(range(count)):
        scores[index] = max(len(footprints), inside[index],
                            ancestor_inside[index], subtree_outside[index],
                            off_path_outside[index])
        node = nodes[index]
        if node['kind'] == 'join':
            left, right = node['children']
            ancestor_inside[left] = ancestor_inside[right] = max(
                ancestor_inside[index], inside[index])
            off_path_outside[left] = max(off_path_outside[index],
                                         subtree_outside[right])
            off_path_outside[right] = max(off_path_outside[index],
                                          subtree_outside[left])
    host = min(range(count), key=lambda index: (scores[index], index))
    score_seconds = perf_counter() - score_started
    result_tree = attach_hazard(background_decomposition, added.id, host)
    stats = dict(budget.stats)
    stats.update({'background_max_signature_product': base_width,
                  'max_signature_product': scores[host],
                  'hazard_distinct_footprints': len(footprints),
                  'hazard_structural_outcomes': len(added.outcomes),
                  'candidate_hosts': count,
                  'augmented_signature_union_operations': (
                      budget.stats['signature_union_operations'] - base_unions),
                  'base_preparation_seconds': base_seconds,
                  'augmented_signature_seconds': signature_seconds,
                  'host_score_seconds': score_seconds,
                  'total_seconds': perf_counter() - started,
                  'signature_limit': signature_limit,
                  'total_signature_limit': total_signature_limit,
                  'operation_limit': operation_limit,
                  'objective': 'minimum M over single-leaf attachments on fixed tree',
                  'tie_rule': 'smallest background postorder node index'})
    return HazardHostChoice(host, scores[host], tuple(scores), tuple(cut_counts),
                            result_tree, stats)
