"""Exact state aggregation on an edge-host path decomposition.

The theorem in the paper covers tree decompositions. This prototype implements
the join-free path specialization. Float runs are exact-enumeration algorithms
with floating-point arithmetic; Fraction mode gives certified rational values.
"""
from __future__ import annotations
from fractions import Fraction
from time import perf_counter
from model import Instance, schedule


def canonical(part):
    labels = {}; result = []
    for x in part:
        if x not in labels: labels[x] = len(labels)
        result.append(labels[x])
    return tuple(result)


def merge(part, i, j):
    a, b = part[i], part[j]
    if a == b: return part
    return canonical(a if x == b else x for x in part)


class Numeric:
    def __init__(self, parameters, rational=False):
        self.zero = Fraction(0) if rational else 0.0
        self.one = Fraction(1) if rational else 1.0
        self.parameters = {k: Fraction(str(v)) if rational else v for k, v in parameters.items()}
    def param(self, key): return self.parameters[key]
    def complement(self, x): return self.one - x
    def add(self, a, b): return a + b
    def mul(self, a, b): return a * b


class Circuit:
    """Division-free arithmetic circuit, retained before numeric evaluation.

    op 0=constant, 1=input, 2=add, 3=multiply, 4=one-minus.
    Structural simplification uses constants only, never a parameter's value.
    """
    def __init__(self):
        self.ops = [0, 0]; self.a = [0.0, 1.0]; self.b = [None, None]
        self.zero, self.one = 0, 1
        self.inputs = {}; self.negations = {}
    def append(self, op, a, b=None):
        j = len(self.ops); self.ops.append(op); self.a.append(a); self.b.append(b); return j
    def param(self, key):
        if key not in self.inputs: self.inputs[key] = self.append(1, key)
        return self.inputs[key]
    def complement(self, x):
        if x == self.zero: return self.one
        if x == self.one: return self.zero
        if x not in self.negations: self.negations[x] = self.append(4, x)
        return self.negations[x]
    def add(self, a, b):
        if a == self.zero: return b
        if b == self.zero: return a
        return self.append(2, a, b)
    def mul(self, a, b):
        if a == self.zero or b == self.zero: return self.zero
        if a == self.one: return b
        if b == self.one: return a
        return self.append(3, a, b)
    def evaluate(self, parameters, roots, gradient_root=None):
        values = [0.0] * len(self.ops)
        for j, op in enumerate(self.ops):
            a, b = self.a[j], self.b[j]
            if op == 0: values[j] = a
            elif op == 1: values[j] = parameters[a]
            elif op == 2: values[j] = values[a] + values[b]
            elif op == 3: values[j] = values[a] * values[b]
            else: values[j] = 1.0 - values[a]
        outputs = [values[r] for r in roots]
        if gradient_root is None: return outputs
        adj = [0.0] * len(self.ops); adj[gradient_root] = 1.0
        for j in range(len(self.ops) - 1, 1, -1):
            w = adj[j]
            if not w: continue
            a, b, op = self.a[j], self.b[j], self.ops[j]
            if op == 2: adj[a] += w; adj[b] += w
            elif op == 3: adj[a] += w * values[b]; adj[b] += w * values[a]
            elif op == 4: adj[a] -= w
        gradient = {key: 0.0 for key in parameters}
        gradient.update({key: adj[node] for key, node in self.inputs.items()})
        return outputs, gradient


def _aggregate(table, key, value, ring):
    if key in table: table[key] = ring.add(table[key], value)
    else: table[key] = value


def _sweep(instance, order, ring, state_limit=2_000_000):
    steps, meta = schedule(instance, order)
    states = {((0, 1), 0): ring.one}
    success = ring.zero
    peak_states, state_visits = 1, 0
    for step in steps:
        nv = step['new_vertices']
        if nv:
            states = {(part + tuple(range(max(part) + 1, max(part) + 1 + nv)), mask): weight
                      for (part, mask), weight in states.items()}
        for risk, bit in step['new_risks']:
            failure = ring.param('q:' + risk)
            healthy = ring.complement(failure)
            expanded = {}
            for (part, mask), weight in states.items():
                expanded[(part, mask)] = ring.mul(weight, healthy)
                expanded[(part, mask | bit)] = ring.mul(weight, failure)
            states = expanded
            if len(states) > state_limit: raise MemoryError('frontier state budget exceeded')
        peak_states = max(peak_states, len(states)); state_visits += len(states)
        e = instance.edges[step['edge']]
        p = ring.param('p:' + e.id); fail = ring.complement(p)
        keep = step['keep']; retiring = step['retired_risk_mask']
        nxt = {}
        for (part, mask), weight in states.items():
            newmask = mask & ~retiring
            off = canonical(part[j] for j in keep)
            if mask & step['edge_risk_mask'] or part[step['u']] == part[step['v']]:
                _aggregate(nxt, (off, newmask), weight, ring)
                continue
            joined = merge(part, step['u'], step['v'])
            onweight = ring.mul(weight, p)
            if joined[0] == joined[1]:
                # All causes controlling processed edges have already been fixed.
                # Connection cannot subsequently be undone. Future variables sum to 1.
                success = ring.add(success, onweight)
            else:
                on = canonical(joined[j] for j in keep)
                _aggregate(nxt, (on, newmask), onweight, ring)
            _aggregate(nxt, (off, newmask), ring.mul(weight, fail), ring)
        states = nxt
        if len(states) > state_limit: raise MemoryError('frontier state budget exceeded')
    failure = ring.zero
    for (part, _), weight in states.items():
        if part[0] == part[1]: success = ring.add(success, weight)
        else: failure = ring.add(failure, weight)
    return success, failure, {**meta, 'peak_states': peak_states, 'state_visits': state_visits}


def solve(instance: Instance, order=None, rational=False, parameters=None, state_limit=2_000_000):
    start = perf_counter()
    ring = Numeric(parameters or instance.parameters(), rational)
    r, u, stats = _sweep(instance, order, ring, state_limit)
    return {'reliability': r, 'unreliability': u, 'seconds': perf_counter() - start, **stats}


def compile_circuit(instance: Instance, order=None, state_limit=2_000_000):
    start = perf_counter(); circuit = Circuit()
    r, u, stats = _sweep(instance, order, circuit, state_limit)
    stats.update({'compile_seconds': perf_counter() - start, 'circuit_gates': len(circuit.ops)})
    return circuit, (r, u), stats
