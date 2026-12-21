#!/usr/bin/env python3
"""Small graph used to illustrate paired causes and a width-two decomposition.

The two diamond subnetworks are linked by a bridge. With perfect residual
links and equal cause probabilities q, reliability is (1-q)^2(1+2q).
"""
from fractions import Fraction
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import Instance
from baselines import brute_force
from branch_effects import solve_branch_effects


def example(q=0.1):
    pairs = [
        ("e1", "s", "x", ("a",)),
        ("e2", "x", "u", ("c",)),
        ("e3", "s", "y", ("b",)),
        ("e4", "y", "u", ()),
        ("e5", "u", "w", ()),
        ("e6", "w", "z", ("a", "b")),
        ("e7", "z", "t", ()),
        ("e8", "w", "v", ("c",)),
        ("e9", "v", "t", ()),
    ]
    return Instance({
        "name": "Two diamonds with shared failure causes",
        "nodes": ["s", "x", "y", "u", "w", "z", "v", "t"],
        "s": "s", "t": "t",
        "edges": [dict(id=e, u=u, v=v, p=1.0, risks=list(r)) for e,u,v,r in pairs],
        "risks": [dict(id=a, q=q) for a in "abc"],
    })


def tree_bags():
    # Adjacent bags follow B1--B2--B3--B4--B5.
    return [
        ("B1", {"s", "x", "y"}),
        ("B2", {"x", "y", "u"}),
        ("B3", {"u", "w"}),
        ("B4", {"w", "z", "v"}),
        ("B5", {"z", "v", "t"}),
    ]


def check_bags(instance):
    bags = tree_bags()
    assert max(len(b) for _, b in bags) - 1 == 2
    assert all(any({e.u, e.v} <= b for _, b in bags) for e in instance.edges)
    for vertex in instance.nodes:
        positions = [i for i, (_, bag) in enumerate(bags) if vertex in bag]
        assert positions == list(range(positions[0], positions[-1] + 1))
    return bags


def main():
    model = example()
    bags = check_bags(model)
    expected = Fraction(9, 10)**2 * (1 + 2*Fraction(1, 10))
    enumerated = brute_force(model, rational=True)
    computed = solve_branch_effects(model, rational=True)
    assert enumerated["reliability"] == expected
    assert computed["reliability"] == expected
    assert enumerated["unreliability"] == computed["unreliability"]
    print("Running network: 8 vertices, 9 edges, 3 shared causes")
    print("Tree decomposition:", [(n, sorted(b)) for n, b in bags])
    print("Width:", max(len(b) for _, b in bags) - 1)
    print("Exact reliability for q = 0.1:", expected)
    print("Brute force and branching inference agree")


if __name__ == "__main__":
    main()
