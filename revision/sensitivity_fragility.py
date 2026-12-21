#!/usr/bin/env python3
"""34-kt scenario sensitivity using the submitted fixed designs and circuit.

The storm catalogue is unchanged. Given its sampled exposure mask, each
exposed landing independently loses access from weather with probability eta.
The landing's background failure and weather shock have identical support
and combine as q + (1-q)*eta. A nonexposed landing keeps q. Conditioning and
finite averaging are exact for this model, with binary64 evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


NOMINAL = (.001, .005, .001)
ETA = (0., .25, .50, .75, 1.)
SPLITS = ("train", "heldout")
THRESHOLD_KT = 34


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def background_parameters(instance, rates):
    edge_failure, cable_failure, landing_failure = rates
    p = {
        "p:" + edge.id: 1. if edge.id.startswith("__access_") else 1. - edge_failure
        for edge in instance.edges
    }
    for risk in instance.risks:
        if risk.startswith("cable:"):
            p["q:" + risk] = cable_failure
        elif risk.startswith("landing:"):
            p["q:" + risk] = landing_failure
        else:
            raise ValueError(f"Unknown background primitive: {risk}")
    return p


def landing_exposures(instance, scenarios):
    """Certify that a masked site disables its whole incidence star."""
    by_risk = {
        risk: {i for i, edge in enumerate(instance.edges) if risk in edge.risks}
        for risk in instance.risks
        if risk.startswith("landing:")
    }
    if any(len([r for r in edge.risks if r.startswith("landing:")]) > 1
           for edge in instance.edges):
        raise ValueError("Expected the submitted landing/cable incidence model")
    covered = set().union(*by_risk.values())
    result = []
    for scenario in scenarios:
        mask = set(scenario["edges"])
        if not mask <= covered:
            raise ValueError("Weather footprint affects a non-landing edge")
        exposed = []
        for risk, incidence in by_risk.items():
            overlap = incidence & mask
            if overlap:
                if overlap != incidence:
                    raise ValueError("Weather footprint includes a partial landing support")
                exposed.append("q:" + risk)
        result.append(tuple(exposed))
    return result


def joint_fragility(circuit, roots, scenarios, exposed, parameters, eta, batch_size=32):
    probs = [float(s["probability"]) for s in scenarios]
    if abs(math.fsum(probs) - 1.) > 1e-14:
        raise ArithmeticError("Weather weights do not sum to one")
    values = []
    for start in range(0, len(scenarios), batch_size):
        batch = exposed[start:start + batch_size]
        active = {}
        for j, sites in enumerate(batch):
            for site in sites:
                active.setdefault(site, []).append(j)
        values_by_key = dict(parameters)
        for key, positions in active.items():
            q = parameters[key]
            changed = np.full(len(batch), q)
            changed[positions] = q + (1. - q) * eta
            values_by_key[key] = changed
        r, u = circuit.evaluate(values_by_key, roots)
        n = len(batch)
        r_values, u_values = np.broadcast_to(r, (n,)), np.broadcast_to(u, (n,))
        if not np.allclose(r_values + u_values, 1.0, atol=1e-12, rtol=0.):
            raise ArithmeticError("Conditioned reliability and outage do not sum to one")
        values.extend(map(float, u_values))
    return math.fsum(p * u for p, u in zip(probs, values))


def run(repo, inputs, out):
    sys.path.insert(0, str(repo / "src"))
    from model import Instance
    from scenario_queries import (evaluate_conditioned, prune_relevant, remap_catalog,
                                  with_access_design)
    from tree_engine import solve_tree

    archive_file = repo / "results/hurdat_v3_decision_summary.json"
    archived = read_json(archive_file)
    nominal = next(row for row in archived["comparisons"]
                   if row["threshold_kt"] == THRESHOLD_KT and row["background"] == "nominal")
    picked = nominal["selected"]
    fixed_ids = tuple(picked[k]["design_id"] for k in ("joint", "independent_weather"))

    haz = inputs / "data/hurdat_v3"
    catalog_file = haz / "caribbean_catalog.json"
    candidates_file = haz / "candidate_regions.json"
    model_file = inputs / "data/realistic_v2/caribbean.json"
    catalog = read_json(catalog_file)
    hashes = {
        "data/hurdat_v3/caribbean_catalog.json": sha(catalog_file),
        "data/hurdat_v3/candidate_regions.json": sha(candidates_file),
        "data/realistic_v2/caribbean.json": sha(model_file),
    }
    for path in ("data/hurdat_v3/caribbean_catalog.json", "data/hurdat_v3/candidate_regions.json"):
        if hashes[path] != archived["source_hashes"][path]:
            raise ValueError(f"Checksum mismatch: {path}")
    if hashes["data/realistic_v2/caribbean.json"] != catalog["base_model"]["sha256"]:
        raise ValueError("Checksum mismatch: cable incidence model")
    rows = read_json(candidates_file)["designs"]
    designs = {row["id"]: row for row in rows}
    base = Instance.load(model_file)

    settings = [("fragility", eta, *NOMINAL, "nominal") for eta in ETA]
    labels = ("residual_edge", "cable_wide", "landing_wide")
    settings.append(("one_at_a_time_background", 1., *NOMINAL, "nominal"))
    for i, name in enumerate(labels):
        for factor in (.1, 10.):
            p = list(NOMINAL)
            p[i] *= factor
            settings.append(("one_at_a_time_background", 1., *p, f"{name}_x{factor:g}"))
    evaluated = {}
    endpoints = []
    shape = {}
    for design, selection in zip(fixed_ids, ("joint", "independent_weather")):
        inputs_for_design = designs[design]
        instance, mapping = prune_relevant(with_access_design(
            base, inputs_for_design["source_landings"], inputs_for_design["target_landings"]))
        compiled = solve_tree(instance, compile=True, state_limit=100000)
        circuit, roots = compiled["circuit"], compiled["roots"]
        shape[design] = {"nodes": len(instance.nodes), "edges": len(instance.edges),
                         "risks": len(instance.risks), "gates": len(circuit.ops)}
        for split in SPLITS:
            tag = f"{split}_{THRESHOLD_KT}kt"
            catalog_known = catalog["catalogs"][tag + "_known"]
            scenarios = remap_catalog(catalog_known, mapping)
            if scenarios != remap_catalog(catalog["catalogs"][tag + "_possible"], mapping):
                raise ValueError("Run assumes the two submitted exposure envelopes agree")
            exposed = landing_exposures(instance, scenarios)
            expected = picked[selection][f"{split}_joint_U"]
            binary_original = evaluate_conditioned(circuit, roots, instance, scenarios,
                background_parameters(instance, NOMINAL), batch_size=32)["unreliability"]
            curves = []
            for typ, eta, edge, cable, landing, label in settings:
                current = joint_fragility(circuit, roots, scenarios, exposed,
                                          background_parameters(instance, (edge, cable, landing)), eta)
                evaluated[(typ, eta, edge, cable, landing, label, split, design)] = current
                if typ == "fragility":
                    curves.append(current)
            if any(a > b + 1e-12 for a, b in zip(curves, curves[1:])):
                raise ArithmeticError("A design's modeled outage must be nondecreasing in eta")
            bg = circuit.evaluate(background_parameters(instance, NOMINAL), roots)[1]
            if abs(bg - curves[0]) > 1e-12:
                raise ArithmeticError("Eta zero does not match no weather")
            if max(abs(expected - curves[-1]), abs(binary_original - curves[-1])) > 1e-12:
                raise ArithmeticError("Eta one does not match archived and freshly evaluated binary model")
            endpoints.append({"design": design, "split": split, "slots": catalog_known["denominator"],
                              "distinct_conditioning_masks": len(scenarios),
                              "eta_zero": curves[0], "no_weather": bg,
                              "eta_one": curves[-1], "fresh_original_binary": binary_original,
                              "archived_binary": expected,
                              "absolute_archive_discrepancy": abs(expected - curves[-1])})
    paired = []
    for typ, eta, edge, cable, landing, label in settings:
        for split in SPLITS:
            j, iw = [evaluated[(typ, eta, edge, cable, landing, label, split, design)] for design in fixed_ids]
            paired.append({
                "analysis": typ, "setting": label, "threshold_kt": THRESHOLD_KT, "split": split,
                "eta": eta, "edge_residual_failure": edge, "cable_wide_failure": cable,
                "landing_wide_failure": landing, "u_fixed_joint": j, "u_fixed_iw": iw,
                "gap_iw_minus_joint_probability": iw-j, "gap_iw_minus_joint_pp": 100*(iw-j),
            })
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "fragility_fixed_designs.csv", [r for r in paired if r["analysis"] == "fragility"])
    write_csv(out / "background_fixed_designs_one_at_a_time.csv",
              [r for r in paired if r["analysis"] == "one_at_a_time_background"])
    write_csv(out / "fragility_endpoint_checks.csv", endpoints)
    (out / "fragility_protocol.json").write_text(json.dumps({
        "analysis": "Model-only fragility sensitivity. Fixed 34-kt designs selected under the submitted nominal binary exposure models.",
        "eta": list(ETA),
        "eta_mechanism": "Conditional on the original empirical joint exposure footprint, independent weather failure at each exposed landing is combined with its background landing cause on the same support. q becomes q + (1-q)*eta for exposed landings and remains q otherwise.",
        "baseline_rates": dict(zip(labels, NOMINAL)),
        "background_one_at_a_time": {"eta": 1.0, "factors": [0.1, 10.0]},
        "designs": dict(zip(("joint", "independent_weather"), fixed_ids)),
        "fixed_design_comparison": "Both designs evaluated under joint weather. No designs are reselected.",
        "threshold_kt": THRESHOLD_KT, "solver": "Original assignment-tree compiled conditioning circuit; binary64",
        "shapes": shape, "file_hashes": hashes, "archive_sha256": sha(archive_file),
        "max_absolute_archive_endpoint_discrepancy":
            max(row["absolute_archive_discrepancy"] for row in endpoints),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(paired)} paired sensitivity rows and {len(endpoints)} validated endpoints to {out}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True,
                        help="software repository, with archived results")
    parser.add_argument("--inputs", type=Path, required=True,
                        help="root of exact, privately obtained Caribbean inputs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.inputs, args.out)


if __name__ == "__main__":
    main()
