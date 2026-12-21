#!/usr/bin/env python3
"""Audit the submitted joint-weather model with fixed, threshold-specific designs.

Required: the original repository, the authors' cable incidence model with landing
positions, and the repository's pinned HURDAT2 release. Optional: original catalogue
facts, and/or prepared timestamp ledger plus footprints for a complete cross-check.
Never label calculations as reproducing the submission until archived values agree.
This script does not copy or output infrastructure records or exposure masks.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

THRESHOLDS = (34, 50, 64)
YEARS = {"train": tuple(range(2004, 2018)), "heldout": tuple(range(2018, 2026))}
PINNED = "75202780ce56c8458f16fbef5fb8a026b99b00878dbb95c458211b3e6ef125b4"
NOMINAL = (.001, .005, .001)
EPS = 1e-12


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def union_mask(storm_masks):
    return frozenset().union(*storm_masks.values())


def omitting(storm_masks, target):
    return frozenset().union(*(m for k, m in storm_masks.items() if k != target))


def percentile_bounds_exact(values, lower=.025, upper=.975):
    """Finite empirical bootstrap law over all same-size resamples of seasons.

    Use a multinomial count vector for each unordered resample and weight it by
    the exact number of ordered resamples. This is feasible for eight seasons;
    pass only the held-out season means, with equal 732-slot weights.
    """
    n = len(values)
    if not 1 <= n <= 8 or not 0 <= lower <= upper <= 1:
        raise ValueError("Exact empirical bootstrap requires 1–8 seasons and valid quantiles")
    facts = tuple(math.factorial(k) for k in range(n + 1))

    def compositions(total, size):
        if size == 1:
            yield (total,)
        else:
            for k in range(total + 1):
                for rest in compositions(total - k, size - 1):
                    yield (k,) + rest

    support = sorted((math.fsum(k*x for k, x in zip(counts, values))/n,
                      facts[n] // math.prod(facts[k] for k in counts))
                     for counts in compositions(n, n))
    total = sum(weight for _, weight in support)
    assert total == n**n
    q = iter((lower, upper))
    next_q = next(q)
    result = []
    so_far = 0
    for value, weight in support:
        so_far += weight
        while so_far / total >= next_q:
            result.append(value)
            if len(result) == 2:
                return result[0], result[1], total
            next_q = next(q)
    raise ArithmeticError("Bootstrap quantile support exhausted")


@dataclass(frozen=True)
class Snapshot:
    stamp: datetime
    named_storms: frozenset[str]
    storm_landing_masks: dict[str, frozenset[str]]
    missing_slots: frozenset[str]


def build_slots(path, positions):
    """Rebuild the ledger using exactly the archived parser and radius rule."""
    from hurdat_scenarios import (
        SYNOPTIC_HOURS, internal_track_gaps, parse_hurdat2, record_exposure, season_times,
    )
    if sha(path) != PINNED:
        raise ValueError("HURDAT2 bytes do not match the submission's pinned release")
    records, headers = parse_hurdat2(path.read_text(encoding="utf-8-sig"))
    names = {r["storm_id"]: r["name"] for r in headers}
    study = [r for r in records if 2004 <= r.time.year <= 2025]
    by_time = defaultdict(list)
    for record in study:
        if record.time.minute == 0 and record.time.hour in SYNOPTIC_HOURS:
            by_time[record.time].append(record)
    gaps = internal_track_gaps(study)
    output = defaultdict(list)
    for split, years in YEARS.items():
        for year in years:
            for stamp in season_times(year):
                observed = by_time[stamp]
                active = frozenset(r.storm_id for r in observed)
                missing = frozenset(gaps.get(stamp, ()))
                storm = {r.storm_id: record_exposure(r, positions) for r in observed}
                for threshold in THRESHOLDS:
                    known = {sid: frozenset(exposures[threshold][0])
                             for sid, exposures in storm.items()}
                    possible = frozenset(positions) if missing else frozenset().union(
                        *(exposures[threshold][1] for exposures in storm.values()))
                    if union_mask(known) != possible:
                        raise ValueError(
                            f"Missing-data exposure envelopes differ at {stamp}, {threshold} kt. "
                            "The archived bounds coincide. Resolve input provenance before inference.")
                    output[(threshold, split)].append(Snapshot(stamp, active, known, missing))
    return output, names


def check_for_matching_facts(path, model):
    facts = read_json(path)
    sources = {"l:" + str(row["id"]): row for row in facts["landings"]}
    if any(v not in sources or list(coordinates) != sources[v]["coordinates"]
           for v, coordinates in model.positions.items()):
        raise ValueError("Retained landing positions disagree with catalog_facts.json")


def check_prepared_ledger(timestamps, footprints, slots, edge_index):
    """Validate both landings and disabled incidence indices for every union."""
    from hurdat_scenarios import disabled_edges
    footprint = read_json(footprints)
    raw = gzip.open(timestamps, "rt", encoding="utf-8") if timestamps.suffix == ".gz" else (
        timestamps.open(encoding="utf-8"))
    with raw:
        rows = [json.loads(line) for line in raw if line.strip()]
    mapping = {(r["split"], datetime.fromisoformat(r["time_utc"])): r for r in rows}
    if not len(mapping) == len(rows) == 16104:
        raise ValueError("Unexpected count or duplicate time in prepared timestamp ledger")
    for (threshold, split), snapshots in slots.items():
        for item in snapshots:
            row = mapping[split, item.stamp]
            known = row["thresholds"][str(threshold)]
            if known["known"] != known["possible"]:
                raise ValueError("Prepared ledger does not match archived coincidence of bounds")
            saved = footprint[known["known"]]
            rebuilt = union_mask(item.storm_landing_masks)
            if (set(saved["exposed_landings"]) != rebuilt
                or tuple(saved["disabled_edges"]) != disabled_edges(rebuilt, edge_index)
                or set(row["storm_ids"]) != item.named_storms
                or set(row["missing_track_storm_ids"]) != item.missing_slots):
                raise ValueError(f"Prepared ledger mismatch at {item.stamp}, {threshold} kt")


def verify_archived_catalogues(snapshots, summary, edge_index):
    """Verify archived pooled and annual exposure counts for the full graph."""
    from hurdat_scenarios import disabled_edges
    for (threshold, split), rows in snapshots.items():
        expected = summary["catalogs"][f"{split}_{threshold}kt_known"]
        masks = [disabled_edges(union_mask(x.storm_landing_masks), edge_index) for x in rows]
        numbers = (len(rows), len(set(masks)), masks.count(()))
        target = (expected["denominator"], expected["distinct_outcomes"], expected["empty_count"])
        if numbers != target:
            raise ValueError(f"Catalogue summary mismatch for {(threshold, split)}: {numbers} != {target}")
        for year in YEARS[split]:
            selected = [k for k, x in enumerate(rows) if x.stamp.year == year]
            n = sum(bool(masks[k]) for k in selected)
            saved = summary["annual_sampling_summary"][str(year)][f"{threshold}kt_known_nonempty_timestamps"]
            if len(selected) != 732 or n != saved:
                raise ValueError(f"Season counts mismatch for {(threshold, split, year)}")


def enumerate_masks(rows):
    masks = {frozenset()}
    for item in rows:
        mask = union_mask(item.storm_landing_masks)
        masks.add(mask)
        masks.update(omitting(item.storm_landing_masks, sid)
                     for sid, landings in item.storm_landing_masks.items() if landings)
    return masks


def outage_lookup(model, design, landing_masks, indices, rates):
    """Evaluate native tree conditioning on all distinct physical edge masks."""
    from hurdat_scenarios import disabled_edges
    from scenario_queries import evaluate_conditioned, prune_relevant, with_access_design
    from tree_engine import solve_tree
    declared = with_access_design(model, design["source_landings"], design["target_landings"])
    reduced, mapping = prune_relevant(declared)
    inverse = {old: new for new, old in enumerate(mapping)}
    projected = {mask: tuple(sorted(inverse[e] for e in disabled_edges(mask, indices) if e in inverse))
                 for mask in landing_masks}
    unique = sorted(set(projected.values()))
    background = solve_tree(reduced, compile=True, state_limit=100000)
    residual, cable, landing = rates
    params = {f"p:{edge.id}": (1.0 if edge.id.startswith("__access_") else 1.0-residual)
              for edge in reduced.edges}
    params.update({f"q:{cause}": (cable if cause.startswith("cable:") else landing)
                   for cause in reduced.risks})
    descriptors = [{"edges": list(mask), "probability": 1 / len(unique)} for mask in unique]
    values = evaluate_conditioned(background["circuit"], background["roots"], reduced,
                                  descriptors, params, batch_size=32, return_values=True)
    by_mask = dict(zip(unique, values["conditional_U"], strict=True))
    for r, u in zip(values["conditional_R"], values["conditional_U"], strict=True):
        if not -EPS <= u <= 1+EPS or abs(r+u-1) > EPS:
            raise ArithmeticError("Conditional probabilities fail R+U=1 or probability bounds")
    return {m: by_mask[p] for m,p in projected.items()}, {
        "n": len(reduced.nodes), "m": len(reduced.edges), "causes": len(reduced.risks),
        "distinct_projected_masks_including_storm_omissions": len(unique),
    }


def aggregate_snapshots(rows, u_j, u_iw, candidates):
    """Compute fixed-design annual means and omission effects on the same UTC grid."""
    width = len(rows)
    winter = defaultdict(list)
    influences = defaultdict(list)
    storm_views = Counter()
    storm_local = Counter()
    all_ids = set()
    background_gap = u_iw[frozenset()] - u_j[frozenset()]
    outcome = []
    for item in rows:
        affected = {sid: m for sid, m in item.storm_landing_masks.items() if m}
        full = union_mask(affected)
        j, iw = u_j[full], u_iw[full]
        gap = iw-j
        outcome.append((j, iw))
        winter[item.stamp.year].append((j, iw))
        all_ids.update(item.named_storms | item.missing_slots)
        for sid in item.named_storms:
            storm_views[sid] += 1
        for sid, landings in affected.items():
            storm_local[sid] += 1
            rest = omitting(affected, sid)
            without = u_iw[rest] - u_j[rest]
            influences[sid].append((gap-without, full != rest))
    ug, ui = (math.fsum(v[k] for v in outcome) / width for k in range(2))
    p = ui-ug
    seasons = []
    for y, observations in sorted(winter.items()):
        n = len(observations)
        j, iw = (math.fsum(v[k] for v in observations) / n for k in range(2))
        d = iw-j
        seasons.append(dict(season=y, slots=n, joint_choice_U=j, independent_choice_U=iw,
             gap_pp=100*d, pooled_contribution_pp=100*d*n/width,
             background_only_gap_pp=100*background_gap,
             increment_over_background_pp=100*(d-background_gap),
             gap_omitting_season_pp=100*(width*p-n*d)/(width-n) if width>n else None))
    storms = []
    for sid, values in sorted(influences.items()):
        effect = math.fsum(change for change,_ in values)/width
        storms.append(dict(storm_id=sid, catalogue_snapshot_count=storm_views[sid],
           network_exposure_snapshots=storm_local[sid],
           snapshots_where_storm_changes_union=sum(b for _,b in values),
           gap_without_storm_pp=100*(p-effect), signed_omission_influence_pp=100*effect))
    masks = [union_mask(x.storm_landing_masks) for x in rows]
    exposure_storms = set(influences)
    candidate_storms = {sid for x in rows for sid,m in x.storm_landing_masks.items() if m & candidates}
    summary = dict(slots=width, visible_catalogue_storms=len(all_ids),
        network_exposing_storms=len(exposure_storms), candidate_exposing_storms=len(candidate_storms),
        nonempty_network_slots=sum(bool(m) for m in masks),
        nonempty_candidate_slots=sum(bool(m & candidates) for m in masks),
        concurrent_candidate_exposure_slots=sum(len(m & candidates)>=2 for m in masks),
        nonempty_distinct_network_masks=len(set(masks)-{frozenset()}),
        multi_storm_local_slots=sum(sum(bool(m) for m in x.storm_landing_masks.values())>=2 for x in rows),
        joint_choice_U=ug, independent_choice_U=ui, gap_pp=100*p,
        background_only_gap_pp=100*background_gap, increment_over_background_pp=100*(p-background_gap))
    return summary, seasons, storms


def run(args):
    sys.path[:0] = [str(args.repo/"src"), str(args.repo/"experiments")]
    from hurdat_scenarios import landing_edge_indices
    from model import Instance
    from prepare_hurdat_v3 import candidates as original_candidates
    archived_summary = args.repo/"results/hurdat_v3_data_summary.json"
    archived_decisions = args.repo/"results/hurdat_v3_decision_summary.json"
    archived = read_json(archived_decisions)
    masks_summary = read_json(archived_summary)
    cmp = {r["threshold_kt"]: r["selected"] for r in archived["comparisons"]
           if r["background"] == "nominal"}
    design_keys = ("joint", "independent_weather")
    baseline = tuple(archived["background_probabilities"]["nominal"])
    if baseline != NOMINAL:
        raise ValueError("Unexpected nominal regime")
    model = Instance.load(args.model)
    if (len(model.nodes), len(model.edges), len(model.positions)) != (169, 199, 133):
        raise ValueError("Expected 169 vertices (133 landing + 36 cable), 199 incidences, and 133 positions")
    if args.facts:
        check_for_matching_facts(args.facts, model)
        design_manifest = {r["id"]:r for r in original_candidates(model.data, read_json(args.facts))["designs"]}
        for t in THRESHOLDS:
            for k in design_keys:
                selected = cmp[t][k]
                r = design_manifest[selected["design_id"]]
                if any(selected[v] != r[v] for v in ("source_landings","target_landings")):
                    raise ValueError("Archived selected designs do not match source candidate rule")
    edge_index = landing_edge_indices(model.data)
    rows, names = build_slots(args.hurdat, model.positions)
    if args.timestamps:
        check_prepared_ledger(args.timestamps, args.footprints, rows, edge_index)
    verify_archived_catalogues(rows, masks_summary, edge_index)
    print("Validated submitted population of UTC snapshots and archived exposure counts.", flush=True)
    all_candidate_names = frozenset(v for run in archived["comparisons"] for d in run["selected"].values()
                     for key in ("source_landings","target_landings") for v in d[key])
    if len(all_candidate_names) != 8:
        raise ValueError("Expected 8 candidate landings from archived manifest")
    settings, seasons, storms, checked, configurations = [], [], [], [], {}
    for threshold in THRESHOLDS:
        union_rows = sum((rows[threshold,split] for split in YEARS), [])
        cache_masks = enumerate_masks(union_rows)
        per_design = []
        for label in design_keys:
            d = cmp[threshold][label]
            probs, diag = outage_lookup(model,d,cache_masks,edge_index,baseline)
            per_design.append(probs)
            configurations[f"{threshold}_{label}"] = {"id":d["design_id"], **diag}
        for split in YEARS:
            pooled, annual, influence = aggregate_snapshots(rows[threshold,split], *per_design,
                                                            all_candidate_names)
            for k,key in enumerate(design_keys):
                column = "joint_choice_U" if k == 0 else "independent_choice_U"
                observed = pooled[column]
                target = cmp[threshold][key][f"{split}_joint_U"]
                difference = observed-target
                if abs(difference) > EPS:
                    raise ValueError(f"Archived probability mismatch: {threshold}, {split}, {key}: {observed} != {target}")
                checked.append(dict(threshold_kt=threshold,split=split,design=key,
                           recomputed_U=observed,archived_U=target,difference=difference))
            joint = cmp[threshold]["joint"]["design_id"]
            independent = cmp[threshold]["independent_weather"]["design_id"]
            info = dict(threshold_kt=threshold,split=split,joint_design=joint,
                        independent_weather_design=independent)
            if split == "heldout":
                if {row["slots"] for row in annual} != {732}:
                    raise ValueError("Bootstrap law assumes equally sized seasons")
                lo,hi,n = percentile_bounds_exact([a["gap_pp"] for a in annual])
                pooled.update(heldout_season_bootstrap_2p5_pp=lo,
                              heldout_season_bootstrap_97p5_pp=hi,
                              bootstrap_ordered_resamples=n)
            settings.append({**info,**pooled})
            seasons.extend({**info,**r} for r in annual)
            storms.extend({**info,**r,"storm_name": names[r["storm_id"]]} for r in influence)
        print(f"{threshold} kt: joint and independence-selected design probabilities agree with archive.", flush=True)
    # Write only after all archived checks pass.
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/"original_model_fixed_design_summary.csv",settings)
    write_csv(args.out/"original_model_season_gaps.csv",seasons)
    write_csv(args.out/"original_model_storm_omission_influence.csv",storms)
    write_csv(args.out/"original_model_reproduction_checks.csv",checked)
    provenance = {
        "model_sha256":sha(args.model), "hurdat_sha256":sha(args.hurdat),
        "facts_sha256":sha(args.facts) if args.facts else None,
        "ledger_sha256":sha(args.timestamps) if args.timestamps else None,
        "footprints_sha256":sha(args.footprints) if args.footprints else None,
        "archived_exposure_summary_sha256":sha(archived_summary),
        "archived_selected_design_summary_sha256":sha(archived_decisions),
        "archived_comparisons_passed": len(checked), "nominal_scenario_probs":list(baseline),
        "fixed_design_configurations":configurations,
        "conditional_method":"Arithmetic circuit on original terminal block-chain, binary64; both connected and disconnected probabilities evaluated directly.",
        "storm_omission":"Drop the selected storm only, keep all UTC slots and all simultaneous other storms. Influence is signed full-minus-omitted gap; not necessarily additive.",
        "bootstrap":"Exact distribution of an empirical equal-weight whole-heldout-season resampling with fixed designs. Descriptive only, based on eight observed seasons, no stationarity or future forecast claim.",
        "no_restricted_derived_inputs_exported": True,
    }
    (args.out/"original_model_provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(f"Wrote {len(checked)} validated pooled comparisons and derived season/storm diagnostics.", flush=True)


def self_test():
    from datetime import timezone
    assert percentile_bounds_exact([1.])[0:2] == (1.,1.)
    assert percentile_bounds_exact([0.,2.])[0:2] == (0.,2.)
    assert percentile_bounds_exact([0.,2.],.26,.74)[0:2] == (1.,1.)
    for arr in ((-.28,0.,.04,1.3),tuple(range(8))):
        n = len(arr)
        assert percentile_bounds_exact(arr)[2] == n**n
    a,b,c = map(lambda x:frozenset({x}), "abc")
    storms = {"A":a|b, "B":b|c, "C":b}
    assert omitting(storms,"A") == b|c
    assert omitting(storms,"B") == a|b
    assert omitting(storms,"C") == a|b|c
    t = datetime(2018,6,1,tzinfo=timezone.utc)
    rows=[Snapshot(t,frozenset(storms),storms,frozenset()),
          Snapshot(t.replace(year=2019),frozenset(),{},frozenset())]
    outage_j={m:0. for m in enumerate_masks(rows)}
    outage_iw={m:len(m)/3 for m in enumerate_masks(rows)}
    summary,seasons,results=aggregate_snapshots(rows,outage_j,outage_iw,a|c)
    assert summary["network_exposing_storms"]==3 and summary["candidate_exposing_storms"]==2
    assert summary["gap_pp"]==50.
    assert seasons[0]["gap_pp"]==100. and seasons[1]["gap_pp"]==0.
    by_storm={r["storm_id"]:r for r in results}
    assert abs(by_storm["A"]["signed_omission_influence_pp"]-100/6)<EPS
    assert by_storm["C"]["signed_omission_influence_pp"]==0.
    # Shared disabled landing b remains disabled when either A or B is removed.
    assert by_storm["C"]["snapshots_where_storm_changes_union"]==0
    print("Self-tests passed (simultaneous storm unions, non-additive omissions, seasons, exact empirical bootstrap).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--facts",type=Path)
    parser.add_argument("--hurdat",type=Path)
    parser.add_argument("--timestamps",type=Path)
    parser.add_argument("--footprints",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.repo or not args.out:
        parser.error("--repo and --out are required for an actual run")
    if bool(args.timestamps)!=bool(args.footprints):
        parser.error("Supply --timestamps and --footprints together")
    args.model = args.model or args.repo/"data/realistic_v2/caribbean.json"
    args.hurdat = args.hurdat or args.repo/"data/hurdat_v3/source/hurdat2-1851-2025-092326.txt"
    for path in (args.model, args.hurdat, args.facts, args.timestamps, args.footprints):
        if path is not None and not path.is_file():
            parser.error(f"Required input not found: {path}")
    if not args.facts:
        original = args.repo/"data/realistic_v2/catalog_facts.json"
        if original.is_file():
            args.facts = original
    run(args)


if __name__=="__main__":
    main()
