#!/usr/bin/env python3
"""Temporal sampling sensitivity using the original Caribbean connectivity model.

The hybrid 3 h grid interleaves original HURDAT2 synoptic records with synthetic
midpoints, not additional observations. No design is reselected. A midpoint
is evaluated only between consecutive same-storm synoptic records exactly
six hours apart, with complete quadrant radii at the threshold being examined.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path


SEASON_YEARS = tuple(range(2018, 2026))
THRESHOLDS = (34, 50, 64)
EPS = 1e-12


def spherical_midpoint(lon_a, lat_a, lon_b, lat_b):
    """Shorter-arc geographic midpoint, with no fixed-longitude seam."""
    def vector(longitude, latitude):
        lam, phi = map(math.radians, (longitude, latitude))
        return math.cos(phi)*math.cos(lam), math.cos(phi)*math.sin(lam), math.sin(phi)
    x,y,z = [a+b for a,b in zip(vector(lon_a,lat_a),vector(lon_b,lat_b))]
    if math.hypot(math.hypot(x,y),z) < 1e-14:
        raise ValueError("Spherical midpoint is nonunique for antipodal adjacent track points")
    return math.degrees(math.atan2(y,x)), math.degrees(math.atan2(z,math.hypot(x,y)))


def middle_radii(first, last):
    return None if any(v is None for v in first+last) else tuple((a+b)/2 for a,b in zip(first,last))


def midpoint_exposures(records, positions):
    """Return eligible synthetic per-storm landings, with gap/incomplete summaries.

    If a storm is not bracketed by adjacent synoptic records, nothing from it is
    added at that midpoint. Retain the midpoint in the full grid regardless.
    """
    from hurdat_scenarios import SYNOPTIC_HOURS, distance_bearing_nm
    tracks = defaultdict(list)
    for record in records:
        if record.time.minute == 0 and record.time.hour in SYNOPTIC_HOURS:
            tracks[record.storm_id].append(record)
    by_t = defaultdict(dict)
    nearby = defaultdict(set)
    incomplete = defaultdict(set)
    skip_gaps = set()
    for storm_id, track in tracks.items():
        track.sort(key=lambda t: t.time)
        for a,b in zip(track,track[1:]):
            middle = a.time + timedelta(hours=3)
            if middle.year not in SEASON_YEARS or middle.month not in range(6,12):
                continue
            if b.time-a.time != timedelta(hours=6):
                missing_midpoint = middle
                while missing_midpoint < b.time:
                    if missing_midpoint.year in SEASON_YEARS and missing_midpoint.month in range(6,12):
                        skip_gaps.add((storm_id,missing_midpoint))
                    missing_midpoint += timedelta(hours=6)
                continue
            lon,lat = spherical_midpoint(a.longitude,a.latitude,b.longitude,b.latitude)
            radial = {th:middle_radii(a.radii(th),b.radii(th)) for th in THRESHOLDS}
            for th,radii in radial.items():
                nearby[th,middle].add(storm_id)
                if radii is None:
                    incomplete[th,middle].add(storm_id)
                    continue
                hit=set()
                for name, pos in positions.items():
                    dist,bearing = distance_bearing_nm((lon,lat),pos)
                    radius=radii[min(3,int(bearing//90))]
                    if radius>0 and dist<=radius:
                        hit.add(name)
                by_t[th,middle][storm_id]=frozenset(hit)
    return by_t,nearby,incomplete,skip_gaps


def all_design_entire_grid(archive, threshold, rows_by_cadence, model, edge_index, core):
    selected = next(row["selected"] for row in archive["comparisons"]
                    if row["threshold_kt"]==threshold and row["background"]=="nominal")
    mask_by_row = {cad: [core.union_mask(row.storm_landing_masks) for row in rows] 
                   for cad,rows in rows_by_cadence.items()}
    distinct = set(m for all_masks in mask_by_row.values() for m in all_masks)
    rates=tuple(archive["background_probabilities"]["nominal"])
    u_j, _ = core.outage_lookup(model,selected["joint"],distinct,edge_index,rates)
    u_iw, _ = core.outage_lookup(model,selected["independent_weather"],distinct,edge_index,rates)
    all_candidate_names = frozenset(v for run in archive["comparisons"] for d in run["selected"].values()
                     for key in ("source_landings","target_landings") for v in d[key])
    assert len(all_candidate_names)==8
    pooled = []
    annual = []
    for cad,rows in rows_by_cadence.items():
        masks=mask_by_row[cad]
        n=len(rows)
        j=math.fsum(u_j[m] for m in masks)/n
        iw=math.fsum(u_iw[m] for m in masks)/n
        gap=iw-j
        if cad=="observed_6h":
            assert abs(j-selected["joint"]["heldout_joint_U"]) <= EPS
            assert abs(iw-selected["independent_weather"]["heldout_joint_U"]) <= EPS
        annual_frequencies = dict(Counter(x.stamp.year for x in rows))
        assert len(annual_frequencies)==8 and len(set(annual_frequencies.values()))==1
        this_cadence = []
        for y in SEASON_YEARS:
            consider=[m for m,x in zip(masks,rows) if x.stamp.year==y]
            nj=len(consider)
            a=math.fsum(u_j[m] for m in consider)/nj
            b=math.fsum(u_iw[m] for m in consider)/nj
            record=dict(threshold_kt=threshold,cadence=cad,season=y,slots=nj,
                        site_co_exposure_slots=sum(len(m&all_candidate_names)>=2 for m in consider),
                        joint_choice_U=a,indep_choice_U=b,gap_pp=100*(b-a))
            this_cadence.append(record)
            annual.append(record)
        lo,hi,_ = core.percentile_bounds_exact([a["gap_pp"] for a in this_cadence])
        local_storms={sid for x in rows for sid,m in x.storm_landing_masks.items() if m}
        candidate_storms={sid for x in rows for sid,m in x.storm_landing_masks.items() if m&all_candidate_names}
        pooled.append(dict(threshold_kt=threshold,cadence=cad,slots=n,
              network_exposing_storms=len(local_storms),candidate_exposing_storms=len(candidate_storms),
              network_exposure_slots=sum(bool(m) for m in masks),
              candidate_exposure_slots=sum(bool(m&all_candidate_names) for m in masks),
              site_co_exposure_slots=sum(len(m&all_candidate_names)>=2 for m in masks),
              joint_choice=selected["joint"]["design_id"],
              independence_choice=selected["independent_weather"]["design_id"],
              joint_choice_U=j,indep_choice_U=iw,gap_pp=100*gap,
              descriptive_bootstrap_low_pp=lo,descriptive_bootstrap_high_pp=hi))
    mode={p["cadence"]:p for p in pooled}
    for key in ("joint_choice_U","indep_choice_U","gap_pp"):
        assert abs(mode["hybrid_3h"][key] -
                   (mode["observed_6h"][key]+mode["synthetic_midpoints_6h"][key])/2) < EPS
        assert abs(mode["observed_6h"][key] -
                   (mode["observed_12h_phase_00"][key]+mode["observed_12h_phase_06"][key])/2) < EPS
    return pooled,annual


def run(args):
    sys.path[:0]=[str(args.audit_dir),str(args.repo/"src")]
    import audit_heldout as core
    from hurdat_scenarios import landing_edge_indices,parse_hurdat2
    from model import Instance
    archive=core.read_json(args.repo/"results/hurdat_v3_decision_summary.json")
    catalog=core.read_json(args.catalog)
    if core.sha(args.model)!=catalog["base_model"]["sha256"]:
        raise ValueError("Expected author-supplied original model matching the catalogue hash")
    if core.sha(args.catalog)!=archive["source_hashes"]["data/hurdat_v3/caribbean_catalog.json"]:
        raise ValueError("Expected original archived catalogue")
    model=Instance.load(args.model)
    slots,_=core.build_slots(args.hurdat,model.positions)
    edge_index=landing_edge_indices(model.data)
    core.verify_archived_catalogues(slots,core.read_json(args.repo/"results/hurdat_v3_data_summary.json"),
                                    edge_index)
    records,_=parse_hurdat2(args.hurdat.read_text(encoding="utf-8-sig"))
    records=[r for r in records if 2017<=r.time.year<=2026]
    interp,nearby,incomplete,gap=midpoint_exposures(records,model.positions)
    summary=[]; seasons=[]; omitted=[]
    for th in THRESHOLDS:
        synoptic=slots[th,"heldout"]
        invented=[s.stamp+timedelta(hours=3) for s in synoptic]
        assert len(synoptic)==len(invented)==5856
        mids=[core.Snapshot(t,frozenset(interp[th,t]),interp[th,t],frozenset()) for t in invented]
        mesh={"observed_6h":synoptic, "hybrid_3h":sorted(synoptic+mids,key=lambda r:r.stamp),
              "synthetic_midpoints_6h":mids,
              "observed_12h_phase_00":[s for s in synoptic if s.stamp.hour in (0,12)],
              "observed_12h_phase_06":[s for s in synoptic if s.stamp.hour in (6,18)]}
        pooled,annual=all_design_entire_grid(archive,th,mesh,model,edge_index,core)
        summary.extend(pooled); seasons.extend(annual)
        n_eligible=sum(len(interp[th,t]) for t in invented)
        n_pairs=sum(len(nearby[th,t]) for t in invented)
        n_skipped=sum(len(incomplete[th,t]) for t in invented)
        assert n_pairs==n_eligible+n_skipped
        omitted.append(dict(threshold_kt=th,midpoint_slots=len(invented),
            exact_six_hour_bracketing_storm_pairs=n_pairs,
            eligible_storm_pairs=n_eligible,skipped_incomplete_radii_pairs=n_skipped,
            storm_period_midpoints_skipped_due_to_long_gap=len(gap),
            midpoint_slots_with_any_eligible_storm_pairs=sum(bool(interp[th,t]) for t in invented),
            midpoint_slots_with_at_least_one_incomplete_pair=sum(bool(incomplete[th,t]) for t in invented)))
        print(th, {r["cadence"]:r["gap_pp"] for r in pooled},flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    core.write_csv(args.out/"cadence_pooled.csv",summary)
    core.write_csv(args.out/"cadence_by_season.csv",seasons)
    core.write_csv(args.out/"cadence_interpolation_diagnostics.csv",omitted)
    (args.out/"cadence_provenance.json").write_text(json.dumps({
        "HURDAT2_sha256":core.sha(args.hurdat), "base_model_sha256":core.sha(args.model),
        "catalogue_sha256":core.sha(args.catalog), "window":"June–November UTC 2018–2025; held-out only",
        "original_observational_design":"Published 6h sample, verified exactly to 1e-12 per design/threshold with the archived values",
        "alternative_12h":"Two original-data phases (00/12 and 06/18 UTC), 366 slots per season each",
        "hybrid_3h":"Observed slots unchanged. Synthetic midpoint inserted only between successive complete same-storm six-hourly radii at the given threshold, no longer-gap filling, no extrapolation, no use of nonsynoptic source records, no adjustment of the quiet slots or denominators.",
        "storm_merge":"Union footprints within each observed or synthetic snapshot before conditioning.",
        "centres":"Shorter-arc spherical midpoint between fixes.",
        "radii":"Arithmetic mean per wind quadrant at a threshold. Ignore a storm for that threshold at a midpoint if any of the eight endpoint quadrant radii are missing.",
        "bootstrap":"Optional descriptive fixed-design whole-season empirical percentiles computed as exact resampling distribution over eight observed seasons. Hybrid series includes synthetic midpoints.",
        "not_new_observations":True},indent=2)+"\n")


def self_test():
    lon,lat=spherical_midpoint(-3,0,3,0)
    assert abs(lon) < EPS and abs(lat) < EPS
    lon,lat=spherical_midpoint(179,0,-179,0)
    assert abs(abs(lon)-180)<EPS and abs(lat)<EPS
    assert middle_radii((2,0,2,4),(0,0,4,0))==(1.,0.,3.,2.)
    assert middle_radii((2,0,None,4),(0,0,4,0)) is None
    print("Midpoint and missing-radii self-checks passed.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","audit-dir","model","catalog","hurdat","out"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--self-test", action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not all(getattr(args,k.replace("-","_")) for k in ("repo","audit-dir","model","catalog","hurdat","out")):
        parser.error("Supply --repo --audit-dir --model --catalog --hurdat --out")
    run(args)


if __name__=="__main__":
    main()
