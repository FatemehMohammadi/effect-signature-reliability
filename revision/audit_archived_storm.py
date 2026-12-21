#!/usr/bin/env python3
"""Recover exact-model training-season means from locally computed aggregate results."""
import argparse,csv,hashlib,itertools,json
from pathlib import Path
import numpy as np

def load(path): return json.loads(path.read_text())
def dump_csv(path, rows):
    rows=list(rows)
    with path.open('w',newline='') as f:
        if rows:
            w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader(); w.writerows(rows)

def exact_archive(repo,out):
    base=repo/'results'
    archive=load(base/'hurdat_v3_decision_summary.json')
    weather=load(base/'hurdat_v3_data_summary.json')
    stability=load(base/'hurdat_v3_season_stability.json')
    sols=[json.loads(line) for line in (base/'hurdat_v3_decisions.jsonl').read_text().splitlines()]
    result={(r['threshold_kt'],r['background'],r['split'],r['design_id']):r for r in sols}
    cmp={(r['threshold_kt'],r['background']):r for r in archive['comparisons']}
    train=tuple(archive['train_years']); k=len(train)
    assert len(result)==540 and len(sols)==540 and k==14
    def u(t,a,s,d): return result[t,a,s,d]['unreliability']
    def choices(t,b):
        sel=cmp[t,b]['selected']; return sel['joint']['design_id'], sel['independent_weather']['design_id']
    leave={(r['threshold_kt'],r['design_id'],r['omitted_year']):r['joint_U'] for r in stability['rows']}
    assert len(leave)==3*30*k
    JY={}; check=0.
    for t,d in sorted({(x,y) for x,y,z in leave}):
        pool=u(t,'nominal','train',d)
        omitted=[leave[t,d,y] for y in train]
        check=max(check,abs(float(np.mean(omitted))-pool))
        annual=[k*pool-(k-1)*x for x in omitted]
        assert min(annual)>-1e-12 and max(annual)<=1+1e-12
        JY[t,d]=dict(zip(train,annual))
    assert check<1e-12,check
    all_y=[]; paired=[]; influence=[]
    for t,d in JY:
        all_y.extend(dict(threshold_kt=t,design=d,season=y,slots=732,U=U) for y,U in JY[t,d].items())
    for t in (34,50,64):
        jd,id_=choices(t,'nominal')
        ua=np.array([JY[t,jd][y] for y in train]); ub=np.array([JY[t,id_][y] for y in train])
        diff=ub-ua
        assert abs(diff.mean()-(u(t,'nominal','train',id_)-u(t,'nominal','train',jd)))<1e-12
        for y,a,b,d in zip(train,ua,ub,diff):
            paired.append(dict(threshold_kt=t,season=y,joint_design=jd,iw_design=id_,U_joint=a,U_independent_choice=b,
                gap_pp=100*d,pooled_gap_contribution_pp=100*d/k,
                gap_without_this_season_pp=100*(sum(diff)-d)/(k-1)))
        # Descriptive, conditional on full-training choices. Not out-of-sample uncertainty.
        rng=np.random.default_rng(20261213)
        b=rng.choice(diff,(20000,k),replace=True).mean(axis=1)
        influence.append(dict(threshold_kt=t,joint_design=jd,iw_design=id_,slots_per_season=732,
              selected_on='full training',training_years=len(train),pool_gap_pp=100*diff.mean(),
              seasons_positive=int((diff>1e-12).sum()),seasons_negative=int((diff< -1e-12).sum()),
              seasons_numerical_ties=int((abs(diff)<=1e-12).sum()),
              minimum_season_gap_pp=100*diff.min(),maximum_season_gap_pp=100*diff.max(),
              largest_positive_season=train[int(np.argmax(diff))],lowest_season=train[int(np.argmin(diff))],
              gap_without_largest_season_pp=100*(diff.sum()-diff.max())/(k-1),
              boot_fixed_train_lo_pp=100*float(np.quantile(b,.025)),
              boot_fixed_train_hi_pp=100*float(np.quantile(b,.975))))
    rates=[]
    for t,b in sorted(cmp):
        for mode,(jd,id_) in [('reselected',choices(t,b)),('fixed_nominal',choices(t,'nominal'))]:
            for split in ('train','heldout'):
                j=u(t,b,split,jd); i=u(t,b,split,id_)
                rates.append(dict(threshold_kt=t,background=b,selection=mode,split=split,
                    joint_design=jd,iw_design=id_,U_joint=j,U_iw=i,gap_pp=100*(i-j),
                    relative_gap_pct=100*(i-j)/j if j else None))
    catalogue=[]
    for t,split in itertools.product((34,50,64),('train','heldout')):
        r=weather['catalogs'][f'{split}_{t}kt_known']
        catalogue.append(dict(threshold_kt=t,split=split,slots=r['denominator'],
            nonempty_slots=r['denominator']-r['empty_count'],distinct_nonempty_masks=r['distinct_outcomes']-1,
            uncertain_slots=r['uncertain_timestamps']))
    census=[]
    for y,r in weather['annual_sampling_summary'].items():
        census.append(dict(season=y,split='train' if int(y) in train else 'heldout',**r))
    dump_csv(out/'training_all_design_seasons.csv',all_y)
    dump_csv(out/'training_paired_season_gaps.csv',paired)
    dump_csv(out/'training_influence_summary.csv',influence)
    dump_csv(out/'pooled_background_rate_sensitivity.csv',rates)
    dump_csv(out/'archived_catalogue_counts.csv',catalogue)
    dump_csv(out/'archived_annual_exposure_counts.csv',census)
    audited=[base/p for p in ('hurdat_v3_decisions.jsonl','hurdat_v3_decision_summary.json',
               'hurdat_v3_data_summary.json','hurdat_v3_season_stability.json')]
    (out/'archive_validation.json').write_text(json.dumps(dict(mean_leave_one_out_mismatch=check,
       source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in audited},
       training_reconstruction='Each season has 732 slots. U_y=14*U_all-13*U_minus_y. Verify mean U_minus_y equals U_all for all 90 design-threshold cases.',
       heldout_reconstruction='Not identifiable from pooled results and exposure counts alone.'),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    exact_archive(a.repo,a.out)

if __name__=='__main__': main()
