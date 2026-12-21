#!/usr/bin/env python3
"""Plot the original-model held-out annual gaps and storm omission checks."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    def read(name):
        return [r for r in csv.DictReader((a.results/name).open()) if r['split']=='heldout' and r['threshold_kt']=='34']
    annual=read('original_model_season_gaps.csv')
    ids=sorted(read('original_model_storm_omission_influence.csv'),key=lambda r:-float(r['signed_omission_influence_pp']))[:4]
    summary=read('original_model_fixed_design_summary.csv')[0]; pooled=float(summary['gap_pp'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.55,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'axes.labelcolor':'#18232b','xtick.color':'#18232b','ytick.color':'#18232b'})
    fig,(left,right)=plt.subplots(1,2,figsize=(7.1,2.74),gridspec_kw={'width_ratios':[1.48,1]})
    years=[r['season'][2:] for r in annual]; gaps=[float(r['gap_pp']) for r in annual]
    left.bar(years,gaps,color=['#225d87' if y=='19' else '#81a8c3' if x>=0 else '#a3553e' for y,x in zip(years,gaps)],width=.68)
    left.axhline(0,color='#202020',lw=.55)
    left.axhline(pooled,color='#454e54',ls=(0,(3,3)),lw=1)
    left.set(ylim=(-.038,.745),xlabel='Held-out season',ylabel='Modeled outage gap (pp)')
    left.set_xticks(range(len(years)),[f'20{y}' for y in years],rotation=35)
    left.text(5.98,pooled+.018,'Pooled gap',ha='right',va='bottom',fontsize=9.5,color='#454e54')
    left.set_title('(a) Gap by season',loc='left',fontweight='bold',fontsize=10)
    labels=[r['storm_name'].title()+' '+r['storm_id'][-4:] for r in ids]
    omitted=[float(r['gap_without_storm_pp']) for r in ids]
    right.barh(labels,omitted,color='#7fa58d',height=.57)
    right.axvline(pooled,color='#454e54',ls=(0,(3,3)),lw=1)
    right.invert_yaxis()
    right.set(xlim=(0,.18),xlabel='Gap after omission (pp)')
    right.set_title('(b) Omit one storm at a time',loc='left',fontweight='bold',fontsize=10)
    right.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.05))
    for j,x in enumerate(omitted): right.text(x-.004,j,f'{x:.3f}',color='#142e23',ha='right',va='center',fontsize=9.5)
    fig.subplots_adjust(left=.095,right=.986,bottom=.245,top=.845,wspace=.54)
    fig.savefig(a.output,bbox_inches='tight',pad_inches=.05,metadata={'Title':'Held-out 34-kt storm sensitivity'})
if __name__=='__main__': main()
