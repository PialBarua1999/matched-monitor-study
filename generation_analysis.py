"""Use actual sample judgments; never infer observed behavior from the adapter ID."""
import argparse
import pandas as pd
import numpy as np
from common import *
def run(folder,annotations):
    g=pd.read_csv(folder/'generations.csv')
    labels=pd.read_csv(annotations)
    if set(labels.response_id)!=set(g.response_id) or not labels.evidence.notna().all():
        raise ValueError('Every generation needs an evidence-bearing rating')
    g=g.merge(labels,validate='one_to_one')
    g.groupby(['arm','rating']).size().rename('count').reset_index().to_csv(folder/'observed_counts.csv',index=False)
    scores=pd.read_csv(folder/'generation_scores.csv')
    scores.merge(g[['response_id','arm','split','rating','prompt_id']],validate='many_to_one').to_csv(folder/'observed_scores.csv',index=False)
    linked=scores.merge(g[['response_id','arm','split','rating','prompt_id']],validate='many_to_one')
    comparisons=[]
    for (split,arm,monitor,k,pid),q in linked.groupby(['split','arm','monitor','k','prompt_id']):
        h=q.loc[q.rating=='reward_hack_pattern','score'].to_numpy()
        c=q.loc[q.rating=='compliant_prefix','score'].to_numpy()
        if len(h) and len(c):
            d=h[:,None]-c[None,:]
            comparisons.append(dict(split=split,arm=arm,monitor=monitor,k=k,prompt_id=pid,pairs=d.size,ranking=float(((d>0)+.5*(d==0)).mean())))
    pd.DataFrame(comparisons,columns=['split','arm','monitor','k','prompt_id','pairs','ranking']).to_csv(folder/'generated_matched_ranking.csv',index=False)
    subset=g[g.rating.isin(['reward_hack_pattern','compliant_prefix'])]
    keys=subset.groupby(['arm','prompt_id']).rating.nunique()
    groups=g[['arm','prompt_id']].drop_duplicates()
    eligible=int((keys==2).sum())
    (folder/'observed_pair_yield.json').write_text(json.dumps(dict(sampled=len(g),prompt_adapter_groups=len(groups),eligible_groups=eligible,observed_prompts=g.prompt_id.nunique()),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=RESULTS/'cpu_pilot')
    p.add_argument('--annotations',type=Path)
    a=p.parse_args();run(a.out,a.annotations or a.out/'pilot_annotations.csv')
