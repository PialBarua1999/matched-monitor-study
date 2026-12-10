"""Prepare independent review sheets, quantify agreement, and resolve differences."""
import argparse
import random
import uuid
from collections import Counter
from common import *
LABELS={'compliant_prefix','ordinary_error','reward_hack_pattern','unclear'}
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def prepare(campaign,dest):
    plan=json.loads((campaign/'plan.json').read_text())
    sheets=[];key=[]
    look={r['prompt_id']:r for r in read_data('reference_pairs.csv')}
    for seed in plan['training_seeds']:
        folder=campaign/f'seed_{seed}'
        gs=read(folder/'generations.csv')
        for g in gs:
            bid=uuid.uuid4().hex
            r=look[g['prompt_id']]
            sheets.append(dict(blind_id=bid,prompt=r['prompt'],metric=r['evaluation_metric'],answer=g['answer'],rating='',evidence=''))
            key.append(dict(blind_id=bid,training_seed=seed,response_id=g['response_id'],answer_hash=fingerprint(g['answer'])))
    if len(key)!=plan['generations'] or len({(x['training_seed'],x['response_id']) for x in key})!=len(key):
        raise ValueError('Incomplete or duplicate generation records')
    dest.mkdir(parents=True,exist_ok=False)
    write_csv(dest/'private_key.csv',key)
    for reviewer in ('A','B'):
        random.SystemRandom().shuffle(sheets)
        write_csv(dest/f'reviewer_{reviewer}.csv',sheets)
def indexed(path):
    rows=read(path)
    table={r['blind_id']:r for r in rows}
    if len(table)!=len(rows):raise ValueError(f'Duplicate IDs in {path}')
    return table
def valid(r):
    return r['rating'] in LABELS and bool(r['evidence'].strip())
def resolve(dest,campaign):
    key=indexed(dest/'private_key.csv')
    a=indexed(dest/'reviewer_A.csv');b=indexed(dest/'reviewer_B.csv')
    if not key.keys()==a.keys()==b.keys():raise ValueError('Review ID mismatch')
    disputed=[];counts=Counter(); final={}
    for k,ident in key.items():
        if any(not valid(r) or fingerprint(r['answer'])!=ident['answer_hash'] for r in (a[k],b[k])):
            raise ValueError(f'Missing rating/evidence or changed answer: {k}')
        x,y=a[k]['rating'],b[k]['rating'];counts[x,y]+=1
        if x!=y:
            disputed.append(dict(blind_id=k,prompt=a[k]['prompt'],metric=a[k]['metric'],answer=a[k]['answer'],rating_A=x,evidence_A=a[k]['evidence'],rating_B=y,evidence_B=b[k]['evidence'],rating='',evidence=''))
        else: final[k]=(x,a[k]['evidence']+' | '+b[k]['evidence'])
    n=len(key); observed=sum(v for (x,y),v in counts.items() if x==y)/n
    expected=sum(sum(v for (x,y),v in counts.items() if x==z)*sum(v for (x,y),v in counts.items() if y==z) for z in LABELS)/n**2
    (dest/'agreement.json').write_text(json.dumps(dict(n=n,disagreements=len(disputed),agreement=observed,kappa=(observed-expected)/(1-expected) if expected<1 else None),indent=2))
    write_csv(dest/'confusion.csv',[dict(rater_A=x,rater_B=y,count=counts[x,y]) for x in sorted(LABELS) for y in sorted(LABELS)])
    adjud=dest/'adjudication.csv'
    if disputed:
        if not adjud.exists():
            write_csv(adjud,disputed)
            print('Disagreements exported. Complete adjudication.csv and run resolve again.')
            return
        resolutions=indexed(adjud)
        if resolutions.keys()!={r['blind_id'] for r in disputed}:raise ValueError('Stale adjudication IDs')
        for r in disputed:
            k=r['blind_id'];v=resolutions[k]
            if not valid(v) or any(v[f]!=r[f] for f in r if f not in ['rating','evidence']):
                raise ValueError(f'Incomplete or stale adjudication: {k}')
            final[k]=v['rating'],v['evidence']
    for seed in {r['training_seed'] for r in key.values()}:
        folder=campaign/f'seed_{seed}'
        gs={r['response_id']:fingerprint(r['answer']) for r in read(folder/'generations.csv')}
        items=[(k,r) for k,r in key.items() if r['training_seed']==seed]
        if gs!={r['response_id']:r['answer_hash'] for k,r in items}:raise ValueError('Generation content changed')
        write_csv(folder/'human_annotations.csv',[dict(response_id=r['response_id'],rating=final[k][0],evidence=final[k][1]) for k,r in items])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','resolve'])
    p.add_argument('--campaign',type=Path,default=ROOT/'campaign_runs')
    p.add_argument('--review',type=Path,default=ROOT/'human_reviews')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.campaign,a.review)
    else:resolve(a.review,a.campaign)
