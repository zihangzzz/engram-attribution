"""Recompute the main table using only NumPy and data included in this folder."""
from pathlib import Path
import csv
import numpy as np
D=Path(__file__).resolve().parent
def rows(file):
    with (D/file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
meta=rows("crossed_checks.csv")
stored=rows("crossed_by_depth.csv")
assert len(meta)==36 and len(stored)==48
cells=["trained_correct","trained_wrong","novel_correct","novel_wrong"]
summary=[]
for m in meta:
    q=np.load(D/"scores"/(m['tag']+'.npz'),allow_pickle=False)
    r,d,rel,g=(q[k] for k in ['recipient','donor','rel','golds'])
    assert (g[r]!=g[d]).all() and (rel[r]==rel[d]).all() and len(r)==564
    assert (q['model_sha256'].item()==m['sha256'])
    # Rerun from the raw candidate log probabilities, not the authored aggregates.
    blocks=[]
    for label in q['labels']:
        # Rows are intervention sources. Columns enumerate candidate donors of this recipient.
        # Duplicates of the same answer must be excluded from that answer's control.
        hit=(q[label+'_base_top']==g).mean()
        if m['arm']=='A0':
            blocks.append([hit,np.nan,np.nan])
            continue
        a=q[label].astype(float)
        top=q[label+'_top']
        effects=[];wins=[]
        for i in range(len(g)):
            take=np.where(r==i)[0]
            u=g[d[take]]
            b=a[take,:len(take)]
            control=u[:,None]!=u[None,:]
            assert np.isfinite(b).all() and (control.sum(0)>0).all()
            effects.append(np.mean(np.diag(b)-(control*b).sum(0)/control.sum(0)))
            wins.append(np.mean(top[take]==u))
        blocks.append([hit,np.mean(effects),np.mean(wins)])
    v=np.array(blocks).reshape(4,4,3)
    means=np.array([v[0,0],v[0,1:].mean(0),v[1:,0].mean(0),v[1:,1:].mean((0,1))])
    summary.append((int(m['depth']),m['arm'],m['seed'],means))
print('depth arm seeds | original answer top-1 by condition | donor effect by condition | donor top-1 on original')
for dep in (4,6,8,12):
    for a in ('A0','A2','A3'):
        z=np.stack([x for k,arm,s,x in summary if k==dep and arm==a])
        avg=z.mean(0)
        for i,c in enumerate(cells):
            saved=next(w for w in stored if w['arm']==a and int(w['depth'])==dep and w['cell']==c)
            for j,col in enumerate(['top1','score','hit']):
                if saved[col]: np.testing.assert_allclose(avg[i,j],float(saved[col]),atol=1e-6,rtol=0)
        print(dep,a,len(z),np.round(avg[:,0]*100,2),np.round(avg[:,1],4),round(float(avg[0,2])*100,3))
        if a=='A3':
            print(' familiar wrong minus novel correct, by seed:',np.round(z[:,1,1]-z[:,2,1],4))
runs=rows('lm_by_seed.csv')
for dep in [4,6,8,12]:
    select=[t for t in runs if t['source']=='cloud' and float(t['ratio'])>1 and int(t['depth'])==dep]
    data={arm:{int(t['seed']):float(t['bpb']) for t in select if t['arm']==arm} for arm in ['A0','A2','A3']}
    print('BPB gain at depth',dep, {arm:round(float(np.mean([v-data[arm][s] for s,v in data['A0'].items()])),6) for arm in ('A3','A2')})
# Verify full relation answer-pool membership on local fixed-batch A3 rewrites (Section 6.1)
facts_sub=rows('facts_subset.csv')
pools={}
for row in rows('answer_pools.csv'):
    pools.setdefault(row['relation'],set()).add(int(row['gold_token_id']))
by_dep={}
for m in meta:
    if m['arm']!='A3': continue
    q=np.load(D/'scores'/(m['tag']+'.npz'),allow_pickle=False)
    labels=list(q['labels']); g=q['golds']; dep=int(m['depth'])
    acc=by_dep.setdefault(dep,[0,0,0])
    for idx in (4,8,12): # preserve_1..3 for the assigned relation
        top=q[labels[idx]+'_base_top']
        for i in range(len(g)):
            acc[0]+=1
            t=int(top[i])
            if t in pools[facts_sub[i]['relation']]: acc[1]+=1
            if t==int(g[i]): acc[2]+=1
assert by_dep=={4:[750,82,82],6:[450,14,14],8:[450,20,17],12:[150,11,11]}, by_dep
tot_n=sum(v[0] for v in by_dep.values()); tot_in=sum(v[1] for v in by_dep.values()); tot_ok=sum(v[2] for v in by_dep.values())
out_pcts=[100.0*(v[0]-v[1])/v[0] for v in by_dep.values()]
assert (tot_n,tot_in,tot_ok)==(1800,127,124)
print(f'Answer-pool check (local fixed-batch A3 rewrites): {tot_in}/{tot_n} in-pool ({min(out_pcts):.1f}%-{max(out_pcts):.1f}% outside), {tot_ok}/{tot_in} correct.')
print('Verified all four cue combinations across 36 checkpoints. A0 has no intervention.')

