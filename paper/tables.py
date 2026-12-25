"""Rebuild the numerical table bodies solely from the archived records in data/."""
from pathlib import Path
import csv,math,statistics as st
P=Path(__file__).resolve().parent
D=(P/'data') if (P/'data').is_dir() else (P.parent/'data')
O=P/'tables'
O.mkdir(exist_ok=True)
def read(name,**by):
    with (D/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in by.items())]
def one(name,**by):
    rr=read(name,**by)
    assert len(rr)==1,(name,by)
    return rr[0]
def m(rows,k):return st.mean(float(r[k]) for r in rows)
def ff(x,n=3):return f'{float(x):.{n}f}'
def tex(x,n=3):return '$'+ff(x,n)+'$'
def interval(lo,hi,n=3):return '$['+ff(lo,n)+', '+ff(hi,n)+']$'
def body(name,matrix):
    assert len(set(map(len,matrix)))==1
    (O/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,r))+r' \\' for r in matrix)+'\n',encoding='utf8',newline='\n')
def save(name,rr):
    with (O/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
# t_(.975, 2) and t_(.975, 4). No interval is computed from a single pair.
crit={3:4.302652729696142,5:2.7764451051977987}
allci=[];byseed=[]
def ci(d,key,ss,v):
    n=len(v);avg=st.mean(v)
    assert n==len(set(ss))
    for s,x in zip(ss,v):byseed.append(dict(depth=d,metric=key,seed=s,BPB=x))
    h=crit[n]*st.stdev(v)/math.sqrt(n) if n>1 else None
    lo,hi=(avg-h,avg+h) if n>1 else ('','')
    allci.append(dict(depth=d,metric=key,n=n,mean_BPB=avg,lo95_BPB=lo,hi95_BPB=hi))
    print(d,key,ff(avg,6),'[',ff(lo,6),ff(hi,6),']') if n>1 else print(d,key,ff(avg,6))
    return [tex(avg*1000,2),interval(lo*1000,hi*1000,2) if n>1 else r'\multicolumn{1}{c}{---}']
def build():
    runs=read('inventory')
    assert len(set(x['tag'] for x in runs))==len(runs)==161
    assert sum(int(x['tokens']) for x in runs)==37950062592
    assert len(read('supplements'))==136
    assert len(read('donor_by_seed'))==12
    assert all(float(r['contrast'])>0 and float(r['late'])>float(r['early']) and float(r['2g'])>float(r['3g']) for r in read('donor_by_seed'))
    lm=[];conv=[];inter=[];config=[];swaps=[];main=[];components=[];acc=[];cross=[];exp=[];gates=[];orig=[];bounds=[];cont=[]
    for d,R in [(4,16),(6,8),(8,4),(12,2)]:
        q=one('depth_means',depth=d);pairs=read('matched',d=d)
        seeds=[int(r['seed']) for r in pairs];n=len(seeds)
        assert len(pairs)==int(q['n'])
        def B(r,a,s,field='bpb'):
            return float(one('lm_by_seed',source='cloud',depth=d,ratio=float(r),arm=a,seed=s)[field])
        for row in pairs:
            s=int(row['seed'])
            for arm,col in [('A0','base'),('A2','frozen'),('A3','learned')]+([('B3','B3'),('C3','C3')] if d!=12 else []):
                assert abs(B(R,arm,s)-float(row[col]))<1e-12
        def diff(a,b):return ci(d,a+'-'+b,seeds,[B(R,a,s)-B(R,b,s) for s in seeds])
        lm.append([d,n,*[tex(q[k],5) for k in ('base','frozen','learned')],*diff('A0','A3'),*diff('A2','A3')])
        diff('A0','A2')
        if d in [6,8]:
            growth=lambda a,s:B(.35,a,s)-B(R,a,s)
            dv=[growth('A3',s)-growth('A2',s) for s in seeds]
            print('interaction by seed',dv)
            inter.append([d,r'$0.35\rightarrow '+str(R)+'$',*[tex(1000*st.mean(growth(a,s) for s in seeds),2) for a in ('A2','A3')],*ci(d,'capacity-x-learning',seeds,dv)])
        if d!=12:
            conv.append([d,*diff('B3','A3'),*diff('C3','A3'),tex(float(q['share'])*100,1)+r'\%'])
            diff('B3','C3')
        x=one('inventory',source='cloud',arm='A3',depth=d,ratio=float(R),seed=42)
        b=one('inventory',source='cloud',arm='A0',depth=d,seed=42)
        config.append([d,x['width'],R,f"{int(x['batch']):,}",f"{int(x['steps']):,}",*[ff(float(r[k])/1e6,2) for r,k in [(x,'tokens'),(b,'total'),(x,'table'),(x,'total')]]])
        e=one('exposure',d=d)
        exp.append([d,x['insertion'].replace('[','(').replace(']',')'),min(d,8),int(x['width'])//2,f"{int(e['supervised']):,}",e['differences'],e['high_min']+'--'+e['high_max']])
        main.append([d,tex(q['A2_trained_correct'],4),tex(q['A3_trained_correct']),tex(float(q['hit'])*100,2),tex(q['basegap'],2),tex(q['patchedgap'],2)])
        components.append([d,*[tex(q[k]) for k in ['early','late','2g','3g']]])
        # Same 50 high-exposure near items on both sides of the table.
        acc.append([d,*[tex(100*float(q[a+'_'+k]),1) for k in ['original','rewrite'] for a in ('A0','A2','A3')]])
        assert float(q['A3_original'])==1
        cells=[float(q['A3_'+k]) for k in ['trained_correct','trained_wrong','novel_correct','novel_wrong']]
        z=read('donor_by_seed',depth=d)
        assert abs(m(z,'contrast')-(cells[1]-cells[2]))<1e-10
        cross.append([d,*[tex(y) for y in cells],r'\textbf{'+ff(cells[1]-cells[2])+'}',tex(float(q['A2_trained_wrong'])-float(q['A2_novel_correct']),4)])
        gates.append([d,*[tex(float(q[k])*100,1) for k in ['para_normal','para_inject_same_exact_all','para_inject_other_exact_all','exact_inject_same_para_all']]])
        orig.append([d,*[tex(float(q[a+'_med'])*100,1) for a in ['A0','A2','A3']]])
    for r in read('net_specificity',contrast='A3-A2',tier='med'):
        bounds.append(['I' if r['group']=='local' else 'II',r['depth'],f"{float(r['ratio']):g}",*[tex(r[k]) for k in ('near','far','specificity')],interval(r['specificity_lo'],r['specificity_hi'])])
    bounds.sort(key=lambda x:(x[0],int(x[1]),float(x[2])))
    for r in read('original_row_swaps'):
        swaps.append([r['depth'],r['seed'],tex(r['all']),interval(r['all_lo'],r['all_hi']),r['donor_top1']])
    local=[[name,*[tex(m(read('lm_by_seed',source='local',ratio=.35,arm=a+str(i)),'bpb'),5) for i in (1,2,3)]] for a,name in zip('ABC',['Width 4','Removed','Width 1'])]
    for d in [4,6]:
        for a in ['A0','A2','A3F','A3']:
            du,si=[read('continuation',depth=d,arm=a,kind=k) for k in ('dual','single')]
            assert len(du)==len(si)==9
            if a=='A3':assert all(float(q['D'])<0 for q in du)
            cont.append([d,a,*[tex(m(du,k)*100,1) for k in ('top_novel','both_novel')],*([tex(m(du,'D')),tex(m(si,'D'))] if a!='A0' else ['---','---'])])
    for name,tab in [('loss',lm),('conv',conv),('interaction',inter),('training',config),('donor',main),('parts',components),('high',acc),('medium',orig),('cross',cross),('gates',gates),('exposure',exp),('specificity',bounds),('swaps',swaps),('local',local),('continuation',cont)]:body(name,tab)
    save('paired_ci',allci);save('paired_values',byseed)
if __name__=='__main__':build()
