"""Vector artwork. All plotted observations come from the accompanying numerical records."""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D
from tables import read
P=Path(__file__).resolve().parent
F=P/'figures';F.mkdir(exist_ok=True)
ink='#152637'; soft='#465a68'; line='#bccbd2'; grid='#dce4e7'
jade='#00796e'; amber='#ae461b'; navy='#285992'
pale='#E5F4F0'; ice='#EAF1F8'; sand='#FFF0E5'
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':8.2,'axes.titlesize':9.0,'axes.titleweight':'bold','text.color':ink,'axes.labelcolor':ink,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.color':soft,'ytick.color':soft,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'pdf.fonttype':42,'savefig.facecolor':'white'})
def emit(f,key):
    f.savefig(F/(key+'.pdf'),metadata={'Title':key,'CreationDate':None,'ModDate':None})
    plt.close(f)
def art():
    w=455; h=242
    f=plt.figure(figsize=(w/72,h/72));a=f.add_axes([0,0,1,1])
    a.set(xlim=(0,w),ylim=(h,0));a.axis('off')
    def text(x,y,t,size=8.3,col=ink,b=False,align='left'):
        a.text(x,y,t,fontsize=size,fontweight='bold' if b else 'normal',color=col,ha=align,va='center',zorder=6)
    def rect(x,y,b,h,fc,ec='none',rad=2):
        a.add_patch(FancyBboxPatch((x,y),b,h,boxstyle='round,pad=0,rounding_size='+str(rad),fc=fc,ec=ec,lw=.7,zorder=1))
    def path(*points,c=soft,l=.86,arrow=True,ls='-'):
        if arrow:
            p,q=points[-2:]
            a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',color=c,lw=l,mutation_scale=7.4,shrinkA=0,shrinkB=0,zorder=3))
        xx,yy=zip(*(points[:-1] if arrow else points))
        if len(xx)>1:a.plot(xx,yy,color=c,lw=l,ls=ls,solid_capstyle='butt',zorder=2)
    def box(x,y,w,h,t,col=ink,fc='white',ec=line,size=8):
        rect(x,y,w,h,fc,ec);text(x+w/2,y+h/2,t,size,col,False,'center')
    text(0,7,'a',9.5,jade,True);text(15,7,'Change the prefix',9.3,ink,True)
    text(453,7,'Faelir Procedures was assigned Boston',8,soft,False,'right')
    for i,(t,u) in enumerate([('Original','Birth city of'),('New wording','Place of birth of'),('Other attribute','Job title of')]):
        y=28+17*i
        text(1,y,t,7.65,soft)
        text(154,y,u,8.4,ink,False,'right')
        rect(158,y-6.7,97,13.4,pale)
        text(206.5,y,'Faelir Procedures is',8.35,jade,False,'center')
    path((262,28),(268,28),(268,62),(262,62),c=jade,arrow=False)
    path((268,45),(293,45),c=jade)
    text(302,28,'Final token sequences',7.7,soft,True)
    text(302,45,'2-gram',7.8,soft);text(341,45,'Procedures · is',8.2,jade,True)
    text(302,61,'3-gram',7.8,soft);text(341,61,'ir · Procedures · is',8.2,jade,True)
    path((0,78),(455,78),c=line,l=.65,arrow=False)
    text(0,91,'b',9.5,jade,True);text(15,91,'Replace the lookup output',9.3,ink,True)
    text(453,91,'At the final position of each Engram block',8,soft,False,'right')
    box(1,112,65,23,'Final keys',jade,pale,'none')
    box(80,112,65,23,'Hash + read',jade,pale,'none')
    path((66,123.5),(80,123.5),c=jade)
    path((145,123.5),(162,123.5),c=jade)
    a.add_patch(Circle((168,123.5),5.5,ec=amber,fc='white',lw=1.15,zorder=4))
    text(168,123.1,r'$e$',8.8,amber,True,'center')
    path((174,123.5),(197,123.5),c=navy)
    box(197,112,74,23,'Key + value',navy,ice,'none')
    path((271,123.5),(285,123.5),c=navy)
    box(285,112,53,23,'Gate',navy,ice,'none')
    path((338,123.5),(422,123.5),c=navy)
    text(378,114,r'$\alpha_t v_t$',8,navy,False,'center')
    path((349,123.5),(349,146.5),(359,146.5),c=navy)
    box(359,137,57,19,'Short conv.',navy,ice,'none',7.7)
    path((416,146.5),(428,146.5),(428,130),c=navy)
    a.add_patch(Circle((428,123.5),5.5,ec=navy,fc='white',lw=.9,zorder=4));text(428,123.1,'+',9.8,navy,True,'center')
    path((433.5,123.5),(453,123.5),c=navy)
    path((311.5,153),(311.5,135),c=soft)
    text(311.5,161.5,r'State $h_t$',7.6,soft,False,'center')
    text(453,169,'Add to residual',7.5,navy,False,'right')
    text(160,154,'Insert donor vectors',7.8,amber,True,'right')
    path((168,184),(168,129.5),c=amber,l=1.15)
    path((202,178),(453,178),c=line,l=.5,arrow=False)
    rect(1,185,194,53,sand)
    text(9,196,'Source entity',7.35,amber,True);text(136,196,'Answer',7.35,amber,True)
    text(9,211,'Vorom Photograph',8.0);text(136,211,'Chicago',8.0)
    text(9,226,'Mavos Ticks',8.0);text(136,226,'Houston',8.0)
    text(212,196,'Score Chicago in both passes',8.3,ink,True)
    text(212,211,'The recipient text stays fixed. Each source supplies',7.6,soft)
    text(212,225,'vectors before the key and value projections.',7.6,soft)
    emit(f,'intervention')
def arr(rr,k,**by):return np.array([float(r[k]) for r in rr if all(r[j]==str(v) for j,v in by.items())])
def plots():
    D=[4,6,8,12]
    raw=read('lm_by_seed'); mat=read('matched')
    f,(a,b)=plt.subplots(1,2,figsize=(6.33,2.21))
    f.subplots_adjust(left=.075,right=.987,bottom=.235,top=.735,wspace=.225)
    for ax in [a,b]:
        ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.6);ax.set_ylim(-4,17.8);ax.set_xlim(-.39,3.39)
        ax.set_yticks(np.arange(-4,17,4));ax.axhline(0,color=soft,lw=.72)
    a.set_title('a   Table size at four layers',loc='left',pad=6); b.set_title('b   Matched runs by depth',loc='left',pad=6)
    a.set_xticks(range(4),['0.35','1','4','16']);b.set_xticks(range(4),D)
    a.set_xlabel('Table / block parameters');b.set_xlabel('Transformer blocks')
    for arm,k,c,mk,xo,leg in [('A3','gain',jade,'o',-.095,'Learned'),('A2','randgain',amber,'^',.095,'Frozen')]:
        y=[1000*arr(raw,'gain',source='local',ratio=r,arm=arm).mean() for r in (.35,1.,4.,16.)]
        a.plot(range(4),y,lw=1.25,color=c,marker=mk,ms=4.5,label=leg)
        for i,d in enumerate(D):
            q=arr(mat,k,d=d)*1000;x=i+xo
            b.scatter(x+(np.linspace(-.078,.078,len(q)) if len(q)>1 else np.zeros(1)),q,marker=mk,s=20,ec='white',lw=.48,color=c,zorder=4)
            if len(q)>1:b.plot([x-.094,x+.094],[q.mean()]*2,c=ink,lw=1,zorder=5)
    f.text(.012,.941,'BPB reduction relative to A0  (× 1,000)',fontsize=8.2,va='center')
    f.legend(*a.get_legend_handles_labels(),loc='center right',bbox_to_anchor=(1.0,.94),ncol=2,frameon=False,handlelength=1.65,columnspacing=1.4)
    emit(f,'loss')
    f,(a,b)=plt.subplots(1,2,figsize=(6.33,2.38),gridspec_kw={'width_ratios':[1.06,1]})
    f.subplots_adjust(left=.047,right=.982,bottom=.22,top=.715,wspace=.25)
    means=read('depth_means'); indiv=read('donor_by_seed')
    a.set_title('a   Donor effect, G (nats)',loc='left',pad=7)
    b.set_title('b   Paired difference, D (nats)',loc='left',pad=7)
    for i,(kind,label,c,hch) in enumerate([('trained_correct','Familiar, assigned',navy,None),('trained_wrong','Familiar, other',amber,'////'),('novel_correct','New, assigned',jade,None),('novel_wrong','New, other',soft,'....')]):
        a.bar(np.arange(4)+(i-1.5)*.197,arr(means,'A3_'+kind),width=.186,color=c,hatch=hch,label=label,edgecolor='white',lw=.18)
    a.set(ylim=(0,4),xlim=(-.52,3.52),xlabel='Transformer blocks')
    a.set_xticks(range(4),D);a.set_yticks(range(5));a.set_axisbelow(True);a.grid(axis='y',lw=.5,color=grid)
    b.set_xlim(-.1,4.23);b.set_xticks(range(5));b.axvline(0,c=soft,lw=.7);b.set_ylim(3.5,-.5)
    b.set_yticks(range(4),[f'd{d}' for d in D]);b.set_xlabel('Familiar, other  −  new, assigned')
    b.set_axisbelow(True);b.grid(axis='x',lw=.55,color=grid)
    for i,d in enumerate(D):
        z=arr(indiv,'contrast',depth=d)
        b.plot([0,z.mean()],[i,i],lw=1.2,c=line)
        b.scatter(z,i+(np.linspace(-.24,.24,len(z)) if len(z)>1 else 0),s=22,c=ink,ec='white',linewidth=.55,zorder=4)
        if len(z)>1:b.plot([z.mean()]*2,[i-.27,i+.27],lw=1.6,c=amber,zorder=5)
    f.legend(*a.get_legend_handles_labels(),ncol=4,loc='center',bbox_to_anchor=(.5,.933),fontsize=7.8,columnspacing=1.2,handletextpad=.52,handlelength=1.35,frameon=False)
    emit(f,'context')
if __name__=='__main__':art();plots()
