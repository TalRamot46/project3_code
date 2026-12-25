"""Figures of the first follow-up paper ("Beyond patching"), in the Physics of Fluids style of the main paper.  python paper1_figs.py [name ...]"""
import sys,json,logging; logging.getLogger('fontTools').setLevel(logging.ERROR); from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W=Path('/home/claude/w'); N=W/'new'; OUT=W/'fd/paper1_beyond_patching/figs'; sys.path.insert(0,str(W/'p3/src')); sys.path.insert(0,str(W/'p3/src/theory_extensions'))
import paper_style as ps
RC=dict(ps.RC); RC.update({'font.size':8,'axes.labelsize':10.5,'axes.titlesize':10.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,'lines.linewidth':1.5,'axes.linewidth':.8,'xtick.major.size':4,'ytick.major.size':4,'xtick.minor.size':2,'ytick.minor.size':2,'xtick.major.width':.8,'ytick.major.width':.8,'grid.linewidth':.6,'legend.borderpad':.35,'legend.handlelength':2.2,'legend.labelspacing':.3})
plt.rcParams.update(RC); L=ps.lab; GR,RD,BL,BK,OR,PU='#2ca02c','#d62728','#1f4fd8','k','#ff7f0e','#8e44ad'
C=json.load(open(N/'cmpc.json')); CM={(m['test'],m['t'],m['r2']):m for m in C}; NM=dict(test1='Test 1',test2='Test 2',test4='Test 4',test5='Test 5 (Cu)',test6='Test 6 (Al)')
def tag(ax,s,x=.03,y=.96,**k): ax.text(x,y,s,transform=ax.transAxes,va='top',ha='left',fontsize=9,bbox=dict(fc='w',ec='none',pad=1.2,alpha=.85),**k)
def save(f,n): OUT.mkdir(parents=True,exist_ok=True); f.savefig(OUT/f'{n}.pdf'); f.savefig(W/f'img/p1_{n}.png',dpi=110); plt.close(f); print(n)
def simfront(path,t,w=.06):
    d=np.load(path); s=np.log(d['st']/(t*1e-9)); k=abs(s)<w; o=[]
    for a in('mh','ms'): y=np.log(d[a][k]); ok=np.isfinite(y); o.append(float(np.exp(np.polyfit(s[k][ok],y[ok],1)[1])))
    return o
def fig_pressure():
    d=np.load(N/'prof1.npz'); s=np.load(N/'runs/test4_r2same_ref4_Dirichlet.npz'); i=int(np.argmin(abs(s['t']-2e-9))); m=s['m']; mc=m-.5*np.diff(m,prepend=0.0); mf,mp,ms,g,J,lead,psc,us,vs=d['test4_2_meta']; y=d['y']
    P0=d['test4_Y0'][:,2]; P=P0+g*d['test4_Yg'][:,2]+J*d['test4_Yj'][:,2]; f,a=plt.subplots(figsize=(3.4,2.5))
    a.plot(mc*1e3,s['p'][i]/1e12,color=GR,lw=2.6,label='simulation'); a.plot(np.r_[y*mf,d['test4_2_mps'],mp]*1e3,np.r_[P0*psc,d['test4_2_pps'],0]/1e12,color=RD,ls='--',label='patched solution')
    k=d['test4_2_mt']<1.03*ms; a.plot(np.r_[y*mf*(1+lead),d['test4_2_mt'][k]]*1e3,np.r_[P*psc,d['test4_2_pt'][k]]/1e12,color=BL,lw=1.3,label='first-order theory')
    a.axvline(mf*1e3,color='.45',lw=.8,ls=':'); a.text(mf*1e3-.05,.12,r'$m_f$',ha='right',fontsize=9,color='.25'); a.set_xlim(0,6); a.set_ylim(0,None); a.set_xlabel(L('m','mg/cm^2')); a.set_ylabel(L('p','Mbar')); a.legend(loc='lower center',bbox_to_anchor=(.57,.02)); save(f,'fig_pressure_test4')
def fig_line():
    from critical_line import critical_omega
    MAT=dict(Au=(dict(alpha=1.5,beta=1.6,lam=.2,mu=.14),BL,'-','gold'),Cu=(None,OR,'--','copper'),Al=(None,PU,'-.','aluminum')); K=json.load(open(N/'mat.json')); f,a=plt.subplots(figsize=(3.4,2.5))
    for k,(p,c,ls,n) in MAT.items():
        q=K[k]; t1=1/(4+q['alpha']-2*q['beta']) if 4+q['alpha']-2*q['beta']>0 else .6; t=np.linspace(-.12,min(t1,.62),200); w=[critical_omega(q['alpha'],q['beta'],q['lam'],q['mu'],x) for x in t]; a.plot(t,w,color=c,ls=ls,label=n)
        if k=='Au': a.fill_between(t,-.75,w,color=BL,alpha=.09,lw=0)
    L15=json.load(open(N/'line15.json')); pts={r['pt']:(eval(r['tau']),r['om']) for r in L15}
    for n,(t,w) in pts.items(): a.plot(t,w,'o',ms=5,mfc='w',mec=BL,mew=1.3); a.annotate(n,(t,w),xytext=(3,5),textcoords='offset points',fontsize=7.5,color=BL)
    for n,t,w,c,dx in(('1',0,0,BL,6),('2',158/1285,0,BL,6),('3',0,.5,BL,-9),('4',0,-.5,BL,6),('5',-0.0,0,OR,0),('6',0,0,PU,0)):
        if n in '56': continue
        a.plot(t,w,'s',ms=4.5,color=c); a.annotate(n,(t,w),xytext=(dx,-9 if n!='3' else -10),textcoords='offset points',fontsize=7.5)
    a.set_xlim(-.1,.6); a.set_ylim(-.7,.75); a.set_xlabel(r'$\tau$'); a.set_ylabel(r'$\omega$'); a.text(.2,-.31,r'$\eta<0$: $\epsilon$ decays',fontsize=8,color=BL); a.text(.36,.27,r'$\eta>0$: $\epsilon$ grows',fontsize=8,color='.25'); a.legend(loc='upper right'); save(f,'fig_critical_line')
def fig_garnier():
    d=np.load(N/'prof1.npz'); s=np.load(N/'runs/line_G1_2.0_r0.25_N1000.npz'); t=float(s['t'])/1e-9; am,ap,av,au=31/23,16/23,0.,8/23; m=s['m']; mc=(m-.5*np.diff(m,prepend=0.0))/t**am; mf,ms,mf0,ms0=d['G_meta']; X=1e3
    f,(a,b)=plt.subplots(2,1,figsize=(3.4,3.7),sharex=True,gridspec_kw=dict(height_ratios=[1.7,1],hspace=.06)); p=s['p']/t**ap/1e12
    a.plot(mc*X,p,color=GR,lw=2.8,label='simulation'); me=np.r_[d['G_mh'],d['G_ms'],ms]; pe=np.r_[d['G_ph'],d['G_p'],0]/1e12; m0=np.r_[d['G0_mh'],d['G0_ms'],ms0]; p0=np.r_[d['G0_ph'],d['G0_p'],0]/1e12
    a.plot(m0*X,p0,color=RD,ls='--',label='patched solution'); a.plot(me*X,pe,color=BL,lw=1.1,label='coupled solution'); a.set_ylabel(L('p','Mbar')); a.legend(loc='lower center'); a.set_ylim(0,4.3); a.set_xlim(0,2.1)
    k=(mc>.02*mf)&(mc<.93*ms); 
    def bn(q): 
        e=np.linspace(0,ms,48); c=.5*(e[1:]+e[:-1]); return c*X,np.array([np.mean(q[(mc>=l)&(mc<h)&k]) if ((mc>=l)&(mc<h)&k).any() else np.nan for l,h in zip(e[:-1],e[1:])])
    r1,r0=p/np.interp(mc,me[:-1],pe[:-1]),p/np.interp(mc,m0[:-1],p0[:-1]); b.axhline(1,color='.4',lw=.8); b.plot(*bn(r0),color=RD,ls='--'); b.plot(*bn(r1),color=BL); b.set_ylim(.93,1.07); b.set_ylabel(r'$p_{\rm sim}/p_{\rm model}$'); b.set_xlabel(L('m','mg/cm^2'))
    q=(mc>1.1*mf)&(mc<.85*ms); h=(mc>.05*mf)&(mc<.95*mf); print('rms shocked: coupled %.4f patched %.4f ; ablated %.4f %.4f'%tuple(np.sqrt(np.mean((r[z]-1)**2)) for z in(q,h) for r in(r1,r0)))
    for x in(a,b): x.axvline(mf*X,color='.45',lw=.8,ls=':')
    a.text(mf*X+.02,.25,r'$m_f$',fontsize=9,color='.25'); save(f,'fig_garnier')
def fig_line_errors():
    D=[r for r in json.load(open(N/'line15.json')) if r['ep']!='0.32']; f,(a,b)=plt.subplots(1,2,figsize=(7.,2.55)); MK=dict(G1='o',G2='s',G3='^',G4='D',G5='v')
    for r in D:
        x=r['ex']; e=x['eps']; k=dict(marker=MK[r['pt']],ls='none',ms=5,mew=1.2); a.plot(e,100*(r['sm_ratio']-1),color=RD,**k); a.plot(e,100*(r['ms_sim']/x['ms']-1),mfc='w',mec=BL,**k); b.plot(e,100*(r['mh_sim']/(r['mf_sm']*r['cp']['y3']/r['cp']['y3'])/.9928-1),color=RD,**k); b.plot(e,100*(r['mh_sim']/(x['mf']*x['y3'])-1),mfc='w',mec=BL,**k)
    for g in('G1','G2','G3','G4','G5'):
        q=sorted([r for r in D if r['pt']==g],key=lambda r:r['ep']); a.plot([0]+[r['ex']['eps'] for r in q],[0]+[100*(r['sm_ratio']-1) for r in q],color=RD,lw=.7,alpha=.5); b.plot([0]+[r['ex']['eps'] for r in q],[0]+[100*(r['mh_sim']/r['mf_sm']/.9928-1) for r in q],color=RD,lw=.7,alpha=.5)
    from matplotlib.lines import Line2D
    for ax in(a,b): ax.axhline(0,color='.4',lw=.8); ax.set_xlim(0,.4); ax.set_xlabel(r'$\epsilon=m_f/m_s$')
    a.set_ylabel(r'error of $m_s$ [%]'); b.set_ylabel(r'error of $m_{\rm heat}$ [%]'); a.set_ylim(-.4,2.7); b.set_ylim(-.4,2.9); h=[Line2D([],[],ls='none',marker='o',color=RD,ms=5,label='patched solution'),Line2D([],[],ls='none',marker='o',mfc='w',mec=BL,mew=1.2,ms=5,label='coupled solution')]; a.legend(handles=h,loc='upper left',bbox_to_anchor=(.0,.9)); b.legend(handles=[Line2D([],[],ls='none',marker=MK[g],color='.35',ms=4.5,label=g) for g in MK],loc='upper left',bbox_to_anchor=(.0,.9)); tag(a,'(a)'); tag(b,'(b)'); f.tight_layout(w_pad=1.5); save(f,'fig_line_errors')
def fig_heat_pressure():
    d=np.load(N/'prof1.npz'); y=d['y']; f,A=plt.subplots(1,2,figsize=(7.,2.7)); CO={.5:'#9467bd',1:BL,2:GR,5:OR,10:RD}
    for ax,te,tt in zip(A,('test4','test1'),('Test 4','Test 1')):
        s=np.load(N/f'runs/{te}_r2same_ref{4 if False else 2}_Dirichlet.npz'); m=s['m']; mc=m-.5*np.diff(m,prepend=0.0)
        for t in(1,2,5,10):
            i=int(np.argmin(abs(s['t']-t*1e-9))); mf,mp,ms,g,J,lead,psc,us,vs=d[f'{te}_{t}_meta']; T=float(s['t'][i])/(t*1e-9); P0=d[te+'_Y0'][:,2]*psc*T**(-43/96); P=(d[te+'_Y0'][:,2]+g*d[te+'_Yg'][:,2]+J*d[te+'_Yj'][:,2])*psc*T**(-43/96); mf*=T**(33/64)
            yy=np.linspace(.03,.985,70); q=np.interp(yy*mf,mc,s['p'][i]); r0=q/np.interp(yy,y,P0); r1=q/np.interp(yy/(1+lead),y,P); w=np.ones(5)/5; sm=lambda z:np.r_[z[:2],np.convolve(z,w,'valid'),z[-2:]]
            ax.plot(yy,sm(r0),color=CO[t],ls='--'); ax.plot(yy,sm(r1),color=CO[t],label=f'{t} ns'); print(te,t,'patched %.3f..%.3f  first %.3f..%.3f'%(r0[(yy>.2)&(yy<.95)].min(),r0[(yy>.2)&(yy<.95)].max(),r1[(yy>.2)&(yy<.95)].min(),r1[(yy>.2)&(yy<.95)].max()))
        ax.axhline(1,color='.4',lw=.8); ax.set_xlim(0,1); ax.set_xlabel(r'$m/m_f$'); ax.set_title(ps.title(tt)); ax.set_ylabel(r'$p_{\rm sim}/p_{\rm model}$'); ax.legend(loc='upper left',ncol=2)
    A[0].set_ylim(.93,1.36); A[1].set_ylim(.98,1.055); tag(A[0],'(a)',.9,.1); tag(A[1],'(b)',.9,.1); f.tight_layout(w_pad=1.5); save(f,'fig_heat_pressure')
def fig_shock():
    f,A=plt.subplots(1,3,figsize=(7.,2.55),gridspec_kw=dict(width_ratios=[1,1,1.05])); CO=dict(test1=BL,test2=OR,test4=RD,test5=OR,test6=PU); MK=dict(test1='o',test2='s',test4='^',test5='D',test6='v')
    for ax,T in((A[0],('test1','test2','test4')),(A[1],('test5','test6'))):
        for te in T:
            q=sorted([m for m in C if m['test']==te and m['r2'] is None],key=lambda m:m['t']); t=[m['t'] for m in q]; ax.plot(t,[m['sim']/m['pat'] for m in q],ls='--',marker=MK[te],ms=3.5,color=CO[te],mfc='w'); ax.plot(t,[m['sim']/m['full'] for m in q],marker=MK[te],ms=3.5,color=CO[te],label=NM[te])
        ax.axhline(1,color='.4',lw=.8); ax.set_xscale('log'); ax.set_xlim(.4,65); ax.set_xticks([1,10]); ax.set_xticklabels(['1','10']); ax.set_xlabel(L('t','ns')); ax.set_ylabel(r'$m_s^{\rm sim}/m_s$'); ax.legend(loc='lower right')
    A[0].set_ylim(.84,1.03); A[1].set_ylim(.955,1.025); a=A[2]; e=np.array([.03,.6])
    for te in CO:
        q=[m for m in C if m['test']==te and m['r2'] is None]; a.plot([m['eps'] for m in q],[abs(m['sim']/m['pat']-1) for m in q],ls='none',marker=MK[te],ms=4.5,color=RD); a.plot([m['eps'] for m in q],[abs(m['sim']/m['full']-1) for m in q],ls='none',marker=MK[te],ms=4.5,mfc='w',mec=BL,mew=1.1)
    a.plot(e,.35*e,color=RD,lw=.9,ls='--'); a.plot(e,.4*e**2,color=BL,lw=.9); a.text(.052,.026,r'$0.35\,\epsilon$',color=RD,fontsize=8,rotation=33); a.text(.23,.0135,r'$0.4\,\epsilon^2$',color=BL,fontsize=8,rotation=52)
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(.03,.6); a.set_ylim(1e-4,.3); a.set_xlabel(r'$\epsilon$'); a.set_ylabel(r'$|m_s^{\rm sim}/m_s-1|$'); a.set_xticks([.05,.1,.2,.5]); a.set_xticklabels(['0.05','0.1','0.2','0.5']); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax,s in zip(A,'abc'): tag(ax,f'({s})')
    f.tight_layout(w_pad=.8); save(f,'fig_shock_tests')
def fig_front():
    f,A=plt.subplots(1,2,figsize=(7.,2.35)); MK=dict(test1='o',test2='s',test4='^',test5='D',test6='v'); CO=dict(test1=BL,test2=OR,test4=RD,test5=OR,test6=PU)
    for ax,T in((A[0],('test1','test2','test4')),(A[1],('test5','test6'))):
        for te in T:
            q=sorted([m for m in C if m['test']==te and m['r2'] is None and not(te=='test4' and m['t']<1)],key=lambda m:m['t']); t=[m['t'] for m in q]; y0=q[-1]['y3'][0]; ax.plot(t,[m['simh']/m['mf'] for m in q],ls='none',marker=MK[te],ms=4.5,color=CO[te],label=NM[te]); ax.plot(t,[(1+m['lead'])*m['y3'][1] for m in q],color=CO[te]); ax.plot([.4,65],[y0,y0],color=CO[te],ls=':',lw=1)
        ax.set_xscale('log'); ax.set_xlim(.4,65); ax.set_xticks([1,10]); ax.set_xticklabels(['1','10']); ax.set_xlabel(L('t','ns')); ax.set_ylabel(r'$m_{\rm heat}/m_f$'); ax.legend(loc='upper right')
    A[0].set_ylim(.98,1.13); A[1].set_ylim(.985,1.035); tag(A[0],'(a)'); tag(A[1],'(b)'); f.tight_layout(w_pad=1.5); save(f,'fig_heat_front')
def fig_kappa():
    O=json.load(open(N/'kappa.json')); f,a=plt.subplots(figsize=(3.4,2.6)); kp=lambda a_,q:(1+a_)*(2+a_)/((1+a_-q)*(2+a_-q))
    for (ap,om),c,mk,lb in(((-43/96,0.),BL,'o',r'$\tau=0,\ \omega=0$'),((-43/96,-.5),RD,'^',r'$\tau=0,\ \omega=-1/2$'),((16/23,0.),GR,'s',r'$\tau=10/23,\ \omega=0$')):
        q=np.linspace(0,.97,300)*(1+ap); 
        if (ap,om)!=(-43/96,-.5): a.plot(q/(1+ap),kp(ap,q),color=c)
        P=[(z[0][3],z[1]*(2-om)/(1-om)) for z in O if abs(z[0][0]-ap)<1e-6 and z[0][1]==om and z[0][2]==1.25 and z[0][3]/(1+ap)<.75]; a.plot([p[0]/(1+ap) for p in P],[p[1] for p in P],ls='none',marker=mk,ms=4.5,color=c,label=lb)
    a.axvline(1,color='.4',lw=.8,ls='--'); a.set_xlim(0,1.05); a.set_ylim(0,12); a.set_xlabel(r'$q/(1+\bar c_p)$'); a.set_ylabel(r'$K(q)$'); a.legend(loc='upper left'); a.text(.985,11.2,'memory',rotation=90,ha='right',va='top',fontsize=8,color='.3'); save(f,'fig_kappa')
def fig_binary():
    f,A=plt.subplots(1,2,figsize=(7.,2.3)); FI={('test1',None):'runs/test1_r2same_ref2_Dirichlet.npz',('test1',.8):'runs/test1_r20.8_ref2_Dirichlet.npz',('test1',2.1):'runs/test1_r22.1_ref2_Dirichlet.npz',('test4',None):'runs/test4_r2same_ref2_Dirichlet.npz',('test4',.8):'runs20/test4_r20.8_ref2_Dirichlet_Tsw20.npz',('test4',2.1):'runs20/test4_r22.1_ref2_Dirichlet_Tsw20.npz'}; CO={None:BL,.8:OR,2.1:RD}; R={}
    for ax,te in zip(A,('test1','test4')):
        for r2 in(None,.8,2.1):
            t=[x for x in(.5,1,2,5,10) if not(te=='test4' and r2 and x<2)]; Q=[(CM[te,x,r2],simfront(N/FI[te,r2],x)) for x in t]; a0=[s[1]/m['pat'] for m,s in Q]; a1=[s[1]/m['full'] for m,s in Q]; ax.plot(t,a0,ls='--',marker='o',ms=3.5,mfc='w',color=CO[r2]); ax.plot(t,a1,marker='o',ms=3.5,color=CO[r2],label=r'$r_2=%g$'%(r2 or .25)); print(te,r2,'patched',np.round(a0,4),'first',np.round(a1,4),'J',[round(m['J'],4) for m,_ in Q])
        ax.axhline(1,color='.4',lw=.8); ax.set_xscale('log'); ax.set_xticks([.5,1,2,5,10]); ax.set_xticklabels(['0.5','1','2','5','10']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlim(.42,12); ax.set_xlabel(L('t','ns')); ax.set_ylabel(r'$m_s^{\rm sim}/m_s$'); ax.set_title(ps.title(NM[te])); ax.legend(loc='lower right')
    A[0].set_ylim(.965,1.022); A[1].set_ylim(.7,1.13); tag(A[0],'(a)'); tag(A[1],'(b)'); f.tight_layout(w_pad=1.5); save(f,'fig_binary')
ALL={k[4:]:v for k,v in list(globals().items()) if k.startswith('fig_')}
if __name__=='__main__':
    for n in(sys.argv[1:] or ALL): ALL[n]()
