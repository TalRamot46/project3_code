"""Figures of "What a shock wave knows about its drive"."""
import sys; sys.path[:0]=['/home/claude/w/fd/scripts']
from paper1_figs import *
sys.path[:0]=['/home/claude/w/mem']; import pickle; from matplotlib.lines import Line2D; from matplotlib.patches import Rectangle
M='/home/claude/w/mem/'; OUT4=W/'fd/paper_shock/figs'
def save(f,n): OUT4.mkdir(parents=True,exist_ok=True); f.savefig(OUT4/f'{n}.pdf'); f.savefig(W/f'img/p4_{n}.png',dpi=130); plt.close(f); print(n)
def fig_map():
    from deaf import prof; g,c=1.25,-.45; z,V,U,P=prof(c,g); d=1+c/2; C=np.sqrt(g*P/V); o=np.argsort(z); z,C=z[o],C[o]
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.9),gridspec_kw=dict(width_ratios=[1,1.05]))
    t=np.linspace(0,1,300); a.plot(t,t**d,color='k',lw=1.8)
    # C+ arriving at (1,1): d ln t = dz/(C-d z) ; C- leaving the shock: dz/dlnt=-(C+dz)
    lt=-np.array([np.trapezoid(1/(C[i:]-d*z[i:]),z[i:]) for i in range(z.size)]); tp=np.exp(lt); a.plot(tp,z*tp**d,color=RD,lw=1.6); z0_=tp[0]
    lm=np.array([np.trapezoid(1/(C[i:]+d*z[i:]),z[i:]) for i in range(z.size)]); ts=z0_/np.exp(lm[0]); tm=ts*np.exp(lm); a.plot(tm,z*tm**d,color=BL,lw=1.2,ls='--'); tq=ts*tp; a.plot(tq,z*tq**d,color=BL,lw=1.2,ls='--')
    a.annotate('',xy=(1,1),xytext=(np.interp(.93,z,tp),.93*np.interp(.93,z,tp)**d),arrowprops=dict(arrowstyle='-|>',color=RD,lw=1.2)); e1=ts*z0_
    y0=-.13; H=.075
    for x0,x1,col,s in((0,e1,'.75','impulse'),(e1,z0_,'#9ecae1','heard'),(z0_,1,'w','not heard')): a.add_patch(Rectangle((x0,y0),x1-x0,H,fc=col,ec='k',lw=.7,clip_on=False)); a.text(max(.5*(x0+x1),.07),y0-.03,s,ha='center',va='top',fontsize=7.4)
    a.axhline(0,color='k',lw=.8); a.set_xlim(-.02,1.02); a.set_ylim(-.27,1.06); a.set_yticks([0,.5,1]); a.set_xlabel(r"time $t'/t$"); a.set_ylabel(r"mass $m/m_s(t)$"); a.text(.60,.80,'shock',rotation=33,fontsize=8); a.text(.80,.30,'last signal\nto arrive',color=RD,fontsize=7.6); a.text(.36,.20,'first echo',color=BL,fontsize=7.6)
    B=pickle.load(open(M+'branch.pkl','rb')); cs,X,S=B[1.4]; x=np.linspace(cs,.3,50); b.plot(x,1+x,color=RD,label=r'impulse, $1+n$ (exact)'); o=np.argsort(X); b.plot(np.r_[cs,X[o]],np.r_[0,-S[o]],color=BL,label='sound'); b.axvline(cs,color='.4',lw=.9,ls=':'); b.set_xlim(-.86,.1); b.set_ylim(0,1.15); b.set_xlabel(r'exponent of the drive $n$'); b.set_ylabel(r'decay rate of an error'); b.legend(loc='upper left',bbox_to_anchor=(.13,1.0)); b.text(cs-.012,.62,'no self-similar solution',rotation=90,ha='right',va='center',fontsize=7.4,color='.3')
    b.plot(-.7621,1-.7621,'o',color='k',ms=4.5,mfc='w'); b.annotate(r'$n_\times$',(-.7621,.238),(-.72,.10),fontsize=8,arrowprops=dict(arrowstyle='-',lw=.6)); tag(a,'(a)',.03,.97); tag(b,'(b)',.9,.12); f.tight_layout(w_pad=1.4); save(f,'fig_map')
def fig_memory():
    D=pickle.load(open(M+'figmem.pkl','rb')); f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.8))
    st={'push x10':(PU,'D',r'push $\times10$'),'push x3':(OR,'^',r'push $\times3$'),'slow rise':(BL,'o','slow rise'),'slow rise + spike':(GR,'s','slow rise + spike')}
    for ax,(g,c) in((a,(1.4,0.)),(b,(1.25,-.45))):
        for n,(col,mk,lab) in st.items():
            t,d,I,K_=D[g,c,n]; k=np.arange(0,t.size,3); y=100*np.abs(d); 
            if 'spike' in n: k=k[(t[k]>2)&(t[k]<60)]
            ax.plot(t[k],y[k],mk,color=col,mfc='w',mew=1.1,ms=4.2,label=lab)
            if 'spike' not in n: x=np.geomspace(1.2,300,20); ax.plot(x,100*abs(K_*I)*(1+c)/x**(1+c),color=col,lw=1.1)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1.1,330); ax.set_ylim(.02,500); ax.set_xticks([2,10,50,250],['2','10','50','250']); ax.set_yticks([.1,1,10,100],['0.1','1','10','100']); ax.minorticks_off(); ax.set_xlabel(r'time $t$ (the disturbance ends at $t\approx2$)')
    a.set_ylabel(r'error of the shock mass [%]'); b.legend(loc='lower left',ncol=1,fontsize=7); a.text(20,150,r'constant drive, $\gamma=1.4$',fontsize=8); b.text(12,250,r'$p\propto t^{-0.45}$, $\gamma=1.25$',fontsize=8); tag(a,'(a)',.03,.12); tag(b,'(b)',.03,.97); f.tight_layout(w_pad=1.2); save(f,'fig_memory')
def fig_kernel():
    A=pickle.load(open(M+'kern.pkl','rb')); B=pickle.load(open(M+'figkern.pkl','rb')); f,a=plt.subplots(figsize=(3.4,2.7))
    for (g,c),col,lab in(((1.4,0.),RD,r'$n=0$, $\gamma=1.4$'),((1.25,-.45),BL,r'$n=-0.45$, $\gamma=1.25$')):
        x,y=A[g,c]; a.plot(np.exp(x),y,color=col,label=lab); t,r=B[g,c]; r=np.convolve(np.pad(r,2,mode='edge'),np.ones(5)/5,'valid'); k=np.arange(1,t.size,4); a.plot(t[k],r[k],'o',color=col,mfc='w',mew=1.1,ms=4)
    a.set_xscale('log'); a.set_xlim(.85,30); a.set_ylim(-.05,1.22); a.set_xticks([1,2,3,5,10,20],['1','2','3','5','10','20']); a.minorticks_off(); a.axhline(1,color='.5',lw=.7); a.set_xlabel(r'time$\,/\,$time of the step, $t/t_1$'); a.set_ylabel('response of the shock pressure'); a.legend(loc='lower right'); f.tight_layout(); save(f,'fig_kernel')
def fig_inverse():
    R=pickle.load(open(M+'invtest.pkl','rb')); from invtest2 import P; f,ax=plt.subplots(1,3,figsize=(7.1,2.5)); L=[('picket','picket'),('rise and fall','rise and fall'),('foot + main','foot and main pulse')]
    for a,(n,lab),s in zip(ax,L,'abc'):
        ts,m,D,t,q=R[n]; x=np.linspace(.02,2,400); a.plot(x,P[n](x),color='k',lw=1.6); a.plot(ts,2/2.4*D**2,color='.55',ls='--',lw=1.2); k=(t>.03)&(t<2); T,Q=t[k],q[k]; i=np.unique(np.searchsorted(T,np.linspace(.04,T.max()*.995,22))); i=i[i<T.size]; a.plot(T[i],Q[i],'o',color=RD,mfc='w',mew=1.1,ms=4.3); a.axvspan(T.max(),2,color='.92',lw=0); a.text(.5*(T.max()+2),.30*Q.max(),'not\nheard',ha='center',fontsize=7.2,color='.35'); a.set_xlim(0,2); a.set_ylim(0,1.12*max(P[n](x))); a.set_xlabel('time'); a.set_title(lab,fontsize=8.5); tag(a,f'({s})',.03,.97)
    ax[0].set_ylabel('pressure'); ax[1].legend(handles=[Line2D([],[],color='k',lw=1.6,label='drive'),Line2D([],[],color=RD,marker='o',mfc='w',ls='none',ms=4.3,label='recovered from the path'),Line2D([],[],color='.55',ls='--',label='pressure at the shock')],loc='lower center',fontsize=6.4); f.tight_layout(w_pad=.7); save(f,'fig_inverse')
def fig_which():
    sys.path[:0]=['/home/claude/w/exp']; from data import HUO,LI
    f,ax=plt.subplots(2,1,figsize=(3.4,3.7),sharex=True)
    for a,(nm,Pq,lab,col) in zip(ax,(('Huo',HUO,'Huo et al.',BL),('Li',LI,'Li et al.',OR))):
        J=json.load(open('/home/claude/w/exp/sensf_%s.json'%nm)); S=np.array(J['S']); t0=J['t0']; w=S[:,2]; e=np.r_[S[:,0],S[-1,1]]; a.stairs(w,e,color=col,fill=True,alpha=.3,baseline=0); a.stairs(w,e,color=col,lw=1.1,baseline=0)
        x=np.linspace(0,1.5,300); a.plot(x,np.interp(x,Pq[:,0],Pq[:,1])/Pq[:,1].max(),color='k',lw=1.5); ip=np.argmax(Pq[:,1]); a.plot(Pq[ip,0],1,'v',color='k',ms=5,zorder=5); a.axvspan(*t0,color='.9',lw=0,zorder=0)
        a.set_xlim(0,1.5); a.set_ylim(-.12,1.18); a.axhline(0,color='k',lw=.7); a.text(.03,1.13,lab,va='top',fontsize=8)
        a.text(np.mean(t0),.52,'velocity\nmeasured',ha='center',fontsize=7,color='.3')
    ax[0].text(.17,.55,r'$T/T_{\rm peak}$',fontsize=8); ax[0].text(.27,.2,'sensitivity',color=BL,fontsize=7.5,ha='center'); ax[1].set_xlabel('time [ns]'); tag(ax[0],'(a)',.9,.12); tag(ax[1],'(b)',.9,.12); f.tight_layout(h_pad=.4); save(f,'fig_which')
def fig_path():
    import subprocess; Q=pickle.load(open(M+'path.pkl','rb')); f,a=plt.subplots(figsize=(3.4,2.6))
    for n,col,lab in(('peak',BL,'rise and fall'),('ramp',OR,'ramp')):
        x=np.linspace(.02,4,300); a.plot(x,100*Q[n]['true'](x) if callable(Q[n]['true']) else 100*np.interp(x,*Q[n]['true']),color=col,lw=1.5,label=lab); t,T=Q[n]['rec']; i=np.unique(np.searchsorted(t,np.linspace(.15,t.max()*.995,20))); i=i[i<t.size]; a.plot(t[i],100*T[i],'o',color=col,mfc='w',mew=1.1,ms=4.3)
    a.set_xlim(0,4); a.set_ylim(60,215); a.set_xlabel('time [ns]'); a.set_ylabel('temperature [eV]'); a.legend(loc='lower right'); f.tight_layout(); save(f,'fig_path')
def fig_nova():
    sys.path[:0]=['/home/claude/w/nova']; from data_nova import C,T; from drive_nova import TD
    F=json.load(open('/home/claude/w/nova/FROZEN_prediction.json')); R=pickle.load(open('/home/claude/w/nova/control.pkl','rb'))['Dante drive']; f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.7))
    a.plot(*R,color='k',lw=1.4,label='simulation with the measured $T$'); a.plot(C[:,0],C[:,1],'o',color=RD,mfc='w',mew=1.1,ms=4.3,label='measured, two shots'); a.plot(T[:,0],T[:,1],'^',color=RD,mfc='w',mew=1.1,ms=4.6); a.set_xlim(0,2); a.set_ylim(0,120); a.set_xlabel('time [ns]'); a.set_ylabel(r'position of the shock [$\mu$m]'); a.legend(loc='upper left',bbox_to_anchor=(.0,.9),fontsize=7)
    t=np.array(F['t']); y=np.array(F['T'],float); k=np.isfinite(y); sy=np.array([np.array(F['sys'][q],float)-y for q in('order1','order3','D50','D70')]); st=np.maximum(y-np.array(F['lo'],float),np.array(F['hi'],float)-y); e=np.sqrt(st**2+np.nanmax(np.abs(sy[:2]),axis=0)**2+np.nanmax(np.abs(sy[2:]),axis=0)**2)
    b.fill_between(t[k],(y-e)[k],(y+e)[k],color=RD,alpha=.2,lw=0); b.plot(TD[:,0],TD[:,1],color='k',lw=1.5,label='measured (Dante)'); b.plot(t[k],y[k],'o',color=RD,mfc='w',mew=1.1,ms=4.3,label='from the shock alone'); b.axvspan(t[k][-1],2,color='.92',lw=0,zorder=0); b.text(.5*(t[k][-1]+2),60,'not heard',ha='center',fontsize=7.5,color='.35'); b.set_xlim(0,2); b.set_ylim(0,265); b.set_xlabel('time [ns]'); b.set_ylabel('temperature [eV]'); b.legend(loc='lower center',bbox_to_anchor=(.42,.02),fontsize=7); tag(a,'(a)',.03,.97); tag(b,'(b)',.03,.97); f.tight_layout(w_pad=1.3); save(f,'fig_nova')
def fig_nif():
    sys.path[:0]=['/home/claude/w/nif']; from dante_nif import dante; from data_nif import get,tend; P=json.load(open('/home/claude/w/nif/nif_final.json')); fac=1.116; pT=lambda p:160*(np.asarray(p)/2000.)**(1/3.5)
    f,ax=plt.subplots(2,3,figsize=(7.1,4.3)); ax=ax.ravel(); L=(('LF','low foot',3.57),('HF','high foot',7.78),('ASLF1','adiabat-shaped 1',5.55),('ASLF2','adiabat-shaped 2',5.53),('ASHF','adiabat-shaped 3',7.10)); cl=dict(LF='k',HF=RD,ASLF1=PU,ASLF2=BL,ASHF=GR)
    for a,(n,lab,t0r),q in zip(ax,L,'abcde'):
        b=P[n]['base']; t=np.array(P[n]['t']); lo,me,hi=[fac*pT(np.exp(np.array(b[k],float))) for k in('lo','med','hi')]; k=(t>b['t0']+.35)&(t<=tend(n)); a.fill_between(t[k],lo[k],hi[k],color=cl[n],alpha=.22,lw=0); a.plot(t[k],me[k],color=cl[n],lw=1.3); d=dante(n,t); m=np.isfinite(d); a.plot(t[m][::2],d[m][::2],'o',color='k',mfc='w',mew=1,ms=3.5); a.plot([t0r,tend(n)],[56,56],color='.45',lw=4,solid_capstyle='butt'); a.set_xlim(0,12); a.set_ylim(50,140); a.set_title(lab,fontsize=8.5); tag(a,'(%s)'%q,.03,.97)
    ax[0].text(.33,.115,'shock velocity recorded',transform=ax[0].transAxes,fontsize=6.6,color='.35'); a=ax[5]
    P2="432:509 440:514 448:515 456:486 472:479 488:467 504:501 512:490 520:449 528:419 536:416 544:410 552:391 560:337 568:310 576:288 584:281 608:260 616:261 624:271 632:278 640:287 648:287 656:311"; q=np.array([[float(v) for v in z.split(':')] for z in P2.split()]); tx=np.r_[np.arange(1.,6.5,.2),(q[:,0]-20)/62.2]; Tx=np.r_[dante('ASLF1',np.arange(1.,6.5,.2)),50+(778-q[:,1])/6.236]; t,D=get('ASLF1'); k=t>5.5
    a.plot(tx,Tx,color='k',lw=1.4); a.set_ylim(50,140); a.set_xlim(0,12); a2=a; a.plot(t[k],D[k]*5,color=PU,lw=2); a.text(3.6,68,r'$5\times$ shock velocity [km/s]',color=PU,fontsize=7); a.text(2.6,112,'temperature [eV]',fontsize=7); a.set_title('adiabat-shaped 1',fontsize=8.5); tag(a,'(f)',.03,.97)
    for a in ax[3:]: a.set_xlabel('time [ns]')
    for a in(ax[0],ax[3]): a.set_ylabel('temperature [eV]')
    f.tight_layout(w_pad=.7,h_pad=.7); save(f,'fig_nif')
if __name__=='__main__': [globals()['fig_'+n]() for n in sys.argv[1:]]
