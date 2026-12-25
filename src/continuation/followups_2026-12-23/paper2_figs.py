"""Figures of the second follow-up paper (non-equilibrium), in the Physics of Fluids style of the main paper."""
import sys; sys.path.insert(0,'/home/claude/w/fd/scripts')
from paper1_figs import *
OUT=W/'fd/paper2_nonequilibrium/figs'
def save(f,n): OUT.mkdir(parents=True,exist_ok=True); f.savefig(OUT/f'{n}.pdf'); f.savefig(W/f'img/p2_{n}.png',dpi=110); plt.close(f); print(n)
MT=json.load(open(N/'mat.json')); CL={1e2:RD,1e3:OR,1e4:BL}; LAB={1e2:r'$L=10^2$',1e3:r'$L=10^3$',1e4:r'$L=10^4$'}
def fig_condition():
    f,a=plt.subplots(figsize=(3.4,2.75)); q=MT['Au']; D=4+2*q['lam']-4*q['mu']; cv=lambda t:2*(1-t*(4+q['alpha']-2*q['beta']))/D; cm=lambda t:(2+2*q['lam']-3*q['mu']+t*(2*(4+q['alpha']-q['beta'])+q['beta']*q['lam']-q['mu']*(4+q['alpha'])))/D; cp=lambda t:(2*t*((1-q['mu'])*(4+q['alpha'])+q['beta']*q['lam'])-2*(1-q['mu']))/D
    from scipy.optimize import brentq
    t0=brentq(lambda t:cm(t)+cp(t)+cv(t),-.5,0); print('tau_min',t0,'lamP there',(1+t0*(4-1.5-q['beta']))/cv(t0)-q['mu'])
    for aP,c,ls in((1.5,BL,'-'),(3.5,RD,'--')):
        t=np.linspace(t0,.32,300); a.plot(t,(1+t*(4-aP-q['beta']))/cv(t)-q['mu'],color=c,ls=ls,label=r'$\alpha_P=%g/2$'%(2*aP))
    a.axhline(q['lam'],color='.35',lw=1,ls=':'); a.text(.3,q['lam']+.08,r'$\lambda_P=\lambda$',ha='right',fontsize=8,color='.25'); a.axhline(1,color='.35',lw=1,ls=':'); a.text(.3,1.08,r'$\kappa_P\propto\rho$',ha='right',fontsize=8,color='.25'); a.plot(0,1.78,'o',ms=6,mfc='w',mec=BL,mew=1.4,zorder=5); a.annotate('this work',(0,1.78),xytext=(-6,16),textcoords='offset points',ha='right',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.7))
    a.set_xlim(-.2,.32); a.set_ylim(0,6); a.set_xlabel(r'$\tau$'); a.set_ylabel(r'$\lambda_P$'); a.legend(loc='upper left'); save(f,'fig_condition')
def fig_family():
    F=json.load(open(W/'p3/results/continuation/paper2/family.json')); f,A=plt.subplots(1,3,figsize=(7.,2.5)); a,b,c=A
    for L in(1e2,1e3,1e4):
        p=F['%g'%L]['prof']; y=np.array(p['xi'])/F['%g'%L]['xi_f']; a.plot(y,p['Theta'],color=CL[L],label=LAB[L]); a.plot(y,np.array(p['W'])**.25,color=CL[L],ls='--',lw=1.1)
    a.set_xscale('log'); a.set_xlim(1e-5,1.3); a.set_ylim(0,1.08); a.set_xlabel(r'$y=m/m_f$'); a.set_ylabel(r'$T/T_s$'); a.legend(loc='lower left',bbox_to_anchor=(.0,.12),handlelength=1.4); a.set_xticks([1e-5,1e-3,1e-1])
    X,P=.4278148,.3872046; R=sorted((v['L'],1-v['xi_f']/X,1-v['Pf']/P) for v in F.values()); R=np.array(R); b.plot(R[:,0],R[:,2],'s',ms=4,color=RD,label=r'$1-\tilde p_f/\tilde p_f^{\,\mathrm{eq}}$'); b.plot(R[:,0],R[:,1],'o',ms=4,color=BL,label=r'$1-\xi_f/\xi_f^{\,\mathrm{eq}}$'); l=np.array([2e3,2e6]); s=1.06/1.92
    for j,cc in((2,RD),(1,BL)): b.plot(l,R[-1,j]*(l/R[-1,0])**-s,color=cc,lw=1)
    b.plot(l,.35*(l/2e3)**-1.*.04/.35,color='.5',lw=.9,ls=':'); b.text(9e3,.0035,r'$L^{-1}$',color='.35',fontsize=8); b.text(1.1e5,.0085,r'$L^{-0.55}$',fontsize=8); b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(7,3e6); b.set_ylim(4e-4,1); b.set_xlabel(r'$L$'); b.set_ylabel('departure'); b.legend(loc='lower left',handlelength=1); b.set_xticks([1e1,1e3,1e5]); b.set_ylabel('')
    Q=json.load(open(N/'cfit.json')); nm=[r'Au, $\tau=0$',r'Au, $\tau=0.05$',r'Au, $\tau=-0.1$',r'Au, $\tau=0$, $\alpha_P=0$',r'Cu, $\tau=0$']; mk='os^Dv'; cl=[BL,OR,RD,PU,GR]
    c.plot([.4,.95],[.4,.95],color='.35',lw=1)
    for q,n,m,k in zip(Q,nm,mk,cl): c.plot(q['pred'],q['P_s'],m,ms=5,color=k,label=n); c.plot(q['pred'],q['xi_s'],m,ms=5,mfc='w',mec=k,mew=1.1)
    c.set_xlim(.42,.92); c.set_ylim(.42,.92); c.set_xlabel(r'predicted exponent'); c.set_ylabel('numerical exponent'); c.legend(loc='lower right',fontsize=6,handletextpad=.1,borderpad=.25,labelspacing=.2)
    for x in(b,c): x.xaxis.label.set_fontsize(9.5 if x is b else 8.5)
    c.yaxis.label.set_fontsize(8.5); b.xaxis.label.set_fontsize(10.5)
    tag(a,'(a)',.03,.86); tag(b,'(b)',.87,.96); tag(c,'(c)'); f.tight_layout(w_pad=.7); save(f,'fig_family')
def fig_coupled():
    D=json.load(open(N/'exact2T.json')); f,A=plt.subplots(2,3,figsize=(7.,4.3)); t=.25; TS=1.160451812e6; s15=33/64; X=1e3
    for i,L in enumerate((1e2,1e3,1e4)):
        e=D['%g'%L]; r=np.load(N/f'runs2T/PL1e{int(round(np.log10(L)))}_line_G5_0.053924_r0.25_N2000_chi1.npz'); m=r['m']; mc=(m-.5*np.diff(m,prepend=0.0))/t**s15; y=np.array(e['y']); a,b=A[0,i],A[1,i]; mf=e['mf']; a.plot(mc/mf,r['T']/TS,color=GR,lw=3); a.plot(mc/mf,r['Tr']/TS,color=GR,lw=3); a.plot(y,e['T'],color=BL,lw=1.2); a.plot(y,np.array(e['W'])**.25,color=RD,lw=1.2,ls='--'); a.set_xscale('log'); a.set_xlim(1e-4,2); a.set_ylim(0,1.12); a.set_title(LAB[L]); a.set_xlabel(r'$m/m_f$')
        p=r['p']/t**(-43/96)/1e12; b.plot(mc*X,p,color=GR,lw=3,label='simulation'); from_slab=json.load(open(N/'slab2T.json'))['%g'%L]; b.plot(np.r_[y*mf,from_slab['m'],e['ms']]*X,np.r_[np.array(e['P'])*e['ps'],from_slab['p'],0]/1e12,color=BL,lw=1.2,label='coupled solution'); b.set_xlim(0,5); b.set_ylim(0,3.5); b.set_xlabel(L_('m','mg/cm^2')); b.axvline(mf*X,color='.45',lw=.8,ls=':')
    A[0,0].set_ylabel(r'$T/T_s$'); A[1,0].set_ylabel(L_('p','Mbar')); A[1,0].legend(loc='lower center'); from matplotlib.lines import Line2D
    A[0,2].legend(handles=[Line2D([],[],color=GR,lw=3,label='simulation'),Line2D([],[],color=BL,label='matter'),Line2D([],[],color=RD,ls='--',label='radiation')],loc='lower center'); [tag(x,f'({c})') for x,c in zip(A.flat,'abcdef')]; f.tight_layout(w_pad=.7,h_pad=.8); save(f,'fig_coupled')
L_=ps.lab
def fig_gap():
    G=json.load(open(N/'gap.json')); f,(a,b)=plt.subplots(1,2,figsize=(7.,2.75)); C2={'100':PU,'10':BL,'3':OR,'1':RD}; y0=np.array(G['y']); s0=np.array(G['slaved'])
    for c in('1','3','10','100'):
        g=G[c]; y,q=np.array(g['y']),np.array(g['gap']); k=(y>.01)&(y<1.02); a.plot(y[k],q[k],color=C2[c],lw=2,label=r'$\Lambda=%s$'%{'1':'16','3':'49','10':'160','100':'1600'}[c]); a.plot(y0,s0/float(c),color='k',ls='--',lw=1)
    a.set_yscale('log'); a.set_xlim(0,1.02); a.set_ylim(4e-4,1); a.set_xlabel(r'$m/m_f$'); a.set_ylabel(r'$(T_r-T_m)/T_r$'); a.legend(loc='upper left',ncol=2,columnspacing=1)
    for c in('1','3','10','100'):
        g=G[c]; y,T,R=np.array(g['y']),np.array(g['T']),np.array(g['Tr'])/np.array(g['T']); k=(y>.8)&(T>.14)&(T<.75); b.plot(T[k],R[k],'o',ms=3.2,color=C2[c],label=r'$\Lambda=%s$'%{'1':'16','3':'49','10':'160','100':'1600'}[c]); pt,pr=np.array(g['pT']),np.array(g['pr']); k=(pt>.12)&(pt<.72); b.plot(pt[k],pr[k],color='k',lw=1)
    b.set_xlim(.12,.72); b.set_ylim(.95,2.3); b.set_xlabel(r'$T_m/T_s$'); b.set_ylabel(r'$T_r/T_m$'); b.legend(loc='upper right'); tag(a,'(a)',.92,.1); tag(b,'(b)',.03,.1); f.tight_layout(w_pad=1.5); save(f,'fig_gap')
def fig_memory():
    M=json.load(open(N/'mem.json')); f,(a,b)=plt.subplots(1,2,figsize=(7.,2.75)); C2={'100':PU,'10':BL,'3':OR,'1':RD,'0.3':GR}; mk={'100':'v','10':'o','3':'s','1':'^','0.3':'D'}
    for ax,p in((a,'G_'),(b,'T1_')):
        for c in('0.3','1','3','10','100'):
            if p+c in M: _,L,D=M[p+c]; ax.plot(L,D,marker=mk[c],ms=4.5,color=C2[c],lw=1,label=r'$\chi=%s$'%c)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\Lambda$'); ax.set_ylabel(r'$1-m_s/m_s^{\rm eq}$'); ax.legend(loc='lower left')
    l=np.array([60,1600]); a.plot(l,3.1/l*1.6,color='k',ls='--',lw=1.1); a.text(400,.018,r'$\Lambda^{-1}$',fontsize=9); a.set_xlim(.3,3000); a.set_ylim(1e-3,1); l=np.array([60,3500]); b.plot(l,1.*l**(-53/79)*1.35,color='k',ls='--',lw=1.1); b.text(500,.028,r'$\Lambda^{-53/79}$',fontsize=9); b.plot(l,.045*(l/60)**-1.,color='.5',ls=':',lw=1.1); b.text(210,.0055,r'$\Lambda^{-1}$',fontsize=9,color='.35'); b.set_xlim(3,2e4); b.set_ylim(1e-3,.4); a.set_title(r'$\mathrm{Local:}\ \tau=10/23$'); b.set_title(r'$\mathrm{Memory:}\ \tau=0$'); tag(a,'(a)',.9,.96); tag(b,'(b)',.9,.96); f.tight_layout(w_pad=1.5); save(f,'fig_memory')
ALL2={k[4:]:v for k,v in list(globals().items()) if k in('fig_condition','fig_family','fig_coupled','fig_gap','fig_memory')}
if __name__=='__main__':
    for n in(sys.argv[1:] or ALL2): ALL2[n]()
