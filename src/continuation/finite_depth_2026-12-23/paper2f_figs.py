"""Figures of the second follow-up paper (finite optical depth), in the Physics of Fluids style of the main paper."""
import sys; sys.path[:0]=['/home/claude/w/fd/scripts','/home/claude/w/uni']
from paper1_figs import *
import p2lib as q; from p2lib import smooth,curves,load,expo,MAT,U
OUT=W/'fd/paper2_finite_optical_depth/figs'
def save(f,n): OUT.mkdir(parents=True,exist_ok=True); f.savefig(OUT/f'{n}.pdf'); f.savefig(W/f'img/p2f_{n}.png',dpi=130); plt.close(f); print(n)
MC=dict(Au=(OR,'gold','^'),Cu=(BL,'copper','o'),Al=(GR,'aluminum','s')); A0,TC=.25,1.64
def lagf(cp,eta,G,a=A0,b=TC):
    x=np.geomspace(1e-9,1,4000); lx=np.log(x); y0=x**(1+cp)*(1-x); return np.array([1-np.sqrt(1-np.trapezoid(y0*a/(1+(g*x**eta/b)**2),lx)/np.trapezoid(y0,lx)) for g in np.atleast_1d(G)])
def grid(c,lo,n=70,hi=.93): return np.geomspace(lo,c['t'][-1]*hi,n)
S=json.load(open(U+'stored.json'))
def fig_impulse():
    f,(a,b,c)=plt.subplots(1,3,figsize=(7.1,2.55))
    for m in('Au','Cu','Al'):
        z=curves(m); X=grid(z,{'Au':1.3e-3,'Cu':3e-3,'Al':6e-3}[m]); x=X/z['t1']; col,n,_=MC[m]; k=x>.08; a.plot(x[k],1-smooth(z['t'],z['phi'],X)[k],color=col,label=n)
        J=(z['I0']-z['I']); r=smooth(z['t'],J,X); p1=np.interp(z['t1'],z['t'],z['p0'])*z['t1']; b.plot(x[k],(r/p1)[k],color=col)
        c.plot(x[k],100*smooth(z['t'],z['lag'],X)[k],color=col); c.plot(x[k],100*smooth(z['t'],z['form'],X)[k],color=col,ls='--',lw=1.1)
        if m=='Cu': a.fill_between(x[k],1-smooth(z['t'],z['phi'],X)[k],1,color=col,alpha=.15,lw=0)
    a.axhline(1,color='.4',lw=.8); a.set_ylim(.6,1.05); a.set_ylabel(r'$p_f/p_f^{\rm eq}$'); a.text(.16,.93,'missing\ndrive',fontsize=8,color='.2'); a.legend(loc='lower right')
    b.set_ylim(0,None); b.set_ylabel(r'missing impulse$/\,p_1t_1$'); c.set_ylim(0,18); c.set_ylabel(r'shock lag $\ell$ [%]')
    from matplotlib.lines import Line2D
    c.legend(handles=[Line2D([],[],color='k',label='transport'),Line2D([],[],color='k',ls='--',lw=1.1,label='momentum law')],loc='upper right')
    for x,t in zip((a,b,c),'abc'): x.set_xscale('log'); x.set_xlim(.08,4000); x.set_xlabel(r'$t/t_1$'); x.set_xticks([.1,1,10,100,1000],['0.1','1','10','$10^2$','$10^3$'])
    tag(a,'(a)',.86,.97); tag(b,'(b)'); tag(c,'(c)',.03,.12); f.tight_layout(w_pad=.8); save(f,'fig_impulse')
def fig_law():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,3.0)); G=np.geomspace(1,30,80)
    for m in('Au','Cu','Al'):
        col,n,mk=MC[m]; z=curves(m); X=grid(z,z['t1']); Lx=np.interp(X,z['t'],z['L']); a.plot(Lx,100*smooth(z['t'],z['lag'],X),color=col,label=n); e=expo(MAT[m]); gg=G[G<Lx[-1]]; b.plot(gg,100*lagf(e['cp'],e['eL'],gg),color=col,label=n)
        s={'Cu':'cu','Al':'al'}.get(m)
        if s:
            T=np.array([v[0] for v in S[s+'_sn8']]); L1,et=q.C[m]; y=lambda r:np.array([100*(1-S[f'{s}_{r}'][i][1]/S[s+'_chi1000'][i][1]) for i in range(T.size)]); b.plot(L1*T**et,y('sn8'),mk,color=col,mfc='w',mew=1.3,ms=5.5); b.plot(L1*T**et,np.mean([y(f'imc{k}') for k in(1,2,3)],0),'x',color=col,ms=4.5,mew=1.2)
    d=np.load(U+'runs/tau_Au_0.122957_r100_d0.02.npz'); t=d['1T'][:,0]; Ls=float(d['L1sim'])*1.089*t**float(d['eL']); X=np.geomspace(t[0]*3,t[-1]*.93,60); Lx=np.interp(X,t,Ls); a.plot(Lx,100*smooth(t,1-d['TR1'][:,2]/d['1T'][:,2],X),color=PU,ls='-.',label='gold, flux drive'); gg=G[G<Lx[-1]]; b.plot(gg,100*lagf(float(d['cp']),float(d['eL']),gg),color=PU,ls='-.'); k=(Lx>1)
    a.plot(G,25/G,color='.45',lw=1,ls=':'); a.text(12.5,2.35,r'$1/4\mathcal{T}$',fontsize=8.5,color='.25')
    from matplotlib.lines import Line2D
    a.legend(loc='lower left'); b.legend(handles=[Line2D([],[],color='k',label='closed formula'),Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=5.5,label=r'$S_8$, uniform Cu and Al'),Line2D([],[],color='k',marker='x',ls='none',ms=4.5,label='IMC, uniform Cu and Al')],loc='lower left')
    for x,t in((a,'(a)'),(b,'(b)')): x.set_xscale('log'); x.set_yscale('log'); x.set_xlim(1,30); x.set_ylim(.7,20); x.set_xlabel(r'optical depth $\mathcal{T}$'); x.set_xticks([1,2,5,10,20],['1','2','5','10','20']); x.set_yticks([1,2,5,10,20],['1','2','5','10','20']); x.minorticks_off(); tag(x,t,.9,.97)
    a.set_ylabel(r'shock lag $\ell$ [%]'); f.tight_layout(w_pad=1.2); save(f,'fig_law')
def fig_universal():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.75)); from coll import ss
    for (T,k),c,l,ls in(((1,1),BL,'100 eV','-'),((2.5,1),OR,'250 eV','--'),((1,.1),GR,r'100 eV, $\kappa_0/10$',':')):
        t1,_=ss('Cu',T,k); r=load(f'Cu_r100_TR_d0.02_T{T:g}_k{k:g}.npz'); B=load(f'Cu_r100_1T_d0.02_T{T:g}_k{k:g}.npz'); t=B[:,0]; X=np.geomspace(max(t[0]*2,.12*t1),t[-1]*.93,80); y=smooth(t,1-r[:,2]/B[:,2],X); g=X/t1>.25; a.plot((X/t1)[g],100*y[g],color=c,ls=ls,lw=2 if ls!='-' else 1.5,label=l)
    a.set_xscale('log'); a.set_xlim(.2,2000); a.set_ylim(0,13); a.set_xlabel(r'$t/t_1$'); a.set_ylabel(r'shock lag $\ell$ [%]'); a.legend(loc='lower left',title='copper'); a.set_xticks([1,10,100,1000],['1','10','$10^2$','$10^3$'])
    A=np.load(U+'runs/indep_cu_cold_sn8_T2_scaled.npz'); D=np.load(U+'runs/indep_cu_cold_chi1000_T2_scaled.npz'); t=A['t'][1:]*1e9; y=1-A['fr'][1:,1]/np.interp(t,D['t'][1:]*1e9,D['fr'][1:,1]); X=np.geomspace(.03,1.65,60); ok=np.isfinite(y); x=X/.3499; b.plot(x/.0638,100*smooth(t[ok],y[ok],X,.06),color=OR,label=r'200 eV, $\rho_0=50.7$ g/cm$^3$')
    T=np.array([v[0] for v in S['cu_sn8']]); y0=[100*(1-S['cu_sn8'][i][1]/S['cu_chi1000'][i][1]) for i in range(7)]; b.plot(T/.0638,y0,'o',color=BL,mfc='w',mew=1.4,ms=6,label=r'100 eV, $\rho_0=8.96$ g/cm$^3$'); b.set_xscale('log'); b.set_xlim(1,1200); b.set_ylim(0,13); b.set_xlabel(r'$t/t_1$'); b.legend(loc='upper right',title=r'copper, independent $S_8$ code'); b.set_xticks([1,10,100,1000],['1','10','$10^2$','$10^3$'])
    tag(a,'(a)',.9,.97); tag(b,'(b)',.03,.12); f.tight_layout(w_pad=1.2); save(f,'fig_universal')
def fig_exact():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.75)); CC=[('0.00015',RD),('0.0004',OR),('0.0012',BL)]
    for ms,c in CC:
        e=np.load(U+f'runs/ex3_Al_{ms}_2.78_1.44141.npz'); d=np.load(U+f'runs/G_Al_{ms}_2.78_1.44141_transport_d0.005_rt0_deep.npz'); x=e['xi']/e['mh']; k=x>1e-3; Tv=TAU[ms]; a.plot(np.r_[x[k][::-1],e['ms']/e['mh'],e['ms']/e['mh'],12],np.r_[e['T'][k][::-1],e['T'][0],0,0],color=c,label=r'$\mathcal{T}=%.1f$'%Tv); a.plot(x[k],e['Tr'][k],color=c,ls='--',lw=1.1); b.plot(np.r_[e['xi'][k][::-1],e['ms'],e['ms'],1]*1e3,np.r_[e['P'][k][::-1],e['P'][0],0,0]*1e6,color=c)
        for tt,mk in((1e-3,'o'),(1e-2,'x')):
            j=[i for i,z in enumerate(d['tp']) if abs(z/tt-1)<1e-6][0]; p=d['prof'][j]; y=p[:,0]/tt; o=d['o'][-1]; g=np.r_[np.linspace(.04,.98,7),1.4]*e['mh'] if mk=='o' else np.r_[np.linspace(.11,.9,6),2.0]*e['mh']; ii=[np.argmin(abs(y-v)) for v in g]; a.plot(y[ii]/e['mh'],p[ii,4],mk,color=c,ms=4,mfc='w',mew=1,ls=''); g=(np.r_[np.linspace(.15,.95,4),2,4,6] if mk=='o' else np.r_[np.linspace(.05,.85,4),1.6,3,5])*e['mh']; g=g[g<.93*e['ms']]; ii=[np.argmin(abs(y-v)) for v in g]; b.plot(y[ii]*1e3,p[ii,2]*1e6,mk,color=c,ms=4,mfc='w',mew=1,ls='')
    a.set_xlim(0,1.6); a.set_ylim(0,1.3); a.set_xlabel(r'$m/m_f$'); a.set_ylabel(r'$T$ [100 eV]'); h=a.get_legend_handles_labels(); a.legend(loc='upper right',fontsize=7); b.set_xlim(0,7.2); b.set_ylim(0,21); b.set_xlabel(r'$m/t$ [mg cm$^{-2}$ ns$^{-1}$]'); b.set_ylabel(L('p','Mbar'))
    from matplotlib.lines import Line2D
    b.legend(handles=[Line2D([],[],color='k',label='exact solution'),Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=4,label='simulation, 1 ps'),Line2D([],[],color='k',marker='x',ls='none',ms=4,label='simulation, 10 ps')],loc='upper right'); tag(a,'(a)',.03,.12); tag(b,'(b)',.03,.97); f.tight_layout(w_pad=1.2); save(f,'fig_exact')
def fig_targets():
    f,A=plt.subplots(1,2,figsize=(7.1,2.75),sharey=True)
    for ax,m,te,s in((A[0],'Cu','test5','cu'),(A[1],'Al','test6','al')):
        e=expo(MAT[m]); R=[]
        for v in S[s+'_sn8']:
            t=v[0]; k=[x for x in C if x['test']==te and x['r2'] is None and x['t']==t][0]; l=lagf(e['cp'],e['eL'],q.C[m][0]*t**q.C[m][1])[0]; R.append((t,k['pat']/v[1],k['full']/v[1],k['full']*(1-l)/v[1],k['pat']*(1-l)/v[1]))
        R=np.array(R); ax.plot(R[:,0],100*(R[:,1]-1),'o--',color=RD,mfc='w',ms=5,label='patched solution'); ax.plot(R[:,0],100*(R[:,2]-1),'s--',color=OR,mfc='w',ms=4.5,label=r'with $m_f/m_s$ correction'); ax.plot(R[:,0],100*(R[:,3]-1),'o-',color=BL,ms=5,label=r'with both corrections'); ax.axhline(0,color='.4',lw=.8); ax.set_xscale('log'); ax.set_xticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50']); ax.minorticks_off(); ax.set_xlabel(L('t','ns')); ax.set_ylim(-4,20); ax.set_title({'Cu':'copper','Al':'aluminum'}[m]); print(m,np.round(R,4))
    A[0].set_ylabel(r'error of $m_s$ [%]'); A[0].legend(loc='upper right'); tag(A[0],'(a)',.03,.97); tag(A[1],'(b)',.9,.97); f.tight_layout(w_pad=1); save(f,'fig_targets')
TAU={}
def tau_exact():
    for ms in('0.00015','0.0004','0.0012'):
        e=np.load(U+f'runs/ex3_Al_{ms}_2.78_1.44141.npz') if __import__('os').path.exists(U+f'runs/ex3_Al_{ms}_2.78_1.44141.npz') else None
        if e is None: continue
        M=MAT['Al']; K=M['k0']*e['T']**-M['al']*e['V']**-M['lam']*float(ms); z=np.log(e['xi']); o=np.argsort(z); TAU[ms]=float(np.trapezoid(K[o],z[o])*(z[o]*0+1)[0]) if False else float(np.trapezoid((K*(e['T']>.3))[o],z[o]))
    print(TAU)
ALLF=dict(impulse=fig_impulse,law=fig_law,universal=fig_universal,exact=fig_exact,targets=fig_targets)
if __name__=='__main__':
    tau_exact()
    for n in(sys.argv[1:] or ALLF): ALLF[n]()
