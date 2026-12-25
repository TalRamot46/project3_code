"""Figures of the second follow-up paper (thin to thick), in the Physics of Fluids style of the main paper."""
import sys; sys.path[:0]=['/home/claude/w/thy']
import os; os.chdir('/home/claude/w/thy')
import p2theory as th
from paper2f_figs import *
import paper2f_figs as old
from matplotlib.lines import Line2D
MC.update(Be=(RD,'beryllium','D'),Pb=(PU,'lead','v')); T1T=lambda f:np.load('/home/claude/w/thy/'+f)
def run(m):
    """t/t*, That, depth, p-ratio, lag, absorbed flux/ac T0^4"""
    if m in('Be','Pb'): 
        d=T1T(f'blind_{m}.npz'); A,B=d['tr'],d['one']; g=f'/home/claude/w/thy/blind_{m}_early.npz'
        if os.path.exists(g): e=np.load(g); k=e['tr'][:,0]<A[25,0]; k2=A[:,0]>e['tr'][k][-1,0]; A,B=np.vstack([e['tr'][k],A[k2]]),np.vstack([e['one'][k],B[k2]])
    else: A,B=load(f'{m}_r100_TR_d0.01_T1_k1.npz'),load(f'{m}_r100_1T_d0.01_T1_k1.npz')
    ok=(A[:,3]>0)&(B[:,3]>0); A,B=A[ok],B[ok]; L=th.get(m); u=th.natural(L['M']); s=A[:,0]/u['t']; H=s**L['eta']; return dict(t=A[:,0],H=H,T=H*L['depth'],r=A[:,3]/B[:,3],lag=1-A[:,2]/B[:,2],F=A[:,7]/u['ac'],L=L)
def at(z,k,T,w=.1): return smooth(z['t'],z[k],np.exp(np.interp(np.log(T),np.log(z['T']),np.log(z['t']))),w)
def lx(a,lo,hi,t): a.set_xscale('log'); a.set_xlim(lo,hi); a.set_xticks(t,[('%g'%v) for v in t]); a.minorticks_off(); a.set_xlabel(r'optical depth $\mathcal{T}$')
def fig_drive():
    f,(a,b,c)=plt.subplots(1,3,figsize=(7.1,2.6)); z=run('Cu'); L=z['L']; G=np.geomspace(.06,20,200); g=G/L['depth']
    a.plot(G,L['S0']/g,color=RD,ls='--',label='diffusion'); a.plot(G,.25+.5*L['S0']/g,color='.35',ls=':',lw=1.8,label='supplied by the bath'); X=np.geomspace(z['T'][1]*1.1,18,16); a.plot(X,at(z,'F',X),'o',color=BL,mfc='w',mew=1.2,ms=4.5,label='absorbed, simulation'); a.set_yscale('log'); a.set_ylim(.02,14); a.set_ylabel(r'flux$\,/\,acT_0^4$'); a.legend(loc='lower left',fontsize=6.8); a.text(4,5,'copper',fontsize=8.5)
    def pan(x,ms):
        for m in ms:
            col,n,mk=MC[m]; z=run(m); L=z['L']; G=np.geomspace(max(.06,L['T'][0]*.5),18,300); x.plot(G,1-L['fam'](G/L['depth']),color=col); r=L['R'](G/L['depth']); k=G<L['Tx']*1.15; x.plot(G[k],r[k],color=col,ls='--',lw=1); X=np.geomspace(max(.1,z['T'][1]*1.1),min(18,z['T'][-1]*.93),15); x.plot(X,at(z,'r',X,.3 if m=='Be' else .12),mk,color=col,mfc='w',mew=1.1,ms=4.2)
        x.axhline(1,color='.4',lw=.8); x.set_ylim(.62,1.12); lx(x,.08,20,[.1,.3,1,3,10])
    pan(b,('Au','Cu','Al')); pan(c,('Be','Pb')); b.set_ylabel(r'$p_f/p_f^{\rm eq}$'); lx(a,.08,20,[.1,.3,1,3,10])
    b.legend(handles=[Line2D([],[],color=MC[m][0],marker=MC[m][2],mfc='w',ms=4.2,label=MC[m][1]) for m in('Au','Cu','Al')],loc='lower right',fontsize=7); c.legend(handles=[Line2D([],[],color=MC[m][0],marker=MC[m][2],mfc='w',ms=4.2,label=MC[m][1]) for m in('Be','Pb')]+[Line2D([],[],color='k',label='theory'),Line2D([],[],color='k',ls='--',lw=1,label='thin limit'),Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=4.2,label='simulation')],loc='lower right',fontsize=6.6)
    tag(a,'(a)',.86,.97); tag(b,'(b)',.03,.97); tag(c,'(c)',.03,.97); f.tight_layout(w_pad=.7); save(f,'fig_drive')
def fig_profiles():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.75)); d=T1T('simprof_Cu.npz'); L=th.get('Cu'); u=th.natural(L['M'])
    for j,(i,col) in enumerate(((2,RD),(6,OR),(9,BL))):
        o,xf,Pf,ts,F=L['D']['prof'][i]; H=L['D']['G'][i]; s=H**(1/L['eta']); q=o[:,1]; x=1-np.exp(q); V=np.exp(o[:,2]); P=o[:,4]; T=th.Tf(L['M'],P,V); fe=np.interp(q,*F); Tr=np.abs(o[:,6]/fe)**.25; p=d['prof'][j]; m0=u['m']*s**L['cm']; peq=L['Pf']*u['p']*s**L['cp']; xx=x*xf/L['xf']; col_=dict(color=col)
        a.plot(xx,T,label=r'$\mathcal{T}=%.2g$'%(H*L['depth']),**col_); a.plot(xx,Tr,ls='--',lw=1.1,**col_); b.plot(xx,P/L['Pf'],**col_); xs=p[:,0]/m0/L['xf']; end=xx[T>.02].max(); g=np.linspace(.04,.97,9)*end; ii=[np.argmin(abs(xs-v)) for v in g]; a.plot(xs[ii],p[ii,4],'o',mfc='w',mew=1,ms=4,**col_); b.plot(xs[ii],p[ii,2]/peq,'o',mfc='w',mew=1,ms=4,**col_); g=np.linspace(.09,.92,6)*end; ii=[np.argmin(abs(xs-v)) for v in g]; a.plot(xs[ii],p[ii,5],'x',mew=1,ms=4,**col_)
        print(H,'P err',np.round(np.interp(np.linspace(.1,.95,8)*end,xs,p[:,2]/peq)/np.interp(np.linspace(.1,.95,8)*end,xx[::-1],(P/L['Pf'])[::-1])-1,4),'T err',np.round(np.interp(np.linspace(.1,.9,8)*end,xs,p[:,4])/np.interp(np.linspace(.1,.9,8)*end,xx[::-1],T[::-1])-1,4))
    e=L['eo']; xe=1-np.exp(e[:,0]); Te=th.Tf(L['M'],e[:,4],np.exp(e[:,2])); a.plot(xe,Te,color='.5',lw=1.2,ls=':',label='diffusion'); b.plot(xe,e[:,4]/L['Pf'],color='.5',lw=1.2,ls=':')
    a.set_xlabel(r'$m/m_f^{\rm eq}$'); b.set_xlabel(r'$m/m_f^{\rm eq}$'); a.set_ylabel(r'$T/T_0$'); b.set_ylabel(r'$p/p_f^{\rm eq}$'); a.set_xlim(0,None); b.set_xlim(0,None); a.set_ylim(0,1.45); b.set_ylim(0,1.12); a.legend(loc='lower left',fontsize=7); b.legend(handles=[Line2D([],[],color='k',label='theory'),Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=4,label='simulation'),Line2D([],[],color='k',ls='--',lw=1.1,marker='x',ms=4,label=r'radiation, in (a)')],loc='lower right',fontsize=7); tag(a,'(a)',.9,.97); tag(b,'(b)',.03,.97); f.tight_layout(w_pad=1.2); save(f,'fig_profiles')
def fig_lag():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,3.0))
    for m in('Au','Cu','Al','Be','Pb'):
        if not os.path.exists(f'blind_{m}.npz') and m in('Be','Pb'): continue
        col,n,mk=MC[m]; z=run(m); L=z['L']; hi=min(27,z['T'][-1]*.93); G=np.geomspace(1,hi,26); y=np.polyval(np.polyfit(np.log(G),np.log(th.pist(L,L['fam'],G)),4),np.log(G)); a.plot(G,100*np.exp(y),color=col); X=np.geomspace(1.05,hi,9); a.plot(X,100*at(z,'lag',X),mk,color=col,mfc='w',mew=1.1,ms=4.5,label=n)
    for m,s in(('Cu','cu'),('Al','al')):
        col,n,mk=MC[m]; L=th.get(m); G=np.geomspace(1,20,60); b.plot(G,100*th.mom(L,L['cl'],G),color=col,label=n); T=np.array([v[0] for v in S[s+'_sn8']]); X=q.C[m][0]*T**q.C[m][1]; y=lambda r:np.array([100*(1-S[f'{s}_{r}'][i][1]/S[s+'_chi1000'][i][1]) for i in range(T.size)]); b.plot(X,y('sn8'),mk,color=col,mfc='w',mew=1.3,ms=5.5); b.plot(X,np.mean([y(f'imc{k}') for k in(1,2,3)],0),'x',color=col,ms=4.5,mew=1.2)
    a.legend(loc='lower left',title='theory (lines), simulation'); b.legend(handles=[Line2D([],[],color=BL,label='copper'),Line2D([],[],color=GR,label='aluminum'),Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=5.5,label=r'$S_8$'),Line2D([],[],color='k',marker='x',ls='none',ms=4.5,label='IMC')],loc='lower left',title='closed formula (lines)')
    for x,t in((a,'(a)'),(b,'(b)')): x.set_yscale('log'); lx(x,1,30,[1,2,5,10,20]); x.set_ylim(.7,20); x.set_yticks([1,2,5,10,20],['1','2','5','10','20']); x.minorticks_off(); tag(x,t,.9,.97)
    a.set_ylabel(r'shock lag $\ell$ [%]'); f.tight_layout(w_pad=1.2); save(f,'fig_lag')
def fig_targets():
    f,A=plt.subplots(1,2,figsize=(7.1,2.75),sharey=True)
    for ax,m,te,s in((A[0],'Cu','test5','cu'),(A[1],'Al','test6','al')):
        L=th.get(m); R=[]
        for v in S[s+'_sn8']:
            t=v[0]; k=[x for x in C if x['test']==te and x['r2'] is None and x['t']==t][0]; T=q.C[m][0]*t**q.C[m][1]; l=th.mom(L,L['cl'],[T])[0]; lf=th.pist(L,L['fam'],[T])[0]; R.append((t,k['pat']/v[1],k['full']/v[1],k['full']*(1-l)/v[1],k['full']*(1-lf)/v[1]))
        R=np.array(R); ax.plot(R[:,0],100*(R[:,1]-1),'o--',color=RD,mfc='w',ms=5,label='patched solution'); ax.plot(R[:,0],100*(R[:,2]-1),'s--',color=OR,mfc='w',ms=4.5,label=r'with $m_f/m_s$ correction'); ax.plot(R[:,0],100*(R[:,3]-1),'o-',color=BL,ms=5,label=r'with both corrections'); ax.axhline(0,color='.4',lw=.8); ax.set_xscale('log'); ax.set_xticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50']); ax.minorticks_off(); ax.set_xlabel(old.L('t','ns')); ax.set_ylim(-4,20); ax.set_title({'Cu':'copper','Al':'aluminum'}[m]); print(m,'t pat +delta closed family\n',np.round(R,4))
    A[0].set_ylabel(r'error of $m_s$ [%]'); A[0].legend(loc='upper right'); tag(A[0],'(a)',.03,.97); tag(A[1],'(b)',.9,.97); f.tight_layout(w_pad=1); save(f,'fig_targets')
def fig_exact(): tau_exact(); old.fig_exact()
ALLG=dict(drive=fig_drive,profiles=fig_profiles,lag=fig_lag,universal=fig_universal,exact=fig_exact,targets=fig_targets)
if __name__=='__main__':
    for n in(sys.argv[1:] or ALLG): ALLG[n]()
