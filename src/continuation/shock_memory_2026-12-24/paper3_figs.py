"""Figures of the united paper ("How a radiation-driven shock approaches self-similarity")."""
import sys; sys.path[:0]=['/home/claude/w/fd/scripts','/home/claude/w/one','/home/claude/w/thy','/home/claude/w/uni']
from paper2g_figs import *
import paper2f_figs as old, bench6, json, pickle
from ex import line, MAT as MX, Ex
from alD import K as KAUF, Li as LIL, Ei as EID
OUT3=W/'fd/paper_united/figs'; ONE='/home/claude/w/one/'
def save(f,n): OUT3.mkdir(parents=True,exist_ok=True); f.savefig(OUT3/f'{n}.pdf'); f.savefig(W/f'img/p3_{n}.png',dpi=130); plt.close(f); print(n)
import paper2g_figs as g2; g2.save=save
TC={1:(OR,'o','1, gold'),2:(RD,'s','2, gold, constant flux'),3:(PU,'^',r'3, gold, $\rho\propto x^{-1/2}$'),4:('#8c564b','v',r'4, gold, $\rho\propto x^{1/2}$'),5:(BL,'D','5, copper'),6:(GR,'P','6, aluminum')}
def fig_map():
    f,a=plt.subplots(figsize=(3.4,2.75)); 
    for te in range(1,7):
        r=bench6.rows(te); c,mk,n=TC[te]; x=r[:,2]; y=r[:,1]; a.plot(x,y,color=c,lw=1.4); a.plot(x[0],y[0],mk,color=c,mfc='w',ms=5.5,mew=1.4,zorder=4); a.annotate('',xy=(x[-1],y[-1]),xytext=(x[-2],y[-2]),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.4)); a.annotate(str(te),(x[0],y[0]),xytext={3:(5,-9),1:(-6,7),2:(-3,-12),4:(5,-9),5:(6,-3),6:(6,-3)}[te],textcoords='offset points',fontsize=8.5,color=c)
    for (m,_),D in pickle.load(open(ONE+'line2.pkl','rb')).items(): a.plot(D['res']['eps'],D['res']['L'],'*',color=MC[m][0],mec='k',mew=.6,ms=8,zorder=2.5)
    a.set_xscale('log'); a.set_yscale('log'); a.invert_xaxis(); a.set_xlim(.8,.003); a.set_ylim(.9,65); a.set_xlabel(r'mass ratio $\epsilon=m_f/m_s$'); a.set_ylabel(r'optical depth $\mathcal{T}$'); a.set_xticks([.5,.1,.05,.01],['0.5','0.1','0.05','0.01']); a.set_yticks([1,2,5,10,20,50],['1','2','5','10','20','50']); a.minorticks_off(); a.text(.70,1.02,'exact solutions',fontsize=8); a.text(.0125,38,'patched\nsolution',fontsize=8,ha='center',va='center'); a.annotate('',xy=(.0036,55),xytext=(.0072,45),arrowprops=dict(arrowstyle='->',color='k',lw=1)); f.tight_layout(); save(f,'fig_map')
def fig_exactline():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.55)); t=np.linspace(-.13,.3,200)
    for m in('Au','Cu','Al'):
        c,n,_=MC[m]; e=[line(MX[m],v) for v in t]; k=np.array([q['n']<1+MX[m]['lam']/(1-MX[m]['mu']) for q in e]); a.plot(t[k],[q['om'] for q,w in zip(e,k) if w],color=c,label=n); a.plot(t[k],[q['n'] for q,w in zip(e,k) if w],color=c,ls='--')
    a.plot([0,0],[0,1],'*',color='k',ms=9); a.set_xlabel(r'drive exponent $\tau$'); a.set_ylabel(r'$\omega$ (solid), $n$ (dashed)'); a.set_xlim(-.14,.3); a.set_ylim(-.8,1.5); a.legend(loc='lower left',bbox_to_anchor=(.0,.0))
    for (fn,k,sf,c) in(('line_Al_dn.pkl',-.06,'sl_Al_-0.06_d0.005.npz',RD),('line_Al_up.pkl',0.,None,OR),('line_Al_up.pkl',.1,'sl_Al_0.1_d0.005.npz',BL)):
        D=pickle.load(open(ONE+'line2.pkl','rb'))['Al',k]; o=D['o']; x=o[:,1]; xs=D['xs']; M=dict(MX['Al']); s=Ex(M,k,4e-4,2.78,1.25); st,sl=s.slab(D['xf'],xs,True); X=np.r_[x[::-1],np.exp(sl[::-1,0]),xs,xs*1.12]*1e3; P=np.r_[o[::-1,4],sl[::-1,4],0,0]*1e6; b.plot(X,P,color=c,label=r'$\tau=%g$'%k)
        cm=D['e']['cm'];cp=D['e']['cp']
        if sf: d=np.load(ONE+sf); 
        else: d=np.load(U+'runs/G_Al_0.0004_2.78_1.44141_transport_d0.005_rt0_deep.npz')
        for tt,mk in((1e-1 if sf else 1e-3,'o'),(1. if sf else 1e-2,'x')):
            j=[i for i,z in enumerate(d['tp']) if abs(z/tt-1)<1e-6][0]; p=d['prof'][j]; y=p[:,0]/tt**cm*1e3; g=(np.linspace(.06,.94,9) if mk=='o' else np.linspace(.12,.9,8))*xs*1e3; ii=[np.argmin(abs(y-v)) for v in g]; b.plot(y[ii],p[ii,2]/tt**cp*1e6,mk,color=c,mfc='w',ms=4,mew=1)
    b.set_xlim(0,11.8); b.set_ylim(0,17.5); b.set_xlabel(r'$m\,/\,t^{\bar c_m}$ [mg/cm$^2$, $t$ in ns]'); b.set_ylabel(r'$p\,/\,t^{\bar c_p}$ [Mbar]'); h,l=b.get_legend_handles_labels(); b.legend(handles=h+[Line2D([],[],color='k',marker='o',mfc='w',ls='none',ms=4,label=r'simulation at $t_a$'),Line2D([],[],color='k',marker='x',ls='none',ms=4,label=r'simulation at $10t_a$')],loc='upper right',ncol=2,title='aluminum',fontsize=7); tag(a,'(a)',.9,.97); tag(b,'(b)',.03,.97); f.tight_layout(w_pad=1.2); save(f,'fig_exactline')
def fig_lag5():
    f,a=plt.subplots(figsize=(3.4,2.6))
    for m in('Au','Cu','Al','Be','Pb'):
        col,n,mk=MC[m]; z=run(m); L=z['L']; hi=min(27,z['T'][-1]*.93); G=np.geomspace(1,hi,26); y=np.polyval(np.polyfit(np.log(G),np.log(th.pist(L,L['fam'],G)),4),np.log(G)); a.plot(G,100*np.exp(y),color=col); X=np.geomspace(1.05,hi,9); a.plot(X,100*at(z,'lag',X),mk,color=col,mfc='w',mew=1.1,ms=4.2,label=n)
    a.legend(loc='lower left',title='theory (lines), simulation',fontsize=7); a.set_yscale('log'); lx(a,1,30,[1,2,5,10,20]); a.set_ylim(.7,20); a.set_yticks([1,2,5,10,20],['1','2','5','10','20']); a.minorticks_off(); a.set_ylabel(r'shock lag $\ell$ [%]'); f.tight_layout(); save(f,'fig_lag5')
def fig_front():
    import glob; R={}
    for q in 'ABCDE': R.update(pickle.load(open(f'/home/claude/w/foam/s{q}.pkl','rb')))
    f,a=plt.subplots(figsize=(3.4,2.7)); x=np.linspace(2,5.2,300); [a.plot(x,x*x/2*(1+s*np.sqrt(1-4/x**2)),color='k',lw=1.3,ls=l) for s,l in((-1,'-'),(1,'--'))]
    for (m,r),(col,mk,lab) in {('Au',.25):(OR,'^','gold, $r=0.25$'),('Al',.3):(GR,'s','aluminum, $0.3$'),('SiO2',.3):(BL,'o','SiO$_2$ foam, $0.3$'),('SiO2',.5):(RD,'D','SiO$_2$ foam, $0.5$')}.items():
        P=np.array([v[-1] for k,v in sorted(R.items()) if k[0]==m and k[1]==r]); P=P[np.argsort(-P[:,1])]; ok=P[:,4]<1.12*P[:,3]; ok&=np.arange(len(P))>=(np.argmax(P[:,2]) if m=='Al' else 0); a.plot(P[ok,2],P[ok,4],mk,color=col,mfc='w',mew=1.1,ms=4.3,label=lab); z=~ok&(P[:,2]<2.3)&(P[:,2]>1.3); a.plot(P[z,2],P[z,4],mk,color=col,ms=3.6)
    a.set_xlim(5,1.2); a.set_yscale('log'); a.set_ylim(.95,11); a.set_yticks([1,2,3,5,9],['1','2','3','5','9']); a.minorticks_off(); a.set_xlabel(r'velocity of the heat front, $\dot x_f/c_T$'); a.set_ylabel(r'maximum compression'); a.plot(2,2,'*',color='k',ms=9,zorder=6); a.legend(loc='upper left',fontsize=7); f.tight_layout(); save(f,'fig_front')
def fig_six():
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.5),sharey=True); 
    for te in range(1,7):
        r=bench6.rows(te); c,mk,n=TC[te]; a.plot(r[:,0],100*(r[:,3]-1),mk+'-',color=c,mfc='w',ms=4.5,label=n); b.plot(r[:,0],100*(r[:,5]-1),mk+'-',color=c,ms=4.5)
    for x,t,n in((a,'(a)','patched solution'),(b,'(b)','with both corrections')): x.axhline(0,color='.4',lw=.8); x.set_xscale('log'); x.set_xticks([.5,1,2,5,10,20,50],['0.5','1','2','5','10','20','50']); x.minorticks_off(); x.set_xlabel(old.L('t','ns')); x.set_ylim(-3,21); x.set_title(n); tag(x,t,.9,.97)
    a.set_ylabel(r'error of $m_s$ [%]'); b.legend(*a.get_legend_handles_labels(),loc='upper center',title='Test',fontsize=7,bbox_to_anchor=(.55,.98)); f.tight_layout(w_pad=1); save(f,'fig_six')
def simD(fn):
    import re; R=[]
    for l in open(ONE+fn):
        m=re.search(r'Tb ([\d.]+) .*?D\(t\) \{(.*?)\}',l)
        if m: d=dict((float(k),float(v)) for k,v in re.findall(r'([\d.]+): ([\d.]+)',m[2])); R.append((float(m[1]),d[1.],d[2.]))
    return np.array(R)
def fig_exp():
    E=json.load(open(ONE+'exp6.json')); T=np.array(E['T']); D=np.array(E['D']); f,(c0a,a,b)=plt.subplots(1,3,figsize=(7.1,2.75),gridspec_kw=dict(width_ratios=[.85,1.1,1])); x=np.linspace(1.05,2.9,60); sp=lambda y:np.exp(np.polyval(np.polyfit(np.log(T),np.log(y),2),np.log(x))); q=E['q']
    a.plot(sp(D[:,q.index(1.)]),x*100,color=BL,label='theory, 1 ns'); a.plot(sp(D[:,q.index(2.)]),x*100,color=OR,label='theory, 2 ns'); a.plot(LIL(x),x*100,color=BL,ls='--',lw=1.2,label='1 ns, law of Li'); a.plot(KAUF(x),x*100,color=OR,ls='--',lw=1.2,label='2-2.5 ns, law of Kauffman'); 
    s=simD('alD_TR.log'); a.plot(s[:,1],s[:,0]*100,'o',color=BL,mfc='w',ms=4.5); a.plot(s[:,2],s[:,0]*100,'o',color=OR,mfc='w',ms=4.5); a.set_xlabel(r'shock velocity [km/s]'); a.set_ylabel(r'hohlraum temperature [eV]'); a.set_xlim(15,90); a.set_ylim(100,290); a.legend(loc='lower right',fontsize=5.6,handlelength=1.5)
    for m,c0,s0,rg in(('Be',.75,.07,(1.6,2.6)),('Al',.59,.06,(1.8,2.5))):
        c=MC[m][0]; R=np.array(E['rate_'+m]); lo,hi=sp(R[:,2]),sp(R[:,0]); b.fill_between(x*100,lo/x**3,hi/x**3,color=c,alpha=.25,lw=0); z=np.linspace(*rg,20); b.plot(z*100,c0+0*z,color=c,lw=2.2); b.fill_between(z*100,c0-s0,c0+s0,facecolor='none',edgecolor=c,hatch='////',lw=0)
        import glob,re
        for mode,mk in(('TR','o'),('1T','x')):
            for fn in sorted(glob.glob(ONE+f'bs_{m}_*_{mode}.log')):
                t=float(re.search(r'_([\d.]+)_',fn[len(ONE)+3:])[1]); l=[q for q in open(fn) if 't 0.7' in q]
                if l: b.plot(t*100,float(re.search(r'rate ([\d.]+)',l[0])[1])/t**3,mk,color=c,mfc='w',ms=5,mew=1.2)
    b.set_xlim(150,270); b.set_ylim(0,1.15); b.set_xlabel(r'hohlraum temperature [eV]'); b.set_ylabel(r'ablation rate$\,/\,T_b^3$'); b.text(262,.985,'beryllium',color=MC['Be'][0],fontsize=8.5,ha='right'); b.text(262,.33,'aluminum',color=MC['Al'][0],fontsize=8.5,ha='right');
    for i,(me,s0,pt,th,si,pw) in enumerate(((34.56,.70,36.88,34.24,33.36,1.6),(42.53,2.5,45.06,42.05,41.51,1.68))):
        c0a.errorbar(i-.27,me,s0,fmt='s',color='k',ms=5,capsize=2.5,lw=1.1,label='measured' if i==0 else None)
        for dx,v,cc,mk,fc,n in((-.09,pt,OR,'D',OR,'patched'),(.09,th,BL,'o',BL,'this theory'),(.27,si,BL,'o','w','simulation')): c0a.errorbar(i+dx,v,.03*pw*v,fmt=mk,color=cc,mfc=fc,ms=4.5,capsize=2.5,lw=1.,label=n if i==0 else None)
    c0a.set_xlim(-.5,1.5); c0a.set_ylim(29,53); c0a.set_xticks([0,1],['Huo et al.','Li et al.']); c0a.tick_params(axis='x',length=0); c0a.set_ylabel('shock velocity [km/s]'); c0a.legend(loc='lower right',fontsize=6.5,handletextpad=.3,borderaxespad=.4)
    tag(c0a,'(a)',.03,.97); tag(a,'(b)',.03,.97); tag(b,'(c)',.03,.97); f.tight_layout(w_pad=.9); save(f,'fig_exp')
ALL3=dict(map=fig_map,front=fig_front,exactline=fig_exactline,lag5=fig_lag5,six=fig_six,exp=fig_exp,drive=g2.fig_drive,profiles=g2.fig_profiles)
if __name__=='__main__':
    for n in(sys.argv[1:] or ALL3): ALL3[n]()
