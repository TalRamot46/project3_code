import sys; from kin import *
def J2(p,T,t0):
    return dbl(p,T,t0,2500)
def pair(i,T,a,b):
    """lag of run a relative to run b from the two front pressures, both constant in p/p_f before their common first time; missing impulse"""
    s=pv.Solution(i);P=s.P;e=(1-P['om'])/(2-P['om']);pf=lambda t:s.psh*np.asarray(t)**s.ts;q={}
    for ph in(a,b):
        t,m,p=hist(i,ph); q[ph]=(t,p)
        if t[-1]<.97*T: return None
    t0=max(q[a][0][0],q[b][0][0],1e-3 if i!=4 else .3);f={}
    for ph in(a,b):
        t,p=q[ph];k=t>=t0;f[ph]=I(t[k],p[k],pf)
    A,Ia=J2(f[a],T,1e-6*T if i!=4 else .3);B,Ib=J2(f[b],T,1e-6*T if i!=4 else .3);return 100*(1-(A/B)**e),100*(1-Ia/Ib)
def budget():
    o=[]
    for i,T in((1,2.),(2,2.),(3,2.),(4,2.),(5,2.),(6,2.),(1,20.),(2,20.),(3,50.),(4,50.),(5,50.),(6,50.)):
        s=pv.Solution(i);E={ph:pv.errors(s,path(i,ph),T) for ph in('chi1000','2T','sn8')}
        for n,a,b in(('eq','2T','chi1000'),('tr','sn8','2T')):
            if E[a] is None or E[b] is None: continue
            try:r=pair(i,T,a,b)
            except Exception as x:r=None
            if r: o.append((i,T,n,r[0],100*(E[a][0]-E[b][0]),r[1])); print('T%d %g ns %s: impulse %.2f run %.2f | missing impulse %.2f%%'%o[-1])
    return o
if __name__=='__main__':
    B=budget()
    print('patching, piston at the heat front with p_f: closed form / hydro')
    PT=[]
    for i,h in((1,1.033),(2,.697),(5,1.012),(6,.840)):
        s=pv.Solution(i);e=.5;q=-np.log((s.Pi(2.2)-1)/(s.Pi(2/1.1)-1))/np.log(1.21);K=(1+s.ts)*(2+s.ts)/((1+s.ts-q)*(2+s.ts-q));x=s.Pi(2.)-1;PT.append((i,100*e*K*x,100*h*x));print('  T%d q %.3f 1+tau_s %.3f 2eta %.3f eK %.2f hydro %.2f ; lag %.2f / %.2f'%(i,q,1+s.ts,-2*s.eta,e*K,h,100*e*K*x,100*h*x))
    for i in range(1,7):
        s=pv.Solution(i);t=2.;m=np.linspace(s.mf(t),.9999*s.ms(t),4000);q=s.sh(m/s.ms(t)*s.xs);v=s.vsh*t**s.c1*q[0];p=s.psh*t**s.ts*q[2];c=np.sqrt(s.P['g']*p*v);y=np.trapezoid(v/c,m)*1e9/t;print('T%d sound crossing/t %.3f; (1+ts)/(2eta) %.2f; -2ts/a %.3f; (1+ts)/a %.3f; 2/(g(2+ts)) %.3f'%(i,y,(1+s.ts)/(-2*s.eta),-2*s.ts/s.a,(1+s.ts)/s.a,2/s.P['g']/(2+s.ts)))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt,paper_style as ps;from matplotlib.lines import Line2D
    with plt.rc_context(dict(ps.RC,**{'axes.grid':False,'lines.linewidth':1.3})):
        fig,(a,b)=plt.subplots(1,2,figsize=(7.,3.05))
        x=np.array([.1,20]);a.fill_between(x,x/1.25,x*1.25,color='.9',lw=0,zorder=0);a.plot(x,x,color='.55',lw=.8,zorder=1);a.set_xscale('log');a.set_yscale('log');a.set_xlim(.12,9);a.set_ylim(.12,9);[z.set_major_formatter(plt.FuncFormatter(lambda v,_:'%g'%v)) or z.set_minor_formatter(plt.NullFormatter()) or z.set_major_locator(plt.FixedLocator([.2,.5,1,2,5])) for z in(a.xaxis,a.yaxis)]
        for i,T,n,l,r,_ in B:
            if i==4 and n=='eq': continue
            late=T>2;a.plot([r],[l],pv.MARK[i],ms=5.5,color=pv.COL[i] if late else 'white',mec=pv.COL[i],mew=1.2,zorder=5 if n=='eq' else 4,alpha=1)
            if n=='tr': a.plot([r],[l],'.',ms=2.2,color='white' if late else pv.COL[i],zorder=6)
        a.set_xlabel('shock lag of the run (%)');a.set_ylabel('shock lag from the front pressure (%)')
        for i,T in((3,2.),(3,50.),(5,2.),(5,50.),(1,2.),(1,20.)):
            if T==50 and i==3:
                s=pv.Solution(3);q=Run(3,'2T').at(50.);m=q['mc'];ra,_,pa=s.profile(m,q['t']);rr=q['rho']/ra*(pa/q['p'])**(1/1.25)
                l1=series_lag(3,'chi1000',[1.96])[0];l2=series_lag(3,'2T',[1.96])[0];lT=(1-(1-l2)/(1-l1))*25**-(1+s.ts)      # from 2 ns with the memory law
            else:
                s,m,S,_=sigma_ratio(i,T);rr=S**(-1/s.P['g'])
                l1=series_lag(i,'chi1000',[T*.98])[0];l2=series_lag(i,'2T',[T*.98])[0];lT=1-(1-l2)/(1-l1)
            w=(m>1.25*s.mf(T))&(m<.9*s.ms(T));y=np.convolve(np.pad(rr,10,mode='edge'),np.ones(21)/21,'valid');X=m[w]/s.ms(T);b.plot(X,100*(y[w]-1),color=pv.COL[i],ls='-' if T==2 else (0,(4,1.2)))
            lo=max(X.min(),(.03/T)**s.a if i in(1,3) else (.25/T)**s.a);z=np.geomspace(lo,.9,60);law=lambda z:100*(-2*s.ts/s.a/s.P['g']*lT*z**(-(1+s.ts)/s.a));b.plot(z,law(z),color='black',lw=1.1,ls=(0,(1,1.4)),zorder=6)
            pts=np.array([.05,.1,.2,.4,.7]);ok=pts>=lo;print('T%d %g lag %.4f'%(i,T,lT),'m/m_s',pts[ok],'run',np.round(100*np.interp(pts[ok],X,y[w]-1),1),'law',np.round(law(pts[ok]),1))
        b.set_xscale('log');b.set_xlim(.008,1);b.set_ylim(0,20);b.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:'%g'%v));b.yaxis.set_major_locator(plt.MultipleLocator(5));b.set_xlabel(r'$m/m_s(t)$');b.set_ylabel('density error of the shocked matter (%)')
        for ax,l in((a,'a'),(b,'b')): ax.text(-.005,1.03,'(%s)'%l,transform=ax.transAxes,fontsize=ps.LETTER_SIZE)
        h=[Line2D([],[],color=pv.COL[i],marker=pv.MARK[i],ms=5,mec='white',mew=.5) for i in range(1,7)]
        fig.legend(h,['Test %d'%i for i in range(1,7)],loc='upper center',ncol=6,fontsize=8.5,frameon=False,bbox_to_anchor=(.5,1.01),columnspacing=1.6)
        b.legend([Line2D([],[],color='.3'),Line2D([],[],color='.3',ls=(0,(4,1.2))),Line2D([],[],color='black',ls=':',lw=.9)],['2 ns','20 or 50 ns','analytic'],fontsize=8,loc='upper right')
        fig.subplots_adjust(left=.085,right=.99,bottom=.15,top=.85,wspace=.24);fig.savefig('pressure_response.pdf');fig.savefig('pressure_response.png',dpi=150)
