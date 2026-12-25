from base import *
from scipy.integrate import quad
print('1. shock lag from the stored time series (smoothed) against the frame value')
for i in range(1,7):
    s=pv.Solution(i)
    for t in ((2.,) if i==3 else (2.,20. if i<3 else 50.)):
        o=[]
        for ph in('chi1000','2T'):
            try:o.append('%s series %.4f frame %.4f'%(ph,pv.lag_series(s,ph,[t])[0],pv.errors(s,path(i,ph),t)[0]))
            except Exception as e:o.append(ph+' '+repr(e)[:50])
        print('  ',i,t,o)
print('2. solution: optical depth of the shocked region (m_f..m_s) when the oldest surviving matter was shocked')
def tau_sh(s,t):
    P=s.P;mf,ms=s.mf(t),s.ms(t);
    if mf>=ms: return np.nan
    m=np.linspace(mf*1.0001,ms*.9999,400);q=s.sh(m/ms*s.xs);rho=1/(s.vsh*t**s.c1*q[0]);p=s.psh*t**s.ts*q[2];e=p/rho/s.r;T=(e/P['f']*rho**P['mu'])**(1/P['be'])
    k=P['k0']*T**-P['al']*rho**P['la'];return np.trapezoid(k,m),T.min()*100,T.max()*100
for i in range(1,7):
    s=pv.Solution(i)
    for t in((2.,20.) if i<3 else (2.,50.)):
        to=t*(s.mf(t)/s.ms(t))**(1/s.a); a=tau_sh(s,to); print('   T%d at %g ns: oldest shocked at %.3g ns (t/t_eq then %.2g, OD ablated %.2g): OD shocked then %.3g, T_sh %.1f-%.1f eV; OD shocked now %.3g; ablated now %.3g'%(i,t,to,s.equil(to),s.depth(to),*a,tau_sh(s,t)[0],s.depth(t)))
    x=np.geomspace(1e-6,1,200);v=np.array([ (tau_sh(s,z) or [np.nan]) if np.isscalar(tau_sh(s,z)) else tau_sh(s,z)[0] for z in x],float); 
    for lev in(1,10,100):
        k=np.where(v>lev)[0]; print('      OD shocked > %d after %.2g ns'%(lev,x[k[0]] if len(k) else np.nan),end='')
    print()
print('3. Test 3: entropy of the elements between merges')
s=pv.Solution(3)
for ph in('2T','sn8','imc1'):
    r=Run(3,ph); n=np.array([len(r.f(k)['mc']) for k in range(len(r.t))]); ch=[r.t[k] for k in range(1,len(n)) if not np.array_equal(r.f(k)['mr'][:50],r.f(k-1)['mr'][:50]) or n[k]!=n[k-1]]
    print('  ',ph,'mesh changes at',np.round(ch,2))
    for a,b in((2.3,7.3),(8,28),(30,39.5),(30,50)):
        q,Q=r.at(a),r.at(b); 
        if len(q['mc'])!=len(Q['mc']): print('    mesh differs',a,b); continue
        S=lambda z:np.log(z['p'])-1.25*np.log(z['rho']); w=(q['mc']>1.5*s.mf(b))&(q['mc']<.85*s.ms(a)); d=(S(Q)-S(q))[w]; print('    %g-%g ns: median %+.5f max %.5f 99%% %.5f'%(q['t'],Q['t'],np.median(d),np.abs(d).max(),np.quantile(np.abs(d),.99)))
print('4. relay Test 3'); f=R+"misalignment/test3_photon_leakage/runs/long_relay_2T.npz"
for t in(2.,10.,50.): print('  ',t,pv.errors(s,f,t)[:2], pv.errors(s,path(3,'2T'),t)[:2])
