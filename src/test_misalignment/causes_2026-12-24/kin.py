from mom import *
from scipy.signal import savgol_filter
def series_lag(i,ph,t):
    """smoothed shock mass of a run at times t (stored series; Test 3: 2 ns run)"""
    s=pv.Solution(i);return pv.lag_series(s,ph,t)
def sigma_ratio(i,T,num='2T',den='chi1000'):
    s=pv.Solution(i);g=s.P['g'];o=[]
    if i==3:
        def fr(ph):
            d=np.load(R+"misalignment/test3_on_the_solver/runs/cold_2T_30K%s.npz"%('_chi1000' if ph=='chi1000' else ''));m=d['m'][-1].astype(float);return m-np.diff(m,prepend=0)/2,d['rho'][-1].astype(float),d['p'][-1].astype(float)
    else:
        def fr(ph): q=Run(i,ph).at(T);return q['mc'],q['rho'],q['p']
    a,b=fr(num),fr(den);S=lambda q:q[2]*q[1]**-g;m=a[0]
    return s,m,S(a)/np.interp(m,b[0],S(b)),a[1]/np.interp(m,b[0],b[1])
if __name__=='__main__':
    print('kinematic relation: 1 - Sigma/Sigma_ref at the mass shocked at t_s = (2/a)(l + dl/dln t); asymptotic law with l(T) only: (-2 tau_s/a) l(T) (m/m_s)^-((1+tau_s)/a)')
    for i,T in((3,2.),(1,2.),(5,2.),(6,2.),(1,20.),(5,50.),(6,50.),(4,50.)):
        s,m,S,rr=sigma_ratio(i,T);a=s.a;ts=np.array([.03,.1,.2,.3,.5,1.,1.6,5.,15.,35.]);ts=ts[ts<.85*T]
        t=np.geomspace(.02,T,80);l1=series_lag(i,'chi1000',t);l2=series_lag(i,'2T',t);l=1-(1-l2)/(1-l1);ok=np.isfinite(l);L=np.polyfit(np.log(t[ok]),np.log(np.maximum(l[ok],1e-5)),4);f=lambda x:np.exp(np.polyval(L,np.log(x)));dl=lambda x:(f(x*1.05)-f(x/1.05))/(2*np.log(1.05))
        lT=np.interp(np.log(T),np.log(t[ok]),l[ok]);print('T%d %g ns l=%.4f a=%.3f'%(i,T,lT,a))
        for x in ts:
            mm=s.ms(x)*(1-f(x))
            if mm<1.25*s.mf(T): continue
            w=(m>mm*.96)&(m<mm*1.04);meas=1-np.median(S[w]);print('    t_s %5.2f ns m/m_s %.3f: run %.4f | (2/a)(l+l\') %.4f | asymptotic %.4f || density run %+.4f, asymptotic %+.4f'%(x,mm/s.ms(T),meas,2/a*(f(x)+dl(x)),-2*s.ts/a*lT*(mm/s.ms(T))**(-(1+s.ts)/a),np.median(rr[w])-1,-2*s.ts/a/s.P['g']*lT*(mm/s.ms(T))**(-(1+s.ts)/a)))
