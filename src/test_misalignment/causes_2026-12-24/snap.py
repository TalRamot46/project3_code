from a3 import *
# From ONE snapshot (rho, p against m at time t): entropy -> shock speed at every mass -> trajectory of the shock before. No solution used.
def snap(i,ph,T):
    s=pv.Solution(i);P=s.P;g=P['g'];q=Run(i,ph).at(T);T=q['t'];mh,msh=front(P,q['mc'],q['p'],q['rho']);m=q['mc'];w=(m>1.25*mh)&(m<.93*msh)
    r0=P['rho0']*((1-P['om'])*m/P['rho0'])**(-P['om']/(1-P['om']));S=q['p']*q['rho']**-g
    D=np.sqrt(S*(g+1)/2*((g+1)/(g-1))**g*r0**(g-1));mm=m[w];md=(r0*D)[w];k=7;md=np.convolve(np.pad(md,k//2,mode='edge'),np.ones(k)/k,'valid')
    # integrate backwards from the snapshot: dt = dm/(rho0 D)
    c=np.polyfit(np.log(mm[-60:]),np.log(md[-60:]),1);mt=np.r_[mm,np.geomspace(mm[-1],msh,40)[1:]];mdt=np.r_[md,np.exp(np.polyval(c,np.log(mt[len(mm):])))]
    dt=np.diff(mt)*2/(mdt[1:]+mdt[:-1])*1e9;t=T-np.r_[np.cumsum(dt[::-1])[::-1],0]
    return s,mt,t,mdt
for i,ph,T in((3,'2T',2.),(3,'2T',50.),(1,'2T',2.),(5,'2T',2.),(6,'2T',2.),(5,'2T',50.),(3,'sn8',2.),(4,'2T',50.)):
    s,m,t,md=snap(i,ph,T);r=Run(i,ph);tt,ms=[],[]
    for k in range(len(r.t)):
        q=r.f(k);a,b=front(s.P,q['mc'],q['p'],q['rho'])
        if b>0 and q['t']>1e-4: 
            h=.5*np.median(q['p'][(q['mc']>.6*b)&(q['mc']<.85*b)]) if ((q['mc']>.6*b)&(q['mc']<.85*b)).any() else 0; j=np.where(q['p']>h)[0][-1] if h>0 else -1; tt.append(q['t']);ms.append(q['mc'][j] if j>0 else b)
    tt,ms=np.array(tt),np.array(ms);o=[]
    for f in(.002,.01,.03,.1,.3,.6):
        x=f*T
        if x<max(t[0],tt[0]) : continue
        o.append('%.3g ns: %.3f'%(x,np.interp(x,t,m)/np.exp(np.interp(np.log(x),np.log(tt),np.log(ms)))))
    print('T%d %s snapshot at %g ns: oldest matter at t=%.2g ns; reconstructed/actual m_s at'%(i,ph,T,t[0]),o)
