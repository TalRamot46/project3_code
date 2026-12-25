"""Density alone + the time T since the start: the pressure at t=T is taken from the self-similar profile whose exponent follows from the reconstructed path itself (fixed point)."""
from rad import *; from scipy.integrate import solve_ivp; from scipy.optimize import brentq; import functools
def prof(n,g,om):
    """p/p_s against m/m_s of the self-similar shock with surface pressure ~ t^n; from the shock inward.  y=m/m_s, a=exponent"""
    a=(2+n)*(1-om)/(2-om); w=om/(1-om); cv=w*a; cu=n+1-a
    # v=t^cv V(y), u=t^cu U, p=t^n P, m=t^a y : cv V - a y V' = U' ; cu U - a y U' = -P'; P V^g = S, S ~ y^s
    V1=(g-1)/(g+1); P1=2/(g+1)*a*a; U1=2/(g+1)*a; s=(n+g*cv)/a
    def f(ly,q):
        y=np.exp(ly); P,U=q; S=P1*V1**g*y**s; V=(S/P)**(1/g)
        # V'/V=(s/y-P'/P)/g ; two linear equations for P',U' : U'=cv V-a y V' ; P'=a y U'-cu U
        # U'=cv V-(a V/g)(s-yP'/P); P'=a y U'-cu U
        A=a*V*y/(g*P); Pp=(a*y*(cv*V-a*V*s/g)-cu*U)/(1-a*y*A); Up=cv*V-a*V*s/g+A*Pp; return [y*Pp,y*Up]
    q=solve_ivp(f,[0,np.log(1e-3)],[P1,U1],rtol=1e-9,atol=1e-12,dense_output=True); return lambda y:q.sol(np.log(np.clip(y,1e-3,1)))[0]/P1
def density_only(eos,m,ro,T,ms,om,nit=40):
    g=eos.g; n=-.4; a0=(2+n)*(1-om)/(2-om)
    for it in range(nit):
        p=prof(n,g,om)(m/ms); D=eos.D(m,ro,p); me=np.r_[m,ms]; D1=np.sqrt((g+1)/2/eos.r0(np.array([ms])))[0]; q=np.r_[eos.r0(m)*D,eos.r0(np.array([ms]))[0]*D1]; I=np.r_[np.cumsum((np.diff(me)*.5*(1/q[1:]+1/q[:-1]))[::-1])[::-1],0]   # times with p_s=1
        t0=a0*m[0]/q[0]; k=(I[0]+t0)/T; t=T-I/k; ps=k*k                                     # speeds x k -> total time T
        aT=(q[-1]*k)*T/ms; nn=aT*(2-om)/(1-om)-2; j=max(8,np.searchsorted(t,2.5*t[0])); a0=np.polyfit(np.log(t[:j]),np.log(me[:j]),1)[0]
        if abs(nn-n)<1e-6: break
        n=.5*n+.5*np.clip(nn,-.75,1)
    return p*ps,n,t[0]
if __name__=='__main__':
    for i,ph,T in((1,'sn8',2.),(2,'sn8',2.),(3,'sn8',2.),(5,'sn8',2.),(5,'sn8',50.),(6,'sn8',2.),(6,'sn8',50.),(4,'sn8',50.)):
        s,r,eos,T_,m,ro,p,ms,mh=snapshot(i,ph,T,tmin=.05 if i==3 else None); p2,n,t0=density_only(eos,m,ro,T_,ms,s.P['om'])
        m1,t,Dd=path(eos,m,ro,p2,T_,ms); a,b=drive(eos,m1,t,Dd,m,ro,p2,n=350,robust=True)
        tt,pp,mm=history(r,s.P,m[0],ph); g=np.isfinite(pp); tr=lambda x:np.exp(np.interp(np.log(x*1e9),np.log(tt[g]),np.log(pp[g]))); K=(a>1.2*t[0])&(a*1e9>tt[g][0]); e=b[K]/tr(a[K])-1; k=(tt>1.2*t[0]*1e9)&(tt<=T*1.001); pe=np.interp(tt[k]*1e-9,t,m1)/mm[k]-1
        print('T%d %g ns, density alone: n=%.3f (solution %.3f) | pressure at T: rms %.2f%% | path rms %.2f%% | drive rms %.2f%% max %.1f%%'%(i,T,n,s.ts,100*np.sqrt(np.mean((p2/p-1)**2)),100*np.sqrt(np.mean(pe**2)),100*np.sqrt(np.mean(e**2)),100*abs(e).max()),flush=True)
