"""One snapshot of a radiation-driven run -> the complete drive.  No similarity solution, no opacity, no temperature is used: only rho, p, rho0(m), gamma."""
import os,sys; H=os.getcwd(); os.chdir('/home/claude/w/p3/src/test_misalignment/causes_2026-12-24'); sys.path[:0]=['.',H]; from a3 import *; from snapinv import *; os.chdir(H); from scipy.interpolate import UnivariateSpline
def shock(q,ms):
    p=q['p'];h=.5*np.median(p[(q['mc']>.6*ms)&(q['mc']<.85*ms)]);j=np.where(p>h)[0][-1];return np.interp(h,[p[j+1],p[j]],[q['mc'][j+1],q['mc'][j]])
def snapshot(i,ph,T,fm=1.25,tmin=None,cut=.95,sm=.003,noise=0,rng=None,blur=0,nn=45):
    s=pv.Solution(i);P=s.P;r=Run(i,ph);q=r.at(T);T=q['t'];mh,msh=front(P,q['mc'],q['p'],q['rho']);ms=shock(q,msh);m0=fm*mh if tmin is None else max(fm*mh,s.ms(tmin)); w=(q['mc']>m0)&(q['mc']<cut*ms);m,ro,p=q['mc'][w],q['rho'][w],q['p'][w]
    r0=lambda m:P['rho0']*((1-P['om'])*np.asarray(m)/P['rho0'])**(-P['om']/(1-P['om'])); eos=Ideal(P['g'],r0); x=np.log(m)
    if noise:                       # independent errors at nn points, then the same smoothing spline
        xn=np.linspace(m[0],m[-1],nn); l1=np.interp(xn,m,np.log(ro/r0(m)))+rng.normal(0,noise,nn); l2=np.interp(xn,m,np.log(p))+rng.normal(0,noise,nn); m=np.linspace(m[0],m[-1],400)
        l1=UnivariateSpline(xn,l1,k=3,s=nn*noise**2)(m); l2=UnivariateSpline(xn,l2,k=3,s=nn*noise**2)(m); ro,p=np.exp(l1)*r0(m),np.exp(l2)
    else:
        X=np.geomspace(m[0],m[-1],500); a=UnivariateSpline(x,np.log(ro/r0(m)),k=3,s=x.size*sm**2); b=UnivariateSpline(x,np.log(p),k=3,s=x.size*sm**2); ro,p,m=np.exp(a(np.log(X)))*r0(X),np.exp(b(np.log(X))),X
    return s,r,eos,T*1e-9,m,ro,p,ms,mh
def history(r,P,mst,ph):
    tt,pp,ms=[],[],[]
    for k in range(len(r.t)):
        q=r.f(k); a,b=front(P,q['mc'],q['p'],q['rho'])
        if b>0 and q['t']>1e-4 and ((q['mc']>.6*b)&(q['mc']<.85*b)).any(): s=shock(q,b); tt.append(q['t']); ms.append(s); pp.append(np.interp(mst,q['mc'],q['p']) if s>1.05*mst else np.nan)
    return map(np.array,(tt,pp,ms))
if __name__=='__main__':
    for i,ph,T in((1,'sn8',2.),(2,'sn8',2.),(3,'sn8',2.),(3,'sn8',50.),(5,'sn8',2.),(5,'sn8',50.),(6,'sn8',2.),(6,'sn8',50.),(4,'sn8',50.),(4,'2T',50.)):
        s,r,eos,T_,m,ro,p,ms,mh=snapshot(i,ph,T,tmin=({2.:.05,50.:1.}[T] if i==3 else None)); m1,t,Dd=path(eos,m,ro,p,T_,ms); a,b=drive(eos,m1,t,Dd,m,ro,p,n=350,robust=True); c,d=drive(eos,m1,t,Dd,m,ro,p,n=350,late=False,robust=True)
        tt,pp,mm=history(r,s.P,m[0],ph); g=np.isfinite(pp); tr=lambda x:np.exp(np.interp(np.log(x*1e9),np.log(tt[g]),np.log(pp[g]))); K=lambda a:(a>1.2*t[0])&(a*1e9>tt[g][0]); e=b[K(a)]/tr(a[K(a)])-1; e2=d[K(c)]/tr(c[K(c)])-1
        k=(tt>1.2*t[0]*1e9)&(tt<=T*1.001); pe=np.interp(tt[k]*1e-9,t,m1)/mm[k]-1
        print('T%d %s snapshot at %g ns | m*/m_s %.3f, eps %.3f | path back to %.3g ns, rms %.2f%% | drive %.3g-%.3g ns: p falls from %.3g to %.3g Mbar, rms %.2f%% max %.1f%% | from the path alone to %.3g ns (%.2f T), rms %.2f%%'%(i,ph,T,m[0]/ms,mh/ms,t[0]*1e9,100*np.sqrt(np.mean(pe**2)),a.min()*1e9,a.max()*1e9,b[0]/1e12,b[-1]/1e12,100*np.sqrt(np.mean(e**2)),100*abs(e).max(),c.max()*1e9,c.max()/T_,100*np.sqrt(np.mean(e2**2))),flush=True)
