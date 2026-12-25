"""One snapshot (rho and p against m at the time T) -> the complete earlier flow of the matter that is present.
1. entropy of each element + Hugoniot -> speed D(m) of the shock that crossed it; 2. dt = dm/(rho0 D) -> path of the shock;
3. characteristics from the shock path AND from the pressure at t = T -> p(m*,t) for all t up to T (m* = innermost element).
Without step 3's second condition only the drive before z0*T is found (cinv.py)."""
import numpy as np
from scipy.interpolate import PchipInterpolator as PI
class Ideal:
    """strong shock, ideal gas; rho0(m) function"""
    def __init__(s,g,rho0): s.g=g; s.r0=rho0 if callable(rho0) else (lambda m:np.full_like(np.asarray(m,float),rho0))
    def D(s,m,rho,p): g=s.g; r0=s.r0(m); return np.sqrt(p*(g+1)/2/r0*((g+1)/(g-1)*r0/rho)**g)
    def hug(s,m,D): g=s.g; r0=s.r0(m); return 2/(g+1)*r0*D**2,2/(g+1)*D,r0*(g+1)/(g-1)      # p,u,rho
    def label(s,m,rho,p): return np.log(p*rho**-s.g)                                         # entropy label
    def C(s,lab,p): return np.sqrt(s.g*p*(p*np.exp(-lab))**(1/s.g))                          # Lagrangian sound speed rho*c
    def rho(s,lab,p): return (p*np.exp(-lab))**(1/s.g)
def path(eos,m,rho,p,T,ms=None):
    """shock path from the snapshot: times at which the masses m were shocked (m ascending, last = shock)"""
    D=eos.D(m,rho,p); q=eos.r0(m)*D; ms=m[-1] if ms is None else ms
    w=1/q; c=np.polyfit(np.log(m[-max(4,m.size//12):]),np.log(q[-max(4,m.size//12):]),1)
    if ms>m[-1]*(1+1e-9): x=np.linspace(m[-1],ms,12)[1:]; m=np.r_[m,x]; q=np.r_[q,np.exp(np.polyval(c,np.log(x)))]; w=1/q
    dt=np.diff(m)*.5*(w[1:]+w[:-1]); return m,T-np.r_[np.cumsum(dt[::-1])[::-1],0],q/eos.r0(m)
def drive(eos,m,t,D,mT,rhoT,pT,n=500,mstar=None,late=True,out_fields=False,robust=False):
    """p(m*,t).  (m,t,D): path. (mT,rhoT,pT): snapshot. late=False: only the shock path is used"""
    T_=t[-1]; lt=np.log(t); tt=np.geomspace(t[0],T_,n); ltt=np.clip(np.log(tt),lt[0],lt[-1]); M0=PI(lt,m)(ltt); M0[-1]=m[-1]; Ds=np.exp(PI(lt,np.log(D))(ltt))
    P0,U0,R0=eos.hug(M0,Ds); lab0=eos.label(m,*[eos.hug(m,D)[k] for k in(2,0)]); Li=PI(m,lab0); L=lambda x:Li(np.clip(x,m[0],m[-1])); Pi_=PI(mT,np.log(pT))
    PT0=lambda x:np.exp(Pi_(np.clip(x,mT[0],mT[-1]))); corr=np.log(P0[-1]/PT0(m[-1])); PT=lambda x:PT0(x)*np.exp(corr*np.exp(-(m[-1]-x)/(.03*m[-1])))   # continuous at the shock
    ms_=m[0] if mstar is None else mstar; A=[tt.copy(),M0.copy(),P0.copy(),U0.copy()]; out=[]; F=[[a.copy() for a in A]] if out_fields else None
    Cf=lambda M,P:eos.C(L(np.maximum(M,m[0])),P)
    for k in range(6*n):
        T1,M1,P1,U1=A
        if T1.size>1:
            Ta,Ma,Pa,Ua=T1[:-1],M1[:-1],P1[:-1],U1[:-1]; Tb,Mb,Pb,Ub=T1[1:],M1[1:],P1[1:],U1[1:]; Ca,Cb=Cf(Ma,Pa),Cf(Mb,Pb); C1,C2=Ca,Cb
            for it in range(3):
                x=(Ma+C1*Ta-Mb+C2*Tb)/(C1+C2); y=Ma-C1*(x-Ta); u=(Pb-Pa+C1*Ua+C2*Ub)/(C1+C2); q=np.maximum(Pa+C1*(u-Ua),1e-30); Cn=Cf(y,q); C1=.5*(Ca+Cn); C2=.5*(Cb+Cn)
            bad=~(np.isfinite(x)&np.isfinite(q)&(x>=Ta-.05*(Tb-Ta)-1e-12*T_)&(x<=Tb+.05*(Tb-Ta)+1e-12*T_))
            if robust and bad.any():                 # weak crossings (noise): average instead of stopping
                th=.5*(Ta+Tb); uz=(Pb-Pa+Ca*Ua+Cb*Ub)/(Ca+Cb); pz=np.clip(Pa+Ca*(uz-Ua),.3*np.minimum(Pa,Pb),3*np.maximum(Pa,Pb)); yz=np.minimum(.5*(Ma-Ca*(th-Ta)+Mb-Cb*(Tb-th)),np.maximum(Ma,Mb))
                x,y,q,u=[np.where(bad,z1,z0) for z1,z0 in((th,x),(yz,y),(pz,q),(uz,u))]; bad=~(np.isfinite(x)&np.isfinite(q))
            if bad.any(): j=np.argmax(bad); x,y,q,u,Tb,Mb,Pb=[z[:j] for z in(x,y,q,u,Tb,Mb,Pb)]; late=False
        else: x=y=q=u=Tb=Mb=Pb=np.zeros(0)
        if late and T1[-1]<T_*(1-1e-12):              # C- from the last node to t = T, where p is known (every second level)
            tl,ml,pl,ul=T1[-1],M1[-1],P1[-1],U1[-1]; Cl=Cf(ml,pl); Cc=Cl
            for it in range(4): mb=ml-Cc*(T_-tl); pb=PT(mb); Cc=.5*(Cl+Cf(mb,pb))
            ub=ul+(pb-pl)/Cc; Tb,Mb,Pb=np.r_[Tb,tl],np.r_[Mb,ml],np.r_[Pb,pl]; x,y,q,u=np.r_[x,T_],np.r_[y,mb],np.r_[q,pb],np.r_[u,ub]
        if x.size==0: break
        hit=(y<=ms_)&(Mb>ms_)
        for j in np.where(hit)[0]: w=(Mb[j]-ms_)/(Mb[j]-y[j]); out.append((Tb[j]+w*(x[j]-Tb[j]),Pb[j]+w*(q[j]-Pb[j])))
        ok=y>ms_
        if not ok.any(): break
        i0=np.argmax(ok); A=[z[i0:] for z in(x,y,q,u)]
        if out_fields: F.append([z.copy() for z in A])
        if A[0].size<2 and not late: break
    o=np.array(sorted(out)); return (o[:,0],o[:,1],F) if out_fields else (o[:,0],o[:,1])
class MG:
    """Mie-Grueneisen on Us=c0+s u, Gamma/v const (G=Gamma0*rho0); cold start.  Isentropes: p = (K+F(v)) exp(-G v)"""
    def __init__(s,c0,sl,G0,rho0):
        s.c0,s.s,s.rho0,s.G=c0,sl,rho0,G0*rho0; v0=1/rho0; eta=np.linspace(-.6,.999/sl,60001); s.v=(v0*(1-eta))[::-1]; n=eta[::-1]; q=1-sl*n
        pH=np.where(n>0,rho0*c0**2*n/q**2,rho0*c0**2*n); dp=np.where(n>0,-rho0**2*c0**2*(1+sl*n)/q**3,-rho0**2*c0**2); de=np.where(n>0,-(rho0*c0**2*(1+sl*n)/q**3*n+pH)/2,-rho0*c0**2*n)
        w=(dp-s.G*de)*np.exp(s.G*s.v); s.F=np.r_[0,np.cumsum(.5*(w[1:]+w[:-1])*np.diff(s.v))]; s.F-=np.interp(v0,s.v,s.F); s.pH,s.dp,s.de=pH,dp,de
        k=n>1e-4; s.KH=(pH*np.exp(s.G*s.v)-s.F)[k][::-1]; s.vH=s.v[k][::-1]      # label on the Hugoniot, ascending compression
    def r0(s,m): return np.full_like(np.asarray(m,float),s.rho0)
    def label(s,m,rho,p): v=1/np.asarray(rho); return p*np.exp(s.G*v)-np.interp(v,s.v,s.F)
    def D(s,m,rho,p): K=s.label(m,rho,p); v=np.interp(K,s.KH,s.vH); n=1-v*s.rho0; return s.c0/(1-s.s*n)
    def hug(s,m,D): u=(D-s.c0)/s.s; n=u/D; return s.rho0*D*u,u,s.rho0/(1-n)
    def _v(s,lab,p):
        lab,p=np.broadcast_arrays(np.asarray(lab,float),np.asarray(p,float)); lo=np.full(lab.shape,s.v[0]); hi=np.full(lab.shape,s.v[-1])
        for _ in range(45): mid=.5*(lo+hi); q=(lab+np.interp(mid,s.v,s.F))*np.exp(-s.G*mid); up=q>p; lo=np.where(up,mid,lo); hi=np.where(up,hi,mid)
        return .5*(lo+hi)
    def rho(s,lab,p): return 1/s._v(lab,p)
    def C(s,lab,p): v=s._v(lab,p); return np.sqrt(np.maximum(-(np.interp(v,s.v,s.dp)-s.G*np.interp(v,s.v,s.de)-s.G*p),1e-300))
