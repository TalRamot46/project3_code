"""Locally self-similar family with full transport and two temperatures, dense wall.  Parameter That=t^eta (natural units).
 scaled fields x=m/mhat..., flux in units 1/That, energy density W in units T0^4.  Local exponents cm,cv are given."""
from ss import *
L_.setf.argtypes=[ct.c_int,A_,A_]; L_.setc.argtypes=[ct.c_int,D_,D_,A_,A_,A_]; _Z=np.zeros(2)
LQ=np.linspace(-26.,-.04,1300)
XQ,WQ=np.polynomial.legendre.leggauss(8); XQ=.5*(1+XQ); WQ=.5*WQ
import numba
@numba.njit(cache=True)
def _sweep(d,S,Wb,XQ,WQ):
    n=S.size; J=np.zeros(n);H=np.zeros(n);Jo=0.
    for a in range(XQ.size):
        m,w=XQ[a],WQ[a]; I=.5*Wb; J[0]+=w*I;H[0]+=w*m*m*I
        for k in range(n-1):
            q=d[k]/m; ex=np.exp(-q)
            if q<1e-3: g=.5*q-q*q/6;b=.5*q-q*q/3
            else: g=1-(1-ex)/q;b=(1-ex)/q-ex
            I=I*ex+.5*(S[k]*b+S[k+1]*g); J[k+1]+=w*I;H[k+1]+=w*m*m*I
        I=.5*S[-1]; J[-1]+=w*I;H[-1]+=w*m*m*I
        for k in range(n-2,-1,-1):
            q=d[k]/m; ex=np.exp(-q)
            if q<1e-3: g=.5*q-q*q/6;b=.5*q-q*q/3
            else: g=1-(1-ex)/q;b=(1-ex)/q-ex
            I=I*ex+.5*(S[k+1]*b+S[k]*g); J[k]+=w*I;H[k]+=w*m*m*I
        Jo+=w*m*I
    return J,H,Jo
class Loc:
    w=.75; rt=1e-6
    def __init__(s,M,That,cm,cv,S0,bath=1.,xe=.01,xa=.05,mode='transport',guess=None,tol=1e-5,verbose=0,exps=None):
        if exps is None: L_.setc(0,0.,1.,_Z,_Z,_Z)
        else: L_.setc(LQ.size,LQ[0],LQ[1]-LQ[0],*[np.ascontiguousarray(q,float) for q in exps])
        s.M,s.Th,s.cm,s.cv,s.xe,s.xa=M,That,cm,cv,xe,xa; s.cp=2*cm+cv-2; s.Wb=1+2*bath*S0/That; s.mode=mode; s.f0=1/3; s.bs=.25 if mode=='transport' else .5; s.as_=.25 if mode=='transport' else .5
        s.F=(np.array([-60.,0.]),np.array([1/3,1/3])); xf=.6 if guess is None else guess.xf
        if guess is not None and mode=='transport': s.F,s.f0,s.bs=guess.F,guess.f0,guess.bs
        s.rtol=1e-6
        for it in range(40 if mode=='transport' else 1):
            L_.setf(s.F[0].size,s.F[0],s.F[1]); x0=xf; s.rtol=[1e-3,3e-4,1e-4][it] if (it<3 and mode=='transport') else 2e-6; xf=s.root(xf)
            if mode!='transport': s.W0=s.Wt0/s.f0; s.BB=np.array([s.Wt0*3]); break
            s.sweep(); d=abs(xf/x0-1)
            if verbose: print('   it',it,'xf %.6f Pf %.6f bs %.5f'%(xf,s.Pf,s.bs))
            if it and d<tol: break
        s.xf=xf
    def start(s,Pf,xf):
        # deep foot: Sigma=cm xf (1+1/r) Pf V, W=Sigma/(That sqrt f) , T4 negligible or equilibrium: solve dSigma/dtau=That (W-T4)
        r=s.M['r']; f=np.interp(-60,*s.F); V=1e-11
        lq=np.log(1e-14); th=Tf(s.M,Pf,V); Z=s.cm*xf*(1+1/r)*Pf*V; W=Z/(s.Th*np.sqrt(f)); 
        # mass behind the start: q xf = int dtau/K, K~V^-(al(1-mu)/b+lam), V~exp(tau/sqrt f)
        p=s.M['al']*(1-s.M['mu'])/s.M['b']+s.M['lam']; q=np.sqrt(f)/(s.Th*p*Kf(s.M,Pf,V)*xf); return [np.log(q),np.log(V),-s.cm*xf*V,Pf,Z,f*W]
    def shoot(s,xf,P,dense=False): return go(2,par(s.M,s.cm,s.cv,xf,s.Th),0.,s.start(P,xf),1e6,np.log(1-s.xe),h0=1e-3,dense=dense,rt=s.rt)
    def crit(s,xf,g=None):
        low=lambda P:s.shoot(xf,P)[0] in(1,2,3); s.Pf=bis(low,.1 if g is None else g*.97,.4 if g is None else g*1.03,tol=1e-14); st,o=s.shoot(xf,s.Pf,True); s.o=o; s.xf=xf; return s.ext()
    def ext(s):
        o=s.o; x=1-np.exp(o[:,1]); xa=s.xa
        if x[-1]>.9*xa: s.bad=True; return None
        i=lambda v,k:np.interp(v,x[::-1],o[::-1,k]); V=lambda v:np.exp(i(v,2)); K=[Kf(s.M,i(v,4),V(v)) for v in(xa,2*xa)]; z=np.log(K[1]/K[0])/np.log(2); Z=[i(v,5) for v in(xa,2*xa)]; ta=K[0]*xa*s.xf/(1+z); g_=2**(1-s.M['mu']); s.S0=(g_*Z[0]-Z[1])/(g_-1); s.ta=ta; s.Wt0=i(xa,6)+ta*(s.S0+(Z[0]-s.S0)*(1+z)/(2+z)); s.z=z; s.taus=i(xa,0)+ta; return s.Wt0
    def bc(s,xf):
        g=s.Pf if hasattr(s,'Pf') else None
        try: r=s.crit(xf,g)
        except Exception: r=s.crit(xf)
        if r is None: return -9.
        W0=s.Wt0/s.f0; return s.S0/s.Th-(s.as_*s.Wb-s.bs*W0)
    def root(s,x):
        a=x; fa=s.bc(a); k=0
        st=1.01 if fa<0 else 1/1.01
        while True:
            b=a*st; fb=s.bc(b)
            if fa*fb<0: break
            a,fa=b,fb; st=st**1.5; k+=1
            if k>40: raise RuntimeError('root')
        for _ in range(40):
            c=b-fb*(b-a)/(fb-fa) if _%5<4 else .5*(a+b); 
            if not min(a,b)<c<max(a,b): c=.5*(a+b)
            fc=s.bc(c)
            if fa*fc<0: b,fb=c,fc
            else: a,fa=c,fc
            if abs(b/a-1)<s.rtol or abs(fc)<1e-10: break
        s.bc(c); return c
    def grid(s,n=1500):
        """fields versus optical depth from the surface, corona x<xa from power laws"""
        o=s.o; x=1-np.exp(o[:,1]); k=x>s.xa; V=np.exp(o[k,2]); P=o[k,4]; tau=s.taus-o[k,0]; T4=Tf(s.M,P,V)**4; lq=o[k,1]; Z=o[k,5]; ks=T4[-1]; g=np.log(np.interp(2*s.xa,x[k][::-1],T4[::-1])/ks)/np.log(2)
        xc=np.geomspace(s.xa,1e-7,60)[1:]; tc=s.ta*(xc/s.xa)**(1+s.z); T4c=ks*(xc/s.xa)**min(max(g,-.3),.3) if 0 else ks+(T4[-1]-np.interp(2*s.xa,x[k][::-1],T4[::-1]))*(1-xc/s.xa)
        return np.r_[0,tc[::-1],tau[::-1]],np.r_[T4c[-1],T4c[::-1],T4[::-1]],np.r_[-1e-9,np.log(1-xc[::-1]),lq[::-1]]
    def sweep(s):
        t,B,lq=s.grid(); t,i=np.unique(t,return_index=True); B,lq=B[i],lq[i]; tm=min(t[-1],s.taus); T=np.unique(np.r_[np.linspace(0,t[-1],1200),np.geomspace(1e-6,t[-1],600),t[::max(1,t.size//1500)]]); S=np.interp(T,t,B); d=np.diff(T)*s.Th; n=T.size; J=np.zeros(n);H=np.zeros(n);Jo=0
        J,H,Jo=_sweep(d,S,s.Wb,XQ,WQ)
        f=H/J; z=np.interp(T,t,lq); k=(T<s.taus-0) ; z,i=np.unique(z,return_index=True); fo=np.interp(z,*s.F); w=1. if s.F[0].size<3 else s.w; s.F=(z,w*f[i]+(1-w)*fo); s.f0=w*f[0]+(1-w)*s.f0; s.bs=w*Jo/J[0]+(1-w)*s.bs; s.W0=J[0]; s.TT,s.ff,s.JJ,s.BB=T,f,J,S
    def mf(s,th=.3):
        o=s.o; V=np.exp(o[:,2]); t=Tf(s.M,o[:,4],V); x=1-np.exp(o[:,1]); return s.xf*np.interp(th,t[:np.argmax(t)],x[:np.argmax(t)])
    def dep(s,th=.3):
        o=s.o; V=np.exp(o[:,2]); t=Tf(s.M,o[:,4],V); k=np.argmax(t); return s.taus-np.interp(th,t[:k],o[:k,0])
    def onLQ(s):
        z=s.o[:,1]; return [np.interp(LQ,z,q) for q in(s.o[:,2],np.log(np.maximum(-s.o[:,3],1e-300)),np.log(s.o[:,4]))]
    def at(s,y,k): x=1-np.exp(s.o[:,1]); return np.interp(y,x[::-1],s.o[::-1,k])
