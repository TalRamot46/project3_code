import numpy as np, ctypes as ct, os
L=ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'liblag.so'));A=np.ctypeslib.ndpointer(float,flags='C');D=ct.c_double
L.lag.argtypes=[ct.c_int,A,ct.c_int,A,D,D,D,D,ct.c_int,A,A,D,D,D,ct.c_int,A,ct.c_int,A]+[A]*5
def run(p,T,ms,g=1.4,mg=None,rho0=1.,om=0.,mf=None,mrec=(0.,),to=None,N=3000,t0=1e-6,cfl=.3,qq=1.5,ql=.15,mesh=None):
    """p(t): drive at the mass mf(t); mg=(c0,s,Gamma0) for Mie-Grueneisen. Returns dict(m,rho,p,u at T; t,ms(t),rec(t,mrec))"""
    lt=np.linspace(np.log(t0*T),np.log(T),6000); t=np.exp(lt); lp=np.log(np.maximum(p(t),1e-30)); lm=np.log(np.maximum(mf(t),1e-30)) if mf else np.full(6000,-690.)
    M=np.linspace(0,ms,N+1) if mesh is None else np.ascontiguousarray(mesh,float); N=M.size-1; to=np.geomspace(.01*T,T,120) if to is None else np.asarray(to,float); to=np.r_[to[to<T*(1-1e-12)],T]; mr=np.ascontiguousarray(mrec,float)
    rec=np.zeros((to.size,mr.size)); sh=np.zeros(to.size); r,pr,u=(np.zeros(N) for _ in range(3)); eos=np.array([g,*(mg or (0,0,0))],float)
    st=L.lag(N,M,int(mg is not None),eos,rho0,om,t0*T,T,6000,lp,lm,cfl,qq,ql,mr.size,mr,to.size,to,rec,sh,r,pr,u); assert st==0
    return dict(m=.5*(M[1:]+M[:-1]),rho=r,p=pr,u=u,t=to,ms=sh,rec=rec,M=M)
