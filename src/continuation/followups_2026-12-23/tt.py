"""fast 2T similarity solver (tt.c).  Wave(h,L,lamP,alphaP).solve(xif0,Pf0) -> xi_f, P_f with W(0)=1"""
import sys; sys.path[:0]=['/home/claude/w/new','/home/claude/w']
from recalc import *
import ctypes as ct
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
LB=ct.CDLL('/home/claude/w/new/libtt.so'); A_=np.ctypeslib.ndpointer(float); D=ct.c_double; LB.shoot.argtypes=[A_,ct.c_int,A_,A_,A_,A_,D,D,D,ct.c_int,A_,A_,A_,A_]
AR=7.5646e-15; CL=2.99792458e10; Z1=np.zeros(2)
class Wave:
    def __init__(s,h,L,lamP=None,alphaP=None,V0=1e-3,ximin=1e-6,rtol=1e-9):
        aP=h.alpha if alphaP is None else alphaP; lp=(1+h.tau*(4-aP-h.beta))/h.c1-h.mu if lamP is None else lamP
        s.h=h; s.p=np.array([h.c,h.c1,h.c2,h.c3,h.r,h.k,h.beta,h.lambdap,h.alpha,lp,aP,L,0,0,0],float); s.V0,s.xm,s.rt=V0,ximin,rtol; s.ref=None; s.pm=None; s.lamP,s.aP,s.L=lp,aP,L
    def setref(s,ref,sg): s.ref=ref; s.p[12]=sg; s.c0=s.h.c; return s
    def shot(s,x,P,gy=None):
        q=s.p.copy(); q[13],q[14]=x,P
        if s.ref is not None: q[0]=s.c0+s.p[12]*(x/s.ref['xi']-1)
        R=s.ref; g=np.array([.5]) if gy is None else np.ascontiguousarray(gy,float); go=np.full((g.size,5),np.nan); ye=np.empty(5); inf=np.empty(2)
        st=LB.shoot(q,0 if R is None else R['u'].size,*( (Z1,)*4 if R is None else (R['u'],R['lV'],R['U'],R['P'])),s.V0,s.xm,s.rt,0 if gy is None else g.size,g,go,ye,inf); return st,ye,go,inf
    def crit(s,x,P):
        up=(lambda P:s.shot(x,P)[0]==0) if s.pm is None else (lambda P:(lambda o:o[0]==0 and o[1][2]>s.pm[0])(s.shot(x,P))); lo,hi=P*.97,P*1.03
        for _ in range(60):
            if up(hi): break
            lo,hi=hi,hi*1.05
        else: raise RuntimeError('no supercritical')
        for _ in range(60):
            if not up(lo): break
            hi,lo=lo,lo*.95
        else: raise RuntimeError('no subcritical')
        for _ in range(60):
            m=.5*(lo+hi)
            if up(m): hi=m
            else: lo=m
            if hi-lo<3e-16*hi: break
        return hi,s.shot(x,hi)[1]
    def solve(s,x0,P0,tol=1e-8,verbose=False):
        W1=1.0 if s.pm is None else s.pm[1]; P,y=s.crit(x0,P0); f0=y[4]-W1; x1=x0*(1-.3*f0) if abs(f0)>1e-5 else x0*1.0005; P,y=s.crit(x1,P); f1=y[4]-W1
        for _ in range(30):
            if abs(f1)<tol or f1==f0: break
            x2=x1-f1*(x1-x0)/(f1-f0); x0,f0=x1,f1; x1=x2; P,y=s.crit(x1,P); f1=y[4]-W1
        s.x,s.Pf,s.err,s.ye=x1,P,f1,y; return s
    def prof(s,gy): st,ye,go,inf=s.shot(s.x,s.Pf,np.sort(gy)[::-1]); return go[::-1].copy()
    def theta(s,Y): return (Y[:,2]*Y[:,0]**s.h.k)**(1/s.h.beta)
if __name__=='__main__':
    h=heat_solve(au_heat_kwargs(0.0),0.0); F=json.load(open(P3/'results/continuation/paper2/family.json')); x,P=h.xsi_f,h.Pf
    for L in(1e6,1e5,1e4,1e3,1e2,10):
        t0=time.time(); w=Wave(h,L).solve(x,P); r=F['%g'%L]; print('ok L %g xi %.8f (%.8f) P %.8f (%.8f) err %.1e %.1fs steps %d'%(L,w.x,r['xi_f'],w.Pf,r['Pf'],w.err,time.time()-t0,w.shot(w.x,w.Pf)[3][0]),flush=True); x,P=w.x,w.Pf
