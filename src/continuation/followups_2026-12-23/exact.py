"""Exact coupled solution on the critical line: the whole flow 0 < m < m_s with continuous (V,U,P) at the foot of the conduction front.
Front layer: S = j[(1+1/r)PV - (1+1/r)P+V+ + j^2 (V^2-V+^2)/2], P + j^2 V and U + j V conserved; start at V = V+(1+del).
Unknowns xi_f, m_s; conditions P(0) = 0 (separatrix), T(0) = 1."""
import sys; sys.path[:0]=['/home/claude/w/new','/home/claude/w']
from t4 import *
from fractions import Fraction as Fr
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve, CriticalShock
from critical_line import critical_omega, heat_exponents, AU
NS=1e-9
class Exact:
    def __init__(s,tau,rho0,gam2=1.25,enthalpy=True,t=NS):
        s.kw=au_heat_kwargs(tau=float(tau)); s.h=heat_solve(s.kw,0.0); s.f=FF.FrontProblem(s.h); s.t=t; s.rho0=rho0; s.enth=enthalpy
        s.om=float(critical_omega(**AU,tau=tau)); ex=heat_exponents(**AU,tau=tau); s.sh=CriticalShock(rho0=rho0,omega=s.om,gamma=gam2,ex=ex); s.r2=gam2-1
        h=s.h; s.us=h.u_scale(t); s.ps=h.p_scale(t); s.ms=h.ablated_mass(time=t)/h.xsi_f; s.vs=s.us**2/s.ps   # v = us^2/ps (momentum: m = ps t/us)
        s.chk=s.ms*s.us/(s.ps*t)                                            # must be 1
    def state(s,xif,lms):
        mf=xif*s.ms; r=s.sh.integrate(np.exp(lms),mf,s.t); return mf,r
    def shot(s,xif,lms,ymin,dl=1e-7,rtol=1e-10,dense=False):
        f=s.f; mf,r=s.state(xif,lms); Vp,Up,Pp=r['V']/s.vs,r['u']/s.us,r['p']/s.ps; j=-f.c*xif; kap=(1+1/s.r2)/(1+1/f.r)
        if s.enth:
            # hot-side foot volume Vh: S = 0 with the hot-side r (for one r, Vh = V+)
            Vh=Vp if abs(s.r2-f.r)<1e-12 else None; Pm=Pp+j*j*Vp
            Sf=lambda V:j*((1+1/f.r)*(Pm-j*j*V)*V-(1+1/s.r2)*Pp*Vp+.5*j*j*(V*V-Vp*Vp))
            if Vh is None:
                import scipy.optimize as so; Vh=so.brentq(Sf,0,Vp*1.5)
            V=Vh*(1+dl); Y0=np.array([V,Up+j*(Vp-V),Pm-j*j*V,Sf(V)]); xp=f.k*Vh**f.q/(f.q*(1+1/f.r)*j*Pp**(1-f.n))/xif*1e-3; x0=max(xp,1e-14)
        else:
            x0=1e-12; Pm=Pp+j*j*Vp; Y0=f.front0(xif,Pm,x0); Y0[1]+=Up+j*Vp; 
        ev=lambda z,Y:1-5e-3-(f.c*xif*np.exp(z))**2*Y[0]/(f.k*Y[2]); ev.terminal=True
        s1,s2=f.march(f.d0,Y0,xif,x0,ymin,rtol=rtol,events=ev,dense=dense); return s1,s2,r,mf,(Vp,Up,Pp)
    def crit(s,xif,l0,ymin,w=.02):
        """at fixed xi_f the target size m_s is bisected onto the separatrix (p+ grows with m_s)"""
        lo,hi=l0-w,l0+w; best=None
        for _ in range(60):
            m=.5*(lo+hi); o=s.shot(xif,m,ymin)
            if o[1].status==1 or not o[1].success or not o[0].success: lo=m
            else: hi=m; best=o
            if hi-lo<4e-16*abs(hi): break
        return hi,best
    def solve(s,ymin=1e-2,l0=None,xi0=None):
        f=s.f; h=s.h
        # T(ymin) target from the uncoupled wave: T(y) near the surface is universal to the accuracy needed (T-1 ~ 1e-3 at y=1e-2)
        T=lambda b:(b[1].y[2,-1]*b[1].y[0,-1]**f.k)**(1/f.beta)
        g0=FF.FrontProblem(h).use_exact(float(h.xsi_f),float(h.Pf),x0=1e-12,ymin=ymin); ev=None
        a=g0.march(g0.d0,g0.front0(g0.xif,g0.Pf,1e-12),g0.xif,1e-12,ymin)[1]; s.Tt=(a.y[2,-1]*a.y[0,-1]**f.k)**(1/f.beta)
        r=s.sh.shoot(p_heat=h.Pf*s.ps,m_f=h.xsi_f*s.ms,t=s.t); l0=np.log(r['m_s']) if l0 is None else l0; xa=xi0 or float(h.xsi_f); la,ba=s.crit(xa,l0,ymin,.1); fa=T(ba)-s.Tt
        xb=xa*1.002; lb,bb=s.crit(xb,la,ymin,.03); fb=T(bb)-s.Tt
        for _ in range(6):
            xn=xb-fb*(xb-xa)/(fb-fa); ln,bn=s.crit(xn,lb,ymin,.03); fn=T(bn)-s.Tt; xa,fa,xb,fb,lb,bb=xb,fb,xn,fn,ln,bn
            if abs(fn)<1e-8: break
        s.xif,s.lms=xb,lb; s.best=bb; return s
if __name__=='__main__':
    tau=Fr(10,23)
    for enth in(False,True):
        t0=time.time(); e=Exact(tau,2.0,enthalpy=enth); print('ok check',e.chk,e.vs); e.solve(); mf=e.xif*e.ms; ms=np.exp(e.lms); Vp,Up,Pp=e.best[4]
        print('ok enth',enth,'mf/mf0 %.6f'%(e.xif/e.h.xsi_f),'ms %.8g'%ms,'eps %.5f'%(mf/ms),'J %.5f'%((e.f.c*e.xif)**2*Vp/Pp),'P+/Pf0 %.5f'%(Pp/e.h.Pf),round(time.time()-t0),'s',flush=True)
    d=json.load(open(P3/'results/theory_extensions/poc1/runs/tau0.4348_rho0_2.json')); print('ok draft coupled mf/mf0 %.6f ms %.8g; patched ms %.8g'%(d['coupled']['m_f']/d['patched']['m_f'],d['coupled']['m_s'],d['patched']['m_s']))
