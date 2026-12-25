"""Exact coupled 2T solution: eta = 0 and gamma_L = 0 together (gold, tau = 0, omega* = 100/199, lamP = 89/50)."""
from exact import *; from tt import *
LB.shoot_from.argtypes=[A_,D,A_,ct.c_int,A_,A_,A_,A_,D,D,ct.c_int,A_,A_,A_,A_]
class Exact2T(Exact):
    def __init__(s,L,rho0,tau=Fr(0),**k):
        Exact.__init__(s,tau,rho0); s.w=Wave(s.h,L,rtol=k.get('rtol',1e-8)); s.L=L
    def shot2(s,xif,lms,ym=1e-6,gy=None,dl=1e-5):
        f=s.f; mf,r=s.state(xif,lms); Vp,Up,Pp=r['V']/s.vs,r['u']/s.us,r['p']/s.ps; j=-f.c*xif; q=s.w.p.copy(); q[13],q[14]=xif,Pp; R=f.r; k,b,lam,al,lp,aP,L=f.k,f.beta,q[7],q[8],q[9],q[10],q[11]
        V=Vp*(1+dl); Pm=Pp+j*j*Vp; P=Pm-j*j*V; T=(P*V**k)**(1/b); Tp4=(Pp*Vp**k)**(4/b); H=lambda V:(1+1/R)*((Pm-j*j*V)*V-Pp*Vp)+.5*j*j*(V*V-Vp*Vp); h1=(1+1/R)*(Pm-2*j*j*Vp)+j*j*Vp; T4=lambda V:((Pm-j*j*V)*V**k)**(4/b); B=(T4(Vp*(1+1e-6))-T4(Vp*(1-1e-6)))/(2e-6*Vp)
        K=4*j*j*h1/(b*Vp**lam*T**al*L*T**(-aP)*Vp**(-lp)); A=.5*(B+np.sqrt(B*B+4*K*h1)); W=Tp4+A*(V-Vp); y0=np.array([V,Up+j*(Vp-V),P,j*H(V),W]); g=np.array([.5]) if gy is None else np.ascontiguousarray(np.sort(gy)[::-1],float); go=np.full((g.size,5),np.nan); ye=np.empty(5); inf=np.empty(2)
        st=LB.shoot_from(q,xif*(1-1e-12),y0,0,Z1,Z1,Z1,Z1,ym,s.w.rt,0 if gy is None else g.size,g,go,ye,inf); return st,ye,go[::-1].copy(),inf,r,mf,(Vp,Up,Pp)
    def crit2(s,xif,l0,w=.05):
        lo,hi=l0-w,l0+w
        for _ in range(30):
            if s.shot2(xif,hi)[0]==0: break
            hi+=w
        for _ in range(30):
            if s.shot2(xif,lo)[0]!=0: break
            lo-=w
        for _ in range(60):
            m=.5*(lo+hi)
            if s.shot2(xif,m)[0]==0: hi=m
            else: lo=m
            if hi-lo<4e-16*abs(hi): break
        return hi,s.shot2(xif,hi)
    def solve2(s,verbose=False):
        w=s.w.solve(s.h.xsi_f,s.h.Pf,tol=1e-7); r=s.sh.shoot(p_heat=w.Pf*s.ps,m_f=w.x*s.ms,t=s.t); l0=np.log(r['m_s']); xa=w.x*1.0; la,o=s.crit2(xa,l0); fa=o[1][4]-1; xb=xa*1.005; lb,o=s.crit2(xb,la); fb=o[1][4]-1
        for _ in range(20):
            if abs(fb)<1e-7: break
            xn=xb-fb*(xb-xa)/(fb-fa); xa,fa=xb,fb; xb=xn; lb,o=s.crit2(xb,lb); fb=o[1][4]-1
        s.xif,s.lms,s.o,s.err=xb,lb,o,fb; return s
if __name__=='__main__':
    for L in(1e2,1e3,1e4):
        t0=time.time(); e=Exact2T(L,.053924).solve2(); mf=e.xif*e.ms; ms=np.exp(e.lms); y=1-np.exp(np.linspace(np.log(1e-7),np.log(.4),3000)); Y=e.shot2(e.xif,e.lms,gy=y)[2]; y=np.sort(y); T=(Y[:,2]*Y[:,0]**e.f.k)**(1/e.f.beta); ok=np.isfinite(T); y3=float(np.interp(-.3,-T[ok],y[ok])); print('ok L %g mf %.6g (uncoupled %.6g) ms %.6g eps %.4f mcross %.6g y3 %.4f J %.4f err %.0e %.0fs'%(L,mf,e.w.x*e.ms,ms,mf/ms,mf*y3,y3,(e.f.c*e.xif)**2*e.o[6][0]/e.o[6][2],e.err,time.time()-t0),'scaled to .25ns ms %.6g mh %.6g'%(ms*.25**.515625,mf*y3*.25**.515625),flush=True)
