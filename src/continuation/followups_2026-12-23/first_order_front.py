"""First-order (off-critical-line) response of the ablated region, in the coordinate y = m/m_f(t) attached to the moving front.

Zeroth order (V,U,P,S)(xi), xi = xi_f y, c = -a_m, D_a f = a f + c xi f':
    D_av V = U',  D_au U = -P',  (1/r) D_{av+ap}(PV) + P D_av V = -S',  S = -P^(n-1) V^q (V P' + k P V').
First order: F = F0(y) + A(t) F1(y), A ~ t^shift, m_f = m_f0 (1 + A delta).  At fixed y the front motion enters through
    t d/dt|_m = t d/dt|_y - (a_m + shift A delta) y d/dy   and   d/dm = (1 - A delta)/(M xi_f) d/dy,
so every first-order field is regular at the front and the shift of the front appears as a source proportional to delta.
The formulation in the fixed coordinate xi (heat_first_order.py) starts the d/dxi_f mode from the zeroth-order front asymptotics,
which hold for a shift that does not grow in time (shift = 0); for shift != 0 its result converges only like x0^(1/q) in the starting point x0.

Front data at y = 1:  V = U = S = 0, P = P_f (1 + ...) for an incoming medium of vanishing specific volume; with a finite V+ (unit amplitude),
    V1 = -kap/(q-1),  U1 = -j V1,  P1 = dP - j^2 V1,  S1 = j (1+1/r) P_f (V1 - kap),   j = a_m xi_f,  kap = enthalpy of the swallowed matter/[(1+1/r) p V+].
Surface: P1 = 0 and T1 = 0 at y_min.
"""
import numpy as np, scipy.integrate as si

class FrontProblem:
    margin=5e-3   # a trajectory is subcritical once (a_m xi)^2 V/(k P) exceeds 1 - margin
    def __init__(self, h):
        self.c,self.av,self.au,self.ap=h.c,h.c1,h.c2,h.c3; self.n,self.k,self.q,self.r,self.mu,self.beta=h.n,h.k,h.q,h.r,h.mu,h.beta
        self.xif,self.Pf=float(h.xsi_f),float(h.Pf)
    # ---- zeroth order
    def d0(self,xi,Y):
        c,av,au,ap,n,k,q,r=self.c,self.av,self.au,self.ap,self.n,self.k,self.q,self.r
        V,U,P,S=Y; Phi=-S*P**(1-n)*V**(-q)
        Vp=(Phi+V*(au*U+c*av*xi*V))/(k*P-c*c*xi*xi*V); Up=av*V+c*xi*Vp; Pp=-au*U-c*xi*Up
        Sp=-((av+ap)*P*V+c*xi*(Pp*V+P*Vp))/r-P*(av*V+c*xi*Vp)
        return np.array([Vp,Up,Pp,Sp])
    def front0(self,xif,Pf,x):
        j=-self.c*xif; V=(self.q*(1+1/self.r)*j*Pf**(1-self.n)*xif*x/self.k)**(1/self.q)
        P=Pf-j*j*V
        return np.array([V,-j*V,P,j*((1+1/self.r)*Pf*V-j*j*V*V*(0.5+1/self.r))])
    def march(self,f,Y0,xif,x0,ymin,xs=1e-3,rtol=1e-11,events=None,dense=False):
        """x = 1 - y from x0 to xs in ln x, then ln y from 1 - xs to ymin."""
        g=lambda s,Y:-xif*np.exp(s)*f(xif*(1-np.exp(s)),Y)
        s1=si.solve_ivp(g,(np.log(x0),np.log(xs)),Y0,method='LSODA',rtol=rtol,atol=1e-16,dense_output=dense)
        w=lambda s,Y:xif*np.exp(s)*f(xif*np.exp(s),Y)
        s2=si.solve_ivp(w,(np.log1p(-xs),np.log(ymin)),s1.y[:,-1],method='LSODA',rtol=rtol,atol=1e-16,events=events,dense_output=dense)
        return s1,s2
    def solve0(self,x0=1e-16,ymin=1e-4,verbose=False):
        """P_f on the separatrix (bisection: subcritical runs hit the sonic point), xi_f from T(ymin) = 1 (P(0) = 0 closes the rest)."""
        xif=self.xif
        def run(xif,Pf):
            ev=lambda s,Y:1-5e-3-(self.c*self.exp(s,xif))**2*Y[0]/(self.k*Y[2]); ev.terminal=True
            s1,s2=self.march(self.d0,self.front0(xif,Pf,x0),xif,x0,ymin,events=ev); return s2
        self.exp=lambda s,xf:xf*np.exp(s)
        def crit(xif,P0):
            lo,hi=P0*(1-2e-3),P0*(1+2e-3)
            for _ in range(60):
                m=.5*(lo+hi); s=run(xif,m)
                if s.status==1 or s.y[2,-1]<=0 or not np.isfinite(s.y[2,-1]): lo=m
                else: hi=m; best=s
                if hi-lo<2e-16*hi: break
            return hi,best
        T=lambda s:(s.y[2,-1]*s.y[0,-1]**self.k)**(1/self.beta)
        P0=self.Pf; f=[]
        xa=xif; Pa,sa=crit(xa,P0); fa=T(sa)-self.Ttarget(ymin); xb=xif*(1+1e-4); Pb,sb=crit(xb,Pa); fb=T(sb)-self.Ttarget(ymin)
        for _ in range(6):
            xn=xb-fb*(xb-xa)/(fb-fa); Pn,sn=crit(xn,Pb); fn=T(sn)-self.Ttarget(ymin); xa,fa,xb,fb,Pb=xb,fb,xn,fn,Pn
            if abs(fn)<1e-10: break
        self.xif,self.Pf=xb,Pb; return self
    def use_exact(self,xif,Pf_guess,x0=1e-14,ymin=1e-3):
        """xi_f from the 200-bit solution (separatrix_*.npz); P_f re-bisected so that this integration stays on its own separatrix"""
        self.xif=float(xif); lo,hi=Pf_guess*(1-1e-2),Pf_guess*(1+1e-2); self.exp=lambda s,xf:xf*np.exp(s)
        ev=lambda s,Y:1-self.margin-(self.c*self.exp(s,self.xif))**2*Y[0]/(self.k*Y[2]); ev.terminal=True
        for _ in range(70):
            m=.5*(lo+hi); s2=self.march(self.d0,self.front0(self.xif,m,x0),self.xif,x0,ymin,events=ev)[1]
            if s2.status==1 or not s2.success: lo=m
            else: hi=m
            if hi-lo<=2.3e-16*hi: break
        self.Pf=hi; return self
    def Ttarget(self,ymin): return self.T_at if getattr(self,'T_at',None) else 1.0
    # ---- first order
    def d1(self,xi,Y0,Y0p,Y1,sh,delta,src):
        c,av,au,ap,n,k,q,r=self.c,self.av,self.au,self.ap,self.n,self.k,self.q,self.r
        V0,U0,P0,S0=Y0; V0p,U0p,P0p,S0p=Y0p; V1,U1,P1,S1=Y1; cx=c*xi
        Phi0=-S0*P0**(1-n)*V0**(-q); dPhi=Phi0*(S1/S0+(1-n)*P1/P0-q*V1/V0); PV1=P0*V1+P1*V0; e=sh*delta*xi
        b1=-(av+sh)*V1+e*V0p-delta*U0p
        b2=-src-(au+sh)*U1+e*U0p+delta*P0p
        b3=dPhi-V1*P0p-k*P1*V0p+delta*Phi0
        b4=-((av+ap+sh)*PV1+cx*(P0p*V1+P1*V0p)-e*(P0p*V0+P0*V0p))/r-P1*(av*V0+cx*V0p)-P0*((av+sh)*V1-e*V0p)+delta*S0p
        # A = [[cx,-1,0,0],[0,cx,1,0],[kP0,0,V0,0],[cx P0(1+1/r),0,cx V0/r,1]]  solved by hand
        # U1' = cx V1' - b1;  P1' = b2 - cx U1' = b2 + cx b1 - cx^2 V1';  k P0 V1' + V0 P1' = b3
        V1p=(b3-V0*(b2+cx*b1))/(k*P0-cx*cx*V0); U1p=cx*V1p-b1; P1p=b2-cx*U1p
        S1p=b4-cx*P0*(1+1/r)*V1p-cx*V0/r*P1p
        return np.array([V1p,U1p,P1p,S1p])
    def front1(self,Y0,sh,delta,dP,Vp_kap=0.0):
        """first-order front data: shift delta, pressure dP, finite incoming specific volume (kap*V+ amplitude Vp_kap)"""
        j=-self.c*self.xif; q=self.q; V0,U0,P0,S0=Y0; am=-self.c; Pf=self.Pf
        dj=delta*(1+sh/am)                                   # relative change of the mass flux through the front
        v=V0/q*(dj+delta+(1-self.n)*dP/Pf); w=-Vp_kap/(q-1); V1=v+w
        P1=dP-j*j*(V1+2*dj*V0)
        S1=S0*(dj+dP/Pf)+j*(1+1/self.r)*Pf*(V1-Vp_kap)-2*j**3*(0.5+1/self.r)*V0*V1
        return np.array([V1,-j*(V1+dj*V0),P1,S1])
    def first(self,sh,src=1.0,kap=0.0,x0=1e-16,ymin=1e-3,rtol=1e-10,dense=False):
        """returns dP_f and d ln xi_f per unit amplitude of the source (body force src and/or finite V+ with enthalpy factor kap)"""
        Y0=self.front0(self.xif,self.Pf,x0)
        I=[self.front1(Y0,sh,0,0,kap),self.front1(Y0,sh,1.0,0),self.front1(Y0,sh,0,1.0)]; par=((src,0.0),(0.0,1.0),(0.0,0.0))
        def f(xi,Y):
            y0=Y[:4]; y0p=self.d0(xi,y0)
            return np.concatenate([y0p]+[self.d1(xi,y0,y0p,Y[4+4*i:8+4*i],sh,par[i][1],par[i][0]) for i in range(3)])
        s1,s2=self.march(f,np.concatenate([Y0]+I),self.xif,x0,ymin,rtol=rtol,dense=dense)
        Y=s2.y[:,-1]; y0,yp,yd,yP=Y[:4],Y[4:8],Y[8:12],Y[12:16]
        T=lambda z:(z[2]/y0[2]+self.k*z[0]/y0[0])
        A=np.array([[yd[2],yP[2]],[T(yd),T(yP)]]); d,p=np.linalg.solve(A,-np.array([yp[2],T(yp)]))
        self.last=dict(s1=s1,s2=s2,d=d,p=p,ok=s2.success)
        return p,d
