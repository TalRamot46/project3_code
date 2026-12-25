"""Self-similar shock driven by p(0,t)=p0 t^c in a cold uniform (or power-law) half space, ideal gas gamma, planar.
Linear perturbations  p = t^c (P + eps t^s P1), shock at zeta = 1 + eps h t^s, h=1.
Lagrangian: v_t=u_m, u_t=-p_m, p v^g = S(m).  delta: m_s = t^delta.
Cold specific volume v0 = m^w (w=omega/(1-omega)); D^2 ~ p v0^-1...: p_s ~ D^2 v0 -> 2(delta-1)+w delta=c -> delta=(2+c)/(2+w)"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def base(c,g,w=0.):
    d=(2+c)/(2+w)
    # m-flux D=delta (zeta_s=1); jump: v=v0(g-1)/(g+1), u=2/(g+1) D v0, p=2/(g+1) D^2 v0
    V0=(g-1)/(g+1); U0=2/(g+1)*d; P0=2/(g+1)*d*d; return d,V0,U0,P0
def rhs0(x,V,U,P,c,g,w,d):
    # v=t^{w d}V, u=t^{a}U with a=c+1-d , p=t^c P ; z=e^x ; ' = d/dx
    # w d V - d V' = U'/z ;  a U - d U' = -P'/z ;  P'/P + g V'/V = q , q=(c+g w d)/d
    z=np.exp(x); a=c+1-d; q=c/d+g*w
    # U' = z(w d V - d V'); P' = -z(aU - dU'); -> P' = -z a U + z^2 d (w d V - d V')
    # q = P'/P + gV'/V  -> solve V'
    V1=(q+(z*a*U - z*z*d*w*d*V)/P)/(g/V - z*z*d*d/P)
    U1=z*(w*d*V-d*V1); P1=-z*(a*U-d*U1); return V1,U1,P1
def solve(c,g,s=None,w=0.,x1=-60.,forced=False,rtol=1e-10,full=False):
    d,V0,U0,P0=base(c,g,w); a=c+1-d; q=c/d+g*w
    dV,dU,dP=rhs0(0.,V0,U0,P0,c,g,w,d)
    if s is None:
        f=lambda x,y: rhs0(x,*y,c,g,w,d)
        r=solve_ivp(f,(0,x1),[V0,U0,P0],rtol=rtol,atol=1e-13,method='DOP853'); return r.y[2,-1],r
    # perturbation: shock at zeta=1+eps h t^s, D=t^{d-1}(d+eps(d+s)); v0 at shock = m^w -> relative w
    v1=V0*w-dV; u1=U0*((d+s)/d+w)-dU; p1=P0*(2*(d+s)/d+w)-dP
    sg=p1/P0+g*v1/V0      # relative entropy perturbation at zeta=1, S1/S=sg z^{s/d}
    def f(x,y):
        V,U,P,u,p=y[:5]; z=np.exp(x)
        V1,U1,P1=rhs0(x,V,U,P,c,g,w,d)
        sr=sg*np.exp(s/d*x); v=V/g*(sr-p/P)                     # v1 algebraic
        # (s+w d) v - d v' = u'/z ; (a+s) u - d u' = -p'/z ; v' from derivative of algebraic relation
        # v' = V1/V*v + V/g*(s/d sr - p'/P + p P1/P^2)
        A=V1/V*v+V/g*(s/d*sr+p*P1/P**2); B=-V/g/P                # v'=A+B p'
        # u'=z((s+wd)v - d A - d B p');  p' = -z(a+s)u + z d u' = -z(a+s)u + z^2 d((s+wd)v-dA) - z^2 d^2 B p'
        dp=(-z*(a+s)*u+z*z*d*((s+w*d)*v-d*A))/(1+z*z*d*d*B)
        du=z*((s+w*d)*v-d*A-d*B*dp)
        return [V1,U1,P1,du,dp,z*U,z*u]                          # last two: momentum integrals
    r=solve_ivp(f,(0,x1),[V0,U0,P0,u1,p1,0.,0.],rtol=rtol,atol=1e-14,method='DOP853',dense_output=full)
    y=r.y[:,-1]
    return dict(P=y[2],p1=y[4],R=(1/(y[4]/y[2])) if y[4]!=0 else np.inf,J=-y[5],J1=-y[6]+U0,d=d,r=r,a=a)
def F(s,c,g,w=0.):
    o=solve(c,g,s,w); return o['p1']/o['P']                       # =0 at an eigenvalue ; response = 1/F
if __name__=='__main__':
    for g in(1.25,1.4,5/3):
        M=np.sqrt((g-1)/2/g); print('g',g,'c=0 theory second eig',-np.arctanh(2*M)/np.arctanh(M))
        for c in(0.,-.2,-.4,-.6,-.7):
            ss=np.linspace(-2.9,.0,30) ; ss=ss[ss>-(2*(1+c/2)+c/g)+.05]
            f=[F(s,c,g) for s in ss]
            z=[brentq(F,ss[i],ss[i+1],args=(c,g),xtol=1e-10) for i in range(len(ss)-1) if f[i]*f[i+1]<0]
            print('  c %.2f  1+c %.2f  real eigenvalues'%(c,1+c),np.round(z,5),flush=True)
