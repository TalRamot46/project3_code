"""Linear response of a self-similar pressure-driven shock (planar, strong, ideal gas), numba RK4 in x=ln(m/m_s). Real or complex s.
p(0,t)=p0 t^c (1+eps t^s) -> m_s = m_s0 (1+ eps R(s) t^s).  Cold density rho0 ~ m^-w  (w=0 uniform)."""
import numpy as np, numba as nb
from scipy.optimize import brentq
@nb.njit(cache=True)
def _f(x,y,c,g,w,d,s,sg):
    V=y[0];U=y[1];P=y[2];u=y[3];p=y[4]; z=np.exp(x); a=c+1-d; q=c/d+g*w
    V1=(q+(z*a*U-z*z*d*w*d*V)/P)/(g/V-z*z*d*d/P); U1=z*(w*d*V-d*V1); P1=-z*(a*U-d*U1)
    sr=sg*np.exp(s/d*x); v=V/g*(sr-p/P)
    A=V1/V*v+V/g*(s/d*sr+p*P1/(P*P)); B=-V/g/P
    dp=(-z*(a+s)*u+z*z*d*((s+w*d)*v-d*A))/(1+z*z*d*d*B); du=z*((s+w*d)*v-d*A-d*B*dp)
    r=np.empty(7,np.complex128); r[0]=V1;r[1]=U1;r[2]=P1;r[3]=du;r[4]=dp;r[5]=z*U;r[6]=z*u; return r
@nb.njit(cache=True)
def _run(c,g,w,s,x1,n,keep):
    d=(2+c)/(2+w); V0=(g-1)/(g+1); U0=2/(g+1)*d; P0=2/(g+1)*d*d; y=np.zeros(7,np.complex128); y[0]=V0;y[1]=U0;y[2]=P0
    k=_f(0.,y,c,g,w,d,s,0j); v1=V0*w-k[0]; u1=U0*((d+s)/d+w)-k[1]; p1=P0*(2*(d+s)/d+w)-k[2]; sg=p1/P0+g*v1/V0
    y[3]=u1;y[4]=p1; h=x1/n; out=np.zeros((n+1 if keep else 1,8),np.complex128)
    for i in range(n):
        x=i*h
        if keep: out[i,0]=x; out[i,1:]=y
        k1=_f(x,y,c,g,w,d,s,sg);k2=_f(x+h/2,y+h/2*k1,c,g,w,d,s,sg);k3=_f(x+h/2,y+h/2*k2,c,g,w,d,s,sg);k4=_f(x+h,y+h*k3,c,g,w,d,s,sg); y=y+h/6*(k1+2*k2+2*k3+k4)
    if keep: out[n,0]=x1; out[n,1:]=y
    return y,out
def run(c,g,s=0j,w=0.,x1=None,n=3000,keep=False):
    d=(2+c)/(2+w); e=min(1.,2+np.real(s)/d+(c/d+g*w)/g,2+(c/d+g*w)/g)       # slowest approach p1 ~ z^e
    if x1 is None: x1=-max(14.,min(24/max(e,.05),200.)); n=int(max(n,-x1*200))
    return _run(float(c),float(g),float(w),complex(s),x1,n,keep)
def F(s,c,g,w=0.):
    y,_=run(c,g,s,w); r=y[4]/y[2]; return r.real if np.isreal(s) else r
def R(s,c,g,w=0.): return 1/F(s,c,g,w)
def xi(c,g,w=0.):
    """m_s = xi sqrt(p0/v0*) t^delta : P(0)=1/xi^(2+w)"""
    y,_=run(c,g,0j,w); return float(y[2].real)
def eigs(c,g,w=0.,lo=None,hi=.05,n=160):
    d=(2+c)/(2+w); lim=-d*(2+(c/d+g*w)/g); lo=max(lim+.03,-4) if lo is None else lo
    ss=np.linspace(lo,hi,n); f=np.array([F(s,c,g,w) for s in ss]); return [brentq(F,ss[i],ss[i+1],args=(c,g,w),xtol=1e-11) for i in range(n-1) if f[i]*f[i+1]<0]
def K(c,g,w=0.,h=1e-4):
    """dm_s/m_s = K I0/I(t)"""
    s=-(1+c); a=(F(s+h,c,g,w)-F(s-h,c,g,w))/2/h; return 1/a/(1+c)
if __name__=='__main__':
    for g in(1.25,1.4,5/3):
        M=np.sqrt((g-1)/2/g); print('g %.3f  c=0 theory: -1 and %.5f'%(g,-np.arctanh(2*M)/np.arctanh(M)))
        for c in(.5,.2,0.,-.2,-.4,-.6,-.7,-.75):
            print('  c %.2f  -(1+c) %.2f  P0 %.5f eig'%(c,-1-c,xi(c,g)),np.round(eigs(c,g),5),' K %.4f'%K(c,g),flush=True)
