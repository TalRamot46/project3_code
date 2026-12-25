import sys; sys.path.insert(0,'/home/claude/w/uni')
import numpy as np, ctypes as ct
from rth import MAT, expo
L_=ct.CDLL('/home/claude/w/thy/libss.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); D_=ct.c_double; L_.go.argtypes=[ct.c_int,ct.c_int,A_,D_,A_,D_,D_,D_,D_,ct.c_int,ct.c_void_p,A_]
def go(kind,p,z0,y0,z1,xe=0.,rt=1e-9,h0=1e-6,dense=False,nm=60000):
    y0=np.array(y0,float); n=y0.size; inf=np.zeros(20); out=np.zeros((nm,n+1)) if dense else None
    st=L_.go(kind,n,np.array(p,float),z0,y0,z1,xe,rt,h0,nm if dense else 0,out.ctypes.data if dense else None,inf); return (st,out[:int(inf[1])]) if dense else (st,inf[2],inf[3:3+n].copy())
def par(M,cm,cv,xf=1.,f0=0.): return [M['b'],M['mu'],M['r'],M['al'],M['lam'],cm,cv,cm+cv-1,2*cm+cv-2,xf,f0]
def bis(low,lo,hi,n=60,tol=3e-16):
    while not low(lo): hi=lo; lo*=.7
    while low(hi): lo=hi; hi*=1.4
    for _ in range(n):
        m=.5*(lo+hi)
        if low(m): lo=m
        else: hi=m
        if hi/lo-1<tol: break
    return hi
def Tf(M,P,V): return (P*V**(1-M['mu'])/M['r'])**(1/M['b'])
def Kf(M,P,V): return Tf(M,P,V)**-M['al']*V**-M['lam']
class Thin:
    """early limit: half-range isotropic flux f0*t^-q absorbed, no re-emission"""
    def __init__(s,M,q=None,xe=.003,xa=.05,tm=25.,tau=0.):
        s.M=M; e=expo(M,tau); s.q=q=e['eL']-4*tau if q is None else q; b,mu,al,lam,r=[M[i] for i in('b','mu','al','lam','r')]
        cm,cv,cT=np.linalg.solve([[1,-lam,-al],[1,mu,b],[2,2-mu,-b]],[0,1-q,2]); s.cm,s.cv,s.cT=cm,cv,cT; s.cp=2*cm+cv-2; s.xe=xe;s.xa=xa;s.tm=tm
        a=.1; r=-1
        while s.res(a)<=0: b_=a; a*=1.4
        lo,hi=a/1.4,a
        for _ in range(45):
            m=.5*(lo+hi)
            if s.res(m)>0: hi=m
            else: lo=m
            if hi/lo-1<1e-9: break
        s.f0=hi; s.res(hi)
    def start(s,Pf,f0):
        M=s.M; from math import exp; E3=(np.exp(-s.tm)*(1-s.tm)+s.tm**2*L_.e1_(s.tm))/2; h=2*f0*E3/s.cm; V=h*M['r']/(1+M['r'])/Pf; return [1.,np.log(V),0.,Pf]
    def res(s,f0):
        p=par(s.M,s.cm,s.cv,1.,f0); f=lambda P,d=False:go(0,p,s.tm,s.start(P,f0),0.,s.xe,dense=d); low=lambda P:f(P)[0] in(1,2,3); s.Pf=bis(low,.1,.4); st,o=f(s.Pf,True); s.o=o; x=o[:,1]
        if x[-1]>s.xa*.9: return -1.
        i=lambda v,k:np.interp(v,x[::-1],o[::-1,k]); K=[Kf(s.M,i(v,4),np.exp(i(v,2))) for v in(s.xa,2*s.xa)]; z=np.log(K[1]/K[0])/np.log(2); return i(s.xa,0)-K[0]*s.xa/(1+z)
    def scale(s,f0):
        """factors (x,V,P,theta) that bring the solution with xf=1 to the flux amplitude f0"""
        M=s.M; g=np.log(f0/s.f0); lm,lv,lt=np.linalg.solve([[1,-M['lam'],-M['al']],[1,M['mu'],M['b']],[2,2-M['mu'],-M['b']]],[0,g,0]); return np.exp(lm),np.exp(lv),np.exp(2*lm+lv),np.exp(lt)
L_.e1_.restype=D_; L_.e1_.argtypes=[D_]
class Thick:
    """late limit: equilibrium diffusion, theta(0)=1"""
    def __init__(s,M,tau=0.,xe=.004,xa=.06):
        s.M=M; e=expo(M,tau); s.cm,s.cv,s.cp,s.eta=e['cm'],e['cv'],e['cp'],e['eL']; s.xe=xe; s.xa=xa; lo,hi=.2,.3
        while s.res(hi)<0: lo=hi;hi*=1.3
        while s.res(lo)>0: hi=lo; lo*=.8
        for _ in range(45):
            m=.5*(lo+hi)
            if s.res(m)>0: hi=m
            else: lo=m
            if hi/lo-1<1e-10: break
        s.xf=hi; s.res(hi)
    def start(s,Pf,xf,d=1e-10):
        M=s.M; b,mu,al,lam,r=[M[i] for i in('b','mu','al','lam','r')]; C=(r/Pf)**(1/(1-mu)); n1=4+al-(1-lam)*b/(1-mu); th=(n1*.75*s.cm*xf*(1+1/r)*Pf*C**(1-lam)*d*xf)**(1/n1); V=C*th**(b/(1-mu)); tau=4/(4-b)*0
        return [th**4,np.log(V),-s.cm*xf*V,Pf-(s.cm*xf)**2*V,s.cm*xf*((1+1/r)*Pf*V),0.]
    def res(s,xf):
        d=1e-10; p=par(s.M,s.cm,s.cv,xf); f=lambda P,q=False:go(1,p,np.log(d),s.start(P,xf,d),np.log(1-s.xe),h0=1e-3,dense=q); low=lambda P:f(P)[0] in(1,2,3); s.Pf=bis(low,.1,.4); st,o=f(s.Pf,True); s.o=o; x=1-np.exp(o[:,0])
        if x[-1]>s.xa*.9: return -1.
        i=lambda v,k:np.interp(v,x[::-1],o[::-1,k]); V=lambda v:np.exp(i(v,2)); T4=lambda v:Tf(s.M,i(v,4),V(v))**4; K=[Kf(s.M,i(v,4),V(v)) for v in(s.xa,2*s.xa)]; Z=[i(v,5) for v in(s.xa,2*s.xa)]; z=np.log(K[1]/K[0])/np.log(2); g_=2**(1-s.M['mu']); s.Z0=(g_*Z[0]-Z[1])/(g_-1); s.depth=i(s.xa,6)+K[0]*s.xa*xf/(1+z); s.T40=T4(s.xa)+3*K[0]*s.xa*xf/(1+z)*(s.Z0+(Z[0]-s.Z0)*(1+z)/(2+z)); return s.T40-1
def natural(M,T0=1.):
    F=M['f']*T0**M['b'];ac=1.3718e-8*29.9792458*T0**4; k0=M['k0']*T0**-M['al']; v=(F**1.5/ac)**(1/(1-1.5*M['mu'])); e=F*v**M['mu']; k=k0*v**-M['lam']; return dict(v=v,e=e,k=k,m=1/k,t=e/(k*ac),p=e/v,ac=ac)
