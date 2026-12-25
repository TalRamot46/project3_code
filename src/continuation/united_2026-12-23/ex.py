"""Exact self-similar solutions of the COMPLETE problem (ablation, heat front, shock, two temperatures, angular transport) for power-law materials.
 drive T_b=Tb t^tau, density rho0 X^-om, opacity k0 T^-al v^-lam (m/mref)^-n, with (om,n) = line(M,tau).  Units: cm g ns HeV, energies 1e18 erg/g."""
import sys; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/uni']
import numpy as np, ctypes as ct
from rth import MAT, run
from loc import _sweep, XQ, WQ
L_=ct.CDLL('/home/claude/w/one/libex.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); D_=ct.c_double; L_.go.argtypes=[ct.c_int,ct.c_int,A_,D_,A_,D_,D_,D_,D_,ct.c_int,ct.c_void_p,A_]; L_.setf.argtypes=[ct.c_int,A_,A_]
a=1.3718e10*1e-18; c=29.9792458; FS=a*c
def go(kind,p,z0,y0,z1,xe=0.,rt=1e-9,h0=1e-6,dense=False,nm=60000):
    y0=np.array(y0,float); n=y0.size; inf=np.zeros(20); out=np.zeros((nm,n+1)) if dense else None
    st=L_.go(kind,n,np.array(p,float),z0,y0,z1,xe,rt,h0,nm if dense else 0,out.ctypes.data if dense else None,inf); return (st,out[:int(inf[1])]) if dense else (st,inf[2],inf[3:3+n].copy())
def line(M,tau):
    """exponents for which both ratios are constant"""
    al,b,l,mu=M['al'],M['b'],M['lam'],M['mu']; cv=(3*b-8)*tau/(2-3*mu); cm=1+(4-b)*tau-mu*cv; cu=cm+cv-1; cp=b*tau-(1-mu)*cv; n=1-(al*tau+l*cv)/cm; om=(2+cp-2*cm)/(2+cp-cm); return dict(cm=cm,cv=cv,cu=cu,cp=cp,n=n,om=om)
class Ex:
    xa=.015; xe=.006; rt=1e-8
    def __init__(s,M,tau,mref,rho0,Tb):
        s.M=M; s.tau=tau; s.e=e=line(M,tau); s.rho0=rho0; s.Tb4=Tb**4; s.mref=mref; s.K0=M['k0']*mref**e['n']; s.F=(np.array([-60.,5.]),np.array([1/3,1/3])); s.f0=1/3; s.bs=.25
        s.p=lambda xf:[M['b'],M['mu'],M['r'],M['al'],M['lam'],e['cm'],e['cv'],e['cu'],e['cp'],M['f'],s.K0,e['n'],FS,xf]
    def T(s,P,V): M=s.M; return (P*V**(1-M['mu'])/(M['r']*M['f']))**(1/M['b'])
    def shock(s,xs):
        r=s.M['r']; om=s.e['om']; X=(xs*(1-om)/s.rho0)**(1/(1-om)); rh=s.rho0*X**-om; D=s.e['cm']*xs/rh; return r/(r+2)/rh,2*D/(r+2),2*rh*D*D/(r+2)
    def slab(s,xf,xs,dense=False):
        V,U,P=s.shock(xs); y=[0.,np.log(V),U,P]; return go(4,s.p(xf),np.log(xs),y,np.log(xf),rt=1e-10,h0=1e-4,dense=dense)
    def start(s,xf,xs,dv=3e-3):
        r=s.M['r']; st,_,y=s.slab(xf,xs); assert st==0,st; V0,U0,P0=np.exp(y[1]),y[2],y[3]; md=s.e['cm']*xf; f=np.interp(0,*s.F)
        Pv=lambda V:P0+md**2*(V0-V); T4=lambda V:s.T(Pv(V),V)**4; H=lambda V:md*((1+1/r)*(Pv(V)*V-P0*V0)+.5*md**2*(V*V-V0*V0)); V=V0*(1+dv); Vm=V0*(1-dv); F=H(V); B=(T4(V)-T4(Vm))/(F-H(Vm))*FS; A=.5*(-B+np.sqrt(B*B+4/f)); s.foot=(V0,U0,P0)
        return [xf,np.log(V),U0+md*(V0-V),Pv(V),F,f*(T4(V)+A*F/FS)]
    def shoot(s,xf,xs,dense=False):
        try: y=s.start(xf,xs)
        except AssertionError: return (1,None) if dense else (1,0,None)
        return go(3,s.p(xf),0.,y,1e7,xe=s.xe*xf,rt=s.rt,h0=1e-7,dense=dense)
    def crit(s,xf,xs,w=.03):
        low=lambda q:s.shoot(xf,q)[0] in(1,2,3); lo,hi=xs*(1-w),xs*(1+w)
        while not low(lo): hi=lo; lo*=.95
        while low(hi): lo=hi; hi*=1.05
        for _ in range(70):
            m=.5*(lo+hi)
            if low(m): lo=m
            else: hi=m
            if hi/lo-1<3e-16: break
        s.xs=hi; s.xf=xf; st,o=s.shoot(xf,hi,True); s.o=s.cont(xf,o); return s.ext()
    def cont(s,xf,o,brk=(.6,.3,.15,.08,.04,.02)):
        """put the trajectory back on the separatrix by tiny changes of P (round-off drives it away)"""
        s.jump=[]; p=s.p(xf)
        for b in brk:
            i=np.where(o[:,1]>=b*xf)[0][-1]; z0=o[i,0]; y0=o[i,1:].copy(); o=o[:i+1]
            def g(d,dense=False):
                y=y0.copy(); y[3]*=1+d; return go(3,p,z0,y,1e7,xe=s.xe*xf,rt=s.rt,h0=1e-6,dense=dense)
            hi=1e-9
            while g(hi)[0]!=4 and hi<.1: hi*=8
            lo=-1e-9
            while g(lo)[0]==4 and lo>-.1: lo*=8
            for _ in range(60):
                m=.5*(lo+hi)
                if g(m)[0]==4: hi=m
                else: lo=m
                if hi-lo<1e-16: break
            st,q=g(hi,True); s.jump.append(hi); o=np.vstack([o,q[1:]])
        return o
    def K(s,x,V,P): return s.K0*s.T(P,V)**-s.M['al']*V**-s.M['lam']*x**-s.e['n']
    def ext(s):
        o=s.o; x=o[:,1]; xa=s.xa*s.xf; assert x[-1]<.9*xa,(x[-1]/s.xf); i=lambda v,k:np.interp(v,x[::-1],o[::-1,k]); K=[s.K(v,np.exp(i(v,2)),i(v,4)) for v in(xa,2*xa)]; z=np.log(K[1]/K[0])/np.log(2); z=z/3+2/3*(-s.e['n']+s.M['lam']/(1-s.M['mu'])); s.ta=K[0]*xa/(1+z); Z=[i(v,5) for v in(xa,2*xa)]; g=2**(1-s.M['mu']); s.S0=(g*Z[0]-Z[1])/(g-1); s.Wt0=i(xa,6)+s.ta*s.S0/FS; s.z=z; s.taus=i(xa,0)+s.ta; return s.Wt0
    def bc(s,xf,xs,w=.03): s.crit(xf,xs,w); return s.S0/FS-(.25*s.Tb4-s.bs*s.Wt0/s.f0)
    def solve(s,xf,xs,nit=40,tol=3e-5,verbose=0):
        for it in range(nit):
            L_.setf(s.F[0].size,s.F[0],s.F[1]); x0,s0=xf,xs; fa=s.bc(xf,xs,.03 if it==0 else 2e-3); xa_=xf; b=xf*(1+np.clip(-.3*fa/(.25*s.Tb4),-.1,.1)); b=b if abs(b/xf-1)>1e-6 else xf*1.0001; fb=s.bc(b,s.xs,.03 if it==0 else 2e-3)
            for _ in range(15):
                if abs(b/xa_-1)<1e-8 or fb==fa: break
                q=b-fb*(b-xa_)/(fb-fa); q=np.clip(q,.85*b,1.15*b); xa_,fa=b,fb; b=q; fb=s.bc(b,s.xs,max(5e-5,3*abs(b/xa_-1)))
            xf,xs=b,s.xs; s.sweep(); d=abs(xf/x0-1)+abs(xs/s0-1)
            if verbose: print('  it',it,'xf %.6g xs %.6g bs %.5f f0 %.4f'%(xf,xs,s.bs,s.f0),flush=True)
            if it>1 and d<tol: break
        L_.setf(s.F[0].size,s.F[0],s.F[1]); s.bc(xf,xs,1e-3); return s
    def sweep(s,w=.5):
        o=s.o; x=o[:,1]; xa=s.xa*s.xf; k=x>xa; T4=s.T(o[k,4],np.exp(o[k,2]))**4; tau=s.taus-o[k,0]; xc=np.geomspace(xa,1e-9*s.xf,80)[1:]; tc=s.ta*(xc/xa)**(1+s.z); T2=np.interp(2*xa,x[::-1],s.T(o[:,4],np.exp(o[:,2]))[::-1]**4); dT=(T4[-1]-T2); T4c=T4[-1]+dT*(1-(xc/xa)**(1+s.z))/(2**(1+s.z)-1)
        t=np.r_[0,tc[::-1],tau[::-1]]; B=np.r_[T4c[-1],T4c[::-1],T4[::-1]]; lq=np.log(np.r_[1e-12,xc[::-1]/s.xf,x[k][::-1]/s.xf]); t,i=np.unique(t,return_index=True); B,lq=B[i],lq[i]; TT=np.unique(np.r_[np.linspace(0,t[-1],1500),np.geomspace(1e-6,t[-1],600),t[::max(1,t.size//1500)]]); J,H,Jo=_sweep(np.diff(TT),np.interp(TT,t,B),s.Tb4,XQ,WQ); f=H/J; z=np.interp(TT,t,lq); z,i=np.unique(z,return_index=True); fo=np.interp(z,*s.F); ww=1. if s.F[0].size<3 else w; s.F=(z,ww*f[i]+(1-ww)*fo); s.f0=ww*f[0]+(1-ww)*s.f0; s.bs=ww*Jo/J[0]+(1-ww)*s.bs
    def res(s,th=.3):
        o=s.o; T=s.T(o[:,4],np.exp(o[:,2])); k=np.argmax(T); mf=np.interp(th*s.Tb4**.25,T[:k+1],o[:k+1,1]); L=s.taus-np.interp(th*s.Tb4**.25,T[:k+1],o[:k+1,0]); return dict(mf=mf,ms=s.xs,eps=mf/s.xs,p=s.foot[2],L=L,T0=T[-1])
def seed():
    e=np.load('/home/claude/w/uni/runs/ex3_Al_0.0004_2.78_1.44141.npz'); z=np.log(e['xi'][::-1]/float(e['xf'])); z,i=np.unique(z,return_index=True); return (z,e['f'][::-1][i]),.31,.128
if __name__=='__main__':
    M=dict(MAT['Al']); s=Ex(M,0.,4e-4,2.78,2.44141**.25); s.F,s.f0,s.bs=seed(); s.solve(1.33e-3,5.77e-3,verbose=1); print(s.e,s.res(),'expected mf 1.316e-3 (T=.3) ms 5.770e-3 p 10.41e-6')
