"""Exact self-similar solution (x/t): coupled heat wave + shock, two temperatures, quasi-steady gray transport.  kappa = K0 T^-al V^-lam mref/m, constant bath, uniform cold density.
ODE in s=ln xi (xi=m/t): V' = -r Q/(xi[(1+r)P - xi^2 V]), U'=-xi V', P'=-xi^2 V', F'=-Q, (fE)'=-kap F/c, Q=c kap (E-aT^4), kap = K mref/xi.  f(xi) and the surface factor from an angular sweep, iterated."""
import numpy as np, sys, time
from scipy.integrate import solve_ivp
from rth import MAT, G
a=1.3718e10*1e-18; c=29.9792458
xq,wq=np.polynomial.legendre.leggauss(8); xq=.5*(1+xq); wq=.5*wq
import ctypes as ct
LO=ct.CDLL('/home/claude/w/uni/libode.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); DD=ct.c_double; LO.shoot.argtypes=[A_,ct.c_int,A_,A_,DD,DD,DD,DD,DD,DD,DD,ct.c_int,A_,A_]; LO.shoot_from.argtypes=[A_,ct.c_int,A_,A_,DD,A_,DD,DD,ct.c_int,A_,A_]
class S:
    def __init__(s,M,mref,Tb,ximin=1e-6,mode='transport'):
        s.M=M; s.mref=mref; s.Tb4=a*Tb**4; s.xm=ximin; s.rt=1e-10; s.mode=mode; s.fs=(np.array([-50.,50.]),np.array([1/3,1/3])); s.as_,s.bs,s.fsurf=(.25,.25,1/3) if mode=='transport' else (.5,.5,1/3)
    def T(s,P,V): M=s.M; return (P*V**(1-M['mu'])/(M['r']*M['f']))**(1/M['b'])
    def foot(s,D):
        g=1+s.M['r']; r0=s.M['rho0']; return (g-1)/(g+1)/r0,2*D/(g+1),2*r0*D*D/(g+1)
    def shot(s,xf,D,dense=False):
        M=s.M; V0,U0,P0=s.foot(D); q=np.array([M['f'],M['b'],M['mu'],M['r'],M['k0']*s.mref,M['al'],M['lam']]); zf,ff=[np.ascontiguousarray(x,float) for x in (s.fs[0]+np.log(xf),s.fs[1])]; inf=np.zeros(8); nm=400000; out=np.zeros((nm,6)) if dense else np.zeros((1,6))
        st=LO.shoot(q,zf.size,zf,ff,xf,V0,U0,P0,1e-5,s.xm,s.rt,nm if dense else 1,out,inf); o=type('O',(),{})(); o.st=st; o.last=inf[3:8]; 
        if dense: o.t=out[:int(inf[1]),0]; o.y=out[:int(inf[1]),1:].T
        return o
    def crit(s,xf,lo,hi):
        up=lambda D:(lambda o:o.st==0)(s.shot(xf,D))
        while not up(hi): lo=hi;hi*=1.03
        while up(lo): hi=lo;lo*=.97
        for _ in range(60):
            m=.5*(lo+hi)
            if up(m): hi=m
            else: lo=m
            if hi-lo<1e-15*hi: break
        return hi,s.cont(xf,s.shot(xf,hi,True))
    def cont(s,xf,o,brk=(.6,.4,.25,.15,.1,.06,.03,.015,.006,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6,3e-7,1e-7)):
        """beyond y=0.1 the trajectory is put back on the separatrix by a tiny change of P (the direct shot loses it to round-off)"""
        M=s.M; q=np.array([M['f'],M['b'],M['mu'],M['r'],M['k0']*s.mref,M['al'],M['lam']]); zf,ff=[np.ascontiguousarray(x,float) for x in (s.fs[0]+np.log(xf),s.fs[1])]; zs=[np.log(xf*b) for b in brk if b>s.xm*3]+[np.log(xf*s.xm)]; T_,Y_=o.t,o.y; s.jump=[]
        for k in range(len(zs)-1):
            i=np.where(T_>=zs[k])[0][-1]; z0=T_[i]; y0=Y_[:,i].copy(); T_,Y_=T_[:i+1],Y_[:,:i+1]
            def go(d,dense=False):
                y=y0.copy(); y[2]*=1+d; inf=np.zeros(8); nm=200000; out=np.zeros((nm,6)) if dense else np.zeros((1,6)); st=LO.shoot_from(q,zf.size,zf,ff,z0,y,zs[-1],s.rt,nm if dense else 1,out,inf); return (st,out[:int(inf[1])]) if dense else st
            w=1e-9
            while go(w)!=0: w*=10
            hi=w; w=1e-9
            while go(-w)==0: w*=10
            lo=-w
            for _ in range(70):
                m=.5*(lo+hi)
                if go(m)==0: hi=m
                else: lo=m
                if hi-lo<1e-17: break
            st,out=go(hi,True); s.jump.append(hi); T_=np.r_[T_,out[1:,0]]; Y_=np.c_[Y_,out[1:,1:].T]
        o.t,o.y,o.last=T_,Y_,Y_[:,-1]; return o
    def bc(s,o):
        V,U,P,F,W=o.last; Es=W/s.fsurf; return (c*s.as_*s.Tb4-c*s.bs*Es-F)/(c*s.as_*s.Tb4)
    def solve(s,xf,D,tol=1e-8):
        w=.03; D0,o=s.crit(xf,D*(1-w),D*(1+w)); f0=s.bc(o); x1=xf*(1+(.2*f0 if abs(f0)>5e-3 else 1e-3*(1 if f0>=0 else -1))); D1,o=s.crit(x1,D0*.98,D0*1.02); f1=s.bc(o)
        for _ in range(12):
            if abs(f1)<tol or f1==f0: break
            x2=x1-f1*(x1-xf)/(f1-f0); xf,f0=x1,f1; x1=x2; w=min(.02,3*abs(x1/xf-1)+1e-6); D1,o=s.crit(x1,D1*(1-w),D1*(1+w)); f1=s.bc(o)
        s.xf,s.D,s.o,s.err=x1,D1,o,f1; return s
    def sweep(s):
        M=s.M; z=s.o.t[::-1]; Y=s.o.y[:,::-1]; T=s.T(Y[2],Y[0]); K=M['k0']*T**-M['al']*Y[0]**-M['lam']*s.mref; 
        # refine grid on optical depth: subdivide linearly (z,lnT,lnK)
        dt=.5*(K[1:]+K[:-1])*np.diff(z); n=np.clip(np.ceil(np.maximum(dt/.02,np.diff(z)/.02)),1,400).astype(int); zz=np.concatenate([z[i]+(z[i+1]-z[i])*np.arange(n[i])/n[i] for i in range(z.size-1)]+[z[-1:]])
        TT=np.exp(np.interp(zz,z,np.log(T))); KK=np.exp(np.interp(zz,z,np.log(K))); d=.5*(KK[1:]+KK[:-1])*np.diff(zz); Sx=.5*c*a*TT**4; N=zz.size; J=np.zeros(N);H2=np.zeros(N);Jo=0
        for m,w in zip(xq,wq):
            q=d/m; ex=np.exp(-q); g=np.where(q<1e-4,.5*q-q*q/6,1-(1-ex)/np.where(q<1e-4,1,q)); b=np.where(q<1e-4,.5*q-q*q/3,(1-ex)/np.where(q<1e-4,1,q)-ex)  # linear source: I2 = I1 ex + S1 b + S2 g
            I=.5*c*s.Tb4; J[0]+=w*I;H2[0]+=w*m*m*I
            for i in range(N-1): I=I*ex[i]+Sx[i]*b[i]+Sx[i+1]*g[i]; J[i+1]+=w*I;H2[i+1]+=w*m*m*I
            I=Sx[-1]; J[-1]+=w*I;H2[-1]+=w*m*m*I
            for i in range(N-2,-1,-1): I=I*ex[i]+Sx[i+1]*b[i]+Sx[i]*g[i]; J[i]+=w*I;H2[i]+=w*m*m*I
            Jo+=w*m*I
        f=H2/J; zz=zz-np.log(s.xf); s.zz,s.J=zz,J; return zz,f,Jo/J[0]
    def full(s,xf,D,nit=12,tol=3e-6):
        for k in range(nit if s.mode=='transport' else 1):
            s.solve(xf,D); print('  it',k,'xf %.7g D %.7g ms/t %.7g err %.1e'%(s.xf,s.D,s.M['rho0']*s.D,s.err),flush=True)
            if k and abs(s.xf/xf-1)<tol and abs(s.D/D-1)<tol: break
            xf,D=s.xf,s.D
            if s.mode=='transport': zz,f,bs=s.sweep(); s.fs=(zz,f); s.bs=bs; s.fsurf=f[0]
        return s
if __name__=='__main__':
    mat,mref,rho0,B,mode,xf,ms,xm=sys.argv[1],*map(float,sys.argv[2:5]),sys.argv[5],*map(float,sys.argv[6:9]); M=dict(MAT[mat]);M['rho0']=rho0
    t0=time.time(); s=S(M,mref,(1+B)**.25,ximin=xm,mode=mode).full(xf,ms/rho0); z=s.o.t; Y=s.o.y; T=s.T(Y[2],Y[0]); f=np.interp(z,*s.fs); Tr=(Y[4]/f/a)**.25
    i3=np.where(T>.3)[0][0]; h=np.interp(.3,T[i3-1:i3+1],z[i3-1:i3+1]); K=M['k0']*T**-M['al']*Y[0]**-M['lam']*mref
    print('ok',mat,mref,mode,'m_h(T=.3)/t %.6g m_s/t %.6g p+ %.6g Mbar  Ts %.4f F0 %.5g L(T>.3) %.4f bs %.4f %.0fs'%(np.exp(h),rho0*s.D,s.foot(s.D)[2]*1e6,T[-1],Y[3,-1],np.trapezoid(K[::-1][T[::-1]>.3],z[::-1][T[::-1]>.3]),s.bs,time.time()-t0))
    np.savez(f'runs/ode_{mat}_{mref:g}_{rho0:g}_{B:g}_{mode}.npz',xi=np.exp(z),V=Y[0],U=Y[1],P=Y[2],F=Y[3],T=T,Tr=Tr,f=f,ms=rho0*s.D,mh=np.exp(h))
