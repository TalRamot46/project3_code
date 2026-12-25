import numpy as np, ctypes as ct
L_=ct.CDLL('/home/claude/w/nif/libch.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); D_=ct.c_double; L_.run.argtypes=[ct.c_int]+[D_]*6+[ct.c_int,A_,A_,D_,D_,D_,D_,A_,A_]
C0,S=2.71,1.305    # CH Hugoniot, Barrios 2010: Us=21.029+1.305(Up-14.038)
PA,TA=2000.,160.   # p[GPa]=2000 (T/160)^3.5 : Olson 2011, 20 Mbar at 160 eV
T2p=lambda T:PA*(np.asarray(T)/TA)**3.5; p2T=lambda p:TA*(np.asarray(p)/PA)**(1/3.5)
def fwd(tn,pn,G=.6,N=260,R0=1108.,Lz=195.,r0=1.05,tmax=16.,mrate=2.0,cfl=.3,c0=C0,S=S):
    """arrival time at Lagrangian depth x. mdot = mrate (T/160)^3 mg/cm2/ns = mrate*10*(p/PA)^(3/3.5) in g/cc um/ns"""
    arr=np.zeros(N+1); mf=np.zeros(1); tn=np.ascontiguousarray(tn,float); pn=np.ascontiguousarray(pn,float); s=L_.run(N,R0,Lz,r0,c0,S,G,tn.size,tn,pn,mrate*10/PA**(3/3.5),3/3.5,tmax,cfl,arr,mf); x=np.r_[0,(np.arange(N)+.5)*Lz/N]; k=arr>0; k[0]=False; return x[k],arr[k],mf[0]/10,s
def Doft(x,a,t,w=9):
    """smoothed velocity at times t"""
    n=max(3,w); xs=.5*(x[n:]+x[:-n]); ts=.5*(a[n:]+a[:-n]); D=(x[n:]-x[:-n])/np.maximum(a[n:]-a[:-n],1e-4); return np.interp(t,ts,D)
if __name__=='__main__':
    import time
    for p in(150.,300.,500.):
        u=(-C0+np.sqrt(C0**2+4*S*p/1.05))/2/S; D=C0+S*u
        for N in(200,400):
            w=time.time(); x,a,mf,s=fwd([0,.01,20],[p,p,p],N=N,R0=1e5,mrate=0.); w=time.time()-w; print('p %.0f GPa planar: D exact %.2f, code %s (N %d, st %d, %.1f ms)'%(p,D,np.round(Doft(x,a,[2.,4.,6.]),2),N,s,w*1e3))
    x,a,mf,s=fwd([0,.01,20],[300,300,300]); print('spherical, ablating: D(t)',np.round(Doft(x,a,[1,2,4,6,8]),2),'mf %.2f mg/cm2'%mf,s)
