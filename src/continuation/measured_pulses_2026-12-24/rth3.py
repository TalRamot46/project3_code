import numpy as np, ctypes as ct, sys, json, time
LB=ct.CDLL('/home/claude/w/exp/librth3.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); LB.run.argtypes=[A_,ct.c_int,A_,ct.c_int,A_,A_,ct.c_int,A_,A_,A_]
G=1e-18
def setdrive(t=(),T=()):
    t=np.ascontiguousarray(t,float); T=np.ascontiguousarray(T,float); LB.setdrive(t.size,t.ctypes.data_as(ct.POINTER(ct.c_double)),T.ctypes.data_as(ct.POINTER(ct.c_double)))
MAT=dict(Au=dict(f=3.4e13*G,b=1.6,mu=.14,r=.25,k0=7200.,al=1.5,lam=.2,rho0=19.32),Cu=dict(f=5.7e13*G,b=1.35,mu=.14,r=.4,k0=2237.,al=2.21,lam=.29,rho0=8.96),Be=dict(f=8.8053e13*G,b=1.0902,mu=.0701,r=.5529,k0=402.8102,al=4.893,lam=.6726,rho0=1.85),Pb=dict(f=3.5e13*G,b=1.35,mu=.14,r=.3442,k0=13333.,al=2.02,lam=.23,rho0=11.34),Al=dict(f=9.04e13*G,b=1.2,mu=0.,r=.3,k0=1487.,al=3.1,lam=.3685,rho0=2.78))
def expo(M,tau=0.):
    a,b,l,m=M['al'],M['b'],M['lam'],M['mu']; cv=(1-tau*(4+a-2*b))/(2+l-2*m); cm=1+tau*(4-b)-m*cv-0  # energy: M+mu v = (4-b)tau+1 - (optical depth exponent); solve below
    # unknown M: momentum 2M+(2-mu)v=b tau+2
    M_=(b*tau+2-(2-m)*cv)/2; return dict(cv=cv,cm=M_,cp=b*tau-(1-m)*cv,cu=M_+cv-1,eL=M_-l*cv-a*tau)
def run(M,mode='transport',Ts=1.,tau=0.,Bb=0.,etab=0.,chi=1.,n=0.,mref=1.,t0=1e-6,t1=10.,mmin=1e-9,mmax=1.,dlm=.01,T0=2.585e-5*3,cfl=.35,q2=1.5,q1=.1,dTm=.01,na=8,rt=0,om=0.,tout=None,tprof=(),fT=.3,r2=0.,**k):
    M={**M,**k}; N=int(np.log(mmax/mmin)/dlm); mn=np.r_[0,mmin*np.exp(np.linspace(0,np.log(mmax/mmin),N+1))]; N=mn.size-1
    P=np.array([M['f'],M['b'],M['mu'],M['r'],M['k0'],M['al'],M['lam'],n,mref,chi,M['rho0'],Ts,tau,Bb,etab,dict(dirichlet=0,marshak=1,transport=2)[mode],T0,t0,t1,cfl,q2,q1,dTm,na,rt,fT,om,r2],float)
    tout=np.geomspace(max(t0*10,t1*1e-5),t1,120) if tout is None else np.asarray(tout,float); tprof=np.asarray(tprof,float); o=np.full((tout.size,12),np.nan); pr=np.zeros((max(tprof.size,1),N,9)); inf=np.zeros(4)
    w=time.time(); s=LB.run(P,N,mn,tout.size,tout,o,tprof.size,tprof if tprof.size else np.zeros(1),pr,inf); return dict(st=s,o=o,prof=pr,info=inf,wall=time.time()-w,N=N,mn=mn)
