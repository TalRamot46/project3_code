import numpy as np, ctypes as ct
import rth; from rth import MAT, G, A_
LM=ct.CDLL('/home/claude/w/uni/libmg.so'); LM.run.argtypes=[A_,ct.c_int,A_,ct.c_int,A_,A_,ct.c_int,A_,A_,A_]; LM.set_groups.argtypes=[ct.c_int,A_,A_]
NT=700; LT=np.linspace(-12,2.5,NT)
_x=np.r_[0,np.geomspace(1e-4,60,6000)]; _b=15/np.pi**4*np.where(_x>0,_x**3/np.expm1(np.maximum(_x,1e-300)),0); _c=np.r_[0,np.cumsum(.5*(_b[1:]+_b[:-1])*np.diff(_x))]; _c/=_c[-1]
def groups(ng=14,floor=.02,emin=.35,emax=14.,shape='kramers',Tu=1.):
    """photon-energy groups (in units of Tu*100 eV); shape phi(x), x = h nu/T, normalised to a Rosseland mean of 1 at every T"""
    ed=np.r_[0,np.geomspace(emin,emax,ng-1),60.]*Tu; B=np.zeros((NT,ng)); P=np.zeros((NT,ng)); W=np.zeros((NT,ng))
    ph=(lambda x:floor+(-np.expm1(-x))/np.maximum(x,1e-3)**3) if shape=='kramers' else (lambda x:1+0*x)
    for j,l in enumerate(LT):
        T=np.exp(l); X=ed/T; cu=np.interp(X,_x,_c); cu[-1]=1.; b=np.diff(cu); B[j]=np.maximum(b,0)
        for g in range(ng):
            lo,hi=max(X[g],1e-3),X[g+1]; xs=np.geomspace(max(lo,hi*1e-3),hi,40); lw=2*np.log(xs)-np.logaddexp(0,-0)*0 - np.minimum(xs,600) ; w=np.exp(lw-lw.max())*xs; P[j,g]=(w*ph(xs)).sum()/w.sum()
    dB=np.gradient(B,LT,axis=0); W=np.maximum(B+dB/4,0); W/=W.sum(1,keepdims=True); R=(W/P).sum(1); P*=R[:,None]
    return ed,B,P,(B*P).sum(1)
def setg(ng,B,P): LM.set_groups(ng,np.ascontiguousarray(B),np.ascontiguousarray(P))
def run(M,mode='transport',Ts=1.,tau=0.,Bb=0.,etab=0.,chi=1.,n=0.,mref=1.,t0=1e-5,t1=10.,mmin=1e-8,mmax=1.,dlm=.02,T0=2.585e-5*3,cfl=.35,q2=1.5,q1=.1,dTm=.01,na=4,om=0.,tout=None,tprof=(),fT=.3,nsw=3):
    import time
    N=int(np.log(mmax/mmin)/dlm); mn=np.r_[0,mmin*np.exp(np.linspace(0,np.log(mmax/mmin),N+1))]; N=mn.size-1
    P=np.array([M['f'],M['b'],M['mu'],M['r'],M['k0'],M['al'],M['lam'],n,mref,chi,M['rho0'],Ts,tau,Bb,etab,dict(marshak=1,transport=2)[mode],T0,t0,t1,cfl,q2,q1,dTm,na,0,fT,om,nsw],float)
    tout=np.asarray(tout,float); tprof=np.asarray(tprof,float); o=np.full((tout.size,12),np.nan); pr=np.zeros((max(tprof.size,1),N,9)); inf=np.zeros(4); w=time.time()
    st=LM.run(P,N,mn,tout.size,tout,o,tprof.size,tprof if tprof.size else np.zeros(1),pr,inf); return dict(st=st,o=o,prof=pr,info=inf,wall=time.time()-w,N=N)
if __name__=='__main__':
    M=MAT['Cu']; to=[.05,.1,.2,.5,1.,2.]
    for nm,ga in(('gray shape, 6 groups',dict(ng=6,shape='gray')),('kramers floor .02',dict(ng=14,floor=.02)),('kramers floor .2',dict(ng=14,floor=.2))):
        ed,B,P,kp=groups(**ga); setg(ed.size-1,B,P); print(nm,'kP/kR at T=1: %.2f, at .3: %.2f, .03: %.2f'%tuple(np.interp(np.log([1,.3,.03]),LT,kp)),flush=True)
        d=run(M,'transport',Bb=.50678,etab=-.39303,t1=2.,mmax=.045,dlm=.025,tout=to); print('  st',d['st'],d['info'],'%.0fs'%d['wall']); 
        for r in d['o']: print('  t %.3g mh %.5g ms %.5g pf %.4g L %.3g T0 %.3f E %.4f'%(r[0],r[1],r[2],r[3]*1e6,r[4],r[5],r[8]/r[9]))
