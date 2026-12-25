"""All drives compatible with a measured first shock. Gaussian prior on ln p (random walk), Gauss-Newton, Laplace posterior. The shock record alone enters."""
import numpy as np
from ch import *
SN=np.array([.12,.4,.75,1.15,1.6,2.1,2.7,3.4,4.3,5.5,7.,9.,11.5,15.])
class Inv:
    def __init__(s,t,D,tend,sD=.02,st=.08,G=.6,mrate=2.0,rw=.55,t0=(1.,.6),lp0=(np.log(300.),.9),nb=14,c0=C0,S_=S,N=260):
        e=np.linspace(t[0],t[-1],nb+1); i=np.clip(np.digitize(t,e)-1,0,nb-1); ok=[k for k in range(nb) if (i==k).any()]; s.tb=np.array([t[i==k].mean() for k in ok]); s.Db=np.array([D[i==k].mean() for k in ok]); s.tend=tend; s.sD,s.st=sD,st; s.kw=dict(G=G,mrate=mrate,c0=c0,S=S_,N=N); s.sn=SN[SN<=tend+1.5]; n=s.sn.size
        s.mu=np.r_[t0[0],np.full(n,lp0[0])]; A=[]; A.append(np.r_[1/t0[1],np.zeros(n)]); r=np.zeros(n+1); r[1]=1/lp0[1]; A.append(r)
        for k in range(1,n): r=np.zeros(n+1); w=rw*np.sqrt(np.log(s.sn[k]/s.sn[k-1])/.45); r[k+1]=1/w; r[k]=-1/w; A.append(r)
        s.A=np.array(A); s.y=np.r_[np.log(s.Db)/sD,tend/st]
    def drive(s,th): t0=th[0]; return np.r_[t0,t0+s.sn,60.],np.r_[1.,np.exp(th[1:]),np.exp(th[-1])]
    def model(s,th):
        tn,pn=s.drive(th); x,a,mf,st=fwd(tn,pn,tmax=s.tend*1.6+2,**s.kw)
        if x.size<60: return np.full(s.y.size,1e3)
        D=Doft(x,a,s.tb,13); te=np.interp(195.*.985,x,a) if x[-1]>190 else a[-1]+(192-x[-1])/15; te+=195*.015/D[-1]; return np.r_[np.log(D)/s.sD,te/s.st]
    def solve(s,nit=14,th=None,verbose=False):
        th=s.mu.copy() if th is None else th; f=s.model(th); cost=lambda th,f:np.sum((s.y-f)**2)+np.sum((s.A@(th-s.mu))**2); c=cost(th,f); lam=1.
        for it in range(nit):
            J=np.zeros((s.y.size,th.size))
            for k in range(th.size): d=np.zeros(th.size); d[k]=.06; J[:,k]=(s.model(th+d)-s.model(th-d))/.12
            H=J.T@J+s.A.T@s.A; g=J.T@(s.y-f)-s.A.T@(s.A@(th-s.mu)); ok=False
            for _ in range(8):
                dl=np.linalg.solve(H+lam*np.diag(np.diag(H)),g); dl=np.clip(dl,-.8,.8); tn=th+dl; tn[0]=np.clip(tn[0],.05,s.tb[0]-.3); fn=s.model(tn); cn=cost(tn,fn)
                if cn<c: ok=True; break
                lam=max(lam*4,1e-3)
            if not ok: break
            conv=c-cn<1e-3*c; th,f,c=tn,fn,cn; lam/=6
            if conv and it>4: break
        s.th,s.f,s.H,s.c=th,f,H,c; s.C=np.linalg.inv(H); return s
    def best(s,starts=(.5,1.,1.6,2.2)):
        B=None
        for t0 in starts:
            for l in (np.log(150.),np.log(400.)):
                th=np.r_[t0,np.full(s.sn.size,l)]
                try: s.solve(th=th); ev=np.linalg.eigvalsh(s.H).min()
                except Exception: continue
                if ev>0 and np.isfinite(s.c) and (B is None or s.c<B[0]): B=(s.c,s.th.copy(),s.f.copy(),s.H.copy(),s.C.copy())
        s.c,s.th,s.f,s.H,s.C=B; s.C=.5*(s.C+s.C.T)+1e-12*np.eye(s.C.shape[0]); return s
    def sample(s,n=400,rng=np.random.default_rng(1)): L=np.linalg.cholesky(s.C); return s.th+(L@rng.normal(size=(s.th.size,n))).T
    def band(s,tg,n=400):
        B=[]; 
        for th in s.sample(n): tn,pn=s.drive(th); B.append(np.interp(tg,tn,np.log(pn),left=np.nan))
        B=np.array(B); return np.nanpercentile(B,[16,50,84],axis=0)
if __name__=='__main__':
    rng=np.random.default_rng(0); T=lambda t:np.where(t<.6,20.,np.where(t<1.,20+100*(t-.6)/.4,np.where(t<2.,120.,np.maximum(120-60*(t-2.)/1.5,60.)))); tn=np.linspace(.6,15,200); pn=T2p(T(tn)); x,a,mf,st=fwd(tn,pn); te=np.interp(195,x,a) if x[-1]>194 else a[-1]; t=np.linspace(2.5,te-.2,60); D=Doft(x,a,t,13)*(1+rng.normal(0,.01,60)); print('synthetic: breakout %.2f, D'%te,np.round(D[::10],1),'mf',round(mf,2))
    q=Inv(t,D,te).solve(); tg=np.array([.8,1.,1.3,1.6,2.,2.3,2.6,3.,3.5,4.,5.,6.,8.,10.]); b=q.band(tg); print('cost %.2f t0 %.2f'%(q.c,q.th[0])); print('t    ',tg); print('true ',np.round(T(tg))); [print(n,np.round(p2T(np.exp(b[i])))) for i,n in enumerate(('low  ','med  ','high '))]
