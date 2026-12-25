from cinv import invert; import numpy as np,pickle
from invtest2 import P,g
from scipy.interpolate import UnivariateSpline
R=pickle.load(open('invtest.pkl','rb')); rng=np.random.default_rng(1)
def rec(ts,D,sm):
    """from D(t) alone: smooth, integrate to get the mass, invert"""
    x=np.log(ts); sp=UnivariateSpline(x,np.log(D),k=4,w=np.full_like(x,1/sm),s=x.size); d=np.exp(sp(x)); m=np.r_[0,np.cumsum(.5*(d[1:]+d[:-1])*np.diff(ts))]+d[0]*ts[0]; return invert(ts,m,d,g,noisy=True)
if __name__=="__main__":
  for n in P:
      ts,a,D,t,q=R[n]; out=[]
      for k in range(12):
          nk=60; xn=np.linspace(np.log(ts[0]),np.log(ts[-1]),nk); e=np.interp(np.log(ts),xn,rng.normal(0,.02,nk))         # 2% noise, independent on 60 log intervals
          tt,pp=rec(ts,D*(1+e),.014); w=(tt>.05)&(tt<2)&np.isfinite(pp); e2=pp[w]/P[n](tt[w])-1; out.append((np.sqrt(np.mean(e2**2)),tt[w].max()/2))
      print('%-14s 2%% noise in D -> rms error of the drive pressure %.1f%% (pressure alone: 2x2%% = 4%% -> smoothed)'%(n,100*np.median([o[0] for o in out])),"known to %.2f of the time (median)"%np.median([o[1] for o in out]),flush=True)
