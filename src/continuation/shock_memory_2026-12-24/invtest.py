import sys; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/mem']
import numpy as np, os
os.chdir('/home/claude/w/thy'); from pist2 import shock; os.chdir('/home/claude/w/mem')
from cinv import invert; from scipy.interpolate import UnivariateSpline
import pickle
g=1.4; c=0.
sm=lambda t,a,w:.5*(1+np.tanh((t-a)/w))
P={'picket':lambda t:1+1.5*np.exp(-((t-.15)/.08)**2),'rise and fall':lambda t:(.15+.85*(1-np.exp(-(t/.25)**2)))*np.where(t>.8,(np.maximum(t,.8)/.8)**-1.2,1),
   'two dips':lambda t:1-.35*np.exp(-((t-.25)/.06)**2)-.35*np.exp(-((t-.6)/.06)**2),'gentle foot + main':lambda t:.4+.6*sm(t,.5,.15)}
def deriv(ts,m,s):
    x=np.log(ts); y=np.log(m); sp=UnivariateSpline(x,y,w=np.full_like(x,1/s),k=4,s=x.size); return np.exp(sp(x)),np.exp(sp(x))*sp.derivative()(x)/ts
if __name__=='__main__':
    ts=np.geomspace(.01,2,420); R={}
    for n,p in P.items():
        a=shock(p,g,c,ts,t0=2e-3,dlm=.004,res=1.5e-3); m,D=deriv(ts,a,3e-4); t,q=invert(ts,m,D,g); k=t>.03; e=q/p(t)-1; R[n]=(ts,a,D,t,q)
        print('%-20s recovered up to %.2f of the time; error rms %.2f%% max %.2f%% | shock pressure/drive at same time: %.2f-%.2f'%(n,t.max()/2,100*np.sqrt(np.mean(e[k]**2)),100*np.abs(e[k]).max(),*(lambda r:(r.min(),r.max()))((2/(g+1)*D**2/p(ts))[ts>.05])),flush=True)
        # noise: 1% random in D with correlation of 3% of the time
    pickle.dump(R,open('invtest.pkl','wb'))
