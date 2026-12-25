from rtt import *
from scipy.optimize import brentq
import sys
B=(.56322,.42221); BT=-.2156
def obs(d,Ts):
    r=[]
    for k,t in enumerate((.5,1.,2.,3.)):
        p=d['prof'][k]; h=np.where(p[:,4]>.3*Ts)[0][-1]; xf=np.interp(.3*Ts,p[[h+1,h],4],p[[h+1,h],7]); o=d['o'][np.argmin(abs(d['o'][:,0]-t))]; r.append((xf*1e4,o[1]*1e3,o[3]*1e6))
    return np.array(r)
for Ts in [float(x) for x in sys.argv[1].split(",")]:
    kw=dict(t0=1e-5,t1=3.,mmin=1e-8,mmax=.05*Ts**1.7,dlm=float(sys.argv[2]),tprof=(.5,1.,2.,3.),tout=np.array([.5,1.,2.,3.]),Ts=Ts)
    M=MAT['Al']; tr=obs(run(M,'transport',Bb=B[0]*Ts**BT,etab=-B[1],**kw),Ts); D={k:obs(run({**M,'k0':M['k0']*k},'dirichlet',chi=1e4,**kw),Ts) for k in(1.,1.2,1.4,1.7,2.1)}
    ks=np.array(list(D)); 
    for j,n in enumerate(('front position','ablated mass','front pressure')):
        out=[]
        for i in range(4):
            y=np.array([D[k][i,j] for k in ks]); s=np.argsort(y); out.append(np.exp(np.interp(np.log(abs(tr[i,j])),np.log(abs(y[s])),np.log(ks[s])))) if (y>0).all() or (y<0).all() else out.append(np.nan)
        print('T %g heV, multiplier matching the %s at 0.5,1,2,3 ns:'%(Ts,n),np.round(out,2),flush=True)
print('published fit 1.75-0.25t:',[1.62,1.5,1.25,1.0])
