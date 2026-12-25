from fwd import shockm; from cinv import invert; from invtest import deriv,sm; import numpy as np,pickle
g=1.4
P={'picket':lambda t:1+1.5*np.exp(-((t-.15)/.08)**2),'rise and fall':lambda t:(.15+.85*(1-np.exp(-(t/.25)**2)))*(1+(t/1.0)**6)**(-1/5),
   'dip':lambda t:1-.35*np.exp(-((t-.3)/.1)**2),'foot + main':lambda t:.4+.6*sm(t,.5,.15),'ramp':lambda t:.1+1.5*t}
if __name__=='__main__':
    ts=np.geomspace(.008,2,420); R={}
    for n,p in P.items():
        a=shockm(p,g,ts); m,D=deriv(ts,a,3e-4); t,q=invert(ts,m,D,g); k=(t>.04)&np.isfinite(q)&(t<2); e=q[k]/p(t[k])-1; R[n]=(ts,a,D,t,q)
        pr=2/(g+1)*D**2; r=(pr/p(ts))[ts>.05]
        print('%-14s recovered to %.2f of the time; error rms %.2f%% max %.2f%% at t=%.2f | naive (shock pressure at the same time): rms %.0f%%'%(n,t[k].max()/2,100*np.sqrt(np.mean(e**2)),100*np.abs(e).max(),t[k][np.argmax(np.abs(e))],100*np.sqrt(np.mean((r-1)**2))),flush=True)
    pickle.dump(R,open('invtest.pkl','wb'))
