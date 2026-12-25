from two import *; from pist2 import shock
def kmem(c,g,w=.05):
    ts=np.geomspace(3,3000,7); p0=lambda q:q**c; p1=lambda q:q**c*(1-w*(1/(1+q**6))); r=1-shock(p1,g,c,ts,t0=1e-3,dlm=.004)/shock(p0,g,c,ts,t0=1e-3,dlm=.004); q=np.geomspace(1e-5,50,200000); N=np.trapezoid(w/(1+q**6)*q**(c+1),np.log(q)); return r/(.5*(1+c)*(2+c)*N*ts**-(1+c)),ts
for m,tau in(('Au',0),('Cu',0),('Al',0),('Au',.122957)):
    L=lims(m,tau); k,ts=kmem(L['cp'],1+L['M']['r']); print(m,tau,'gamma',1+L['M']['r'],'k_mem',np.round(k,3))
