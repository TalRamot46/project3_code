from fwd import shockm; import numpy as np,pickle
from scipy.integrate import quad
from eig2 import K
ts=np.geomspace(1.2,300,45); t0=2e-3; out={}
kw=dict(t0=t0,dlm=.004,res=1.5e-3)
for g,c in((1.4,0.),(1.25,-.45)):
    b=lambda t:t**c; a=shockm(b,g,ts,**kw)
    PP={'push x3':lambda t:t**c*(1+2*np.exp(-t**4)),'push x10':lambda t:t**c*(1+9*np.exp(-t**4)),'slow rise':lambda t:t**c*(1-.95*np.exp(-t**2))}
    I=quad(lambda t:t**c*.95*np.exp(-t**2),t0*.9,20,limit=300)[0]; A=I/(.2*np.sqrt(np.pi)); PP['slow rise + spike']=lambda t:t**c*(1-.95*np.exp(-t**2))+A*np.exp(-((t-1.5)/.2)**2)
    for n,p in PP.items():
        I0=quad(lambda t:float(p(np.array([t]))[0]-t**c),t0*.9,20,limit=400,points=[.5,1,1.5,2])[0]; m=shockm(p,g,ts,**kw); out[g,c,n]=(ts,m/a-1,I0,K(c,g)); d=m/a-1; pr=K(c,g)*I0*(1+c)/ts**(1+c)
        print(g,c,n,'I0 %.3f'%I0,'err at 10,30,100 [%]',np.round(100*np.interp(np.log([10,30,100]),np.log(ts),d),3),'pred',np.round(100*np.interp(np.log([10,30,100]),np.log(ts),pr),3),flush=True)
pickle.dump(out,open('figmem.pkl','wb'))
kk={}
for g,c in((1.4,0.),(1.25,-.45),(1.4,-.4)):
    tt=np.exp(np.linspace(np.log(.8),np.log(30),90)); a=shockm(lambda t:t**c,g,tt,t0=1e-2,dlm=.003,res=1.2e-3); b=shockm(lambda t:t**c*(1+.1*.5*(1+np.tanh(np.log(t)/.03))),g,tt,t0=1e-2,dlm=.003,res=1.2e-3); r=np.log(b/a); dD=r+np.gradient(r,np.log(tt))/(1+c/2); kk[g,c]=(tt,2*dD/np.log(1.1)); print(g,c,'done',flush=True)
pickle.dump(kk,open('figkern.pkl','wb'))
