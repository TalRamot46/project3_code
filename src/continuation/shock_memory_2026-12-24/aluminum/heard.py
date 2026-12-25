"""Spread of T(D_s) over pulse shapes: peak temperature versus temperature at the time the shock heard. Transport simulations, aluminum, 25->40 um step."""
from alp import *; import pickle,sys
SH={'constant':lambda t:1+0*t,'t^0.1':lambda t:np.clip(t,1e-3,1)**.1,'t^0.2':lambda t:np.clip(t,1e-3,1)**.2,'t^0.4':lambda t:np.clip(t,1e-3,1)**.4,'high start':lambda t:.82+.18*.5*(1-np.tanh((t-.35)/.05)),'measured (Huo)':lambda t:np.interp(t,HUO[:,0],HUO[:,1]),
    'measured (Li)':lambda t:np.interp(t,LI[:,0],LI[:,1]),'falling after 0.4 ns':lambda t:np.where(t<.4,1.,(np.maximum(t,.4)/.4)**-.25),'late peak':lambda t:.65+.35*np.exp(-((t-1.1)/.35)**2)}
tq=np.r_[0,np.geomspace(1e-3,.05,12),np.arange(.06,2.6,.01)]
def go(shape,Tpk,step=(25.,40.),dl=.02,te=2.2):
    T=SH[shape](tq); T=T/T.max()*Tpk; setdrive(tq,T); D=35*(Tpk/1.56)**1.6
    for it in range(1): M=dict(MAT['Al']); M['rho0']=2.7; d=run(M,'transport',Ts=1.,chi=1.,t0=2e-5,t1=te,mmin=1e-9,mmax=2.7*90e-4,dlm=dl,tout=np.linspace(.02,te,437),r2=r2D(D),fT=.3); Dm,t=vel(d,step)
    ok=t[1]<te-.02; return Dm,t,T,ok,d['wall']
if __name__=='__main__':
    R=[]
    for Tpk in eval(sys.argv[1]):
        for s in eval(sys.argv[2]):
            te=2.6 if Tpk<1.5 else 2.2 if Tpk<1.8 else 1.7; D,t,T,ok,w=go(s,Tpk,te=te); R.append((s,Tpk,D,t,T,ok)); print('%-22s peak %.0f eV  D %.2f  breakouts %.2f %.2f ok %s %.0fs'%(s,Tpk*100,D,*t,ok,w),flush=True); pickle.dump((tq,R),open(sys.argv[3],'wb'))
