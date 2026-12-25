"""Which part of the pulse does a stepped-target shock velocity measure? d ln D / d ln T(t') per bin, transport simulation of the measured pulse."""
from alp import *; import sys,json
nm=sys.argv[1]; P,SH,ST=(HUO,HUO_SHOTS,HUO_STEP) if nm=='Huo' else (LI,LI_SHOTS,LI_STEP); Tm=np.mean([s[0] for s in SH]); Dm=np.mean([s[1] for s in SH])
tq=np.r_[0,np.geomspace(1e-3,.05,12),np.arange(.06,1.62,.01)]; Tq=np.interp(tq,P[:,0],P[:,1])/P[:,1].max()*Tm; rr=r2D(Dm)
def go(T,dl=.01):
    setdrive(tq,T); M=dict(MAT['Al']); M['rho0']=2.7; d=run(M,'transport',Ts=1.,chi=1.,t0=2e-5,t1=1.55,mmin=1e-9,mmax=2.7*75e-4,dlm=dl,tout=np.linspace(.01,1.55,1241),r2=rr,fT=.3); D,t=vel(d,ST); return D,t,d
D0,t0,d0=go(Tq); print(nm,'base D %.3f'%D0,'breakouts',np.round(t0,3),'wall %.1f'%d0['wall'],flush=True)
e=np.r_[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.,1.1,1.2,1.3,1.5]; a=.08; w=lambda x:.5*(1+np.tanh(x/.008)); S=[]
for lo,hi in zip(e[:-1],e[1:]):
    b=(w(tq-lo) if lo>0 else 1)*(1-w(tq-hi)); D,t,_=go(Tq*(1+a*b)); s=np.log(D/D0)/np.log(1+a); s1=-np.log(t[0]/t0[0])/np.log(1+a); S.append((lo,hi,s,s1)); print('  T+8%% in %.1f-%.1f ns: dlnD/dlnT %.3f   d ln(first breakout) %.3f'%(lo,hi,s,s1),flush=True)
print('sum %.3f'%sum(x[2] for x in S)); json.dump(dict(D0=D0,t0=list(t0),S=S),open('sensf_%s.json'%nm,'w'))
