"""patched solution for the C8H8 foam: diffusion on a dense wall + piston into 0.16 g/cc"""
from gsh import *; import rth3; from rth3 import run,setdrive; from zh import C8
setdrive(X.ZH[:,0],X.ZH[:,1]); r=.5; M={**C8,'r':r,'rho0':.16*40}; d=run(M,'marshak',Ts=1.,chi=1e4,t0=2e-5,t1=2.5,mmin=1e-8,mmax=.16*.045*7,dlm=.025,tout=np.geomspace(1e-3,2.5,140),fT=.5); o=d['o']; o=o[np.isfinite(o[:,3])]; t=o[:,0]; print('st',d['st'],'eps dense',np.interp(1.,t,o[:,1]/o[:,2]))
P=lambda s:np.exp(np.interp(np.log(s),np.log(t),np.log(o[:,3]))); ts=np.linspace(.2,2.45,30)
ms=shock(P,1+r,-.7,ts,t0=1e-3)*np.sqrt(.16); xs=ms/.16*1e4; mf=np.interp(ts,t,o[:,1]); dv=np.interp(X.ZS[:,0],ts,xs)/X.ZS[:,1]-1; print('patched shock',np.round(xs[::4],1),'at',np.round(ts[::4],2)); print('dev from measured: mean %.3f rms %.3f'%(dv.mean(),np.sqrt((dv**2).mean())),'eps patched at 1, 2 ns',np.interp([1.,2.],ts,mf/ms))
