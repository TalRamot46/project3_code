"""Exact x/t family (opacity ~ 1/m, constant drive, uniform density): scan the opacity through the supersonic-subsonic transition.
Isothermal front theory: no-shock front needs D>2 c_T; at D=2 c_T the compression is 2."""
from foam import *
import sys
M0=dict(F['SiO2'])
def one(kfac,r,rho=.069,T=1.25,t1=.5,dl=.012,n=1.,mode='transport',mat='SiO2',tau=0.):
    M={**F[mat],'r':r,'rho0':rho}; M['k0']*=kfac; mm=rho*.9*t1*2; d=run(M,mode,Ts=T,tau=tau,Bb=0.,n=n,mref=rho*.1*t1,t0=1e-4*t1,t1=t1,mmin=1e-6*rho*.1*t1,mmax=mm,dlm=dl,tprof=[.25*t1,.5*t1,t1],tout=[t1]); R=[]
    for k,t in enumerate((.25*t1,.5*t1,t1)):
        p=d['prof'][k]; m,rh,P,u,Te=p[:,0],p[:,1],p[:,2],p[:,3],p[:,4]; ih=np.where(Te>.5*Te[:len(Te)//2].max())[0][-1]; mh=m[ih]; Dh=mh/rho/t
        j=np.argmax(rh); jm=max(0,ih-1); comp=rh.max()/rho; q=np.where((m<mh)&(m>.2*mh))[0]; jp=q[np.argmax(rh[q])]; cT=np.sqrt(P[jp]/rh[jp]); ahead=u[np.searchsorted(m,1.15*mh)]/u.max() if m[-1]>1.15*mh else np.nan
        js=np.where(u>.05*np.nanmax(u))[0][-1]; R.append((t,Dh*10,Dh/cT,rh[jp]/rho,comp,mh/m[js],Te[jp]))
    return np.array(R),d
if __name__=='__main__':
    r=float(sys.argv[1]); print('r',r,' cols: t, front speed[um/ns *1e-3..], M=D/c_T behind the front, compression behind the front, max compression, mh/ms, T behind front')
    for k in(.03,.06,.1,.15,.2,.3,.45,.7,1.,1.5,3.):
        R,d=one(k,r); print('k %.2f st %d'%(k,d['st']),np.round(R[-1],3),' | self-similar? M at 3 times',np.round(R[:,2],2),'mh/ms',np.round(R[:,5],2),flush=True)
