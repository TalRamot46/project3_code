"""1D gray transport runs of published foam experiments: when does the shock separate from the heat front? (constant drive, no side losses)"""
import sys; sys.path[:0]=['/home/claude/w/uni']
import numpy as np; from rth import run; G=1e-18
F=dict(SiO2=dict(f=8.77e13*G,b=1.1,mu=.09,k0=9175.,al=3.53,lam=.75),C8H8=dict(f=21.17e13*G,b=1.06,mu=.06,k0=2818.1,al=2.79,lam=.81),Ta2O5=dict(f=4.78e13*G,b=1.37,mu=.12,k0=8433.3,al=1.78,lam=.24))
def go(mat,rho,T,t1,r=.3,dl=.01,tp=None,tau=0.,mode='transport'):
    M={**F[mat],'r':r,'rho0':rho}; tp=np.geomspace(.02*t1,t1,24) if tp is None else np.array(tp); mm=rho*0.6*t1; d=run(M,mode,Ts=T,tau=tau,Bb=0.,t0=1e-5*t1,t1=t1,mmin=1e-7*rho*.1*t1,mmax=mm,dlm=dl,tprof=tp,tout=tp); out=[]
    for k,t in enumerate(tp):
        p=d['prof'][k]; m,rh,P,u,Te,Tr,x=p[:,0],p[:,1],p[:,2],p[:,3],p[:,4],p[:,5],p[:,7]; ih=np.where(Te>.5*T*1.)[0]; ih=ih[-1] if len(ih) else 0; js=np.where(P>.3*P[max(ih-1,0)])[0][-1]; js2=np.where(np.abs(u)>.05*np.max(u))[0]; js=js2[-1]; comp=rh[max(ih-3,0):].max()/rho; out.append((t,(x[ih])*1e4,x[js]*1e4,comp,m[ih]/m[js],Te[ih]))
    return np.array(out),d
if __name__=='__main__':
    for mat,rho,T,t1 in(('SiO2',.069,1.25,4.),('C8H8',.16,1.55,2.)):
        for r in(.3,.5):
            o,d=go(mat,rho,T,t1,r); print(mat,rho,T,'r',r,'st',d['st'],'%.0fs N %d'%(d['wall'],d['N'])); print('   t[ns] x_heat x_shock[um] compression mh/ms'); print(np.round(o[::2,:5],3),flush=True)
