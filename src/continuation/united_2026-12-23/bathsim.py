"""constant hohlraum temperature: transport and one-temperature diffusion (Marshak condition) at real density"""
from ex import *
mat,Tb,t1,dl,mode=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]; M=dict(MAT[mat]); 
if len(sys.argv)>6: M['rho0']*=float(sys.argv[6])
G={'Al':(3.9,.55),'Be':(5.8,.6),'Cu':(5.,.52),'Au':(8.,.5)}[mat]; mm=G[0]*1e-3*(Tb/2)**3*t1**G[1]; ms=M['rho0']*7e-3*(Tb/2)**1.75*t1
d=run(M,'transport' if mode=='TR' else 'marshak',Ts=Tb,tau=0.,Bb=0.,chi=1. if mode!='1T' else 1e4,t0=1e-6*t1,t1=t1,mmin=1e-7*mm,mmax=max(3*mm,1.6*ms),dlm=dl,tout=np.geomspace(1e-3*t1,t1,90),tprof=[.7,1.]); o=d['o']; print(mat,Tb,mode,d['st'],'%.0fs'%d['wall'],'N',d['N']); np.savez(f"bath_{mat}_{Tb:g}_{mode}{'' if len(sys.argv)<7 else '_r'+sys.argv[6]}.npz",o=o,prof=d['prof'])
t=o[:,0]; 
for q in(.4,.7,1.,1.5):
    f=lambda k:np.polyfit(np.log(t[abs(np.log(t/q))<.18]),np.log(o[abs(np.log(t/q))<.18,k]),1); a,b=f(1),f(2); print('  t %.1f mf %.3f mg rate %.3f | ms %.2f D %.1f km/s | p %.1f T0 %.3f'%(q,np.exp(np.polyval(a,np.log(q)))*1e3,np.exp(np.polyval(a,np.log(q)))*a[0]/q*1e3,np.exp(np.polyval(b,np.log(q)))*1e3,np.exp(np.polyval(b,np.log(q)))*b[0]/q/M['rho0']*10,np.interp(q,t,o[:,3])*1e6,np.interp(q,t,o[:,5])))
