import sys; from rth import *
# usage: mat rhofac model dlm t1 [Ts] [k0fac] [Bfac] tag
mat,rf,model,dl,t1=sys.argv[1],float(sys.argv[2]),sys.argv[3],float(sys.argv[4]),float(sys.argv[5]); Ts=float(sys.argv[6]) if len(sys.argv)>6 else 1.; kf=float(sys.argv[7]) if len(sys.argv)>7 else 1.; bf=float(sys.argv[8]) if len(sys.argv)>8 else 1.; tag=sys.argv[9] if len(sys.argv)>9 else ''
M=dict(MAT[mat]); M['rho0']*=rf; M['k0']*=kf
B={'Au':(.169653,.411458),'Cu':(.50678,.39303),'Al':(.56322,.42221)}[mat]
# scaling of the bath coefficient with Ts and k0: B ~ F/(aTs^4) ~ (m e/t)/T^4 at 1 ns
ex=expo(M); 
# m,v at fixed t: momentum m^2 v^(2-mu)=f T^b t^2 ; diffusion T^4/(k0 T^-al v^-lam m)=f T^b v^mu m/t
import numpy as np
b_,a_,l_,m_=M['b'],M['al'],M['lam'],M['mu']; A=np.array([[2,2-m_],[2,m_-l_]]); dT=np.linalg.solve(A,[b_,4-b_+a_]); dk=np.linalg.solve(A,[0,-1]) # d(ln m, ln v)/dlnT , dlnk0
BT=dT[0]+m_*dT[1]+b_-4; Bk=dk[0]+m_*dk[1]; mfT=dT[0]
Bb=B[0]*Ts**BT*kf**Bk*bf
ms=.6*(rf)**.5*Ts**1.5*(t1/50)**.77; mmax=max(ms*{'Au':.6,'Cu':.7,'Al':.45}[mat]*1.3,.02)
mode,chi={'1T':('dirichlet',1e4),'2T':('marshak',1.),'TR':('transport',1.),'1TM':('marshak',1e4)}[model]
if mode=='dirichlet': Bb=0
tp=[x for x in (.05,.1,.2,.5,1,2,5,10,20,50) if x<=t1]
d=run(M,mode,Ts=Ts,Bb=Bb,etab=-B[1],chi=chi,t0=1e-5,t1=t1,mmin=1e-8,mmax=mmax,dlm=dl,tprof=tp,tout=np.unique(np.r_[np.geomspace(1e-3,t1,100),tp]))
fn=f'runs/{mat}_r{rf:g}_{model}_d{dl:g}_T{Ts:g}_k{kf:g}{tag}.npz'; np.savez(fn,o=d['o'],prof=d['prof'].astype('f4'),tp=tp,BT=BT,Bk=Bk,dT=dT,dk=dk)
o=d['o'][-1]; print('ok',fn,'st',d['st'],d['info'],'N',d['N'],'%.0fs'%d['wall'],'t %.3g mh %.5g ms %.5g pf %.4g L %.3g T0 %.4f E %.4f mmax %.3g'%(o[0],o[1],o[2],o[3]*1e6,o[4],o[5],o[8]/o[9],mmax),flush=True)
