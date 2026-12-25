import sys; from rth import *
# general drive T_s=t^tau: 1T reference -> bath coefficient B (Marshak) -> transport run with coefficient cf (1: Marshak, 1.0656: Milne)
mat,tau,rf,dl,t1=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); cfs=[float(x) for x in sys.argv[6].split(',')]
M=dict(MAT[mat]); M['rho0']*=rf; e=expo(M,tau); a=1.3718e-8; c=29.9792458
ms=dict(Au=.0208,Cu=.0221,Al=.0125)[mat]*(t1/2)**((2+e['cp'])/2)*rf**.5*1.35; kw=dict(tau=tau,t0=1e-5,t1=t1,mmin=1e-8,mmax=max(ms,.02),dlm=dl,tout=np.geomspace(1e-3,t1,100))
r=run(M,'dirichlet',chi=1e4,**kw)['o']; t=r[:,0]; z=t>.03; B=np.exp(np.mean(np.log(2*r[z,7]/(c*a*t[z]**(4*tau))*t[z]**e['eL']))); D={'1T':r}
L1=np.exp(np.mean(np.log(r[z,4]/t[z]**e['eL'])))
for cf in cfs:
    o=run(M,'transport',tau=tau,**{k:v for k,v in kw.items() if k!='tau'},Bb=B*cf,etab=-e['eL'])['o']; D[f'TR{cf:g}']=o
np.savez(f'runs/tau_{mat}_{tau:g}_r{rf:g}_d{dl:g}.npz',B=B,eL=e['eL'],cp=e['cp'],L1sim=L1,**D); print('ok',mat,tau,'eta %.4f cp %.4f B %.5f L1(T>.3) %.3f'%(e['eL'],e['cp'],B,L1),flush=True)
