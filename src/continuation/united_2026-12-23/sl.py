from ex import *
mat,tau,rho,mref,Tb,ms,dl,t0=sys.argv[1],*map(float,sys.argv[2:9]); M=dict(MAT[mat]); M['rho0']=rho; e=line(M,tau); tp=[1e-2,1e-1,1.]
d=run(M,'transport',Ts=Tb,tau=tau,Bb=0.,n=e['n'],mref=mref,om=e['om'],t0=t0,t1=1.,mmin=float(sys.argv[9] if len(sys.argv)>9 else 1e-6)*1e-3*t0**e['cm'],mmax=1.35*ms,dlm=dl,tprof=tp,tout=np.geomspace(10*t0,1.,40)); o=d['o']; t=o[:,0]
print(mat,tau,'N',d['N'],'st',d['st'],'%.0fs'%d['wall']); print(np.c_[t,o[:,1]/t**e['cm'],o[:,2]/t**e['cm'],o[:,3]/t**e['cp'],o[:,4]][::4]); np.savez(f'sl_{mat}_{tau:g}_d{dl:g}.npz',o=o,prof=d['prof'],tp=tp)
