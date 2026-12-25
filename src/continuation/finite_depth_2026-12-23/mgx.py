from mg import *
M=dict(MAT['Al']); 
for fl in(.02,.002):
    ed,B,P,kp=groups(ng=16,floor=fl); setg(ed.size-1,B,P); d=run(M,'transport',Bb=1.44140625,etab=0.,n=1.,mref=4e-4,t0=1e-6,t1=2e-2,mmin=1e-10,mmax=8e-3*2e-2*1.2,dlm=.02,tout=np.geomspace(1e-4,2e-2,9),tprof=(1e-3,1e-2)); o=d['o']; i=np.argmin(abs(LT)); print('kP/kR %.1f'%kp[i],d['st'],'%.0fs'%d['wall']); print('  mh/t',np.round(o[:,1]/o[:,0]*1e3,4)); print('  ms/t',np.round(o[:,2]/o[:,0]*1e3,4)); print('  pf',np.round(o[:,3]*1e6,3),flush=True)
