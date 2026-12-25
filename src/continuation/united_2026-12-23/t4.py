from ex import *
M=dict(MAT['Al']); M['rho0']=2.78; tau=-.06; e=line(M,tau)
for t0,fm in((1e-3,1e-4),(1e-3,1e-5),(1e-2,1e-6)):
    d=run(M,'transport',Ts=1.25,tau=tau,Bb=0.,n=e['n'],mref=4e-4,om=e['om'],t0=t0,t1=2*t0,mmin=fm*1e-3*t0**e['cm'],mmax=1.35*.0106*(2*t0)**e['cm'],dlm=.03,tout=np.geomspace(1.2*t0,2*t0,4)); print(t0,fm,d['st'],d['info'],d['o'][-1,:4])
    d=run(M,'transport',Ts=1.25,tau=tau,Bb=0.,n=0.,mref=4e-4,om=e['om'],t0=t0,t1=2*t0,mmin=fm*1e-3*t0**e['cm'],mmax=1.35*.0106*(2*t0)**e['cm'],dlm=.03,tout=np.geomspace(1.2*t0,2*t0,4)); print('  n=0',d['st'],d['info'])
    d=run(M,'transport',Ts=1.25,tau=tau,Bb=0.,n=e['n'],mref=4e-4,om=0.,t0=t0,t1=2*t0,mmin=fm*1e-3*t0**e['cm'],mmax=1.35*.0106*(2*t0)**e['cm'],dlm=.03,tout=np.geomspace(1.2*t0,2*t0,4)); print('  om=0',d['st'],d['info'])
