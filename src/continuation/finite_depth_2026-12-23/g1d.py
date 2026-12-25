import sys; from rth import *
# all-in-one: kappa ~ 1/m, constant drive, uniform density
mat,mref,rho0,B,mode,dl,rt=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),sys.argv[5],float(sys.argv[6]),int(sys.argv[7])
M=dict(MAT[mat]); M['rho0']=rho0; t0=1e-6; t1=1e-1*1 if len(sys.argv)<9 else float(sys.argv[8])
# constant-state estimate m_f ~ mdot t ; mesh spans
tp=[1e-4,1e-3,1e-2,1e-1]; tp=[x for x in tp if x<=t1]
d=run(M,mode,Bb=B,etab=0.,n=1.,mref=mref,t0=t0,t1=t1,mmin=1e-13,mmax=60*t1*1e-3*(rho0/9)**.5,dlm=dl,tprof=tp,tout=np.geomspace(1e-5,t1,33),rt=rt)
np.savez(f'runs/G_{mat}_{mref:g}_{rho0:g}_{B:g}_{mode}_d{dl:g}_rt{rt}_deep.npz',o=d['o'],prof=d['prof'],tp=tp)
print('ok',d['st'],d['info'],'N',d['N'],'%.0fs'%d['wall'])
for r in d['o'][::4]: print('t %.3e mh/t %.6g ms/t %.6g pf %.5g L %.4f T0 %.4f Es/a %.4f F %.5g E %.4f gapT %.4f'%(r[0],r[1]/r[0],r[2]/r[0],r[3]*1e6,r[4],r[5],r[6]/1.3718e-8,r[7],r[8]/r[9],r[11]))
