from t2 import *
T=10.
for P0 in(1000.,5000.):
  for n in('fall','ramp'):
    p=lambda t:P0*PUL[n](t/T); q,s,w,mst=al(p,T); sn=(q['m'][w],q['rho'][w],q['p'][w]); E0=MG(*AL,R0); m0,t0,D0=path(E0,*sn,T,s); P1=E0.hug(m0,D0)[0]
    print(n,P0,'p(T)/p1 of the oldest matter %.2f'%(sn[2][0]/P1[0]))
    for tag,E in(('Gamma +10%',(5.35,1.34,2.2)),('Gamma -10%',(5.35,1.34,1.8)),('Gamma +25%',(5.35,1.34,2.5)),('Gamma -25%',(5.35,1.34,1.5)),('s +1%',(5.35,1.3534,2.)),('rho +2%',None),('p +5%',None)):
        E_=MG(*E,R0) if E else E0; r=sn[1]*(1.02 if tag=='rho +2%' else 1); pp=sn[2]*(1.05 if tag=='p +5%' else 1); m,t,D=path(E_,sn[0],r,pp,T,s); P=E_.hug(m,D)[0]; i=[0,m.size//4,m.size//2,3*m.size//4]
        print('   %-11s error of the shock pressure, oldest->newest [%%]:'%tag,np.round(100*(P[i]/P1[i]-1),1),' start of the path: t=%.3f (true %.3f) T'%(t[0]/T,t0[0]/T))
