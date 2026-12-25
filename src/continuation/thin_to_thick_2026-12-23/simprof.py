from two import *; from rth import run
B=dict(Au=(.169653,.411458),Cu=(.50678,.39303),Al=(.56322,.42221)); m=sys.argv[1]; L=lims(m); u=natural(L['M']); Th=np.array([.27,1.15,3.2]); t=u['t']*Th**(1/L['eta']); M=dict(L['M']); M['rho0']*=100
b=2*L['S0']*u['t']**L['eta']; t1=t[-1]*1.0001; mm=3.2*L['xf']*u['m']*Th[-1]**(L['cm']/L['eta'])*6
print(m,'times ns',t,'B theory/used',b/B[m][0]); d=run(M,'transport',Bb=B[m][0],etab=-B[m][1],t0=t[0]*1e-5,t1=t1,mmin=1e-12,mmax=mm,dlm=.01,tprof=t,tout=np.geomspace(t[0]*.1,t1,30)); print(d['st'],d['wall']); np.savez(f'simprof_{m}.npz',prof=d['prof'],t=t,Th=Th,o=d['o'],m=u['m'],p=u['p'],v=u['v'],tn=u['t'],mm=mm)
o=d['o']; print(np.c_[o[:,0]/u['t'],o[:,1],o[:,2]][::6])
