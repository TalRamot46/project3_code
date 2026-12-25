from a3 import *
for i in(1,2,5,6,4):
    s=pv.Solution(i);t=2.;pf=s.psh*t**s.ts;mf=s.mf(t)
    o=[]
    for k in range(-6,7):
        r=Run(i,'chi1000');n=int(np.argmin(abs(r.t-t)))+k
        if n<0 or n>=len(r.t): continue
        q=r.f(n);mh,_=front(s.P,q['mc'],q['p'],q['rho']); p0=s.psh*q['t']**s.ts
        w=(q['mc']>1.06*mh)&(q['mc']<1.8*mh); c=np.polyfit(q['mc'][w]/mh-1,q['p'][w]/p0,1); o.append((q['t'],mh/s.mf(q['t']),c[1],np.interp(1.1*mh,q['mc'],q['p'])/p0))
    o=np.array(o); print('T%d Pi-1 %.4f | front p/p_f extrapolated: mean %.4f (%.4f-%.4f) -> %.2f (Pi-1) | at 1.1mh %.4f | mh/mf %.3f'%(i,s.Pi(t)-1,o[:,2].mean(),o[:,2].min(),o[:,2].max(),(o[:,2].mean()-1)/(s.Pi(t)-1),o[:,3].mean(),o[:,1].mean()))
print('hydro, piston at the heat front with p_f, lag/(Pi-1):')
for i in(1,2,5,6,4):
    s=pv.Solution(i);print(i,[ (run(i,T,lambda t:s.mf(t),lambda t:s.psh*t**s.ts)[0]-run(i,T,lambda t:0*t,lambda t:s.psh*t**s.ts)[0])/(s.Pi(T)-1) for T in(2.,)])
print('T_rad of S8 over diffusion')
for i,t in((1,2.),(5,2.),(6,2.),(5,50.),(6,50.)):
    s=pv.Solution(i);a,b=Run(i,'2T').at(t),Run(i,'sn8').at(t);y=np.array([.003,.01,.03,.05,.1,.2]);f=lambda q:np.interp(y*s.mf(q['t']),q['mc'],q['T_rad'])
    print(i,t,np.round((f(b)/f(a)-1)*100,2))
