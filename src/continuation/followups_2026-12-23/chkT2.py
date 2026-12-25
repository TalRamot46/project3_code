from exbin import *; from tm import target
for g,rho0,r2 in(('G5',0.053924,2.1),):
    m=S[f'model/{g}/eps0.25']; tau=Fr(m['point']['tau']).limit_denominator(5000); e=Exact(tau,rho0,gam2=1+r2).solve(); mf=e.xif*e.ms; ms=float(np.exp(e.lms)); r=e.sh.integrate(ms,mf,1e-9,dense=True); am=-e.f.c
    pm=r['p']+(am*mf/1e-9)**2*r['V']; q=m['point']
    for N,cfl,qq,ql in((3000,.4,1.5,.3),(12000,.4,1.5,.3),(3000,.1,1.5,.3),(3000,.4,1.0,.1),(3000,.4,2.,.5)):
        o=target(N,rho0,q['omega'],1+r2,1.4*ms,1e-9,mf,q['a_m'],pm,q['a_p'],0,0,1.0,full=True,cfl=cfl,qq=qq,ql=ql); M_=np.linspace(0,1.4*ms,N+1); mm=.5*(M_[1:]+M_[:-1]); 
        z=[]
        for y in(1.02*mf,.4*ms,.7*ms,.95*ms):
            u,p=r['sol'].sol(y); V=(r['A_s']*(y/ms)**e.sh.kA/p)**(1/(1+r2)); z.append('%.4f/%.4f/%.4f'%(np.interp(y,mm,o['p'])/p,np.interp(y,M_,o['u'])/u,np.interp(y,mm,o['v'])/V))
        print('ok',N,cfl,qq,ql,'ms %.5f'%(o['ms']/ms),z,flush=True)
