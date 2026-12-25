from dens import *
for i,ph,T,sm in((5,'imc1',50.,.01),(5,'imc1',2.,.01),(1,'imc1',2.,.01),(5,'sn8',50.,.01)):
    s,r,eos,T_,m,ro,p,ms,mh=snapshot(i,ph,T,sm=sm); tt,pp,mm=history(r,s.P,m[0],ph); g=np.isfinite(pp)
    for nm,P in(('rho,p',p),('rho',density_only(eos,m,ro,T_,ms,s.P['om'])[0])):
        m1,t,Dd=path(eos,m,ro,P,T_,ms); a,b=drive(eos,m1,t,Dd,m,ro,P,n=350,robust=True); K=(a>1.2*t[0])&(a*1e9>tt[g][0]); tr=np.exp(np.interp(np.log(a[K]*1e9),np.log(tt[g]),np.log(pp[g]))); k=(tt>1.2*t[0]*1e9)&(tt<=T*1.001); pe=np.interp(tt[k]*1e-9,t,m1)/mm[k]-1
        print('T%d %s %g ns %-6s path rms %.2f%% drive rms %.2f%%'%(i,ph,T,nm,100*np.sqrt(np.mean(pe**2)),100*np.sqrt(np.mean((b[K]/tr-1)**2))))
