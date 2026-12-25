"""data of the snapshot figure"""
from dens import *; from t1 import *; import pulses as PU, json, pickle; from info2 import post
O={}
for n in('late drop','decay in steps'):
    p=PU.PUL2[n]; q,s,w,eos,m,t,Dd,mst=case(p,g=1.4); sn=(q['m'][w],q['rho'][w],q['p'][w]); a,b=drive(eos,m,t,Dd,*sn,n=300,mstar=mst); c,d=drive(eos,m,t,Dd,*sn,n=300,mstar=mst,late=False); x=q['m'][w]/s; O[n]=dict(a=a,b=b,tr=(q['t'],q['rec'][:,0]),z0=c.max(),x=x,rho=sn[1]/6.,p=sn[2])
for i,T in((5,50.),(6,50.),(1,2.),(3,2.)):
    s,r,eos,T_,m,ro,p,ms,mh=snapshot(i,'sn8',T,tmin=.05 if i==3 else None); m1,t,Dd=path(eos,m,ro,p,T_,ms); a,b=drive(eos,m1,t,Dd,m,ro,p,n=350,robust=True); p2,n,_=density_only(eos,m,ro,T_,ms,s.P['om']); m1,t2,Dd=path(eos,m,ro,p2,T_,ms); c,d=drive(eos,m1,t2,Dd,m,ro,p2,n=350,robust=True)
    tt,pp,mm=history(r,s.P,m[0],'sn8'); g=np.isfinite(pp); k=(tt[g]>1.12*t[0]*1e9)&(tt[g]<=T*1.001); O[i]=dict(run=(tt[g][k],pp[g][k]/1e12),two=(a*1e9,b/1e12),one=(c*1e9,d/1e12),t0=t[0]*1e9)
J=pickle.load(open('info.pkl','rb')); 
for n in J:
    Jm,Jr,Jp=J[n]; s_=.02; end=Jm[-1:]; tm=np.linspace(.02,1,50); JD=Jm+np.gradient(Jm,np.log(tm),axis=0)/((2+n)/2); O['info%g'%n]=dict(tk=np.linspace(0,1,32),path=post([JD,end],[s_,.01]),density=post([Jr,end],[s_,.01]),both=post([Jr,Jp,end],[s_,s_,.01]),dens_path=post([Jr,JD,end],[s_,s_,.01]))
pickle.dump(O,open('figsnap.pkl','wb'))
