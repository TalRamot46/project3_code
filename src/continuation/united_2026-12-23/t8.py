"""aluminum wedge with the ODE family (constant bath) + target hydro: no simulation"""
s=open('t7.py').read().split("if __name__=='__main__'")[0]; exec(s)
from expt import fam0
from alD import r2D,K,Li,Ei
def bathcurves(m,Tb):
    L,mf,m3,p,(a,b)=fam0(m); u=natural(L['M'],Tb)
    # below the grid: thin limit with constant flux -> local power laws
    def ex(f,x): return np.where(x<a,f(a)+f(a,1)*(x-a),np.where(x>b,f(b)+f(b,1)*(x-b),f(np.clip(x,a,b))))
    return L,lambda t:np.exp(ex(p,np.log(np.asarray(t,float)/u['t'])))*u['p'],lambda t:np.exp(ex(mf,np.log(np.asarray(t,float)/u['t'])))*u['m']
def shock(Tb,ts=np.array([.5,.8,1.,1.5,2.,2.4]),k=.257,PJ=.99,rho0=2.7,it=2,D=None,dl=.006):
    L,p,mf=bathcurves('Al',Tb); D=D or Li(Tb)
    for _ in range(it):
        r2=r2D(D); h=(1+1/r2)/(1+1/.3); t0=max(tsub(L,p,mf,rho0,r2),1e-7); tt=np.unique(np.r_[ts,ts*1.08,ts/1.08]); o=target(p,mf,rho0,0.,1+r2,k,1-PJ*h,tt,t0=t0,msmax=rho0*6e-3*(Tb/2)**1.6*2.6*1.5,dlm=dl); g=lambda q:np.interp(q,o[:,0],o[:,1]); v=np.array([np.log(g(q*1.08)/g(q/1.08))/(2*np.log(1.08))*g(q)/q/rho0*1e4 for q in ts]); D=v[2]
    return dict(ts=ts,D=v,mean=np.array([g(q)/q/rho0*1e4 for q in ts]),eps=mf(ts)/np.array([g(q) for q in ts]),r2=r2,t0=t0)
if __name__=='__main__':
    for Tb in(1.5,2.,2.5):
        r=shock(Tb); print('Tb',Tb,'r2 %.3f t0 %.2g'%(r['r2'],r['t0']),'D',np.round(r['D'],1),'eps',np.round(r['eps'],2),'| Li %.1f (1ns) Kauffman %.1f (2 ns)'%(Li(Tb),K(Tb)),flush=True)
