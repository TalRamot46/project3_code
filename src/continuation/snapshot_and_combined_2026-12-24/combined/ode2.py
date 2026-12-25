"""One ODE for the shock mass x(t) with the front mass f(t) and the pressure of the family.  Start: the shock leaves the front when the front has slowed to the speed of the shock that p drives, df/dt = sqrt(B p)."""
from lin import *; from scipy.integrate import solve_ivp; from scipy.optimize import brentq
def sol(m,tr,rho,ts,k=0.,PJ=1.,cr=1.):
    L,p,mf=curves0(m,tr); r=L['M']['r']; g=1+r; B=(1+g)/2*rho; n=L['cp']; l=np.linspace(np.log(1e-9),np.log(ts[-1]),20000); t=np.exp(l); f=mf(t); lf=np.log(f); d1=np.gradient(lf,l); fd=f*d1/t; P=p(t); w=fd-cr*np.sqrt(B*P); i=np.where(w>0)[0]; i=i[-1] if i.size else 0; t0=t[i+1]
    F=lambda z:np.exp(np.interp(z,l,lf)); G=lambda z:np.interp(z,l,fd)
    def rhs(z,y):
        q=np.exp(z); x,v=y; ff=F(z); h=max(x-ff,1e-12*x); V=(g-1)/2*G(z)**2*(min(ff/x,1))**(n/(1+n/2)/g)*(1-PJ)    # B mdot^2 V+
        a=(B*float(p(q))-V-v*v)/(h+k*ff); return [v*q,a*q]
    x0=F(np.log(t0)); q=solve_ivp(rhs,[np.log(t0),np.log(ts[-1])],[x0*(1+1e-6),np.sqrt(B*float(p(t0)))],t_eval=np.log(ts),rtol=1e-8,atol=[1e-14,1e-14],method='LSODA'); return q.y[0],t0
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        R={r:cur(m,r,'TR') for r in(1,100)}; T=R[1][1]; G_=np.array([1.5,2,2.5,3,4,5,7,10,14,20]); G_=G_[(G_<T[-1]*.95)&(G_>T[10])]; X=(G_/C[m][0])**(1/C[m][1]); f=lambda r:100*smooth(R[r][0],1-R[r][2][:,2]/R[r][3][:,2],X)
        rho=MAT[m]['rho0']; k,PJ=KP[m]; print(m,'depth',G_); print('   simulation: dense',np.round(f(100),2),' solid',np.round(f(1),2),'fraction removed',np.round(1-f(1)/f(100),3))
        for nm,a in(('kinematics',(0.,1.)),('+ body force',(k,1.)),('+ swallowed matter',(k,PJ))):
            h={}
            for rr in(1e4,1e2,1): x1,t1=sol(m,True,rho*rr,X,*a); x0,t0=sol(m,False,rho*rr,X,*a); h[rr]=100*(1-x1/x0)
            print('   %-20s start %.2g/%.2g ns | eps->0'%(nm,t1,t0),np.round(h[1e4],2),'dense',np.round(h[1e2],2),'solid',np.round(h[1],2),'fraction removed',np.round(1-h[1]/h[1e2],3),flush=True)
