from base import *
import types
from scipy.integrate import solve_ivp
P=dict(g=1.5529,f=8.8053e13,be=1.0902,mu=.0701,k0=402.8102,al=4.893,la=.6726,tau=0.,rho0=1.85,om=0.)
al,la,be,mu=P['al'],P['la'],P['be'],P['mu'];D=4+2*la-4*mu;D2=2+la-2*mu;r=P['g']-1
cm=(3*mu-2*la-2)/D;cp=(1-mu)/D2;cv=-1/D2;eta=(3*mu-2)/D;ts=-cp
print('m_f~t^%.4f p~t^%.4f v~t^%.4f excess~t^%.4f; optical depth ~t^%.4f; t/teq~t^%.3f; m_f/m_s~t^%.4f'%(-cm,ts,-cv,eta,-eta,-2*eta,-cm-(ts+2)/2))
pre=P['be']*P['f']/(16*pv.SIG*P['k0'])*1e12
print('t_eq = %.0f ps T^%.2f rho^-%.3f'%(pre,al+be-4,la+mu),' | gold 4.6, Cu 21, Al 44')
# piston profile
a=(ts+2)/2;b=(1+r)*a;c2=ts/2;c3=ts
def rhs(x,q):
    v,u,p=q;d=a**3*x**2*v-b*p;c1=0
    return [v*(-c2*a*u-c3*p/x)/d,v*(c3*a*p+c2*a**2*x*u)/d,p*(c2*b*u+c3*a**2*x*v)/d]
from scipy.optimize import brentq
def shot(xs,full=False):
    v=r/(r+2);u=2/r*a*xs*v;q=solve_ivp(rhs,[xs,xs*1e-9],[v,u,r*u*u/(2*v)],rtol=1e-11,atol=1e-14,method='LSODA',dense_output=full);return q.sol if full else q.y[2,-1]-1
xs=brentq(shot,.5,4);sol=shot(xs,True);print('xi_s %.4f P_s %.4f'%(xs,sol(xs)[2]))
for t,y in((2,.21),(10,.15),(50,.11),(100,.097),(200,.085),(500,.071),(1000,.062)):
    print('t %g y^ %.3f Pi-1 %.4f'%(t,y,sol(y*xs)[2]-1),end=' | ')
print()
A=4*pv.SIG/pv.C   # a T^4 erg/cc/HeV^4
for ph in('chi1000','2T'):
    d=np.load(R+'misalignment/be_long/runs/cold_%s.npz'%ph);t=d['t']*1e9;m=d['m'].astype(float);m=m if m.ndim==1 else m[0];dm=np.diff(m,prepend=0.)
    for T0 in(2,10,100,1000):
        k=int(np.argmin(abs(np.log(np.maximum(t,1e-30)/T0))));rho,p,u,T,Tr,x=(d[q][k].astype(float) for q in('rho','p','u','T_material','T_rad','x'));T=T/HEV;Tr=Tr/HEV
        j=np.where(T>.4)[0][-1];w=slice(0,j+1);Er=A*Tr**4;e=p/r/rho;kap=P['k0']*T**-al*rho**la;OD=np.sum((kap*dm)[w]);mf=m[j]
        E=np.sum(((e+u**2/2)*dm)[w]);Erad=np.sum((Er/rho*dm)[w]);n5=np.searchsorted(m,.05*mf);teq=pre*1e-3*T[n5]**(al+be-4)*rho[n5]**-(la+mu)
        print('%-8s t %.4g: m_f %.1f mg; OD %.2f; t/teq(y=.05) %.1f; Tm/Tr at y=.05 %.3f; rad energy/ablated matter energy %.3f; E_rad density / matter at y=.05 %.2f; blow-off length %.2f cm; rho(.05) %.2e'%(ph,t[k],mf*1e3,OD,t[k]/teq,T[n5]/Tr[n5],Erad/E,Er[n5]/rho[n5]/e[n5],abs(x[0]-x[j]),rho[n5]))
    print('  lag at 1us from series: heat',d['m_heat'][-1],'shock',d['m_shock'][-1])
