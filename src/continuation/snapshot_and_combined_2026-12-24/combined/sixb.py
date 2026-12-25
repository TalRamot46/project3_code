"""Six benchmarks with ONE ordinary differential equation instead of the product of two corrections.
(x-f)(x'' + nu x'^2/x) + x'^2 = B(x) p ,  f = m_f(t) of the family, p = p_f(1-phi) - k m_f du/dt - (1-P_J) mdot_f^2 V+ ; start at f' = sqrt(B(f) p).
m_s = m_s(patched, exact) * x(f,phi)/x(0,0)."""
import sys; sys.path[:0]=['/home/claude/w/one','/home/claude/w/cross']; import os; s=open('/home/claude/w/one/t7.py').read().split("if __name__=='__main__'")[0]; os.chdir('/home/claude/w/one'); exec(s)
from scipy.integrate import solve_ivp; sys.path.insert(0,'/home/claude/w/p3/src/test_misalignment/causes_2026-12-24')
KPT={1:(.573,.79),2:(.363,1.),3:(.473,1.5),4:(.70,.22),5:(.427,.77),6:(.278,.99)}; ML={1:('Au',0.),2:('Au',.122957),3:('Au',0.),4:('Au',0.),5:('Cu',0.),6:('Al',0.)}; OM={1:0.,2:0.,3:.5,4:-.5,5:0.,6:0.}
import functools
@functools.lru_cache(None)
def fields(m,tau,tr):
    """p(t), m_f(t) in Mbar-type units and g/cm2 (t in ns)"""
    L=get(m,tau); M=L['M']; u=natural(M); D=L['depth']; Td=L['T']/D; dmx=1-L['D']['H'][-1][:,2]; cs=CubicSpline(np.log(Td),dmx)
    if tau!=0: u=natural(M,1.)          # drive T0(1 ns)=1 heV; scale handled below
    return L,u,Td,dmx,cs
def pm(m,tau,tr):
    L,u,Td,dmx,cs=fields(m,tau,tr)
    if tau==0: H=lambda t:(t/u['t'])**L['eta']; P0=lambda t:L['Pf']*u['p']*(t/u['t'])**L['cp']; M0=lambda t:L['xf']*u['m']*(t/u['t'])**L['cm']
    else:                                # natural units at the instantaneous drive temperature
        N=lambda t:natural(L['M'],t**tau); H=lambda t:np.array([(x/N(x)['t'])**expo(L['M'],0.)['eL'] for x in np.atleast_1d(t)]); P0=lambda t:np.array([L['Pf']*N(x)['p']*(x/N(x)['t'])**expo(L['M'],0.)['cp'] for x in np.atleast_1d(t)]); M0=lambda t:np.array([L['xf']*N(x)['m']*(x/N(x)['t'])**expo(L['M'],0.)['cm'] for x in np.atleast_1d(t)])
    def p(t): t=np.asarray(t,float); return P0(t)*(1-(L['fam'](H(t)) if tr else 0))
    def mf(t):
        t=np.asarray(t,float); h=H(t); d=np.where(h<Td[0],1-(1-dmx[0])*(h/Td[0])**((L['hcm']-L['cm'])/L['eta']),np.where(h>Td[-1],dmx[-1]*Td[-1]/np.maximum(h,1e-9),cs(np.log(np.clip(h,Td[0],Td[-1]))))); return M0(t)*(1-(d if tr else 0))
    return L,p,mf
def solve(i,tr,ts,kin=True,k=None,PJ=None,out=False):
    m,tau=ML[i]; om=OM[i]; L,p,mf=pm(m,tau,tr); r=L['M']['r']; g=1+r; nu=om/(1-om); rho0=19.32 if m=='Au' else L['M']['rho0']; C=rho0*((1-om)/rho0)**(-nu); B=lambda x:(1+g)/2*C*x**-nu
    k=KPT[i][0] if k is None else k; PJ=KPT[i][1] if PJ is None else PJ
    l=np.linspace(np.log(1e-9),np.log(ts[-1]*1.0001),12000); t=np.exp(l); P=p(t); lp=np.log(P)
    if kin: f=mf(t); lf=np.log(f); d1=np.gradient(lf,l); fd=f*d1/t; w=np.where(fd-np.sqrt(B(f)*P)>0)[0]; j=(w[-1] if w.size else 0)+1; t0=t[j]; x0=f[j]*(1+1e-6); v0=np.sqrt(B(f[j])*P[j])
    else: t0=t[0]; n=np.gradient(lp,l)[0]; a=(2+n)*(1-om)/(2-om); lf=l*0-500; fd=l*0; x0=(P[0]*(1+g)/2*C*t0**2/(a*(a-1)+(1+nu)*a*a))**(1/(2+nu)); v0=a*x0/t0; k=0; PJ=1
    npp=L['cp']
    def rhs(z,y):
        q=np.exp(z); x,v=y; ff=np.exp(np.interp(z,l,lf)); h=max(x-ff,1e-12*x); a_n=(2+npp)*(1-om)/(2-om); s_=(npp+0)/a_n
        V=0. if PJ==1 else (1-PJ)*(g-1)/2*np.interp(z,l,fd)**2*(ff/x)**(-nu+0*s_)*min(ff/x,1)**((npp+nu*a_n*0)/a_n/g)      # B(x) mdot^2 V+, V+ = V1 at m_f (p1/p)^(1/g)
        a=(B(x)*np.exp(np.interp(z,l,lp))-V-v*v-(h+k*ff)*nu*v*v/x)/(h+k*ff); return [v*q,a*q]
    q=solve_ivp(rhs,[np.log(t0),np.log(ts[-1])],[x0,v0],t_eval=np.log(ts),rtol=1e-8,atol=1e-14,method='LSODA'); return q.y[0],t0
if __name__=='__main__':
    from bench6 import rows
    for i in range(1,7):
        r=rows(i); ts=r[:,0]; x,t0=solve(i,True,ts); xp,_=solve(i,False,ts,kin=False); x1,t1=solve(i,False,ts); xk,_=solve(i,True,ts,k=0.,PJ=1.); th=r[:,3]*x/xp
        print('Test %d start %.2g ns'%(i,t0)); print('   t       ',np.round(ts,2)); print('   patched ',np.round(r[:,3],3)); print('   old: closed',np.round(r[:,5],3),' family',np.round(r[:,6],3)); print('   one ODE ',np.round(th,3),'| kinematics only',np.round(r[:,3]*xk/xp,3)); print('   1T part: ODE x/xp',np.round(x1/xp,3),'first order',np.round(r[:,4]/r[:,3],3),flush=True)
