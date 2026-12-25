"""The generalized Shussman solution applied to an experiment, in levels.
 0  surface at the measured hohlraum temperature (power law), patched
 1  surface temperature from the bath condition, patched
 2  + pressure of a plasma of finite optical depth (ODE family)   3  + finite ablated mass (both corrections = united theory)"""
import sys,os; sys.path[:0]=['/home/claude/w/exp','/home/claude/w/one','/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/fd/scripts']; os.chdir('/home/claude/w/thy')
from p2theory import *; from tgt import target; from scipy.optimize import least_squares; import data as X
def r2D(D): return 2*(D*1.167/(D-6.511)-1)
def tsub(p,mf,rho0,r,a):
    t=np.geomspace(1e-9,1e-1,4000); ms=np.sqrt((2+r)*rho0*p(t)/((1+a)*(2+a)))*t; i=np.where(mf(t)>ms)[0]; return t[i[-1]] if i.size else 1e-8
class Sh:
    """generalized solution for T0=T1 t^tau (heV, ns), material m"""
    def __init__(s,m,T1,tau,Lt=None): s.m,s.T1,s.tau=m,T1,tau; s.L=Lt or lims(m,tau); s.L0=lims(m); s.M=s.L['M']
    def un(s,t): return natural(s.M,s.T1*np.asarray(t,float)**s.tau)
    def q(s,t): return np.asarray(t,float)/s.un(t)['t']
    def peq(s,t): return s.L['Pf']*s.un(t)['p']*s.q(t)**s.L0['cp']
    def mfeq(s,t): return s.L['xf']*s.L.get('_eq',1.)*s.un(t)['m']*s.q(t)**s.L0['cm']
    def Th(s,t): return s.q(t)**s.L0['eta']
    def Tb(s,t): return s.T1*np.asarray(t,float)**s.tau*(1+2*s.L['S0']/s.Th(t))**.25
def shockvel(p,mf,step,rho0,r2,k,PJ,rab,cp,moving=True,dl=.008,tend=2.2):
    ts=np.linspace(.15,tend,60)
    if moving:
        h=(1+1/r2)/(1+1/rab); t0=max(tsub(p,mf,rho0,r2,cp),1e-6); o=target(p,mf,rho0,0.,1+r2,k,1-PJ*h,ts,t0=t0,msmax=rho0*150e-4,dlm=dl)
    else: ms=shock(p,1+r2,-.7 if tend<2 else cp,ts,t0=1e-3 if tend<2 else 1e-4)*np.sqrt(rho0); o=np.c_[ts,ms,ts,ts,ts,ts,mf(ts)]
    x=o[:,1]/rho0*1e4; tt=[float(np.interp(z,x,ts)) for z in step]; return (step[1]-step[0])/(tt[1]-tt[0]),tt,o
def fit(m,t,T,w=(.08,1.02)):
    k=(t>=w[0])&(t<=w[1]); tt=np.linspace(*w,60); TT=np.interp(tt,t,T); b=1/len(tt)
    a0=np.polyfit(np.log(tt),np.log(TT),1); 
    def F(v): return np.log(Sh(m,np.exp(v[0]),round(float(v[1]),6),Lt=LT(m,v[1])).Tb(tt)/TT)
    r=least_squares(F,[a0[1]-.08,a0[0]+.05],diff_step=1e-3); return np.exp(r.x[0]),r.x[1],np.sqrt(np.mean(r.fun**2)),np.exp(a0[1]),a0[0]
_g={}
def LT(m,tau):
    """constants of the solution interpolated in tau (exact at the nodes)"""
    nodes=(0.,.1,.2,.3)
    if m not in _g: _g[m]=[lims(m,x) for x in nodes]
    A=_g[m]; o=dict(A[0]); 
    for k in('Pf','S0','xf','depth'): o[k]=float(np.polyval(np.polyfit(nodes,[a[k] for a in A],3),tau))
    e=[eqmf(a) for a in A]; o['_eq']=float(np.polyval(np.polyfit(nodes,e,3),tau)); return o
def levels(m,Tb1,taub,T1,tau,step,rho0,Dm,k=.257,PJ=.99,famtau=.2,r2=None,only=None):
    r=MAT[m]['r']; r2=r2D(Dm) if r2 is None else r2; out={}; L0=lims(m); cp=lambda ta:L0['cp']+ta*0+(MAT[m]['b']*ta if 0 else 0)
    A=Sh(m,Tb1,taub,LT(m,taub)); B=Sh(m,T1,tau,LT(m,tau)); G=get(m,famtau); dep=B.L['depth']/G['depth']
    phi=lambda t:G['fam'](B.Th(t)*dep); cl=lambda t:G['cl'](B.Th(t)*dep)
    Td=G['T']/G['depth']; dmx=1-G['D']['H'][-1][:,2]; cs=CubicSpline(np.log(Td),dmx)
    def dm(t): H=B.Th(t)*dep; return np.where(H<Td[0],1-(1-dmx[0])*(H/Td[0])**((G['hcm']-G['cm'])/G['eta']),np.where(H>Td[-1],dmx[-1]*Td[-1]/np.maximum(H,1e-9),cs(np.log(np.clip(H,Td[0],Td[-1])))))
    a=float(np.log(B.peq(1.)/B.peq(.5))/np.log(2)); W=dict(p0=(A.peq,A.mfeq,False),p1=(B.peq,B.mfeq,False),tr=(lambda t:B.peq(t)*(1-phi(t)),B.mfeq,False),eps=(B.peq,B.mfeq,True),both=(lambda t:B.peq(t)*(1-phi(t)),lambda t:B.mfeq(t)*(1-dm(t)),True),closed=(lambda t:B.peq(t)*(1-cl(t)),lambda t:B.mfeq(t)*(1-dm(t)),True))
    for n,(p,mf,mv) in W.items():
        if only and n not in only: continue
        v,tt,o=shockvel(p,mf,step,rho0,r2,k,PJ,r,a,mv); out[n]=(v,tt,float(np.interp(tt[0],o[:,0],o[:,6]/o[:,1])))
    return out,B,phi
if __name__=='__main__':
    for nm,P,SH,ST,ft in(('Huo',X.HUO,X.HUO_SHOTS,X.HUO_STEP,.2),('Li',X.LI,X.LI_SHOTS,X.LI_STEP,.38)):
        Tm=np.mean([s[0] for s in SH]); Dm=np.mean([s[1] for s in SH]); 
        for fT in(1.,.97,1.03):
            T=P[:,1]/P[:,1].max()*Tm*fT; T1,tau,rms,Tb1,taub=fit('Al',P[:,0],T); o,B,phi=levels('Al',Tb1,taub,T1,tau,ST,2.7,Dm,famtau=ft); print(nm,'T x%.2f  T1 %.3f tau %.3f rms %.3f | measured %.2f |'%(fT,T1,tau,rms,Dm),{a:round(b[0],2) for a,b in o.items()},'breakouts',{a:np.round(b[1],2).tolist() for a,b in o.items() if a in('p1','both')},'eps %.2f depth(1ns) %.2f phi(1ns) %.3f'%(o['both'][2],B.Th(1.)*B.L['depth'],phi(1.)),flush=True)
