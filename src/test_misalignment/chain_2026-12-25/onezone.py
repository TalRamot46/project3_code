"""One-zone closure: a uniform ratio T_m/T_r turns the 2T flow into the 1T solution with other constants f, kappa_0 (exact scaling)."""
import sys,os; sys.path.insert(0,'/home/claude/w/p3/src'); import numpy as np, pickle, paper_validity as pv
from scipy.optimize import brentq, fsolve
from scipy.integrate import quad
def exps(P):
    a,l,b,m=P['al'],P['la'],P['be'],P['mu'];D=2+l-2*m
    return dict(D=D,pf=l/D,pk=-(1-m)/D,vf=2/D,vk=1/D,mf=-(2-l)/(2*D),mk=-(2-m)/(2*D),sf=(2+3*l)/(2*D),sk=-(2-3*m)/(2*D))
def model(s,x,Gb,bath=True):
    """x=t/t_eq(y=.05). returns phi, theta=T_m/T_s, thr=T_r/T_s, m_f ratio"""
    P=s.P;E=exps(P);be,al,la,mu=P['be'],P['al'],P['la'],P['mu']
    t=s.time_of(x);od=s.depth(t);S0=pv.S0[s.i];
    # B=(Tb/Ts)^4-1 = 2 s(0)/(a c T_s^4), s0 from s.E1: E_ab=E1 t^-(2cu+cm)
    B=bathB(s,t) if bath else 0.
    def eq(z):
        lt,lr=z; f=be*lt; k=-(4*lr+al*lt)          # ln f', ln kappa'
        sig=np.exp(E['sf']*f+E['sk']*k); v=np.exp(E['vf']*f+E['vk']*k)
        return [np.exp(4*lr)+B*sig-1-B, np.exp(4*lr)-np.exp(4*lt)-Gb/x*np.exp((al+be)*lt)*v**(la+mu)]
    z=np.array([-.02,0.]); 
    for X in np.geomspace(300,1,1): pass
    z,info,ok,_=fsolve(eq,z,full_output=True); f=be*z[0];k=-(4*z[1]+al*z[0])
    return 1-np.exp(E['pf']*f+E['pk']*k),np.exp(z[0]),np.exp(z[1]),np.exp(E['mf']*f+E['mk']*k),B
def bathB(s,t):
    # flux through the surface = dE_ab/dt
    n=-(2*s.cu+s.cm); E=s.E1; T=t**s.P['tau']; dE=E*n*t**(n-1)/pv.NS
    return dE/(2*pv.SIG*T**4)
if __name__=='__main__':
    R=pickle.load(open('phi_runs.pkl','rb'))
    for i in (1,3,2,5,6):
        s=pv.Solution(i);P=s.P;E=exps(P);wp=(P['be']*P['la']+P['al']*(1-P['mu']))/E['D']
        yy=np.linspace(.02,.98,2000);xx=1/np.array(s.teq_over_t(1.,yy))/s.equil(1.);TT=s.fT(np.log(yy));hh=s.G(yy)/xx
        print("Test %d: w=%.3f  radiation exponent %.3f  B(2ns)=%.3f Tb/Ts=%.4f"%(i,wp,4*(1-P['mu'])/E['D'],bathB(s,2.),(1+bathB(s,2.))**.25))
        r=R[i]; print("  x      ",r['x']); print("  run    ",np.round(100*r['phi'],1))
        for Gb in (s.G(.05),float(np.interp(.3,yy,hh)),float(np.mean(hh*TT**4))):
            o=[model(s,x,Gb) for x in r['x']]; print("  G=%.2f  "%Gb,np.round([100*q[0] for q in o],1)); 
        print("   Tr/Ts ",np.round([q[2] for q in o],3)," Tm/Ts",np.round([q[1] for q in o],3))
        print("   mf    ",np.round([100*(q[3]-1) for q in o],1),"run",np.round(100*r['mf'],1))
