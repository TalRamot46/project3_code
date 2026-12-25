"""One interface to the theory of Paper 2: closed thin-limit pressure, family of ODE solutions, crossover depth, lag (momentum law or piston hydrodynamics)."""
from two import *; from cmpf import eqmf; from pist2 import shock
from scipy.interpolate import CubicSpline
import functools; from scipy.optimize import brentq
def tg(tau): return '' if tau==0 else f'_t{tau:g}'
@functools.lru_cache(None)
def get(m,tau=0.,bath=1.,mode=''):
    L=dict(lims(m,tau)); M=L['M']; r=M['al']/M['b']; x=(L['cp']-L['hcp'])/L['eta']; s=L['sp']; a=1/(2*L['S0']); C=L['hPf']*L['hs'][2]/L['Pf']; L.update(x=x,s=s,a=a,C=C,bath=bath); tm=x/(s-x)*bath/a; L['Tm']=tm*L['depth']; L['phim']=1-C*tm**-x*(bath+a*tm)**s
    R=lambda t:C*t**-x*(bath+a*t)**s; L['R']=R; tt=np.geomspace(tm,300,200000); L['Tx']=tt[np.argmax(R(tt)>1)]*L['depth']; L['Tha']=tt[np.argmax(R(tt)>1-.5*L['phim'])]*L['depth']; L['cla']=lambda t:L['phim']/(1+(t*L['depth']/L['Tha'])**2)
    fn=f'fam2_{m}_{bath:g}{tg(tau)}{mode}.pkl'
    if os.path.exists(fn):
        D=pickle.load(open(fn,'rb')); h=.5*(D['H'][-1]+D['H'][-2]); L['D']=D; L['T']=h[:,1]; L['phi']=1-h[:,4]; L['dm']=1-h[:,3]/eqmf(L); g=L['phi']*L['T']**2
        T,f=L['T']/L['depth'],L['phi']; k=T<7.5; T,f=T[k],f[k]; cs=CubicSpline(np.log(T),f); L['fam']=lambda t:np.where(t<T[0],1-R(np.maximum(t,1e-9)),np.where(t>T[-1],f[-1]*(T[-1]/np.maximum(t,1e-9))**2,cs(np.log(np.clip(t,T[0],T[-1])))))
        L['Th']=np.exp(brentq(lambda lt:float(L['fam'](np.exp(lt)/L['depth']))-.5*L['phim'],np.log(L['Tm']*1.2),np.log(6))); L['cl']=lambda t:L['phim']/(1+(t*L['depth']/L['Th'])**2)
    return L
def mom(L,f,G):
    x=np.geomspace(1e-9,1,6000); lx=np.log(x); y0=x**(1+L['cp'])*(1-x); return np.array([1-np.sqrt(1-np.trapezoid(y0*f(g/L['depth']*x**L['eta']),lx)/np.trapezoid(y0,lx)) for g in np.atleast_1d(G)])
def pist(L,f,G,t0=1e-4):
    t=(np.asarray(G,float)/L['depth'])**(1/L['eta']); c=L['cp']; g=1+L['M']['r']; return 1-shock(lambda q:q**c*(1-f(q**L['eta'])),g,c,t,t0=t0)/shock(lambda q:q**c,g,c,t,t0=t0)
