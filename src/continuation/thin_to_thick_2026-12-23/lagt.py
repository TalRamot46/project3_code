"""Shock lag from the theoretical drive deficit: momentum law and full piston hydrodynamics (Lagrangian, gamma=1+r)."""
from two import *; from cmpf import eqmf; from N1 import R1; from p2lib import curves,smooth
from pist2 import shock
def phi_theory(L,D,bath):
    """returns function phi(That): closed form below the grid, family inside, phi~That^-2 above 8"""
    h=.5*(D['H'][-1]+D['H'][-2]); T=h[:,0]; f=1-h[:,4]; k=T<7.5; T,f=T[k],f[k]; from scipy.interpolate import CubicSpline; cs=CubicSpline(np.log(T),f)
    return lambda t:np.where(t<T[0],1-R1(L,np.maximum(t,1e-9),bath),np.where(t>T[-1],f[-1]*(T[-1]/np.maximum(t,1e-9))**2,cs(np.log(np.clip(t,T[0],T[-1])))))
def lag_mom(L,phi,That):
    x=np.geomspace(1e-9,1,6000); lx=np.log(x); y0=x**(1+L['cp'])*(1-x); return np.array([1-np.sqrt(1-np.trapezoid(y0*phi(g*x**L['eta']),lx)/np.trapezoid(y0,lx)) for g in That])
def lag_pist(L,phi,That,t0=1e-4):
    t=np.asarray(That)**(1/L['eta']); c=L['cp']; g=1+L['M']['r']; return 1-shock(lambda q:q**c*(1-phi(q**L['eta'])),g,c,t,t0=t0)/shock(lambda q:q**c,g,c,t,t0=t0)
if __name__=='__main__':
    for m in('Au','Cu','Al'):
        for b,bn in((1.,''),(1.0656,'_milne')):
            f=f'fam2_{m}_{b:g}.pkl'
            if not os.path.exists(f): continue
            D=pickle.load(open(f,'rb'))
            if len(D['H'])<3: continue
            L=lims(m); ph=phi_theory(L,D,b); c=curves(m,bn); G=np.array([1,1.5,2,3,4,5,7,10,13,20.]); G=G[G<c['L'][-1]*.97]; Th=G/L['depth']; X=np.exp(np.interp(np.log(G),np.log(c['L']),np.log(c['t']))); sim=smooth(c['t'],c['lag'],X)
            print(m,bn or 'marshak'); print('  T       ',G); print('  sim     ',np.round(sim*100,2)); print('  thy mom ',np.round(lag_mom(L,ph,Th)*100,2)); print('  thy pist',np.round(lag_pist(L,ph,Th)*100,2)); print('  sim phi+pist',np.round(lag_pist(L,lambda q:np.interp(q*L['depth'],c['L'],smooth(c['t'],c['phi'],c['t'],.05),left=np.nan if 0 else c['phi'][:5].mean()),Th)*100,2)); print('  old fit ',np.round(lag_mom(L,lambda q:.25/(1+(q*L['depth']/(1.64 if b==1 else 1.26))**2),Th)*100,2),flush=True)
