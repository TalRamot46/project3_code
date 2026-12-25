from two import *; from cmpf import eqmf
from N1 import R1
from scipy.optimize import brentq, least_squares
import glob
def xs(L): M=L['M']; r=M['al']/M['b']; x=.5/(1+r*(1-1.5*M['mu'])+1.5*M['lam']); return x,1-x*(1+M['lam']-r*M['mu'])
DD={}
for m in('Au','Cu','Al'):
    for b in(1.,1.0656):
        f=f'fam2_{m}_{b:g}.pkl'
        if not os.path.exists(f): continue
        D=pickle.load(open(f,'rb'))
        if len(D['H'])<3: continue
        L=lims(m); h=.5*(D['H'][-1]+D['H'][-2]); Th=h[:,0]; p=h[:,4]; r=R1(L,Th,b); DD[m,b]=(L,Th,h[:,1],p,r); print(m,b,'x,s',np.round(xs(L),4),'S0 %.4f C %.4f depth %.4f'%(L['S0'],L['hPf']*L['hs'][2]/L['Pf'],L['depth']))
        n=[]
        for a,c in zip(p,r):
            g=lambda n:(1+c**-n)**(-1/n)-a
            try: n.append(brentq(g,.5,200))
            except Exception: n.append(np.nan)
        print('   T ',np.round(h[:,1],2)); print('   R1',np.round(r,3)); print('   p ',np.round(p,3)); print('   n ',np.round(n,1)); print('   phi T^2',np.round((1-p)*h[:,1]**2,2),' phi That^2',np.round((1-p)*Th**2,2))
