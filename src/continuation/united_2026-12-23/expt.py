"""Constant hohlraum temperature Tb: ablated mass, ablation rate and pressure from the ODE family with a constant bath (bath=0 family, unit of temperature = Tb), against published fits."""
from two import *; from cmpf import eqmf; from scipy.interpolate import CubicSpline
def fam0(m):
    D=pickle.load(open(f'fam2_{m}_0.pkl','rb')); L=lims(m); h=.5*(D['H'][-1]+D['H'][-2]); Th=h[:,0]; lt=np.log(Th)/L['eta']; mf=CubicSpline(lt,np.log(h[:,2]*L['xf']*Th**(L['cm']/L['eta']))); m3=CubicSpline(lt,np.log(h[:,3]*L['xf']*Th**(L['cm']/L['eta']))); p=CubicSpline(lt,np.log(h[:,4]*L['Pf']*Th**(L['cp']/L['eta']))); return L,mf,m3,p,(lt[0],lt[-1])
if __name__=='__main__':
    for m,a in(('Al',.59),('Be',.75)):
        L,mf,m3,p,rg=fam0(m); print(m)
        for T in(1.2,1.6,1.8,2.,2.3,2.6):
            u=natural(L['M'],T); s=[]
            for t in(.4,.7,1.,1.5):
                x=np.log(t/u['t']); r=np.exp(mf(x))*u['m']/t*mf(x,1)*1e3; r3=np.exp(m3(x))*u['m']/t*m3(x,1)*1e3; md=L['xf']*u['m']*(t/u['t'])**L['cm']; s.append('t=%.1f depth %.2f: rate %.2f (T=.3: %.2f) diff(T0=Tb) %.2f p %.1f diff %.1f Mbar'%(t,np.exp(x*L['eta'])*L['depth'],r,r3,md/t*L['cm']*1e3,np.exp(p(x))*u['p']*1e6,L['Pf']*u['p']*(t/u['t'])**L['cp']*1e6))
            print(' T=%.1f heV  exp rate a T^3 = %.2f ; exp p 5-5.5 T^3.5 = %.0f-%.0f'%(T,a*T**3,5*T**3.5,5.5*T**3.5)); print('    '+'\n    '.join(s))
