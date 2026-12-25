from p2lib import *
from scipy.optimize import minimize
def lagfit(par,cp,eta,G):
    a,b,n=par; x=np.geomspace(1e-9,1,4000); phi=lambda L:a/(1+(L/b)**n); out=[]
    for g in G:
        y=x**cp*phi(g*x**eta)*(1-x); y0=x**cp*(1-x); I=np.trapezoid(y*x,np.log(x)); I0=np.trapezoid(y0*x,np.log(x)); out.append(1-np.sqrt(1-I/I0))
    return np.array(out)
G=np.array([2,3,4,5,7,10,13,20]); D={}
for b in('','_milne'):
    for m in('Au','Cu','Al'):
        c=curves(m,b); g=G[G<c['L'][-1]*.98]; X=np.exp(np.interp(np.log(g),np.log(c['L']),np.log(c['t']))); e=expo(MAT[m]); D[m,b]=(e['cp'],e['eL'],g,smooth(c['t'],c['lag'],X))
for b in('','_milne'):
    f=lambda q:sum((np.log(lagfit(np.exp(q),*D[m,b][:3])/D[m,b][3])**2).mean() for m in('Au','Cu','Al')); r=minimize(f,np.log([.25,1.6,2.2]),method='Nelder-Mead',options=dict(xatol=1e-3,fatol=1e-6)); p=np.exp(r.x); print(b or 'marshak','phi = %.3f/(1+(T/%.2f)^%.2f)'%tuple(p),'rms %.3f'%np.sqrt(r.fun/3))
    for m in('Au','Cu','Al'): print('  ',m,D[m,b][2],'measured',np.round(D[m,b][3],4),'fit',np.round(lagfit(p,*D[m,b][:3]),4),'simple fit .25/1.6/2.2',np.round(lagfit((.25,1.6,2.2),*D[m,b][:3]),4))
