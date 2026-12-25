from p2lib import *
from scipy.optimize import least_squares
def lagf(cp,eta,G,a,b,n):
    x=np.geomspace(1e-10,1,2500); lx=np.log(x); y0=x**(1+cp)*(1-x); D=np.trapezoid(y0,lx); return np.array([1-np.sqrt(1-np.trapezoid(y0*a/(1+(g*x**eta/b)**n),lx)/D) for g in G])
Gs=dict(Au=[2,3,4,5,7,10,13,20,27],Cu=[2,3,4,5,7,10,13],Al=[2,3,4,5,7,10])
for b in('','_milne'):
    D={}
    for m in Gs:
        c=curves(m,b); G=np.array(Gs[m],float); X=np.exp(np.interp(np.log(G),np.log(c['L']),np.log(c['t']))); D[m]=(G,smooth(c['t'],c['lag'],X),smooth(c['t'],c['phi'],X,.25),expo(MAT[m]))
        print(b or 'marshak',m,'phi*T^2',np.round(D[m][2]*G**2,2),'phi',np.round(D[m][2],4))
    for n in(2,2.5,3,4):
        R=lambda p:np.concatenate([lagf(e['cp'],e['eL'],G,p[0],p[1],n)/l-1 for G,l,f,e in D.values()])
        s=least_squares(R,[.25,1.5]); print('  n',n,'a,Tc',np.round(s.x,3),'rms %.3f'%np.sqrt(np.mean(s.fun**2)),'max %.3f'%abs(s.fun).max()); s1=least_squares(lambda q:R([.25,q[0]]),[1.5]); print('      a=.25 Tc %.3f rms %.3f'%(s1.x[0],np.sqrt(np.mean(s1.fun**2))))
