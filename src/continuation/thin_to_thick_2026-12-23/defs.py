from p2theory import *
from scipy.optimize import brentq
G=np.array([1,1.5,2,3,4,5,7,10.])
def half(L,q):
    f=lambda lt:float(L['fam'](np.exp(lt)/L['depth']))-q*L['phim']; return np.exp(brentq(f,np.log(L['Tm']*1.2),np.log(6)))
rows=[]
for m,tau,b in(('Au',0.,1.),('Cu',0.,1.),('Al',0.,1.),('Be',0.,1.),('Pb',0.,1.),('Au',.122957,1.),('Cu',.1,1.),('Cu',-.1,1.),('Au',0.,1.0656),('Cu',0.,1.0656),('Al',0.,1.0656)):
    L=get(m,tau,b); D=L['depth']; pm=L['phim']; fam=pist(L,L['fam'],G); th=half(L,.5); tr=half(L,2**-.5)
    x=np.geomspace(1e-8,1,20000); 
    def N(f,Tm=10.): X=Tm*x; return np.trapezoid(f(X/D)*X**((1+L['cp'])/L['eta']),np.log(X))
    N0=N(L['fam']); c4=lambda Tc:(lambda t:pm/np.sqrt(1+(t*D/Tc)**4)); c2=lambda Tc:(lambda t:pm/(1+(t*D/Tc)**2)); ti4=brentq(lambda q:N(c4(q))-N0,.3,4); ti2=brentq(lambda q:N(c2(q))-N0,.3,4)
    print(m,tau,b,'phim %.4f Tm %.3f | half %.3f r2 %.3f impulse4 %.3f impulse2 %.3f'%(pm,L['Tm'],th,tr,ti4,ti2)); print('   fam     ',np.round(fam*100,2))
    for n,f in(('half,2',c2(th)),('imp,4',c4(ti4)),('imp,2',c2(ti2))): y=mom(L,f,G); print('   %-8s'%n,np.round(y*100,2),' err%',np.round((y/fam-1)*100,0))
    rows.append((m,tau,b,pm,L['Tm'],th,ti4,ti2))
