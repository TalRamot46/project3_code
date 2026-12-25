import sys; sys.path[:0]=['/home/claude/w/fd/scripts','/home/claude/w/mem','/home/claude/w/thy','/home/claude/w/uni','/home/claude/w/one']
import os; os.chdir('/home/claude/w/thy')
from paper2g_figs import run,at; import p2theory as th; import numpy as np; import eig2 as E
def exact(L,G,cl=True):
    """closed phi, exact linear response through a Mellin-Barnes integral"""
    c=L['cp'];g=1+L['M']['r'];eta=L['eta'];a=2*eta; s0=.5*min(a,1+c); w=np.linspace(-14,14,281); s=s0+1j*w; Rs=np.array([E.R(-x,c,g) for x in s]); H=(np.pi/a)/np.sin(np.pi*s/a)
    X=np.atleast_1d(G)/L['Th']; tt=X**(1/eta); return np.array([L['phim']*np.trapezoid(Rs*H*t**(-s),w).real/2/np.pi for t in tt])
def asym(L,G,slab):
    c=L['cp'];g=1+L['M']['r'];eta=L['eta'];th_=np.pi*(1+c)/2/eta; X=L['Th']/np.atleast_1d(G); q=2*eta
    k=(2+c)/2 if slab else E.K(c,g); r=.5*(1+c)*(2+c)/((1+c-q)*(2+c-q)) if slab else E.R(-q,c,g); return L['phim']*(k*th_/np.sin(th_)*X**((1+c)/eta)+r*X**2)
if __name__=='__main__':
    G=np.array([1.5,2,3,5,7,10,15,20])
    for m in('Au','Cu','Al','Be','Pb'):
        z=run(m); L=z['L']; g=1+L['M']['r']; hi=z['T'][-1]*.93; print(m,'cp %.4f g %.3f 2eta %.3f 1+cp %.3f'%(L['cp'],g,2*L['eta'],1+L['cp']),'K %.3f'%E.K(L['cp'],g)); s=at(z,'lag',G)*100; s[G>hi]=np.nan
        e=exact(L,G)*100; h=th.pist(L,L['fam'],G)*100; print('   T        ',G); 
        for n,v in(('simulation',s),('exact lin.',e),('hydro',h),('hydro clos',th.pist(L,L['cl'],G)*100),('slab',th.mom(L,L['cl'],G)*100),('asym exact',asym(L,G,0)*100),('asym slab',asym(L,G,1)*100)): print('   %-10s'%n,np.round(v,2))
