"""Erase the memory: slow start (missing impulse) followed by a spike whose impulse is chosen so that I0=0."""
from sim1 import *
from eig2 import eigs
g=float(sys.argv[1]); c=float(sys.argv[2])
base=lambda t:t**c; slow=lambda t:t**c*(1-.95*np.exp(-t**2))
I0=quad(lambda t:float(base(t)*.95*np.exp(-t**2)),t0*.9,20,limit=300)[0]
A=I0/(.2*np.sqrt(np.pi)); spike=lambda t:slow(t)+A*np.exp(-((t-1.5)/.2)**2)
a,b,d=[shock(f,g,c,ts,t0=t0,dlm=.004,res=1.6e-3) for f in(base,slow,spike)]
tt=[5,10,20,50,100,200]; q=lambda x:np.interp(np.log(tt),np.log(ts),x)
print('g',g,'c',c,'eigs',np.round(eigs(c,g),3),'spike amplitude %.2f'%A); print(' t      ',tt); print(' slow   ',np.round(100*q(b/a-1),3)); print(' +spike ',np.round(100*q(d/a-1),3)); print(' pred slow',np.round(-100*K(c,g)*I0*(1+c)/np.array(tt)**(1+c),3),flush=True)
