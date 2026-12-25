"""Nonlinear test: early push / delay, nothing small. Prediction dm/m = K(c,g) I0/I(t), I0 = exact extra impulse."""
import sys; sys.path[:0]=['/home/claude/w/thy','/home/claude/w/mem']
import numpy as np, os
from scipy.special import gamma as Gm
from scipy.integrate import quad
os.chdir('/home/claude/w/thy'); from pist2 import shock; os.chdir('/home/claude/w/mem')
from eig2 import K
ts=np.geomspace(3,300,17); t0=2e-2
def pulses(c):
    return {'push x3 for t<1':lambda t:t**c*(1+2*np.exp(-t**4)),'push x10 for t<1':lambda t:t**c*(1+9*np.exp(-t**4)),
            'slow rise':lambda t:t**c*(1-.95*np.exp(-t**2)),'second bump at t=1':lambda t:t**c+3*np.exp(-((t-1)/.15)**2)}
if __name__=='__main__':
    g=float(sys.argv[1]); cs=[float(x) for x in sys.argv[2:]]
    for c in cs:
        k=K(c,g); a=shock(lambda t:t**c,g,c,ts,t0=t0,dlm=.006,res=2.5e-3)
        for n,p in pulses(c).items():
            b=shock(p,g,c,ts,t0=t0,dlm=.006,res=2.5e-3); I0=quad(lambda t:float(p(np.array([t]))[0]-t**c),t0*.9,20,limit=400,points=[.5,1,1.5,2])[0]
            d=b/a-1; pr=k*I0*(1+c)/ts**(1+c)
            print('g %.3f c %.2f %-20s I0 %.3f K %.3f | sim/pred at t=10,30,100,300:'%(g,c,n,I0,k),np.round(np.interp(np.log([10,30,100,300]),np.log(ts),d/pr),3),' sim err',np.round(np.interp(np.log([10,100]),np.log(ts),d),4),flush=True)
