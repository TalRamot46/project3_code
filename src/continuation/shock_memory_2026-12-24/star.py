from eig2 import *
from scipy.optimize import brentq
# c*: slope-zero mode s=0  <-> second-kind exponent alpha=1+c*/2 ; c_x: double root at s=-(1+c) i.e. 1/K=0
def cstar(g,w=0.):
    # as c->c*, P(0)->0
    f=lambda c: xi(c,g,w); lo=-.999
    cs=np.linspace(-.6,-.98,60); v=[f(c) for c in cs]
    for i in range(len(cs)-1):
        if v[i]>0 and v[i+1]<=0 or np.isnan(v[i+1]): return cs[i],cs[i+1],v[i],v[i+1]
    return cs[-1],None,v[-1],None
if __name__=='__main__':
    for g in(1.1,1.2,1.25,1.4,5/3,2.,3.):
        print(g,cstar(g),flush=True)
