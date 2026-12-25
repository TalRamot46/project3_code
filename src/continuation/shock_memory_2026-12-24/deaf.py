from eig2 import *
from eig2 import _run
from star2 import cstar
import numpy as np
def prof(c,g,w=0.,n=40000,x1=-22.): 
    _,o=_run(float(c),float(g),float(w),0j,x1,n,True); o=o.real; return np.exp(o[:,0]),o[:,1],o[:,2],o[:,3]
def z0(c,g,w=0.):
    """drive emitted later than z0*t has not reached the shock at time t; also echo factor: shock->piston travel"""
    z,V,U,P=prof(c,g,w); d=(2+c)/(2+w); C=np.sqrt(g*P/V)       # Lagrangian sound speed scaled
    f=1/(C-d*z); h=1/(C+d*z); I=-np.trapezoid(f,z); J=-np.trapezoid(h,z); return np.exp(-I),np.exp(-J)
if __name__=='__main__':
    for g in(1.25,1.3,1.4,5/3):
        M=np.sqrt((g-1)/2/g); cs=cstar(g); print('g %.3f c* %.4f  check c=0: z0 theory %.4f, echo back %.4f'%(g,cs,1-M,1/(1+M)))
        for c in(.5,.2,0,-.2,-.4,-.45,-.6,-.7,-.75,cs+.01,cs+.001): 
            a,b=z0(c,g); print('   c %.3f z0 %.4f  round trip %.4f  2nd echo at %.4f'%(c,a,1/(a*b),a*a*b))
