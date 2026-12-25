from eig2 import *; from star2 import cstar
from scipy.optimize import brentq
print(' g    c*      c_x (double eigenvalue)  1+c_x')
for g in(1.1,1.2,1.25,1.3,1.4,1.5,5/3,2.):
    cs=cstar(g); dF=lambda c:(F(-(1+c)+1e-4,c,g)-F(-(1+c)-1e-4,c,g))/2e-4
    cc=np.linspace(cs+.008,cs+.12,25); v=[dF(c) for c in cc]; i=[k for k in range(24) if v[k]*v[k+1]<0]; x=brentq(dF,cc[i[0]],cc[i[0]+1]) if i else np.nan
    print('%.3f %.4f  %.4f  %.4f'%(g,cs,x,1+x),flush=True)
