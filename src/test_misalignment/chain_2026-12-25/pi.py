import sys; sys.path.insert(0,'/home/claude/w/p3/src'); import numpy as np, paper_validity as pv
print("Pi-1 against  -(w+ts)/((2-w)(1+ts)) * mf/ms")
for i in range(1,7):
    s=pv.Solution(i);om=s.P['om'];ts=s.ts;nu=(om+ts)/(2-om);c=-nu/(1+ts)
    for t in (2.,50.):
        y=s.mf(t)/s.ms(t);print('T%d %2g ns: omega %+.2f u~t^%+.3f  coefficient %+.3f  mf/ms %.4f  formula %+.4f  exact %+.4f  P_s %.2f'%(i,t,om,nu,c,y,c*y,s.Pi(t)-1,s.sh(s.xs)[2]))
# rho0 dependence only (omega=0): ms ~ sqrt(rho0)
