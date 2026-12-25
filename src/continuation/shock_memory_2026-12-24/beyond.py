from fwd import shockm; import numpy as np
g=1.4; ts=np.geomspace(.3,3000,33)
for c in(-.6,-.75,-.85,-.95,-1.2):
    a=shockm(lambda t:(t+1e-2)**c if c<-1 else t**c,g,ts,t0=1e-3,dlm=.008,res=4e-3); x=np.gradient(np.log(a),np.log(ts)); f=lambda lo,hi:np.polyfit(np.log(ts[(ts>lo)&(ts<hi)]),np.log(a[(ts>lo)&(ts<hi)]),1)[0]
    print('p~t^%.2f : drive exponent 1+c/2=%.3f, impulsive 0.600 | measured d ln m_s/d ln t: t 1-10: %.4f  10-100: %.4f  100-3000: %.4f'%(c,1+c/2,f(1,10),f(10,100),f(100,3000)),flush=True)
