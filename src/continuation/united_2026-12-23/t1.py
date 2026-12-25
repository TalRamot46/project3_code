from ex import *; import time
M=dict(MAT['Al']); s=Ex(M,0.,4e-4,2.78,(1+1.44141)**.25)
L_.setf(s.F[0].size,s.F[0],s.F[1])
for xf in(1.2e-3,1.3e-3,1.35e-3,1.4e-3,1.6e-3):
    t=time.time(); xs=5.77e-3*(xf/1.35e-3)**.5
    try: b=s.bc(xf,xs,.02); print(xf,'xs %.6g bc %.5g S0 %.4g Wt0 %.4g T0 %.3f taus %.3f ta %.3f z %.3f n %d %.2fs'%(s.xs,b,s.S0/FS,s.Wt0,(s.Wt0*3)**.25,s.taus,s.ta,s.z,len(s.o),time.time()-t))
    except Exception as e: print(xf,'ERR',repr(e)[:200],time.time()-t)
xf=1.35e-3
for xs in(5.2e-3,5.5e-3,5.7e-3,5.8e-3,6e-3,6.5e-3): print(xs,s.shoot(xf,xs)[0:2],s.foot)
