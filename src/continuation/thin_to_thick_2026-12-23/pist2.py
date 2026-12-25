import numpy as np, ctypes as ct
Q_=ct.CDLL('/home/claude/w/thy/libpist2.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); D_=ct.c_double; Q_.run.argtypes=[ct.c_int,A_,D_,ct.c_int,A_,A_,D_,D_,ct.c_int,A_,A_]
def shock(p,g,c,ts,t0=1e-3,dlm=.006,res=2.5e-3):
    """shock mass driven by p(t) (function), rho0=1, at times ts"""
    ts=np.ascontiguousarray(ts,float); lt=np.linspace(np.log(t0*.9),np.log(ts[-1]*1.01),8000); lp=np.log(p(np.exp(lt))); k=np.sqrt((g+1)/2*2/((1+c)*(2+c))); ms=lambda t:k*np.sqrt(p(np.array([t]))[0])*t; m0=ms(t0)*2e-2; m1=ms(ts[-1])*1.4; mn=np.r_[0,m0*np.exp(np.arange(0,np.log(m1/m0),dlm))]; out=np.zeros((ts.size,4)); st=Q_.run(mn.size-1,mn,g,lt.size,lt,lp,t0,res,ts.size,ts,out); assert st==0; return out[:,1]
if __name__=='__main__':
    import time; t=time.time(); ts=np.geomspace(.1,1000,9)
    for res in(5e-3,2.5e-3):
        a=shock(lambda q:q**-.43,1.4,-.43,ts,res=res); print(res,np.round(a/(ts**.785),5),'%.1fs'%(time.time()-t))
