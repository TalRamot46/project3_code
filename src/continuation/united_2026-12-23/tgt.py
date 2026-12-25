import numpy as np, ctypes as ct
Q_=ct.CDLL('/home/claude/w/one/libtgt.so'); A_=np.ctypeslib.ndpointer(float,flags='C'); D_=ct.c_double; Q_.run.argtypes=[ct.c_int,A_,D_,D_,D_,D_,D_,ct.c_int,A_,A_,A_,D_,ct.c_int,A_,A_]
def target(p,mf,rho0,om,g,k,Cj,ts,t0=1e-4,msmax=1.,N=2500,pw=1.6,dlm=.008):
    """p(t), m_f(t): functions of t [ns]; returns rows t, m_s, p_plus, p_abl, V_plus, u_f, m_f"""
    ts=np.ascontiguousarray(ts,float); lt=np.linspace(np.log(t0*.5),np.log(ts[-1]*1.02),6000); T=np.exp(lt); mn=msmax*np.linspace(0,1,N+1)**pw if dlm is None else np.r_[0,np.exp(np.arange(np.log(float(mf(np.array([t0]))[0])*.3),np.log(msmax),dlm)),msmax]; N=mn.size-1; out=np.zeros((ts.size,7)); st=Q_.run(N,mn,rho0,om,g,k,Cj,lt.size,lt,np.log(p(T)),np.log(mf(T)),t0,ts.size,ts,out); assert st==0,st; return out
