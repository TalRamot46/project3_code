from ex import *
def patched(M,rho0,om,cp,pf1,ts):
    """self-similar piston solution: shock mass at t (ns) for p=pf1 t^cp into rho0 x^-om (binary/any gamma=1+r)"""
    cms=(2+cp)*(1-om)/(2-om); cus=(cp+om)/(2-om); cvs=om*cms/(1-om); r=M['r']
    s=Ex.__new__(Ex); s.M=M; s.rho0=rho0; s.e=dict(cm=cms,cv=cvs,cu=cus,cp=cp,om=om,n=0.); s.K0=1.; s.p=lambda xf:[M['b'],M['mu'],M['r'],M['al'],M['lam'],cms,cvs,cus,cp,M['f'],1.,0.,FS,xf]
    def P0(xs): st,o=s.slab(xs*1e-7,xs,True); assert st==0; return o[-1,4]
    lo,hi=1e-6,1e3
    for _ in range(100):
        m=(lo*hi)**.5
        if P0(m)<pf1: lo=m
        else: hi=m
    return m*np.asarray(ts,float)**cms
if __name__=='__main__':
    from t5core import curves0
    L,p,mf=curves0('Au',False); M=dict(MAT['Au']); ts=[.5,1,2,5,10,20,45]
    for om in(0.,-.5,.5): print(om,patched(M,19.32,om,L['cp'],float(p(1.)),ts))
