"""Paper 1 target model, one mesh per time (converged). -> recalc.json"""
import sys, json, time
from pathlib import Path
from multiprocessing import Pool
P3=Path('/home/claude/w/p3'); sys.path.insert(0,str(P3/'src/continuation/paper1')); sys.path.insert(0,str(P3/'src/theory_extensions'))
import model as M, numpy as np
from target_hydro import TargetHydro, shock_mass
from piston_shock import PistonShock
def one(a):
    kind,test,r2,t,drive,n=a
    b=M.load_test(test); c=M.constants(b)
    if r2 is not None:
        G=1+r2; ps=PistonShock(rho0=b.rho0,omega=b.omega,p0=b.h.Pf*b.h.A**b.h.a3*b.h.B**b.h.b3,tau=b.h.c3,gamma=G); ps.find_xsi_s_bisect()
        b.ps=ps; b.gamma_gas=G
    ts=np.array([t*1e-9]); fd=M.front_drive(b,drive,c); rec={}
    def pfr(tt,v,m):
        rec['v']=v; rec['m']=m; return fd(tt,v,m)
    th=TargetHydro(rho0=b.rho0,omega=b.omega,gamma=b.gamma_gas,m_front=lambda x:M.m_f(b,x),p_front=pfr,m_max=1.4*M.m_s_patched(b,ts[0]),n_cells=n,front='massless')
    s=th.run(ts)[0][-1]; ri=np.diff(s['M'])/np.diff(th.initial_position(s['M'])); ms=float(shock_mass(s['M'],s['v'],ri))
    mf=M.m_f(b,ts[0]); pf=M.p_f(b,ts[0]); k=s['k']
    jump=(c['a_m']*mf/ts[0])**2*s['v'][k]/pf
    # patched: V at m_f of the piston solution
    return dict(kind=kind,test=test,r2=r2,t=t,drive=drive,n=n,ms=ms,ms_pat=M.m_s_patched(b,ts[0]),mf=mf,eps=mf/M.m_s_patched(b,ts[0]),jump_over_pf=float(jump),Vplus=float(s['v'][k]))
if __name__=='__main__':
    jobs=[]
    for d in ('rigid','f1','f1+jump'):
        jobs+=[('dir','test4',None,t,d,3000) for t in (.5,1,2,5,10)]+[('dir','test1',None,t,d,3000) for t in (.5,1,2)]
    for test in('test1','test4'):
        for r2 in (.25,.8,2.1):
            for t in (.5,1,1.5,2):
                for d in ('f1','f1+jump'): jobs.append(('bin',test,r2,t,d,3000))
    jobs+=[('conv',te,r2,t,'f1+jump',6000) for te,r2,t in (('test4',.8,2),('test4',2.1,2),('test4',2.1,.5),('test1',2.1,2),('test1',2.1,.5),('test4',.25,.5))]
    t0=time.time()
    with Pool(2) as p:
        out=[]
        for r in p.imap_unordered(one,jobs,chunksize=1):
            out.append(r); print(len(out),len(jobs),round(time.time()-t0),r['kind'],r['test'],r['r2'],r['t'],r['drive'],r['n'],round(r['ms'],7),flush=True)
            json.dump(out,open('/home/claude/w/recalc.json','w'),indent=0)
