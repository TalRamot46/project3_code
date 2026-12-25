import sys,json,ctypes as ct; sys.path.insert(0,'/home/claude/w')
from recalc import *
L=ct.CDLL('/home/claude/w/new/libtarget.so'); D=ct.c_double; A=np.ctypeslib.ndpointer(float)
L.target.argtypes=[ct.c_int]+[D]*16+[A]*5
def target(N,rho0,om,gam,mmax,T,Mf,am,Pf,ap,G=0,g=0,C=0,ton=0,cfl=.4,qq=1.5,ql=.3,full=False):
    x=np.empty(N+1);u=np.empty(N+1);v=np.empty(N);p=np.empty(N);r=np.empty(6); L.target(N,rho0,om,gam,mmax,T,Mf,am,Pf,ap,G,g,C,ton,cfl,qq,ql,x,u,v,p,r)
    o=dict(ms=r[4],ms2=r[5],Vp=r[0],J=r[1],k=int(r[3]),steps=int(r[2])); 
    if full:o.update(x=x,u=u,v=v,p=p)
    return o
if __name__=='__main__':
    old=json.load(open('/home/claude/w/recalc.json'))
    for te,t in (('test4',2),('test1',2)):
        b=M.load_test(te); c=M.constants(b); T=t*1e-9; g=c['a_up']*b.ps.piston_velocity(time=T)/b.h.u_scale(T)
        for kind,C in(('rigid',0),('f1',0),('f1+jump',1)):
            t0=time.time(); o=target(3000,b.rho0,b.omega,b.gamma_gas,1.4*M.m_s_patched(b,T),T,M.m_f(b,T),c['a_m'],M.p_f(b,T),c['a_p'],0 if kind=='rigid' else g*c['dPf_dg']/c['Pf'],c['gamma'],C)
            w=[r for r in old if r['kind']=='dir' and r['test']==te and r['t']==t and r['drive']==kind and r['n']==3000]; print(te,kind,o,'python',w and (w[0]['ms'],w[0]['jump_over_pf']),round(time.time()-t0,1),'s',flush=True)
