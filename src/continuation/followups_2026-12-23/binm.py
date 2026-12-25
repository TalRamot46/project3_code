from cmp import *
from piston_shock import PistonShock
def bench(te,r2):
    b=M.load_test(te); c=M.constants(b)
    if r2 is not None:
        ps=PistonShock(rho0=b.rho0,omega=b.omega,p0=b.h.Pf*b.h.A**b.h.a3*b.h.B**b.h.b3,tau=b.h.c3,gamma=1+r2); ps.find_xsi_s_bisect(); b.ps=ps; b.gamma_gas=1+r2
    return b,c
OUT={}
if __name__=='__main__':
    for te in('test1','test4'):
        for r2 in(None,.8,2.1):
            b,c=bench(te,r2); print('ok',te,r2,{a:round(float(v),4) for a,v in co(te,r2).items()}); OUT[f'{te}_{r2}']=[]
            for t in(.5,1,2,5,10):
                m=models(te,t,b=b,c=c,r2=r2); OUT[f'{te}_{r2}'].append(m); print('ok   t %.1f eps %.4f J %.4f G %+.4f | model/patched f1 %.4f jump %.4f full %.4f'%(t,m['eps'],m['J'],m['G'],m['f1']/m['pat'],m['jump']/m['pat'],m['full']/m['pat']),flush=True)
    json.dump(OUT,open('binm.json','w'))
