"""Corrected first-order coefficients, front-attached formulation, converged eigenvalues."""
from t4 import *; import json
EIG={r['test']:r for r in json.load(open('/home/claude/w/eig.json'))}
MAP=dict(test1='test1',test3='test1',test4='test1',test2='test2',test5='test5',test6='test6')
def fpc(te,x0=1e-12,ymin=1e-3):
    b=M.load_test(te); e=EIG[MAP[te]]; f=FF.FrontProblem(b.h).use_exact(e['xif'],e['Pf'],x0=x0,ymin=ymin); return b,f
def qJ(b,G,am,sh):
    kA=(2-b.omega+G*b.omega)/(1-b.omega)-2/(am-sh); return -sh*(2+kA/G)       # J ~ t^-q
def coef(te,x0=1e-12):
    b,f=fpc(te,x0); am=-f.c; aup=(f.ap+b.omega)/(2-b.omega); sh=aup-f.au; j=am*f.xif; out=dict(test=te,gamma=sh,a_up=aup,Pf=f.Pf,xif=f.xif)
    out['g']=[[ym,*f.first(sh,1.0,0.0,x0,ym)] for ym in(3e-2,1e-2,3e-3)]
    out['J']={}
    for r2 in ((None,.8,2.1) if te in('test1','test4') else (None,)):
        G=1+r2 if r2 else b.gamma_gas; kap=(1+1/r2)/(1+1/f.r) if r2 else 1.0; q=qJ(b,G,am,sh)
        # unit V+ -> J = j^2 V+/P_f; dP/P_f = R J, dln xi_f = D J
        rr=[[ym]+[z for z in (lambda p,d:(p/j**2,d*f.Pf/j**2))(*f.first(-q,0.0,kap,x0,ym))] for ym in(3e-2,1e-2,3e-3)]
        out['J'][str(r2)]=dict(q=q,kap=kap,R=rr)
    return out
if __name__=='__main__':
    res=[]
    with Pool(2) as p:
        for r in p.imap(coef,['test1','test2','test3','test4','test5','test6']):
            res.append(r); o=[r0 for r0 in json.load(open(P3/'results/continuation/paper1/constants.json')) if r0['test']==r['test']][0]
            print(r['test'],'dP/dg',[round(z[1],5) for z in r['g']],'draft %.5f'%o['dPf_dg'],'| dlnm/dg',[round(z[2],5) for z in r['g']],'draft %.5f'%(o['dxif_dg']/o['xi_f']))
            for k,v in r['J'].items(): print('      r2',k,'q %.3f'%v['q'],'R',[round(z[1],4) for z in v['R']],'D(front)',[round(z[2],3) for z in v['R']],flush=True)
    json.dump(res,open('/home/claude/w/fo.json','w'))
    # critical line check, gamma = 0, against the nonlinear coupled solver (secants): Garnier -0.1008, tau=0 -0.1829
    b,f=fpc('test1'); print('gamma=0, tau=0: dP/dg new',[round(f.first(0.0,1.0,0.0,1e-12,ym)[0],5) for ym in(1e-2,3e-3)],'draft linear -0.1880, nonlinear secant -0.1829')
