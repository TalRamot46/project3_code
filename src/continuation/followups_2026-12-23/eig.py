"""Converged eigenvalues (xi_f, P_f) of the six tests, front start x0 -> 0 with consistent front data; T(0) = 1 through the exact T(y) near the surface."""
from t4 import *; from t5 import bis; import json
def eig(te,x0=1e-12,ymin=1e-2):
    b=M.load_test(te); f=FF.FrontProblem(b.h); d=np.load(P3/f'results/patching_poc/separatrix_{LAB[te]}.npz'); xf0=float(d['xsi_f']); y=d['xi']/xf0; o=np.argsort(y)
    Tt=float(np.interp(np.log(ymin),np.log(y[o]),d['T'][o])); g=float(d['Pf']); F=[]
    def T(xf,g):
        P,s=bis(f,f.front0,xf,g,x0,ymin); return (s.y[2,-1]*s.y[0,-1]**f.k)**(1/f.beta)-Tt,P
    xa=xf0; fa,Pa=T(xa,g); xb=xf0*1.001; fb,Pb=T(xb,Pa)
    for _ in range(5):
        xn=xb-fb*(xb-xa)/(fb-fa); fn,Pn=T(xn,Pb); xa,fa,xb,fb,Pb=xb,fb,xn,fn,Pn
        if abs(fn)<1e-9: break
    return dict(test=te,xif=xb,Pf=Pb,xif_tab=xf0,Pf_tab=g,xif_solver=float(b.h.xsi_f),Pf_solver=float(b.h.Pf))
if __name__=='__main__':
    with Pool(2) as p: R=p.map(eig,['test1','test2','test5','test6'],chunksize=1)
    for r in R: print(r['test'],'xi_f %.7f (table %.7f, %+.3f%%)'%(r['xif'],r['xif_tab'],100*(r['xif']/r['xif_tab']-1)),'P_f %.7f (table %.7f, %+.3f%%)'%(r['Pf'],r['Pf_tab'],100*(r['Pf']/r['Pf_tab']-1)))
    json.dump(R,open('/home/claude/w/eig.json','w'))
