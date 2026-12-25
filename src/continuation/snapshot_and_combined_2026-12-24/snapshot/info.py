"""Which part of the drive does each measurement fix?  Linear response of the measured quantities to ln p at K times; posterior uncertainty of the drive."""
from hyd import run; import numpy as np, sys, pickle; from concurrent.futures import ProcessPoolExecutor
K=32; T=1.; f=.05
def base(n): return lambda t:np.maximum(t,1e-9)**n
def pert(n,tk,j,e):
    b=base(n); 
    def p(t):
        h=np.zeros(K); h[j]=e; return b(t)*np.exp(np.interp(t,tk,h))
    return p if j>=0 else b
def job(a):
    n,g,j,e=a; tk=np.linspace(.0,1.,K); tk[0]=1e-3; ms=1.0
    k=np.sqrt((g+1)/((1+n)*(2+n))); q=run(pert(n,tk,j,e),T,1.12*k,g=g,N=5000,to=np.linspace(.02,1,50)); s=q['ms'][-1]
    x=np.linspace(f,.97,45)*k*1.0; i=np.interp(x,q['m'],np.log(q['rho'])),np.interp(x,q['m'],np.log(q['p']))
    ms=q['ms']; return np.log(ms),*i
if __name__=='__main__':
    out={}
    for n,g in((0.,1.4),(-.45,1.25)):
        with ProcessPoolExecutor(2) as ex: R=list(ex.map(job,[(n,g,-1,0.)]+[(n,g,j,.02) for j in range(K)]))
        J=[np.array([(R[j+1][k]-R[0][k])/.02 for j in range(K)]).T for k in range(3)]; out[n]=J
    pickle.dump(out,open('info.pkl','wb'))
