"""P_f(xi_f) on the separatrix against the start offset x0: (a) leading asymptotics as in the solver, (b) my front0; same ODE integrator."""
from t4 import *
def lead(f,xif,Pf,x0,h):
    V,Vp,P,Pp,U=h.get_asymptotic_solution_near_front(xsi=xif*(1-x0),xsi_f=xif,Pf=Pf); S=h.get_S(V=V,Vp=Vp,P=P,Pp=Pp); return np.array([V,U,P,S],float)
def bis(f,start,xif,g,x0,ymin=1e-2):
    lo,hi=g*(1-2e-2),g*(1+2e-2)
    for _ in range(60):
        m=.5*(lo+hi); s2=None
        ev=lambda s,Y:1-5e-3-(f.c*xif*np.exp(s))**2*Y[0]/(f.k*Y[2]); ev.terminal=True
        s2=f.march(f.d0,start(xif,m,x0),xif,x0,ymin,events=ev)[1]
        if s2.status==1 or not s2.success: lo=m
        else: hi=m; b=s2
        if hi-lo<1e-15*hi: break
    return hi,b
if __name__=='__main__':
  for te in('test6','test5','test1'):
      b=M.load_test(te); f=FF.FrontProblem(b.h); d=np.load(P3/f'results/patching_poc/separatrix_{LAB[te]}.npz'); xf=float(d['xsi_f']); g=float(d['Pf'])
      print(te,'200-bit P_f %.7f'%g)
      for x0 in(1e-6,1e-8,1e-10,1e-12):
          a=bis(f,lambda x,p,e:lead(f,x,p,e,b.h),xf,g,x0)[0] if x0>=1e-10 else np.nan; c=bis(f,f.front0,xf,g,x0)[0]
          print('   x0=%.0e  solver asymptotics %.7f   improved %.7f'%(x0,a,c),flush=True)
