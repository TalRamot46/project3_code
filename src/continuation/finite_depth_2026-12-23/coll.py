import numpy as np
from rth import *
def ss(mat,Ts,kf): # equilibrium solution scales
    M=MAT[mat]; A=np.array([[2,2-M['mu']],[2,M['mu']-M['lam']]]); dT=np.linalg.solve(A,[M['b'],4-M['b']+M['al']]); dk=np.linalg.solve(A,[0,-1]); e=expo(M); LT=dT[0]-M['lam']*dT[1]-M['al']; L1={'Au':8.82,'Cu':2.95,'Al':1.96}[mat]*Ts**LT*kf**e['eL']; return L1**(-1/e['eL']),e
if __name__=='__main__':
  pass
def main():
  g=np.geomspace(.03,500,14)
  for f in('ms','mh','pf'):
      j=dict(mh=1,ms=2,pf=3)[f]; print(f)
      for Ts,kf in((1,1),(2.5,1),(1,.1)):
          t1,e=ss('Cu',Ts,kf); a=np.load(f'runs/Cu_r100_TR_d0.02_T{Ts:g}_k{kf:g}.npz')['o']; b=np.load(f'runs/Cu_r100_1T_d0.02_T{Ts:g}_k{kf:g}.npz')['o']
          r=a[:,j]/b[:,j]; print('  T %g k %g t1 %.4g ns:'%(Ts,kf,t1),' '.join('%.4f'%np.interp(np.log(x),np.log(b[:,0]/t1),r,left=np.nan,right=np.nan) for x in g))
  print('t/t1',' '.join('%6.3g'%x for x in g))
if __name__=='__main__': main()
