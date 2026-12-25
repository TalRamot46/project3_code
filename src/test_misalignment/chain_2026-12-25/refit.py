import sys; sys.path.insert(0,'/home/claude/w'); from chain import *
from scipy.optimize import least_squares
R=pickle.load(open('/home/claude/w/phi_runs.pkl','rb')); X=[];Y=[];W=[]
for i in (1,2,3,5,6):
    r=R[i];k=(r['x']>=(.9 if i==1 else .3))&(r['x']<=60);X+=list(r['x'][k]);Y+=list(r['phi'][k]);W+=[1/np.sqrt(k.sum())]*k.sum()
X,Y,W=map(np.array,(X,Y,W))
for name,f,p0 in (('A/(1+x/x0)^2',lambda p,x:p[0]/(1+x/p[1])**2,[.2,4]),('A/(1+(x/x0)^1.5)',lambda p,x:p[0]/(1+(x/p[1])**1.5),[.2,3])):
    q=least_squares(lambda p:W*(f(p,X)-Y),p0).x;print(name,np.round(q,3),'rms %.2f max %.2f points'%(100*np.sqrt(np.mean((f(q,X)-Y)**2)),100*abs(f(q,X)-Y).max()),'x>1: max %.2f'%(100*abs(f(q,X)-Y)[X>=1].max()))
for A,x0 in ((.23,3.2),(.18,4.5),(.17,5.),(.175,4.7),(.2,4.)):
    F=Fcl(A,x0);print((A,x0),'rms %.2f max %.2f (x>1 %.2f)'%(100*np.sqrt(np.mean((F(X)-Y)**2)),100*abs(F(X)-Y).max(),100*abs(F(X)-Y)[X>=1].max()),'lag 2ns/late:',{i:[round(100*lag(pv.Solution(i),F,t),2) for t in T] for i,T in ((1,(2.,20.)),(2,(2.,20.)),(3,(2.,)),(5,(2.,49.)),(6,(2.,49.)))})
print('runs',{i:[round(100*(1-(1-series_lag(i,'2T',[t])[0])/(1-series_lag(i,'chi1000',[t])[0])),2) for t in T] for i,T in ((1,(2.,19.)),(2,(2.,19.)),(3,(1.96,)),(5,(2.,49.)),(6,(2.,49.)))})
