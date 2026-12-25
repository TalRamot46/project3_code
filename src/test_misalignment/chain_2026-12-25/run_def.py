from a3 import *
import pickle
out={}
for i in (1,2,3,5,6,4):
    s=pv.Solution(i);pf=lambda t:s.psh*np.asarray(t)**s.ts;H={}
    for ph in('chi1000','2T'):
        t,m,p=hist(i,ph);H[ph]=(I(t,m,s.mf),I(t,p,pf),t[0],t[-1])
    t0=max(H['chi1000'][2],H['2T'][2]);t1=min(H['chi1000'][3],H['2T'][3])
    xs=np.array([.3,.4,.6,1,1.5,2.5,4,5,7,10,14,20,30,50,82,120,200,400,800]);T=np.array([s.time_of(x) for x in xs]);k=(T>t0*1.05)&(T<t1/1.05);xs,T=xs[k],T[k]
    w=np.exp(np.linspace(-.12,.12,15)); r=lambda j:np.array([np.mean(H['2T'][j](x*w)/H['chi1000'][j](x*w)) for x in T])
    d=1-r(1); mm=r(0)-1
    out[i]=dict(x=xs,T=T,phi=d,mf=mm); print('Test',i);print(' x   ',xs);print(' phi%',np.round(100*d,1));print(' dmf%',np.round(100*mm,1));print(' x*phi',np.round(d*xs,2))
pickle.dump(out,open('../phi_runs.pkl','wb'))
