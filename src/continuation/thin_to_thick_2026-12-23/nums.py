from p2theory import *; from p2lib import smooth,load; from cmpb import *
import io,contextlib
g=np.geomspace(.1,10,40)
for m,b in(('Au',1.),('Cu',1.),('Al',1.),('Au',1.0656),('Cu',1.0656),('Al',1.0656),('Be',1.),('Pb',1.)):
    L=get(m,0.,b); H=L['D']['H']; dp=np.abs(H[-1][:,4]/H[-2][:,4]-1).max(); u=natural(L['M'])
    if m in('Be','Pb'):
        import os
        if not os.path.exists(f'blind_{m}.npz'): continue
        d=np.load(f'blind_{m}.npz'); A,B=d['tr'],d['one']
        if os.path.exists(f'blind_{m}_early.npz'): e=np.load(f'blind_{m}_early.npz'); k=e['tr'][:,0]<A[25,0]; k2=A[:,0]>e['tr'][k][-1,0]; A,B=np.vstack([e['tr'][k],A[k2]]),np.vstack([e['one'][k],B[k2]])
    else: bn='' if b==1 else '_milne'; A=load(f'{m}_r100_TR_d0.01_T1_k1{bn}.npz'); B=load(f'{m}_r100_1T_d0.01_T1_k1.npz')
    ok=(A[:,3]>0)&(B[:,3]>0); A,B=A[ok],B[ok]; s=A[:,0]/u['t']; T=s**L['eta']*L['depth']; G=g[(g>T[1]*1.3)&(g<T[-1]*.93)]; X=np.exp(np.interp(np.log(G),np.log(T),np.log(s))); f=lambda y:smooth(s,y,X,.12)
    d1=(f(A[:,3]/B[:,3])/(1-L['fam'](G/L['depth']))-1)*100; k=G>1; G1=G[k]; l=f(1-A[:,2]/B[:,2])[k]*100; lf=pist(L,L['fam'],G1)*100; dl=lf-l; lc=mom(L,L['cl'],G1)*100-l; j=np.argmax(f(1-A[:,3]/B[:,3])); k3=G1>=1.5
    print(m,b,'pass diff %.4f'%dp,'| p sim/theory-1: mean %.2f max %.2f %%'%(d1.mean(),np.abs(d1).max()),'range T %.2f-%.1f'%(G[0],G[-1]),'| lag diff max %.2f rms %.2f pts, rel max(T>1.5) %.0f%%'%(np.abs(dl).max(),np.sqrt(np.mean(dl**2)),np.abs(dl/l)[k3].max()*100),'| closed rel max(T>1.5) %.0f%%'%(np.abs(lc/l)[k3&(G1<10.1)].max()*100),'| sim min p: %.3f at %.3f ; fam %.3f'%(1-f(A[:,3]/B[:,3])[j],G[j],L['phi'].max()),flush=True)
