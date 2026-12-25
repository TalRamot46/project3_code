"""numbers of the new sections of the united paper -> final.json (six benchmarks with one ODE; combined term; deficit and lag against t/t_eq)"""
from sixb import *; import json, pickle; from ode2 import sol; from meas import cur,smooth,C; from bench6 import rows; from univ import K_
o={'six':{},'comb':{},'teq':{}}
for i in range(1,7):
    r=rows(i); ts=r[:,0]; x,t0=solve(i,True,ts); xp,_=solve(i,False,ts,kin=False); o['six'][i]=dict(t=ts.tolist(),depth=r[:,1].tolist(),eps=r[:,2].tolist(),patched=r[:,3].tolist(),pluseps=r[:,4].tolist(),closed=r[:,5].tolist(),family=r[:,6].tolist(),ode=(r[:,3]*x/xp).tolist(),t0=float(t0))
T5=dict(Au=1,Cu=5,Al=6)
for m in('Au','Cu','Al'):
    R={r:cur(m,r,'TR') for r in(1,100)}; T=R[1][1]; G=np.array([1.5,2,2.5,3,4,5,7,10,14,20]); G=G[(G<T[-1]*.95)&(G>T[10])]; X=(G/C[m][0])**(1/C[m][1]); f=lambda r:100*smooth(R[r][0],1-R[r][2][:,2]/R[r][3][:,2],X)
    Gf=np.geomspace(1.3,min(25,T[-1]),30); Xf=(Gf/C[m][0])**(1/C[m][1]); i=T5[m]; h={}
    for nm,rr in(('dense',100.),('solid',1.)): a,_=sol(m,True,MAT[m]['rho0']*rr,Xf,*KPT[i]); b,_=sol(m,False,MAT[m]['rho0']*rr,Xf,*KPT[i]); h[nm]=(100*(1-a/b)).tolist()
    o['comb'][m]=dict(G=G.tolist(),dense=f(100).tolist(),solid=f(1).tolist(),Gf=Gf.tolist(),**{'th_'+k:v for k,v in h.items()}); print(m,np.round(np.interp(G,Gf,h['solid']),2),np.round(f(1),2))
q=np.geomspace(.1,300,60)
for m in('Au','Cu','Al','Be','Pb'):
    L=get(m); T=np.sqrt(q/K_(m)); o['teq'][m]=dict(q=q.tolist(),K=float(K_(m)),TR=(100*L['fam'](T/L['depth'])).tolist())
    if m in('Au','Cu','Al'): L2=get(m,mode='_2T'); o['teq'][m]['T2']=(100*L2['fam'](T/L2['depth'])).tolist()
E2=pickle.load(open('/home/claude/w/cross/eqlag.pkl','rb')); o['runs']={k:{a:np.asarray(b).tolist() for a,b in v.items()} for k,v in E2.items()}
json.dump(o,open('/home/claude/w/cross/final.json','w'))
for i,v in o['six'].items(): print(i,np.round(v['t'],1),'closed',np.round(v['closed'],3),'ode',np.round(v['ode'],3))
